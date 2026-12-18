use core::cmp::Ordering;

use crate::{
    collider::{StaticCollider, StaticColliderId},
    error::SimulationError,
    particle::{NextState, Particle},
    BodyId, Vec3,
};

/// The second object in a broad-phase candidate pair.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum CandidateTarget {
    /// Another dynamic body. The pair is always stored with the lower body
    /// insertion index in CandidatePair::body.
    Body(BodyId),
    /// An immovable static environment collider.
    Static(StaticColliderId),
}

/// A canonically ordered possible contact between one dynamic body and another
/// dynamic body or a static environment collider.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct CandidatePair {
    /// Dynamic body A. For dynamic pairs, this has the lower insertion index.
    pub body: BodyId,
    /// Dynamic body B or a static environment collider.
    pub target: CandidateTarget,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum ProxyKind {
    Dynamic(usize),
    Static(usize),
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Proxy {
    min: Vec3,
    max: Vec3,
    kind: ProxyKind,
}

/// Immutable controls for one broad-phase candidate pass.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BroadPhaseConfig {
    pub(crate) world_id: u64,
    pub(crate) swept: bool,
    pub(crate) pair_capacity: usize,
}

/// Padding matches the narrow-phase contact slop so speculative near contacts
/// are not omitted by the conservative broad phase.
const BROAD_PHASE_PADDING_METRES: f64 = 1.0e-3;

fn push_proxy(proxies: &mut Vec<Proxy>, proxy: Proxy) -> Result<(), SimulationError> {
    if proxies.len() >= proxies.capacity() {
        return Err(SimulationError::AllocationFailed);
    }
    proxies.push(proxy);
    Ok(())
}

fn overlaps(a: Proxy, b: Proxy) -> bool {
    a.min.x <= b.max.x
        && b.min.x <= a.max.x
        && a.min.y <= b.max.y
        && b.min.y <= a.max.y
        && a.min.z <= b.max.z
        && b.min.z <= a.max.z
}

fn dynamic_bounds(
    particle: Particle,
    next_state: Option<NextState>,
    swept: bool,
) -> Result<(Vec3, Vec3), SimulationError> {
    let collider = particle
        .sphere_collider
        .ok_or(SimulationError::StateOverflow)?;
    let start = particle.state.position;
    let end = if swept {
        next_state.ok_or(SimulationError::StateOverflow)?.position
    } else {
        start
    };
    let radius = collider.radius_m + BROAD_PHASE_PADDING_METRES;

    let min = Vec3::new(
        start.x.min(end.x) - radius,
        start.y.min(end.y) - radius,
        start.z.min(end.z) - radius,
    );
    let max = Vec3::new(
        start.x.max(end.x) + radius,
        start.y.max(end.y) + radius,
        start.z.max(end.z) + radius,
    );

    if !start.is_finite() || !end.is_finite() || !min.is_finite() || !max.is_finite() {
        return Err(SimulationError::StateOverflow);
    }

    Ok((min, max))
}

fn static_bounds(collider: StaticCollider) -> Result<(Vec3, Vec3), SimulationError> {
    match collider {
        StaticCollider::Plane(_) => Ok((
            Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY),
            Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY),
        )),
        StaticCollider::Aabb(aabb) => Ok((aabb.min, aabb.max)),
        StaticCollider::OrientedBox(oriented_box) => oriented_box.world_bounds(),
    }
}

/// Rebuilds the SAP proxy list and canonical candidate pair list.
///
/// The function performs no allocations. All output vectors must have been
/// reserved during setup. With swept=true, dynamic proxy bounds enclose both
/// the current and candidate sphere positions.
pub(crate) fn generate_candidates(
    config: BroadPhaseConfig,
    particles: &[Particle],
    static_colliders: &[StaticCollider],
    next_states: &[NextState],
    proxies: &mut Vec<Proxy>,
    pairs: &mut Vec<CandidatePair>,
) -> Result<(), SimulationError> {
    proxies.clear();
    pairs.clear();

    for (index, particle) in particles.iter().copied().enumerate() {
        if particle.sphere_collider.is_none() {
            continue;
        }

        let next = next_states.get(index).copied();
        let (min, max) = dynamic_bounds(particle, next, config.swept)?;
        push_proxy(
            proxies,
            Proxy {
                min,
                max,
                kind: ProxyKind::Dynamic(index),
            },
        )?;
    }

    for (index, collider) in static_colliders.iter().copied().enumerate() {
        let (min, max) = static_bounds(collider)?;
        push_proxy(
            proxies,
            Proxy {
                min,
                max,
                kind: ProxyKind::Static(index),
            },
        )?;
    }

    // total_cmp gives a total order even for signed zero. Bounds are validated
    // before insertion, and infinite plane bounds are intentional.
    proxies.sort_unstable_by(|left, right| {
        let x_order = left.min.x.total_cmp(&right.min.x);
        if x_order == Ordering::Equal {
            left.kind.cmp(&right.kind)
        } else {
            x_order
        }
    });

    for left_index in 0..proxies.len() {
        let left = *proxies
            .get(left_index)
            .ok_or(SimulationError::StateOverflow)?;

        for right_index in (left_index + 1)..proxies.len() {
            let right = *proxies
                .get(right_index)
                .ok_or(SimulationError::StateOverflow)?;

            // Proxies are sorted by min-X, so no later proxy can overlap left
            // once its minimum X is beyond left's maximum X.
            if right.min.x > left.max.x {
                break;
            }
            if !overlaps(left, right) {
                continue;
            }

            let pair = match (left.kind, right.kind) {
                (ProxyKind::Dynamic(a), ProxyKind::Dynamic(b)) => {
                    let (first, second) = if a < b { (a, b) } else { (b, a) };
                    Some(CandidatePair {
                        body: BodyId {
                            world_id: config.world_id,
                            index: first,
                        },
                        target: CandidateTarget::Body(BodyId {
                            world_id: config.world_id,
                            index: second,
                        }),
                    })
                }
                (ProxyKind::Dynamic(body), ProxyKind::Static(collider))
                | (ProxyKind::Static(collider), ProxyKind::Dynamic(body)) => Some(CandidatePair {
                    body: BodyId {
                        world_id: config.world_id,
                        index: body,
                    },
                    target: CandidateTarget::Static(StaticColliderId {
                        world_id: config.world_id,
                        index: collider,
                    }),
                }),
                (ProxyKind::Static(_), ProxyKind::Static(_)) => None,
            };

            if let Some(pair) = pair {
                if pairs.len() >= config.pair_capacity {
                    return Err(SimulationError::ContactCapacityExceeded);
                }
                pairs.push(pair);
            }
        }
    }

    // The sorted order is independent of SAP sweep-axis ordering and is based
    // only on world-local insertion IDs.
    pairs.sort_unstable();
    Ok(())
}
