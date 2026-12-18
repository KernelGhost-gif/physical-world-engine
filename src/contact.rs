use crate::{
    broadphase::{CandidatePair, CandidateTarget},
    collider::{Material, OrientedBox, SphereCollider, StaticCollider},
    error::SimulationError,
    particle::{NextState, Particle},
    BodyId, InertiaTensor, StaticColliderId, Vec3,
};

/// Penetration smaller than this distance is treated as contact slop.
pub const CONTACT_SLOP_METRES: f64 = 1.0e-3;
/// Approaching speeds below this are treated as resting contacts for restitution.
pub const RESTITUTION_VELOCITY_THRESHOLD_MPS: f64 = 0.5;
/// Fraction of penetration beyond slop removed by split position projection.
pub const POSITION_CORRECTION_FRACTION: f64 = 0.8;
/// Fixed number of deterministic sequential-impulse passes per step.
pub const CONTACT_SOLVER_ITERATIONS: usize = 8;

/// A single-point contact manifold for a dynamic sphere and another collider.
///
/// The normal points from the other collider toward the dynamic body, i.e. in
/// the direction of the normal impulse applied to the dynamic body. For
/// sphere-sphere contacts, body is the lower insertion-order body ID.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactManifold {
    /// Dynamic body participating in the contact.
    pub body: BodyId,
    /// Other dynamic body or static environment collider.
    pub other: CandidateTarget,
    /// Unit normal pointing from the other collider toward body.
    pub normal: Vec3,
    /// Contact point in world metres.
    pub contact_point: Vec3,
    /// Nonnegative penetration for overlapping shapes; negative values within
    /// contact slop represent a near-contact constraint.
    pub penetration_depth_m: f64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ContactConstraint {
    pub(crate) manifold: ContactManifold,
    inverse_mass_a: f64,
    inverse_mass_b: f64,
    inverse_inertia_a: Option<InertiaTensor>,
    inverse_inertia_b: Option<InertiaTensor>,
    static_friction: f64,
    dynamic_friction: f64,
    target_normal_velocity: f64,
    accumulated_normal_impulse: f64,
    accumulated_tangent_impulse: Vec3,
}

fn sphere_sphere_manifold(
    body_a: BodyId,
    body_b: BodyId,
    sphere_a: SphereCollider,
    sphere_b: SphereCollider,
    position_a: Vec3,
    position_b: Vec3,
) -> Result<Option<ContactManifold>, SimulationError> {
    let displacement = position_a - position_b;
    if !displacement.is_finite() {
        return Err(SimulationError::StateOverflow);
    }

    let distance = displacement.length();
    if !distance.is_finite() {
        return Err(SimulationError::StateOverflow);
    }

    let normal = if distance > 0.0 {
        displacement / distance
    } else {
        // A coincident pair has no geometrically defined normal. The stable
        // insertion order selects +X, so the result is deterministic and finite.
        Vec3::new(1.0, 0.0, 0.0)
    };
    let penetration = sphere_a.radius_m + sphere_b.radius_m - distance;
    if !penetration.is_finite() {
        return Err(SimulationError::StateOverflow);
    }
    if penetration < -CONTACT_SLOP_METRES {
        return Ok(None);
    }

    let point_a = position_a - normal * sphere_a.radius_m;
    let point_b = position_b + normal * sphere_b.radius_m;
    let point = point_a * 0.5 + point_b * 0.5;
    if !normal.is_finite() || !point.is_finite() {
        return Err(SimulationError::StateOverflow);
    }

    Ok(Some(ContactManifold {
        body: body_a,
        other: CandidateTarget::Body(body_b),
        normal,
        contact_point: point,
        penetration_depth_m: penetration,
    }))
}

fn sphere_plane_manifold(
    body: BodyId,
    sphere: SphereCollider,
    plane_index: usize,
    plane_normal: Vec3,
    plane_offset_m: f64,
    position: Vec3,
) -> Result<Option<ContactManifold>, SimulationError> {
    let signed_distance = plane_normal.dot(position) - plane_offset_m;
    if !signed_distance.is_finite() {
        return Err(SimulationError::StateOverflow);
    }

    let penetration = sphere.radius_m - signed_distance;
    if !penetration.is_finite() {
        return Err(SimulationError::StateOverflow);
    }
    if penetration < -CONTACT_SLOP_METRES {
        return Ok(None);
    }

    // The static plane normal points toward its free half-space and therefore
    // is also the impulse normal pointing from the plane toward the sphere.
    let point = position - plane_normal * signed_distance;
    if !point.is_finite() {
        return Err(SimulationError::StateOverflow);
    }

    Ok(Some(ContactManifold {
        body,
        other: CandidateTarget::Static(StaticColliderId {
            world_id: body.world_id,
            index: plane_index,
        }),
        normal: plane_normal,
        contact_point: point,
        penetration_depth_m: penetration,
    }))
}

fn clamp_component(value: f64, minimum: f64, maximum: f64) -> f64 {
    if value < minimum {
        minimum
    } else if value > maximum {
        maximum
    } else {
        value
    }
}

fn sphere_aabb_manifold(
    body: BodyId,
    sphere: SphereCollider,
    collider_index: usize,
    minimum: Vec3,
    maximum: Vec3,
    center: Vec3,
) -> Result<Option<ContactManifold>, SimulationError> {
    let closest = Vec3::new(
        clamp_component(center.x, minimum.x, maximum.x),
        clamp_component(center.y, minimum.y, maximum.y),
        clamp_component(center.z, minimum.z, maximum.z),
    );
    let displacement = center - closest;
    if !closest.is_finite() || !displacement.is_finite() {
        return Err(SimulationError::StateOverflow);
    }

    let distance = displacement.length();
    if !distance.is_finite() {
        return Err(SimulationError::StateOverflow);
    }

    let (normal, point, penetration) = if distance > 0.0 {
        let penetration = sphere.radius_m - distance;
        (displacement / distance, closest, penetration)
    } else {
        // The center is inside or exactly on the AABB. Expel it through the
        // nearest face; ties resolve in fixed -X,+X,-Y,+Y,-Z,+Z order.
        let mut best_distance = center.x - minimum.x;
        let mut normal = Vec3::new(-1.0, 0.0, 0.0);
        let mut point = Vec3::new(minimum.x, center.y, center.z);

        let candidates = [
            (
                maximum.x - center.x,
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(maximum.x, center.y, center.z),
            ),
            (
                center.y - minimum.y,
                Vec3::new(0.0, -1.0, 0.0),
                Vec3::new(center.x, minimum.y, center.z),
            ),
            (
                maximum.y - center.y,
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(center.x, maximum.y, center.z),
            ),
            (
                center.z - minimum.z,
                Vec3::new(0.0, 0.0, -1.0),
                Vec3::new(center.x, center.y, minimum.z),
            ),
            (
                maximum.z - center.z,
                Vec3::new(0.0, 0.0, 1.0),
                Vec3::new(center.x, center.y, maximum.z),
            ),
        ];

        for (candidate_distance, candidate_normal, candidate_point) in candidates {
            if candidate_distance < best_distance {
                best_distance = candidate_distance;
                normal = candidate_normal;
                point = candidate_point;
            }
        }

        (normal, point, sphere.radius_m + best_distance)
    };

    if !normal.is_finite() || !point.is_finite() || !penetration.is_finite() {
        return Err(SimulationError::StateOverflow);
    }
    if penetration < -CONTACT_SLOP_METRES {
        return Ok(None);
    }

    Ok(Some(ContactManifold {
        body,
        other: CandidateTarget::Static(StaticColliderId {
            world_id: body.world_id,
            index: collider_index,
        }),
        normal,
        contact_point: point,
        penetration_depth_m: penetration,
    }))
}

fn sphere_oriented_box_manifold(
    body: BodyId,
    sphere: SphereCollider,
    collider_index: usize,
    oriented_box: OrientedBox,
    center_world: Vec3,
) -> Result<Option<ContactManifold>, SimulationError> {
    let center_relative = center_world - oriented_box.center;
    if !center_relative.is_finite() {
        return Err(SimulationError::StateOverflow);
    }
    let center_local = oriented_box.orientation.inverse_rotate(center_relative);
    if !center_local.is_finite() {
        return Err(SimulationError::StateOverflow);
    }

    let Some(mut manifold) = sphere_aabb_manifold(
        body,
        sphere,
        collider_index,
        -oriented_box.half_extents,
        oriented_box.half_extents,
        center_local,
    )?
    else {
        return Ok(None);
    };

    let world_normal = oriented_box.orientation.rotate(manifold.normal);
    let world_contact =
        oriented_box.center + oriented_box.orientation.rotate(manifold.contact_point);
    if !world_normal.is_finite() || !world_contact.is_finite() {
        return Err(SimulationError::StateOverflow);
    }

    manifold.normal = world_normal;
    manifold.contact_point = world_contact;
    Ok(Some(manifold))
}

fn combined_material(a: Material, b: Material) -> Result<(f64, f64, f64), SimulationError> {
    a.validate()?;
    b.validate()?;

    // The lower restitution avoids amplifying bounce. Geometric-mean friction
    // combines two surface coefficients while preserving mu_dynamic <= mu_static.
    let static_friction = a.static_friction.sqrt() * b.static_friction.sqrt();
    let dynamic_friction = a.dynamic_friction.sqrt() * b.dynamic_friction.sqrt();
    if !static_friction.is_finite() || !dynamic_friction.is_finite() {
        return Err(SimulationError::StateOverflow);
    }

    Ok((
        a.restitution.min(b.restitution),
        static_friction,
        dynamic_friction,
    ))
}

fn candidate_velocity(
    body: BodyId,
    target: CandidateTarget,
    contact_point: Vec3,
    states: &[NextState],
) -> Result<(Vec3, Vec3), SimulationError> {
    let state_a = states
        .get(body.index)
        .ok_or(SimulationError::InvalidBodyId)?;
    let velocity_a = if state_a.angular_velocity == Vec3::ZERO {
        state_a.velocity
    } else {
        let arm_a = contact_point - state_a.position;
        if !arm_a.is_finite() {
            return Err(SimulationError::StateOverflow);
        }
        state_a.velocity + state_a.angular_velocity.cross(arm_a)
    };

    let velocity_b = match target {
        CandidateTarget::Body(other) => {
            let state_b = states
                .get(other.index)
                .ok_or(SimulationError::InvalidBodyId)?;
            if state_b.angular_velocity == Vec3::ZERO {
                state_b.velocity
            } else {
                let arm_b = contact_point - state_b.position;
                if !arm_b.is_finite() {
                    return Err(SimulationError::StateOverflow);
                }
                state_b.velocity + state_b.angular_velocity.cross(arm_b)
            }
        }
        CandidateTarget::Static(_) => Vec3::ZERO,
    };

    if !velocity_a.is_finite() || !velocity_b.is_finite() {
        return Err(SimulationError::StateOverflow);
    }
    Ok((velocity_a, velocity_b))
}

fn effective_inverse_mass(
    contact: &ContactConstraint,
    states: &[NextState],
    direction: Vec3,
) -> Result<f64, SimulationError> {
    let rotational_a = if let Some(inertia) = contact.inverse_inertia_a {
        let state_a = states
            .get(contact.manifold.body.index)
            .ok_or(SimulationError::InvalidBodyId)?;
        let arm_a = contact.manifold.contact_point - state_a.position;
        let angular_axis_a = arm_a.cross(direction);
        let angular_response =
            inertia.inverse_multiply_world(state_a.orientation, angular_axis_a)?;
        let rotational = angular_axis_a.dot(angular_response);
        if !arm_a.is_finite()
            || !angular_axis_a.is_finite()
            || !angular_response.is_finite()
            || !rotational.is_finite()
        {
            return Err(SimulationError::StateOverflow);
        }
        rotational
    } else {
        0.0
    };

    let (inverse_mass_b, rotational_b) = match contact.manifold.other {
        CandidateTarget::Body(body_b) => {
            let state_b = states
                .get(body_b.index)
                .ok_or(SimulationError::InvalidBodyId)?;
            let rotational = if let Some(inertia) = contact.inverse_inertia_b {
                let arm_b = contact.manifold.contact_point - state_b.position;
                let angular_axis_b = arm_b.cross(direction);
                let angular_response =
                    inertia.inverse_multiply_world(state_b.orientation, angular_axis_b)?;
                let value = angular_axis_b.dot(angular_response);
                if !arm_b.is_finite()
                    || !angular_axis_b.is_finite()
                    || !angular_response.is_finite()
                    || !value.is_finite()
                {
                    return Err(SimulationError::StateOverflow);
                }
                value
            } else {
                0.0
            };
            (contact.inverse_mass_b, rotational)
        }
        CandidateTarget::Static(_) => (0.0, 0.0),
    };

    let inverse_effective_mass =
        contact.inverse_mass_a + inverse_mass_b + rotational_a + rotational_b;
    if !rotational_b.is_finite()
        || !inverse_effective_mass.is_finite()
        || inverse_effective_mass <= 0.0
    {
        return Err(SimulationError::StateOverflow);
    }

    Ok(inverse_effective_mass)
}

/// Builds one-point sphere contact constraints in canonical candidate-pair order.
pub(crate) fn build_contacts(
    world_id: u64,
    particles: &[Particle],
    static_colliders: &[StaticCollider],
    next_states: &[NextState],
    pairs: &[CandidatePair],
    contacts: &mut Vec<ContactConstraint>,
    contact_capacity: usize,
) -> Result<(), SimulationError> {
    contacts.clear();

    for pair in pairs.iter().copied() {
        if pair.body.world_id != world_id {
            return Err(SimulationError::InvalidBodyId);
        }

        let particle_a = particles
            .get(pair.body.index)
            .copied()
            .ok_or(SimulationError::InvalidBodyId)?;
        let sphere_a = match particle_a.sphere_collider {
            Some(collider) => collider,
            None => continue,
        };
        let position_a = next_states
            .get(pair.body.index)
            .ok_or(SimulationError::InvalidBodyId)?
            .position;

        let (manifold, material_b, inverse_mass_b, inverse_inertia_b) = match pair.target {
            CandidateTarget::Body(body_b) => {
                if body_b.world_id != world_id || body_b.index <= pair.body.index {
                    return Err(SimulationError::InvalidBodyId);
                }
                let particle_b = particles
                    .get(body_b.index)
                    .copied()
                    .ok_or(SimulationError::InvalidBodyId)?;
                let sphere_b = match particle_b.sphere_collider {
                    Some(collider) => collider,
                    None => continue,
                };
                let position_b = next_states
                    .get(body_b.index)
                    .ok_or(SimulationError::InvalidBodyId)?
                    .position;
                let manifold = sphere_sphere_manifold(
                    pair.body, body_b, sphere_a, sphere_b, position_a, position_b,
                )?;
                let inverse_mass = 1.0 / particle_b.state.mass_kg;
                let inverse_inertia = particle_b.effective_inertia_tensor()?;
                if !inverse_mass.is_finite() {
                    return Err(SimulationError::StateOverflow);
                }
                (manifold, sphere_b.material, inverse_mass, inverse_inertia)
            }
            CandidateTarget::Static(static_id) => {
                if static_id.world_id != world_id {
                    return Err(SimulationError::InvalidStaticColliderId);
                }
                let static_collider = static_colliders
                    .get(static_id.index)
                    .copied()
                    .ok_or(SimulationError::InvalidStaticColliderId)?;
                let manifold = match static_collider {
                    StaticCollider::Plane(plane) => sphere_plane_manifold(
                        pair.body,
                        sphere_a,
                        static_id.index,
                        plane.normal,
                        plane.offset_m,
                        position_a,
                    )?,
                    StaticCollider::Aabb(aabb) => sphere_aabb_manifold(
                        pair.body,
                        sphere_a,
                        static_id.index,
                        aabb.min,
                        aabb.max,
                        position_a,
                    )?,
                    StaticCollider::OrientedBox(oriented_box) => sphere_oriented_box_manifold(
                        pair.body,
                        sphere_a,
                        static_id.index,
                        oriented_box,
                        position_a,
                    )?,
                };
                (manifold, static_collider.material(), 0.0, None)
            }
        };

        let Some(manifold) = manifold else {
            continue;
        };

        let (restitution, static_friction, dynamic_friction) =
            combined_material(sphere_a.material, material_b)?;
        let inverse_mass_a = 1.0 / particle_a.state.mass_kg;
        let inverse_inertia_a = particle_a.effective_inertia_tensor()?;
        if !inverse_mass_a.is_finite() {
            return Err(SimulationError::StateOverflow);
        }

        let (velocity_a, velocity_b) =
            candidate_velocity(pair.body, pair.target, manifold.contact_point, next_states)?;
        let initial_normal_velocity = (velocity_a - velocity_b).dot(manifold.normal);
        if !initial_normal_velocity.is_finite() {
            return Err(SimulationError::StateOverflow);
        }
        let target_normal_velocity =
            if initial_normal_velocity < -RESTITUTION_VELOCITY_THRESHOLD_MPS {
                -restitution * initial_normal_velocity
            } else {
                0.0
            };

        if contacts.len() >= contact_capacity {
            return Err(SimulationError::ContactCapacityExceeded);
        }
        contacts.push(ContactConstraint {
            manifold,
            inverse_mass_a,
            inverse_mass_b,
            inverse_inertia_a,
            inverse_inertia_b,
            static_friction,
            dynamic_friction,
            target_normal_velocity,
            accumulated_normal_impulse: 0.0,
            accumulated_tangent_impulse: Vec3::ZERO,
        });
    }

    Ok(())
}

fn friction_limit(coefficient: f64, normal_impulse: f64) -> f64 {
    let limit = coefficient * normal_impulse;
    if limit.is_finite() {
        limit
    } else {
        f64::MAX
    }
}

fn apply_impulse(
    contact: &ContactConstraint,
    states: &mut [NextState],
    impulse_on_a: Vec3,
    fixed_dt_seconds: f64,
    adjust_tangential_position: bool,
) -> Result<(), SimulationError> {
    if !impulse_on_a.is_finite() {
        return Err(SimulationError::StateOverflow);
    }
    let body_a_index = contact.manifold.body.index;
    let half_dt = 0.5 * fixed_dt_seconds;
    let state_a = states
        .get(body_a_index)
        .copied()
        .ok_or(SimulationError::InvalidBodyId)?;
    let delta_velocity_a = impulse_on_a * contact.inverse_mass_a;
    let delta_angular_velocity_a = if let Some(inertia) = contact.inverse_inertia_a {
        let arm_a = contact.manifold.contact_point - state_a.position;
        if !arm_a.is_finite() {
            return Err(SimulationError::StateOverflow);
        }
        inertia.inverse_multiply_world(state_a.orientation, arm_a.cross(impulse_on_a))?
    } else {
        Vec3::ZERO
    };
    let position_delta_a = if adjust_tangential_position {
        delta_velocity_a * half_dt
    } else {
        Vec3::ZERO
    };
    let next_velocity_a = state_a.velocity + delta_velocity_a;
    let next_angular_velocity_a = state_a.angular_velocity + delta_angular_velocity_a;
    let next_position_a = state_a.position + position_delta_a;
    if !delta_velocity_a.is_finite()
        || !delta_angular_velocity_a.is_finite()
        || !position_delta_a.is_finite()
        || !next_velocity_a.is_finite()
        || !next_angular_velocity_a.is_finite()
        || !next_position_a.is_finite()
    {
        return Err(SimulationError::StateOverflow);
    }
    let next_state_b = match contact.manifold.other {
        CandidateTarget::Body(body_b) => {
            let state_b = states
                .get(body_b.index)
                .copied()
                .ok_or(SimulationError::InvalidBodyId)?;
            let impulse_on_b = -impulse_on_a;
            let delta_velocity_b = impulse_on_b * contact.inverse_mass_b;
            let delta_angular_velocity_b = if let Some(inertia) = contact.inverse_inertia_b {
                let arm_b = contact.manifold.contact_point - state_b.position;
                if !arm_b.is_finite() {
                    return Err(SimulationError::StateOverflow);
                }
                inertia.inverse_multiply_world(state_b.orientation, arm_b.cross(impulse_on_b))?
            } else {
                Vec3::ZERO
            };
            let position_delta_b = if adjust_tangential_position {
                delta_velocity_b * half_dt
            } else {
                Vec3::ZERO
            };
            let next_velocity_b = state_b.velocity + delta_velocity_b;
            let next_angular_velocity_b = state_b.angular_velocity + delta_angular_velocity_b;
            let next_position_b = state_b.position + position_delta_b;
            if !delta_velocity_b.is_finite()
                || !delta_angular_velocity_b.is_finite()
                || !position_delta_b.is_finite()
                || !next_velocity_b.is_finite()
                || !next_angular_velocity_b.is_finite()
                || !next_position_b.is_finite()
            {
                return Err(SimulationError::StateOverflow);
            }
            Some((
                body_b.index,
                next_velocity_b,
                next_angular_velocity_b,
                next_position_b,
            ))
        }
        CandidateTarget::Static(_) => None,
    };
    let state_a = states
        .get_mut(body_a_index)
        .ok_or(SimulationError::InvalidBodyId)?;
    state_a.velocity = next_velocity_a;
    state_a.angular_velocity = next_angular_velocity_a;
    state_a.position = next_position_a;
    if let Some((index_b, velocity_b, angular_velocity_b, position_b)) = next_state_b {
        let state_b = states
            .get_mut(index_b)
            .ok_or(SimulationError::InvalidBodyId)?;
        state_b.velocity = velocity_b;
        state_b.angular_velocity = angular_velocity_b;
        state_b.position = position_b;
    }
    Ok(())
}

/// Runs deterministic projected sequential impulses followed by split position
/// correction. No vector is resized or allocated by this function.
pub(crate) fn solve_contacts(
    contacts: &mut [ContactConstraint],
    states: &mut [NextState],
    fixed_dt_seconds: f64,
) -> Result<(), SimulationError> {
    for _ in 0..CONTACT_SOLVER_ITERATIONS {
        for contact in contacts.iter_mut() {
            let (velocity_a, velocity_b) = candidate_velocity(
                contact.manifold.body,
                contact.manifold.other,
                contact.manifold.contact_point,
                states,
            )?;
            let relative_velocity = velocity_a - velocity_b;
            let normal_velocity = relative_velocity.dot(contact.manifold.normal);
            let inverse_effective_normal =
                effective_inverse_mass(contact, states, contact.manifold.normal)?;
            if !relative_velocity.is_finite()
                || !normal_velocity.is_finite()
                || !inverse_effective_normal.is_finite()
                || inverse_effective_normal <= 0.0
            {
                return Err(SimulationError::StateOverflow);
            }

            // Project the accumulated normal impulse onto the nonnegative ray.
            let delta_normal =
                (contact.target_normal_velocity - normal_velocity) / inverse_effective_normal;
            let next_normal_impulse = (contact.accumulated_normal_impulse + delta_normal).max(0.0);
            if !next_normal_impulse.is_finite() {
                return Err(SimulationError::StateOverflow);
            }
            let applied_normal = next_normal_impulse - contact.accumulated_normal_impulse;
            contact.accumulated_normal_impulse = next_normal_impulse;

            if applied_normal != 0.0 {
                apply_impulse(
                    contact,
                    states,
                    contact.manifold.normal * applied_normal,
                    fixed_dt_seconds,
                    false,
                )?;
            }

            // Re-evaluate tangential velocity after the normal impulse.
            let (velocity_a, velocity_b) = candidate_velocity(
                contact.manifold.body,
                contact.manifold.other,
                contact.manifold.contact_point,
                states,
            )?;
            let relative_velocity = velocity_a - velocity_b;
            let normal_velocity = relative_velocity.dot(contact.manifold.normal);
            let tangent_velocity = relative_velocity - contact.manifold.normal * normal_velocity;
            let tangent_speed = tangent_velocity.length();

            if !tangent_velocity.is_finite() || !tangent_speed.is_finite() {
                return Err(SimulationError::StateOverflow);
            }
            if tangent_speed <= 1.0e-14 || contact.accumulated_normal_impulse <= 0.0 {
                continue;
            }

            let tangent_direction = tangent_velocity / tangent_speed;
            let inverse_effective_tangent =
                effective_inverse_mass(contact, states, tangent_direction)?;
            let unconstrained_delta = tangent_velocity * (-1.0 / inverse_effective_tangent);
            let proposed_tangent = contact.accumulated_tangent_impulse + unconstrained_delta;
            if !unconstrained_delta.is_finite() || !proposed_tangent.is_finite() {
                return Err(SimulationError::StateOverflow);
            }

            let static_limit =
                friction_limit(contact.static_friction, contact.accumulated_normal_impulse);
            let proposed_tangent_magnitude = proposed_tangent.length();
            if !proposed_tangent_magnitude.is_finite() {
                return Err(SimulationError::StateOverflow);
            }
            let mut next_tangent_impulse = if proposed_tangent_magnitude <= static_limit {
                proposed_tangent
            } else {
                // Clamp the accumulated impulse, not only the residual slip.
                // Replacing it with a residual-speed impulse would shrink the
                // accumulated impulse on later PGS passes and cause friction
                // magnitude oscillation on inclined sliding contacts.
                let dynamic_limit =
                    friction_limit(contact.dynamic_friction, contact.accumulated_normal_impulse);
                if proposed_tangent_magnitude > dynamic_limit {
                    proposed_tangent * (dynamic_limit / proposed_tangent_magnitude)
                } else {
                    proposed_tangent
                }
            };
            let proposed_increment = next_tangent_impulse - contact.accumulated_tangent_impulse;
            if proposed_increment.dot(tangent_velocity) > 0.0 {
                // Numerical coupling from other contacts must not make this
                // friction constraint accelerate the current tangential slip.
                next_tangent_impulse = contact.accumulated_tangent_impulse;
            }
            if !next_tangent_impulse.is_finite() {
                return Err(SimulationError::StateOverflow);
            }
            let applied_tangent = next_tangent_impulse - contact.accumulated_tangent_impulse;
            contact.accumulated_tangent_impulse = next_tangent_impulse;

            if applied_tangent != Vec3::ZERO {
                apply_impulse(contact, states, applied_tangent, fixed_dt_seconds, true)?;
            }
        }
    }

    // Split positional correction removes geometric overlap without modifying
    // velocities. It is deliberately separate from the restitution/friction
    // impulse solve and therefore cannot create artificial kinetic bounce.
    for contact in contacts.iter() {
        let penetration = contact.manifold.penetration_depth_m - CONTACT_SLOP_METRES;
        if penetration <= 0.0 {
            continue;
        }

        let inverse_mass_sum = contact.inverse_mass_a + contact.inverse_mass_b;
        if !inverse_mass_sum.is_finite() || inverse_mass_sum <= 0.0 {
            return Err(SimulationError::StateOverflow);
        }
        let correction_magnitude = POSITION_CORRECTION_FRACTION * penetration / inverse_mass_sum;
        let correction = contact.manifold.normal * correction_magnitude;
        if !correction.is_finite() {
            return Err(SimulationError::StateOverflow);
        }

        let index_a = contact.manifold.body.index;
        let current_a = states
            .get(index_a)
            .ok_or(SimulationError::InvalidBodyId)?
            .position;
        let next_a = current_a + correction * contact.inverse_mass_a;
        if !next_a.is_finite() {
            return Err(SimulationError::StateOverflow);
        }

        let next_b = match contact.manifold.other {
            CandidateTarget::Body(body_b) => {
                let current_b = states
                    .get(body_b.index)
                    .ok_or(SimulationError::InvalidBodyId)?
                    .position;
                let candidate_b = current_b - correction * contact.inverse_mass_b;
                if !candidate_b.is_finite() {
                    return Err(SimulationError::StateOverflow);
                }
                Some((body_b.index, candidate_b))
            }
            CandidateTarget::Static(_) => None,
        };

        states
            .get_mut(index_a)
            .ok_or(SimulationError::InvalidBodyId)?
            .position = next_a;
        if let Some((index_b, position_b)) = next_b {
            states
                .get_mut(index_b)
                .ok_or(SimulationError::InvalidBodyId)?
                .position = position_b;
        }
    }

    Ok(())
}
