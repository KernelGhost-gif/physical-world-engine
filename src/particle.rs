use crate::{SphereCollider, Vec3};

/// Stable identifier for a particle within the world that created it.
///
/// Particles are append-only in this increment, so an identifier remains valid
/// for the lifetime of its world. The world tag prevents accidentally using a
/// handle from a different world that happens to contain the same particle slot.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct BodyId {
    pub(crate) world_id: u64,
    pub(crate) index: usize,
}

/// Read-only snapshot of a point-mass particle's physical state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParticleState {
    /// Position in metres.
    pub position: Vec3,
    /// Linear velocity in metres per second.
    pub velocity: Vec3,
    /// Mass in kilograms. Always finite and strictly positive for world-owned state.
    pub mass_kg: f64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Particle {
    pub(crate) state: ParticleState,
    pub(crate) accumulated_force: Vec3,
    pub(crate) sphere_collider: Option<SphereCollider>,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct NextState {
    pub(crate) position: Vec3,
    pub(crate) velocity: Vec3,
}

impl Particle {
    pub(crate) const fn new(state: ParticleState) -> Self {
        Self {
            state,
            accumulated_force: Vec3::ZERO,
            sphere_collider: None,
        }
    }
}
