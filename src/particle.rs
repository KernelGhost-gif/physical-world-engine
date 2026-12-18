use crate::{InertiaTensor, Quaternion, SimulationError, SphereCollider, Vec3};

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
    pub(crate) orientation: Quaternion,
    pub(crate) angular_velocity: Vec3,
    pub(crate) local_inertia_tensor: Option<InertiaTensor>,
    pub(crate) rotational_dynamics_enabled: bool,
    pub(crate) accumulated_force: Vec3,
    pub(crate) accumulated_torque: Vec3,
    pub(crate) sphere_collider: Option<SphereCollider>,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct NextState {
    pub(crate) position: Vec3,
    pub(crate) velocity: Vec3,
    pub(crate) orientation: Quaternion,
    pub(crate) angular_velocity: Vec3,
}

impl Particle {
    pub(crate) const fn new(state: ParticleState) -> Self {
        Self {
            state,
            orientation: Quaternion::IDENTITY,
            angular_velocity: Vec3::ZERO,
            local_inertia_tensor: None,
            rotational_dynamics_enabled: false,
            accumulated_force: Vec3::ZERO,
            accumulated_torque: Vec3::ZERO,
            sphere_collider: None,
        }
    }

    /// Returns the configured body-space inertia tensor, deriving the
    /// isotropic solid-sphere tensor for legacy spherical rotational bodies.
    pub(crate) fn configured_inertia_tensor(
        self,
    ) -> Result<Option<InertiaTensor>, SimulationError> {
        if let Some(inertia) = self.local_inertia_tensor {
            return Ok(Some(inertia));
        }
        let Some(collider) = self.sphere_collider else {
            return Ok(None);
        };
        // Only the moment itself is needed to construct the tensor. Its
        // reciprocal may overflow for extremely small bodies; that should
        // fail only when a nonzero angular response actually needs it.
        let moment = 0.4 * self.state.mass_kg * collider.radius_m * collider.radius_m;
        if !moment.is_finite() || moment <= 0.0 {
            return Err(SimulationError::StateOverflow);
        }
        Ok(Some(InertiaTensor::diagonal(moment, moment, moment)?))
    }

    /// Returns the configured inertia only when rotational dynamics are enabled.
    pub(crate) fn effective_inertia_tensor(self) -> Result<Option<InertiaTensor>, SimulationError> {
        if self.rotational_dynamics_enabled {
            self.configured_inertia_tensor()
        } else {
            Ok(None)
        }
    }
}

/// Returns the solid-sphere moment of inertia and its reciprocal.
///
/// The engine currently assigns rotational degrees of freedom only to
/// spherical colliders. Both values must be representable as positive finite
/// f64 values so integration and contact effective-mass calculations remain
/// well-defined.
pub(crate) fn sphere_inertia(mass_kg: f64, radius_m: f64) -> Result<(f64, f64), SimulationError> {
    let moment = 0.4 * mass_kg * radius_m * radius_m;
    if !moment.is_finite() || moment <= 0.0 {
        return Err(SimulationError::StateOverflow);
    }

    let inverse = 1.0 / moment;
    if !inverse.is_finite() || inverse <= 0.0 {
        return Err(SimulationError::StateOverflow);
    }

    Ok((moment, inverse))
}
