use std::sync::atomic::{AtomicU64, Ordering};

use crate::{
    error::SimulationError,
    particle::{NextState, Particle},
    BodyId, ParticleState, Vec3,
};

static NEXT_WORLD_ID: AtomicU64 = AtomicU64::new(1);

fn allocate_world_id() -> Result<u64, SimulationError> {
    let mut candidate = NEXT_WORLD_ID.load(Ordering::Relaxed);

    loop {
        let next = candidate
            .checked_add(1)
            .ok_or(SimulationError::WorldIdOverflow)?;

        match NEXT_WORLD_ID.compare_exchange_weak(
            candidate,
            next,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => return Ok(candidate),
            Err(observed) => candidate = observed,
        }
    }
}

/// A deterministic world of independent 3D point masses.
///
/// Every call to [World::step_fixed] advances exactly one configured timestep.
/// Gravity and each particle's accumulated force are treated as constant over
/// that interval. Applied forces are cleared only after the complete world step
/// succeeds.
#[derive(Debug)]
pub struct World {
    world_id: u64,
    fixed_dt_seconds: f64,
    gravity_meters_per_second_squared: Vec3,
    particles: Vec<Particle>,
    next_states: Vec<NextState>,
    step_index: u64,
    elapsed_seconds: f64,
}

impl World {
    /// Creates an empty world with a fixed timestep and uniform gravitational
    /// acceleration.
    ///
    /// The coordinate convention is right-handed XYZ, with +Y upward. SI units
    /// are used throughout. The timestep must be finite and strictly positive.
    pub fn new(
        fixed_dt_seconds: f64,
        gravity_meters_per_second_squared: Vec3,
    ) -> Result<Self, SimulationError> {
        if !fixed_dt_seconds.is_finite() || fixed_dt_seconds <= 0.0 {
            return Err(SimulationError::InvalidTimeStep);
        }
        if !gravity_meters_per_second_squared.is_finite() {
            return Err(SimulationError::NonFiniteGravity);
        }

        let world_id = allocate_world_id()?;

        Ok(Self {
            world_id,
            fixed_dt_seconds,
            gravity_meters_per_second_squared,
            particles: Vec::new(),
            next_states: Vec::new(),
            step_index: 0,
            elapsed_seconds: 0.0,
        })
    }

    /// Adds a point mass and returns its stable world-local identifier.
    ///
    /// The mass must be finite and strictly positive; static or zero-mass
    /// particles are intentionally not part of this first physical model.
    pub fn add_particle(
        &mut self,
        position: Vec3,
        velocity: Vec3,
        mass_kg: f64,
    ) -> Result<BodyId, SimulationError> {
        if !position.is_finite() {
            return Err(SimulationError::NonFinitePosition);
        }
        if !velocity.is_finite() {
            return Err(SimulationError::NonFiniteVelocity);
        }
        if !mass_kg.is_finite() || mass_kg <= 0.0 {
            return Err(SimulationError::InvalidMass);
        }

        // Reserve both vectors before changing their lengths. The simulation
        // hot path can then fill the scratch vector without allocating.
        self.particles
            .try_reserve(1)
            .map_err(|_| SimulationError::AllocationFailed)?;
        self.next_states
            .try_reserve(1)
            .map_err(|_| SimulationError::AllocationFailed)?;

        let id = BodyId {
            world_id: self.world_id,
            index: self.particles.len(),
        };
        let state = ParticleState {
            position,
            velocity,
            mass_kg,
        };
        self.particles.push(Particle::new(state));
        self.next_states.push(NextState::default());

        Ok(id)
    }

    /// Adds a force in newtons to a particle for the next successful fixed step.
    ///
    /// Multiple calls accumulate. A successful step consumes the accumulated
    /// force; a failed step leaves it intact.
    pub fn apply_force(
        &mut self,
        body: BodyId,
        force_newtons: Vec3,
    ) -> Result<(), SimulationError> {
        if !force_newtons.is_finite() {
            return Err(SimulationError::NonFiniteForce);
        }

        if body.world_id != self.world_id {
            return Err(SimulationError::InvalidBodyId);
        }

        let particle = self
            .particles
            .get_mut(body.index)
            .ok_or(SimulationError::InvalidBodyId)?;
        let accumulated_force = particle.accumulated_force + force_newtons;
        if !accumulated_force.is_finite() {
            return Err(SimulationError::ForceOverflow);
        }

        particle.accumulated_force = accumulated_force;
        Ok(())
    }

    /// Returns a copy of a particle's current state, or None for an invalid ID.
    #[must_use]
    pub fn particle(&self, body: BodyId) -> Option<ParticleState> {
        if body.world_id != self.world_id {
            return None;
        }

        self.particles
            .get(body.index)
            .map(|particle| particle.state)
    }

    /// Returns the number of particles in the world.
    #[must_use]
    pub fn len(&self) -> usize {
        self.particles.len()
    }

    /// Returns true when the world contains no particles.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.particles.is_empty()
    }

    /// Returns the configured fixed timestep in seconds.
    #[must_use]
    pub const fn fixed_dt_seconds(&self) -> f64 {
        self.fixed_dt_seconds
    }

    /// Returns the number of successfully completed fixed steps.
    #[must_use]
    pub const fn step_index(&self) -> u64 {
        self.step_index
    }

    /// Returns elapsed simulation time in seconds.
    #[must_use]
    pub const fn elapsed_seconds(&self) -> f64 {
        self.elapsed_seconds
    }

    /// Advances every particle by exactly one fixed timestep.
    ///
    /// For constant acceleration over a step, the update is the closed-form
    /// solution of Newton's equation:
    ///
    /// a = g + F / m
    ///
    /// x_next = x + v * h + 0.5 * a * h * h
    ///
    /// v_next = v + a * h
    ///
    /// All candidate states and clock values are validated before any live
    /// particle is modified. The reusable scratch buffer is sized by
    /// add_particle, so this method performs no heap allocations after setup.
    pub fn step_fixed(&mut self) -> Result<(), SimulationError> {
        let next_step_index = self
            .step_index
            .checked_add(1)
            .ok_or(SimulationError::StepCounterOverflow)?;
        let next_elapsed_seconds = self.elapsed_seconds + self.fixed_dt_seconds;
        if !next_elapsed_seconds.is_finite() {
            return Err(SimulationError::TimeOverflow);
        }

        let half_dt = 0.5 * self.fixed_dt_seconds;

        for (index, particle) in self.particles.iter().enumerate() {
            let acceleration = self.gravity_meters_per_second_squared
                + particle.accumulated_force / particle.state.mass_kg;
            if !acceleration.is_finite() {
                return Err(SimulationError::StateOverflow);
            }

            // Choose the multiplication order to avoid avoidable intermediate
            // overflow or underflow. With h <= 1 both factors reduce magnitude;
            // with h > 1, any overflow in the first product also overflows the
            // final product because the remaining factor is greater than one.
            let acceleration_displacement = if self.fixed_dt_seconds <= 1.0 {
                acceleration * self.fixed_dt_seconds * half_dt
            } else {
                acceleration * half_dt * self.fixed_dt_seconds
            };
            let next_position = particle.state.position
                + particle.state.velocity * self.fixed_dt_seconds
                + acceleration_displacement;
            let next_velocity = particle.state.velocity + acceleration * self.fixed_dt_seconds;

            if !next_position.is_finite() || !next_velocity.is_finite() {
                return Err(SimulationError::StateOverflow);
            }

            self.next_states[index] = NextState {
                position: next_position,
                velocity: next_velocity,
            };
        }

        // Commit only after every particle has passed validation. No operation
        // in this loop allocates or can fail.
        for (particle, next_state) in self.particles.iter_mut().zip(self.next_states.iter()) {
            particle.state.position = next_state.position;
            particle.state.velocity = next_state.velocity;
            particle.accumulated_force = Vec3::ZERO;
        }

        self.step_index = next_step_index;
        self.elapsed_seconds = next_elapsed_seconds;
        Ok(())
    }
}
