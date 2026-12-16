use std::sync::atomic::{AtomicU64, Ordering};

use crate::{
    broadphase::{generate_candidates, CandidatePair, Proxy},
    collider::{SphereCollider, StaticAabb, StaticCollider, StaticColliderId, StaticPlane},
    contact::{build_contacts, solve_contacts, ContactConstraint, ContactManifold},
    error::SimulationError,
    particle::{NextState, Particle},
    scene::{CoordinateConvention, SceneSpec, StaticColliderSpec, SCENE_SCHEMA_VERSION},
    BodyId, ParticleState, Vec3,
};

/// Default fixed capacity for broad-phase candidate pairs and contact constraints.
pub const DEFAULT_CONTACT_PAIR_CAPACITY: usize = 4_096;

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

/// A deterministic world of interacting 3D point masses.
///
/// The world applies a uniform external acceleration, optional Newtonian
/// pairwise gravity, and one-step forces accumulated with World::apply_force.
/// Each call to World::step_fixed advances exactly one configured timestep.
#[derive(Debug)]
pub struct World {
    world_id: u64,
    fixed_dt_seconds: f64,
    gravity_meters_per_second_squared: Vec3,
    gravitational_constant_m3_per_kg_s2: f64,
    softening_length_m: f64,
    particles: Vec<Particle>,
    next_states: Vec<NextState>,
    current_accelerations: Vec<Vec3>,
    next_accelerations: Vec<Vec3>,
    static_colliders: Vec<StaticCollider>,
    proxies: Vec<Proxy>,
    candidate_pairs: Vec<CandidatePair>,
    contacts: Vec<ContactConstraint>,
    contact_pair_capacity: usize,
    step_index: u64,
    elapsed_seconds: f64,
}

impl World {
    /// Creates an empty world with a fixed timestep and uniform acceleration.
    ///
    /// The coordinate convention is right-handed XYZ, with +Y upward. SI units
    /// are used throughout. The timestep must be finite and strictly positive.
    /// Pairwise gravity is disabled by default, preserving the original
    /// constant-acceleration world behavior.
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
            gravitational_constant_m3_per_kg_s2: 0.0,
            softening_length_m: 0.0,
            particles: Vec::new(),
            next_states: Vec::new(),
            current_accelerations: Vec::new(),
            next_accelerations: Vec::new(),
            static_colliders: Vec::new(),
            proxies: Vec::new(),
            candidate_pairs: Vec::new(),
            contacts: Vec::new(),
            contact_pair_capacity: 0,
            step_index: 0,
            elapsed_seconds: 0.0,
        })
    }

    /// Enables or configures Newtonian pairwise gravity.
    ///
    /// For particles i and j, the acceleration contribution is
    ///
    /// G * m_j * (x_j - x_i) / (|x_j - x_i|^2 + epsilon^2)^(3/2).
    ///
    /// softening_length_m is the Plummer softening length. A zero value gives
    /// the unsoftened inverse-square law; in that mode, coincident particles
    /// cause a step error rather than a division by zero. A zero gravitational
    /// constant disables pairwise interactions. The configuration is changed
    /// only when both parameters pass validation.
    pub fn set_pairwise_gravity(
        &mut self,
        gravitational_constant_m3_per_kg_s2: f64,
        softening_length_m: f64,
    ) -> Result<(), SimulationError> {
        if !gravitational_constant_m3_per_kg_s2.is_finite()
            || gravitational_constant_m3_per_kg_s2 < 0.0
        {
            return Err(SimulationError::InvalidGravitationalConstant);
        }
        if !softening_length_m.is_finite() || softening_length_m < 0.0 {
            return Err(SimulationError::InvalidSofteningLength);
        }

        self.gravitational_constant_m3_per_kg_s2 = gravitational_constant_m3_per_kg_s2;
        self.softening_length_m = softening_length_m;
        Ok(())
    }

    /// Returns the configured Newtonian gravitational constant.
    #[must_use]
    pub const fn gravitational_constant_m3_per_kg_s2(&self) -> f64 {
        self.gravitational_constant_m3_per_kg_s2
    }

    /// Returns the configured Plummer softening length in metres.
    #[must_use]
    pub const fn softening_length_m(&self) -> f64 {
        self.softening_length_m
    }

    /// Adds a point mass and returns its stable world-local identifier.
    ///
    /// The mass must be finite and strictly positive; static or zero-mass
    /// particles are intentionally not part of this physical model.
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

        // Reserve every hot-step buffer before changing any vector length.
        // step_fixed can then use all four arrays without growing a collection.
        self.particles
            .try_reserve(1)
            .map_err(|_| SimulationError::AllocationFailed)?;
        self.next_states
            .try_reserve(1)
            .map_err(|_| SimulationError::AllocationFailed)?;
        self.current_accelerations
            .try_reserve(1)
            .map_err(|_| SimulationError::AllocationFailed)?;
        self.next_accelerations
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
        self.current_accelerations.push(Vec3::ZERO);
        self.next_accelerations.push(Vec3::ZERO);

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


    /// Reserves the maximum number of broad-phase candidates and contact
    /// constraints that may be stored during one step.
    ///
    /// This is a setup-time operation. The simulation step never grows these
    /// buffers; if the actual candidate count exceeds this capacity, the step
    /// fails transactionally with ContactCapacityExceeded.
    pub fn reserve_contact_pair_capacity(
        &mut self,
        capacity: usize,
    ) -> Result<(), SimulationError> {
        if capacity == 0 {
            return Err(SimulationError::InvalidContactCapacity);
        }
        let target = capacity.max(self.contact_pair_capacity);

        self.candidate_pairs.clear();
        self.contacts.clear();

        self.candidate_pairs
            .try_reserve(target)
            .map_err(|_| SimulationError::AllocationFailed)?;
        self.contacts
            .try_reserve(target)
            .map_err(|_| SimulationError::AllocationFailed)?;

        self.contact_pair_capacity = target;
        Ok(())
    }

    /// Returns the configured maximum candidate-pair/contact capacity.
    #[must_use]
    pub const fn contact_pair_capacity(&self) -> usize {
        self.contact_pair_capacity
    }

    fn ensure_proxy_capacity(&mut self, required: usize) -> Result<(), SimulationError> {
        if required > self.proxies.capacity() {
            let additional = required.saturating_sub(self.proxies.len());
            self.proxies
                .try_reserve(additional)
                .map_err(|_| SimulationError::AllocationFailed)?;
        }
        Ok(())
    }

    fn ensure_contact_capacity_initialized(&mut self) -> Result<(), SimulationError> {
        if self.contact_pair_capacity == 0 {
            self.reserve_contact_pair_capacity(DEFAULT_CONTACT_PAIR_CAPACITY)?;
        }
        Ok(())
    }

    /// Attaches or replaces a validated dynamic sphere collider on a body.
    ///
    /// Bodies without a sphere collider remain point masses and are not
    /// modified by contact generation or resolution.
    pub fn add_sphere_collider(
        &mut self,
        body: BodyId,
        collider: SphereCollider,
    ) -> Result<(), SimulationError> {
        collider.validate()?;
        if body.world_id != self.world_id {
            return Err(SimulationError::InvalidBodyId);
        }

        let was_collidable = self
            .particles
            .get(body.index)
            .ok_or(SimulationError::InvalidBodyId)?
            .sphere_collider
            .is_some();

        self.ensure_contact_capacity_initialized()?;
        let dynamic_count = self
            .particles
            .iter()
            .filter(|particle| particle.sphere_collider.is_some())
            .count();
        let required_dynamic = if was_collidable {
            dynamic_count
        } else {
            dynamic_count + 1
        };
        let required_proxies = required_dynamic + self.static_colliders.len();
        self.ensure_proxy_capacity(required_proxies)?;

        self.particles
            .get_mut(body.index)
            .ok_or(SimulationError::InvalidBodyId)?
            .sphere_collider = Some(collider);
        Ok(())
    }

    /// Adds an immovable infinite plane and returns its world-local identifier.
    pub fn add_static_plane(
        &mut self,
        plane: StaticPlane,
    ) -> Result<StaticColliderId, SimulationError> {
        plane.validate()?;
        self.add_static_collider(StaticCollider::Plane(plane))
    }

    /// Adds an immovable axis-aligned box and returns its world-local identifier.
    pub fn add_static_aabb(
        &mut self,
        aabb: StaticAabb,
    ) -> Result<StaticColliderId, SimulationError> {
        aabb.validate()?;
        self.add_static_collider(StaticCollider::Aabb(aabb))
    }

    fn add_static_collider(
        &mut self,
        collider: StaticCollider,
    ) -> Result<StaticColliderId, SimulationError> {
        self.ensure_contact_capacity_initialized()?;
        self.static_colliders
            .try_reserve(1)
            .map_err(|_| SimulationError::AllocationFailed)?;

        let dynamic_count = self
            .particles
            .iter()
            .filter(|particle| particle.sphere_collider.is_some())
            .count();
        let required_proxies = dynamic_count + self.static_colliders.len() + 1;
        self.ensure_proxy_capacity(required_proxies)?;

        let id = StaticColliderId {
            world_id: self.world_id,
            index: self.static_colliders.len(),
        };
        self.static_colliders.push(collider);
        Ok(id)
    }

    /// Returns a static collider by its world-local identifier.
    #[must_use]
    pub fn static_collider(&self, id: StaticColliderId) -> Option<StaticCollider> {
        if id.world_id != self.world_id {
            return None;
        }
        self.static_colliders.get(id.index).copied()
    }

    /// Rebuilds and returns the current-position broad-phase candidates.
    ///
    /// This diagnostic/setup interface does not advance simulation state. The
    /// returned slice is canonical and remains valid until the next mutable
    /// operation on this World.
    pub fn broad_phase_candidates(
        &mut self,
    ) -> Result<&[CandidatePair], SimulationError> {
        generate_candidates(
            self.world_id,
            &self.particles,
            &self.static_colliders,
            &self.next_states,
            false,
            &mut self.proxies,
            &mut self.candidate_pairs,
        )?;
        Ok(&self.candidate_pairs)
    }

    /// Iterates over the contact manifolds produced by the last successful step.
    #[must_use]
    pub fn contact_manifolds(&self) -> impl Iterator<Item = &ContactManifold> {
        self.contacts.iter().map(|contact| &contact.manifold)
    }

    /// Constructs a complete world from the versioned video-reconstruction
    /// handoff. All validation occurs on a temporary world; an error returns no
    /// partially initialized world.
    pub fn from_scene(scene: &SceneSpec) -> Result<Self, SimulationError> {
        if scene.schema_version != SCENE_SCHEMA_VERSION {
            return Err(SimulationError::UnsupportedSceneVersion);
        }
        if scene.coordinate_convention != CoordinateConvention::RightHandedYUpMetres {
            return Err(SimulationError::UnsupportedCoordinateConvention);
        }
        if scene.contact_pair_capacity == 0 {
            return Err(SimulationError::InvalidContactCapacity);
        }

        let mut world = Self::new(
            scene.fixed_dt_seconds,
            scene.gravity_meters_per_second_squared,
        )?;
        world.reserve_contact_pair_capacity(scene.contact_pair_capacity)?;

        if let Some(pairwise) = scene.pairwise_gravity {
            world.set_pairwise_gravity(
                pairwise.gravitational_constant_m3_per_kg_s2,
                pairwise.softening_length_m,
            )?;
        }

        for collider in scene.static_colliders.iter().copied() {
            match collider {
                StaticColliderSpec::Plane {
                    normal,
                    offset_m,
                    material,
                } => {
                    let plane = StaticPlane::new(normal, offset_m, material)?;
                    world.add_static_plane(plane)?;
                }
                StaticColliderSpec::Aabb { min, max, material } => {
                    let aabb = StaticAabb::new(min, max, material)?;
                    world.add_static_aabb(aabb)?;
                }
            }
        }

        for body in scene.bodies.iter().copied() {
            let id = world.add_particle(body.position, body.velocity, body.mass_kg)?;
            if let Some(collider) = body.collider {
                world.add_sphere_collider(id, collider)?;
            }
        }

        Ok(world)
    }

    /// Returns the total linear momentum in kilogram metres per second.
    pub fn total_linear_momentum_kg_m_per_s(&self) -> Result<Vec3, SimulationError> {
        let mut momentum = Vec3::ZERO;

        for particle in &self.particles {
            let particle_momentum = particle.state.velocity * particle.state.mass_kg;
            let next_momentum = momentum + particle_momentum;
            if !particle_momentum.is_finite() || !next_momentum.is_finite() {
                return Err(SimulationError::StateOverflow);
            }
            momentum = next_momentum;
        }

        Ok(momentum)
    }

    /// Returns kinetic plus potential mechanical energy in joules.
    ///
    /// The potential includes the configured uniform acceleration field and
    /// Plummer-softened pairwise gravity. Accumulated one-step forces are not
    /// included; use this diagnostic between steps when no such forces are
    /// pending. A non-finite result or an unsoftened coincident pair is an error.
    pub fn total_energy_joules(&self) -> Result<f64, SimulationError> {
        let mut total_energy = 0.0;

        for particle in &self.particles {
            let state = particle.state;
            let speed = state.velocity.length();
            let kinetic_energy = 0.5 * state.mass_kg * speed * speed;
            let external_potential =
                -state.mass_kg * self.gravity_meters_per_second_squared.dot(state.position);

            if !speed.is_finite() || !kinetic_energy.is_finite() || !external_potential.is_finite()
            {
                return Err(SimulationError::StateOverflow);
            }

            total_energy += kinetic_energy + external_potential;
            if !total_energy.is_finite() {
                return Err(SimulationError::StateOverflow);
            }
        }

        if self.gravitational_constant_m3_per_kg_s2 > 0.0 {
            for i in 0..self.particles.len() {
                for j in (i + 1)..self.particles.len() {
                    let displacement =
                        self.particles[j].state.position - self.particles[i].state.position;
                    if !displacement.is_finite() {
                        return Err(SimulationError::StateOverflow);
                    }

                    let distance = displacement.length().hypot(self.softening_length_m);
                    if !distance.is_finite() {
                        return Err(SimulationError::StateOverflow);
                    }
                    if distance == 0.0 {
                        return Err(SimulationError::SingularGravityPair);
                    }

                    let inverse_distance = 1.0 / distance;
                    if !inverse_distance.is_finite() {
                        return Err(SimulationError::StateOverflow);
                    }

                    let pair_potential = -Self::scaled_product_four([
                        self.gravitational_constant_m3_per_kg_s2,
                        self.particles[i].state.mass_kg,
                        self.particles[j].state.mass_kg,
                        inverse_distance,
                    ]);
                    if !pair_potential.is_finite() {
                        return Err(SimulationError::StateOverflow);
                    }

                    total_energy += pair_potential;
                    if !total_energy.is_finite() {
                        return Err(SimulationError::StateOverflow);
                    }
                }
            }
        }

        Ok(total_energy)
    }

    /// Advances the world by one configured fixed timestep.
    ///
    /// This is an alias for step_fixed and preserves the fixed-step clock
    /// contract. A timestep cannot be changed through this method.
    pub fn step(&mut self) -> Result<(), SimulationError> {
        self.step_fixed()
    }

    /// Advances every particle by exactly one fixed timestep using velocity Verlet.
    ///
    /// Acceleration is evaluated at the current positions, candidate positions
    /// are advanced with x' = x + v*h + 0.5*a*h^2, and acceleration is
    /// reevaluated at those candidate positions before applying
    /// v' = v + 0.5*(a + a')*h. Uniform acceleration and each accumulated
    /// one-step force are held constant over this step.
    ///
    /// All candidate positions, velocities, accelerations, and clock values are
    /// validated before any live particle is modified. Scratch arrays are sized
    /// by add_particle, so this method performs no heap allocations after setup.
    /// Pairwise gravity uses fixed i < j traversal and therefore a stable
    /// floating-point accumulation order for a given particle insertion order.
    pub fn step_fixed(&mut self) -> Result<(), SimulationError> {
        let next_step_index = self
            .step_index
            .checked_add(1)
            .ok_or(SimulationError::StepCounterOverflow)?;
        let next_elapsed_seconds = self.elapsed_seconds + self.fixed_dt_seconds;
        if !next_elapsed_seconds.is_finite() {
            return Err(SimulationError::TimeOverflow);
        }

        Self::calculate_accelerations(
            self.gravity_meters_per_second_squared,
            self.gravitational_constant_m3_per_kg_s2,
            self.softening_length_m,
            &self.particles,
            &self.next_states,
            false,
            &mut self.current_accelerations,
        )?;

        let half_dt = 0.5 * self.fixed_dt_seconds;

        // First half of velocity Verlet: produce candidate positions only.
        for index in 0..self.particles.len() {
            let particle = self.particles[index];
            let acceleration = self.current_accelerations[index];
            let acceleration_displacement = if self.fixed_dt_seconds <= 1.0 {
                acceleration * self.fixed_dt_seconds * half_dt
            } else {
                acceleration * half_dt * self.fixed_dt_seconds
            };
            let next_position = particle.state.position
                + particle.state.velocity * self.fixed_dt_seconds
                + acceleration_displacement;

            if !acceleration_displacement.is_finite() || !next_position.is_finite() {
                return Err(SimulationError::StateOverflow);
            }

            self.next_states[index].position = next_position;
        }

        // Evaluate the force field at candidate positions. The per-step applied
        // forces remain unchanged until the complete step is committed.
        Self::calculate_accelerations(
            self.gravity_meters_per_second_squared,
            self.gravitational_constant_m3_per_kg_s2,
            self.softening_length_m,
            &self.particles,
            &self.next_states,
            true,
            &mut self.next_accelerations,
        )?;

        // Second half of velocity Verlet: complete candidate velocities.
        for index in 0..self.particles.len() {
            let particle = self.particles[index];
            let average_acceleration = Self::average_vectors(
                self.current_accelerations[index],
                self.next_accelerations[index],
            );
            let next_velocity =
                particle.state.velocity + average_acceleration * self.fixed_dt_seconds;

            if !average_acceleration.is_finite() || !next_velocity.is_finite() {
                return Err(SimulationError::StateOverflow);
            }

            self.next_states[index].velocity = next_velocity;
        }

        // Contacts operate only on candidate states. A failure in broad-phase,
        // narrow-phase, impulse solving, or positional correction therefore
        // leaves all live particle state and pending forces untouched.
        let has_sphere_colliders = self
            .particles
            .iter()
            .any(|particle| particle.sphere_collider.is_some());
        if has_sphere_colliders {
            generate_candidates(
                self.world_id,
                &self.particles,
                &self.static_colliders,
                &self.next_states,
                true,
                &mut self.proxies,
                &mut self.candidate_pairs,
            )?;
            build_contacts(
                self.world_id,
                &self.particles,
                &self.static_colliders,
                &self.next_states,
                &self.candidate_pairs,
                &mut self.contacts,
            )?;
            solve_contacts(
                &mut self.contacts,
                &mut self.next_states,
                self.fixed_dt_seconds,
            )?;
        } else {
            self.candidate_pairs.clear();
            self.contacts.clear();
        }

        // Commit only after every candidate has passed validation. No operation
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

    fn process_contacts(&mut self) -> Result<(), SimulationError> {
        let has_sphere_colliders = self
            .particles
            .iter()
            .any(|particle| particle.sphere_collider.is_some());
        if !has_sphere_colliders {
            self.candidate_pairs.clear();
            self.contacts.clear();
            return Ok(());
        }

        generate_candidates(
            self.world_id,
            &self.particles,
            &self.static_colliders,
            &self.next_states,
            true,
            &mut self.proxies,
            &mut self.candidate_pairs,
        )?;
        build_contacts(
            self.world_id,
            &self.particles,
            &self.static_colliders,
            &self.next_states,
            &self.candidate_pairs,
            &mut self.contacts,
        )?;
        solve_contacts(
            &mut self.contacts,
            &mut self.next_states,
            self.fixed_dt_seconds,
        )
    }

    fn calculate_accelerations(
        uniform_acceleration: Vec3,
        gravitational_constant_m3_per_kg_s2: f64,
        softening_length_m: f64,
        particles: &[Particle],
        next_states: &[NextState],
        candidate_positions: bool,
        output: &mut [Vec3],
    ) -> Result<(), SimulationError> {
        debug_assert_eq!(particles.len(), next_states.len());
        debug_assert_eq!(particles.len(), output.len());

        for (index, particle) in particles.iter().enumerate() {
            let acceleration =
                uniform_acceleration + particle.accumulated_force / particle.state.mass_kg;
            if !acceleration.is_finite() {
                return Err(SimulationError::StateOverflow);
            }
            output[index] = acceleration;
        }

        if gravitational_constant_m3_per_kg_s2 == 0.0 || particles.len() < 2 {
            return Ok(());
        }

        // Newton's third law is applied pairwise. Both contributions are
        // accumulated from the same displacement in a fixed i<j order.
        for i in 0..particles.len() {
            for j in (i + 1)..particles.len() {
                let position_i = Self::position_at(i, candidate_positions, particles, next_states);
                let position_j = Self::position_at(j, candidate_positions, particles, next_states);
                let displacement = position_j - position_i;

                if !displacement.is_finite() {
                    return Err(SimulationError::StateOverflow);
                }
                if displacement == Vec3::ZERO {
                    if softening_length_m == 0.0 {
                        return Err(SimulationError::SingularGravityPair);
                    }
                    // The gradient of the softened potential is exactly zero
                    // at zero displacement, so no pair contribution is needed.
                    continue;
                }

                // hypot avoids squaring large finite coordinates. This is the
                // Plummer radius R = sqrt(|r|^2 + epsilon^2).
                let softened_distance = displacement.length().hypot(softening_length_m);
                if !softened_distance.is_finite() || softened_distance <= 0.0 {
                    return Err(SimulationError::StateOverflow);
                }

                let inverse_distance = 1.0 / softened_distance;
                if !inverse_distance.is_finite() {
                    return Err(SimulationError::StateOverflow);
                }

                let acceleration_i_scale = Self::scaled_product_four([
                    gravitational_constant_m3_per_kg_s2,
                    particles[j].state.mass_kg,
                    inverse_distance,
                    inverse_distance,
                ]);
                let acceleration_j_scale = Self::scaled_product_four([
                    gravitational_constant_m3_per_kg_s2,
                    particles[i].state.mass_kg,
                    inverse_distance,
                    inverse_distance,
                ]);
                if !acceleration_i_scale.is_finite() || !acceleration_j_scale.is_finite() {
                    return Err(SimulationError::StateOverflow);
                }

                let direction = displacement / softened_distance;
                let acceleration_i = direction * acceleration_i_scale;
                let acceleration_j = direction * acceleration_j_scale;
                let updated_i = output[i] + acceleration_i;
                let updated_j = output[j] - acceleration_j;

                if !direction.is_finite()
                    || !acceleration_i.is_finite()
                    || !acceleration_j.is_finite()
                    || !updated_i.is_finite()
                    || !updated_j.is_finite()
                {
                    return Err(SimulationError::StateOverflow);
                }

                output[i] = updated_i;
                output[j] = updated_j;
            }
        }

        Ok(())
    }

    fn position_at(
        index: usize,
        candidate_positions: bool,
        particles: &[Particle],
        next_states: &[NextState],
    ) -> Vec3 {
        if candidate_positions {
            next_states[index].position
        } else {
            particles[index].state.position
        }
    }

    // For same-sign inputs, subtracting first keeps the average in range and
    // preserves equal subnormal values. Opposite-sign inputs are halved before
    // addition to avoid overflow in their sum.
    fn average_component(left: f64, right: f64) -> f64 {
        if left.is_sign_positive() == right.is_sign_positive() {
            left + (right - left) * 0.5
        } else {
            left * 0.5 + right * 0.5
        }
    }

    fn average_vectors(left: Vec3, right: Vec3) -> Vec3 {
        Vec3::new(
            Self::average_component(left.x, right.x),
            Self::average_component(left.y, right.y),
            Self::average_component(left.z, right.z),
        )
    }

    // Multiplying the smallest factor by the largest first prevents avoidable
    // intermediate overflow/underflow in positive four-factor products such as
    // G*m/r^2 and G*m_i*m_j/r. The final result is still checked by each caller.
    fn scaled_product_four(mut factors: [f64; 4]) -> f64 {
        for index in 1..factors.len() {
            let value = factors[index];
            let mut insertion_index = index;
            while insertion_index > 0 && factors[insertion_index - 1] > value {
                factors[insertion_index] = factors[insertion_index - 1];
                insertion_index -= 1;
            }
            factors[insertion_index] = value;
        }

        (factors[0] * factors[3]) * (factors[1] * factors[2])
    }
}
