use std::sync::atomic::{AtomicU64, Ordering};

use crate::{
    broadphase::{generate_candidates, BroadPhaseConfig, CandidatePair, Proxy},
    collider::{
        OrientedBox, SphereCollider, StaticAabb, StaticCollider, StaticColliderId, StaticPlane,
    },
    contact::{build_contacts, solve_contacts, ContactConstraint, ContactManifold},
    error::SimulationError,
    particle::{sphere_inertia, NextState, Particle},
    scene::{CoordinateConvention, SceneSpec, StaticColliderSpec, SCENE_SCHEMA_VERSION},
    BodyId, InertiaTensor, ParticleState, Quaternion, Vec3,
};

/// Default fixed capacity for broad-phase candidate pairs and contact constraints.
pub const DEFAULT_CONTACT_PAIR_CAPACITY: usize = 4_096;

/// Maximum accepted internal collision substeps in one public fixed step.
pub const MAX_COLLISION_SUBSTEPS: usize = 256;

const MAX_COLLISION_SUBSTEP_RETRIES: usize = 16;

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
    working_particles: Vec<Particle>,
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
            working_particles: Vec::new(),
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
        self.working_particles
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
        let particle = Particle::new(state);
        self.particles.push(particle);
        self.working_particles.push(particle);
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

    /// Enables spherical rotational dynamics for a body.
    ///
    /// Enabled bodies participate in rotational contact effective mass, so
    /// tangential contact impulses can generate spin. Bodies remain
    /// translation-only by default to preserve the established contact model.
    pub fn enable_rotational_dynamics(&mut self, body: BodyId) -> Result<(), SimulationError> {
        if body.world_id != self.world_id {
            return Err(SimulationError::InvalidBodyId);
        }

        let particle = self
            .particles
            .get_mut(body.index)
            .ok_or(SimulationError::InvalidBodyId)?;
        if particle.local_inertia_tensor.is_none() && particle.sphere_collider.is_none() {
            return Err(SimulationError::RotationalDynamicsRequiresSphereCollider);
        }
        particle.rotational_dynamics_enabled = true;
        Ok(())
    }

    /// Adds a world-space torque in newton metres for the next successful
    /// fixed step. Multiple calls accumulate; a failed step retains the torque.
    /// Applying torque enables rotational dynamics on the spherical body.
    pub fn apply_torque(
        &mut self,
        body: BodyId,
        torque_newton_metres: Vec3,
    ) -> Result<(), SimulationError> {
        if !torque_newton_metres.is_finite() {
            return Err(SimulationError::NonFiniteTorque);
        }
        if body.world_id != self.world_id {
            return Err(SimulationError::InvalidBodyId);
        }

        let particle = self
            .particles
            .get_mut(body.index)
            .ok_or(SimulationError::InvalidBodyId)?;
        if particle.local_inertia_tensor.is_none() && particle.sphere_collider.is_none() {
            return Err(SimulationError::RotationalDynamicsRequiresSphereCollider);
        }
        if torque_newton_metres != Vec3::ZERO {
            particle
                .configured_inertia_tensor()?
                .ok_or(SimulationError::RotationalDynamicsRequiresSphereCollider)?;
        }

        let accumulated_torque = particle.accumulated_torque + torque_newton_metres;
        if !accumulated_torque.is_finite() {
            return Err(SimulationError::TorqueOverflow);
        }
        particle.accumulated_torque = accumulated_torque;
        particle.rotational_dynamics_enabled = true;
        Ok(())
    }

    /// Sets a spherical body's angular velocity in world radians per second.
    pub fn set_angular_velocity(
        &mut self,
        body: BodyId,
        angular_velocity_radians_per_second: Vec3,
    ) -> Result<(), SimulationError> {
        if !angular_velocity_radians_per_second.is_finite() {
            return Err(SimulationError::NonFiniteAngularVelocity);
        }
        if body.world_id != self.world_id {
            return Err(SimulationError::InvalidBodyId);
        }

        let particle = self
            .particles
            .get_mut(body.index)
            .ok_or(SimulationError::InvalidBodyId)?;
        if particle.local_inertia_tensor.is_none() && particle.sphere_collider.is_none() {
            return Err(SimulationError::RotationalDynamicsRequiresSphereCollider);
        }
        if angular_velocity_radians_per_second != Vec3::ZERO {
            particle
                .configured_inertia_tensor()?
                .ok_or(SimulationError::RotationalDynamicsRequiresSphereCollider)?;
        }
        particle.angular_velocity = angular_velocity_radians_per_second;
        particle.rotational_dynamics_enabled = true;
        Ok(())
    }

    /// Sets a body's validated body-space inertia tensor and enables rotation.
    ///
    /// The tensor is constant in the local frame; world-space response is
    /// computed by rotating through the body's current orientation.
    pub fn set_local_inertia_tensor(
        &mut self,
        body: BodyId,
        inertia: InertiaTensor,
    ) -> Result<(), SimulationError> {
        inertia.validate()?;
        if body.world_id != self.world_id {
            return Err(SimulationError::InvalidBodyId);
        }
        let particle = self
            .particles
            .get_mut(body.index)
            .ok_or(SimulationError::InvalidBodyId)?;
        particle.local_inertia_tensor = Some(inertia);
        particle.rotational_dynamics_enabled = true;
        Ok(())
    }

    /// Returns an explicitly configured body-space inertia tensor.
    #[must_use]
    pub fn local_inertia_tensor(&self, body: BodyId) -> Option<InertiaTensor> {
        if body.world_id != self.world_id {
            return None;
        }
        self.particles
            .get(body.index)
            .and_then(|particle| particle.local_inertia_tensor)
    }

    /// Sets a body's local-to-world orientation, normalizing the supplied quaternion.
    pub fn set_orientation(
        &mut self,
        body: BodyId,
        orientation: Quaternion,
    ) -> Result<(), SimulationError> {
        let orientation = orientation.normalized()?;
        if body.world_id != self.world_id {
            return Err(SimulationError::InvalidBodyId);
        }
        let particle = self
            .particles
            .get_mut(body.index)
            .ok_or(SimulationError::InvalidBodyId)?;
        particle.orientation = orientation;
        Ok(())
    }

    /// Returns a body's current local-to-world orientation.
    #[must_use]
    pub fn orientation(&self, body: BodyId) -> Option<Quaternion> {
        if body.world_id != self.world_id {
            return None;
        }
        self.particles
            .get(body.index)
            .map(|particle| particle.orientation)
    }

    /// Returns a body's angular velocity, or None for an invalid body ID.
    /// Point-mass bodies report zero unless an inertia tensor is configured.
    #[must_use]
    pub fn angular_velocity(&self, body: BodyId) -> Option<Vec3> {
        if body.world_id != self.world_id {
            return None;
        }
        self.particles
            .get(body.index)
            .map(|particle| particle.angular_velocity)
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

    /// Returns the stable world-local identifier for an insertion-order body
    /// slot, or None when the index is outside this world.
    #[must_use]
    pub fn body_id(&self, index: usize) -> Option<BodyId> {
        self.particles.get(index).map(|_| BodyId {
            world_id: self.world_id,
            index,
        })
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

        let particle = self
            .particles
            .get(body.index)
            .ok_or(SimulationError::InvalidBodyId)?;
        let was_collidable = particle.sphere_collider.is_some();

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

    /// Adds an immovable oriented box and returns its world-local identifier.
    pub fn add_static_oriented_box(
        &mut self,
        oriented_box: OrientedBox,
    ) -> Result<StaticColliderId, SimulationError> {
        oriented_box.validate()?;
        self.add_static_collider(StaticCollider::OrientedBox(oriented_box))
    }

    fn add_static_collider(
        &mut self,
        collider: StaticCollider,
    ) -> Result<StaticColliderId, SimulationError> {
        collider.validate()?;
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

    /// Returns the world-local static collider identifier at an insertion-order index.
    #[must_use]
    pub fn static_collider_id(&self, index: usize) -> Option<StaticColliderId> {
        self.static_colliders.get(index).map(|_| StaticColliderId {
            world_id: self.world_id,
            index,
        })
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
    pub fn broad_phase_candidates(&mut self) -> Result<&[CandidatePair], SimulationError> {
        generate_candidates(
            BroadPhaseConfig {
                world_id: self.world_id,
                swept: false,
                pair_capacity: self.contact_pair_capacity,
            },
            &self.particles,
            &self.static_colliders,
            &self.next_states,
            &mut self.proxies,
            &mut self.candidate_pairs,
        )?;
        Ok(&self.candidate_pairs)
    }

    /// Iterates over manifolds from the most recent completed contact pass.
    /// An unsuccessful pass clears this view.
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
                StaticColliderSpec::OrientedBox {
                    center,
                    half_extents,
                    orientation,
                    material,
                } => {
                    let oriented_box =
                        OrientedBox::new(center, half_extents, orientation, material)?;
                    world.add_static_oriented_box(oriented_box)?;
                }
            }
        }

        for body in scene.bodies.iter().copied() {
            let id = world.add_particle(body.position, body.velocity, body.mass_kg)?;
            if let Some(collider) = body.collider {
                world.add_sphere_collider(id, collider)?;
                if body.rotational_dynamics_enabled || body.angular_velocity != Vec3::ZERO {
                    world.enable_rotational_dynamics(id)?;
                    world.set_angular_velocity(id, body.angular_velocity)?;
                }
            } else if body.rotational_dynamics_enabled || body.angular_velocity != Vec3::ZERO {
                return Err(SimulationError::RotationalDynamicsRequiresSphereCollider);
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

    /// Returns total angular momentum about the world origin in kg m^2/s.
    ///
    /// Includes orbital angular momentum for every point mass and intrinsic
    /// spin angular momentum for bodies with spherical colliders.
    pub fn total_angular_momentum_kg_m2_per_s(&self) -> Result<Vec3, SimulationError> {
        let mut total = Vec3::ZERO;

        for particle in &self.particles {
            let state = particle.state;
            let linear_momentum = state.velocity * state.mass_kg;
            let orbital = state.position.cross(linear_momentum);
            let spin = if particle.rotational_dynamics_enabled
                && particle.angular_velocity != Vec3::ZERO
            {
                let collider = particle
                    .sphere_collider
                    .ok_or(SimulationError::RotationalDynamicsRequiresSphereCollider)?;
                let (moment, _) = sphere_inertia(state.mass_kg, collider.radius_m)?;
                particle.angular_velocity * moment
            } else {
                Vec3::ZERO
            };
            let next = total + orbital + spin;

            if !linear_momentum.is_finite()
                || !orbital.is_finite()
                || !spin.is_finite()
                || !next.is_finite()
            {
                return Err(SimulationError::StateOverflow);
            }
            total = next;
        }

        Ok(total)
    }

    /// Returns kinetic plus potential mechanical energy in joules.
    ///
    /// The potential includes the configured uniform acceleration field and
    /// Plummer-softened pairwise gravity. Spherical bodies also contribute
    /// rotational kinetic energy. Accumulated one-step forces and torques are
    /// not included; use this diagnostic between steps when none are pending.
    /// A non-finite result or an unsoftened coincident pair is an error.
    pub fn total_energy_joules(&self) -> Result<f64, SimulationError> {
        let mut total_energy = 0.0;

        for particle in &self.particles {
            let state = particle.state;
            let speed = state.velocity.length();
            let kinetic_energy = 0.5 * state.mass_kg * speed * speed;
            let external_potential =
                -state.mass_kg * self.gravity_meters_per_second_squared.dot(state.position);
            let rotational_energy = if particle.rotational_dynamics_enabled
                && particle.angular_velocity != Vec3::ZERO
            {
                let inertia = particle
                    .effective_inertia_tensor()?
                    .ok_or(SimulationError::RotationalDynamicsRequiresSphereCollider)?;
                let local_angular_velocity = particle
                    .orientation
                    .inverse_rotate(particle.angular_velocity);
                let angular_momentum = inertia.multiply(local_angular_velocity);
                0.5 * local_angular_velocity.dot(angular_momentum)
            } else {
                0.0
            };

            if !speed.is_finite()
                || !kinetic_energy.is_finite()
                || !external_potential.is_finite()
                || !particle.angular_velocity.is_finite()
                || !rotational_energy.is_finite()
            {
                return Err(SimulationError::StateOverflow);
            }

            total_energy += kinetic_energy + rotational_energy + external_potential;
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

    /// Advances the world by one configured fixed timestep.
    ///
    /// Collidable scenes are adaptively subdivided so the estimated path length
    /// of each sphere stays within half the smallest sphere radius. The bound is
    /// recomputed after every accepted substep, including after contact impulses.
    /// If the required work exceeds MAX_COLLISION_SUBSTEPS, the complete outer
    /// step fails without changing live state or consuming pending forces.
    ///
    /// Candidate integration and contact work runs against a preallocated
    /// working copy. The live world is updated only after the entire configured
    /// timestep has completed successfully.
    pub fn step_fixed(&mut self) -> Result<(), SimulationError> {
        let next_step_index = self
            .step_index
            .checked_add(1)
            .ok_or(SimulationError::StepCounterOverflow)?;
        let next_elapsed_seconds = self.elapsed_seconds + self.fixed_dt_seconds;
        if !next_elapsed_seconds.is_finite() {
            return Err(SimulationError::TimeOverflow);
        }

        self.working_particles.copy_from_slice(&self.particles);
        if let Err(error) = self.advance_fixed_interval(self.fixed_dt_seconds) {
            self.proxies.clear();
            self.candidate_pairs.clear();
            self.contacts.clear();
            return Err(error);
        }

        // Commit only after every internal substep has succeeded. No operation
        // in this loop allocates or can fail.
        for (particle, working) in self.particles.iter_mut().zip(self.working_particles.iter()) {
            particle.state = working.state;
            particle.orientation = working.orientation;
            particle.angular_velocity = working.angular_velocity;
            particle.accumulated_force = Vec3::ZERO;
            particle.accumulated_torque = Vec3::ZERO;
        }

        self.step_index = next_step_index;
        self.elapsed_seconds = next_elapsed_seconds;
        Ok(())
    }

    fn advance_fixed_interval(&mut self, duration_seconds: f64) -> Result<(), SimulationError> {
        let mut remaining_seconds = duration_seconds;
        let mut accepted_substeps = 0usize;

        while remaining_seconds > 0.0 {
            if accepted_substeps >= MAX_COLLISION_SUBSTEPS {
                return Err(SimulationError::CollisionSubstepLimitExceeded);
            }

            let mut substep_seconds = self.safe_collision_timestep(remaining_seconds)?;
            if substep_seconds > remaining_seconds {
                substep_seconds = remaining_seconds;
            }
            if !substep_seconds.is_finite() || substep_seconds <= 0.0 {
                return Err(SimulationError::CollisionSubstepLimitExceeded);
            }

            let mut retries = 0usize;
            loop {
                match self.integrate_substep(substep_seconds) {
                    Ok(true) => break,
                    Ok(false) => {
                        retries += 1;
                        if retries > MAX_COLLISION_SUBSTEP_RETRIES {
                            return Err(SimulationError::CollisionSubstepLimitExceeded);
                        }
                        let smaller = substep_seconds * 0.5;
                        if smaller <= 0.0 || smaller == substep_seconds {
                            return Err(SimulationError::CollisionSubstepLimitExceeded);
                        }
                        substep_seconds = smaller;
                    }
                    Err(error) => return Err(error),
                }
            }

            if substep_seconds >= remaining_seconds {
                remaining_seconds = 0.0;
            } else {
                let next_remaining = remaining_seconds - substep_seconds;
                if !next_remaining.is_finite() || next_remaining >= remaining_seconds {
                    return Err(SimulationError::CollisionSubstepLimitExceeded);
                }
                remaining_seconds = next_remaining;
            }
            accepted_substeps += 1;
        }

        Ok(())
    }

    fn collision_displacement_limit(&self) -> Result<Option<f64>, SimulationError> {
        let mut smallest_radius = f64::INFINITY;
        for particle in &self.working_particles {
            if let Some(collider) = particle.sphere_collider {
                smallest_radius = smallest_radius.min(collider.radius_m);
            }
        }

        if smallest_radius.is_infinite() {
            return Ok(None);
        }

        let limit = 0.5 * smallest_radius;
        if !limit.is_finite() || limit <= 0.0 {
            return Err(SimulationError::CollisionSubstepLimitExceeded);
        }
        Ok(Some(limit))
    }

    fn safe_collision_timestep(&mut self, remaining_seconds: f64) -> Result<f64, SimulationError> {
        let Some(maximum_displacement) = self.collision_displacement_limit()? else {
            return Ok(remaining_seconds);
        };

        Self::calculate_accelerations(
            self.gravity_meters_per_second_squared,
            self.gravitational_constant_m3_per_kg_s2,
            self.softening_length_m,
            &self.working_particles,
            &self.next_states,
            false,
            &mut self.current_accelerations,
        )?;

        let mut maximum_speed = 0.0_f64;
        let mut maximum_acceleration = 0.0_f64;
        for (index, particle) in self.working_particles.iter().enumerate() {
            if particle.sphere_collider.is_none() {
                continue;
            }
            let speed = particle.state.velocity.length();
            let acceleration = self.current_accelerations[index].length();
            if !speed.is_finite() || !acceleration.is_finite() {
                return Err(SimulationError::StateOverflow);
            }
            maximum_speed = maximum_speed.max(speed);
            maximum_acceleration = maximum_acceleration.max(acceleration);
        }

        if maximum_speed == 0.0 && maximum_acceleration == 0.0 {
            return Ok(remaining_seconds);
        }

        let safe_seconds = if maximum_acceleration == 0.0 {
            maximum_displacement / maximum_speed
        } else {
            // Stable positive solution of v*t + 0.5*a*t^2 = distance.
            let acceleration_term = (2.0 * maximum_acceleration * maximum_displacement).sqrt();
            let root = maximum_speed.hypot(acceleration_term);
            (2.0 * maximum_displacement) / (maximum_speed + root)
        };

        if !safe_seconds.is_finite() || safe_seconds <= 0.0 {
            return Err(SimulationError::CollisionSubstepLimitExceeded);
        }
        Ok(safe_seconds.min(remaining_seconds))
    }

    fn candidate_path_within_limit(
        &self,
        substep_seconds: f64,
        maximum_displacement: f64,
    ) -> Result<bool, SimulationError> {
        for (index, particle) in self.working_particles.iter().enumerate() {
            if particle.sphere_collider.is_none() {
                continue;
            }
            let start_speed = particle.state.velocity.length();
            let next_speed = self
                .next_states
                .get(index)
                .ok_or(SimulationError::StateOverflow)?
                .velocity
                .length();
            let path_bound = start_speed.max(next_speed) * substep_seconds;
            if !start_speed.is_finite() || !next_speed.is_finite() || !path_bound.is_finite() {
                return Err(SimulationError::StateOverflow);
            }
            if path_bound > maximum_displacement {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn integrate_substep(&mut self, substep_seconds: f64) -> Result<bool, SimulationError> {
        Self::calculate_accelerations(
            self.gravity_meters_per_second_squared,
            self.gravitational_constant_m3_per_kg_s2,
            self.softening_length_m,
            &self.working_particles,
            &self.next_states,
            false,
            &mut self.current_accelerations,
        )?;

        let half_dt = 0.5 * substep_seconds;

        // First half of velocity Verlet: produce candidate positions only.
        for index in 0..self.working_particles.len() {
            let particle = self.working_particles[index];
            let acceleration = self.current_accelerations[index];
            let acceleration_displacement = if substep_seconds <= 1.0 {
                acceleration * substep_seconds * half_dt
            } else {
                acceleration * half_dt * substep_seconds
            };
            let next_position = particle.state.position
                + particle.state.velocity * substep_seconds
                + acceleration_displacement;

            if !acceleration_displacement.is_finite() || !next_position.is_finite() {
                return Err(SimulationError::StateOverflow);
            }
            self.next_states[index].position = next_position;
            self.next_states[index].orientation = particle.orientation;
        }

        // Reevaluate acceleration at candidate positions before completing
        // velocity Verlet. The pending one-step forces remain unchanged.
        Self::calculate_accelerations(
            self.gravity_meters_per_second_squared,
            self.gravitational_constant_m3_per_kg_s2,
            self.softening_length_m,
            &self.working_particles,
            &self.next_states,
            true,
            &mut self.next_accelerations,
        )?;

        for index in 0..self.working_particles.len() {
            let particle = self.working_particles[index];
            let average_acceleration = Self::average_vectors(
                self.current_accelerations[index],
                self.next_accelerations[index],
            );
            let next_velocity = particle.state.velocity + average_acceleration * substep_seconds;
            if !average_acceleration.is_finite() || !next_velocity.is_finite() {
                return Err(SimulationError::StateOverflow);
            }
            self.next_states[index].velocity = next_velocity;

            let (next_angular_velocity, next_orientation) = if !particle.rotational_dynamics_enabled
                || (particle.angular_velocity == Vec3::ZERO
                    && particle.accumulated_torque == Vec3::ZERO)
            {
                (particle.angular_velocity, particle.orientation)
            } else {
                let inertia = particle
                    .configured_inertia_tensor()?
                    .ok_or(SimulationError::RotationalDynamicsRequiresSphereCollider)?;
                let local_angular_velocity = particle
                    .orientation
                    .inverse_rotate(particle.angular_velocity);
                let local_torque = particle
                    .orientation
                    .inverse_rotate(particle.accumulated_torque);
                let angular_momentum = inertia.multiply(local_angular_velocity);
                let gyroscopic_torque = local_angular_velocity.cross(angular_momentum);
                let local_angular_acceleration =
                    inertia.inverse_multiply(local_torque - gyroscopic_torque)?;
                let angular_acceleration = particle.orientation.rotate(local_angular_acceleration);
                let next_angular_velocity =
                    particle.angular_velocity + angular_acceleration * substep_seconds;
                let midpoint_angular_velocity =
                    Self::average_vectors(particle.angular_velocity, next_angular_velocity);
                let next_orientation = particle
                    .orientation
                    .integrate_world_angular_velocity(midpoint_angular_velocity, substep_seconds)?;
                if !local_angular_velocity.is_finite()
                    || !local_torque.is_finite()
                    || !angular_momentum.is_finite()
                    || !gyroscopic_torque.is_finite()
                    || !local_angular_acceleration.is_finite()
                    || !angular_acceleration.is_finite()
                    || !next_angular_velocity.is_finite()
                {
                    return Err(SimulationError::StateOverflow);
                }
                (next_angular_velocity, next_orientation)
            };
            if !next_angular_velocity.is_finite() || !next_orientation.is_normalized() {
                return Err(SimulationError::StateOverflow);
            }
            self.next_states[index].orientation = next_orientation;
            self.next_states[index].angular_velocity = next_angular_velocity;
        }

        if let Some(maximum_displacement) = self.collision_displacement_limit()? {
            if !self.candidate_path_within_limit(substep_seconds, maximum_displacement)? {
                return Ok(false);
            }
        }

        self.process_contacts(substep_seconds)?;

        // Update the private working copy. The public world remains untouched
        // until every substep in the outer fixed interval has succeeded.
        for (particle, next_state) in self
            .working_particles
            .iter_mut()
            .zip(self.next_states.iter())
        {
            particle.state.position = next_state.position;
            particle.state.velocity = next_state.velocity;
            particle.orientation = next_state.orientation;
            particle.angular_velocity = next_state.angular_velocity;
        }

        Ok(true)
    }

    fn process_contacts(&mut self, substep_seconds: f64) -> Result<(), SimulationError> {
        let has_sphere_colliders = self
            .working_particles
            .iter()
            .any(|particle| particle.sphere_collider.is_some());
        if !has_sphere_colliders {
            self.candidate_pairs.clear();
            self.contacts.clear();
            return Ok(());
        }

        generate_candidates(
            BroadPhaseConfig {
                world_id: self.world_id,
                swept: true,
                pair_capacity: self.contact_pair_capacity,
            },
            &self.working_particles,
            &self.static_colliders,
            &self.next_states,
            &mut self.proxies,
            &mut self.candidate_pairs,
        )?;
        build_contacts(
            self.world_id,
            &self.working_particles,
            &self.static_colliders,
            &self.next_states,
            &self.candidate_pairs,
            &mut self.contacts,
            self.contact_pair_capacity,
        )?;
        solve_contacts(&mut self.contacts, &mut self.next_states, substep_seconds)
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
