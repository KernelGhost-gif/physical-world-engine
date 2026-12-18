# physical-world-engine

An AI-powered physical world reconstruction and simulation engine that transforms real-world video into experimentally simulatable 3D environments with inferred geometry, physical properties, and motion dynamics.

## Current implementation

A deterministic, dependency-free Rust 2021 library using SI units and f64 physical state. It includes point-mass dynamics, opt-in pairwise Newtonian gravity, quaternion body orientation, symmetric positive-definite inertia tensors, gyroscopic rigid-body rotation, spherical contact with tensor-aware spin response, static planes, axis-aligned and oriented boxes, and a versioned scene-ingestion boundary.

### Physical conventions

- Right-handed XYZ coordinates with +Y upward; metres, kilograms, seconds, newtons, and joules.
- Positive finite dynamic masses and strictly positive finite sphere radii.
- Sphere materials require restitution in [0, 1], nonnegative static and dynamic friction, and dynamic friction no greater than static friction.
- Static plane normals are normalized on construction; the plane equation is dot(normal, position) = offset. The normal points into the free half-space.
- Static AABBs are finite and ordered. Oriented boxes use positive local half-extents and a normalized local-to-world quaternion. Both box types treat their entire volume as solid.
- Bodies without sphere colliders remain point masses and do not participate in contacts.
- The existing pairwise-gravity API is preserved and disabled by default.

### Contact model

Spherical colliders retain the homogeneous solid-sphere default inertia I = 2/5 m r^2. Any body can instead receive a validated body-space symmetric positive-definite inertia tensor with World::set_local_inertia_tensor, an initial orientation with World::set_orientation, and angular velocity or torque through the rotational APIs. The integrator transforms the tensor into world space, includes the gyroscopic omega x (I omega) term, and advances orientation with a normalized quaternion midpoint update. Contact effective mass and angular impulses use the full rotated inverse tensor, so anisotropic inertia affects friction-driven spin. Bodies that do not opt in preserve the established translation-only contact response. The dynamic contact geometry is still spherical; dynamic oriented-box colliders are not yet implemented. Adaptive collision substepping is bounded to 256 accepted substeps per public fixed step and 16 retries per candidate substep; exceeding either limit returns CollisionSubstepLimitExceeded without committing the outer step.

The deterministic broad phase uses Sweep-and-Prune on X, then checks Y and Z overlap. Sphere proxy bounds are expanded by radius plus the 1 mm contact slop and swept between current and candidate positions. Static planes are always candidates; static AABBs use exact bounds and oriented boxes use their enclosing world-space AABBs. Candidate pairs are canonicalized by world-local insertion IDs. Static-static pairs are ignored.

The narrow phase generates one-point manifolds for sphere-sphere, sphere-plane, sphere-AABB, and sphere-oriented-box contacts. Oriented-box contact transforms the sphere center into box-local coordinates, reuses the deterministic AABB face/edge/corner logic, and transforms the resulting manifold back to world space. Coincident sphere centers use a deterministic +X fallback normal. Sphere centers inside an AABB are projected outward through the nearest face using the fixed -X,+X,-Y,+Y,-Z,+Z tie-break order.

Contact response uses eight deterministic projected sequential-impulse iterations. For rotationally enabled bodies, point velocities are evaluated at the manifold contact point as v + omega x r. Effective mass includes each body's inverse mass and, when enabled, its scalar sphere inverse inertia; normal and tangential impulses update both linear and angular velocity. Normal restitution is disabled for approach speeds below 0.5 m/s. Tangential impulses are limited by combined Coulomb friction coefficients; dynamic friction never requests more impulse than is required to stop the current tangential slip. Impulse-induced translational velocity changes contribute a half-step position update, while penetration projection is split from velocity so it cannot create artificial rebound.

The positional solver uses a 1 mm contact slop and corrects 80% of penetration beyond that slop. These are numerical settings, not universal physical constants.

### Scene ingestion contract

The \`SceneSpec\` type is the dependency-free versioned boundary between a video-to-3D reconstruction service and the physics engine. Version 3 supports right-handed Y-up metres and static oriented-box geometry. It carries fixed timestep, uniform acceleration, optional pairwise-gravity settings, static environment geometry including planes, AABBs, and oriented boxes, dynamic body mass/initial linear and angular kinematics, an opt-in spherical-rotation flag, material/collider, and a configured contact-pair capacity.

\`World::from_scene(&SceneSpec)\` validates the complete input and builds a temporary world. It returns a world only when every scene element passes validation. The schema deliberately excludes codecs, model runtimes, renderers, and network services; an upstream adapter converts their output into the plain Rust structures.

### Determinism, transactions, and memory

- Broad-phase proxies, candidate pairs, and contacts are preallocated during setup and reused during stepping.
- If the configured candidate/contact capacity is exceeded, the step fails with \`ContactCapacityExceeded\` without changing live body state, pending forces, elapsed time, or the step counter.
- All candidate positions, velocities, contact impulses, and clock values are checked before commit.
- Candidate pairs and contacts are processed in canonical insertion-derived order.
- Repeated runs with identical inputs and the same executable produce identical trajectories. Cross-platform bitwise identity is not promised.

The SAP broad phase spans the current and candidate sphere centers, expanded by radius and contact slop. The integrator also adaptively subdivides each public fixed step: it limits the estimated path length of every collidable body to half the smallest sphere radius, checks the candidate endpoint speed, and retries a candidate at half duration when that bound is exceeded. The bound is recomputed after every accepted substep, including after contact impulses. This substantially reduces tunnelling through planes and thin finite geometry for the supported sphere colliders. It is not an exact time-of-impact solver: acceleration between endpoints is not analytically bounded, and curved trajectories or workloads requiring more than 256 accepted substeps can still exceed this discrete method.

Contact constraints remain one-point sphere contacts. Spherical bodies may opt into rotational effective mass and spin transfer; static oriented boxes rotate the contact geometry but do not introduce dynamic box inertia. Restitution and friction impulses are velocity-level; split positional correction does not directly alter velocity. As with other discrete-time solvers, total mechanical energy is not guaranteed to be monotonic in every externally driven or position-projected scene. Isolated collision tests verify dissipative or elastic impulse behavior within floating-point tolerance.

### Example: tabletop scene

~~~rust
use physical_world_engine::{
    DynamicBodySpec, Material, SceneSpec, SphereCollider,
    StaticColliderSpec, Vec3, World,
};

let material = Material::new(0.1, 0.7, 0.45)?;
let mut scene = SceneSpec::new(
    1.0 / 240.0,
    Vec3::new(0.0, -9.81, 0.0),
);
scene.static_colliders.push(StaticColliderSpec::Plane {
    normal: Vec3::new(0.0, 1.0, 0.0),
    offset_m: 0.0,
    material,
});
scene.bodies.push(DynamicBodySpec {
    mass_kg: 1.0,
    position: Vec3::new(0.0, 2.0, 0.0),
    velocity: Vec3::ZERO,
    angular_velocity: Vec3::ZERO,
    rotational_dynamics_enabled: false,
    collider: Some(SphereCollider::new(0.25, material)?),
});

let mut world = World::from_scene(&scene)?;
for _ in 0..240 {
    world.step_fixed()?;
}
~~~

### Build and verification

~~~sh
cargo fmt --all -- --check
cargo build --all-targets --all-features
cargo clippy --all-targets --all-features -- -D warnings
cargo test --lib --tests --all-features
cargo test --doc --all-features
cargo bench --bench particle_step
cargo bench --bench pairwise_gravity
cargo bench --bench terrestrial_contacts
~~~

The benchmarks are smoke/performance measurements, not pass/fail performance thresholds. No external crate dependencies are added to the core.

### Current scope limits

Not implemented: full time-of-impact CCD, arbitrary triangle meshes, convex hulls, dynamic non-spherical collision shapes, moving/kinematic environment geometry, joints, articulated mechanisms, deformable materials, fluids, video decoding, neural reconstruction, or rendering.
