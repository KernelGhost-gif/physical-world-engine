# physical-world-engine

An AI-powered physical world reconstruction and simulation engine that transforms real-world video into interactive 3D environments with inferred geometry, physical properties, motion dynamics, and experimentally verifiable simulations.

## Current implementation

The first increment establishes a deterministic 3D point-mass simulation core. It is deliberately small and dependency-free so that its numerical behavior can be verified independently of video reconstruction, machine learning, rendering, or platform-specific code.

### Physical conventions

- Three spatial dimensions in a right-handed XYZ coordinate system, with +Y upward.
- SI units: metres, kilograms, seconds, and newtons.
- f64 for physical state.
- Positive, finite particle masses; zero-mass and static particles are not yet modeled.
- A world uses one configured, positive, finite fixed timestep.
- Body handles are tagged with their owning world and reject cross-world use.
- Gravity and accumulated per-particle forces are constant during a single step.

For each particle, acceleration is calculated as

\[
\mathbf{a} = \mathbf{g} + \frac{\mathbf{F}}{m}.
\]

The fixed-step update uses the closed-form constant-acceleration equations

\[
\mathbf{x}_{n+1} = \mathbf{x}_n + \mathbf{v}_n h + \frac{1}{2}\mathbf{a}h^2,
\qquad
\mathbf{v}_{n+1} = \mathbf{v}_n + \mathbf{a}h.
\]

These equations are exact for the force model implemented in this increment. They are not a general integrator for forces that vary with position or velocity. A future position-dependent conservative force subsystem should evaluate an appropriate integrator such as velocity Verlet and be verified separately.

### Transaction and determinism guarantees

World::step_fixed computes candidate states into a reusable buffer and validates every candidate before committing any particle. If a state or clock calculation becomes non-finite, the step returns an error without changing particle state, elapsed time, the step counter, or accumulated forces.

Particles are processed serially in stable insertion order. The hot step does not grow collections or perform heap allocations after particles have been added. For identical floating-point inputs and the same executable, particle state transitions are deterministic in stable insertion order. Body IDs are process-local ownership tokens, not persistent or serialization identifiers. Bitwise-identical results across different CPUs, compiler versions, or floating-point environments are not promised.

### Minimal example

    use physical_world_engine::{Vec3, World};

    fn main() -> Result<(), Box<dyn std::error::Error>> {
        let mut world = World::new(1.0 / 60.0, Vec3::new(0.0, -9.81, 0.0))?;
        let body = world.add_particle(Vec3::ZERO, Vec3::ZERO, 2.0)?;

        world.apply_force(body, Vec3::new(10.0, 0.0, 0.0))?;
        world.step_fixed()?;

        let state = world.particle(body).expect("body was just created");
        println!("position: {:?}", state.position);
        println!("velocity: {:?}", state.velocity);
        Ok(())
    }

### Build and verification

    cargo build --all-targets --all-features
    cargo fmt --all -- --check
    cargo clippy --all-targets --all-features -- -D warnings
    cargo test --lib --tests --all-features
    cargo bench --bench particle_step

The dependency-free particle-step benchmark builds 20,000 particles and advances 500 fixed steps, reporting particle-steps per second. Its wall-clock throughput is informational and is not a pass/fail threshold. The GitHub Actions workflow runs formatting, lint, tests, and a benchmark smoke test on pushes, pull requests, and manual dispatches.

## Explicitly not implemented yet

This increment does not implement rigid-body rotation, collision detection or response, contact constraints, joints, deformable bodies, fluids, spatial indexing, GPU execution, scene reconstruction, video ingestion, or rendering. Those systems must be introduced behind separate interfaces with their own mathematical assumptions and tests.
