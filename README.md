# physical-world-engine

An AI-powered physical world reconstruction and simulation engine that transforms real-world video into interactive 3D environments with inferred geometry, physical properties, motion dynamics, and experimentally verifiable simulations.

## Current implementation

The engine is a deterministic, dependency-free Rust 2021 library for three-dimensional point-mass dynamics. The simulation kernel is independent of video reconstruction, machine learning, rendering, and platform-specific I/O.

### Physical conventions

- Three spatial dimensions in a right-handed XYZ coordinate system, with +Y upward.
- SI units: metres, kilograms, seconds, newtons, and joules.
- IEEE-754 f64 for physical state.
- Particle masses are finite and strictly positive. Zero-mass and static particles are not modeled.
- A world has one finite, positive fixed timestep.
- The uniform acceleration field and accumulated one-step forces are held constant during each step.
- Pairwise Newtonian gravity is opt-in. The default gravitational constant is zero, preserving the original constant-acceleration behavior.
- Body handles are tagged with their owning world and reject cross-world use. They are process-local ownership tokens, not serialization identifiers.

### Pairwise gravity

For displacement \(\mathbf r_{ij}=\mathbf x_j-\mathbf x_i\), the acceleration of particle \(i\) due to particle \(j\) is

\[
\mathbf a_{i\leftarrow j}
=
Gm_j
\frac{\mathbf r_{ij}}
{\left(\|\mathbf r_{ij}\|^2+\epsilon^2\right)^{3/2}},
\]

where \(G\) is the Newtonian gravitational constant and \(\epsilon\) is the Plummer softening length in metres. Setting \(\epsilon=0\) gives the unsoftened inverse-square law; coincident unsoftened particles are rejected transactionally. With positive softening, coincident particles have finite potential and zero pair force.

The pair loop visits each unordered pair exactly once in stable insertion order and adds the two corresponding accelerations. The direct solver costs \(O(N^2)\) time and \(O(N)\) state/scratch memory. It is the reference implementation for correctness; Barnes-Hut or other hierarchical approximations are deferred until a measured workload justifies approximation error.

### Time integration

Position-dependent gravity is advanced with velocity Verlet:

\[
\mathbf x_{n+1}
=
\mathbf x_n+\mathbf v_n h+\frac12\mathbf a_n h^2,
\]

\[
\mathbf v_{n+1}
=
\mathbf v_n+\frac12(\mathbf a_n+\mathbf a_{n+1})h.
\]

Uniform acceleration and each accumulated one-step force are included in both acceleration evaluations and are therefore constant during that step. For constant acceleration this reduces to the exact ballistic update. For conservative pairwise gravity, velocity Verlet is second-order and symplectic; it generally bounds long-term energy error rather than conserving the discrete energy exactly.

There is no universal stable timestep for every possible mass and separation. Choose h small relative to the shortest dynamical timescale in the scene, and reduce it as close encounters become possible. Plummer softening reduces the singularity but does not remove the need for timestep convergence tests.

### Transactions, determinism, and memory

World::step_fixed computes current accelerations, candidate positions, candidate accelerations, and candidate velocities in pre-sized scratch arrays. Every candidate and clock update is validated before any live state or pending force is changed. A failed step leaves particle state, elapsed time, the step counter, and accumulated forces unchanged.

Particles are processed serially. Pair traversal uses a fixed i < j order. The step path does not allocate after particles have been added. Repeated runs with the same inputs and executable are deterministic; bitwise-identical results across different CPUs, compiler versions, or floating-point environments are not promised.

World::total_linear_momentum_kg_m_per_s reports total linear momentum. World::total_energy_joules reports kinetic energy plus the configured uniform-field and Plummer pair potentials. Energy excludes accumulated one-step forces, so use it between steps when no such forces are pending.

### Minimal example

    use physical_world_engine::{Vec3, World};

    fn main() -> Result<(), Box<dyn std::error::Error>> {
        let mut world = World::new(1.0 / 240.0, Vec3::ZERO)?;
        world.set_pairwise_gravity(6.67430e-11, 0.01)?;

        let first = world.add_particle(Vec3::new(-1.0, 0.0, 0.0), Vec3::ZERO, 5.0e10)?;
        let second = world.add_particle(Vec3::new(1.0, 0.0, 0.0), Vec3::ZERO, 5.0e10)?;

        for _ in 0..240 {
            world.step_fixed()?;
        }

        println!("first: {:?}", world.particle(first));
        println!("second: {:?}", world.particle(second));
        println!("energy: {} J", world.total_energy_joules()?);
        Ok(())
    }

### Build and verification

    cargo build --all-targets --all-features
    cargo fmt --all -- --check
    cargo clippy --all-targets --all-features -- -D warnings
    cargo test --lib --tests --all-features
    cargo bench --bench particle_step
    cargo bench --bench pairwise_gravity

The particle-step benchmark builds 20,000 particles and advances 500 fixed steps with pairwise gravity disabled, reporting particle-steps per second. The pairwise benchmark measures the direct gravity solver on a smaller workload and reports pair evaluations per second. Benchmark throughput is informational, not a pass/fail threshold. GitHub Actions runs formatting, build, lint, tests, and both benchmark smoke tests on pushes and pull requests.

## Explicitly not implemented yet

This increment does not implement rigid-body rotation, collision detection or response, contact constraints, joints, deformable bodies, fluids, spatial indexing, GPU execution, scene reconstruction, video ingestion, or rendering. These systems must be introduced behind separate interfaces with their own mathematical assumptions and tests.
