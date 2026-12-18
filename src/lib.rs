#![forbid(unsafe_code)]

//! Deterministic, SI-unit primitives for a compact 3D physical simulation core.
//!
//! The core models positive-mass point particles under a uniform acceleration
//! field, one-step applied forces, and opt-in Newtonian pairwise gravity. The
//! force kernel and integrator are independent of rendering, video ingestion,
//! scene reconstruction, and platform-specific I/O.

mod error;
mod math;
mod particle;
mod world;

pub use error::SimulationError;
pub use math::Vec3;
pub use particle::{BodyId, ParticleState};
pub use world::World;
