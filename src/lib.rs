#![forbid(unsafe_code)]

//! Deterministic, SI-unit primitives for a small 3D physical simulation core.
//!
//! The first engine increment models independent point masses subject to a
//! uniform gravitational acceleration and forces that are constant over one
//! fixed simulation step. It deliberately does not claim to implement rigid
//! bodies, collisions, constraints, or position-dependent force fields.

mod error;
mod math;
mod particle;
mod world;

pub use error::SimulationError;
pub use math::Vec3;
pub use particle::{BodyId, ParticleState};
pub use world::World;
