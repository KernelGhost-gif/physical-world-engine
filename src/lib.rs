#![forbid(unsafe_code)]

//! Deterministic, SI-unit primitives for a compact 3D physical simulation core.
//!
//! The core models positive-mass point particles, optional Newtonian pairwise
//! gravity, quaternion orientation, body-space inertia tensors, spherical
//! contact, static planes, AABBs and oriented boxes, and a validated scene boundary. Rendering
//! and video decoding remain upstream/downstream systems and are not dependencies
//! of this crate.

mod broadphase;
mod collider;
mod contact;
mod error;
mod inertia;
mod math;
mod particle;
mod scene;
mod world;

pub use broadphase::{CandidatePair, CandidateTarget};
pub use collider::{
    Material, OrientedBox, SphereCollider, StaticAabb, StaticCollider, StaticColliderId,
    StaticPlane,
};
pub use contact::ContactManifold;
pub use error::SimulationError;
pub use inertia::InertiaTensor;
pub use math::{Quaternion, Vec3};
pub use particle::{BodyId, ParticleState};
pub use scene::{
    CoordinateConvention, DynamicBodySpec, PairwiseGravitySpec, SceneDescriptor, SceneSpec,
    StaticColliderSpec, SCENE_SCHEMA_VERSION,
};
pub use world::{World, DEFAULT_CONTACT_PAIR_CAPACITY, MAX_COLLISION_SUBSTEPS};
