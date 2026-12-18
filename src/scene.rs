use crate::{
    collider::{Material, SphereCollider},
    Quaternion,
    Vec3,
};

/// Current version of the video-reconstruction to physics handoff schema.
pub const SCENE_SCHEMA_VERSION: u32 = 3;

/// Supported scene coordinate conventions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CoordinateConvention {
    /// Right-handed XYZ, +Y upward, all lengths in metres.
    RightHandedYUpMetres,
    /// Right-handed XYZ, +Z upward, all lengths in metres.
    RightHandedZUpMetres,
    /// Left-handed XYZ, +Y upward, all lengths in metres.
    LeftHandedYUpMetres,
}

/// Optional pairwise Newtonian gravity settings retained for compatibility with
/// the existing point-mass core.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairwiseGravitySpec {
    /// Gravitational constant in m^3 kg^-1 s^-2.
    pub gravitational_constant_m3_per_kg_s2: f64,
    /// Plummer softening length in metres.
    pub softening_length_m: f64,
}

/// Dynamic body reconstructed from the upstream video-to-3D pipeline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DynamicBodySpec {
    /// Positive finite mass in kilograms.
    pub mass_kg: f64,
    /// Initial world position in metres.
    pub position: Vec3,
    /// Initial linear velocity in metres per second.
    pub velocity: Vec3,
    /// Initial angular velocity in radians per second. Nonzero values require
    /// a sphere collider and implicitly enable rotational dynamics.
    pub angular_velocity: Vec3,
    /// Enables rotational dynamics for a sphere, allowing contact friction and
    /// applied torques to change angular velocity even when initial spin is zero.
    /// Disabled bodies preserve the original translation-only contact response.
    pub rotational_dynamics_enabled: bool,
    /// Optional dynamic sphere collider. Bodies without one retain point-mass
    /// behavior and do not participate in contact generation.
    pub collider: Option<SphereCollider>,
}

/// Static environment geometry reconstructed from video.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StaticColliderSpec {
    /// Infinite plane; its normal points toward the free half-space.
    Plane {
        /// Plane normal, normalized during ingestion.
        normal: Vec3,
        /// Plane offset in metres.
        offset_m: f64,
        /// Contact material of the surface.
        material: Material,
    },
    /// Finite axis-aligned box in world coordinates.
    Aabb {
        /// Minimum XYZ corner in metres.
        min: Vec3,
        /// Maximum XYZ corner in metres.
        max: Vec3,
        /// Contact material of the surface.
        material: Material,
    },
    /// Finite box with a local-to-world orientation.
    OrientedBox {
        /// World-space center in metres.
        center: Vec3,
        /// Positive local XYZ half-extents in metres.
        half_extents: Vec3,
        /// Local-to-world unit quaternion.
        orientation: Quaternion,
        /// Contact material of the surface.
        material: Material,
    },
}

/// Versioned scene handoff contract.
///
/// This structure is deliberately independent of video codecs, neural-network
/// output formats, renderers, and serialization libraries. The upstream
/// reconstruction adapter maps its output into these validated SI-unit values.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneSpec {
    /// Must equal SCENE_SCHEMA_VERSION.
    pub schema_version: u32,
    /// World coordinate convention.
    pub coordinate_convention: CoordinateConvention,
    /// Fixed simulation timestep in seconds.
    pub fixed_dt_seconds: f64,
    /// Uniform acceleration in metres per second squared.
    pub gravity_meters_per_second_squared: Vec3,
    /// Optional pairwise gravity settings. None disables pairwise gravity.
    pub pairwise_gravity: Option<PairwiseGravitySpec>,
    /// Immovable reconstructed floors, walls, and surfaces.
    pub static_colliders: Vec<StaticColliderSpec>,
    /// Dynamic reconstructed objects in stable insertion order.
    pub bodies: Vec<DynamicBodySpec>,
    /// Maximum candidate pairs/contact constraints reserved before stepping.
    /// Exceeding this bound returns ContactCapacityExceeded without committing
    /// a simulation step.
    pub contact_pair_capacity: usize,
}

impl SceneSpec {
    /// Creates an empty version-3 scene using the engine's SI, Y-up convention.
    #[must_use]
    pub fn new(fixed_dt_seconds: f64, gravity_meters_per_second_squared: Vec3) -> Self {
        Self {
            schema_version: SCENE_SCHEMA_VERSION,
            coordinate_convention: CoordinateConvention::RightHandedYUpMetres,
            fixed_dt_seconds,
            gravity_meters_per_second_squared,
            pairwise_gravity: None,
            static_colliders: Vec::new(),
            bodies: Vec::new(),
            contact_pair_capacity: 4_096,
        }
    }
}

/// Optional upstream metadata wrapper for a SceneSpec.
///
/// scene_id can identify the source video or reconstruction job without
/// coupling the physics library to a particular ingestion service.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneDescriptor {
    /// Stable identifier supplied by the upstream reconstruction pipeline.
    pub scene_id: String,
    /// Versioned physics handoff payload.
    pub spec: SceneSpec,
}

impl SceneDescriptor {
    /// Creates a descriptor for a validated or yet-to-be-validated scene spec.
    #[must_use]
    pub fn new(scene_id: impl Into<String>, spec: SceneSpec) -> Self {
        Self {
            scene_id: scene_id.into(),
            spec,
        }
    }
}
