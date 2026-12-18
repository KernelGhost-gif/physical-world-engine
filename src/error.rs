use core::fmt;

/// Errors returned when constructing, validating, or advancing a simulation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SimulationError {
    /// The configured fixed timestep was not finite and strictly positive.
    InvalidTimeStep,
    /// The configured uniform gravitational acceleration was non-finite.
    NonFiniteGravity,
    /// The Newtonian gravitational constant was negative or non-finite.
    InvalidGravitationalConstant,
    /// The Plummer softening length was negative or non-finite.
    InvalidSofteningLength,
    /// An unsoftened pair of particles occupied exactly the same position.
    SingularGravityPair,
    /// A particle mass was not finite and strictly positive.
    InvalidMass,
    /// A particle position contained a non-finite value.
    NonFinitePosition,
    /// A particle velocity contained a non-finite value.
    NonFiniteVelocity,
    /// An applied force contained a non-finite value.
    NonFiniteForce,
    /// An applied torque contained a non-finite value.
    NonFiniteTorque,
    /// A requested angular velocity contained a non-finite value.
    NonFiniteAngularVelocity,
    /// The requested body identifier does not refer to a particle in this world.
    InvalidBodyId,
    /// A static collider identifier does not refer to a collider in this world.
    InvalidStaticColliderId,
    /// Accumulating a force would produce a non-finite result.
    ForceOverflow,
    /// Accumulating a torque would produce a non-finite result.
    TorqueOverflow,
    /// Rotational state was requested without a configured or derivable inertia tensor.
    RotationalDynamicsRequiresSphereCollider,
    /// A body-space inertia tensor was non-finite or not positive definite.
    InvalidInertiaTensor,
    /// A physical calculation or candidate state would become non-finite.
    StateOverflow,
    /// Advancing simulation time would produce a non-finite result.
    TimeOverflow,
    /// The monotonically increasing step counter cannot be incremented further.
    StepCounterOverflow,
    /// The process has exhausted identifiers for newly created worlds.
    WorldIdOverflow,
    /// A vector could not reserve the storage required during setup.
    AllocationFailed,
    /// A sphere collider radius was not finite and strictly positive.
    InvalidColliderRadius,
    /// A coefficient of restitution was not finite or outside [0, 1].
    InvalidRestitution,
    /// Static friction was negative or non-finite.
    InvalidStaticFriction,
    /// Dynamic friction was negative, non-finite, or greater than static friction.
    InvalidDynamicFriction,
    /// A plane normal was zero or non-finite.
    InvalidPlaneNormal,
    /// A plane offset or its normalized value was non-finite.
    InvalidPlaneOffset,
    /// An AABB contained non-finite or inverted bounds.
    InvalidAabbBounds,
    /// An orientation quaternion was zero or non-finite.
    InvalidOrientation,
    /// An oriented box contained invalid center, half-extents, or world bounds.
    InvalidOrientedBoxBounds,
    /// A scene schema version is not supported.
    UnsupportedSceneVersion,
    /// A scene uses a coordinate convention not supported by the engine.
    UnsupportedCoordinateConvention,
    /// The configured contact-pair capacity is zero or insufficient.
    InvalidContactCapacity,
    /// The broad-phase candidate count exceeded preallocated capacity.
    ContactCapacityExceeded,
    /// Adaptive collision substepping exceeded its deterministic work limit.
    CollisionSubstepLimitExceeded,
}

impl fmt::Display for SimulationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = match self {
            Self::InvalidTimeStep => "fixed timestep must be finite and greater than zero",
            Self::NonFiniteGravity => "uniform gravitational acceleration must be finite",
            Self::InvalidGravitationalConstant => {
                "Newtonian gravitational constant must be finite and nonnegative"
            }
            Self::InvalidSofteningLength => {
                "Plummer softening length must be finite and nonnegative"
            }
            Self::SingularGravityPair => "unsoftened gravitational pair has zero separation",
            Self::InvalidMass => "particle mass must be finite and greater than zero",
            Self::NonFinitePosition => "particle position must contain only finite values",
            Self::NonFiniteVelocity => "particle velocity must contain only finite values",
            Self::NonFiniteForce => "applied force must contain only finite values",
            Self::NonFiniteTorque => "applied torque must contain only finite values",
            Self::NonFiniteAngularVelocity => "angular velocity must contain only finite values",
            Self::InvalidBodyId => "body identifier does not exist in this world",
            Self::InvalidStaticColliderId => {
                "static collider identifier does not exist in this world"
            }
            Self::ForceOverflow => "accumulated force would become non-finite",
            Self::TorqueOverflow => "accumulated torque would become non-finite",
            Self::RotationalDynamicsRequiresSphereCollider => {
                "rotational dynamics require a configured inertia tensor or sphere collider"
            }
            Self::InvalidInertiaTensor => {
                "inertia tensor must be finite, symmetric, and positive definite"
            }
            Self::StateOverflow => "simulation calculation would produce a non-finite result",
            Self::TimeOverflow => "simulation time would become non-finite",
            Self::StepCounterOverflow => "simulation step counter overflowed",
            Self::WorldIdOverflow => "world identifier space is exhausted",
            Self::AllocationFailed => "unable to reserve simulation storage during setup",
            Self::InvalidColliderRadius => {
                "sphere collider radius must be finite and greater than zero"
            }
            Self::InvalidRestitution => "restitution must be finite and in the range [0, 1]",
            Self::InvalidStaticFriction => "static friction must be finite and nonnegative",
            Self::InvalidDynamicFriction => {
                "dynamic friction must be finite, nonnegative, and no greater than static friction"
            }
            Self::InvalidPlaneNormal => "static plane normal must be finite and non-zero",
            Self::InvalidPlaneOffset => "static plane offset must be finite",
            Self::InvalidAabbBounds => "static AABB bounds must be finite and ordered",
            Self::InvalidOrientation => "orientation quaternion must be finite and non-zero",
            Self::InvalidOrientedBoxBounds => {
                "oriented box center, half-extents, and world bounds must be finite and valid"
            }
            Self::UnsupportedSceneVersion => "scene schema version is not supported",
            Self::UnsupportedCoordinateConvention => "scene coordinate convention is not supported",
            Self::InvalidContactCapacity => "contact-pair capacity must be greater than zero",
            Self::ContactCapacityExceeded => {
                "broad-phase candidate count exceeded preallocated contact capacity"
            }
            Self::CollisionSubstepLimitExceeded => {
                "collision-safe substepping exceeded the configured work limit"
            }
        };

        formatter.write_str(message)
    }
}

impl std::error::Error for SimulationError {}
