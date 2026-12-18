use core::fmt;

/// Errors returned when constructing or advancing the simulation.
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
    /// The requested body identifier does not refer to a particle in this world.
    InvalidBodyId,
    /// Accumulating a force would produce a non-finite result.
    ForceOverflow,
    /// Integrating a particle or evaluating a physical diagnostic would produce a
    /// non-finite acceleration, state, or energy.
    StateOverflow,
    /// Advancing simulation time would produce a non-finite result.
    TimeOverflow,
    /// The monotonically increasing step counter cannot be incremented further.
    StepCounterOverflow,
    /// The process has exhausted identifiers for newly created worlds.
    WorldIdOverflow,
    /// A vector could not reserve the storage required to add a particle.
    AllocationFailed,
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
            Self::InvalidBodyId => "body identifier does not exist in this world",
            Self::ForceOverflow => "accumulated force would become non-finite",
            Self::StateOverflow => "simulation calculation would produce a non-finite result",
            Self::TimeOverflow => "simulation time would become non-finite",
            Self::StepCounterOverflow => "simulation step counter overflowed",
            Self::WorldIdOverflow => "world identifier space is exhausted",
            Self::AllocationFailed => "unable to reserve storage for a new particle",
        };

        formatter.write_str(message)
    }
}

impl std::error::Error for SimulationError {}
