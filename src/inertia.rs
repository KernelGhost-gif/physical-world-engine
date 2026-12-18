use crate::{Quaternion, SimulationError, Vec3};

/// Symmetric positive-definite inertia tensor in a body's local frame.
///
/// The six stored coefficients represent the matrix
/// [[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]] in kg m². A tensor is
/// accepted only when Sylvester's criterion confirms positive definiteness.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InertiaTensor {
    xx: f64,
    yy: f64,
    zz: f64,
    xy: f64,
    xz: f64,
    yz: f64,
}

impl InertiaTensor {
    /// Creates a validated symmetric inertia tensor in kg m².
    pub fn new(
        xx: f64,
        yy: f64,
        zz: f64,
        xy: f64,
        xz: f64,
        yz: f64,
    ) -> Result<Self, SimulationError> {
        let tensor = Self {
            xx,
            yy,
            zz,
            xy,
            xz,
            yz,
        };
        tensor.validate()?;
        Ok(tensor)
    }

    /// Creates a validated diagonal tensor of principal moments in kg m².
    pub fn diagonal(xx: f64, yy: f64, zz: f64) -> Result<Self, SimulationError> {
        Self::new(xx, yy, zz, 0.0, 0.0, 0.0)
    }

    /// Returns the diagonal entries (principal moments for a diagonal tensor).
    #[must_use]
    pub const fn diagonal_components(self) -> Vec3 {
        Vec3::new(self.xx, self.yy, self.zz)
    }

    /// Validates finiteness and strict positive definiteness.
    pub fn validate(self) -> Result<(), SimulationError> {
        let values = [self.xx, self.yy, self.zz, self.xy, self.xz, self.yz];
        if values.iter().any(|value| !value.is_finite()) {
            return Err(SimulationError::InvalidInertiaTensor);
        }

        let leading_minor = self.xx * self.yy - self.xy * self.xy;
        let determinant = self.determinant();
        if self.xx <= 0.0
            || !leading_minor.is_finite()
            || leading_minor <= 0.0
            || !determinant.is_finite()
            || determinant <= 0.0
        {
            return Err(SimulationError::InvalidInertiaTensor);
        }
        Ok(())
    }

    /// Multiplies this local-frame inertia tensor by a vector.
    #[must_use]
    pub fn multiply(self, vector: Vec3) -> Vec3 {
        Vec3::new(
            self.xx * vector.x + self.xy * vector.y + self.xz * vector.z,
            self.xy * vector.x + self.yy * vector.y + self.yz * vector.z,
            self.xz * vector.x + self.yz * vector.y + self.zz * vector.z,
        )
    }

    /// Applies the inverse local-frame tensor to a vector.
    pub fn inverse_multiply(self, vector: Vec3) -> Result<Vec3, SimulationError> {
        self.validate()?;
        if !vector.is_finite() {
            return Err(SimulationError::StateOverflow);
        }

        let determinant = self.determinant();
        let a = self.xx;
        let b = self.xy;
        let c = self.xz;
        let d = self.yy;
        let e = self.yz;
        let f = self.zz;
        let result = Vec3::new(
            ((d * f - e * e) * vector.x
                + (c * e - b * f) * vector.y
                + (b * e - c * d) * vector.z)
                / determinant,
            ((c * e - b * f) * vector.x
                + (a * f - c * c) * vector.y
                + (b * c - a * e) * vector.z)
                / determinant,
            ((b * e - c * d) * vector.x
                + (b * c - a * e) * vector.y
                + (a * d - b * b) * vector.z)
                / determinant,
        );
        if !result.is_finite() {
            return Err(SimulationError::StateOverflow);
        }
        Ok(result)
    }

    /// Applies the inverse body-space tensor in world coordinates using the
    /// current local-to-world orientation.
    pub(crate) fn inverse_multiply_world(
        self,
        orientation: Quaternion,
        world_vector: Vec3,
    ) -> Result<Vec3, SimulationError> {
        let local_vector = orientation.inverse_rotate(world_vector);
        let local_result = self.inverse_multiply(local_vector)?;
        let world_result = orientation.rotate(local_result);
        if !local_vector.is_finite() || !world_result.is_finite() {
            return Err(SimulationError::StateOverflow);
        }
        Ok(world_result)
    }

    fn determinant(self) -> f64 {
        self.xx * (self.yy * self.zz - self.yz * self.yz)
            - self.xy * (self.xy * self.zz - self.xz * self.yz)
            + self.xz * (self.xy * self.yz - self.xz * self.yy)
    }
}
