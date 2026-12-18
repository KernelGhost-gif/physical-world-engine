use core::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

/// A three-dimensional vector using f64 components.
///
/// The type is intentionally a plain mathematical value. Constructors do not
/// reject NaN or infinity; simulation boundaries validate values before they
/// enter physical state.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
    /// X component.
    pub x: f64,
    /// Y component.
    pub y: f64,
    /// Z component.
    pub z: f64,
}

impl Vec3 {
    /// The zero vector.
    pub const ZERO: Self = Self::new(0.0, 0.0, 0.0);

    /// Creates a vector from its X, Y, and Z components.
    #[must_use]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    /// Returns true when all components are finite.
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }

    /// Returns the dot product with another vector.
    #[must_use]
    pub fn dot(self, other: Self) -> f64 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }

    /// Returns the right-handed cross product with another vector.
    #[must_use]
    pub fn cross(self, other: Self) -> Self {
        Self::new(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )
    }

    /// Returns the squared Euclidean length.
    ///
    /// This can overflow for very large finite components; callers that use
    /// the result in physical calculations must check that result separately.
    #[must_use]
    pub fn length_squared(self) -> f64 {
        self.dot(self)
    }

    /// Returns the Euclidean length.
    #[must_use]
    pub fn length(self) -> f64 {
        self.x.hypot(self.y).hypot(self.z)
    }
}

impl Add for Vec3 {
    type Output = Self;

    fn add(self, other: Self) -> Self::Output {
        Self::new(self.x + other.x, self.y + other.y, self.z + other.z)
    }
}

impl AddAssign for Vec3 {
    fn add_assign(&mut self, other: Self) {
        self.x += other.x;
        self.y += other.y;
        self.z += other.z;
    }
}

impl Sub for Vec3 {
    type Output = Self;

    fn sub(self, other: Self) -> Self::Output {
        Self::new(self.x - other.x, self.y - other.y, self.z - other.z)
    }
}

impl SubAssign for Vec3 {
    fn sub_assign(&mut self, other: Self) {
        self.x -= other.x;
        self.y -= other.y;
        self.z -= other.z;
    }
}

impl Mul<f64> for Vec3 {
    type Output = Self;

    fn mul(self, scalar: f64) -> Self::Output {
        Self::new(self.x * scalar, self.y * scalar, self.z * scalar)
    }
}

impl Mul<Vec3> for f64 {
    type Output = Vec3;

    fn mul(self, vector: Vec3) -> Self::Output {
        vector * self
    }
}

impl Div<f64> for Vec3 {
    type Output = Self;

    fn div(self, scalar: f64) -> Self::Output {
        Self::new(self.x / scalar, self.y / scalar, self.z / scalar)
    }
}

impl Neg for Vec3 {
    type Output = Self;

    fn neg(self) -> Self::Output {
        Self::new(-self.x, -self.y, -self.z)
    }
}

/// A unit quaternion representing a 3D rotation using scalar-first components.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quaternion {
    /// Scalar component.
    pub w: f64,
    /// X component of the vector part.
    pub x: f64,
    /// Y component of the vector part.
    pub y: f64,
    /// Z component of the vector part.
    pub z: f64,
}

impl Quaternion {
    /// Identity rotation.
    pub const IDENTITY: Self = Self::new(1.0, 0.0, 0.0, 0.0);

    /// Creates a quaternion value. OrientedBox::new normalizes it.
    #[must_use]
    pub const fn new(w: f64, x: f64, y: f64, z: f64) -> Self {
        Self { w, x, y, z }
    }

    /// Creates a normalized rotation from an axis and angle in radians.
    pub fn from_axis_angle(axis: Vec3, angle_radians: f64) -> Result<Self, crate::SimulationError> {
        if !axis.is_finite() || !angle_radians.is_finite() {
            return Err(crate::SimulationError::InvalidOrientation);
        }
        let scale = axis.x.abs().max(axis.y.abs()).max(axis.z.abs());
        if !scale.is_finite() || scale <= 0.0 {
            return Err(crate::SimulationError::InvalidOrientation);
        }
        let scaled_axis = axis / scale;
        let unit_axis = scaled_axis / scaled_axis.length();
        let half_angle = 0.5 * angle_radians;
        let sine = half_angle.sin();
        Self::new(
            half_angle.cos(),
            unit_axis.x * sine,
            unit_axis.y * sine,
            unit_axis.z * sine,
        )
        .normalized()
    }

    /// Returns the normalized equivalent of this quaternion.
    pub fn normalized(self) -> Result<Self, crate::SimulationError> {
        if !self.is_finite() {
            return Err(crate::SimulationError::InvalidOrientation);
        }
        let scale = self
            .w
            .abs()
            .max(self.x.abs())
            .max(self.y.abs())
            .max(self.z.abs());
        if !scale.is_finite() || scale <= 0.0 {
            return Err(crate::SimulationError::InvalidOrientation);
        }
        let scaled = Self::new(
            self.w / scale,
            self.x / scale,
            self.y / scale,
            self.z / scale,
        );
        let length = scaled.w.hypot(scaled.x).hypot(scaled.y).hypot(scaled.z);
        if !length.is_finite() || length <= 0.0 {
            return Err(crate::SimulationError::InvalidOrientation);
        }
        Ok(Self::new(
            scaled.w / length,
            scaled.x / length,
            scaled.y / length,
            scaled.z / length,
        ))
    }

    /// Returns true when all components are finite.
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.w.is_finite() && self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }

    /// Returns true when this value is a unit quaternion within tolerance.
    #[must_use]
    pub fn is_normalized(self) -> bool {
        if !self.is_finite() {
            return false;
        }
        let scale = self
            .w
            .abs()
            .max(self.x.abs())
            .max(self.y.abs())
            .max(self.z.abs());
        if scale <= 0.0 {
            return false;
        }
        let length = (self.w / scale)
            .hypot(self.x / scale)
            .hypot(self.y / scale)
            .hypot(self.z / scale);
        length.is_finite() && (scale - 1.0 / length).abs() <= 1.0e-10
    }

    /// Returns the conjugate, which is the inverse for unit quaternions.
    #[must_use]
    pub const fn conjugate(self) -> Self {
        Self::new(self.w, -self.x, -self.y, -self.z)
    }

    /// Rotates a vector using this unit quaternion.
    #[must_use]
    pub fn rotate(self, vector: Vec3) -> Vec3 {
        let vector_part = Vec3::new(self.x, self.y, self.z);
        let twice_cross = vector_part.cross(vector) * 2.0;
        vector + twice_cross * self.w + vector_part.cross(twice_cross)
    }

    /// Rotates a vector by the inverse orientation.
    #[must_use]
    pub fn inverse_rotate(self, vector: Vec3) -> Vec3 {
        self.conjugate().rotate(vector)
    }

    /// Integrates this local-to-world rotation using world-space angular velocity.
    ///
    /// A midpoint angular velocity is recommended when the velocity itself is
    /// being integrated. The returned quaternion is normalized to contain
    /// floating-point drift.
    pub fn integrate_world_angular_velocity(
        self,
        angular_velocity_radians_per_second: Vec3,
        duration_seconds: f64,
    ) -> Result<Self, crate::SimulationError> {
        if !angular_velocity_radians_per_second.is_finite()
            || !duration_seconds.is_finite()
            || duration_seconds < 0.0
        {
            return Err(crate::SimulationError::StateOverflow);
        }
        let base = self.normalized()?;
        if duration_seconds == 0.0 || angular_velocity_radians_per_second == Vec3::ZERO {
            return Ok(base);
        }
        let angular_speed = angular_velocity_radians_per_second.length();
        let angle = angular_speed * duration_seconds;
        if !angular_speed.is_finite() || !angle.is_finite() {
            return Err(crate::SimulationError::StateOverflow);
        }
        let delta = Self::from_axis_angle(angular_velocity_radians_per_second, angle)?;
        let result = delta.product(base).normalized()?;
        Ok(result)
    }

    fn product(self, other: Self) -> Self {
        Self::new(
            self.w * other.w - self.x * other.x - self.y * other.y - self.z * other.z,
            self.w * other.x + self.x * other.w + self.y * other.z - self.z * other.y,
            self.w * other.y - self.x * other.z + self.y * other.w + self.z * other.x,
            self.w * other.z + self.x * other.y - self.y * other.x + self.z * other.w,
        )
    }
}

impl Default for Quaternion {
    fn default() -> Self {
        Self::IDENTITY
    }
}
