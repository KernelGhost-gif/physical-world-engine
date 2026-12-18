use crate::{Quaternion, SimulationError, Vec3};

/// Coefficients describing translational contact behavior.
///
/// Friction is translational-only in this engine increment; angular velocity,
/// spin friction, rolling resistance, and rotational inertia are not modeled.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Material {
    /// Normal coefficient of restitution in [0, 1].
    pub restitution: f64,
    /// Static Coulomb friction coefficient.
    pub static_friction: f64,
    /// Dynamic Coulomb friction coefficient, no greater than static friction.
    pub dynamic_friction: f64,
}

impl Material {
    /// Creates a validated contact material.
    pub fn new(
        restitution: f64,
        static_friction: f64,
        dynamic_friction: f64,
    ) -> Result<Self, SimulationError> {
        let material = Self {
            restitution,
            static_friction,
            dynamic_friction,
        };
        material.validate()?;
        Ok(material)
    }

    /// Checks all material invariants.
    pub fn validate(self) -> Result<(), SimulationError> {
        if !self.restitution.is_finite() || !(0.0..=1.0).contains(&self.restitution) {
            return Err(SimulationError::InvalidRestitution);
        }
        if !self.static_friction.is_finite() || self.static_friction < 0.0 {
            return Err(SimulationError::InvalidStaticFriction);
        }
        if !self.dynamic_friction.is_finite()
            || self.dynamic_friction < 0.0
            || self.dynamic_friction > self.static_friction
        {
            return Err(SimulationError::InvalidDynamicFriction);
        }
        Ok(())
    }

    /// A conservative default for ordinary terrestrial contact.
    fn default_material() -> Self {
        Self {
            restitution: 0.0,
            static_friction: 0.6,
            dynamic_friction: 0.4,
        }
    }
}

impl Default for Material {
    fn default() -> Self {
        Self::default_material()
    }
}

/// Spherical collider attached to a dynamic point-mass body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SphereCollider {
    /// Sphere radius in metres.
    pub radius_m: f64,
    /// Contact material.
    pub material: Material,
}

impl SphereCollider {
    /// Creates a sphere collider with a strictly positive finite radius.
    pub fn new(radius_m: f64, material: Material) -> Result<Self, SimulationError> {
        if !radius_m.is_finite() || radius_m <= 0.0 {
            return Err(SimulationError::InvalidColliderRadius);
        }
        material.validate()?;
        Ok(Self { radius_m, material })
    }

    pub(crate) fn validate(self) -> Result<(), SimulationError> {
        if !self.radius_m.is_finite() || self.radius_m <= 0.0 {
            return Err(SimulationError::InvalidColliderRadius);
        }
        self.material.validate()
    }
}

/// Immovable infinite plane.
///
/// The plane equation is dot(normal, position) = offset. The normal points
/// toward the free half-space; the half-space in the opposite direction is
/// treated as solid. Normal and offset are normalized together on construction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StaticPlane {
    /// Unit outward normal.
    pub normal: Vec3,
    /// Signed plane offset in metres.
    pub offset_m: f64,
    /// Contact material of the static surface.
    pub material: Material,
}

impl StaticPlane {
    /// Creates a plane from a finite non-zero normal and finite offset.
    pub fn new(normal: Vec3, offset_m: f64, material: Material) -> Result<Self, SimulationError> {
        if !normal.is_finite() {
            return Err(SimulationError::InvalidPlaneNormal);
        }
        if !offset_m.is_finite() {
            return Err(SimulationError::InvalidPlaneOffset);
        }
        material.validate()?;

        let length = normal.length();
        if !length.is_finite() || length <= 0.0 {
            return Err(SimulationError::InvalidPlaneNormal);
        }

        let unit_normal = normal / length;
        let normalized_offset = offset_m / length;
        if !unit_normal.is_finite() || !normalized_offset.is_finite() {
            return Err(SimulationError::InvalidPlaneOffset);
        }

        Ok(Self {
            normal: unit_normal,
            offset_m: normalized_offset,
            material,
        })
    }

    pub(crate) fn validate(self) -> Result<(), SimulationError> {
        let length = self.normal.length();
        if !self.normal.is_finite() || !length.is_finite() || (length - 1.0).abs() > 1.0e-10 {
            return Err(SimulationError::InvalidPlaneNormal);
        }
        if !self.offset_m.is_finite() {
            return Err(SimulationError::InvalidPlaneOffset);
        }
        self.material.validate()
    }
}

/// Immovable axis-aligned box in world coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StaticAabb {
    /// Minimum XYZ corner in metres.
    pub min: Vec3,
    /// Maximum XYZ corner in metres.
    pub max: Vec3,
    /// Contact material of the static surface.
    pub material: Material,
}

impl StaticAabb {
    /// Creates a validated, finite AABB.
    pub fn new(min: Vec3, max: Vec3, material: Material) -> Result<Self, SimulationError> {
        let bounds = Self { min, max, material };
        bounds.validate()?;
        Ok(bounds)
    }

    pub(crate) fn validate(self) -> Result<(), SimulationError> {
        if !self.min.is_finite()
            || !self.max.is_finite()
            || self.min.x > self.max.x
            || self.min.y > self.max.y
            || self.min.z > self.max.z
        {
            return Err(SimulationError::InvalidAabbBounds);
        }
        self.material.validate()
    }
}

/// Immovable oriented box in world coordinates.
///
/// Half-extents are measured along local XYZ axes. Orientation maps local
/// vectors into world coordinates using a unit quaternion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrientedBox {
    /// World-space center in metres.
    pub center: Vec3,
    /// Positive local half-extents in metres.
    pub half_extents: Vec3,
    /// Unit local-to-world orientation.
    pub orientation: Quaternion,
    /// Contact material.
    pub material: Material,
}

impl OrientedBox {
    /// Creates a validated oriented box. The supplied quaternion is normalized.
    pub fn new(
        center: Vec3,
        half_extents: Vec3,
        orientation: Quaternion,
        material: Material,
    ) -> Result<Self, SimulationError> {
        let oriented_box = Self {
            center,
            half_extents,
            orientation: orientation.normalized()?,
            material,
        };
        oriented_box.validate()?;
        Ok(oriented_box)
    }

    /// Returns the enclosing world-space AABB used by the broad phase.
    pub(crate) fn world_bounds(self) -> Result<(Vec3, Vec3), SimulationError> {
        let x = self.orientation.rotate(Vec3::new(1.0, 0.0, 0.0));
        let y = self.orientation.rotate(Vec3::new(0.0, 1.0, 0.0));
        let z = self.orientation.rotate(Vec3::new(0.0, 0.0, 1.0));
        let extents = Vec3::new(
            x.x.abs() * self.half_extents.x
                + y.x.abs() * self.half_extents.y
                + z.x.abs() * self.half_extents.z,
            x.y.abs() * self.half_extents.x
                + y.y.abs() * self.half_extents.y
                + z.y.abs() * self.half_extents.z,
            x.z.abs() * self.half_extents.x
                + y.z.abs() * self.half_extents.y
                + z.z.abs() * self.half_extents.z,
        );
        let minimum = self.center - extents;
        let maximum = self.center + extents;
        if !x.is_finite()
            || !y.is_finite()
            || !z.is_finite()
            || !extents.is_finite()
            || !minimum.is_finite()
            || !maximum.is_finite()
        {
            return Err(SimulationError::InvalidOrientedBoxBounds);
        }
        Ok((minimum, maximum))
    }

    /// Checks all geometry, orientation, and material invariants.
    pub(crate) fn validate(self) -> Result<(), SimulationError> {
        if !self.center.is_finite()
            || !self.half_extents.is_finite()
            || self.half_extents.x <= 0.0
            || self.half_extents.y <= 0.0
            || self.half_extents.z <= 0.0
        {
            return Err(SimulationError::InvalidOrientedBoxBounds);
        }
        if !self.orientation.is_normalized() {
            return Err(SimulationError::InvalidOrientation);
        }
        self.material.validate()?;
        self.world_bounds()?;
        Ok(())
    }
}

/// Static environment geometry supported by this increment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StaticCollider {
    /// Infinite plane with one free half-space.
    Plane(StaticPlane),
    /// Finite axis-aligned box.
    Aabb(StaticAabb),
    /// Finite oriented box.
    OrientedBox(OrientedBox),
}

impl StaticCollider {
    pub(crate) fn material(self) -> Material {
        match self {
            Self::Plane(plane) => plane.material,
            Self::Aabb(aabb) => aabb.material,
            Self::OrientedBox(oriented_box) => oriented_box.material,
        }
    }

    pub(crate) fn validate(self) -> Result<(), SimulationError> {
        match self {
            Self::Plane(plane) => plane.validate(),
            Self::Aabb(aabb) => aabb.validate(),
            Self::OrientedBox(oriented_box) => oriented_box.validate(),
        }
    }
}

/// Stable world-local identifier for a static environment collider.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct StaticColliderId {
    pub(crate) world_id: u64,
    pub(crate) index: usize,
}

impl StaticColliderId {
    /// Returns the insertion-order index within the creating world.
    #[must_use]
    pub const fn index(self) -> usize {
        self.index
    }
}
