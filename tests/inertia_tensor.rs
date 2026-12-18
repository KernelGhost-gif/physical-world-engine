use physical_world_engine::{
    InertiaTensor, Material, Quaternion, SimulationError, SphereCollider, StaticPlane, Vec3, World,
};

fn material() -> Material {
    Material::new(0.0, 1.0, 0.8).unwrap()
}

#[test]
fn inertia_tensor_requires_positive_definiteness() {
    let tensor = InertiaTensor::new(2.0, 3.0, 4.0, 0.2, 0.1, 0.3).unwrap();
    assert_eq!(tensor.diagonal_components(), Vec3::new(2.0, 3.0, 4.0));
    assert_eq!(
        InertiaTensor::new(1.0, 1.0, 1.0, 1.0, 0.0, 0.0),
        Err(SimulationError::InvalidInertiaTensor)
    );
    assert_eq!(
        InertiaTensor::diagonal(1.0, 0.0, 1.0),
        Err(SimulationError::InvalidInertiaTensor)
    );
    assert_eq!(
        InertiaTensor::diagonal(f64::INFINITY, 1.0, 1.0),
        Err(SimulationError::InvalidInertiaTensor)
    );
}

#[test]
fn anisotropic_free_rotation_precesses_and_advances_orientation() {
    let mut world = World::new(0.01, Vec3::ZERO).unwrap();
    let body = world.add_particle(Vec3::ZERO, Vec3::ZERO, 1.0).unwrap();
    world
        .set_local_inertia_tensor(body, InertiaTensor::diagonal(1.0, 2.0, 3.0).unwrap())
        .unwrap();
    world
        .set_angular_velocity(body, Vec3::new(1.0, 0.7, 0.2))
        .unwrap();

    let initial_velocity = world.angular_velocity(body).unwrap();
    let initial_orientation = world.orientation(body).unwrap();
    world.step_fixed().unwrap();

    let next_velocity = world.angular_velocity(body).unwrap();
    let next_orientation = world.orientation(body).unwrap();
    assert_ne!(next_velocity, initial_velocity);
    assert_ne!(next_orientation, initial_orientation);
    assert!(next_orientation.is_normalized());
    assert!(world.total_energy_joules().unwrap().is_finite());
}

#[test]
fn torque_uses_full_body_space_inertia_and_rotates_body() {
    let mut world = World::new(0.1, Vec3::ZERO).unwrap();
    let body = world.add_particle(Vec3::ZERO, Vec3::ZERO, 1.0).unwrap();
    world
        .set_local_inertia_tensor(body, InertiaTensor::diagonal(2.0, 4.0, 8.0).unwrap())
        .unwrap();
    world.apply_torque(body, Vec3::new(4.0, 0.0, 0.0)).unwrap();
    world.step_fixed().unwrap();

    let angular_velocity = world.angular_velocity(body).unwrap();
    assert!((angular_velocity.x - 0.2).abs() < 1.0e-12);
    assert!(angular_velocity.y.abs() < 1.0e-12);
    assert!(angular_velocity.z.abs() < 1.0e-12);

    let rotated_x = world
        .orientation(body)
        .unwrap()
        .rotate(Vec3::new(1.0, 0.0, 0.0));
    assert!(rotated_x.y.abs() < 1.0e-10);
    assert!(rotated_x.z.abs() < 1.0e-10);
    assert!(rotated_x.x < 1.0);
}

#[test]
fn tensor_aware_contact_transfers_tangent_impulse_into_spin() {
    let mut world = World::new(1.0 / 120.0, Vec3::ZERO).unwrap();
    let body = world
        .add_particle(Vec3::new(0.0, 0.45, 0.0), Vec3::new(1.0, 0.0, 0.0), 1.0)
        .unwrap();
    world
        .add_sphere_collider(body, SphereCollider::new(0.5, material()).unwrap())
        .unwrap();
    world
        .set_local_inertia_tensor(body, InertiaTensor::diagonal(1.0, 2.0, 4.0).unwrap())
        .unwrap();
    world
        .add_static_plane(
            StaticPlane::new(Vec3::new(0.0, 1.0, 0.0), 0.0, material()).unwrap(),
        )
        .unwrap();

    world.step_fixed().unwrap();
    let spin = world.angular_velocity(body).unwrap();
    assert!(spin.z.abs() > 1.0e-8);
    assert!(spin.is_finite());
}

#[test]
fn orientation_setter_normalizes_and_rejects_zero_quaternions() {
    let mut world = World::new(0.01, Vec3::ZERO).unwrap();
    let body = world.add_particle(Vec3::ZERO, Vec3::ZERO, 1.0).unwrap();
    world
        .set_orientation(body, Quaternion::new(2.0, 0.0, 0.0, 0.0))
        .unwrap();
    assert_eq!(world.orientation(body), Some(Quaternion::IDENTITY));
    assert_eq!(
        world.set_orientation(body, Quaternion::new(0.0, 0.0, 0.0, 0.0)),
        Err(SimulationError::InvalidOrientation)
    );
}
