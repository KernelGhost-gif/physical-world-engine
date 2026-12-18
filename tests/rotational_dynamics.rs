use physical_world_engine::{
    DynamicBodySpec, Material, SceneSpec, SimulationError, SphereCollider, StaticPlane, Vec3, World,
};

fn material(restitution: f64, static_friction: f64, dynamic_friction: f64) -> Material {
    Material::new(restitution, static_friction, dynamic_friction).unwrap()
}

#[test]
fn applied_torque_updates_spin_and_angular_momentum() {
    let mut world = World::new(0.01, Vec3::ZERO).unwrap();
    let body = world.add_particle(Vec3::ZERO, Vec3::ZERO, 2.0).unwrap();
    world
        .add_sphere_collider(
            body,
            SphereCollider::new(0.5, material(0.0, 0.0, 0.0)).unwrap(),
        )
        .unwrap();

    world.apply_torque(body, Vec3::new(0.0, 0.0, 1.0)).unwrap();
    world.step_fixed().unwrap();

    let omega = world.angular_velocity(body).unwrap();
    assert!((omega.z - 0.05).abs() < 1.0e-12);
    assert_eq!(omega.x, 0.0);
    assert_eq!(omega.y, 0.0);

    // I = 2/5 * 2 kg * (0.5 m)^2 = 0.2 kg m^2.
    let angular_momentum = world.total_angular_momentum_kg_m2_per_s().unwrap();
    assert!((angular_momentum.z - 0.01).abs() < 1.0e-12);

    let energy = world.total_energy_joules().unwrap();
    assert!((energy - 0.00025).abs() < 1.0e-12);
}

#[test]
fn torque_accumulates_and_point_masses_reject_rotation() {
    let mut world = World::new(0.01, Vec3::ZERO).unwrap();
    let point = world.add_particle(Vec3::ZERO, Vec3::ZERO, 1.0).unwrap();

    assert_eq!(
        world.apply_torque(point, Vec3::new(0.0, 0.0, 1.0)),
        Err(SimulationError::RotationalDynamicsRequiresSphereCollider)
    );
    assert_eq!(
        world.set_angular_velocity(point, Vec3::new(0.0, 0.0, 1.0)),
        Err(SimulationError::RotationalDynamicsRequiresSphereCollider)
    );
    assert_eq!(world.angular_velocity(point), Some(Vec3::ZERO));

    let sphere = world.add_particle(Vec3::ZERO, Vec3::ZERO, 1.0).unwrap();
    world
        .add_sphere_collider(
            sphere,
            SphereCollider::new(0.5, material(0.0, 0.0, 0.0)).unwrap(),
        )
        .unwrap();
    world
        .apply_torque(sphere, Vec3::new(0.0, 0.0, 0.5))
        .unwrap();
    world
        .apply_torque(sphere, Vec3::new(0.0, 0.0, 0.5))
        .unwrap();
    world.step_fixed().unwrap();

    // I = 0.1 kg m^2, so alpha = 10 rad/s^2 and delta-omega = 0.1 rad/s.
    assert!((world.angular_velocity(sphere).unwrap().z - 0.1).abs() < 1.0e-12);
}

#[test]
fn sliding_sphere_receives_spin_from_friction_and_reaches_rolling_contact() {
    let surface = material(0.0, 0.8, 0.5);
    let mut world = World::new(1.0 / 240.0, Vec3::new(0.0, -9.81, 0.0)).unwrap();
    world
        .add_static_plane(StaticPlane::new(Vec3::new(0.0, 1.0, 0.0), 0.0, surface).unwrap())
        .unwrap();

    let body = world
        .add_particle(Vec3::new(0.0, 0.5, 0.0), Vec3::new(1.0, 0.0, 0.0), 1.0)
        .unwrap();
    world
        .add_sphere_collider(body, SphereCollider::new(0.5, surface).unwrap())
        .unwrap();
    world.enable_rotational_dynamics(body).unwrap();

    let initial_energy = world.total_energy_joules().unwrap();
    for _ in 0..240 {
        world.step_fixed().unwrap();
    }

    let state = world.particle(body).unwrap();
    let omega = world.angular_velocity(body).unwrap();
    assert!(omega.z < -0.5, "friction did not generate spin: {omega:?}");
    assert!(
        (state.velocity.x + omega.z * 0.5).abs() < 2.0e-3,
        "contact should approach the rolling condition: v={} omega_z={}",
        state.velocity.x,
        omega.z
    );
    assert!(state.velocity.x > 0.0);
    assert!(world.total_energy_joules().unwrap() <= initial_energy + 1.0e-8);
}

#[test]
fn sphere_torque_is_transactional_when_angular_state_overflows() {
    let mut world = World::new(0.01, Vec3::ZERO).unwrap();
    let body = world.add_particle(Vec3::ZERO, Vec3::ZERO, 1.0).unwrap();
    world
        .add_sphere_collider(
            body,
            SphereCollider::new(1.0e-100, material(0.0, 0.0, 0.0)).unwrap(),
        )
        .unwrap();
    world
        .apply_torque(body, Vec3::new(1.0e200, 0.0, 0.0))
        .unwrap();

    let before = world.particle(body).unwrap();
    assert_eq!(world.step_fixed(), Err(SimulationError::StateOverflow));
    assert_eq!(world.particle(body).unwrap(), before);
    assert_eq!(world.angular_velocity(body), Some(Vec3::ZERO));
    assert_eq!(world.step_index(), 0);
    assert_eq!(world.elapsed_seconds(), 0.0);

    // A larger sphere has representable inverse inertia; the retained torque
    // can then be consumed by a successful step.
    world
        .add_sphere_collider(
            body,
            SphereCollider::new(1.0, material(0.0, 0.0, 0.0)).unwrap(),
        )
        .unwrap();
    world.step_fixed().unwrap();
    assert!(world.angular_velocity(body).unwrap().x.is_finite());
    assert_eq!(world.step_index(), 1);
}

#[test]
fn scene_schema_v2_preserves_initial_spherical_spin() {
    let surface = material(0.0, 0.5, 0.3);
    let expected = Vec3::new(0.25, -0.5, 1.5);
    let mut scene = SceneSpec::new(0.01, Vec3::ZERO);
    scene.bodies.push(DynamicBodySpec {
        mass_kg: 3.0,
        position: Vec3::new(1.0, 2.0, 3.0),
        velocity: Vec3::new(0.1, 0.2, 0.3),
        angular_velocity: expected,
        rotational_dynamics_enabled: true,
        collider: Some(SphereCollider::new(0.25, surface).unwrap()),
    });

    let world = World::from_scene(&scene).unwrap();
    let first_body = world.body_id(0).unwrap();
    assert_eq!(world.angular_velocity(first_body), Some(expected));
    assert!(world.body_id(1).is_none());
}

#[test]
fn zero_spin_tiny_spheres_remain_valid_for_setup_and_diagnostics() {
    let mut world = World::new(0.01, Vec3::ZERO).unwrap();
    let body = world
        .add_particle(Vec3::ZERO, Vec3::ZERO, 1.0e-309)
        .unwrap();
    world
        .add_sphere_collider(
            body,
            SphereCollider::new(0.5, material(0.0, 0.0, 0.0)).unwrap(),
        )
        .unwrap();
    world.set_angular_velocity(body, Vec3::ZERO).unwrap();
    world.apply_torque(body, Vec3::ZERO).unwrap();

    assert_eq!(world.angular_velocity(body), Some(Vec3::ZERO));
    assert_eq!(
        world.total_angular_momentum_kg_m2_per_s().unwrap(),
        Vec3::ZERO
    );
    assert_eq!(world.total_energy_joules().unwrap(), 0.0);
    world.step_fixed().unwrap();
    assert_eq!(world.step_index(), 1);
}

#[test]
fn scene_ingestion_does_not_require_representable_inertia_for_zero_spin() {
    let mut scene = SceneSpec::new(0.01, Vec3::ZERO);
    scene.bodies.push(DynamicBodySpec {
        mass_kg: 1.0e-309,
        position: Vec3::ZERO,
        velocity: Vec3::ZERO,
        angular_velocity: Vec3::ZERO,
        rotational_dynamics_enabled: false,
        collider: Some(SphereCollider::new(0.5, material(0.0, 0.0, 0.0)).unwrap()),
    });

    let world = World::from_scene(&scene).unwrap();
    assert_eq!(world.len(), 1);
    assert_eq!(world.total_energy_joules().unwrap(), 0.0);
}
