use physical_world_engine::{
    CandidateTarget, Material, OrientedBox, Quaternion, SceneSpec, SimulationError,
    SphereCollider, StaticAabb, StaticCollider, StaticColliderSpec, Vec3, World,
};

fn material() -> Material {
    Material::new(0.0, 0.8, 0.5).unwrap()
}

fn sphere_world(position: Vec3) -> (World, physical_world_engine::BodyId) {
    let mut world = World::new(1.0 / 240.0, Vec3::new(0.0, -9.81, 0.0)).unwrap();
    let body = world.add_particle(position, Vec3::ZERO, 1.0).unwrap();
    world
        .add_sphere_collider(body, SphereCollider::new(0.5, material()).unwrap())
        .unwrap();
    (world, body)
}

#[test]
fn quaternion_axis_angle_rotation_and_inverse_are_consistent() {
    let orientation = Quaternion::from_axis_angle(
        Vec3::new(0.0, 0.0, 4.0),
        core::f64::consts::FRAC_PI_2,
    )
    .unwrap();
    let rotated = orientation.rotate(Vec3::new(1.0, 0.0, 0.0));
    assert!(rotated.x.abs() < 1.0e-12);
    assert!((rotated.y - 1.0).abs() < 1.0e-12);
    assert!(rotated.z.abs() < 1.0e-12);

    let restored = orientation.inverse_rotate(rotated);
    assert!((restored.x - 1.0).abs() < 1.0e-12);
    assert!(restored.y.abs() < 1.0e-12);
    assert!(restored.z.abs() < 1.0e-12);
}

#[test]
fn quaternion_and_oriented_box_validation_reject_invalid_geometry() {
    assert_eq!(
        Quaternion::new(0.0, 0.0, 0.0, 0.0).normalized(),
        Err(SimulationError::InvalidOrientation)
    );
    assert_eq!(
        Quaternion::from_axis_angle(Vec3::ZERO, 1.0),
        Err(SimulationError::InvalidOrientation)
    );
    assert_eq!(
        Quaternion::from_axis_angle(Vec3::new(1.0, 0.0, 0.0), f64::NAN),
        Err(SimulationError::InvalidOrientation)
    );
    assert_eq!(
        OrientedBox::new(
            Vec3::ZERO,
            Vec3::new(1.0, 0.0, 1.0),
            Quaternion::IDENTITY,
            material(),
        )
        .err(),
        Some(SimulationError::InvalidOrientedBoxBounds)
    );
    assert_eq!(
        OrientedBox::new(
            Vec3::new(f64::INFINITY, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 1.0),
            Quaternion::IDENTITY,
            material(),
        )
        .err(),
        Some(SimulationError::InvalidOrientedBoxBounds)
    );
    assert_eq!(
        OrientedBox::new(
            Vec3::new(1.0e308, 0.0, 0.0),
            Vec3::new(1.0e308, 1.0, 1.0),
            Quaternion::IDENTITY,
            material(),
        )
        .err(),
        Some(SimulationError::InvalidOrientedBoxBounds)
    );
}

#[test]
fn oriented_box_rotates_sphere_contact_manifold_back_to_world_space() {
    let orientation = Quaternion::from_axis_angle(
        Vec3::new(0.0, 0.0, 1.0),
        core::f64::consts::FRAC_PI_4,
    )
    .unwrap();
    let expected_normal = orientation.rotate(Vec3::new(0.0, 1.0, 0.0));
    let sphere_center = expected_normal * (0.1 + 0.5 - 0.005);
    let (mut world, body) = sphere_world(sphere_center);
    let oriented_box = OrientedBox::new(
        Vec3::ZERO,
        Vec3::new(1.0, 0.1, 1.0),
        orientation,
        material(),
    )
    .unwrap();
    let box_id = world.add_static_oriented_box(oriented_box).unwrap();

    world.step_fixed().unwrap();

    let manifold = world.contact_manifolds().next().unwrap();
    assert_eq!(manifold.body, body);
    assert_eq!(manifold.other, CandidateTarget::Static(box_id));
    assert!(manifold.normal.dot(expected_normal) > 1.0 - 1.0e-12);
    assert!(manifold.contact_point.is_finite());
    assert!((manifold.penetration_depth_m - 0.005).abs() < 1.0e-3);

    match world.static_collider(box_id).unwrap() {
        StaticCollider::OrientedBox(stored) => assert_eq!(stored, oriented_box),
        other => panic!("unexpected collider: {other:?}"),
    }
}

#[test]
fn oriented_box_broadphase_bounds_enclose_rotated_faces() {
    let orientation = Quaternion::from_axis_angle(
        Vec3::new(0.0, 1.0, 0.0),
        core::f64::consts::FRAC_PI_4,
    )
    .unwrap();
    let oriented_box = OrientedBox::new(
        Vec3::new(2.0, 0.0, -1.0),
        Vec3::new(1.0, 0.1, 0.2),
        orientation,
        material(),
    )
    .unwrap();
    let local_center = Vec3::new(1.0 + 0.5 - 0.002, 0.0, 0.0);
    let world_center = oriented_box.center + orientation.rotate(local_center);
    let (mut world, body) = sphere_world(world_center);
    let box_id = world.add_static_oriented_box(oriented_box).unwrap();

    let candidates = world.broad_phase_candidates().unwrap();
    assert!(candidates.iter().any(|pair| {
        pair.body == body && pair.target == CandidateTarget::Static(box_id)
    }));
}

#[test]
fn identity_oriented_box_matches_equivalent_aabb_contact() {
    let center = Vec3::ZERO;
    let half_extents = Vec3::new(1.0, 0.25, 1.0);
    let sphere_center = Vec3::new(0.2, 0.7, 0.1);
    let (mut aabb_world, _) = sphere_world(sphere_center);
    let (mut obb_world, _) = sphere_world(sphere_center);

    aabb_world
        .add_static_aabb(
            StaticAabb::new(
                center - half_extents,
                center + half_extents,
                material(),
            )
            .unwrap(),
        )
        .unwrap();
    obb_world
        .add_static_oriented_box(
            OrientedBox::new(center, half_extents, Quaternion::IDENTITY, material()).unwrap(),
        )
        .unwrap();

    aabb_world.step_fixed().unwrap();
    obb_world.step_fixed().unwrap();
    let aabb_contact = *aabb_world.contact_manifolds().next().unwrap();
    let obb_contact = *obb_world.contact_manifolds().next().unwrap();

    assert_eq!(aabb_contact.normal, obb_contact.normal);
    assert_eq!(aabb_contact.contact_point, obb_contact.contact_point);
    assert_eq!(
        aabb_contact.penetration_depth_m,
        obb_contact.penetration_depth_m
    );
}

#[test]
fn scene_schema_v3_ingests_oriented_static_geometry() {
    let orientation =
        Quaternion::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), 0.25).unwrap();
    let mut scene = SceneSpec::new(1.0 / 240.0, Vec3::ZERO);
    scene.static_colliders.push(StaticColliderSpec::OrientedBox {
        center: Vec3::new(1.0, 2.0, 3.0),
        half_extents: Vec3::new(2.0, 0.5, 1.0),
        orientation,
        material: material(),
    });

    let world = World::from_scene(&scene).unwrap();
    let id = world.static_collider_id(0).unwrap();
    match world.static_collider(id).unwrap() {
        StaticCollider::OrientedBox(oriented_box) => {
            assert_eq!(oriented_box.center, Vec3::new(1.0, 2.0, 3.0));
            assert_eq!(oriented_box.orientation, orientation);
        }
        other => panic!("unexpected collider: {other:?}"),
    }
}
