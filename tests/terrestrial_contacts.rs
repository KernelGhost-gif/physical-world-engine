use std::collections::HashSet;

use physical_world_engine::{
    CandidatePair, CandidateTarget, CoordinateConvention, DynamicBodySpec, Material, SceneSpec,
    SimulationError, SphereCollider, StaticAabb, StaticColliderSpec, StaticPlane, Vec3, World,
};

fn material(restitution: f64, static_friction: f64, dynamic_friction: f64) -> Material {
    Material::new(restitution, static_friction, dynamic_friction).unwrap()
}

fn add_plane_world(
    dt: f64,
    gravity: Vec3,
    sphere_material: Material,
    plane_material: Material,
    position: Vec3,
    velocity: Vec3,
    radius: f64,
) -> (World, physical_world_engine::BodyId) {
    let mut world = World::new(dt, gravity).unwrap();
    world
        .add_static_plane(StaticPlane::new(Vec3::new(0.0, 1.0, 0.0), 0.0, plane_material).unwrap())
        .unwrap();
    let body = world.add_particle(position, velocity, 1.0).unwrap();
    world
        .add_sphere_collider(body, SphereCollider::new(radius, sphere_material).unwrap())
        .unwrap();
    (world, body)
}

fn collect_bounce_peaks(restitution: f64, initial_drop_height: f64, peak_count: usize) -> Vec<f64> {
    let dt = 0.001;
    let mat = material(restitution, 0.0, 0.0);
    let (mut world, body) = add_plane_world(
        dt,
        Vec3::new(0.0, -9.81, 0.0),
        mat,
        mat,
        Vec3::new(0.0, 0.5 + initial_drop_height, 0.0),
        Vec3::ZERO,
        0.5,
    );

    let mut peaks = Vec::new();
    let mut rising = false;
    let mut peak = 0.0_f64;

    for _ in 0..20_000 {
        world.step_fixed().unwrap();
        let state = world.particle(body).unwrap();
        let height = state.position.y - 0.5;

        if state.velocity.y > 0.0 {
            rising = true;
            peak = peak.max(height);
        } else if rising {
            peaks.push(peak);
            rising = false;
            peak = 0.0;
            if peaks.len() >= peak_count {
                break;
            }
        }
    }

    peaks
}

#[test]
fn elastic_sphere_plane_bounce_returns_to_initial_drop_height() {
    let peaks = collect_bounce_peaks(1.0, 2.0, 1);
    assert_eq!(peaks.len(), 1);
    assert!(
        (peaks[0] - 2.0).abs() < 0.02,
        "bounce height was {}",
        peaks[0]
    );
}

#[test]
fn inelastic_bounce_height_ratio_matches_restitution_squared() {
    let restitution = 0.8;
    let peaks = collect_bounce_peaks(restitution, 2.0, 2);
    assert_eq!(peaks.len(), 2);
    let ratio = peaks[1] / peaks[0];
    assert!(
        (ratio - restitution * restitution).abs() < 0.02,
        "measured ratio {ratio}, expected {}",
        restitution * restitution
    );
}

#[test]
fn equal_mass_elastic_sphere_collision_swaps_velocities() {
    let mat = material(1.0, 0.0, 0.0);
    let mut world = World::new(0.4, Vec3::ZERO).unwrap();
    let a = world
        .add_particle(Vec3::new(-0.8, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0), 1.0)
        .unwrap();
    let b = world
        .add_particle(Vec3::new(0.8, 0.0, 0.0), Vec3::new(-1.0, 0.0, 0.0), 1.0)
        .unwrap();
    world
        .add_sphere_collider(a, SphereCollider::new(0.5, mat).unwrap())
        .unwrap();
    world
        .add_sphere_collider(b, SphereCollider::new(0.5, mat).unwrap())
        .unwrap();

    let before_energy = world.total_energy_joules().unwrap();
    let before_momentum = world.total_linear_momentum_kg_m_per_s().unwrap();
    world.step_fixed().unwrap();

    let state_a = world.particle(a).unwrap();
    let state_b = world.particle(b).unwrap();
    assert!((state_a.velocity.x + 1.0).abs() < 1.0e-12);
    assert!((state_b.velocity.x - 1.0).abs() < 1.0e-12);
    assert!((world.total_energy_joules().unwrap() - before_energy).abs() < 1.0e-12);
    let after_momentum = world.total_linear_momentum_kg_m_per_s().unwrap();
    assert!((after_momentum.x - before_momentum.x).abs() < 1.0e-12);
}

#[test]
fn unequal_mass_elastic_collision_conserves_momentum_and_kinetic_energy() {
    let mat = material(1.0, 0.0, 0.0);
    let mut world = World::new(0.4, Vec3::ZERO).unwrap();
    let a = world
        .add_particle(Vec3::new(-0.7, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0), 2.0)
        .unwrap();
    let b = world
        .add_particle(Vec3::new(0.7, 0.0, 0.0), Vec3::ZERO, 1.0)
        .unwrap();
    world
        .add_sphere_collider(a, SphereCollider::new(0.5, mat).unwrap())
        .unwrap();
    world
        .add_sphere_collider(b, SphereCollider::new(0.5, mat).unwrap())
        .unwrap();

    let initial_energy = world.total_energy_joules().unwrap();
    let initial_momentum = world.total_linear_momentum_kg_m_per_s().unwrap();
    world.step_fixed().unwrap();

    let final_energy = world.total_energy_joules().unwrap();
    let final_momentum = world.total_linear_momentum_kg_m_per_s().unwrap();
    assert!((final_energy - initial_energy).abs() < 1.0e-11);
    assert!((final_momentum.x - initial_momentum.x).abs() < 1.0e-11);

    let state_a = world.particle(a).unwrap();
    let state_b = world.particle(b).unwrap();
    assert!((state_a.velocity.x - (1.0 / 3.0)).abs() < 1.0e-11);
    assert!((state_b.velocity.x - (4.0 / 3.0)).abs() < 1.0e-11);
}

#[test]
fn isolated_inelastic_collision_does_not_increase_mechanical_energy() {
    let mat = material(0.35, 0.0, 0.0);
    let mut world = World::new(0.4, Vec3::ZERO).unwrap();
    let a = world
        .add_particle(Vec3::new(-0.8, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0), 1.0)
        .unwrap();
    let b = world
        .add_particle(Vec3::new(0.8, 0.0, 0.0), Vec3::new(-1.0, 0.0, 0.0), 1.0)
        .unwrap();
    world
        .add_sphere_collider(a, SphereCollider::new(0.5, mat).unwrap())
        .unwrap();
    world
        .add_sphere_collider(b, SphereCollider::new(0.5, mat).unwrap())
        .unwrap();

    let before = world.total_energy_joules().unwrap();
    world.step_fixed().unwrap();
    let after = world.total_energy_joules().unwrap();
    assert!(
        after <= before + 1.0e-12,
        "energy increased from {before} to {after}"
    );
}

#[test]
fn sliding_on_flat_plane_has_coulomb_deceleration_and_correct_stopping_distance() {
    let dt = 0.001;
    let mat = material(0.0, 0.8, 0.5);
    let (mut world, body) = add_plane_world(
        dt,
        Vec3::new(0.0, -9.81, 0.0),
        mat,
        mat,
        Vec3::new(0.0, 0.5, 0.0),
        Vec3::new(3.0, 0.0, 0.0),
        0.5,
    );

    for _ in 0..200 {
        world.step_fixed().unwrap();
    }
    let velocity_after = world.particle(body).unwrap().velocity.x;
    let measured_acceleration = (3.0 - velocity_after) / 0.2;
    assert!((measured_acceleration - 0.5 * 9.81).abs() < 0.03);

    let (mut stopping_world, stopping_body) = add_plane_world(
        dt,
        Vec3::new(0.0, -9.81, 0.0),
        mat,
        mat,
        Vec3::new(0.0, 0.5, 0.0),
        Vec3::new(2.0, 0.0, 0.0),
        0.5,
    );
    let initial_x = stopping_world.particle(stopping_body).unwrap().position.x;

    for _ in 0..2_000 {
        stopping_world.step_fixed().unwrap();
        if stopping_world.particle(stopping_body).unwrap().velocity.x <= 1.0e-8 {
            break;
        }
    }

    let final_state = stopping_world.particle(stopping_body).unwrap();
    let stopping_distance = final_state.position.x - initial_x;
    let analytical_distance = 2.0_f64.powi(2) / (2.0 * 0.5 * 9.81);
    assert!(final_state.velocity.x >= -1.0e-10);
    assert!((stopping_distance - analytical_distance).abs() < 0.015);
}

fn inclined_plane_world(
    angle_radians: f64,
    material: Material,
) -> (World, physical_world_engine::BodyId, Vec3) {
    let normal = Vec3::new(-angle_radians.sin(), angle_radians.cos(), 0.0);
    let downhill = Vec3::new(angle_radians.cos(), angle_radians.sin(), 0.0);
    let mut world = World::new(0.001, Vec3::new(0.0, -9.81, 0.0)).unwrap();
    world
        .add_static_plane(StaticPlane::new(normal, 0.0, material).unwrap())
        .unwrap();
    let body = world.add_particle(normal * 0.5, Vec3::ZERO, 1.0).unwrap();
    world
        .add_sphere_collider(body, SphereCollider::new(0.5, material).unwrap())
        .unwrap();
    (world, body, downhill)
}

#[test]
fn static_friction_holds_sphere_on_incline_below_critical_angle() {
    let mat = material(0.0, 0.8, 0.5);
    let (mut world, body, _) = inclined_plane_world(20.0_f64.to_radians(), mat);

    for _ in 0..1_000 {
        world.step_fixed().unwrap();
    }

    let state = world.particle(body).unwrap();
    assert!(state.velocity.length() < 1.0e-6);
    // Static friction must cancel tangential position drift as well as velocity.
    assert!(
        state
            .position
            .dot(Vec3::new(
                20.0_f64.to_radians().cos(),
                20.0_f64.to_radians().sin(),
                0.0
            ))
            .abs()
            < 1.0e-6
    );
}

#[test]
fn incline_slides_when_tangent_gravity_exceeds_static_friction() {
    let mat = material(0.0, 0.8, 0.5);
    let (mut world, body, downhill) = inclined_plane_world(40.0_f64.to_radians(), mat);

    for _ in 0..300 {
        world.step_fixed().unwrap();
    }

    let state = world.particle(body).unwrap();
    assert!(state.velocity.dot(downhill) < -0.1);
}

#[test]
fn resting_contact_remains_stable_for_two_thousand_steps() {
    let mat = material(0.0, 0.8, 0.5);
    let (mut world, body) = add_plane_world(
        0.01,
        Vec3::new(0.0, -9.81, 0.0),
        mat,
        mat,
        Vec3::new(0.0, 0.5, 0.0),
        Vec3::ZERO,
        0.5,
    );
    let initial_energy = world.total_energy_joules().unwrap();

    for _ in 0..2_000 {
        world.step_fixed().unwrap();
    }

    let state = world.particle(body).unwrap();
    assert!(
        state.position.y >= 0.497,
        "resting body sank to {}",
        state.position.y
    );
    assert!(
        state.position.y <= 0.502,
        "resting body floated to {}",
        state.position.y
    );
    assert!(state.velocity.length() < 1.0e-7);
    let final_energy = world.total_energy_joules().unwrap();
    assert!(final_energy <= initial_energy + 1.0e-5);
}

fn run_aabb_contact(position: Vec3, radius: f64) -> (Vec3, Vec3, f64) {
    let mat = material(0.0, 0.0, 0.0);
    let mut world = World::new(0.01, Vec3::ZERO).unwrap();
    world
        .add_static_aabb(
            StaticAabb::new(Vec3::new(-1.0, -1.0, -1.0), Vec3::new(1.0, 1.0, 1.0), mat).unwrap(),
        )
        .unwrap();
    let body = world.add_particle(position, Vec3::ZERO, 1.0).unwrap();
    world
        .add_sphere_collider(body, SphereCollider::new(radius, mat).unwrap())
        .unwrap();
    world.step_fixed().unwrap();

    let manifold = world.contact_manifolds().next().unwrap();
    let state = world.particle(body).unwrap();
    (
        state.position,
        manifold.normal,
        manifold.penetration_depth_m,
    )
}

#[test]
fn sphere_aabb_face_edge_corner_and_embedded_manifolds_are_finite() {
    let (face_position, face_normal, face_penetration) =
        run_aabb_contact(Vec3::new(1.4, 0.0, 0.0), 0.6);
    assert!(face_normal.x > 0.99);
    assert!(face_penetration > 0.0);
    assert!(face_position.x > 1.4);

    let (edge_position, edge_normal, edge_penetration) =
        run_aabb_contact(Vec3::new(1.4, 1.4, 0.0), 0.6);
    assert!(edge_normal.x > 0.6 && edge_normal.y > 0.6);
    assert!(edge_penetration > 0.0);
    assert!(edge_position.x > 1.4 && edge_position.y > 1.4);

    let (corner_position, corner_normal, corner_penetration) =
        run_aabb_contact(Vec3::new(1.3, 1.3, 1.3), 0.6);
    assert!(corner_normal.x > 0.5 && corner_normal.y > 0.5 && corner_normal.z > 0.5);
    assert!(corner_penetration > 0.0);
    assert!(corner_position.x > 1.3);

    let (inside_position, inside_normal, inside_penetration) = run_aabb_contact(Vec3::ZERO, 0.5);
    assert!(inside_normal.is_finite());
    assert!(inside_normal.x < -0.99);
    assert!(inside_penetration > 1.0);
    assert!(inside_position.x < 0.0);
}

#[test]
fn broad_phase_candidates_are_deterministic_and_include_all_brute_force_contacts() {
    let mat = material(0.0, 0.5, 0.3);
    let mut world = World::new(0.01, Vec3::ZERO).unwrap();
    let plane_id = world
        .add_static_plane(StaticPlane::new(Vec3::new(0.0, 1.0, 0.0), 0.0, mat).unwrap())
        .unwrap();
    let box_id = world
        .add_static_aabb(
            StaticAabb::new(Vec3::new(-0.5, -0.5, -0.5), Vec3::new(0.5, 0.5, 0.5), mat).unwrap(),
        )
        .unwrap();

    let positions = [
        Vec3::new(-0.2, 0.4, 0.0),
        Vec3::new(0.25, 0.4, 0.0),
        Vec3::new(2.0, 2.0, 0.0),
        Vec3::new(0.5, 0.5, 0.5),
        Vec3::new(-0.45, 0.45, 0.45),
    ];
    let mut bodies = Vec::new();
    for position in positions {
        let body = world.add_particle(position, Vec3::ZERO, 1.0).unwrap();
        world
            .add_sphere_collider(body, SphereCollider::new(0.2, mat).unwrap())
            .unwrap();
        bodies.push(body);
    }

    let candidates = world.broad_phase_candidates().unwrap().to_vec();
    let candidate_set: HashSet<CandidatePair> = candidates.iter().copied().collect();
    let repeated = world.broad_phase_candidates().unwrap().to_vec();
    assert_eq!(candidates, repeated);

    for i in 0..bodies.len() {
        for j in (i + 1)..bodies.len() {
            let a = world.particle(bodies[i]).unwrap();
            let b = world.particle(bodies[j]).unwrap();
            let delta = a.position - b.position;
            let distance = delta.length();
            if distance <= 0.4 + 1.0e-12 {
                assert!(candidate_set.contains(&CandidatePair {
                    body: bodies[i],
                    target: CandidateTarget::Body(bodies[j]),
                }));
            }
        }
    }

    for body in bodies.iter().copied() {
        let state = world.particle(body).unwrap();
        let plane_distance = state.position.y;
        if plane_distance <= 0.2 + 1.0e-12 {
            assert!(candidate_set.contains(&CandidatePair {
                body,
                target: CandidateTarget::Static(plane_id),
            }));
        }

        let closest = Vec3::new(
            state.position.x.clamp(-0.5, 0.5),
            state.position.y.clamp(-0.5, 0.5),
            state.position.z.clamp(-0.5, 0.5),
        );
        if (state.position - closest).length() <= 0.2 + 1.0e-12 {
            assert!(candidate_set.contains(&CandidatePair {
                body,
                target: CandidateTarget::Static(box_id),
            }));
        }
    }
}

fn deterministic_world() -> (World, Vec<physical_world_engine::BodyId>) {
    let mat = material(0.65, 0.7, 0.4);
    let (mut world, first) = add_plane_world(
        1.0 / 240.0,
        Vec3::new(0.0, -9.81, 0.0),
        mat,
        mat,
        Vec3::new(0.0, 1.5, 0.0),
        Vec3::ZERO,
        0.25,
    );
    let second = world
        .add_particle(Vec3::new(0.2, 3.0, 0.0), Vec3::ZERO, 2.0)
        .unwrap();
    world
        .add_sphere_collider(second, SphereCollider::new(0.3, mat).unwrap())
        .unwrap();
    (world, vec![first, second])
}

#[test]
fn identical_contact_worlds_produce_identical_trajectories() {
    let (mut first, first_ids) = deterministic_world();
    let (mut second, second_ids) = deterministic_world();

    for _ in 0..2_000 {
        first.step_fixed().unwrap();
        second.step_fixed().unwrap();
        for (a, b) in first_ids.iter().zip(second_ids.iter()) {
            assert_eq!(first.particle(*a), second.particle(*b));
        }
    }
    assert_eq!(first.step_index(), second.step_index());
    assert_eq!(first.elapsed_seconds(), second.elapsed_seconds());
}

#[test]
fn valid_scene_spec_constructs_and_simulates_a_tabletop_drop() {
    let mat = material(0.1, 0.7, 0.45);
    let mut scene = SceneSpec::new(1.0 / 240.0, Vec3::new(0.0, -9.81, 0.0));
    scene.static_colliders.push(StaticColliderSpec::Plane {
        normal: Vec3::new(0.0, 1.0, 0.0),
        offset_m: 0.0,
        material: mat,
    });
    scene.static_colliders.push(StaticColliderSpec::Aabb {
        min: Vec3::new(1.0, 0.0, -1.0),
        max: Vec3::new(2.0, 0.5, 1.0),
        material: mat,
    });
    scene.bodies.push(DynamicBodySpec {
        mass_kg: 1.0,
        position: Vec3::new(0.0, 2.0, 0.0),
        velocity: Vec3::ZERO,
        angular_velocity: Vec3::ZERO,
        rotational_dynamics_enabled: false,
        collider: Some(SphereCollider::new(0.25, mat).unwrap()),
    });
    scene.bodies.push(DynamicBodySpec {
        mass_kg: 2.0,
        position: Vec3::new(0.0, 3.0, 0.0),
        velocity: Vec3::ZERO,
        angular_velocity: Vec3::ZERO,
        rotational_dynamics_enabled: false,
        collider: Some(SphereCollider::new(0.2, mat).unwrap()),
    });

    let mut world = World::from_scene(&scene).unwrap();
    assert_eq!(world.len(), 2);
    for _ in 0..1_000 {
        world.step_fixed().unwrap();
    }
    assert_eq!(world.step_index(), 1_000);
    assert!(world.total_energy_joules().unwrap().is_finite());
}

#[test]
fn invalid_scene_specs_fail_with_structured_errors() {
    let mat = material(0.0, 0.5, 0.3);

    let mut bad_version = SceneSpec::new(0.01, Vec3::ZERO);
    bad_version.schema_version += 1;
    assert_eq!(
        World::from_scene(&bad_version).err(),
        Some(SimulationError::UnsupportedSceneVersion)
    );

    let mut bad_coordinates = SceneSpec::new(0.01, Vec3::ZERO);
    bad_coordinates.coordinate_convention = CoordinateConvention::RightHandedZUpMetres;
    assert_eq!(
        World::from_scene(&bad_coordinates).err(),
        Some(SimulationError::UnsupportedCoordinateConvention)
    );

    let mut bad_radius = SceneSpec::new(0.01, Vec3::ZERO);
    bad_radius.bodies.push(DynamicBodySpec {
        mass_kg: 1.0,
        position: Vec3::ZERO,
        velocity: Vec3::ZERO,
        angular_velocity: Vec3::ZERO,
        rotational_dynamics_enabled: false,
        collider: Some(SphereCollider {
            radius_m: -0.1,
            material: mat,
        }),
    });
    assert_eq!(
        World::from_scene(&bad_radius).err(),
        Some(SimulationError::InvalidColliderRadius)
    );

    let mut bad_restitution = SceneSpec::new(0.01, Vec3::ZERO);
    bad_restitution.bodies.push(DynamicBodySpec {
        mass_kg: 1.0,
        position: Vec3::ZERO,
        velocity: Vec3::ZERO,
        angular_velocity: Vec3::ZERO,
        rotational_dynamics_enabled: false,
        collider: Some(SphereCollider {
            radius_m: 0.5,
            material: Material {
                restitution: 1.1,
                static_friction: 0.5,
                dynamic_friction: 0.3,
            },
        }),
    });
    assert_eq!(
        World::from_scene(&bad_restitution).err(),
        Some(SimulationError::InvalidRestitution)
    );

    let mut bad_friction = SceneSpec::new(0.01, Vec3::ZERO);
    bad_friction.bodies.push(DynamicBodySpec {
        mass_kg: 1.0,
        position: Vec3::ZERO,
        velocity: Vec3::ZERO,
        angular_velocity: Vec3::ZERO,
        rotational_dynamics_enabled: false,
        collider: Some(SphereCollider {
            radius_m: 0.5,
            material: Material {
                restitution: 0.0,
                static_friction: 0.2,
                dynamic_friction: 0.4,
            },
        }),
    });
    assert_eq!(
        World::from_scene(&bad_friction).err(),
        Some(SimulationError::InvalidDynamicFriction)
    );

    let mut bad_normal = SceneSpec::new(0.01, Vec3::ZERO);
    bad_normal.static_colliders.push(StaticColliderSpec::Plane {
        normal: Vec3::ZERO,
        offset_m: 0.0,
        material: mat,
    });
    assert_eq!(
        World::from_scene(&bad_normal).err(),
        Some(SimulationError::InvalidPlaneNormal)
    );

    let mut bad_aabb = SceneSpec::new(0.01, Vec3::ZERO);
    bad_aabb.static_colliders.push(StaticColliderSpec::Aabb {
        min: Vec3::new(1.0, 0.0, 0.0),
        max: Vec3::new(-1.0, 1.0, 1.0),
        material: mat,
    });
    assert_eq!(
        World::from_scene(&bad_aabb).err(),
        Some(SimulationError::InvalidAabbBounds)
    );

    let mut bad_position = SceneSpec::new(0.01, Vec3::ZERO);
    bad_position.bodies.push(DynamicBodySpec {
        mass_kg: 1.0,
        position: Vec3::new(f64::NAN, 0.0, 0.0),
        velocity: Vec3::ZERO,
        angular_velocity: Vec3::ZERO,
        rotational_dynamics_enabled: false,
        collider: None,
    });
    assert_eq!(
        World::from_scene(&bad_position).err(),
        Some(SimulationError::NonFinitePosition)
    );
}

#[test]
fn contact_stage_error_rolls_back_and_world_can_recover() {
    let mat = material(0.0, 0.0, 0.0);
    let mut world = World::new(0.01, Vec3::ZERO).unwrap();
    let light = world
        .add_particle(Vec3::ZERO, Vec3::ZERO, 1.0e-309)
        .unwrap();
    let heavy = world
        .add_particle(Vec3::new(0.5, 0.0, 0.0), Vec3::ZERO, 1.0)
        .unwrap();
    world
        .add_sphere_collider(light, SphereCollider::new(0.5, mat).unwrap())
        .unwrap();
    world
        .add_sphere_collider(heavy, SphereCollider::new(0.5, mat).unwrap())
        .unwrap();
    world.apply_force(heavy, Vec3::new(1.0, 0.0, 0.0)).unwrap();

    let before_light = world.particle(light).unwrap();
    let before_heavy = world.particle(heavy).unwrap();
    assert_eq!(world.step_fixed(), Err(SimulationError::StateOverflow));
    assert_eq!(world.particle(light).unwrap(), before_light);
    assert_eq!(world.particle(heavy).unwrap(), before_heavy);
    assert_eq!(world.step_index(), 0);
    assert_eq!(world.elapsed_seconds(), 0.0);

    // Reconfigure the two colliders so no contact is generated. The previously
    // accumulated force must still be consumed by the now-successful step.
    world
        .add_sphere_collider(light, SphereCollider::new(0.1, mat).unwrap())
        .unwrap();
    world
        .add_sphere_collider(heavy, SphereCollider::new(0.1, mat).unwrap())
        .unwrap();
    world.step_fixed().unwrap();

    let after_heavy = world.particle(heavy).unwrap();
    assert!((after_heavy.velocity.x - 0.01).abs() < 1.0e-12);
    assert_eq!(world.step_index(), 1);
}

#[test]
fn coincident_sphere_centers_use_a_deterministic_finite_fallback_normal() {
    let mat = material(0.0, 0.0, 0.0);
    let mut world = World::new(0.01, Vec3::ZERO).unwrap();
    let a = world.add_particle(Vec3::ZERO, Vec3::ZERO, 1.0).unwrap();
    let b = world.add_particle(Vec3::ZERO, Vec3::ZERO, 1.0).unwrap();
    world
        .add_sphere_collider(a, SphereCollider::new(0.5, mat).unwrap())
        .unwrap();
    world
        .add_sphere_collider(b, SphereCollider::new(0.5, mat).unwrap())
        .unwrap();

    world.step_fixed().unwrap();
    let contact = world.contact_manifolds().next().unwrap();
    assert_eq!(contact.normal, Vec3::new(1.0, 0.0, 0.0));
    assert!(contact.normal.is_finite());
    assert!(world.particle(a).unwrap().position.x > world.particle(b).unwrap().position.x);
}

#[test]
fn grazing_plane_contact_is_finite_and_static_static_pairs_are_ignored() {
    let mat = material(0.0, 0.5, 0.3);
    let mut world = World::new(0.01, Vec3::ZERO).unwrap();
    world
        .add_static_plane(StaticPlane::new(Vec3::new(0.0, 2.0, 0.0), 0.0, mat).unwrap())
        .unwrap();
    world
        .add_static_aabb(
            StaticAabb::new(Vec3::new(-1.0, -1.0, -1.0), Vec3::new(1.0, 1.0, 1.0), mat).unwrap(),
        )
        .unwrap();
    assert!(world.broad_phase_candidates().unwrap().is_empty());

    let body = world
        .add_particle(Vec3::new(2.0, 0.5, 0.0), Vec3::new(1.0, 0.0, 0.0), 1.0)
        .unwrap();
    world
        .add_sphere_collider(body, SphereCollider::new(0.5, mat).unwrap())
        .unwrap();
    world.step_fixed().unwrap();

    let contact = world.contact_manifolds().next().unwrap();
    assert!(contact.normal.is_finite());
    assert_eq!(contact.penetration_depth_m, 0.0);
    assert!(world.particle(body).unwrap().position.x > 2.0);
}

#[test]
fn zero_radius_spheres_are_rejected() {
    let mat = material(0.0, 0.0, 0.0);
    assert_eq!(
        SphereCollider::new(0.0, mat).err(),
        Some(SimulationError::InvalidColliderRadius)
    );
}

#[test]
fn broad_phase_padding_keeps_speculative_near_contacts() {
    let mat = material(0.0, 0.0, 0.0);
    let mut world = World::new(0.01, Vec3::ZERO).unwrap();
    let a = world.add_particle(Vec3::ZERO, Vec3::ZERO, 1.0).unwrap();
    let b = world
        .add_particle(Vec3::new(1.0005, 0.0, 0.0), Vec3::ZERO, 1.0)
        .unwrap();
    world
        .add_sphere_collider(a, SphereCollider::new(0.5, mat).unwrap())
        .unwrap();
    world
        .add_sphere_collider(b, SphereCollider::new(0.5, mat).unwrap())
        .unwrap();

    assert!(world
        .broad_phase_candidates()
        .unwrap()
        .contains(&CandidatePair {
            body: a,
            target: CandidateTarget::Body(b),
        }));
    world.step_fixed().unwrap();
    let contact = world.contact_manifolds().next().unwrap();
    assert!((contact.penetration_depth_m + 0.0005).abs() < 1.0e-12);
}

#[test]
fn contact_capacity_overflow_is_transactional_and_recoverable() {
    let mat = material(0.0, 0.0, 0.0);
    let mut world = World::new(0.01, Vec3::ZERO).unwrap();
    world.reserve_contact_pair_capacity(1).unwrap();
    let mut bodies = Vec::new();

    for _ in 0..3 {
        let body = world.add_particle(Vec3::ZERO, Vec3::ZERO, 1.0).unwrap();
        world
            .add_sphere_collider(body, SphereCollider::new(0.5, mat).unwrap())
            .unwrap();
        bodies.push(body);
    }
    let before: Vec<_> = bodies
        .iter()
        .map(|body| world.particle(*body).unwrap())
        .collect();

    assert_eq!(
        world.step_fixed(),
        Err(SimulationError::ContactCapacityExceeded)
    );
    for (body, state) in bodies.iter().zip(before.iter()) {
        assert_eq!(world.particle(*body).unwrap(), *state);
    }
    assert_eq!(world.step_index(), 0);
    assert_eq!(world.elapsed_seconds(), 0.0);
    assert!(world.contact_manifolds().next().is_none());

    world.reserve_contact_pair_capacity(8).unwrap();
    world.step_fixed().unwrap();
    assert_eq!(world.step_index(), 1);
}

#[test]
fn fast_sphere_does_not_tunnel_through_a_static_plane() {
    let mat = material(0.0, 0.0, 0.0);
    let (mut world, body) = add_plane_world(
        0.1,
        Vec3::ZERO,
        mat,
        mat,
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, -100.0, 0.0),
        0.1,
    );

    world.step_fixed().unwrap();

    let state = world.particle(body).unwrap();
    assert!(
        state.position.y >= 0.1 - 1.0e-3,
        "sphere crossed the plane: y={}",
        state.position.y
    );
    assert!(state.velocity.y.abs() < 1.0e-9);
    assert_eq!(world.step_index(), 1);
    assert!((world.elapsed_seconds() - 0.1).abs() < 1.0e-12);
}

#[test]
fn fast_sphere_does_not_tunnel_through_a_thin_static_aabb() {
    let mat = material(0.0, 0.0, 0.0);
    let mut world = World::new(0.02, Vec3::ZERO).unwrap();
    world
        .add_static_aabb(
            StaticAabb::new(Vec3::new(-0.01, -1.0, -1.0), Vec3::new(0.01, 1.0, 1.0), mat).unwrap(),
        )
        .unwrap();
    let body = world
        .add_particle(Vec3::new(-1.0, 0.0, 0.0), Vec3::new(100.0, 0.0, 0.0), 1.0)
        .unwrap();
    world
        .add_sphere_collider(body, SphereCollider::new(0.1, mat).unwrap())
        .unwrap();

    world.step_fixed().unwrap();

    let state = world.particle(body).unwrap();
    assert!(
        state.position.x < -0.05,
        "sphere crossed the AABB: x={}",
        state.position.x
    );
    assert!(state.velocity.x.abs() < 1.0e-9);
}

#[test]
fn fast_sphere_pair_collides_without_crossing_each_other() {
    let mat = material(1.0, 0.0, 0.0);
    let mut world = World::new(0.02, Vec3::ZERO).unwrap();
    let a = world
        .add_particle(Vec3::new(-1.0, 0.0, 0.0), Vec3::new(100.0, 0.0, 0.0), 1.0)
        .unwrap();
    let b = world
        .add_particle(Vec3::new(1.0, 0.0, 0.0), Vec3::new(-100.0, 0.0, 0.0), 1.0)
        .unwrap();
    world
        .add_sphere_collider(a, SphereCollider::new(0.1, mat).unwrap())
        .unwrap();
    world
        .add_sphere_collider(b, SphereCollider::new(0.1, mat).unwrap())
        .unwrap();

    world.step_fixed().unwrap();

    let state_a = world.particle(a).unwrap();
    let state_b = world.particle(b).unwrap();
    assert!((state_a.velocity.x + 100.0).abs() < 1.0e-8);
    assert!((state_b.velocity.x - 100.0).abs() < 1.0e-8);
    assert!(state_a.position.x < state_b.position.x);
}

#[test]
fn collision_substep_limit_failure_rolls_back_the_complete_fixed_step() {
    let mat = material(0.0, 0.0, 0.0);
    let mut world = World::new(0.1, Vec3::ZERO).unwrap();
    let body = world
        .add_particle(Vec3::ZERO, Vec3::new(1_000_000.0, 0.0, 0.0), 1.0)
        .unwrap();
    world
        .add_sphere_collider(body, SphereCollider::new(0.01, mat).unwrap())
        .unwrap();
    let before = world.particle(body).unwrap();

    assert_eq!(
        world.step_fixed(),
        Err(SimulationError::CollisionSubstepLimitExceeded)
    );
    assert_eq!(world.particle(body).unwrap(), before);
    assert_eq!(world.step_index(), 0);
    assert_eq!(world.elapsed_seconds(), 0.0);
}
