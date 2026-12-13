use physical_world_engine::{SimulationError, Vec3, World};

fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "actual {actual:.16e} differs from expected {expected:.16e} by more than {tolerance:.3e}"
    );
}

fn assert_vec_close(actual: Vec3, expected: Vec3, tolerance: f64) {
    assert_close(actual.x, expected.x, tolerance);
    assert_close(actual.y, expected.y, tolerance);
    assert_close(actual.z, expected.z, tolerance);
}

#[test]
fn two_body_gravity_matches_the_analytical_initial_acceleration() {
    let mut world = World::new(0.1, Vec3::ZERO).unwrap();
    world.set_pairwise_gravity(8.0, 0.0).unwrap();

    let left = world
        .add_particle(Vec3::new(-2.0, 0.0, 0.0), Vec3::ZERO, 2.0)
        .unwrap();
    let right = world
        .add_particle(Vec3::new(2.0, 0.0, 0.0), Vec3::ZERO, 3.0)
        .unwrap();

    // Initial separation is 4 m. Therefore a_left = G*m_right/r^2 = 1.5 m/s^2
    // and a_right = -G*m_left/r^2 = -1.0 m/s^2.
    world.step_fixed().unwrap();

    let left_state = world.particle(left).unwrap();
    let right_state = world.particle(right).unwrap();
    assert_vec_close(
        left_state.position,
        Vec3::new(-2.0 + 0.5 * 1.5 * 0.1_f64.powi(2), 0.0, 0.0),
        1.0e-14,
    );
    assert_vec_close(
        right_state.position,
        Vec3::new(2.0 - 0.5 * 1.0 * 0.1_f64.powi(2), 0.0, 0.0),
        1.0e-14,
    );
}

#[test]
fn circular_two_body_orbit_has_bounded_energy_and_conserved_momentum() {
    let mut world = World::new(0.001, Vec3::ZERO).unwrap();
    world.set_pairwise_gravity(1.0, 0.0).unwrap();

    // For two unit masses separated by r=2, omega=sqrt(G*(m1+m2)/r^3)=0.5.
    // Each body orbits at radius one with speed omega*r_body=0.5.
    let left = world
        .add_particle(
            Vec3::new(-1.0, 0.0, 0.0),
            Vec3::new(0.0, -0.5, 0.0),
            1.0,
        )
        .unwrap();
    let right = world
        .add_particle(
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.5, 0.0),
            1.0,
        )
        .unwrap();

    let initial_energy = world.total_energy_joules().unwrap();
    let initial_angular_momentum = 1.0;

    for _ in 0..12_566 {
        world.step_fixed().unwrap();
    }

    let final_energy = world.total_energy_joules().unwrap();
    let energy_drift = (final_energy - initial_energy).abs() / initial_energy.abs();
    assert!(
        energy_drift < 1.0e-6,
        "relative energy drift was {energy_drift:e}"
    );
    assert_vec_close(
        world.total_linear_momentum_kg_m_per_s().unwrap(),
        Vec3::ZERO,
        1.0e-12,
    );

    let left_state = world.particle(left).unwrap();
    let right_state = world.particle(right).unwrap();
    let angular_momentum = left_state.mass_kg
        * (left_state.position.x * left_state.velocity.y
            - left_state.position.y * left_state.velocity.x)
        + right_state.mass_kg
            * (right_state.position.x * right_state.velocity.y
                - right_state.position.y * right_state.velocity.x);
    assert_close(angular_momentum, initial_angular_momentum, 1.0e-10);
}

#[test]
fn plummer_softening_keeps_coincident_particles_finite() {
    let mut world = World::new(0.05, Vec3::ZERO).unwrap();
    world.set_pairwise_gravity(1.0, 0.25).unwrap();

    let first = world.add_particle(Vec3::ZERO, Vec3::ZERO, 2.0).unwrap();
    let second = world.add_particle(Vec3::ZERO, Vec3::ZERO, 3.0).unwrap();

    assert_close(world.total_energy_joules().unwrap(), -24.0, 1.0e-12);
    world.step_fixed().unwrap();

    assert_eq!(world.particle(first).unwrap().position, Vec3::ZERO);
    assert_eq!(world.particle(second).unwrap().position, Vec3::ZERO);
    assert_eq!(world.particle(first).unwrap().velocity, Vec3::ZERO);
    assert_eq!(world.particle(second).unwrap().velocity, Vec3::ZERO);
}

#[test]
fn unsoftened_coincident_pair_fails_transactionally_and_retains_pending_force() {
    let mut world = World::new(0.1, Vec3::ZERO).unwrap();
    world.set_pairwise_gravity(1.0, 0.0).unwrap();

    let first = world.add_particle(Vec3::ZERO, Vec3::ZERO, 2.0).unwrap();
    let second = world.add_particle(Vec3::ZERO, Vec3::ZERO, 3.0).unwrap();
    world.apply_force(first, Vec3::new(6.0, 0.0, 0.0)).unwrap();

    let first_before = world.particle(first).unwrap();
    let second_before = world.particle(second).unwrap();
    assert_eq!(
        world.step_fixed(),
        Err(SimulationError::SingularGravityPair)
    );
    assert_eq!(world.particle(first).unwrap(), first_before);
    assert_eq!(world.particle(second).unwrap(), second_before);
    assert_eq!(world.step_index(), 0);
    assert_eq!(world.elapsed_seconds(), 0.0);

    // Disabling pairwise gravity makes the retained one-step force observable.
    world.set_pairwise_gravity(0.0, 0.0).unwrap();
    world.step_fixed().unwrap();
    let first_after = world.particle(first).unwrap();
    assert_close(first_after.velocity.x, 0.3, 1.0e-14);
    assert_close(first_after.position.x, 0.015, 1.0e-14);
}

#[test]
fn invalid_pairwise_gravity_parameters_do_not_change_configuration() {
    let mut world = World::new(0.01, Vec3::ZERO).unwrap();

    assert_eq!(
        world.set_pairwise_gravity(-1.0, 0.0),
        Err(SimulationError::InvalidGravitationalConstant)
    );
    assert_eq!(
        world.set_pairwise_gravity(f64::NAN, 0.0),
        Err(SimulationError::InvalidGravitationalConstant)
    );
    assert_eq!(
        world.set_pairwise_gravity(f64::INFINITY, 0.0),
        Err(SimulationError::InvalidGravitationalConstant)
    );
    assert_eq!(
        world.set_pairwise_gravity(1.0, -0.1),
        Err(SimulationError::InvalidSofteningLength)
    );
    assert_eq!(
        world.set_pairwise_gravity(1.0, f64::NAN),
        Err(SimulationError::InvalidSofteningLength)
    );
    assert_eq!(
        world.set_pairwise_gravity(1.0, f64::INFINITY),
        Err(SimulationError::InvalidSofteningLength)
    );

    assert_eq!(world.gravitational_constant_m3_per_kg_s2(), 0.0);
    assert_eq!(world.softening_length_m(), 0.0);
}

#[test]
fn overflowing_pair_acceleration_rejects_the_entire_step() {
    let mut world = World::new(0.1, Vec3::ZERO).unwrap();
    world.set_pairwise_gravity(f64::MAX, 0.0).unwrap();

    let first = world
        .add_particle(Vec3::new(-0.5, 0.0, 0.0), Vec3::ZERO, 1.0)
        .unwrap();
    let second = world
        .add_particle(Vec3::new(0.5, 0.0, 0.0), Vec3::ZERO, 2.0)
        .unwrap();
    let first_before = world.particle(first).unwrap();
    let second_before = world.particle(second).unwrap();

    assert_eq!(world.step_fixed(), Err(SimulationError::StateOverflow));
    assert_eq!(world.particle(first).unwrap(), first_before);
    assert_eq!(world.particle(second).unwrap(), second_before);
    assert_eq!(world.step_index(), 0);
    assert_eq!(world.elapsed_seconds(), 0.0);
}

#[test]
fn one_particle_with_pairwise_gravity_enabled_still_matches_ballistics() {
    let acceleration = Vec3::new(1.0, -9.81, 0.5);
    let initial_position = Vec3::new(2.0, 3.0, -4.0);
    let initial_velocity = Vec3::new(-1.0, 2.0, 0.25);
    let dt = 0.01;
    let steps = 1_000;
    let total_time = dt * f64::from(steps);

    let mut world = World::new(dt, acceleration).unwrap();
    world.set_pairwise_gravity(6.67430e-11, 0.1).unwrap();
    let body = world
        .add_particle(initial_position, initial_velocity, 5.0)
        .unwrap();

    for _ in 0..steps {
        world.step_fixed().unwrap();
    }

    let state = world.particle(body).unwrap();
    let expected_position = initial_position
        + initial_velocity * total_time
        + acceleration * (0.5 * total_time * total_time);
    let expected_velocity = initial_velocity + acceleration * total_time;
    assert_vec_close(state.position, expected_position, 2.0e-10);
    assert_vec_close(state.velocity, expected_velocity, 2.0e-11);
}

#[test]
fn identical_pairwise_worlds_remain_bitwise_identical() {
    let mut first = World::new(1.0 / 240.0, Vec3::ZERO).unwrap();
    let mut second = World::new(1.0 / 240.0, Vec3::ZERO).unwrap();
    first.set_pairwise_gravity(1.0, 0.01).unwrap();
    second.set_pairwise_gravity(1.0, 0.01).unwrap();

    let initial = [
        (Vec3::new(-1.0, 0.0, 0.0), Vec3::new(0.0, -0.2, 0.0), 2.0),
        (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 0.2, 0.0), 3.0),
        (Vec3::new(0.0, 2.0, 0.0), Vec3::new(0.1, 0.0, 0.0), 1.0),
    ];

    let mut first_ids = Vec::new();
    let mut second_ids = Vec::new();
    for (position, velocity, mass) in initial {
        first_ids.push(first.add_particle(position, velocity, mass).unwrap());
        second_ids.push(second.add_particle(position, velocity, mass).unwrap());
    }

    for _ in 0..2_000 {
        first.step_fixed().unwrap();
        second.step_fixed().unwrap();
        for (first_id, second_id) in first_ids.iter().zip(second_ids.iter()) {
            assert_eq!(first.particle(*first_id), second.particle(*second_id));
        }
    }

    assert_eq!(first.step_index(), second.step_index());
    assert_eq!(first.elapsed_seconds(), second.elapsed_seconds());
}

#[test]
fn pairwise_stress_load_keeps_all_states_and_energy_finite() {
    let mut world = World::new(1.0 / 600.0, Vec3::ZERO).unwrap();
    world.set_pairwise_gravity(1.0e-3, 0.05).unwrap();

    for index in 0..128 {
        let x = (index % 16) as f64 * 0.75;
        let y = (index / 16) as f64 * 0.75;
        let z = (index * 37 % 23) as f64 * 0.03;
        world
            .add_particle(
                Vec3::new(x, y, z),
                Vec3::ZERO,
                1.0 + (index % 7) as f64 * 0.1,
            )
            .unwrap();
    }

    for _ in 0..100 {
        world.step_fixed().unwrap();
    }

    assert_eq!(world.len(), 128);
    assert_eq!(world.step_index(), 100);
    assert!(world.total_energy_joules().unwrap().is_finite());
}
