use physical_world_engine::{SimulationError, Vec3, World};

const EPSILON: f64 = 1.0e-10;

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
fn vec3_arithmetic_and_dot_product_are_consistent() {
    let a = Vec3::new(1.0, -2.0, 3.0);
    let b = Vec3::new(-4.0, 5.0, 2.0);

    assert_eq!(a + b, Vec3::new(-3.0, 3.0, 5.0));
    assert_eq!(a - b, Vec3::new(5.0, -7.0, 1.0));
    assert_eq!(a * 2.0, Vec3::new(2.0, -4.0, 6.0));
    assert_eq!(2.0 * a, Vec3::new(2.0, -4.0, 6.0));
    assert_eq!(a / 2.0, Vec3::new(0.5, -1.0, 1.5));
    assert_eq!(a.dot(b), -8.0);
    assert_eq!(a.length_squared(), 14.0);
}

#[test]
fn vector_length_avoids_intermediate_square_overflow() {
    let vector = Vec3::new(3.0e200, 4.0e200, 0.0);
    assert_close(vector.length(), 5.0e200, 1.0e186);
}

#[test]
fn constant_velocity_motion_matches_closed_form_solution() {
    let initial_position = Vec3::new(1.25, -3.0, 8.5);
    let initial_velocity = Vec3::new(2.0, -0.5, 4.0);
    let dt = 0.01;
    let steps = 1_000;
    let total_time = dt * f64::from(steps);
    let mut world = World::new(dt, Vec3::ZERO).unwrap();
    let body = world
        .add_particle(initial_position, initial_velocity, 3.0)
        .unwrap();

    for _ in 0..steps {
        world.step_fixed().unwrap();
    }

    let state = world.particle(body).unwrap();
    let expected_position = initial_position + initial_velocity * total_time;
    assert_vec_close(state.position, expected_position, EPSILON);
    assert_vec_close(state.velocity, initial_velocity, EPSILON);
    assert_eq!(world.step_index(), steps as u64);
    assert_close(world.elapsed_seconds(), total_time, EPSILON);
}

#[test]
fn constant_acceleration_matches_ballistic_closed_form_solution() {
    let initial_position = Vec3::new(2.0, 10.0, -4.0);
    let initial_velocity = Vec3::new(3.0, 5.0, 1.0);
    let acceleration = Vec3::new(0.0, -9.81, 0.0);
    let dt = 0.02;
    let steps = 500;
    let total_time = dt * f64::from(steps);
    let mut world = World::new(dt, acceleration).unwrap();
    let body = world
        .add_particle(initial_position, initial_velocity, 1.0)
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
fn applied_force_obeys_newtons_second_law_and_is_consumed_on_success() {
    let dt = 0.5;
    let mass = 2.0;
    let force = Vec3::new(10.0, 0.0, 0.0);
    let gravity = Vec3::new(0.0, -9.81, 0.0);
    let acceleration = gravity + force / mass;
    let mut world = World::new(dt, gravity).unwrap();
    let body = world.add_particle(Vec3::ZERO, Vec3::ZERO, mass).unwrap();

    world.apply_force(body, force).unwrap();
    world.step_fixed().unwrap();

    let first = world.particle(body).unwrap();
    assert_vec_close(first.position, acceleration * (0.5 * dt * dt), EPSILON);
    assert_vec_close(first.velocity, acceleration * dt, EPSILON);

    world.step_fixed().unwrap();
    let second = world.particle(body).unwrap();
    assert_vec_close(second.velocity, acceleration * dt + gravity * dt, EPSILON);
}

#[test]
fn multiple_force_applications_accumulate_before_the_step() {
    let mut world = World::new(0.25, Vec3::ZERO).unwrap();
    let body = world.add_particle(Vec3::ZERO, Vec3::ZERO, 4.0).unwrap();

    world.apply_force(body, Vec3::new(2.0, 0.0, 0.0)).unwrap();
    world.apply_force(body, Vec3::new(6.0, 0.0, 0.0)).unwrap();
    world.step_fixed().unwrap();

    let state = world.particle(body).unwrap();
    let acceleration = 8.0 / 4.0;
    assert_close(state.velocity.x, acceleration * 0.25, EPSILON);
    assert_close(
        state.position.x,
        0.5 * acceleration * 0.25_f64.powi(2),
        EPSILON,
    );
}

#[test]
fn force_free_motion_preserves_velocity_and_kinetic_energy() {
    let velocity = Vec3::new(3.0, -4.0, 12.0);
    let mass = 7.0;
    let initial_kinetic_energy = 0.5 * mass * velocity.length_squared();
    let mut world = World::new(1.0 / 120.0, Vec3::ZERO).unwrap();
    let body = world.add_particle(Vec3::ZERO, velocity, mass).unwrap();

    for _ in 0..10_000 {
        world.step_fixed().unwrap();
    }

    let state = world.particle(body).unwrap();
    let final_kinetic_energy = 0.5 * state.mass_kg * state.velocity.length_squared();
    assert_vec_close(state.velocity, velocity, EPSILON);
    assert_close(final_kinetic_energy, initial_kinetic_energy, EPSILON);
}

#[test]
fn symmetric_particles_remain_symmetric_under_uniform_gravity() {
    let gravity = Vec3::new(0.0, -9.81, 0.0);
    let mut world = World::new(0.005, gravity).unwrap();
    let left = world
        .add_particle(Vec3::new(-2.0, 4.0, 1.0), Vec3::new(-3.0, 0.0, 2.0), 1.0)
        .unwrap();
    let right = world
        .add_particle(Vec3::new(2.0, 4.0, 1.0), Vec3::new(3.0, 0.0, 2.0), 1.0)
        .unwrap();

    for _ in 0..2_000 {
        world.step_fixed().unwrap();
    }

    let left_state = world.particle(left).unwrap();
    let right_state = world.particle(right).unwrap();
    assert_close(left_state.position.x, -right_state.position.x, 1.0e-11);
    assert_close(left_state.position.y, right_state.position.y, 1.0e-11);
    assert_close(left_state.position.z, right_state.position.z, 1.0e-11);
    assert_close(left_state.velocity.x, -right_state.velocity.x, 1.0e-11);
    assert_close(left_state.velocity.y, right_state.velocity.y, 1.0e-11);
    assert_close(left_state.velocity.z, right_state.velocity.z, 1.0e-11);
}

#[test]
fn separate_runs_with_identical_inputs_are_bitwise_identical() {
    let mut first = World::new(1.0 / 60.0, Vec3::new(0.0, -9.81, 0.0)).unwrap();
    let mut second = World::new(1.0 / 60.0, Vec3::new(0.0, -9.81, 0.0)).unwrap();

    let first_body = first
        .add_particle(Vec3::new(1.0, 2.0, 3.0), Vec3::new(4.0, 5.0, 6.0), 2.5)
        .unwrap();
    let second_body = second
        .add_particle(Vec3::new(1.0, 2.0, 3.0), Vec3::new(4.0, 5.0, 6.0), 2.5)
        .unwrap();

    for step in 0..5_000 {
        let force = Vec3::new(f64::from(step % 7), 0.25, -0.5);
        first.apply_force(first_body, force).unwrap();
        second.apply_force(second_body, force).unwrap();
        first.step_fixed().unwrap();
        second.step_fixed().unwrap();
        assert_eq!(first.particle(first_body), second.particle(second_body));
    }

    assert_eq!(first.step_index(), second.step_index());
    assert_eq!(first.elapsed_seconds(), second.elapsed_seconds());
}

#[test]
fn failed_step_is_transactional_and_does_not_consume_force() {
    let mut world = World::new(1.0, Vec3::ZERO).unwrap();
    let body = world
        .add_particle(Vec3::new(1.0, 2.0, 3.0), Vec3::ZERO, 1.0e-309)
        .unwrap();
    world.apply_force(body, Vec3::new(1.0, 0.0, 0.0)).unwrap();
    let before = world.particle(body).unwrap();

    assert_eq!(world.step_fixed(), Err(SimulationError::StateOverflow));
    assert_eq!(world.particle(body).unwrap(), before);
    assert_eq!(world.step_index(), 0);
    assert_eq!(world.elapsed_seconds(), 0.0);

    // The retained force produces the same failure on retry.
    assert_eq!(world.step_fixed(), Err(SimulationError::StateOverflow));
    assert_eq!(world.particle(body).unwrap(), before);
}

#[test]
fn non_finite_force_is_rejected_without_changing_the_accumulator() {
    let mut world = World::new(2.0, Vec3::ZERO).unwrap();
    let body = world.add_particle(Vec3::ZERO, Vec3::ZERO, 1.0).unwrap();
    let large = Vec3::new(f64::MAX, 0.0, 0.0);

    world.apply_force(body, large).unwrap();
    assert_eq!(
        world.apply_force(body, large),
        Err(SimulationError::ForceOverflow)
    );
    assert_eq!(
        world.apply_force(body, Vec3::new(f64::NAN, 0.0, 0.0)),
        Err(SimulationError::NonFiniteForce)
    );
    assert_eq!(world.step_fixed(), Err(SimulationError::StateOverflow));
    assert_eq!(world.step_index(), 0);
}

#[test]
fn invalid_world_and_particle_inputs_are_rejected() {
    assert!(matches!(
        World::new(0.0, Vec3::ZERO),
        Err(SimulationError::InvalidTimeStep)
    ));
    assert!(matches!(
        World::new(-1.0, Vec3::ZERO),
        Err(SimulationError::InvalidTimeStep)
    ));
    assert!(matches!(
        World::new(f64::NAN, Vec3::ZERO),
        Err(SimulationError::InvalidTimeStep)
    ));
    assert!(matches!(
        World::new(f64::INFINITY, Vec3::ZERO),
        Err(SimulationError::InvalidTimeStep)
    ));
    assert!(matches!(
        World::new(0.1, Vec3::new(0.0, f64::NAN, 0.0)),
        Err(SimulationError::NonFiniteGravity)
    ));

    let mut world = World::new(0.1, Vec3::ZERO).unwrap();
    assert!(matches!(
        world.add_particle(Vec3::ZERO, Vec3::ZERO, 0.0),
        Err(SimulationError::InvalidMass)
    ));
    assert!(matches!(
        world.add_particle(Vec3::ZERO, Vec3::ZERO, -1.0),
        Err(SimulationError::InvalidMass)
    ));
    assert!(matches!(
        world.add_particle(Vec3::ZERO, Vec3::ZERO, f64::INFINITY),
        Err(SimulationError::InvalidMass)
    ));
    assert!(matches!(
        world.add_particle(Vec3::new(f64::INFINITY, 0.0, 0.0), Vec3::ZERO, 1.0),
        Err(SimulationError::NonFinitePosition)
    ));
    assert!(matches!(
        world.add_particle(Vec3::ZERO, Vec3::new(0.0, f64::NAN, 0.0), 1.0),
        Err(SimulationError::NonFiniteVelocity)
    ));

    let mut other_world = World::new(0.1, Vec3::ZERO).unwrap();
    let other_world_body = other_world
        .add_particle(Vec3::ZERO, Vec3::ZERO, 1.0)
        .unwrap();
    let body_from_another_world = world.add_particle(Vec3::ZERO, Vec3::ZERO, 1.0).unwrap();
    assert_ne!(other_world_body, body_from_another_world);
    assert_eq!(other_world.particle(body_from_another_world), None);
    assert_eq!(
        other_world.apply_force(body_from_another_world, Vec3::ZERO),
        Err(SimulationError::InvalidBodyId)
    );
}

#[test]
fn huge_timestep_that_overflows_displacement_is_rejected_without_commit() {
    let dt = 1.0e200;
    let mut world = World::new(dt, Vec3::ZERO).unwrap();
    let body = world
        .add_particle(Vec3::ZERO, Vec3::new(1.0e200, 0.0, 0.0), 1.0)
        .unwrap();
    let before = world.particle(body).unwrap();

    assert_eq!(world.step_fixed(), Err(SimulationError::StateOverflow));
    assert_eq!(world.particle(body).unwrap(), before);
    assert_eq!(world.step_index(), 0);
}

#[test]
fn extreme_time_scales_keep_representable_acceleration_displacements() {
    let mut large_step = World::new(1.0e200, Vec3::new(1.0e-200, 0.0, 0.0)).unwrap();
    let large_body = large_step
        .add_particle(Vec3::ZERO, Vec3::ZERO, 1.0)
        .unwrap();

    large_step.step_fixed().unwrap();

    let large_state = large_step.particle(large_body).unwrap();
    assert_close(large_state.position.x, 5.0e199, 1.0e185);
    assert_close(large_state.velocity.x, 1.0, 1.0e-12);

    let mut small_step = World::new(1.0e-200, Vec3::new(1.0e200, 0.0, 0.0)).unwrap();
    let small_body = small_step
        .add_particle(Vec3::ZERO, Vec3::ZERO, 1.0)
        .unwrap();

    small_step.step_fixed().unwrap();

    let small_state = small_step.particle(small_body).unwrap();
    assert_close(small_state.position.x, 5.0e-201, 1.0e-215);
    assert_close(small_state.velocity.x, 1.0, 1.0e-12);
}

#[test]
fn elapsed_time_overflow_does_not_advance_the_world_clock() {
    let mut world = World::new(1.0e308, Vec3::ZERO).unwrap();

    world.step_fixed().unwrap();
    let elapsed_before = world.elapsed_seconds();

    assert_eq!(world.step_fixed(), Err(SimulationError::TimeOverflow));
    assert_eq!(world.step_index(), 1);
    assert_eq!(world.elapsed_seconds(), elapsed_before);
}

#[test]
fn empty_world_can_advance_without_allocating_particle_state() {
    let mut world = World::new(1.0 / 60.0, Vec3::ZERO).unwrap();
    assert!(world.is_empty());
    assert_eq!(world.len(), 0);

    world.step_fixed().unwrap();

    assert_eq!(world.step_index(), 1);
    assert_close(world.elapsed_seconds(), 1.0 / 60.0, EPSILON);
}

#[test]
fn stress_world_advances_many_particles_and_keeps_all_states_finite() {
    let mut world = World::new(1.0 / 120.0, Vec3::new(0.0, -9.81, 0.0)).unwrap();
    let mut bodies = Vec::with_capacity(2_000);

    for index in 0..2_000 {
        let position = Vec3::new(f64::from(index), 10.0, -f64::from(index));
        let velocity = Vec3::new(0.1 * f64::from(index), 0.0, 0.0);
        bodies.push(
            world
                .add_particle(position, velocity, 1.0 + f64::from(index))
                .unwrap(),
        );
    }

    for _ in 0..240 {
        world.step_fixed().unwrap();
    }

    assert_eq!(world.len(), 2_000);
    assert_eq!(world.step_index(), 240);
    for body in bodies {
        let state = world.particle(body).unwrap();
        assert!(state.position.is_finite());
        assert!(state.velocity.is_finite());
        assert!(state.mass_kg.is_finite() && state.mass_kg > 0.0);
    }
}
