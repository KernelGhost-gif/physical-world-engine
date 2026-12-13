use std::hint::black_box;
use std::time::Instant;

use physical_world_engine::{Vec3, World};

const PARTICLE_COUNT: usize = 20_000;
const STEP_COUNT: usize = 500;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut world = World::new(1.0 / 120.0, Vec3::new(0.0, -9.81, 0.0))?;
    let mut first_body = None;

    for index in 0..PARTICLE_COUNT {
        let coordinate = index as f64 * 0.01;
        let body = world.add_particle(Vec3::new(coordinate, 1.0, -coordinate), Vec3::ZERO, 1.0)?;
        if first_body.is_none() {
            first_body = Some(body);
        }
    }

    let start = Instant::now();
    for _ in 0..STEP_COUNT {
        world.step_fixed()?;
    }
    let elapsed = start.elapsed();

    let observed_state = world.particle(first_body.expect("particle count is nonzero"));
    black_box(observed_state);

    let particle_steps = (PARTICLE_COUNT as u128) * (STEP_COUNT as u128);
    let throughput = particle_steps as f64 / elapsed.as_secs_f64();

    println!(
        "{PARTICLE_COUNT} particles x {STEP_COUNT} steps: {:.2} million particle-steps/s ({:.3} s)",
        throughput / 1_000_000.0,
        elapsed.as_secs_f64()
    );

    Ok(())
}
