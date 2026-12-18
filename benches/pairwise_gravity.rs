use std::hint::black_box;
use std::time::Instant;

use physical_world_engine::{Vec3, World};

const PARTICLE_COUNT: usize = 256;
const STEP_COUNT: usize = 120;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut world = World::new(1.0 / 600.0, Vec3::ZERO)?;
    world.set_pairwise_gravity(1.0, 0.05)?;

    for index in 0..PARTICLE_COUNT {
        let x = (index % 16) as f64 * 0.75;
        let y = (index / 16) as f64 * 0.75;
        let z = (index * 37 % 23) as f64 * 0.03;
        world.add_particle(
            Vec3::new(x, y, z),
            Vec3::ZERO,
            1.0 + (index % 7) as f64 * 0.1,
        )?;
    }

    let start = Instant::now();
    for _ in 0..STEP_COUNT {
        world.step_fixed()?;
    }
    let elapsed = start.elapsed();

    black_box(world.total_energy_joules()?);

    let unordered_pairs = (PARTICLE_COUNT as u128) * ((PARTICLE_COUNT - 1) as u128) / 2;
    let pair_evaluations = unordered_pairs * (STEP_COUNT as u128) * 2;
    let throughput = pair_evaluations as f64 / elapsed.as_secs_f64();

    println!(
        "{PARTICLE_COUNT} particles x {STEP_COUNT} steps: {:.2} million pair evaluations/s ({:.3} s)",
        throughput / 1_000_000.0,
        elapsed.as_secs_f64()
    );

    Ok(())
}
