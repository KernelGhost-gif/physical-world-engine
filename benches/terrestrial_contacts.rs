use std::hint::black_box;
use std::time::Instant;

use physical_world_engine::{Material, SphereCollider, StaticPlane, Vec3, World};

const BODY_COUNT: usize = 256;
const STEP_COUNT: usize = 2_000;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let material = Material::new(0.0, 0.6, 0.4)?;
    let mut world = World::new(1.0 / 240.0, Vec3::new(0.0, -9.81, 0.0))?;
    world.reserve_contact_pair_capacity(32_768)?;
    world.add_static_plane(StaticPlane::new(Vec3::new(0.0, 1.0, 0.0), 0.0, material)?)?;

    for index in 0..BODY_COUNT {
        let x = (index % 16) as f64 * 0.6;
        let z = (index / 16) as f64 * 0.6;
        let y = 2.0 + (index % 5) as f64 * 0.75;
        let body = world.add_particle(Vec3::new(x, y, z), Vec3::ZERO, 1.0)?;
        world.add_sphere_collider(body, SphereCollider::new(0.2, material)?)?;
    }

    let start = Instant::now();
    for _ in 0..STEP_COUNT {
        world.step_fixed()?;
    }
    let elapsed = start.elapsed();

    black_box(world.contact_manifolds().count());
    let body_steps = (BODY_COUNT as u128) * (STEP_COUNT as u128);
    let throughput = body_steps as f64 / elapsed.as_secs_f64();
    println!(
        "{BODY_COUNT} colliders x {STEP_COUNT} steps: {:.2} million body-steps/s ({:.3} s)",
        throughput / 1_000_000.0,
        elapsed.as_secs_f64()
    );
    Ok(())
}
