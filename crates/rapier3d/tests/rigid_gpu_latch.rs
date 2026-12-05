//! The rigid-body contact relaxation's disable switch, in its own process.
//!
//! `disable_rigid_gpu` latches the process-wide GPU switch, so it must not share a
//! test binary with a device-parity case (the latch would win the race and hide it).

use rapier3d::prelude::*;

fn scene(steps: usize, config: RigidGpuConfig) -> PhysicsWorld {
    let mut world = PhysicsWorld::default();
    world.set_rigid_gpu(config);
    let _floor = world.insert(
        RigidBodyBuilder::fixed(),
        ColliderBuilder::cuboid(4.0, 0.1, 4.0),
    );
    for i in 0..6 {
        world.insert(
            RigidBodyBuilder::dynamic().translation(Vector::new(0.0, 0.6 + i as Real * 1.05, 0.0)),
            ColliderBuilder::cuboid(0.5, 0.5, 0.5),
        );
    }
    for _ in 0..steps {
        world.step();
    }
    world
}
/// The switch is irreversible and process-wide: after it, no configuration brings a
/// device back.
#[test]
fn disabling_latches_the_cpu_backend() {
    let mut world = scene(5, RigidGpuConfig::enabled());
    world.disable_rigid_gpu();
    assert!(!world.rigid_gpu_config().stage_enabled());
    world.set_rigid_gpu(RigidGpuConfig::enabled());
    assert!(
        !world.rigid_gpu_config().gpu_allowed(),
        "the latched switch must veto a re-enabled config"
    );
    for _ in 0..5 {
        world.step();
        if let Some(stats) = world.rigid_gpu_stats() {
            assert!(!stats.on_gpu, "a latched process must stay on the cpu");
        }
    }
    match world.rigid_gpu_backend() {
        RigidGpuBackend::Cpu(_) => {}
        RigidGpuBackend::Gpu(info) => panic!("device resurrected after the latch: {info:?}"),
    }
}
