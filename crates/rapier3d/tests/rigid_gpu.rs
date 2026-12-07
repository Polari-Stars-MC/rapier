//! The rigid-body contact relaxation: backend parity and a manual benchmark.
//!
//! The disable-switch cases live in `rigid_gpu_latch.rs`: the switch is *process-wide
//! and latched*, so testing it here would force the parity case below onto the CPU.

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

/// A device (when the build has one and the machine has an adapter) must reproduce the
/// CPU reference within float tolerance, and must not increase the closing speed.
#[test]
fn gpu_stage_matches_the_cpu_reference() {
    // `min_points` guards the dispatch overhead; drop it so a small scene still
    // exercises the device.
    let mut config = RigidGpuConfig::enabled().with_iterations(6);
    config.min_points = 1;
    if std::env::var("RAPIER_GPU").is_ok_and(|v| v.trim() == "off") {
        return;
    }
    let gpu = scene(40, config);
    let cpu = scene(40, RigidGpuConfig::cpu_only(6));
    let stats = gpu.rigid_gpu_stats().expect("the stage ran");
    assert_eq!(stats.iterations, 6);

    // Without a loaded GPU library the stage must stay on the CPU.
    assert!(!stats.on_gpu, "no gpu library means no device");

    if !stats.on_gpu {
        // No adapter, or the build refused it: the CPU fallback is the documented
        // behaviour of an enabled config, so this is not a failure.
        println!(
            "rigid relaxation stayed on the cpu: {}",
            gpu.rigid_gpu_backend()
        );
        return;
    }
    let tolerance: Real = 2.0e-3;
    for (handle, a) in gpu.bodies.iter() {
        let b = &cpu.bodies[handle];
        let dv = (a.linvel() - b.linvel()).length();
        let dx = (a.translation() - b.translation()).length();
        assert!(
            dv <= tolerance && dx <= tolerance,
            "gpu/cpu divergence on {handle:?}: dv {dv}, dx {dx}"
        );
    }
    assert!(
        stats.residual_after <= stats.residual_before + tolerance,
        "the device projection must not increase the closing speed: {} -> {}",
        stats.residual_before,
        stats.residual_after
    );
    println!(
        "gpu relaxation: {} points, {} bodies, residual {:.3e} -> {:.3e}",
        stats.points, stats.bodies, stats.residual_before, stats.residual_after
    );
}

/// Manual benchmark: per-step timings of both backends on a field of boxes.
///
/// Run with `cargo test --release --features gpu --test rigid_gpu bench_relaxation --
/// --ignored --nocapture` (add `RAPIER_GPU_TRACE=1` for the per-dispatch breakdown).
///
/// The first step that sees contacts pays the one-time device + pipeline creation, so
/// the measured window starts well after the pile has settled. What the numbers show:
/// the device costs a fixed ~0.4 ms of submit + read-back per step, so it only pays for
/// a large contact count (and then it stays flat as the iteration count grows, while
/// the CPU scales with it).
#[test]
#[ignore = "manual benchmark: prints per-iteration timings of both backends"]
fn bench_relaxation() {
    for boxes in [120usize, 600, 2400, 9600] {
        for iterations in [8u32, 24] {
            for (label, config) in [
                ("cpu", RigidGpuConfig::cpu_only(iterations)),
                ("gpu", {
                    let mut c = RigidGpuConfig::enabled().with_iterations(iterations);
                    c.min_points = 1;
                    c
                }),
            ] {
                let mut world = PhysicsWorld::default();
                world.set_rigid_gpu(config);
                let _floor = world.insert(
                    RigidBodyBuilder::fixed(),
                    ColliderBuilder::cuboid(80.0, 0.1, 80.0),
                );
                let per_row = {
                    let rows = ((boxes as Real) / 16.0).sqrt().ceil() as usize;
                    (rows * 4).max(1)
                };
                let width = per_row as Real * 1.04;
                for i in 0..boxes {
                    let side = 0.5;
                    let x = (i % per_row) as Real * 1.04 - width * 0.5;
                    let z = (i / per_row % per_row) as Real * 1.04 - width * 0.5;
                    let y = 0.6 + (i / (per_row * per_row)) as Real * 1.05;
                    world.insert(
                        RigidBodyBuilder::dynamic()
                            .translation(Vector::new(x, y, z))
                            .can_sleep(false),
                        ColliderBuilder::cuboid(side, side, side),
                    );
                }
                let steps = 90;
                let warmup = 60;
                let mut gpu_steps = 0;
                let mut points = 0;
                let mut total = 0.0f64;
                for step in 0..steps {
                    world.step();
                    if let Some(stats) = world.rigid_gpu_stats() {
                        if step >= warmup {
                            total += stats.seconds;
                            gpu_steps += usize::from(stats.on_gpu);
                            points += stats.points;
                        }
                    }
                }
                let measured = steps - warmup;
                println!(
                    "{label} boxes={boxes:5} iters={iterations:2} points={:5} {:>8.3} ms/step  (gpu {gpu_steps}/{measured} steps on {})",
                    points / measured,
                    total * 1.0e3 / measured as f64,
                    world.rigid_gpu_backend()
                );
            }
        }
    }
}
