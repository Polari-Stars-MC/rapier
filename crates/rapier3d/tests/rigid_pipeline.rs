//! 力抵消 (force cancellation) and 推栈/压栈 (push/pop) coordinates, world level.
//!
//! The scenes here are the ones that motivated the mechanism: a thruster pressed
//! onto an immovable wall, and a crate held by friction against its thrust. Without
//! cancellation both keep their stored force wound up while nothing happens, and the
//! step the obstruction goes away the body jumps with everything that was "saved".

use rapier3d::dynamics::rigid_pipeline::{ForceCancelConfig, RigidPipelineConfig};
use rapier3d::prelude::*;

/// A dynamic box at the origin pressed towards `+x` by a persistent thrust, with a
/// fixed wall in front of it when `wall` is set.
fn thruster(world: &mut PhysicsWorld, thrust: Real, wall: bool) -> RigidBodyHandle {
    // The scenes are about contact resistance along x, so gravity would only add a fall.
    world.gravity = Vector::ZERO;
    if wall {
        world.insert(
            RigidBodyBuilder::fixed().translation(Vector::new(1.0, 0.0, 0.0)),
            ColliderBuilder::cuboid(0.5, 4.0, 4.0),
        );
    }
    let (handle, _) = world.insert(
        RigidBodyBuilder::dynamic()
            .translation(Vector::new(0.0, 0.0, 0.0))
            .can_sleep(false),
        ColliderBuilder::cuboid(0.5, 0.5, 0.5),
    );
    world.bodies.get_mut(handle).unwrap().add_thrust(
        1,
        Vector::new(thrust, 0.0, 0.0),
        AngVector::default(),
        None,
        Persistence::Persistent,
        false,
    );
    handle
}

fn thrust_of(world: &PhysicsWorld, handle: RigidBodyHandle) -> Real {
    let rb = world.bodies.get(handle).unwrap();
    rb.force_container(ForceKind::Thrust)
        .map(|c| {
            c.entries_slice()
                .iter()
                .fold(Vector::ZERO, |acc, e| acc + e.force)
                .x
        })
        .unwrap_or(0.0)
}

#[test]
fn a_wall_gradually_absorbs_a_blocked_thrust() {
    let mut world = PhysicsWorld::default();
    let handle = thruster(&mut world, 400.0, true);
    // 2/s: half of the opposed force per second, so ~3.3% per step at 60 Hz.
    world.set_force_cancel(ForceCancelConfig::gradual(2.0));

    let start = thrust_of(&world, handle);
    let mut samples = Vec::new();
    for step in 0..120 {
        world.step();
        if step % 30 == 0 {
            samples.push(thrust_of(&world, handle));
        }
    }

    assert!(
        samples.windows(2).all(|w| w[1] < w[0]),
        "the thrust must decay monotonically, got {samples:?}"
    );
    let end = thrust_of(&world, handle);
    assert!(
        end < start * 0.05,
        "after 2s of 2/s cancellation only a trace should survive: {end} of {start}"
    );
    // Cancellation is a force-registry operation: it never teleports the body.
    let rb = world.bodies.get(handle).unwrap();
    assert!(
        rb.linvel().length() < 1.0e-2,
        "a blocked thruster must stay put, got {:?}",
        rb.linvel()
    );
    let stats = *world.rigid_pipeline_stats();
    assert!(stats.cancel.entries > 0);
    assert!(stats.cancel.cancelled.length() > 0.0);
    // The resistance is the wall pushing back along -x.
    assert!(stats.cancel.resistance.x < 0.0);
}

#[test]
fn cancellation_is_off_by_default() {
    let mut world = PhysicsWorld::default();
    let handle = thruster(&mut world, 400.0, true);
    assert!(!world.force_cancel_config().enabled());
    for _ in 0..120 {
        world.step();
    }
    assert_eq!(
        thrust_of(&world, handle),
        400.0,
        "without opting in, the registry must be untouched"
    );
    assert_eq!(world.rigid_pipeline_stats().cancel.entries, 0);
}

#[test]
fn releasing_the_wall_does_not_burst() {
    // Two identical scenes; only one cancels. After the wall is removed, the
    // cancelled thruster must accelerate far less than the wound-up one.
    let speed_after_release = |cancel: bool| {
        let mut world = PhysicsWorld::default();
        let handle = thruster(&mut world, 400.0, true);
        if cancel {
            world.set_force_cancel(ForceCancelConfig::gradual(4.0));
        }
        for _ in 0..120 {
            world.step();
        }
        // Remove every fixed body: the obstruction goes away.
        let walls: Vec<_> = world
            .bodies
            .iter()
            .filter(|(_, rb)| rb.is_fixed())
            .map(|(handle, _)| handle)
            .collect();
        for wall in walls {
            world.remove_body(wall);
        }
        for _ in 0..3 {
            world.step();
        }
        world.bodies.get(handle).unwrap().linvel().length()
    };

    let wound_up = speed_after_release(false);
    let cancelled = speed_after_release(true);
    assert!(
        cancelled < wound_up * 0.5,
        "cancellation must prevent the burst: {cancelled} vs {wound_up}"
    );
}

#[test]
fn a_free_body_keeps_its_thrust() {
    // No contact ⇒ no resistance ⇒ nothing to cancel, whatever the policy.
    let mut world = PhysicsWorld::default();
    let handle = thruster(&mut world, 10.0, false);
    world.set_force_cancel(ForceCancelConfig::gradual(10.0));
    for _ in 0..60 {
        world.step();
    }
    assert_eq!(thrust_of(&world, handle), 10.0);
    assert_eq!(world.rigid_pipeline_stats().cancel.entries, 0);
    // And the body really did accelerate.
    assert!(world.bodies.get(handle).unwrap().linvel().x > 1.0);
}

#[test]
fn friction_absorbs_a_sliding_thrust() {
    // A crate on a rough floor, pushed by a thrust below the friction cone: it does
    // not move, so the thrust is absorbed instead of winding up.
    let mut world = PhysicsWorld::default();
    world.insert(
        RigidBodyBuilder::fixed(),
        ColliderBuilder::cuboid(10.0, 0.5, 10.0).friction(1.2),
    );
    let (handle, _) = world.insert(
        RigidBodyBuilder::dynamic()
            .translation(Vector::new(0.0, 1.01, 0.0))
            .can_sleep(false),
        ColliderBuilder::cuboid(0.5, 0.5, 0.5).friction(1.2),
    );
    world.bodies.get_mut(handle).unwrap().add_thrust(
        1,
        Vector::new(2.0, 0.0, 0.0),
        AngVector::default(),
        None,
        Persistence::Persistent,
        false,
    );
    world.set_force_cancel(ForceCancelConfig::gradual(1.0));
    for _ in 0..240 {
        world.step();
    }
    let left = thrust_of(&world, handle);
    assert!(
        left < 0.5,
        "static friction must absorb the thrust, {left} of 2.0 left"
    );
    assert!(
        world.bodies.get(handle).unwrap().linvel().length() < 1.0e-1,
        "the crate must not slide"
    );
}

#[test]
fn push_pop_coordinates_are_bit_identical_to_the_stock_path() {
    // The coordinate pass computes the same values, whatever the distribution: a
    // pile stepped with push/pop on and off must agree exactly, body by body.
    let scene = || {
        let mut world = PhysicsWorld::default();
        world.insert(
            RigidBodyBuilder::fixed(),
            ColliderBuilder::cuboid(6.0, 0.1, 6.0),
        );
        for i in 0..48 {
            world.insert(
                RigidBodyBuilder::dynamic()
                    .translation(Vector::new(
                        (i % 8) as Real * 1.01 - 4.0,
                        0.55 + (i / 8) as Real * 1.02,
                        0.0,
                    ))
                    // Never sleep: the pass must keep committing poses for the whole
                    // comparison, and a sleeping pile would leave nothing to compare.
                    .can_sleep(false),
                ColliderBuilder::cuboid(0.5, 0.5, 0.5),
            );
        }
        world
    };

    let mut stock = scene();
    let mut push_pop = scene();
    push_pop.set_rigid_pipeline(RigidPipelineConfig::push_pop());
    assert!(push_pop.rigid_pipeline_config().push_pop);

    for step in 0..60 {
        stock.step();
        push_pop.step();
        for (handle, a) in stock.bodies.iter() {
            let b = &push_pop.bodies[handle];
            assert_eq!(
                a.position(),
                b.position(),
                "pose of {handle:?} diverged at step {step}"
            );
            assert_eq!(a.linvel(), b.linvel());
            assert_eq!(a.angvel(), b.angvel());
            for (ha, hb) in a.colliders().iter().zip(b.colliders()) {
                assert_eq!(
                    stock.colliders[*ha].position(),
                    push_pop.colliders[*hb].position()
                );
            }
        }
    }
    // The pass really committed the poses through the pipeline (and the collider
    // AABBs it assigned reached the broad phase, since the pile came to rest). Only a
    // `parallel` build actually distributes it; elsewhere the same pass runs inline.
    let stats = *push_pop.rigid_pipeline_stats();
    assert_eq!(stats.push_pop, cfg!(feature = "parallel"));
    assert!(stats.posed_bodies > 0);
    assert!(stats.moved_colliders > 0);
}

#[test]
fn push_pop_coordinates_are_repeatable() {
    // Same world, two runs in the same process: the claim order of the work queue is
    // not observable, because the values are merged in dense body order.
    let run = || {
        let mut world = PhysicsWorld::default();
        world.insert(
            RigidBodyBuilder::fixed(),
            ColliderBuilder::cuboid(4.0, 0.1, 4.0),
        );
        for i in 0..96 {
            world.insert(
                RigidBodyBuilder::dynamic().translation(Vector::new(
                    (i % 4) as Real * 1.05 - 2.0,
                    0.55 + (i / 4) as Real * 1.03,
                    0.0,
                )),
                ColliderBuilder::cuboid(0.5, 0.5, 0.5),
            );
        }
        world.set_rigid_pipeline(RigidPipelineConfig::push_pop());
        for _ in 0..90 {
            world.step();
        }
        world
            .bodies
            .iter()
            .map(|(_, rb)| *rb.position())
            .collect::<Vec<_>>()
    };

    let first = run();
    let second = run();
    assert_eq!(first.len(), second.len());
    for (a, b) in first.iter().zip(second.iter()) {
        assert_eq!(a, b, "the push/pop passes must be deterministic");
    }
}

/// Rough cost of the coordinate pass, chunked loop vs push/pop engine.
///
/// `cargo test -p rapier3d --release --test rigid_pipeline -- --ignored --nocapture bench`
#[test]
#[ignore = "benchmark"]
fn bench_pose_pass() {
    use std::time::Instant;

    for bodies in [512usize, 2048, 8192] {
        for push_pop in [false, true] {
            let mut world = PhysicsWorld::default();
            world.insert(
                RigidBodyBuilder::fixed(),
                ColliderBuilder::cuboid(40.0, 0.1, 40.0),
            );
            let side = (bodies as Real).sqrt().ceil() as usize;
            for i in 0..bodies {
                let (handle, _) = world.insert(
                    RigidBodyBuilder::dynamic()
                        .translation(Vector::new(
                            (i % side) as Real * 1.02 - side as Real * 0.5,
                            0.55 + (i / side) as Real * 1.02,
                            0.0,
                        ))
                        .can_sleep(false),
                    ColliderBuilder::cuboid(0.5, 0.5, 0.5),
                );
                // Irregular per-body cost: some bodies carry up to 7 extra colliders,
                // which is exactly the imbalance a count-based chunk split cannot see.
                for k in 0..(i % 8) {
                    world.insert_collider(
                        ColliderBuilder::ball(0.1 + 0.02 * k as Real)
                            .translation(Vector::new(0.6, 0.0, 0.0)),
                        Some(handle),
                    );
                }
            }
            world.set_rigid_pipeline(RigidPipelineConfig {
                push_pop,
                ..RigidPipelineConfig::default()
            });
            for _ in 0..30 {
                world.step();
            }
            // Two timed runs, keep the best: the machine also runs the test harness.
            let steps = 120;
            let mut ms = f64::MAX;
            for _ in 0..2 {
                let start = Instant::now();
                for _ in 0..steps {
                    world.step();
                }
                ms = ms.min(start.elapsed().as_secs_f64() * 1000.0 / steps as f64);
            }
            let stats = *world.rigid_pipeline_stats();
            println!(
                "pose pass: bodies={bodies} push_pop={push_pop} posed={} aabbs={} {ms:.3} ms/step",
                stats.posed_bodies, stats.moved_colliders
            );
        }
    }
}
