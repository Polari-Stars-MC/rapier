//! End-to-end tests of the soft-body pipeline (SoA view, 一维化 edge stream, push/pop
//! passes, per-particle force registries, 力抵消 and the GPU-heterogeneous projection)
//! through [`PhysicsWorld`].
//!
//! Every test drives real steps, not the passes directly: the point is that the
//! pipeline is wired into the step and that switching it off leaves the simulation
//! exactly as it was.

use rapier3d::dynamics::force_containers::{ForceKind, Persistence};
use rapier3d::dynamics::particle_pipeline::GpuMode;
use rapier3d::dynamics::rigid_pipeline::ForceCancelConfig;
use rapier3d::dynamics::soft_pipeline::{SOFT_GPU_ENV, SoftPipelineConfig};
use rapier3d::dynamics::{RigidBodyBuilder, SoftBodyBuilder, SoftBodyHandle};
use rapier3d::geometry::ColliderBuilder;
use rapier3d::math::{Real, Vector};
use rapier3d::prelude::PhysicsWorld;

/// A straight chain of `n` particles along `x`, rest length 1.
fn chain_builder(n: usize) -> SoftBodyBuilder {
    let positions: Vec<Vector> = (0..n).map(|i| Vector::new(i as Real, 0.0, 0.0)).collect();
    let edges: Vec<[u32; 2]> = (0..n - 1).map(|i| [i as u32, i as u32 + 1]).collect();
    SoftBodyBuilder::new(positions).mass(1.0).edges(edges)
}

/// The same chain, stretched `spacing` apart after the insertion (so the rest lengths
/// are the 1.0 ones and the material is under tension).
fn stretched_chain(
    world: &mut PhysicsWorld,
    n: usize,
    spacing: Real,
    pinned: bool,
) -> SoftBodyHandle {
    let mut builder = chain_builder(n);
    if pinned {
        builder = builder.pinned_particles((0..n).map(|i| i as u32));
    }
    let handle = world.insert_soft_body(builder);
    let sb = world.soft_bodies.get_mut(handle).unwrap();
    for i in 0..n {
        sb.set_particle_position(i, Vector::new(i as Real * spacing, 0.0, 0.0));
        sb.set_particle_velocity(i, Vector::ZERO);
    }
    handle
}

fn particle_positions(world: &PhysicsWorld, handle: SoftBodyHandle) -> Vec<Vector> {
    let sb = world.soft_bodies.get(handle).unwrap();
    (0..sb.num_particles())
        .map(|i| sb.particle_position(i))
        .collect()
}

fn centroid(world: &PhysicsWorld, handle: SoftBodyHandle) -> Vector {
    let positions = particle_positions(world, handle);
    let sum = positions.iter().fold(Vector::ZERO, |sum, p| sum + p);
    sum / positions.len() as Real
}

/// A world with gravity off, so only the pipeline moves the body.
fn weightless_world() -> PhysicsWorld {
    let mut world = PhysicsWorld::default();
    world.gravity = Vector::ZERO;
    world
}

#[test]
fn the_pipeline_runs_nothing_by_default() {
    let config = SoftPipelineConfig::default();
    assert!(!config.enabled());
    assert!(config.strain_limit.is_none());
    assert_eq!(config.gpu, GpuMode::Off);

    let mut world = weightless_world();
    let _handle = stretched_chain(&mut world, 6, 1.5, false);
    world.set_soft_pipeline(config);
    for _ in 0..10 {
        world.step();
    }
    let stats = world.soft_pipeline_stats();
    assert_eq!(stats.bodies, 0);
    assert_eq!(stats.particles, 0);
    assert_eq!(stats.edges, 0);
    assert_eq!(stats.forced_particles, 0);
    assert!(!stats.limit_on_gpu);
}

#[test]
fn a_registry_thrust_lifts_a_soft_body() {
    let mut plain = weightless_world();
    let handle_plain = stretched_chain(&mut plain, 6, 1.0, false);
    for _ in 0..20 {
        plain.step();
    }

    let mut pipelined = weightless_world();
    let handle = stretched_chain(&mut pipelined, 6, 1.0, false);
    pipelined.set_soft_pipeline(SoftPipelineConfig::push_pop());
    let particles = pipelined.soft_bodies.get(handle).unwrap().num_particles();
    pipelined.soft_registry_mut(handle).add_body(
        ForceKind::Thrust,
        Persistence::Persistent,
        particles,
        Vector::new(0.0, 25.0, 0.0),
    );
    for _ in 0..20 {
        pipelined.step();
    }

    let lifted = centroid(&pipelined, handle).y;
    let still = centroid(&plain, handle_plain).y;
    assert!(
        lifted > still + 0.01,
        "the thrust did not move the body: {lifted} vs {still}"
    );
    let stats = pipelined.soft_pipeline_stats();
    assert_eq!(stats.forced_particles, particles);
    assert!((stats.force_applied.y - 25.0 * particles as Real).abs() < 1.0e-6);
    // The entries are persistent: they are still there after the steps.
    let registry = pipelined.soft_registry(handle).unwrap();
    assert_eq!(registry.len(), 1);
    assert_eq!(registry.entries(ForceKind::Thrust)[0].force.y, 25.0);
}

#[test]
fn a_held_thrust_is_cancelled_and_a_free_one_is_not() {
    // Pinned at both ends and pulled along the chain: the material holds it.
    let mut world = weightless_world();
    let handle = stretched_chain(&mut world, 6, 1.5, true);
    world.set_soft_pipeline(
        SoftPipelineConfig::push_pop().with_cancel(ForceCancelConfig::gradual(2.0)),
    );
    let particles = world.soft_bodies.get(handle).unwrap().num_particles();
    world.soft_registry_mut(handle).add_body(
        ForceKind::Thrust,
        Persistence::Persistent,
        particles,
        Vector::new(120.0, 0.0, 0.0),
    );
    for _ in 0..30 {
        world.step();
    }
    let held = world
        .soft_registry(handle)
        .unwrap()
        .entries(ForceKind::Thrust)[0]
        .force
        .x;
    assert!(held < 120.0, "the held thrust was not cancelled: {held}");
    assert!(world.soft_pipeline_stats().cancel.cancelled.x > 0.0);

    // Nothing else holds the same chain (no pins): the thrust stays.
    let mut free = weightless_world();
    let free_handle = stretched_chain(&mut free, 6, 1.0, false);
    free.set_soft_pipeline(
        SoftPipelineConfig::push_pop().with_cancel(ForceCancelConfig::gradual(2.0)),
    );
    free.soft_registry_mut(free_handle).add_body(
        ForceKind::Thrust,
        Persistence::Persistent,
        particles,
        Vector::new(120.0, 0.0, 0.0),
    );
    for _ in 0..30 {
        free.step();
    }
    assert_eq!(
        free.soft_registry(free_handle)
            .unwrap()
            .entries(ForceKind::Thrust)[0]
            .force
            .x,
        120.0
    );
}

#[test]
fn the_strain_limiter_fights_a_thrust_that_stretches_the_chain() {
    // A continuous thrust with one pinned end: the solver keeps stretching the chain,
    // so the strain is there every step and the limiter has something to fold back.
    fn scene(push_pop: bool, limit: Option<Real>) -> (PhysicsWorld, SoftBodyHandle) {
        let mut world = weightless_world();
        let builder = chain_builder(10).pinned_particles([0u32]);
        let handle = world.insert_soft_body(builder);
        world.set_soft_pipeline(SoftPipelineConfig {
            push_pop,
            strain_limit: limit,
            strain_omega: 1.0,
            ..SoftPipelineConfig::default()
        });
        let particles = world.soft_bodies.get(handle).unwrap().num_particles();
        world.soft_registry_mut(handle).add(
            ForceKind::Thrust,
            Persistence::Persistent,
            1,
            (particles - 1) as u32,
            Vector::new(400.0, 0.0, 0.0),
        );
        for _ in 0..12 {
            world.step();
        }
        (world, handle)
    }

    let (limited, handle) = scene(true, Some(0.05));
    let (free, free_handle) = scene(false, None);
    let with_limit = limited.soft_pipeline_stats().strain.max_strain;
    let without = free.soft_pipeline_stats().strain.max_strain;
    assert!(
        with_limit < without,
        "the limiter did not reduce the strain: {with_limit} vs {without}"
    );
    assert!(limited.soft_pipeline_stats().limit.over_limit > 0);
    let positions = particle_positions(&limited, handle);
    assert!(
        positions.windows(2).all(|w| w[1].x > w[0].x),
        "the chain folded"
    );
    assert!(positions.iter().all(|p| p.is_finite()));
    // `stats.strain` describes the shape the step started from, so it is compared with
    // the other pipeline's report, not with the positions after the step.
    let _ = free_handle;
}
#[test]
fn the_serial_and_push_pop_worlds_agree() {
    fn scene(push_pop: bool) -> (PhysicsWorld, SoftBodyHandle) {
        let mut world = weightless_world();
        let handle = stretched_chain(&mut world, 12, 1.4, false);
        world.set_soft_pipeline(SoftPipelineConfig {
            push_pop,
            strain_limit: Some(0.1),
            ..SoftPipelineConfig::default()
        });
        let particles = world.soft_bodies.get(handle).unwrap().num_particles();
        world.soft_registry_mut(handle).add_body(
            ForceKind::Wind,
            Persistence::Persistent,
            particles,
            Vector::new(0.0, 3.0, 0.0),
        );
        for _ in 0..25 {
            world.step();
        }
        (world, handle)
    }

    let (serial, handle_serial) = scene(false);
    let (distributed, handle) = scene(true);
    assert_eq!(
        particle_positions(&serial, handle_serial),
        particle_positions(&distributed, handle)
    );
    assert!(distributed.soft_pipeline_stats().push_pop);
    assert!(!serial.soft_pipeline_stats().push_pop);
}

#[test]
fn the_gpu_policy_is_opt_in_and_can_be_latched_off() {
    let mut world = weightless_world();
    let handle = stretched_chain(&mut world, 8, 1.6, false);
    world.set_soft_pipeline(SoftPipelineConfig::strain_limited_on_gpu(0.05));
    assert_eq!(world.soft_pipeline_config().gpu, GpuMode::Auto);
    // The "no GPU, ever" switch: the projection keeps running, on the CPU reference.
    world.disable_soft_gpu();
    assert_eq!(world.soft_pipeline_config().gpu, GpuMode::Off);
    for _ in 0..5 {
        world.step();
    }
    let stats = world.soft_pipeline_stats();
    assert!(!stats.limit_on_gpu);
    assert!(stats.strain.edges > 0);
    assert!(
        particle_positions(&world, handle)
            .iter()
            .all(|p| p.is_finite())
    );
}

#[test]
fn the_environment_switch_is_off_by_default() {
    // No assertion on the environment itself (the test runner may set it): the
    // contract is that an unset value never enables the policy by accident.
    let config = SoftPipelineConfig::from_env();
    if std::env::var(SOFT_GPU_ENV).is_err() && std::env::var("RAPIER_GPU").is_err() {
        assert_eq!(config.gpu, GpuMode::Off);
    }
}

#[test]
fn the_users_own_particle_force_survives_the_step() {
    // The pipeline adds the registry's force for the step and takes it back out
    // afterwards, so a user-set `force` is neither destroyed nor applied twice.
    let mut world = weightless_world();
    let _floor = world.insert(
        RigidBodyBuilder::fixed(),
        ColliderBuilder::cuboid(4.0, 0.1, 4.0),
    );
    let handle = world.insert_soft_body(chain_builder(6));
    world.set_soft_pipeline(SoftPipelineConfig::push_pop());
    let particles = world.soft_bodies.get(handle).unwrap().num_particles();
    world.soft_registry_mut(handle).add_body(
        ForceKind::Thrust,
        Persistence::Persistent,
        particles,
        Vector::new(0.0, 10.0, 0.0),
    );
    {
        let sb = world.soft_bodies.get_mut(handle).unwrap();
        for i in 0..particles {
            sb.add_particle_force(i, Vector::new(1.0, 0.0, 0.0), true);
        }
    }
    for _ in 0..5 {
        world.step();
        // After the step the user's force is still exactly what they wrote.
        let sb = world.soft_bodies.get(handle).unwrap();
        for i in 0..particles {
            assert_eq!(sb.particles()[i].force(), Vector::new(1.0, 0.0, 0.0));
        }
    }
}
