//! Building a soft body in a state that is not a rest state: the elastic and plastic state of its
//! elements, the state of its particles, and the anchor of its rigid-body attachments.
//!
//! The case these cover is world streaming: a body is crushed by a heavy object, removed while it
//! is still deformed, stored, and put back the way it was removed. The body is then *not* in its
//! rest state, and rebuilding it as if it were (particles moved out of a rest pose) is wrong: the
//! rest lengths it must spring back toward are the flowed ones, not the creation ones.

use rapier3d::math::{Matrix, Real, Vector};
use rapier3d::prelude::*;

fn p(x: Real, y: Real, z: Real) -> Vector {
    Vector::new(x, y, z)
}

/// A plastic material: an edge takes a permanent set past 5% strain.
fn plastic_material() -> SoftBodyMaterial {
    SoftBodyMaterial {
        edge_plastic_yield: 0.05,
        edge_plastic_creep: 50.0,
        edge_plastic_max: 0.5,
        ..SoftBodyMaterial::default()
    }
}

/// A three-particle chain, pinned at nothing, gravity off: only its edges move it.
fn chain(positions: Vec<Vector>) -> SoftBodyBuilder {
    SoftBodyBuilder::new(positions)
        .edges(vec![[0, 1], [1, 2]])
        .softness(SpringCoefficients::new(60.0, 1.0))
        .gravity_scale(0.0)
        .no_surface_collider()
        .can_sleep(false)
}

fn length_between(world: &PhysicsWorld, body: SoftBodyHandle, a: usize, b: usize) -> Real {
    let sb = &world.soft_bodies[body];
    (sb.particle_position(a) - sb.particle_position(b)).length()
}

/// The state of the whole body, as a world-streaming save reads it out of a live body.
struct Snapshot {
    positions: Vec<Vector>,
    velocities: Vec<Vector>,
    /// The pose the body was created in: what the builder takes as `rest_positions`.
    rest_positions: Vec<Vector>,
    /// The goal shape the body has now (its rest positions, flowed): what a rebuilt body must
    /// re-derive, not what it is given.
    goal_positions: Vec<Vector>,
    edge_rest_lengths: Vec<Real>,
    edge_impulses: Vec<Real>,
    edge_stresses: Vec<Real>,
    plastic_strains: Vec<Real>,
}

impl Snapshot {
    fn of(sb: &SoftBody) -> Self {
        Self {
            positions: sb.particle_positions().collect(),
            velocities: sb.particle_velocities().collect(),
            rest_positions: sb.particle_initial_rest_positions().collect(),
            goal_positions: sb.particle_rest_positions().collect(),
            edge_rest_lengths: sb.edges().iter().map(|e| e.rest_length).collect(),
            edge_impulses: sb.edges().iter().map(|e| e.impulse()).collect(),
            edge_stresses: sb.edges().iter().map(|e| e.stress()).collect(),
            plastic_strains: sb.edges().iter().map(|e| e.plastic_strain()).collect(),
        }
    }
}

/// A body rebuilt from a [`Snapshot`] is the body the snapshot was taken from: the same state, the
/// same rest shape, the same permanent set — and it goes on simulating identically.
#[test]
fn a_body_rebuilt_from_its_state_continues_the_simulation() {
    let mut world = PhysicsWorld::new();
    let original = world.insert_soft_body(
        chain(vec![p(0.0, 0.0, 0.0), p(1.0, 0.0, 0.0), p(2.0, 0.0, 0.0)])
            .material(plastic_material()),
    );
    // Stretch it past the yield, then let it settle: the edges flow, the body ends up longer than
    // its creation pose, out of equilibrium.
    world.soft_bodies[original].set_particle_position(2, p(2.6, 0.0, 0.0));
    for _ in 0..240 {
        world.step();
    }
    let snapshot = Snapshot::of(&world.soft_bodies[original]);
    assert!(
        snapshot.plastic_strains.iter().any(|s| *s > 0.01),
        "the edges did not take a permanent set: {:?}",
        snapshot.plastic_strains
    );
    assert!(
        snapshot
            .edge_rest_lengths
            .iter()
            .any(|l| (l - 1.0).abs() > 0.01),
        "the rest lengths did not follow the flow: {:?}",
        snapshot.edge_rest_lengths
    );

    // Rebuild it from the snapshot, in the same world: nothing else was stored.
    let rebuilt = world.insert_soft_body(
        chain(snapshot.positions.clone())
            .rest_positions(snapshot.rest_positions.clone())
            .edge_rest_lengths(snapshot.edge_rest_lengths.clone())
            .edge_impulses(snapshot.edge_impulses.clone())
            .edge_stresses(snapshot.edge_stresses.clone())
            .particle_velocities(snapshot.velocities.clone())
            .material(plastic_material()),
    );
    let copy = Snapshot::of(&world.soft_bodies[rebuilt]);
    for i in 0..snapshot.positions.len() {
        assert!(
            (copy.positions[i] - snapshot.positions[i]).length() < 1e-6,
            "particle {i} moved"
        );
        assert!(
            (copy.velocities[i] - snapshot.velocities[i]).length() < 1e-6,
            "particle {i} lost its velocity"
        );
        assert!(
            (copy.goal_positions[i] - snapshot.goal_positions[i]).length() < 1e-4,
            "particle {i} lost its goal shape"
        );
    }
    for i in 0..snapshot.edge_rest_lengths.len() {
        assert!(
            (copy.edge_rest_lengths[i] - snapshot.edge_rest_lengths[i]).abs() < 1e-6,
            "edge {i} lost its rest length"
        );
        assert!(
            (copy.plastic_strains[i] - snapshot.plastic_strains[i]).abs() < 1e-6,
            "edge {i} lost its permanent set"
        );
        assert!(
            (copy.edge_impulses[i] - snapshot.edge_impulses[i]).abs() < 1e-6,
            "edge {i} lost its warm-start impulse"
        );
        assert!(
            (copy.edge_stresses[i] - snapshot.edge_stresses[i]).abs() < 1e-6,
            "edge {i} lost its tear load"
        );
    }

    // Both bodies are in the same world now, out of contact with anything: they are the same body,
    // so they must stay the same body.
    for step in 0..120 {
        world.step();
        let (a, b) = (&world.soft_bodies[original], &world.soft_bodies[rebuilt]);
        for i in 0..a.num_particles() {
            let (pa, pb) = (a.particle_position(i), b.particle_position(i));
            assert!(
                (pa - pb).length() < 1e-5,
                "step {step}: particle {i} diverged: {pa:?} vs {pb:?}"
            );
        }
    }
}

/// A body stored while it was being crushed comes back crushed: its elements' rest lengths are the
/// ones they flowed to, so it keeps the deformation it took — and recovers only the elastic part.
#[test]
fn a_crushed_body_comes_back_crushed_and_recovers_the_elastic_part() {
    // The pose it was created in (edges 1 apart), the crimp it took (0.8), and the elastic squeeze
    // the weight still puts on it (particles 0.7 apart).
    let created = vec![p(0.0, 0.0, 0.0), p(1.0, 0.0, 0.0), p(2.0, 0.0, 0.0)];
    let crushed = vec![p(0.0, 0.0, 0.0), p(0.7, 0.0, 0.0), p(1.4, 0.0, 0.0)];

    let mut world = PhysicsWorld::new();
    let body = world.insert_soft_body(
        chain(crushed.clone())
            .rest_positions(created.clone())
            .edge_rest_lengths([0.8, 0.8]),
    );
    {
        let sb = &world.soft_bodies[body];
        assert!((sb.edge_rest_length(0) - 0.8).abs() < 1e-6);
        assert!((sb.edges()[0].plastic_strain() + 0.2).abs() < 1e-6);
        assert!((sb.edges()[1].plastic_strain() + 0.2).abs() < 1e-6);
        // It springs back toward the crimped shape, not toward the creation pose.
        let rest: Vec<Vector> = sb.particle_rest_positions().collect();
        assert!(
            (rest[1].x - rest[0].x - 0.8).abs() < 1e-4
                && (rest[2].x - rest[1].x - 0.8).abs() < 1e-4,
            "the rest shape is not the crimp: {rest:?}"
        );
    }

    // The weight goes away: it recovers the elastic squeeze and stops at the crimp.
    for _ in 0..600 {
        world.step();
    }
    let recovered = length_between(&world, body, 0, 1);
    assert!(
        (recovered - 0.8).abs() < 0.01,
        "the body did not recover to its crimp: {recovered}"
    );

    // Had it been rebuilt as if the crushed pose were its rest state, it would be stuck there: the
    // elastic part of the squeeze would be no squeeze at all.
    let mut naive = PhysicsWorld::new();
    let stuck = naive.insert_soft_body(chain(crushed));
    for _ in 0..600 {
        naive.step();
    }
    let still = length_between(&naive, stuck, 0, 1);
    assert!(
        (still - 0.7).abs() < 0.01,
        "a body rebuilt at rest in its crushed pose moved: {still}"
    );
}

/// The tear load of an edge (its smoothed `stress`) is part of the state: an edge stored near its
/// tear threshold tears where it would have, not as if it had been unloaded.
#[test]
fn an_edge_tear_load_can_be_restored() {
    let material = SoftBodyMaterial {
        tear_strain: Some(0.2),
        tear_smoothing: 0.5,
        ..SoftBodyMaterial::default()
    };
    // A rope held stretched by both ends (created with edges 1 apart, held 1.24 apart: a constant
    // 24% strain, i.e. a load of 1.2), smoothed slowly enough that an unloaded edge takes ~50 steps
    // to reach its threshold.
    let stretched = || {
        let n = 7;
        SoftBodyBuilder::new((0..n).map(|i| p(1.24 * i as Real, 0.0, 0.0)).collect())
            .rest_positions((0..n).map(|i| p(i as Real, 0.0, 0.0)).collect())
            .pinned_particles([0, n as u32 - 1])
            .edges((0..n as u32 - 1).map(|i| [i, i + 1]).collect())
            .material(material)
            .gravity_scale(0.0)
            .no_surface_collider()
            .can_sleep(false)
    };
    let mut world = PhysicsWorld::new();
    // Only the middle edge is stored loaded: tearing it leaves two pieces of three edges each.
    let loaded = world.insert_soft_body(stretched().edge_stresses([0.0, 0.0, 0.0, 0.95, 0.0, 0.0]));
    let unloaded = world.insert_soft_body(stretched());
    assert_eq!(world.soft_bodies[loaded].edges()[3].stress(), 0.95);
    assert_eq!(world.soft_bodies[unloaded].edges()[3].stress(), 0.0);

    // Both ropes are over their threshold, but only the edge that was stored near its tear load
    // gets there within 20 steps.
    for _ in 0..20 {
        world.step();
    }
    assert!(
        world.soft_bodies[loaded].edges().len() < 6,
        "the restored tear load did not tear the edge: {} edges left",
        world.soft_bodies[loaded].edges().len()
    );
    assert_eq!(
        world.soft_bodies[unloaded].edges().len(),
        6,
        "the unloaded edge tore: the restored load was not what made the difference"
    );
}
/// An attachment can be anchored away from the particle's current position, and restored from the
/// anchor it had — so a body reloaded in its deformed pose attaches where it was attached.
#[test]
fn an_attachment_can_start_with_an_offset() {
    let mut world = PhysicsWorld::new();
    let (bar, _) = world.insert(RigidBodyBuilder::fixed(), ColliderBuilder::ball(0.1));
    // The particle hangs a metre below the point it must hold (the bar's origin).
    let body = world.insert_soft_body(
        SoftBodyBuilder::new(vec![p(0.0, -1.0, 0.0)])
            .gravity_scale(0.0)
            .no_surface_collider()
            .can_sleep(false),
    );
    let offset = p(0.0, -1.0, 0.0);
    world.soft_bodies[body].attach_particle_with_offset(0, bar, &world.bodies, offset);
    let anchor = world.soft_bodies[body].particle_attachments()[0].local_anchor;
    assert!(
        anchor.length() < 1e-6,
        "the anchor is not where the particle was attached: {anchor:?}"
    );
    for _ in 0..300 {
        world.step();
    }
    let pulled = world.soft_bodies[body].particle_position(0);
    assert!(
        pulled.length() < 0.05,
        "the offset attachment did not pull the particle to its anchor: {pulled:?}"
    );

    // The anchor is the state a save keeps: attaching at it again is attaching the same way.
    world.soft_bodies[body].detach_particle(0);
    assert!(world.soft_bodies[body].particle_attachments().is_empty());
    world.soft_bodies[body].attach_particle_at_local(0, bar, anchor);
    let restored = world.soft_bodies[body].particle_attachments()[0].local_anchor;
    assert!((restored - anchor).length() < 1e-9);
}

/// A state that does not fit the body is ignored rather than poisoning it.
#[test]
fn a_state_that_does_not_fit_is_ignored() {
    let mut world = PhysicsWorld::new();
    let body = world.insert_soft_body(
        SoftBodyBuilder::new(vec![p(0.0, 0.0, 0.0), p(1.0, 0.0, 0.0)])
            .edges(vec![[0, 1]])
            .no_surface_collider()
            .can_sleep(false)
            // One entry short: it describes no particle.
            .particle_velocities([p(9.0, 0.0, 0.0)])
            // Not a length: the rest pose's length stands.
            .edge_rest_lengths([Real::NAN])
            // Not a shape: the rest pose's shape stands.
            .rest_positions(vec![p(Real::NAN, 0.0, 0.0), p(Real::NAN, 0.0, 0.0)]),
    );
    let sb = &world.soft_bodies[body];
    assert_eq!(sb.particle_velocity(0), Vector::ZERO);
    assert!((sb.edge_rest_length(0) - 1.0).abs() < 1e-6);
    assert_eq!(sb.edges()[0].plastic_strain(), 0.0);
    for p in sb.particles() {
        assert!(p.position().is_finite() && p.rest_position().is_finite());
    }
    world.step();
}

/// The cells' permanent stretch is part of the state too: a body reloaded mid-plastic-flow keeps the
/// rest shape its cells flowed into instead of treating the deformed shape as its rest shape.
#[test]
fn a_cell_body_keeps_its_flowed_rest_shape() {
    let tetra = || {
        SoftBodyBuilder::new(vec![
            p(0.0, 0.0, 0.0),
            p(1.0, 0.0, 0.0),
            p(0.0, 1.0, 0.0),
            p(0.0, 0.0, 1.0),
        ])
        .cells(vec![[0, 1, 2, 3]])
        .cell_model(SoftBodyCellModel::Corotational)
        .gravity_scale(0.0)
        .no_surface_collider()
        .can_sleep(false)
    };
    let mut world = PhysicsWorld::new();
    let plain = world.insert_soft_body(tetra());
    // A flow that squashes the cell along x: the rest edge matrix becomes `P` (the canonical
    // tetrahedron's is the identity), so the rest volume follows its determinant.
    let flow = Matrix::from_diagonal(Vector::new(0.5, 1.0, 1.0));
    let flowed = world.insert_soft_body(tetra().cell_plastic_stretches(vec![flow]));

    let plain_cell = world.soft_bodies[plain].cells()[0];
    let flowed_cell = world.soft_bodies[flowed].cells()[0];
    assert_eq!(plain_cell.plastic_stretch(), Matrix::IDENTITY);
    assert_eq!(flowed_cell.plastic_stretch(), flow);
    assert!((plain_cell.rest_volume - 1.0 / 6.0).abs() < 1e-6);
    assert!(
        (flowed_cell.rest_volume - 0.5 / 6.0).abs() < 1e-6,
        "the flowed rest volume did not follow the stretch: {}",
        flowed_cell.rest_volume
    );

    // And it is readable back: what a save stores rebuilds the same cell.
    let stored = flowed_cell.plastic_stretch();
    let again = world.insert_soft_body(tetra().cell_plastic_stretches(vec![stored]));
    let again_cell = world.soft_bodies[again].cells()[0];
    assert_eq!(again_cell.plastic_stretch(), stored);
    assert!((again_cell.rest_volume - flowed_cell.rest_volume).abs() < 1e-9);
}
