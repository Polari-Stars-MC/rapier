//! 刚体流水线: the rigid-body half of the data-oriented pipeline, in two push/pop
//! (推栈/压栈) passes.
//!
//! | Pass | What it does | File |
//! | --- | --- | --- |
//! | coordinates | materializes each moved body's `next_position` into its current pose, propagates it to the body's colliders, refreshes the world mass-properties and assigns every moved collider's fresh broad-phase AABB | [`poses`] |
//! | force cancellation | lets contact resistance *gradually* absorb the stored forces it opposes (a thruster pressed onto a wall, a crate held by friction), instead of leaving them wound up | [`cancel`] |
//!
//! Both passes are indexed functions of a dense body index, so both are distributed
//! by the same engine: a worker claims a batch of indices from an atomic cursor
//! (压栈), pushes it on its own LIFO and pops it back (推栈), computing one body's
//! values per pop. The values carry their dense index and are merged in that order,
//! so the parallel result is **identical to a serial walk**, bit for bit, for any
//! worker count (see [`work`]).
//!
//! Three-dimensional, like the particle pipeline whose push/pop primitive it shares.
//!
//! # Where the passes sit in a step
//!
//! * The coordinate pass replaces the parallel branch of the pipeline's own
//!   `advance_to_final_positions`: same values, same order, different distribution.
//! * The cancellation pass runs once per step, right before the transient force
//!   containers are drained — i.e. while the contact solver's reaction and friction
//!   readouts for this step are still alive, which is exactly the resistance it
//!   consumes.
//!
//! # Off by default, bit-identical when on
//!
//! [`RigidPipelineConfig::default`] keeps both passes on the stock path:
//! `push_pop: false` (the pipeline keeps its chunked loop) and
//! [`ForceCancelConfig::default`] (`ForceCancelMode::Off`, no force is ever touched).
//! Enabling the coordinate pass changes no result — the test suite asserts the two
//! paths agree bit for bit — so it is safe to turn on. Enabling cancellation *does*
//! change results, by design: the forces it eats are gone.

mod cancel;
mod poses;
mod work;

pub use self::cancel::{
    CancelKinds, ForceCancelConfig, ForceCancelMode, ForceCancelStats, ForceCancelValues,
};
pub use self::poses::PoseOutput;
pub use self::work::WorkEngine;

use crate::alloc_prelude::*;
use crate::dynamics::{RigidBodyHandle, RigidBodySet};
use crate::geometry::ColliderSet;
use crate::math::Real;

/// Configuration of the rigid-body push/pop pipeline.
#[derive(Clone, Copy, Debug, Default)]
pub struct RigidPipelineConfig {
    /// Run the coordinate pass through the push/pop engine instead of the pipeline's
    /// own chunked loop. Results are identical either way (asserted by the tests);
    /// the engine keeps one worker stack per thread and work-steals at the batch
    /// granularity. Without the `parallel` feature the same pass walks the indices in
    /// order on the calling thread, so the flag stays meaningful (and harmless).
    pub push_pop: bool,
    /// Claim granularity of the push/pop engine, in bodies. `0` = pick one from the
    /// active body count (`WorkEngine::suggested_chunk`).
    pub chunk: usize,
    /// The force-cancellation policy (off by default).
    pub cancel: ForceCancelConfig,
}

impl RigidPipelineConfig {
    /// The recommended opt-in for the coordinate pass: push/pop distribution, stock
    /// cancellation policy (off).
    pub fn push_pop() -> Self {
        Self {
            push_pop: true,
            ..Self::default()
        }
    }

    /// Push/pop coordinates *and* gradual force cancellation.
    pub fn with_cancel(mut self, cancel: ForceCancelConfig) -> Self {
        self.cancel = cancel;
        self
    }
}

/// What the pipeline did during the last step.
#[derive(Clone, Copy, Debug, Default)]
pub struct RigidPipelineStats {
    /// Bodies the coordinate pass committed.
    pub posed_bodies: usize,
    /// Colliders whose AABB the coordinate pass assigned.
    pub moved_colliders: usize,
    /// Whether the coordinate pass was *distributed* by the push/pop engine — i.e.
    /// the flag is on and the build has `parallel`.
    pub push_pop: bool,
    /// What the cancellation pass did (all zero when it is off).
    pub cancel: ForceCancelStats,
}

/// The rigid-body push/pop pipeline: two passes, one work engine, reused across steps.
#[derive(Default)]
pub struct RigidPipeline {
    config: RigidPipelineConfig,
    engine: WorkEngine,
    pose_output: PoseOutput,
    stats: RigidPipelineStats,
    /// Active body handles, kept as the pass' item list (no per-step allocation).
    handles: Vec<RigidBodyHandle>,
}

impl RigidPipeline {
    /// The current configuration.
    pub fn config(&self) -> &RigidPipelineConfig {
        &self.config
    }

    /// Replaces the configuration. Turning cancellation off restores the registry
    /// behaviour exactly (the entries keep whatever magnitude they have left).
    pub fn set_config(&mut self, config: RigidPipelineConfig) {
        self.config = config;
    }

    /// What the last step did.
    pub fn stats(&self) -> &RigidPipelineStats {
        &self.stats
    }

    /// The claim granularity this pass will use for `bodies` bodies.
    fn chunk_for(&self, bodies: usize) -> usize {
        if self.config.chunk > 0 {
            self.config.chunk
        } else {
            WorkEngine::suggested_chunk(bodies, WorkEngine::worker_count())
        }
    }

    /// Runs the coordinate pass over the active bodies and assigns the values the
    /// broad phase needs.
    ///
    /// The results land in [`Self::pose_output`], in dense body order.
    pub fn commit_poses(
        &mut self,
        handles: impl Iterator<Item = RigidBodyHandle>,
        bodies: &mut RigidBodySet,
        colliders: &mut ColliderSet,
        prediction: Real,
        dt: Real,
    ) {
        self.handles.clear();
        self.handles.extend(handles);
        let chunk = self.chunk_for(self.handles.len());
        // The pass needs `&mut self.engine` and `&mut self.pose_output` while the
        // handle list is only read: take the two owned buffers out so the borrows
        // are disjoint.
        let mut output = core::mem::take(&mut self.pose_output);
        let handles = core::mem::take(&mut self.handles);
        poses::commit_poses(
            &mut self.engine,
            &handles,
            bodies,
            colliders,
            prediction,
            dt,
            chunk,
            &mut output,
        );
        self.handles = handles;
        self.stats.posed_bodies = self.handles.len();
        self.stats.moved_colliders = output.moved.len();
        self.stats.push_pop = self.config.push_pop && WorkEngine::is_parallel();
        self.pose_output = output;
    }

    /// The values the last [`Self::commit_poses`] assigned, in dense body order.
    pub fn pose_output(&self) -> &PoseOutput {
        &self.pose_output
    }

    /// Runs the force-cancellation pass over the active bodies.
    ///
    /// Must run while the contact solver's `Friction` / `ContactReaction`
    /// observation containers of the step are still alive.
    pub fn cancel_forces(
        &mut self,
        handles: impl Iterator<Item = RigidBodyHandle>,
        bodies: &mut RigidBodySet,
        dt: Real,
    ) -> ForceCancelStats {
        if !self.config.cancel.enabled() {
            self.stats.cancel = ForceCancelStats::default();
            return self.stats.cancel;
        }
        self.handles.clear();
        self.handles.extend(handles);
        let chunk = self.chunk_for(self.handles.len());
        let config = self.config.cancel;
        let handles = core::mem::take(&mut self.handles);
        self.stats.cancel =
            cancel::cancel_forces(&mut self.engine, &handles, bodies, &config, dt, chunk);
        self.handles = handles;
        self.stats.cancel
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dynamics::RigidBodyBuilder;
    use crate::geometry::ColliderBuilder;
    use crate::math::Vector;
    use crate::prelude::PhysicsWorld;

    /// A pile that keeps touching, so the pose pass has something to commit.
    fn pile(steps: usize) -> PhysicsWorld {
        let mut world = PhysicsWorld::default();
        let _floor = world.insert(
            RigidBodyBuilder::fixed(),
            ColliderBuilder::cuboid(5.0, 0.1, 5.0),
        );
        for i in 0..24 {
            world.insert(
                RigidBodyBuilder::dynamic().translation(Vector::new(
                    (i % 6) as Real * 1.02 - 2.5,
                    0.6 + (i / 6) as Real * 1.05,
                    0.0,
                )),
                ColliderBuilder::cuboid(0.5, 0.5, 0.5),
            );
        }
        for _ in 0..steps {
            world.step();
        }
        world
    }

    #[test]
    fn push_pop_coordinates_match_the_stock_path() {
        // Same scene, one world on the chunked loop and one on push/pop: every pose
        // must agree exactly (the pass values are identical, only the distribution
        // differs).
        let mut stock = pile(40);
        let mut push_pop = pile(40);
        push_pop.set_rigid_pipeline(RigidPipelineConfig::push_pop());
        for _ in 0..40 {
            stock.step();
            push_pop.step();
            for (handle, a) in stock.bodies.iter() {
                let b = &push_pop.bodies[handle];
                assert_eq!(a.position(), b.position(), "pose diverged on {handle:?}");
                assert_eq!(a.linvel(), b.linvel());
                assert_eq!(a.angvel(), b.angvel());
            }
        }
    }

    #[test]
    fn the_stock_path_is_the_default() {
        let world = pile(2);
        assert!(!world.rigid_pipeline_config().push_pop);
        assert!(!world.rigid_pipeline_config().cancel.enabled());
        assert_eq!(world.rigid_pipeline_stats().cancel.entries, 0);
    }
}
