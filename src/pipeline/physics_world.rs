use crate::alloc_prelude::*;
#[cfg(all(feature = "alloc", feature = "std", feature = "dim3"))]
use crate::dynamics::fluid::FluidWorld;
#[cfg(all(feature = "alloc", feature = "std", feature = "dim3"))]
use crate::dynamics::rigid_gpu::{RelaxStats, RigidGpuBackend, RigidGpuConfig};
use crate::dynamics::{
    CCDSolver, GenericJoint, ImpulseJoint, ImpulseJointHandle, ImpulseJointSet,
    IntegrationParameters, IslandManager, Multibody, MultibodyJointHandle, MultibodyJointSet,
    MultibodyLink, MultibodyLinkId, RigidBody, RigidBodyHandle, RigidBodySet, SoftBindingError,
    SoftBody, SoftBodyBuilder, SoftBodyHandle, SoftBodySet, SoftBodyTearEvent, SoftClusterRemoval,
    SoftMeshBinding,
};
use crate::geometry::{
    BroadPhaseBvh, Collider, ColliderHandle, ColliderSet, ContactPair, DefaultBroadPhase,
    NarrowPhase,
};
use crate::math::{DIM, Real, Vector};
use crate::pipeline::{
    CollisionPipeline, EventHandler, PhysicsHooks, PhysicsPipeline, Quarantine, QueryFilter,
    QueryPipeline,
};
use parry::bounding_volume::{Aabb, BoundingVolume};
use parry::partitioning::BvhNode;
use parry::query::details::ShapeCastOptions;
use parry::query::{NonlinearRigidMotion, RayCast, ShapeCastHit};
use parry::shape::{FeatureId, Shape};

use crate::geometry::{PointProjection, Ray, RayIntersection};
use crate::math::Pose;

#[cfg(feature = "debug-render")]
use crate::pipeline::{DebugRenderBackend, DebugRenderPipeline};

/// A convenience wrapper that bundles all the Rapier physics state into a single struct.
///
/// Rapier intentionally splits its state across many structs (`RigidBodySet`, `ColliderSet`,
/// `NarrowPhase`, etc.) to give you fine-grained control over borrowing. This is important
/// for advanced use cases, but it makes simple setups verbose.
///
/// `PhysicsWorld` gives you a single struct for the common case. All fields are `pub`, so
/// you can always reach in and borrow individual fields when the borrow checker requires it.
///
/// # Example
/// ```
/// # use rapier3d::prelude::*;
/// let mut world = PhysicsWorld::default();
///
/// // Create a ground plane
/// let (_ground, _) = world.insert(
///     RigidBodyBuilder::fixed(),
///     ColliderBuilder::cuboid(10.0, 0.1, 10.0),
/// );
///
/// // Create a falling ball
/// let (ball, _) = world.insert(
///     RigidBodyBuilder::dynamic().translation(Vector::new(0.0, 5.0, 0.0)),
///     ColliderBuilder::ball(0.5),
/// );
///
/// // Simulate 100 steps
/// for _ in 0..100 {
///     world.step();
/// }
///
/// println!("Ball position: {:?}", world.bodies[ball].translation());
/// ```
#[cfg_attr(feature = "serde-serialize", derive(Serialize, Deserialize))]
pub struct PhysicsWorld {
    /// Gravity applied to all dynamic bodies each step.
    pub gravity: Vector,
    /// Parameters controlling the simulation (timestep, solver iterations, etc.).
    pub integration_parameters: IntegrationParameters,
    /// The main simulation pipeline that orchestrates each physics step.
    #[cfg_attr(feature = "serde-serialize", serde(skip))]
    pub physics_pipeline: PhysicsPipeline,
    /// Workspace for collision-only updates that do not integrate positions or solve constraints.
    #[cfg_attr(feature = "serde-serialize", serde(skip))]
    pub collision_pipeline: CollisionPipeline,
    /// Manages active/sleeping body groups (islands) for efficient simulation.
    pub islands: IslandManager,
    /// The broad-phase acceleration structure for fast spatial queries.
    pub broad_phase: BroadPhaseBvh,
    /// Precise contact and intersection detection between collider pairs.
    pub narrow_phase: NarrowPhase,
    /// All rigid bodies in this world.
    pub bodies: RigidBodySet,
    /// All colliders (collision shapes) in this world.
    pub colliders: ColliderSet,
    /// All impulse-based joints (hinges, springs, ropes, etc.).
    pub impulse_joints: ImpulseJointSet,
    /// All multibody joints (kinematic chains, articulations).
    pub multibody_joints: MultibodyJointSet,
    /// All soft bodies (deformable particle bodies).
    pub soft_bodies: SoftBodySet,
    /// The continuous collision detection solver.
    ///
    /// Workspace only: not part of a snapshot (see the type docs).
    #[cfg_attr(feature = "serde-serialize", serde(skip))]
    pub ccd_solver: CCDSolver,
    /// All fluid bodies (SPH particle clouds). Stepped independently after the
    /// rigid-body pipeline, mirroring `soft_bodies` (Phase 0 of the fluid
    /// roadmap; rigid-body coupling arrives later).
    #[cfg_attr(feature = "serde-serialize", serde(skip))]
    #[cfg(all(feature = "alloc", feature = "std", feature = "dim3"))]
    pub fluids: Vec<FluidWorld>,
    /// The opt-in rigid-body contact relaxation (GPU when available, CPU otherwise).
    ///
    /// Runs nothing at all under [`RigidGpuConfig::default`]; enable it with
    /// [`set_rigid_gpu`](Self::set_rigid_gpu).
    #[cfg_attr(feature = "serde-serialize", serde(skip))]
    #[cfg(all(feature = "alloc", feature = "std", feature = "dim3"))]
    rigid_gpu: crate::dynamics::rigid_gpu::RigidGpu,
}

impl Default for PhysicsWorld {
    fn default() -> Self {
        Self {
            gravity: Vector::Y * -9.81,
            integration_parameters: IntegrationParameters::default(),
            physics_pipeline: PhysicsPipeline::new(),
            collision_pipeline: CollisionPipeline::new(),
            islands: IslandManager::new(),
            broad_phase: DefaultBroadPhase::default(),
            narrow_phase: NarrowPhase::new(),
            bodies: RigidBodySet::new(),
            colliders: ColliderSet::new(),
            impulse_joints: ImpulseJointSet::new(),
            multibody_joints: MultibodyJointSet::new(),
            soft_bodies: SoftBodySet::new(),
            ccd_solver: CCDSolver::new(),
            #[cfg(all(feature = "alloc", feature = "std", feature = "dim3"))]
            fluids: Vec::new(),
            #[cfg(all(feature = "alloc", feature = "std", feature = "dim3"))]
            rigid_gpu: Default::default(),
        }
    }
}

impl PhysicsWorld {
    /// Creates a new physics world with default parameters and gravity `(0, -9.81, 0)`.
    pub fn new() -> Self {
        Self::default()
    }

    // ── Simulation ──────────────────────────────────────────────────────

    /// Advance the simulation by one timestep, using no hooks and no event handler.
    ///
    /// This is the simplest way to step. If you need collision events or physics hooks,
    /// use [`step_with_events`](Self::step_with_events).
    pub fn step(&mut self) {
        self.step_with_events(&(), &());
    }

    /// Advance the simulation by one timestep with custom physics hooks and event handling.
    ///
    /// # Example
    /// ```
    /// # use rapier3d::prelude::*;
    /// # let mut world = PhysicsWorld::default();
    /// # use std::sync::mpsc::channel;
    /// let (collision_send, collision_recv) = channel();
    /// let (contact_force_send, contact_force_recv) = channel();
    /// let (soft_body_tear_send, soft_body_tear_recv) = channel();
    /// let event_handler =
    ///     ChannelEventCollector::new(collision_send, contact_force_send, soft_body_tear_send);
    ///
    /// world.step_with_events(&(), &event_handler);
    ///
    /// while let Ok(event) = collision_recv.try_recv() {
    ///     println!("Collision event: {:?}", event);
    /// }
    /// ```
    pub fn step_with_events(&mut self, hooks: &dyn PhysicsHooks, events: &dyn EventHandler) {
        self.physics_pipeline.step(
            self.gravity,
            &self.integration_parameters,
            &mut self.islands,
            &mut self.broad_phase,
            &mut self.narrow_phase,
            &mut self.bodies,
            &mut self.colliders,
            &mut self.impulse_joints,
            &mut self.multibody_joints,
            &mut self.soft_bodies,
            &mut self.ccd_solver,
            hooks,
            events,
        );
        // Opt-in rigid-body contact relaxation: an order-independent (Jacobi) extra solve
        // of this step's contacts, on the GPU when the world has one, on the CPU otherwise.
        // No-op unless `set_rigid_gpu` enabled it (see `RigidGpuConfig`).
        #[cfg(all(feature = "alloc", feature = "std", feature = "dim3"))]
        self.rigid_gpu.step(
            &mut self.bodies,
            &self.colliders,
            &self.narrow_phase,
            self.integration_parameters.dt,
        );
        // Phase 0 (fluid SPH): advance every fluid particle cloud independently,
        // after the rigid-body pipeline. No rigid coupling yet.
        //
        // Each fluid resolves its own backend (CPU SIMD/parallel, or a GPU when the
        // build has the `gpu` feature and the machine has an adapter), so a world
        // can mix both across its fluids.
        #[cfg(all(feature = "alloc", feature = "std", feature = "dim3"))]
        {
            let dt = self.integration_parameters.dt;
            for fluid in &mut self.fluids {
                fluid.step(dt);
            }
        }
    }

    // ── Rigid-body GPU relaxation ────────────────────────────────────────

    /// Enables (or reconfigures) the rigid-body contact relaxation stage.
    ///
    /// The stage is an **extra, order-independent** contact solve on top of the
    /// solver's own sweeps: every contact point computes its impulse delta from the
    /// same frozen velocity snapshot (Jacobi), so the result does not depend on a
    /// constraint ordering and ports to a device without changing the solver's
    /// Gauss-Seidel behaviour. The accumulated impulse is clamped at zero, so the
    /// stage can only remove closing velocity — it never adds energy.
    ///
    /// [`RigidGpuConfig::default`] is fully off. Use [`RigidGpuConfig::enabled`] to
    /// run it on a GPU when this build has the `gpu` feature and the machine has a
    /// usable adapter (falling back to the CPU silently), or
    /// [`RigidGpuConfig::cpu_only`] to never touch a device.
    ///
    /// ```no_run
    /// # use rapier3d::prelude::*;
    /// # let mut world = PhysicsWorld::default();
    /// world.set_rigid_gpu(RigidGpuConfig::enabled());
    /// for _ in 0..100 {
    ///     world.step();
    /// }
    /// println!("{:?}", world.rigid_gpu_backend());
    /// ```
    #[cfg(all(feature = "alloc", feature = "std", feature = "dim3"))]
    pub fn set_rigid_gpu(&mut self, config: RigidGpuConfig) {
        self.rigid_gpu.set_config(config);
    }

    /// The current rigid-body relaxation settings.
    #[cfg(all(feature = "alloc", feature = "std", feature = "dim3"))]
    pub fn rigid_gpu_config(&self) -> RigidGpuConfig {
        *self.rigid_gpu.config()
    }

    /// Which backend the relaxation ran (or would run) on.
    #[cfg(all(feature = "alloc", feature = "std", feature = "dim3"))]
    pub fn rigid_gpu_backend(&self) -> RigidGpuBackend {
        self.rigid_gpu.backend()
    }

    /// What the last step's relaxation did, if the stage ran.
    #[cfg(all(feature = "alloc", feature = "std", feature = "dim3"))]
    pub fn rigid_gpu_stats(&self) -> Option<&RelaxStats> {
        self.rigid_gpu.stats()
    }

    /// Permanently disables GPU compute for the rest of the process.
    ///
    /// Idempotent and irreversible: the rigid relaxation (and every particle
    /// pipeline of this process) stops touching a device, releases it, and keeps
    /// running on the CPU. There is deliberately no counterpart to re-enable it —
    /// restart the process to probe an adapter again.
    #[cfg(all(feature = "alloc", feature = "std", feature = "dim3"))]
    pub fn disable_rigid_gpu(&mut self) {
        self.rigid_gpu.disable();
    }

    // ── 刚体流水线: push/pop coordinates + 力抵消 force cancellation ──────────

    /// Installs a [`RigidPipelineConfig`](crate::dynamics::rigid_pipeline::RigidPipelineConfig):
    /// the push/pop (推栈/压栈) coordinate pass and the force-cancellation policy.
    ///
    /// Both halves are off in [`RigidPipelineConfig::default`]. Turning the
    /// coordinate pass on changes no result (it is the same pass, distributed); the
    /// cancellation pass does change results by design, since it eats the stored
    /// forces that contact resistance is already holding off.
    #[cfg(all(feature = "alloc", feature = "std", feature = "dim3"))]
    pub fn set_rigid_pipeline(
        &mut self,
        config: crate::dynamics::rigid_pipeline::RigidPipelineConfig,
    ) {
        self.physics_pipeline.rigid_pipeline.set_config(config);
    }

    /// The current rigid-pipeline configuration.
    #[cfg(all(feature = "alloc", feature = "std", feature = "dim3"))]
    pub fn rigid_pipeline_config(&self) -> &crate::dynamics::rigid_pipeline::RigidPipelineConfig {
        self.physics_pipeline.rigid_pipeline.config()
    }

    /// What the last step's rigid-pipeline passes did.
    #[cfg(all(feature = "alloc", feature = "std", feature = "dim3"))]
    pub fn rigid_pipeline_stats(&self) -> &crate::dynamics::rigid_pipeline::RigidPipelineStats {
        self.physics_pipeline.rigid_pipeline.stats()
    }

    /// Enables 力抵消 (force cancellation) with the given policy.
    ///
    /// Stored forces of a cancellable kind (thrust, wind, magnetic, user, custom)
    /// are gradually absorbed by the contact resistance that opposes them, so a
    /// body pressed against an obstruction does not keep winding a force up that
    /// would burst the moment the obstruction goes away.
    #[cfg(all(feature = "alloc", feature = "std", feature = "dim3"))]
    pub fn set_force_cancel(&mut self, config: crate::dynamics::rigid_pipeline::ForceCancelConfig) {
        let mut pipeline = *self.physics_pipeline.rigid_pipeline.config();
        pipeline.cancel = config;
        self.physics_pipeline.rigid_pipeline.set_config(pipeline);
    }

    /// The current force-cancellation policy.
    #[cfg(all(feature = "alloc", feature = "std", feature = "dim3"))]
    pub fn force_cancel_config(&self) -> crate::dynamics::rigid_pipeline::ForceCancelConfig {
        self.physics_pipeline.rigid_pipeline.config().cancel
    }

    // ── 软体流水线 (soft-body pipeline) ──────────────────────────────────

    /// Enables (or reconfigures) the soft-body pipeline.
    ///
    /// It is the soft-body counterpart of [`Self::set_rigid_pipeline`]: the particles
    /// are gathered into an SoA view and a 一维化 stream, the edges are evaluated
    /// four/eight lanes at a time, every pass is distributed by the same push/pop
    /// engine, and the per-particle force registries are summed and (optionally)
    /// cancelled. [`SoftPipelineConfig::default`] runs nothing.
    ///
    /// ```no_run
    /// # use rapier3d::prelude::*;
    /// # use rapier3d::dynamics::soft_pipeline::SoftPipelineConfig;
    /// # use rapier3d::dynamics::rigid_pipeline::ForceCancelConfig;
    /// # let mut world = PhysicsWorld::default();
    /// // Persistent forces on particles, with the 力抵消 policy on top.
    /// world.set_soft_pipeline(
    ///     SoftPipelineConfig::push_pop().with_cancel(ForceCancelConfig::gradual(1.0)),
    /// );
    /// ```
    #[cfg(all(feature = "alloc", feature = "std", feature = "dim3"))]
    pub fn set_soft_pipeline(
        &mut self,
        config: crate::dynamics::soft_pipeline::SoftPipelineConfig,
    ) {
        self.physics_pipeline.soft_pipeline.set_config(config);
    }

    /// The current soft-body pipeline configuration.
    #[cfg(all(feature = "alloc", feature = "std", feature = "dim3"))]
    pub fn soft_pipeline_config(&self) -> crate::dynamics::soft_pipeline::SoftPipelineConfig {
        self.physics_pipeline.soft_pipeline.config()
    }

    /// What the last step's soft-body passes saw and did.
    #[cfg(all(feature = "alloc", feature = "std", feature = "dim3"))]
    pub fn soft_pipeline_stats(&self) -> crate::dynamics::soft_pipeline::SoftPipelineStats {
        self.physics_pipeline.soft_pipeline.stats()
    }

    /// The per-particle force registries of the soft bodies.
    #[cfg(all(feature = "alloc", feature = "std", feature = "dim3"))]
    pub fn soft_forces(&self) -> &crate::dynamics::soft_pipeline::SoftForces {
        self.physics_pipeline.soft_pipeline.forces()
    }

    /// The force registry of one soft body, created on first use.
    ///
    /// Entries are the persistent counterpart of
    /// [`SoftBody::add_particle_force`](crate::dynamics::SoftBody::add_particle_force):
    /// they are kept across steps, classified by
    /// [`ForceKind`](crate::dynamics::force_containers::ForceKind), and the pipeline
    /// applies them on top of the body's own `force` vector for the step, taking them
    /// back out afterwards.
    ///
    /// ```no_run
    /// # use rapier3d::prelude::*;
    /// # use rapier3d::dynamics::force_containers::{ForceKind, Persistence};
    /// # use rapier3d::dynamics::soft_pipeline::SoftPipelineConfig;
    /// # let mut world = PhysicsWorld::default();
    /// # let handle: SoftBodyHandle = unimplemented!();
    /// world.set_soft_pipeline(SoftPipelineConfig::push_pop());
    /// let particles = world.soft_bodies.get(handle).unwrap().num_particles();
    /// world.soft_registry_mut(handle).add_body(
    ///     ForceKind::Thrust,
    ///     Persistence::Persistent,
    ///     particles,
    ///     Vector::new(0.0, 40.0, 0.0),
    /// );
    /// ```
    #[cfg(all(feature = "alloc", feature = "std", feature = "dim3"))]
    pub fn soft_registry_mut(
        &mut self,
        handle: crate::dynamics::SoftBodyHandle,
    ) -> &mut crate::dynamics::soft_pipeline::SoftForceRegistry {
        self.physics_pipeline.soft_pipeline.registry_mut(handle)
    }

    /// The force registry of one soft body, if it has one.
    #[cfg(all(feature = "alloc", feature = "std", feature = "dim3"))]
    pub fn soft_registry(
        &self,
        handle: crate::dynamics::SoftBodyHandle,
    ) -> Option<&crate::dynamics::soft_pipeline::SoftForceRegistry> {
        self.physics_pipeline.soft_pipeline.registry(handle)
    }

    /// Sets the 力抵消 policy of the soft-body force registries.
    ///
    /// Same [`ForceCancelConfig`](crate::dynamics::rigid_pipeline::ForceCancelConfig)
    /// as the rigid bodies: the material's elastic load is the resistance that eats a
    /// stored force while the particles it pushes on cannot move.
    #[cfg(all(feature = "alloc", feature = "std", feature = "dim3"))]
    pub fn set_soft_force_cancel(
        &mut self,
        config: crate::dynamics::rigid_pipeline::ForceCancelConfig,
    ) {
        let mut pipeline = self.physics_pipeline.soft_pipeline.config();
        pipeline.cancel = config;
        self.physics_pipeline.soft_pipeline.set_config(pipeline);
    }

    /// Permanently disables GPU compute for the soft-body projection *and* for every
    /// other pipeline of this process, and keeps the CPU reference running.
    ///
    /// This is the "no GPU, ever" switch: no driver load, no probe, no fallback retry
    /// on the next step. The aggregate is still satisfied — the projection runs, just
    /// on the CPU.
    #[cfg(all(feature = "alloc", feature = "std", feature = "dim3"))]
    pub fn disable_soft_gpu(&mut self) {
        self.physics_pipeline.soft_pipeline.disable_gpu();
    }

    /// The adapter the soft-body projection runs on, if one is in use.
    #[cfg(all(feature = "alloc", feature = "std", feature = "dim3", feature = "gpu"))]
    pub fn soft_gpu_info(&self) -> Option<&crate::dynamics::particle_pipeline::GpuInfo> {
        self.physics_pipeline.soft_pipeline.gpu_info()
    }

    /// The soft-body pipeline configuration read from [`RAPIER_GPU`](crate::dynamics::particle_pipeline::GPU_DISABLE_ENV)
    /// and [`RAPIER_SOFT_GPU`](crate::dynamics::soft_pipeline::SOFT_GPU_ENV).
    ///
    /// An `off`-like value latches the process-wide switch, so no pipeline of this
    /// process touches a device afterwards; an `on`-like value enables the GPU policy
    /// (the projection itself still needs a [`strain_limit`](crate::dynamics::soft_pipeline::SoftPipelineConfig::strain_limit)).
    #[cfg(all(feature = "alloc", feature = "std", feature = "dim3"))]
    pub fn soft_pipeline_config_from_env(
        &self,
    ) -> crate::dynamics::soft_pipeline::SoftPipelineConfig {
        crate::dynamics::soft_pipeline::SoftPipelineConfig::from_env()
    }

    /// Update broad-phase and narrow-phase collision detection without advancing simulation.
    ///
    /// Uses the prediction distance from this world's integration parameters. This is useful
    /// after editing transforms when contacts and scene queries must be refreshed immediately.
    pub fn detect_collisions(&mut self, hooks: &dyn PhysicsHooks, events: &dyn EventHandler) {
        self.collision_pipeline.step(
            self.integration_parameters.prediction_distance(),
            &mut self.islands,
            &mut self.broad_phase,
            &mut self.narrow_phase,
            &mut self.bodies,
            &mut self.colliders,
            hooks,
            events,
        );
    }

    /// The bodies and colliders automatically disabled during the last step because their
    /// state became non-finite; see [`Quarantine`].
    pub fn quarantine(&self) -> &Quarantine {
        self.physics_pipeline.quarantine()
    }

    // ── Rigid bodies ────────────────────────────────────────────────────

    /// Insert a rigid body with an attached collider, and return both handles.
    ///
    /// This bundles the two most common setup steps — creating a body and attaching
    /// its collider — into a single call. For the rare case of a rigid body without
    /// any collider (typically an anchor body for joints), use
    /// [`insert_body`](Self::insert_body) instead. For compound bodies with multiple
    /// colliders, pass the first collider here and use
    /// [`insert_collider`](Self::insert_collider) with `Some(body_handle)` for the rest.
    ///
    /// # Example
    /// ```
    /// # use rapier3d::prelude::*;
    /// # let mut world = PhysicsWorld::default();
    /// let (body, collider) = world.insert(
    ///     RigidBodyBuilder::dynamic().translation(Vector::new(0.0, 5.0, 0.0)),
    ///     ColliderBuilder::ball(0.5),
    /// );
    /// ```
    pub fn insert(
        &mut self,
        body: impl Into<RigidBody>,
        collider: impl Into<Collider>,
    ) -> (RigidBodyHandle, ColliderHandle) {
        let body_handle = self.bodies.insert(body);
        let collider_handle =
            self.colliders
                .insert_with_parent(collider, body_handle, &mut self.bodies);
        (body_handle, collider_handle)
    }

    /// Insert a rigid body without any collider, and return its handle.
    ///
    /// Most bodies should be inserted together with a collider — prefer
    /// [`insert`](Self::insert) when possible. Use this method for bodies that
    /// truly don't need a collider, such as anchor bodies used purely as joint
    /// attachment points.
    ///
    /// # Example
    /// ```
    /// # use rapier3d::prelude::*;
    /// # let mut world = PhysicsWorld::default();
    /// let anchor = world.insert_body(RigidBodyBuilder::fixed());
    /// ```
    pub fn insert_body(&mut self, body: impl Into<RigidBody>) -> RigidBodyHandle {
        self.bodies.insert(body)
    }

    /// Remove a rigid body and all its attached colliders and joints.
    ///
    /// Returns the removed body, or `None` if the handle was invalid.
    pub fn remove_body(&mut self, handle: RigidBodyHandle) -> Option<RigidBody> {
        self.remove_body_with_colliders(handle, true)
    }

    /// Remove a rigid body and its joints, optionally preserving attached colliders.
    ///
    /// Preserved colliders become standalone colliders. Returns `None` for an invalid handle.
    pub fn remove_body_with_colliders(
        &mut self,
        handle: RigidBodyHandle,
        remove_attached_colliders: bool,
    ) -> Option<RigidBody> {
        self.bodies.remove(
            handle,
            &mut self.islands,
            &mut self.colliders,
            &mut self.impulse_joints,
            &mut self.multibody_joints,
            &mut self.soft_bodies,
            remove_attached_colliders,
        )
    }

    /// Wake a sleeping body, forcing it back into the active simulation.
    ///
    /// Useful after manually moving a body, applying forces, or otherwise wanting to make
    /// sure it gets simulated on the next step. No-op for already-awake bodies, and for
    /// fixed bodies (which don't sleep).
    ///
    /// # Parameters
    /// * `strong` — if `true`, the body is guaranteed to stay awake for several frames.
    ///   If `false`, it may sleep again immediately if sleep conditions are met.
    pub fn wake_up(&mut self, handle: RigidBodyHandle, strong: bool) {
        self.islands.wake_up(&mut self.bodies, handle, strong);
    }

    /// Wake every sleeping body in the world.
    pub fn wake_up_all(&mut self, strong: bool) {
        let handles: Vec<_> = self.bodies.iter().map(|(h, _)| h).collect();
        for handle in handles {
            self.islands.wake_up(&mut self.bodies, handle, strong);
        }
    }

    // ── Colliders ───────────────────────────────────────────────────────

    /// Insert a collider, optionally attached to a rigid body, and return its handle.
    ///
    /// Pass `Some(parent)` to attach the collider to a rigid body — its position will
    /// then be interpreted relative to its parent. Pass `None` for a standalone collider,
    /// useful for static collision geometry or sensors that don't need a rigid body.
    ///
    /// # Example
    /// ```
    /// # use rapier3d::prelude::*;
    /// # let mut world = PhysicsWorld::default();
    /// let body = world.insert_body(RigidBodyBuilder::dynamic());
    ///
    /// // Attached collider.
    /// let attached = world.insert_collider(ColliderBuilder::ball(0.5), Some(body));
    ///
    /// // Standalone collider (e.g. static geometry).
    /// let standalone = world.insert_collider(ColliderBuilder::cuboid(10.0, 0.1, 10.0), None);
    /// ```
    pub fn insert_collider(
        &mut self,
        collider: impl Into<Collider>,
        parent: Option<RigidBodyHandle>,
    ) -> ColliderHandle {
        match parent {
            Some(parent) => self
                .colliders
                .insert_with_parent(collider, parent, &mut self.bodies),
            None => self.colliders.insert(collider),
        }
    }

    /// Remove a collider from the world.
    ///
    /// Returns the removed collider, or `None` if the handle was invalid.
    pub fn remove_collider(&mut self, handle: ColliderHandle) -> Option<Collider> {
        self.colliders.remove(
            handle,
            &mut self.islands,
            &mut self.bodies,
            &mut self.soft_bodies,
            true,
        )
    }

    // ── Impulse joints ──────────────────────────────────────────────────

    /// Insert an impulse joint between two bodies and return its handle.
    ///
    /// # Example
    /// ```
    /// # use rapier3d::prelude::*;
    /// # let mut world = PhysicsWorld::default();
    /// let body1 = world.insert_body(RigidBodyBuilder::dynamic());
    /// let body2 = world.insert_body(RigidBodyBuilder::dynamic());
    /// let joint = world.insert_impulse_joint(body1, body2, RevoluteJointBuilder::new(Vector::Z));
    /// ```
    pub fn insert_impulse_joint(
        &mut self,
        body1: RigidBodyHandle,
        body2: RigidBodyHandle,
        joint: impl Into<GenericJoint>,
    ) -> ImpulseJointHandle {
        self.impulse_joints.insert(body1, body2, joint, true)
    }

    /// Remove an impulse joint.
    ///
    /// Returns the removed joint data, or `None` if the handle was invalid.
    pub fn remove_impulse_joint(&mut self, handle: ImpulseJointHandle) -> Option<GenericJoint> {
        self.impulse_joints.remove(handle, true).map(|j| j.data)
    }

    /// Iterate over every impulse joint in the world as `(handle, &joint)` pairs.
    pub fn impulse_joints(&self) -> impl Iterator<Item = (ImpulseJointHandle, &ImpulseJoint)> {
        self.impulse_joints.iter()
    }

    /// Iterate over every impulse joint attached to the given rigid body.
    ///
    /// Each item is `(body1, body2, joint_handle, &joint)`. `body1` and `body2` are the
    /// joint's endpoints — one of them is always `body`, the other is the neighbor.
    pub fn impulse_joints_with(
        &self,
        body: RigidBodyHandle,
    ) -> impl Iterator<
        Item = (
            RigidBodyHandle,
            RigidBodyHandle,
            ImpulseJointHandle,
            &ImpulseJoint,
        ),
    > {
        self.impulse_joints.attached_joints(body)
    }

    // ── Multibody joints ────────────────────────────────────────────────

    /// Insert a multibody joint between two bodies and return its handle.
    ///
    /// Returns `None` if the joint would create an invalid kinematic chain (e.g. a cycle).
    pub fn insert_multibody_joint(
        &mut self,
        body1: RigidBodyHandle,
        body2: RigidBodyHandle,
        joint: impl Into<GenericJoint>,
    ) -> Option<MultibodyJointHandle> {
        self.multibody_joints.insert(body1, body2, joint, true)
    }

    /// Remove a multibody joint.
    pub fn remove_multibody_joint(&mut self, handle: MultibodyJointHandle) {
        self.multibody_joints.remove(handle, true);
    }

    /// Iterate over every multibody joint in the world.
    ///
    /// Each item is `(joint_handle, &link_id, &multibody, &link)`.
    pub fn multibody_joints(
        &self,
    ) -> impl Iterator<
        Item = (
            MultibodyJointHandle,
            &MultibodyLinkId,
            &Multibody,
            &MultibodyLink,
        ),
    > {
        self.multibody_joints.iter()
    }

    /// Iterate over every multibody joint attached to the given rigid body.
    ///
    /// Each item is `(body1, body2, joint_handle)`. `body1` and `body2` are the joint's
    /// endpoints — one of them is always `body`, the other is the neighbor.
    pub fn multibody_joints_with(
        &self,
        body: RigidBodyHandle,
    ) -> impl Iterator<Item = (RigidBodyHandle, RigidBodyHandle, MultibodyJointHandle)> + '_ {
        self.multibody_joints.attached_joints(body)
    }

    // ── Soft bodies ─────────────────────────────────────────────────────

    /// Insert a soft body and return its handle; this creates its hidden root rigid body and its
    /// colliders (a deformable surface, or one ball per surface particle), which
    /// [`Self::remove_soft_body`] removes.
    pub fn insert_soft_body(&mut self, soft_body: SoftBodyBuilder) -> SoftBodyHandle {
        self.soft_bodies
            .insert(soft_body, &mut self.bodies, &mut self.colliders)
    }

    // ── Fluids ──────────────────────────────────────────────────────────

    /// Insert an SPH fluid cloud and return its index in [`Self::fluids`].
    ///
    /// [`Self::step`] advances every fluid after the rigid-body pipeline, each on
    /// its own backend (SoA + SIMD on the CPU, or the wgpu kernels when the build
    /// has the `gpu` feature and the machine has an adapter). Configure that per
    /// fluid with [`FluidWorld::set_pipeline_settings`]; use
    /// [`Self::disable_fluid_gpu`] to force every fluid of this world onto the CPU.
    #[cfg(all(feature = "alloc", feature = "std", feature = "dim3"))]
    pub fn insert_fluid(&mut self, fluid: FluidWorld) -> usize {
        self.fluids.push(fluid);
        self.fluids.len() - 1
    }

    /// Permanently disable GPU compute for every fluid of this world.
    ///
    /// The latch also applies to fluids inserted afterwards, because the whole
    /// process stops allowing GPU compute (see
    /// [`disable_gpu_globally`](crate::dynamics::particle_pipeline::disable_gpu_globally)):
    /// there is deliberately no counterpart to re-enable it.
    #[cfg(all(feature = "alloc", feature = "std", feature = "dim3"))]
    pub fn disable_fluid_gpu(&mut self) {
        for fluid in &mut self.fluids {
            fluid.disable_gpu();
        }
    }

    /// Inserts a collider holding a soft body's deformable collision mesh, bound to the cluster
    /// of `parent` (a cluster proxy: see
    /// [`ColliderSet::insert_deformable`](crate::geometry::ColliderSet::insert_deformable)).
    pub fn insert_deformable(
        &mut self,
        collider: impl Into<Collider>,
        binding: SoftMeshBinding,
        parent: RigidBodyHandle,
    ) -> Result<ColliderHandle, SoftBindingError> {
        self.colliders.insert_deformable(
            collider,
            binding,
            parent,
            &mut self.bodies,
            &mut self.soft_bodies,
        )
    }

    /// Remove a soft body, its root rigid body and its colliders.
    pub fn remove_soft_body(&mut self, handle: SoftBodyHandle) -> Option<SoftBody> {
        self.soft_bodies.remove(
            handle,
            &mut self.islands,
            &mut self.bodies,
            &mut self.colliders,
            &mut self.impulse_joints,
            &mut self.multibody_joints,
        )
    }

    /// Cuts a soft body along a blade (a world segment in 2D, a triangle in 3D) at once, without
    /// removing any material (see [`SoftBodySet::cut`]). Returns the tear event, or `None` when
    /// the cut changed nothing.
    pub fn cut_soft_body(
        &mut self,
        handle: SoftBodyHandle,
        blade: &[Vector; DIM],
    ) -> Option<SoftBodyTearEvent> {
        self.soft_bodies.cut(
            handle,
            blade,
            &mut self.islands,
            &mut self.bodies,
            &mut self.colliders,
            &mut self.impulse_joints,
            &mut self.multibody_joints,
        )
    }

    /// Tears a soft body at once along the given edges and through the given cells, without
    /// removing any material (see [`SoftBodySet::tear`] and [`SoftBody::tear_edge`]). Returns
    /// the tear event, or `None` when nothing changed.
    pub fn tear_soft_body(
        &mut self,
        handle: SoftBodyHandle,
        edges: &[u32],
        cells: &[u32],
    ) -> Option<SoftBodyTearEvent> {
        self.soft_bodies.tear(
            handle,
            edges,
            cells,
            &mut self.islands,
            &mut self.bodies,
            &mut self.colliders,
            &mut self.impulse_joints,
            &mut self.multibody_joints,
        )
    }

    /// Adds a cluster to a soft body: a set of its particles backed by a fresh proxy rigid
    /// body ([`crate::dynamics::RigidBodyType::SoftFrame`]) that impulse joints and colliders
    /// can attach to.
    /// Returns the cluster's index (see [`SoftBodySet::add_cluster`]).
    pub fn add_soft_body_cluster(
        &mut self,
        handle: SoftBodyHandle,
        particles: &[u32],
    ) -> Option<u32> {
        self.soft_bodies
            .add_cluster(handle, particles, &mut self.bodies, &mut self.colliders)
    }

    /// Removes a soft body's cluster, its proxy rigid body, and the particles only that
    /// cluster covered (see [`SoftBodySet::remove_cluster`]). Removing the proxy from the
    /// [`RigidBodySet`] is equivalent.
    pub fn remove_soft_body_cluster(
        &mut self,
        handle: SoftBodyHandle,
        cluster: u32,
    ) -> Option<SoftClusterRemoval> {
        self.soft_bodies.remove_cluster(
            handle,
            cluster,
            &mut self.islands,
            &mut self.bodies,
            &mut self.colliders,
            &mut self.impulse_joints,
            &mut self.multibody_joints,
        )
    }

    /// Iterate over every soft body in the world.
    pub fn soft_bodies(&self) -> impl Iterator<Item = (SoftBodyHandle, &SoftBody)> {
        self.soft_bodies.iter()
    }

    // ── Scene queries ───────────────────────────────────────────────────

    /// Get a [`QueryPipeline`] for performing spatial queries (raycasts, shape casts, etc.).
    ///
    /// # Example
    /// ```
    /// # use rapier3d::prelude::*;
    /// # let mut world = PhysicsWorld::default();
    /// # let (ground, _) = world.insert(
    /// #     RigidBodyBuilder::fixed(),
    /// #     ColliderBuilder::cuboid(10.0, 0.1, 10.0),
    /// # );
    /// # world.step();
    /// let query_pipeline = world.query_pipeline();
    /// let ray = Ray::new(Vector::new(0.0, 10.0, 0.0), Vector::new(0.0, -1.0, 0.0));
    /// if let Some((handle, toi)) = query_pipeline.cast_ray(&ray, Real::MAX, true) {
    ///     println!("Hit {:?} at distance {}", handle, toi);
    /// }
    /// ```
    pub fn query_pipeline(&self) -> QueryPipeline<'_> {
        self.query_pipeline_with_filter(QueryFilter::default())
    }

    /// Get a [`QueryPipeline`] with a custom [`QueryFilter`].
    pub fn query_pipeline_with_filter<'a>(&'a self, filter: QueryFilter<'a>) -> QueryPipeline<'a> {
        self.broad_phase.as_query_pipeline(
            self.narrow_phase.query_dispatcher(),
            &self.bodies,
            &self.colliders,
            filter,
        )
    }

    /// Cast a ray and return the first collider hit.
    ///
    /// Shorthand for `world.query_pipeline_with_filter(filter).cast_ray(...)`.
    ///
    /// Returns `Some((collider_handle, distance))`, or `None` if nothing was hit.
    /// Pass [`QueryFilter::default()`] to consider every collider.
    pub fn cast_ray<'a>(
        &'a self,
        ray: &Ray,
        max_toi: Real,
        solid: bool,
        filter: QueryFilter<'a>,
    ) -> Option<(ColliderHandle, Real)> {
        self.query_pipeline_with_filter(filter)
            .cast_ray(ray, max_toi, solid)
    }

    /// Cast a ray and return the first hit with surface normal information.
    ///
    /// Shorthand for `world.query_pipeline_with_filter(filter).cast_ray_and_get_normal(...)`.
    pub fn cast_ray_and_get_normal<'a>(
        &'a self,
        ray: &Ray,
        max_toi: Real,
        solid: bool,
        filter: QueryFilter<'a>,
    ) -> Option<(ColliderHandle, RayIntersection)> {
        self.query_pipeline_with_filter(filter)
            .cast_ray_and_get_normal(ray, max_toi, solid)
    }

    /// Cast (sweep) a shape through the world and return the first collider hit.
    ///
    /// Shorthand for `world.query_pipeline_with_filter(filter).cast_shape(...)`.
    pub fn cast_shape<'a>(
        &'a self,
        shape_pos: &Pose,
        shape_vel: Vector,
        shape: &dyn Shape,
        options: ShapeCastOptions,
        filter: QueryFilter<'a>,
    ) -> Option<(ColliderHandle, ShapeCastHit)> {
        self.query_pipeline_with_filter(filter)
            .cast_shape(shape_pos, shape_vel, shape, options)
    }

    /// Cast a shape with a nonlinear motion and return the first collider hit.
    ///
    /// Shorthand for `world.query_pipeline_with_filter(filter).cast_shape_nonlinear(...)`.
    pub fn cast_shape_nonlinear<'a>(
        &'a self,
        shape_motion: &NonlinearRigidMotion,
        shape: &dyn Shape,
        start_time: Real,
        end_time: Real,
        stop_at_penetration: bool,
        filter: QueryFilter<'a>,
    ) -> Option<(ColliderHandle, ShapeCastHit)> {
        self.query_pipeline_with_filter(filter)
            .cast_shape_nonlinear(
                shape_motion,
                shape,
                start_time,
                end_time,
                stop_at_penetration,
            )
    }

    /// Find the closest point on any collider to the given point.
    ///
    /// Shorthand for `world.query_pipeline_with_filter(filter).project_point(...)`.
    pub fn project_point<'a>(
        &'a self,
        point: Vector,
        max_dist: Real,
        solid: bool,
        filter: QueryFilter<'a>,
    ) -> Option<(ColliderHandle, PointProjection)> {
        self.query_pipeline_with_filter(filter)
            .project_point(point, max_dist, solid)
    }

    /// Project a point onto the closest collider and also return the geometric feature
    /// (vertex, edge, or face) that contains the projection.
    ///
    /// Shorthand for
    /// `world.query_pipeline_with_filter(filter).project_point_and_get_feature(...)`.
    pub fn project_point_and_get_feature<'a>(
        &'a self,
        point: Vector,
        filter: QueryFilter<'a>,
        max_dist: Real,
    ) -> Option<(ColliderHandle, PointProjection, FeatureId)> {
        self.query_pipeline_with_filter(filter)
            .project_point_and_get_feature(point, max_dist)
    }

    /// Iterate over every collider that the given ray passes through.
    ///
    /// Unlike [`cast_ray`](Self::cast_ray) which stops at the first hit, this yields
    /// every collider along the ray's path. Each item is
    /// `(handle, &collider, intersection)`.
    pub fn intersect_ray<'a>(
        &'a self,
        ray: Ray,
        max_toi: Real,
        solid: bool,
        filter: QueryFilter<'a>,
    ) -> impl Iterator<Item = (ColliderHandle, &'a Collider, RayIntersection)> + 'a {
        let bvh = &self.broad_phase.tree;
        let bodies = &self.bodies;
        let colliders = &self.colliders;
        bvh.leaves(move |node: &BvhNode| node.aabb().intersects_local_ray(&ray, max_toi))
            .filter_map(move |leaf| {
                let (co, co_handle) = colliders.get_unknown_gen(leaf)?;
                if filter.test(bodies, co_handle, co) {
                    let intersection =
                        co.shape
                            .cast_ray_and_get_normal(co.position(), &ray, max_toi, solid)?;
                    Some((co_handle, co, intersection))
                } else {
                    None
                }
            })
    }

    /// Iterate over every collider that contains the given point.
    ///
    /// Each item is `(handle, &collider)`.
    pub fn intersect_point<'a>(
        &'a self,
        point: Vector,
        filter: QueryFilter<'a>,
    ) -> impl Iterator<Item = (ColliderHandle, &'a Collider)> + 'a {
        let bvh = &self.broad_phase.tree;
        let bodies = &self.bodies;
        let colliders = &self.colliders;
        bvh.leaves(move |node: &BvhNode| node.aabb().contains_local_point(point))
            .filter_map(move |leaf| {
                let (co, co_handle) = colliders.get_unknown_gen(leaf)?;
                if filter.test(bodies, co_handle, co)
                    && co.shape.contains_point(co.position(), point)
                {
                    Some((co_handle, co))
                } else {
                    None
                }
            })
    }

    /// Iterate over every collider whose shape intersects the given shape positioned
    /// at `shape_pos`.
    ///
    /// Each item is `(handle, &collider)`.
    pub fn intersect_shape<'a>(
        &'a self,
        shape_pos: Pose,
        shape: &'a dyn Shape,
        filter: QueryFilter<'a>,
    ) -> impl Iterator<Item = (ColliderHandle, &'a Collider)> + 'a {
        let bvh = &self.broad_phase.tree;
        let bodies = &self.bodies;
        let colliders = &self.colliders;
        let dispatcher = self.narrow_phase.query_dispatcher();
        let shape_aabb = shape.compute_aabb(&shape_pos);
        bvh.leaves(move |node: &BvhNode| node.aabb().intersects(&shape_aabb))
            .filter_map(move |leaf| {
                let (co, co_handle) = colliders.get_unknown_gen(leaf)?;
                if filter.test(bodies, co_handle, co) {
                    let pos12 = shape_pos.inv_mul(co.position());
                    if dispatcher
                        .intersection_test(&pos12, shape, co.shape())
                        .is_ok_and(|hit| hit.intersecting)
                    {
                        return Some((co_handle, co));
                    }
                }
                None
            })
    }

    /// Iterate over every collider whose stored AABB intersects the given AABB.
    ///
    /// This is *conservative*: the AABBs used are the ones in the broad-phase BVH,
    /// not freshly recomputed collider AABBs. Useful for cheap, broad-strokes
    /// proximity queries.
    ///
    /// Each item is `(handle, &collider)`.
    pub fn intersect_aabb_conservative<'a>(
        &'a self,
        aabb: Aabb,
        filter: QueryFilter<'a>,
    ) -> impl Iterator<Item = (ColliderHandle, &'a Collider)> + 'a {
        let bvh = &self.broad_phase.tree;
        let bodies = &self.bodies;
        let colliders = &self.colliders;
        bvh.leaves(move |node: &BvhNode| node.aabb().intersects(&aabb))
            .filter_map(move |leaf| {
                let (co, co_handle) = colliders.get_unknown_gen(leaf)?;
                if filter.test(bodies, co_handle, co) {
                    Some((co_handle, co))
                } else {
                    None
                }
            })
    }

    // ── Contact / intersection queries (from NarrowPhase) ───────────────

    /// Get the contact pair between two specific colliders, if it exists.
    ///
    /// Returns `None` if the two colliders are not in contact or not neighbors
    /// in the broad-phase.
    pub fn contact_pair(
        &self,
        collider1: ColliderHandle,
        collider2: ColliderHandle,
    ) -> Option<&ContactPair> {
        self.narrow_phase.contact_pair(collider1, collider2)
    }

    /// Enables or disables collision detection between two specific colliders,
    /// regardless of their collision groups, solver hooks, or whether they are
    /// connected by a joint.
    ///
    /// This forwards to the narrow-phase's per-pair collision filter. Disabling a
    /// pair that was never disabled (or enabling a pair that was never disabled) is
    /// a no-op. The setting persists across `step` calls: an existing contact
    /// manifold for a disabled pair is cleared on the next step. This is symmetric:
    /// `set_collision_enabled(a, b, false)` is equivalent to
    /// `set_collision_enabled(b, a, false)`.
    pub fn set_collision_enabled(
        &mut self,
        collider1: ColliderHandle,
        collider2: ColliderHandle,
        enabled: bool,
    ) {
        if enabled {
            self.narrow_phase.enable_collision(collider1, collider2);
            // Re-enabling must re-arm the (possibly sleeping/settled) pair as a
            // narrow-phase update candidate: while disabled the sweep clears the
            // pair, and a settled pair is otherwise never revisited (it is neither
            // user-modified nor on an active body), so contacts would never be
            // recomputed. Mark both colliders as narrow-phase-modified (GROUPS is
            // an NF-only flag with no broad-phase or user-change side effects) and
            // put them in the modified set.
            for h in [collider1, collider2] {
                if let Some(co) = self.colliders.get_mut(h) {
                    co.changes |= crate::geometry::ColliderChanges::GROUPS;
                }
            }
        } else {
            self.narrow_phase.disable_collision(collider1, collider2);
        }
    }

    /// Returns `true` if collision between the two given colliders is currently
    /// *enabled* (i.e. not disabled via [`Self::set_collision_enabled`]).
    pub fn is_collision_enabled(
        &self,
        collider1: ColliderHandle,
        collider2: ColliderHandle,
    ) -> bool {
        self.narrow_phase.is_collision_enabled(collider1, collider2)
    }

    /// Iterate over all contact pairs involving the given collider.
    pub fn contact_pairs_with(
        &self,
        collider: ColliderHandle,
    ) -> impl Iterator<Item = &ContactPair> {
        self.narrow_phase.contact_pairs_with(collider)
    }

    /// Iterate over all contact pairs in the world.
    pub fn contact_pairs(&self) -> impl Iterator<Item = &ContactPair> {
        self.narrow_phase.contact_pairs()
    }

    /// Check if two specific colliders are intersecting (for sensor colliders).
    ///
    /// Returns `None` if the pair doesn't exist, `Some(true)` if intersecting.
    pub fn intersection_pair(
        &self,
        collider1: ColliderHandle,
        collider2: ColliderHandle,
    ) -> Option<bool> {
        self.narrow_phase.intersection_pair(collider1, collider2)
    }

    /// Iterate over all intersection pairs involving the given collider.
    ///
    /// Each item is `(handle_a, &collider_a, handle_b, &collider_b, intersecting)`.
    ///
    /// # Mutable access
    ///
    /// There is no `_mut` variant of this method: the same collider may appear in
    /// several intersection pairs, so a safe `Iterator` yielding `&mut Collider` from
    /// a pair iterator isn't possible in stable Rust. To mutate colliders based on
    /// intersection pairs, iterate here to collect the handles you care about, then
    /// call [`ColliderSet::get_pair_mut`](crate::geometry::ColliderSet::get_pair_mut)
    /// on [`self.colliders`](Self#structfield.colliders):
    ///
    /// ```
    /// # use rapier3d::prelude::*;
    /// # let mut world = PhysicsWorld::default();
    /// # let collider = ColliderHandle::invalid();
    /// let pairs: Vec<_> = world
    ///     .intersection_pairs_with(collider)
    ///     .map(|(h1, _, h2, _, _)| (h1, h2))
    ///     .collect();
    /// for (h1, h2) in pairs {
    ///     if let (Some(c1), Some(c2)) = world.colliders.get_pair_mut(h1, h2) {
    ///         // mutate c1 and c2…
    ///         # let _ = (c1, c2);
    ///     }
    /// }
    /// ```
    pub fn intersection_pairs_with(
        &self,
        collider: ColliderHandle,
    ) -> impl Iterator<Item = (ColliderHandle, &Collider, ColliderHandle, &Collider, bool)> + '_
    {
        self.narrow_phase
            .intersection_pairs_with(collider)
            .filter_map(move |(h1, h2, intersecting)| {
                let c1 = self.colliders.get(h1)?;
                let c2 = self.colliders.get(h2)?;
                Some((h1, c1, h2, c2, intersecting))
            })
    }

    /// Iterate over all intersection pairs in the world.
    ///
    /// Each item is `(handle_a, &collider_a, handle_b, &collider_b, intersecting)`.
    ///
    /// # Mutable access
    ///
    /// There is no `_mut` variant of this method: the same collider may appear in
    /// several intersection pairs, so a safe `Iterator` yielding `&mut Collider` from
    /// a pair iterator isn't possible in stable Rust. To mutate colliders based on
    /// intersection pairs, iterate here to collect the handles you care about, then
    /// call [`ColliderSet::get_pair_mut`](crate::geometry::ColliderSet::get_pair_mut)
    /// on [`self.colliders`](Self#structfield.colliders):
    ///
    /// ```
    /// # use rapier3d::prelude::*;
    /// # let mut world = PhysicsWorld::default();
    /// let pairs: Vec<_> = world
    ///     .intersection_pairs()
    ///     .map(|(h1, _, h2, _, _)| (h1, h2))
    ///     .collect();
    /// for (h1, h2) in pairs {
    ///     if let (Some(c1), Some(c2)) = world.colliders.get_pair_mut(h1, h2) {
    ///         // mutate c1 and c2…
    ///         # let _ = (c1, c2);
    ///     }
    /// }
    /// ```
    pub fn intersection_pairs(
        &self,
    ) -> impl Iterator<Item = (ColliderHandle, &Collider, ColliderHandle, &Collider, bool)> + '_
    {
        self.narrow_phase
            .intersection_pairs()
            .filter_map(move |(h1, h2, intersecting)| {
                let c1 = self.colliders.get(h1)?;
                let c2 = self.colliders.get(h2)?;
                Some((h1, c1, h2, c2, intersecting))
            })
    }

    // ── Iterators over all bodies and colliders ─────────────────────────

    /// Iterate over every rigid body in the world as `(handle, &body)` pairs.
    pub fn rigid_bodies(&self) -> impl Iterator<Item = (RigidBodyHandle, &RigidBody)> {
        self.bodies.iter()
    }

    /// Iterate over every rigid body in the world as `(handle, &mut body)` pairs.
    pub fn rigid_bodies_mut(&mut self) -> impl Iterator<Item = (RigidBodyHandle, &mut RigidBody)> {
        self.bodies.iter_mut()
    }

    /// Iterate over only the currently active (awake) rigid bodies.
    ///
    /// Sleeping bodies are skipped, as are bodies that never sleep but aren't part of any
    /// active island (e.g. unattached fixed bodies). This is the iterator to use when
    /// rendering or syncing transforms, since transforms of sleeping bodies haven't moved
    /// since the last step.
    pub fn active_bodies(&self) -> impl Iterator<Item = (RigidBodyHandle, &RigidBody)> + '_ {
        self.islands
            .active_bodies()
            .filter_map(move |h| Some((h, self.bodies.get(h)?)))
    }

    /// Iterate over every collider in the world as `(handle, &collider)` pairs.
    pub fn all_colliders(&self) -> impl Iterator<Item = (ColliderHandle, &Collider)> {
        self.colliders.iter()
    }

    /// Iterate over every collider in the world as `(handle, &mut collider)` pairs.
    pub fn all_colliders_mut(&mut self) -> impl Iterator<Item = (ColliderHandle, &mut Collider)> {
        self.colliders.iter_mut()
    }

    // ── Debug rendering ─────────────────────────────────────────────────

    /// Render debug information using the given debug-render pipeline and backend.
    ///
    /// This is a convenience method that passes all the required state to the
    /// debug-render pipeline.
    #[cfg(feature = "debug-render")]
    pub fn debug_render(
        &self,
        pipeline: &mut DebugRenderPipeline,
        backend: &mut impl DebugRenderBackend,
    ) {
        pipeline.render(
            backend,
            &self.bodies,
            &self.colliders,
            &self.impulse_joints,
            &self.multibody_joints,
            &self.narrow_phase,
            &self.soft_bodies,
        );
    }
}

#[cfg(all(feature = "parallel", not(feature = "unsync-callbacks")))]
impl PhysicsWorld {
    /// Configures a dedicated thread pool for this physics world’s parallel work.
    ///
    /// If `num_threads` is `0`, then the new threadpool will use rayon’s default
    /// number of threads.
    ///
    /// If no threadpool is configured, the global rayon thread pool, or the threadpool
    /// setup with `ThreadPool::install`, is used.
    pub fn configure_thread_pool(
        &mut self,
        num_threads: usize,
    ) -> Result<(), rayon::ThreadPoolBuildError> {
        self.physics_pipeline.configure_thread_pool(num_threads)
    }

    /// The thread-pool used by this physics world, if it was configured.
    pub fn thread_pool(&self) -> Option<std::sync::Arc<rayon::ThreadPool>> {
        self.physics_pipeline.thread_pool()
    }

    /// Sets (or clears) the thread pool running this physics world’s parallel work.
    ///
    /// Unlike [`Self::configure_thread_pool`], this takes an existing pool.
    pub fn set_thread_pool(&mut self, pool: Option<std::sync::Arc<rayon::ThreadPool>>) {
        self.physics_pipeline.set_thread_pool(pool)
    }

    /// Removes the dedicated thread pool: the parallel parts of the step run on whichever
    /// pool the calling thread is in again.
    pub fn clear_thread_pool(&mut self) {
        self.physics_pipeline.clear_thread_pool()
    }

    /// The number of workers this physics world’s parallel work runs on: the size of its
    /// dedicated thread pool if one was configured.
    pub fn num_threads(&self) -> Option<usize> {
        self.physics_pipeline.num_threads()
    }
}
