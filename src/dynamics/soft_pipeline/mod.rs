//! 软体流水线: the six data-oriented optimizations, applied to the soft bodies.
//!
//! The rigid side of this fork got them as [`rigid_pipeline`](super::rigid_pipeline)
//! and [`rigid_gpu`](super::rigid_gpu); the fluid side as
//! [`particle_pipeline`](super::particle_pipeline). This module is the soft-body
//! equivalent, and it is built the same way: a **derived** view of the data
//! ([`SoftSoa`], the edges' [`EdgePack`]), passes that write one value per fixed
//! slot, and **nothing running unless it is configured**.
//!
//! | optimization | here |
//! | --- | --- |
//! | SoA | [`SoftSoa`]: one axis array per field of every soft body's particles, padded to [`LANES`] |
//! | 一维化流 | [`SoftSoa::stream`]: the same particles as one flat `[Real]` slab, [`STREAM_STRIDE`] reals each |
//! | 推栈/压栈 | [`WorkEngine`](super::rigid_pipeline::WorkEngine) distributes the edge and particle batches of every pass |
//! | 显式 SIMD 4/8-wide | [`strain::evaluate`] runs one edge per lane (4 or 8 at a time, no cross-lane op) |
//! | 持久力和力的计算 | [`SoftForceRegistry`]: the rigid force registry (`ForceKind` / `Persistence`) at particle granularity |
//! | 力抵消 | [`SoftForceRegistry::cancel`]: the rigid [`ForceCancelConfig`] policy, held off by the material's elastic load |
//! | GPU 异构 | [`gpu`] (`gpu` feature): the projection on a device when one is usable, the CPU reference otherwise |
//!
//! # What a step does
//!
//! [`SoftPipeline::prepare`] runs at the top of the step, [`SoftPipeline::finish`] at
//! the bottom:
//!
//! 1. gather the particles into [`SoftSoa`] and their edges into [`EdgePack`];
//! 2. evaluate the edge stream (direction, stretch, strain) and report it;
//! 3. if a strain limit is configured, fold the over-stretched edges back
//!    ([`strain::limit_strain`] on the CPU, the same two dispatches on the device,
//!    Jacobi, under-relaxed) and write the positions;
//! 4. accumulate each particle's elastic load;
//! 5. run the 力抵消 policy on the registries — the forces the material holds off
//!    fade, the forces that move the material do not;
//! 6. sum the registries into the particles' `force` fields for the step.
//!
//! Then the step runs exactly as before, and [`SoftPipeline::finish`] takes the
//! registry's contribution back out, so the body's own `force` vector is left as the
//! user wrote it and nothing double-applies next step.
//!
//! # Off by default
//!
//! [`SoftPipelineConfig::default`] enables nothing: no projection, no cancellation,
//! [`GpuMode::Off`] and the registry — with no entries — contributes nothing. Every
//! effect is opt-in and documented per field.
//!
//! # Determinism
//!
//! Every value lands in a fixed slot: the kernels write edge `e`'s columns at `e`;
//! the reductions walk each particle's incident edges in ascending edge order; the
//! registries are summed in `ForceKind` order, then insertion order, then ascending
//! particle index; the reports are single ordered folds. So the parallel result is
//! the serial result, for any worker count — and the device result is the CPU
//! reference to `f32` rounding.

pub mod forces;
#[cfg(feature = "gpu")]
mod gpu;
pub mod soa;
pub mod strain;

pub use self::forces::{CancelContext, ParticleForceEntry, SoftForceRegistry, SoftForces};
pub use self::soa::{
    BodyRange, STREAM_FORCE, STREAM_POSITION, STREAM_REST, STREAM_STRIDE, STREAM_VELOCITY, SoftSoa,
    scatter_forces,
};
pub use self::strain::{
    EdgePack, EdgeState, Incidence, StrainLimitReport, StrainReport, elastic_load, evaluate,
    limit_strain, over_limit_counts, strain_report,
};

use crate::alloc_prelude::*;
#[cfg(feature = "gpu")]
use crate::dynamics::particle_pipeline::GpuConfig;
#[cfg(feature = "gpu")]
use crate::dynamics::particle_pipeline::GpuInfo;
use crate::dynamics::particle_pipeline::soa::SoaVec;
use crate::dynamics::particle_pipeline::{GpuMode, GpuUnavailable};
use crate::dynamics::rigid_pipeline::{ForceCancelConfig, ForceCancelStats, WorkEngine};
use crate::dynamics::{SoftBodyHandle, SoftBodySet};
use crate::math::{Real, Vector};

/// Environment variable that overrides the projection's GPU policy at process start.
///
/// `off`, `0`, `false`, `no`, `cpu` (any case) permanently disable GPU compute through
/// the same latch as `GPU_DISABLE_ENV`; `on`, `1`, `true`, `yes`, `gpu` enable the
/// [`GpuMode::Auto`] policy (overriding the off-by-default rule). Unset keeps the
/// programmatic configuration.
pub const SOFT_GPU_ENV: &str = "RAPIER_SOFT_GPU";

fn is_off_like(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "off" | "0" | "false" | "no" | "cpu"
    )
}

fn is_on_like(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "on" | "1" | "true" | "yes" | "gpu"
    )
}

/// How the soft-body pipeline runs. [`Self::default`] runs nothing.
#[derive(Clone, Copy, Debug)]
pub struct SoftPipelineConfig {
    /// Distribute the passes through the push/pop (推栈/压栈) engine. With the
    /// `parallel` feature the batches are claimed by several threads; without it the
    /// engine walks them on the calling thread, so the two paths are the same code.
    /// Off: the same batches are walked in order on the calling thread.
    ///
    /// Off by default: like the rigid coordinate pass, the engine is about a result
    /// that cannot depend on the worker count, not about throughput.
    pub push_pop: bool,
    /// Project the edges stretched past this ratio (`0.1` = 10%) back, at
    /// [`Self::strain_omega`]. `None` (default): no projection at all.
    ///
    /// The projection is a Jacobi (order-independent) average of the corrections the
    /// edges ask for: it only ever pulls over-stretched ends *together*, never apart,
    /// so it cannot inject stretch and cannot compress the material below what the
    /// solver decided.
    pub strain_limit: Option<Real>,
    /// Under-relaxation of [`Self::strain_limit`], in `[0, 1]`. Default: `0.7`.
    pub strain_omega: Real,
    /// How many projection passes one step runs. Default: `1` (the projection then
    /// converges over the following steps, like a Jacobi relaxation).
    pub strain_iterations: u32,
    /// GPU policy for the projection. [`GpuMode::Off`] (the default) keeps it on the
    /// CPU: no driver load, no probe. [`GpuMode::Auto`] uses a device when one is
    /// usable and falls back to the CPU otherwise, with no behaviour change.
    pub gpu: GpuMode,
    /// Below this many edges the projection stays on the CPU even when a device is
    /// available: one dispatch plus its read-back costs more than the tiny kernel.
    pub min_edges: usize,
    /// The 力抵消 policy applied to the registries. [`ForceCancelConfig::default`] is
    /// `Off`, i.e. the stored forces are never touched.
    pub cancel: ForceCancelConfig,
}

impl Default for SoftPipelineConfig {
    fn default() -> Self {
        Self {
            push_pop: false,
            strain_limit: None,
            strain_omega: 0.7,
            strain_iterations: 1,
            gpu: GpuMode::Off,
            min_edges: 8192,
            cancel: ForceCancelConfig::default(),
        }
    }
}

impl SoftPipelineConfig {
    /// Only the force registry: the SoA view and the edge pass that the values are
    /// computed from, with no projection and no cancellation.
    pub fn forces() -> Self {
        Self::default()
    }

    /// The push/pop-distributed passes (see [`Self::push_pop`]).
    pub fn push_pop() -> Self {
        Self {
            push_pop: true,
            ..Self::default()
        }
    }

    /// A strain limiter at `limit` (see [`Self::strain_limit`]).
    pub fn strain_limited(limit: Real) -> Self {
        Self {
            push_pop: true,
            strain_limit: Some(limit),
            ..Self::default()
        }
    }

    /// The same limiter, using a device when one is usable (see [`Self::gpu`]).
    pub fn strain_limited_on_gpu(limit: Real) -> Self {
        Self {
            gpu: GpuMode::Auto,
            ..Self::strain_limited(limit)
        }
    }

    /// Overrides the GPU policy (see [`Self::gpu`]).
    pub fn with_gpu(mut self, mode: GpuMode) -> Self {
        self.gpu = mode;
        self
    }

    /// Overrides how many projection passes a step runs.
    pub fn with_strain_iterations(mut self, iterations: u32) -> Self {
        self.strain_iterations = iterations;
        self
    }

    /// Overrides the 力抵消 policy.
    pub fn with_cancel(mut self, cancel: ForceCancelConfig) -> Self {
        self.cancel = cancel;
        self
    }

    /// Whether any pass runs.
    pub fn enabled(&self) -> bool {
        self.push_pop || self.strain_limit.is_some() || self.cancel.enabled()
    }

    /// Reads [`SOFT_GPU_ENV`] (and the shared GPU kill switch) into a config.
    ///
    /// An `off`-like value latches the process-wide switch, so no pipeline of this
    /// process touches a device afterwards; an `on`-like value returns the
    /// [`GpuMode::Auto`] policy. The projection still needs
    /// [`Self::strain_limit`] to be set.
    pub fn from_env() -> Self {
        let shared_off = crate::dynamics::particle_pipeline::gpu_globally_disabled()
            || crate::dynamics::particle_pipeline::parse_gpu_disable_env(
                std::env::var(crate::dynamics::particle_pipeline::GPU_DISABLE_ENV)
                    .ok()
                    .as_deref(),
            );
        if shared_off {
            crate::dynamics::particle_pipeline::disable_gpu_globally();
        }
        let mut config = Self::default();
        if shared_off {
            config.gpu = GpuMode::Off;
        }
        match std::env::var(SOFT_GPU_ENV).ok().as_deref() {
            Some(value) if is_off_like(value) => {
                crate::dynamics::particle_pipeline::disable_gpu_globally();
                config.gpu = GpuMode::Off;
            }
            // A latched failure wins: this only *permits* a device.
            Some(value)
                if is_on_like(value)
                    && !crate::dynamics::particle_pipeline::gpu_globally_disabled() =>
            {
                config.gpu = GpuMode::Auto;
            }
            _ => {}
        }
        config
    }
}

/// What the last [`SoftPipeline::prepare`] saw and did.
#[derive(Clone, Debug, Default)]
pub struct SoftPipelineStats {
    /// Soft bodies gathered.
    pub bodies: usize,
    /// Particles gathered.
    pub particles: usize,
    /// Edges packed.
    pub edges: usize,
    /// Particles the registries applied a force to.
    pub forced_particles: usize,
    /// Sum of the registry forces applied for the step (`N`, summed over the
    /// particles each entry acts on).
    pub force_applied: Vector,
    /// The deformation of the edge stream, after the projection when one ran.
    pub strain: StrainReport,
    /// What the strain limiter did.
    pub limit: StrainLimitReport,
    /// What the 力抵消 pass did.
    pub cancel: ForceCancelStats,
    /// Whether the passes were distributed by the push/pop engine.
    pub push_pop: bool,
    /// Whether the projection ran on a device (the CPU reference otherwise).
    pub limit_on_gpu: bool,
    /// Why the projection was not run on a device, when one was asked for.
    pub gpu_unavailable: Option<GpuUnavailable>,
}

/// The soft-body pipeline: SoA view, edge stream, force registries and the
/// 力抵消 policy. Held by [`PhysicsPipeline`](crate::pipeline::PhysicsPipeline).
#[derive(Default)]
pub struct SoftPipeline {
    config: SoftPipelineConfig,
    /// The push/pop distribution of every pass.
    engine: WorkEngine,
    /// The particles of every soft body, in SoA form.
    soa: SoftSoa,
    /// The registry forces applied this step (taken back out by [`Self::finish`]).
    applied: SoaVec,
    /// The edges of every soft body.
    pack: EdgePack,
    /// Per-edge direction / stretch / strain.
    state: EdgeState,
    /// Particle → incident edges.
    incidence: Incidence,
    /// Per-particle elastic load.
    load: SoaVec,
    /// The registries.
    forces: SoftForces,
    /// The composition of the set the [`Self::applied`] forces were written to.
    applied_snapshot: Vec<(SoftBodyHandle, u32)>,
    /// The last [`Self::prepare`]'s report.
    stats: SoftPipelineStats,
    /// Why the device is not being used, latched after the first failure.
    gpu_unavailable: Option<GpuUnavailable>,
    /// The device projector, once one has been created.
    #[cfg(feature = "gpu")]
    device: Option<gpu::GpuProjector>,
}

impl SoftPipeline {
    /// An idle pipeline ([`SoftPipelineConfig::default`]).
    pub fn new() -> Self {
        Self::default()
    }

    /// The current configuration.
    #[inline]
    pub fn config(&self) -> SoftPipelineConfig {
        self.config
    }

    /// Reconfigures the pipeline. Anything already stored in the registries is kept.
    ///
    /// Turning the GPU policy off releases the device (and reports
    /// [`GpuUnavailable::Disabled`]); turning it back on probes again, unless a failure
    /// was latched.
    pub fn set_config(&mut self, config: SoftPipelineConfig) {
        if config.gpu == GpuMode::Off && self.config.gpu != GpuMode::Off {
            self.release_device();
            self.gpu_unavailable = Some(GpuUnavailable::Disabled);
        }
        self.config = config;
    }

    /// Permanently disables GPU compute for the strain limiter *and* latches the
    /// process-wide switch off, so no other pipeline of this process touches a device
    /// either. The projection keeps running on the CPU reference.
    pub fn disable_gpu(&mut self) {
        crate::dynamics::particle_pipeline::disable_gpu_globally();
        self.config.gpu = GpuMode::Off;
        self.release_device();
        self.gpu_unavailable = Some(GpuUnavailable::Disabled);
    }

    /// The adapter the projection runs on, if one is in use.
    #[cfg(feature = "gpu")]
    pub fn gpu_info(&self) -> Option<&GpuInfo> {
        self.device.as_ref().map(|device| device.info())
    }

    /// Why the projection is not running on a device, when one was asked for.
    #[inline]
    pub fn gpu_unavailable(&self) -> Option<&GpuUnavailable> {
        self.gpu_unavailable.as_ref()
    }

    fn release_device(&mut self) {
        #[cfg(feature = "gpu")]
        {
            self.device = None;
        }
    }

    /// The last [`Self::prepare`]'s report.
    #[inline]
    pub fn stats(&self) -> SoftPipelineStats {
        self.stats.clone()
    }

    /// The registries, one per soft body.
    #[inline]
    pub fn forces(&self) -> &SoftForces {
        &self.forces
    }

    /// The registries, mutable.
    #[inline]
    pub fn forces_mut(&mut self) -> &mut SoftForces {
        &mut self.forces
    }

    /// The registry of `handle`, created on first use.
    pub fn registry_mut(&mut self, handle: SoftBodyHandle) -> &mut SoftForceRegistry {
        self.forces.entry(handle)
    }

    /// The registry of `handle`, if the body has one.
    pub fn registry(&self, handle: SoftBodyHandle) -> Option<&SoftForceRegistry> {
        self.forces.get(handle)
    }

    /// The SoA view of the last [`Self::prepare`] (empty until then).
    #[inline]
    pub fn soa(&self) -> &SoftSoa {
        &self.soa
    }

    /// The edge stream of the last [`Self::prepare`].
    #[inline]
    pub fn edges(&self) -> &EdgePack {
        &self.pack
    }

    /// Drops the transient registry entries (the ones an event pushed).
    pub fn drain_transient(&mut self) -> usize {
        let mut drained = 0;
        for (_, registry) in self.forces.bodies_mut() {
            drained += registry.drain_transient();
        }
        drained
    }

    /// Everything that must happen before the step: forces, cancellation, projection.
    pub fn prepare(&mut self, set: &mut SoftBodySet, dt: Real) {
        self.stats = SoftPipelineStats::default();
        self.applied.resize(0);
        self.applied_snapshot.clear();
        if !self.config.enabled() && self.forces.is_empty() {
            return;
        }
        self.forces.retain_live(set);
        // `push_pop` decides whether the batches are spread over the pool; the values
        // are the same either way.
        self.engine.set_distributed(self.config.push_pop);
        self.soa.gather(set);
        self.stats.bodies = self.soa.handles().len();
        self.stats.particles = self.soa.len();
        self.stats.push_pop = self.config.push_pop;
        self.stats.gpu_unavailable = self.gpu_unavailable.clone();
        if self.soa.is_empty() {
            return;
        }

        self.pack.pack(set, &self.soa);
        self.incidence.build(self.soa.len(), &self.pack);
        self.stats.edges = self.pack.len();
        evaluate(&mut self.engine, &self.pack, &self.soa, &mut self.state);
        self.stats.strain = strain_report(&self.pack, &self.state);

        if let Some(limit) = self.config.strain_limit {
            for _ in 0..self.config.strain_iterations.max(1) {
                let report = self.project_once(set, limit);
                self.stats.limit = report;
                if report.over_limit == 0 {
                    break;
                }
            }
            self.stats.strain = strain_report(&self.pack, &self.state);
            // The projection decides which backend ran, and why not.
            self.stats.gpu_unavailable = self.gpu_unavailable.clone();
        }

        // 力抵消: what the material holds off is what the registries may lose.

        if self.config.cancel.enabled() || !self.forces.is_empty() {
            elastic_load(
                &mut self.engine,
                &self.pack,
                &self.incidence,
                &self.state,
                &mut self.load,
            );
            let mut cancel_stats = ForceCancelStats::default();
            for (handle, registry) in self.forces.bodies_mut() {
                let Some(range) = self.soa.range_of(handle) else {
                    continue;
                };
                let has_contact = set
                    .get(handle)
                    .map(|sb| sb.contact_load > 0.0)
                    .unwrap_or(false);
                let context = CancelContext {
                    velocity: self.soa.vel(),
                    load: &self.load,
                    first: range.first as usize,
                    particles: range.count as usize,
                    has_contact,
                    dt,
                };
                let stats = registry.cancel(&self.config.cancel, &context);
                cancel_stats.bodies += stats.bodies;
                cancel_stats.cancelled_bodies += stats.cancelled_bodies;
                cancel_stats.entries += stats.entries;
                cancel_stats.resistance += stats.resistance;
                cancel_stats.cancelled += stats.cancelled;
            }
            self.stats.cancel = cancel_stats;
        }

        // The registries' forces for this step, summed in the fixed order.
        if self.forces.is_empty() {
            return;
        }
        self.applied.resize(self.soa.len());
        for (handle, registry) in self.forces.bodies() {
            let Some(range) = self.soa.range_of(handle) else {
                continue;
            };
            registry.accumulate(
                range.count as usize,
                &mut self.applied,
                range.first as usize,
            );
            self.stats.force_applied += registry.total_force();
            self.stats.forced_particles += range.count as usize;
        }
        if self.stats.forced_particles > 0 {
            scatter_forces(&self.applied, self.soa.len(), set, 1.0);
            self.applied_snapshot = self
                .soa
                .handles()
                .iter()
                .zip(self.soa.ranges())
                .map(|(handle, range)| (*handle, range.count))
                .collect();
        }
    }

    /// Runs one strain-limit sweep on whichever backend the policy picks, then
    /// re-reads the projected shape so the load and the report describe it.
    ///
    /// The values are the CPU reference's, on either backend: one dispatch per edge
    /// for the direction and the over-limit excess, one per particle to reduce its
    /// incident edges in ascending edge order. On an `f32` device the positions come
    /// back rounded to `f32`, which is the only difference.
    fn project_once(&mut self, set: &mut SoftBodySet, limit: Real) -> StrainLimitReport {
        let (over_limit, moved) =
            over_limit_counts(&self.pack, &self.state, &self.incidence, limit);
        let max_strain = strain_report(&self.pack, &self.state).max_strain;
        if over_limit == 0 {
            return StrainLimitReport {
                over_limit: 0,
                moved: 0,
                max_strain,
            };
        }
        let omega = self.config.strain_omega.clamp(0.0, 1.0);
        #[cfg(feature = "gpu")]
        let projected = self.project_on_gpu(limit, omega);
        #[cfg(not(feature = "gpu"))]
        let projected = {
            // A device was asked for but this build has no `gpu` feature: the CPU
            // reference runs, and the report says why.
            if self.config.gpu != GpuMode::Off && self.gpu_unavailable.is_none() {
                self.gpu_unavailable = Some(GpuUnavailable::FeatureNotEnabled);
            }
            false
        };
        if !projected {
            limit_strain(
                &mut self.engine,
                &self.pack,
                &self.incidence,
                &self.state,
                &mut self.soa,
                limit,
                omega,
            );
        }
        // The projection moved particles: the load and the strain report must describe
        // the projected shape, not the one the solver left.
        self.soa.scatter_positions(set);
        self.soa.gather(set);
        self.pack.pack(set, &self.soa);
        self.incidence.build(self.soa.len(), &self.pack);
        evaluate(&mut self.engine, &self.pack, &self.soa, &mut self.state);
        StrainLimitReport {
            over_limit,
            moved,
            max_strain,
        }
    }

    /// The same sweep on a device. `false` means "run the CPU reference instead":
    /// no policy, no usable adapter, too few edges, or a latched failure.
    #[cfg(feature = "gpu")]
    fn project_on_gpu(&mut self, limit: Real, omega: Real) -> bool {
        if self.config.gpu == GpuMode::Off || self.pack.len() < self.config.min_edges {
            return false;
        }
        if crate::dynamics::particle_pipeline::gpu_globally_disabled() {
            // Another world (or the environment) latched the process-wide switch.
            if self.gpu_unavailable.is_none() {
                self.gpu_unavailable = Some(GpuUnavailable::Disabled);
            }
            self.device = None;
            return false;
        }
        if self.device.is_none() && self.gpu_unavailable.is_none() {
            let config = GpuConfig {
                mode: self.config.gpu,
                ..GpuConfig::default()
            };
            match gpu::GpuProjector::new(&config) {
                Ok(device) => self.device = Some(device),
                // No adapter, a lost device, an `f32` device on an `f64` build: the
                // reason is latched so later steps do not probe again.
                Err(reason) => self.gpu_unavailable = Some(reason),
            }
        }
        let Some(device) = self.device.as_mut() else {
            return false;
        };
        let outcome = device.project(&mut self.soa, &self.pack, &self.incidence, limit, omega, 1);
        match outcome {
            Ok(()) => {
                self.stats.limit_on_gpu = true;
                true
            }
            Err(reason) => {
                self.gpu_unavailable = Some(reason);
                self.device = None;
                false
            }
        }
    }
    /// Takes the registry's forces back out of the particles, so the user's own
    /// `force` vector survives the step untouched.    ///
    /// If the set's composition changed while the step ran (a tear or a split moved
    /// particles between bodies), the write-back is skipped: subtracting a force from
    /// the wrong particle would be worse than leaving the registry's force on the
    /// particles for one step.
    pub fn finish(&mut self, set: &mut SoftBodySet) {
        if self.applied_snapshot.is_empty() {
            self.applied.resize(0);
            return;
        }
        let unchanged = {
            let mut expected = self.applied_snapshot.iter();
            let mut same = true;
            for (handle, sb) in set.iter() {
                match expected.next() {
                    Some((h, count)) if *h == handle && *count == sb.num_particles() as u32 => {}
                    _ => {
                        same = false;
                        break;
                    }
                }
            }
            same && expected.next().is_none()
        };
        if unchanged {
            scatter_forces(&self.applied, self.soa.len(), set, -1.0);
        }
        self.applied.resize(0);
        self.applied_snapshot.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dynamics::force_containers::{ForceKind, Persistence};
    use crate::dynamics::rigid_pipeline::ForceCancelMode;
    use crate::dynamics::{RigidBodySet, SoftBodyBuilder};
    use crate::geometry::ColliderSet;

    /// A five-particle chain along `x`, rest length 1, optionally stretched.
    fn chain(
        spacing: Real,
        pinned: bool,
    ) -> (SoftBodySet, SoftBodyHandle, RigidBodySet, ColliderSet) {
        let mut bodies = RigidBodySet::new();
        let mut colliders = ColliderSet::new();
        let mut set = SoftBodySet::new();
        let positions: Vec<Vector> = (0..5).map(|i| Vector::new(i as Real, 0.0, 0.0)).collect();
        let mut builder =
            SoftBodyBuilder::new(positions)
                .mass(1.0)
                .edges(vec![[0, 1], [1, 2], [2, 3], [3, 4]]);
        if pinned {
            builder = builder.pinned_particles([0u32, 1, 2, 3, 4]);
        }
        let handle = set.insert(builder, &mut bodies, &mut colliders);
        if spacing != 1.0 {
            let sb = set.get_mut(handle).unwrap();
            for (i, p) in sb.particles.iter_mut().enumerate() {
                p.position = Vector::new(i as Real * spacing, 0.0, 0.0);
            }
        }
        (set, handle, bodies, colliders)
    }

    fn forces_of(set: &SoftBodySet) -> Vec<Vector> {
        set.iter()
            .next()
            .unwrap()
            .1
            .particles()
            .iter()
            .map(|p| p.force)
            .collect()
    }

    #[test]
    fn the_default_configuration_does_nothing() {
        let (mut set, _h, _b, _c) = chain(2.0, false);
        let mut pipeline = SoftPipeline::new();
        assert!(!pipeline.config().enabled());
        let before: Vec<Vector> = set
            .iter()
            .next()
            .unwrap()
            .1
            .particles()
            .iter()
            .map(|p| p.position)
            .collect();
        pipeline.prepare(&mut set, 1.0 / 60.0);
        pipeline.finish(&mut set);
        let stats = pipeline.stats();
        assert_eq!(stats.bodies, 0);
        assert_eq!(stats.particles, 0);
        assert_eq!(stats.edges, 0);
        assert_eq!(stats.forced_particles, 0);
        let after: Vec<Vector> = set
            .iter()
            .next()
            .unwrap()
            .1
            .particles()
            .iter()
            .map(|p| p.position)
            .collect();
        assert_eq!(before, after);
        assert!(forces_of(&set).iter().all(|f| *f == Vector::ZERO));
    }

    #[test]
    fn registry_forces_are_applied_for_the_step_and_taken_back_out() {
        let (mut set, handle, _b, _c) = chain(1.0, false);
        let mut pipeline = SoftPipeline::new();
        pipeline.set_config(SoftPipelineConfig::push_pop());
        let particles = set.get(handle).unwrap().num_particles();
        pipeline.registry_mut(handle).add_body(
            ForceKind::Thrust,
            Persistence::Persistent,
            particles,
            Vector::new(0.0, 40.0, 0.0),
        );
        pipeline.prepare(&mut set, 1.0 / 60.0);
        // While the step runs, every particle carries the registry's force...
        for force in forces_of(&set) {
            assert!((force - Vector::new(0.0, 40.0, 0.0)).length() < 1.0e-9);
        }
        let stats = pipeline.stats();
        assert_eq!(stats.particles, particles);
        assert_eq!(stats.forced_particles, particles);
        assert_eq!(stats.edges, 4);
        // ...and afterwards the user's own force is what it was.
        pipeline.finish(&mut set);
        assert!(forces_of(&set).iter().all(|f| *f == Vector::ZERO));
        // The registry itself keeps the entry: that is what "persistent" means.
        assert_eq!(pipeline.registry(handle).unwrap().len(), 1);
    }

    #[test]
    fn the_registry_adds_to_the_users_own_force() {
        let (mut set, handle, _b, _c) = chain(1.0, false);
        let particles = set.get(handle).unwrap().num_particles();
        {
            let sb = set.get_mut(handle).unwrap();
            for p in sb.particles.iter_mut() {
                p.force = Vector::new(0.0, 0.0, 5.0);
            }
        }
        let mut pipeline = SoftPipeline::new();
        pipeline.set_config(SoftPipelineConfig::push_pop());
        pipeline.registry_mut(handle).add_body(
            ForceKind::Wind,
            Persistence::Persistent,
            particles,
            Vector::new(1.0, 0.0, 0.0),
        );
        pipeline.prepare(&mut set, 1.0 / 60.0);
        for force in forces_of(&set) {
            assert!((force - Vector::new(1.0, 0.0, 5.0)).length() < 1.0e-9);
        }
        pipeline.finish(&mut set);
        for force in forces_of(&set) {
            assert!((force - Vector::new(0.0, 0.0, 5.0)).length() < 1.0e-9);
        }
    }

    #[test]
    fn a_particle_the_material_holds_bleeds_its_thrust() {
        // Stretched along +x, thrust pushing further out: the material pulls back, so
        // the force is being held, not applied.
        let (mut set, handle, _b, _c) = chain(1.5, false);
        let particles = set.get(handle).unwrap().num_particles();
        let mut pipeline = SoftPipeline::new();
        pipeline
            .set_config(SoftPipelineConfig::push_pop().with_cancel(ForceCancelConfig::instant()));
        pipeline.registry_mut(handle).add_body(
            ForceKind::Thrust,
            Persistence::Persistent,
            particles,
            Vector::new(100.0, 0.0, 0.0),
        );
        for _ in 0..6 {
            pipeline.prepare(&mut set, 1.0 / 60.0);
            pipeline.finish(&mut set);
        }
        let stats = pipeline.stats();
        assert!(stats.cancel.cancelled.length() > 0.0);
        let left = pipeline
            .registry(handle)
            .unwrap()
            .entries(ForceKind::Thrust)[0]
            .force
            .x;
        assert!(left < 100.0, "the thrust was not cancelled: {left}");
    }

    #[test]
    fn cancellation_is_off_by_default() {
        let (mut set, handle, _b, _c) = chain(1.5, false);
        let particles = set.get(handle).unwrap().num_particles();
        let mut pipeline = SoftPipeline::new();
        pipeline.set_config(SoftPipelineConfig::push_pop());
        pipeline.registry_mut(handle).add_body(
            ForceKind::Thrust,
            Persistence::Persistent,
            particles,
            Vector::new(100.0, 0.0, 0.0),
        );
        for _ in 0..10 {
            pipeline.prepare(&mut set, 1.0 / 60.0);
            pipeline.finish(&mut set);
        }
        assert_eq!(pipeline.stats().cancel.entries, 0);
        assert_eq!(
            pipeline
                .registry(handle)
                .unwrap()
                .entries(ForceKind::Thrust)[0]
                .force
                .x,
            100.0
        );
    }

    #[test]
    fn a_free_particle_keeps_its_thrust() {
        // A single particle with no edge: nothing holds it, so nothing is cancelled.
        let mut bodies = RigidBodySet::new();
        let mut colliders = ColliderSet::new();
        let mut set = SoftBodySet::new();
        let handle = set.insert(
            SoftBodyBuilder::new(vec![Vector::new(0.0, 0.0, 0.0)]).mass(1.0),
            &mut bodies,
            &mut colliders,
        );
        let mut pipeline = SoftPipeline::new();
        pipeline.set_config(
            SoftPipelineConfig::push_pop().with_cancel(ForceCancelConfig::gradual(10.0)),
        );
        pipeline.registry_mut(handle).add_body(
            ForceKind::Thrust,
            Persistence::Persistent,
            1,
            Vector::new(50.0, 0.0, 0.0),
        );
        let sb = set.get_mut(handle).unwrap();
        for p in sb.particles.iter_mut() {
            p.velocity = Vector::new(2.0, 0.0, 0.0);
        }
        for _ in 0..10 {
            pipeline.prepare(&mut set, 1.0 / 60.0);
            pipeline.finish(&mut set);
        }
        assert_eq!(
            pipeline
                .registry(handle)
                .unwrap()
                .entries(ForceKind::Thrust)[0]
                .force
                .x,
            50.0
        );
    }

    #[test]
    fn the_strain_limiter_pulls_the_body_back() {
        let (mut set, _h, _b, _c) = chain(2.0, false);
        let mut pipeline = SoftPipeline::new();
        pipeline.set_config(SoftPipelineConfig::strain_limited(0.1));
        let before = pipeline_stats_positions(&set);
        let mut first_over_limit = 0;
        let mut max_strain = Real::MAX;
        // A Jacobi projection moves each particle by the average of what its edges ask
        // for, so a uniform chain converges from its ends inwards over several passes.
        for step in 0..40 {
            pipeline.prepare(&mut set, 1.0 / 60.0);
            pipeline.finish(&mut set);
            let stats = pipeline.stats();
            if step == 0 {
                first_over_limit = stats.limit.over_limit;
            }
            assert!(stats.strain.max_strain <= max_strain + 1.0e-6);
            max_strain = stats.strain.max_strain;
        }
        assert_eq!(first_over_limit, 4, "every edge was over the limit");
        assert!(max_strain < 0.9, "the strain barely moved: {max_strain}");
        let after = pipeline_stats_positions(&set);
        // The body shrank, and it did not fold: the chain is still ordered.
        assert!(after[4] - after[0] < before[4] - before[0]);
        assert!(after.windows(2).all(|w| w[1] > w[0]), "the chain folded");
    }
    fn pipeline_stats_positions(set: &SoftBodySet) -> Vec<Real> {
        set.iter()
            .next()
            .unwrap()
            .1
            .particles()
            .iter()
            .map(|p| p.position.x)
            .collect()
    }

    /// A `n × n` lattice, stretched by a deterministic wobble so the edges are not all
    /// strained the same way. `2 · n · (n - 1)` edges.
    fn grid(n: usize) -> (SoftBodySet, SoftBodyHandle, RigidBodySet, ColliderSet) {
        let mut bodies = RigidBodySet::new();
        let mut colliders = ColliderSet::new();
        let mut set = SoftBodySet::new();
        let mut positions = Vec::with_capacity(n * n);
        for y in 0..n {
            for x in 0..n {
                positions.push(Vector::new(x as Real * 1.3, y as Real * 1.3, 0.0));
            }
        }
        let mut edges = Vec::with_capacity(2 * n * (n - 1));
        for y in 0..n {
            for x in 0..n {
                let i = (y * n + x) as u32;
                if x + 1 < n {
                    edges.push([i, i + 1]);
                }
                if y + 1 < n {
                    edges.push([i, i + n as u32]);
                }
            }
        }
        let handle = set.insert(
            SoftBodyBuilder::new(positions).mass(1.0).edges(edges),
            &mut bodies,
            &mut colliders,
        );
        // The rest lengths are the straight-lattice ones; the wobble strains them.
        let sb = set.get_mut(handle).unwrap();
        for (i, p) in sb.particles.iter_mut().enumerate() {
            let (fx, fy) = ((i % n) as Real, (i / n) as Real);
            let wobble = 0.35 * (fx * 0.7 + fy * 1.3).sin();
            p.position = Vector::new(fx * 1.3 + wobble, fy * 1.3 - wobble, 0.0);
        }
        (set, handle, bodies, colliders)
    }

    fn positions_of(set: &SoftBodySet) -> Vec<Vector> {
        set.iter()
            .next()
            .unwrap()
            .1
            .particles()
            .iter()
            .map(|p| p.position)
            .collect()
    }

    #[test]
    fn the_grid_scene_is_what_the_gpu_tests_expect() {
        let (set, _h, _b, _c) = grid(8);
        assert_eq!(set.iter().next().unwrap().1.edges().len(), 2 * 8 * 7);
    }

    #[test]
    fn gpu_auto_without_a_device_falls_back_with_a_reason() {
        let (mut set, _h, _b, _c) = grid(8);
        let mut pipeline = SoftPipeline::new();
        pipeline.set_config(SoftPipelineConfig {
            strain_limit: Some(0.1),
            gpu: GpuMode::Auto,
            // Force the device path to be considered even on a tiny scene.
            min_edges: 0,
            ..SoftPipelineConfig::default()
        });
        let before = positions_of(&set);
        pipeline.prepare(&mut set, 1.0 / 60.0);
        let stats = pipeline.stats();
        assert!(stats.limit.over_limit > 0);
        // Either a device projected the shape, or the CPU reference did and the reason
        // is on record.
        if !stats.limit_on_gpu {
            assert!(stats.gpu_unavailable.is_some());
        }
        let after = positions_of(&set);
        assert!(after != before, "nothing was projected");
        assert!(after.iter().all(|p| p.is_finite()));
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn the_device_projection_matches_the_cpu_reference() {
        let (mut set_cpu, _h, _b, _c) = grid(40);
        let (mut set_gpu, _h2, _b2, _c2) = grid(40);
        let mut cpu = SoftPipeline::new();
        cpu.set_config(SoftPipelineConfig {
            strain_limit: Some(0.05),
            strain_omega: 1.0,
            min_edges: usize::MAX,
            ..SoftPipelineConfig::default()
        });
        let mut gpu = SoftPipeline::new();
        gpu.set_config(SoftPipelineConfig {
            strain_limit: Some(0.05),
            strain_omega: 1.0,
            gpu: GpuMode::Auto,
            min_edges: 0,
            ..SoftPipelineConfig::default()
        });
        for _ in 0..3 {
            cpu.prepare(&mut set_cpu, 1.0 / 60.0);
            gpu.prepare(&mut set_gpu, 1.0 / 60.0);
        }
        if !gpu.stats().limit_on_gpu {
            // No usable adapter here: the fallback is the CPU reference, so both
            // pipelines must agree exactly.
            assert_eq!(positions_of(&set_cpu), positions_of(&set_gpu));
            return;
        }
        let cpu_positions = positions_of(&set_cpu);
        let gpu_positions = positions_of(&set_gpu);
        assert_eq!(cpu_positions.len(), gpu_positions.len());
        let mut worst: Real = 0.0;
        for (a, b) in cpu_positions.iter().zip(gpu_positions.iter()) {
            worst = worst.max((a - b).length());
        }
        // Same structure, same order, `f32` rounding on the device: the two agree to
        // well below the lattice spacing (1.3).
        assert!(worst < 1.0e-3, "worst deviation {worst}");
        assert_eq!(gpu.stats().limit.over_limit, cpu.stats().limit.over_limit);
        assert!(gpu_positions.iter().all(|p| p.is_finite()));
    }
    #[test]
    fn the_serial_and_distributed_passes_agree() {
        let (mut set_a, handle_a, _b, _c) = chain(2.0, false);
        let (mut set_b, handle_b, _b2, _c2) = chain(2.0, false);
        let mut distributed = SoftPipeline::new();
        distributed.set_config(SoftPipelineConfig::strain_limited(0.2));
        let mut serial = SoftPipeline::new();
        serial.set_config(SoftPipelineConfig {
            push_pop: false,
            ..SoftPipelineConfig::strain_limited(0.2)
        });
        for (pipeline, set, handle) in [
            (&mut distributed, &mut set_a, handle_a),
            (&mut serial, &mut set_b, handle_b),
        ] {
            pipeline.registry_mut(handle).add_body(
                ForceKind::Thrust,
                Persistence::Persistent,
                set.get(handle).unwrap().num_particles(),
                Vector::new(0.0, 12.0, 0.0),
            );
            pipeline.prepare(set, 1.0 / 60.0);
            pipeline.finish(set);
        }
        let a = pipeline_stats_positions(&set_a);
        let b = pipeline_stats_positions(&set_b);
        assert_eq!(a, b);
        assert_eq!(
            distributed.stats().strain.max_strain,
            serial.stats().strain.max_strain
        );
        assert!(distributed.stats().push_pop);
        assert!(!serial.stats().push_pop);
        assert!(matches!(ForceCancelMode::default(), ForceCancelMode::Off));
    }
}
