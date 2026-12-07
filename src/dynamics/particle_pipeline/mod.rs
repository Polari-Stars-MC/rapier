//! Heterogeneous, SoA, SIMD, push/pop-parallel particle pipeline.
//!
//! This module is the modern replacement for the per-particle scalar loops that
//! used to drive particle clouds (fluids today). One step is always the same
//! sequence of stages; what changes is where they run:
//!
//! ```text
//!            +----------------- CPU backend ----------------+   +---- GPU backend -----+
//! SoA load ->| grid -> canonical pairs -> density -> force |-->| same stages on wgpu  |
//!            |  (parallel work items + explicit SIMD 4/8)  |   | (compute, SoA bufs)  |
//!            +----------------------------------------------+  +----------------------+
//!                                   |
//!                                   v
//!                     epilogue + integration (CPU, always)
//! ```
//!
//! * **SoA** -- [`soa::SoaParticles`] stores one array per attribute; the kernels
//!   process `LANES` particles (or neighbours) per register, the GPU uploads the
//!   same arrays as storage buffers.
//! * **SIMD** -- [`simd`] instantiates the SPH kernels for `Real` *and* for the
//!   4/8-wide lane type from one generic implementation, so the scalar reference
//!   and the vectorised path are the same code.
//! * **push/pop** (推栈/压栈) -- [`stack`] is the push/pop work structure: the
//!   gather pass pushes pair slots, the kernel pass pops canonical buckets; work
//!   items are claimed by threads (`rayon`) or by GPU workgroups.
//! * **streaming** (一维化流处理) -- [`grid`] flattens the cloud into cell-slot
//!   order and [`soa::SoaParticles::stream`] exposes it as one linear address
//!   space.
//! * **persistent forces** (持久力) -- [`force_fields::ForceFieldSet`] re-applies
//!   persistent fields (gravity, wind, vortex, drag) every step; transient ones
//!   drain at frame end.
//! * **heterogeneous GPU** (GPU 异构) -- [`config::GpuConfig`] decides once per
//!   pipeline between the wgpu backend and the CPU one, with `GpuMode::Off` /
//!   `RAPIER_GPU` as the permanent off switch and an automatic CPU fallback when
//!   no device exists.
//!
//! The public entry point is [`ParticlePipeline::step`]; [`FluidWorld`] uses it
//! internally so a fluid runs on this pipeline without any API change.
//!

pub mod config;
pub mod force_fields;
mod gpu_device;
pub mod grid;
pub mod index;
pub mod passes;
pub mod simd;
pub mod soa;
pub mod stack;

use core::fmt;
use core::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use crate::dynamics::gpu_host::GpuDevice;

use crate::alloc_prelude::*;
use crate::math::{Real, Vector};

pub use config::{
    BackendKind, DeviceClass, GPU_DISABLE_ENV, GpuBackend, GpuConfig, GpuInfo, GpuMode,
    GpuPrecision, GpuUnavailable, ParticleStats, PipelineLimits, StackMode, StepOptions,
    disable_gpu_globally, gpu_globally_disabled, parse_gpu_disable_env, vendor_name,
};
pub use force_fields::{ForceField, ForceFieldId, ForceFieldKind, ForceFieldSet, ForcePersistence};
pub use grid::{Grid, NeighborIndex};
pub use index::{CsrIndex, PairKey, ParticleId, StackSlot};
pub use passes::{PairList, PassStats};
pub use simd::{KernelCoefficients, SIMD_AVAILABLE, lane_width};
pub use soa::{LANES, SoaParticles, SoaScalar, SoaVec};
pub use stack::{LocalStack, WorkPartition, WorkQueue, WorkStack};

/// Where one step ran, with the identity of the device for the GPU path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParticleBackend {
    /// The CPU implementation; carries why the GPU is not in use, when relevant.
    Cpu(Option<GpuUnavailable>),
    /// The wgpu compute backend.
    Gpu(GpuInfo),
}

impl ParticleBackend {
    /// The backend kind, for statistics.
    pub fn kind(&self) -> BackendKind {
        match self {
            ParticleBackend::Cpu(reason) => {
                let _ = reason;
                #[cfg(feature = "parallel")]
                {
                    BackendKind::CpuParallel
                }
                #[cfg(not(feature = "parallel"))]
                {
                    BackendKind::CpuScalar
                }
            }
            ParticleBackend::Gpu(_) => BackendKind::Gpu,
        }
    }

    /// `true` when the step ran on a GPU.
    pub fn is_gpu(&self) -> bool {
        matches!(self, ParticleBackend::Gpu(_))
    }

    /// Why the step did not run on a GPU, `None` when it did (or when no reason was
    /// recorded).
    pub fn cpu_reason(&self) -> Option<&GpuUnavailable> {
        match self {
            ParticleBackend::Cpu(reason) => reason.as_ref(),
            ParticleBackend::Gpu(_) => None,
        }
    }

    /// The device identity, when the step ran on a GPU.
    pub fn gpu_info(&self) -> Option<&GpuInfo> {
        match self {
            ParticleBackend::Cpu(_) => None,
            ParticleBackend::Gpu(info) => Some(info),
        }
    }
}

impl fmt::Display for ParticleBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ParticleBackend::Cpu(None) => f.write_str("cpu"),
            ParticleBackend::Cpu(Some(reason)) => write!(f, "cpu ({reason})"),
            ParticleBackend::Gpu(info) => write!(f, "gpu: {info}"),
        }
    }
}

/// The tunables one step needs, independent of the public `FluidParams`.
#[derive(Clone, Copy, Debug)]
pub struct StepParams {
    /// Timestep (must be finite and positive).
    pub dt: Real,
    /// Uniform acceleration applied at integration time (world gravity).
    pub gravity: Vector,
}

impl Default for StepParams {
    fn default() -> Self {
        Self {
            dt: 1.0 / 60.0,
            gravity: Vector::ZERO,
        }
    }
}

/// A particle cloud under the heterogeneous pipeline.
///
/// Owns the persistent state that must survive across steps: the SoA buffers, the
/// persistent fields, the grid/pair scratch, the worker budget, and the GPU
/// device handle (when one is in use).
pub struct ParticlePipeline {
    /// Step options (stack mode, SIMD/parallel switches).
    pub options: StepOptions,
    /// GPU policy and adapter ranking.
    pub gpu: GpuConfig,
    /// Structural limits (cells, pairs, particles).
    pub limits: PipelineLimits,
    /// Persistent force fields.
    pub fields: ForceFieldSet,
    /// Worker threads the CPU paths may use (`0` = one per available core).
    pub threads: usize,
    /// Kernel normalisation of the current cloud (recomputed when parameters change).
    coefficients: KernelCoefficients,
    /// The SoA cloud (canonical + cell-ordered mirror).
    cloud: SoaParticles,
    /// Spatial grid.
    grid: Grid,
    /// Canonical pair list of the current step.
    pairs: PairList,
    /// Pair accumulators (slot space).
    output: passes::PairOutput,
    /// External acceleration from the persistent fields (canonical order).
    external: Vec<Vector>,
    /// Scratch: `inverse_permutation[canonical] = slot` of the last reorder.
    inverse_perm: Vec<u32>,
    /// Scratch: canonical positions (persistent fields evaluate in id order).
    scratch_pos: Vec<Vector>,
    /// Scratch: canonical velocities.
    scratch_vel: Vec<Vector>,
    /// Backend chosen for the current run, and why.
    backend: ParticleBackend,
    /// Latches "do not try the GPU again" after a device failure.
    gpu_failed: AtomicBool,
    /// The device, when the GPU backend is initialised.
    ///
    /// Shared (`Arc`) so a cloned pipeline reuses the same device instead of
    /// creating a second one; a per-pipeline `disable_gpu` then only detaches this
    /// handle. The implementation itself lives in a loadable library and is
    /// supplied by [`crate::dynamics::gpu_host`].
    gpu_device: Option<Arc<Mutex<Box<dyn GpuDevice>>>>,
    /// The host-side scratch the fluid pair stage packs into.
    gpu_scratch: gpu_device::FluidScratch,
    /// Persistent worker pool of the CPU parallel path.
    ///
    /// Created once (per thread count) and reused by every step: the OS threads are
    /// the expensive part, the work items are not.
    #[cfg(feature = "parallel")]
    pool: Option<Arc<rayon::ThreadPool>>,
    /// Thread count the current pool was built with.
    #[cfg(feature = "parallel")]
    pool_threads: usize,
    /// Statistics of the last step.
    stats: ParticleStats,
}

impl Clone for ParticlePipeline {
    fn clone(&self) -> Self {
        Self {
            options: self.options,
            gpu: self.gpu,
            limits: self.limits,
            fields: self.fields.clone(),
            threads: self.threads,
            coefficients: self.coefficients,
            cloud: self.cloud.clone(),
            grid: self.grid.clone(),
            pairs: self.pairs.clone(),
            output: self.output.clone(),
            external: self.external.clone(),
            inverse_perm: self.inverse_perm.clone(),
            scratch_pos: self.scratch_pos.clone(),
            scratch_vel: self.scratch_vel.clone(),
            backend: self.backend.clone(),
            gpu_failed: AtomicBool::new(self.gpu_failed.load(Ordering::Relaxed)),
            gpu_device: self.gpu_device.clone(),
            gpu_scratch: self.gpu_scratch.clone(),
            // A clone does not share the pool: it builds its own on first use, so a
            // clone with a different `threads` gets the right size.
            #[cfg(feature = "parallel")]
            pool: None,
            #[cfg(feature = "parallel")]
            pool_threads: self.pool_threads,
            stats: self.stats,
        }
    }
}

impl fmt::Debug for ParticlePipeline {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ParticlePipeline")
            .field("particles", &self.cloud.len())
            .field("pairs", &self.pairs.len())
            .field("cells", &self.grid.occupied_cells())
            .field("backend", &self.backend)
            .field("fields", &self.fields.len())
            .finish()
    }
}

/// The number of worker threads a pipeline uses when [`ParticlePipeline::threads`] is
/// left at its default: one per available core, and at least one.
fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

impl Default for ParticlePipeline {
    fn default() -> Self {
        Self::new()
    }
}

impl ParticlePipeline {
    /// A pipeline with default options that has not run yet.
    ///
    /// No GPU is probed here: the first [`Self::step`] (or [`Self::ensure_backend`])
    /// resolves the backend, so constructing a pipeline is free and never touches a
    /// driver.
    pub fn new() -> Self {
        Self {
            options: StepOptions::default(),
            gpu: GpuConfig::default(),
            limits: PipelineLimits::default(),
            fields: ForceFieldSet::new(),
            threads: default_threads(),
            coefficients: KernelCoefficients::default(),
            cloud: SoaParticles::new(),
            grid: Grid::new(),
            pairs: PairList::new(),
            output: passes::PairOutput::default(),
            external: Vec::new(),
            inverse_perm: Vec::new(),
            scratch_pos: Vec::new(),
            scratch_vel: Vec::new(),
            backend: ParticleBackend::Cpu(None),
            gpu_failed: AtomicBool::new(false),
            gpu_device: None,
            gpu_scratch: gpu_device::FluidScratch::default(),
            #[cfg(feature = "parallel")]
            pool: None,
            #[cfg(feature = "parallel")]
            pool_threads: 0,
            stats: ParticleStats::default(),
        }
    }

    /// Override the GPU policy.
    pub fn with_gpu_config(mut self, config: GpuConfig) -> Self {
        self.gpu = config;
        self
    }

    /// The backend that ran the last step.
    pub fn backend(&self) -> &ParticleBackend {
        &self.backend
    }

    /// The statistics of the last step.
    pub fn stats(&self) -> ParticleStats {
        self.stats
    }

    /// The SoA cloud of the last step (read-only).
    pub fn cloud(&self) -> &SoaParticles {
        &self.cloud
    }

    /// The canonical pair list of the last step.
    pub fn pairs(&self) -> &PairList {
        &self.pairs
    }

    /// The grid of the last step.
    pub fn grid(&self) -> &Grid {
        &self.grid
    }

    /// The kernel coefficients of the current parameters.
    pub fn coefficients(&self) -> &KernelCoefficients {
        &self.coefficients
    }

    /// Permanently stop using the GPU for this pipeline (releases the device).
    ///
    /// Equivalent to setting [`GpuConfig::mode`] to [`GpuMode::Off`]; unlike the
    /// process-wide [`disable_gpu_globally`], it only affects this pipeline.
    pub fn disable_gpu(&mut self) {
        self.gpu.mode = GpuMode::Off;
        self.release_gpu();
        self.backend = ParticleBackend::Cpu(Some(GpuUnavailable::Disabled));
    }

    fn release_gpu(&mut self) {
        self.gpu_device = None;
    }

    /// Resolve the backend for the current configuration and cloud size.
    ///
    /// This is where the CPU/GPU decision is taken, once:
    ///
    /// * the permanent switches ([`GpuMode::Off`], the process-wide latch,
    ///   [`GPU_DISABLE_ENV`], a previous device failure) short-circuit to the CPU
    ///   backend *before* any driver call;
    /// * otherwise the wgpu backend is initialised, and a rejection (no adapter,
    ///   device lost, unsupported platform) demotes the pipeline to the CPU for
    ///   the rest of the run rather than failing the simulation.
    pub fn ensure_backend(&mut self, particle_count: usize) {
        if !self.gpu.gpu_allowed() {
            self.release_gpu();
            self.backend = ParticleBackend::Cpu(Some(GpuUnavailable::Disabled));
            return;
        }
        if self.gpu_failed.load(Ordering::Relaxed) {
            self.release_gpu();
            self.backend = ParticleBackend::Cpu(Some(GpuUnavailable::DeviceLost(
                "a previous device error disabled the gpu for this pipeline".into(),
            )));
            return;
        }
        if particle_count < self.gpu.min_particles_for_gpu {
            // Keep an initialised device around: the cloud may grow.
            self.backend = ParticleBackend::Cpu(Some(GpuUnavailable::TooFewParticles));
            return;
        }

        // An open device is reused: probing again would create a second one for
        // every step.
        if let Some(existing) = self.gpu_device.as_ref() {
            match existing.lock() {
                Ok(device) => {
                    self.backend = ParticleBackend::Gpu(device.info().clone());
                }
                Err(_) => {
                    self.backend = ParticleBackend::Cpu(Some(GpuUnavailable::DeviceLost(
                        "the gpu device handle was poisoned".into(),
                    )));
                }
            }
            return;
        }

        match crate::dynamics::gpu_host::probe(&self.gpu) {
            Ok(device) => {
                self.backend = ParticleBackend::Gpu(device.info().clone());
                self.gpu_device = Some(Arc::new(Mutex::new(device)));
            }
            Err(reason) => {
                if matches!(reason, GpuUnavailable::DeviceLost(_)) {
                    self.gpu_failed.store(true, Ordering::Relaxed);
                    self.release_gpu();
                }
                self.backend = ParticleBackend::Cpu(Some(reason));
            }
        }
    }

    /// Run one step of the simulation on `particles`.
    ///
    /// `particles` is the user-facing array-of-structures representation; the
    /// pipeline copies it into SoA form, runs the stages on whichever backend the
    /// configuration selects, and writes positions/velocities back. Densities and
    /// pressures are exposed through [`Self::cloud`].
    pub fn step(
        &mut self,
        particles: &mut [crate::dynamics::fluid::FluidParticle],
        params: &crate::dynamics::fluid::FluidParams,
        step: StepParams,
    ) {
        let n = particles.len();
        self.stats = ParticleStats::default();
        if n == 0 {
            return;
        }
        if !step.dt.is_finite() || step.dt <= 0.0 {
            // Same timestep contract as the rigid pipeline: a non-positive or
            // non-finite dt must not integrate.
            return;
        }
        if self.limits.max_particles != 0 && n > self.limits.max_particles {
            log::warn!(
                "particle pipeline: {} particles exceeds the configured cap of {}; the step is skipped",
                n,
                self.limits.max_particles
            );
            return;
        }

        let trace = std::env::var_os("RAPIER_PIPELINE_TRACE").is_some();
        let t0 = std::time::Instant::now();

        self.coefficients = KernelCoefficients::new(
            params.smoothing_radius,
            params.gas_constant,
            params.rest_density,
            params.viscosity,
            params.surface_tension,
        );

        // ── 1. Load into SoA ───────────────────────────────────────────────
        // The SoA layout is the canonical representation for the whole step: the
        // AoS slice is only read here and written back in stage 5.
        self.cloud.resize(n);
        for (i, p) in particles.iter().enumerate() {
            self.cloud.pos.set(i, p.pos);
            self.cloud.vel.set(i, p.vel);
            self.cloud.mass.as_mut_slice()[i] = p.mass;
        }

        // ── 2. Persistent fields ───────────────────────────────────────────
        // Evaluated on the CPU (O(n), no pair work) whatever the backend: the
        // field set is user configuration and lives in one place. Evaluation runs
        // in canonical id order, so the field sum is backend-independent.
        self.scratch_pos.clear();
        self.scratch_pos
            .extend((0..n).map(|i| self.cloud.pos.get(i)));
        self.scratch_vel.clear();
        self.scratch_vel
            .extend((0..n).map(|i| self.cloud.vel.get(i)));
        self.external.clear();
        self.external.resize(n, Vector::ZERO);
        if !self.fields.is_empty() {
            let (external, fields, positions, velocities) = (
                &mut self.external,
                &self.fields,
                &self.scratch_pos,
                &self.scratch_vel,
            );
            fields.accumulate(positions, velocities, external);
        }

        self.ensure_backend(n);

        // ── 3. Spatial binning (CPU, always) ────────────────────────────────
        // Hashing the cloud into cells is O(n) and wants dynamic allocation, so it
        // stays on the CPU for both backends: the GPU then receives a flat,
        // cell-ordered SoA plus a slot-range table, and the two backends see
        // exactly the same input.
        let t1 = std::time::Instant::now();
        self.prepare_grid();
        let t2 = std::time::Instant::now();

        // ── 4. The pair stage, on the selected backend ──────────────────────
        let mut gpu_ran = false;
        {
            let use_gpu = matches!(self.backend, ParticleBackend::Gpu(_));
            if use_gpu {
                // The handle is cloned out of the field first: packing the step
                // needs the pipeline mutably.
                let handle = self.gpu_device.clone();
                if let Some(device) = handle.as_ref() {
                    let result = match device.lock() {
                        Ok(mut guard) => gpu_device::run_step(
                            guard.as_mut(),
                            &mut self.gpu_scratch,
                            &mut self.cloud,
                            &self.grid,
                            &self.coefficients,
                            &self.limits,
                        ),
                        Err(_) => Err(GpuUnavailable::DeviceLost(
                            "the gpu device handle was poisoned".into(),
                        )),
                    };
                    match result {
                        Ok(output) => {
                            // `neighbors` is the number of pairs each particle saw
                            // (the same quantity the CPU CSR count reports), so the
                            // two backends agree on this statistic.
                            self.stats.pairs = output
                                .neighbors
                                .iter()
                                .take(self.cloud.len())
                                .map(|count| *count as usize)
                                .sum();
                            self.stats.cells = self.grid.occupied_cells();
                            self.output = output;
                            gpu_ran = true;
                        }
                        Err(reason) => {
                            // A device error must not kill the simulation: demote
                            // and finish this step on the CPU.
                            log::warn!(
                                "particle pipeline: gpu step failed ({reason}); falling back to the cpu"
                            );
                            // A budget refusal is not a device fault: keep the
                            // backend, only this step is too big for it.
                            if !matches!(reason, GpuUnavailable::BudgetExceeded(_)) {
                                self.gpu_failed.store(true, Ordering::Relaxed);
                                self.release_gpu();
                                self.backend = ParticleBackend::Cpu(Some(reason));
                            }
                        }
                    }
                }
            }
        }
        if !gpu_ran {
            self.run_cpu_passes();
        }
        let t3 = std::time::Instant::now();

        // ── 4. Epilogue + integration (always CPU: it ends in AoS write-back) ─
        self.apply_epilogue(&step);

        let t4 = std::time::Instant::now();
        // ── 5. Write back and contain ──────────────────────────────────────
        let permutation = self.cloud.permutation().to_vec();
        if self.inverse_perm.len() != n {
            self.inverse_perm.clear();
            self.inverse_perm.resize(n, 0);
        }
        for (slot, &canonical) in permutation.iter().enumerate() {
            if let Some(entry) = self.inverse_perm.get_mut(canonical as usize) {
                *entry = slot as u32;
            }
        }
        for (i, p) in particles.iter_mut().enumerate() {
            let slot = self.inverse_perm[i] as usize;
            p.pos = self.cloud.pos.get(slot);
            p.vel = self.cloud.vel.get(slot);
            p.density = self.cloud.density.as_slice()[slot];
            p.pressure = self.cloud.pressure.as_slice()[slot];
            if !self.options.skip_containment {
                // Containment, mirroring the rigid pipeline's quarantine: a
                // non-finite particle state must not persist. With the NaN-safe
                // `!(d² < h²)` pair test, a poisoned particle only degrades itself.
                if !p.vel.is_finite() {
                    p.vel = Vector::ZERO;
                }
                if !p.pos.is_finite() {
                    p.pos = Vector::ZERO;
                }
            }
        }
        // The canonical buffers hold the integrated state; drop the stale mirror.
        self.cloud.reorder(&(0..n as u32).collect::<Vec<_>>());

        self.stats.particles = n;
        self.stats.backend = self.backend.kind();
        self.fields.end_frame();
        if trace {
            let end = std::time::Instant::now();
            let ms = |a: std::time::Instant, b: std::time::Instant| (b - a).as_secs_f64() * 1.0e3;
            log::debug!(
                target: "rapier::pipeline",
                "step n={} [{}] load={:.3} grid={:.3} pairs={:.3} epilogue={:.3} writeback={:.3} total={:.3} (ms)",
                n,
                self.backend,
                ms(t0, t1),
                ms(t1, t2),
                ms(t2, t3),
                ms(t3, t4),
                ms(t4, end),
                ms(t0, end),
            );
        }
    }

    /// Build the grid and reorder the cloud into cell-slot space (CPU, both
    /// backends).
    ///
    /// After this, slot `s` of every SoA array is the particle whose cell range
    /// contains `s`, so a cell's `(start, end)` indexes the arrays directly — which
    /// is what the GPU gather loop relies on.
    fn prepare_grid(&mut self) {
        let positions: Vec<Vector> = (0..self.cloud.len())
            .map(|i| self.cloud.pos.get(i))
            .collect();
        let h = self.coefficients.h;
        self.grid.build(&positions, h, &self.limits);
        let mut order = Vec::new();
        self.grid.scatter(&mut order);
        self.cloud.reorder(&order);
    }

    /// The worker pool of the CPU parallel path, built on first use.
    ///
    /// Returns `None` when the pool cannot be built (the OS refused the threads), in
    /// which case the caller runs the serial paths instead of failing the step.
    #[cfg(feature = "parallel")]
    fn worker_pool(&mut self, threads: usize) -> Option<Arc<rayon::ThreadPool>> {
        if let Some(pool) = self.pool.as_ref() {
            if self.pool_threads == threads {
                return Some(pool.clone());
            }
        }
        match rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| alloc::format!("rapier-particle-{i}"))
            .build()
        {
            Ok(pool) => {
                let pool = Arc::new(pool);
                self.pool = Some(pool.clone());
                self.pool_threads = threads;
                Some(pool)
            }
            Err(error) => {
                log::warn!(
                    "particle pipeline: could not start {threads} worker threads ({error}); \
                     running the cpu pair stage serially"
                );
                None
            }
        }
    }

    /// The CPU pair stage: canonical neighbour lists, density, force.
    ///
    /// Everything is expressed as pushes (gather) and pops (kernel) on the
    /// per-particle buckets of [`passes`], which is what makes the stage
    /// parallelisable without shared accumulators. With the `parallel` feature and
    /// [`StepOptions::cpu_parallel`] enabled, the three passes distribute their
    /// particles over a [`WorkQueue`](stack::WorkQueue) claimed by scoped worker
    /// threads; the accumulation order inside a bucket does not change, so the
    /// result is bit-identical to the serial loop.
    fn run_cpu_passes(&mut self) {
        let mut pass_stats = PassStats::default();
        let mut threads_used = 1;

        #[cfg(feature = "parallel")]
        if self.options.cpu_parallel {
            let threads = if self.threads == 0 {
                default_threads()
            } else {
                self.threads
            };
            if let Some(pool) = self.worker_pool(threads) {
                let (pairs, used) = passes::build_pairs_parallel(
                    &self.cloud,
                    &self.grid,
                    self.coefficients.h2,
                    &pool,
                );
                self.pairs = pairs;
                threads_used = threads_used.max(used);
                threads_used = threads_used.max(passes::density_pass_parallel(
                    &mut self.cloud,
                    &self.pairs,
                    &self.coefficients,
                    &pool,
                    &mut pass_stats,
                ));
                threads_used = threads_used.max(passes::force_pass_parallel(
                    &self.cloud,
                    &self.pairs,
                    &self.coefficients,
                    &mut self.output,
                    &pool,
                    &mut pass_stats,
                ));
            } else {
                self.run_cpu_passes_serial(&mut pass_stats);
            }
        } else {
            self.run_cpu_passes_serial(&mut pass_stats);
        }

        #[cfg(not(feature = "parallel"))]
        self.run_cpu_passes_serial(&mut pass_stats);

        if pass_stats.work_items == 0 {
            pass_stats.work_items = self.cloud.len();
        }
        self.stats.pairs = pass_stats.pairs;
        self.stats.stack_pushes = pass_stats.pushes;
        self.stats.stack_pops = pass_stats.pops;
        self.stats.cells = self.grid.occupied_cells();
        self.stats.work_items = pass_stats.work_items;
        self.stats.lanes = threads_used.max(1);
        self.stats.kernel_invocations = pass_stats.pairs;
    }

    /// The single-threaded pair stage (also the reference implementation the
    /// parallel and vectorised paths are tested against).
    fn run_cpu_passes_serial(&mut self, pass_stats: &mut PassStats) {
        self.pairs = passes::build_pairs(&self.cloud, &self.grid, self.coefficients.h2);
        passes::density_pass(&mut self.cloud, &self.pairs, &self.coefficients, pass_stats);
        passes::force_pass(
            &self.cloud,
            &self.pairs,
            &self.coefficients,
            &mut self.output,
            self.options.cpu_simd,
            pass_stats,
        );
    }

    /// Turn the pair accumulators into accelerations and integrate.
    fn apply_epilogue(&mut self, step: &StepParams) {
        let coefficients = self.coefficients;
        let n = self.cloud.len();
        let mu = coefficients.viscosity;
        let surface_tension = coefficients.surface_tension;
        let n_external = self.external.len();

        // Pair forces → acceleration, still in slot space.
        for slot in 0..n {
            let pi = self.cloud.pos.get(slot);
            let neighbors = self.output.neighbors[slot];
            let mut accel = Vector::ZERO;
            let pressure = Vector::new(
                self.output.pressure_x[slot],
                self.output.pressure_y[slot],
                self.output.pressure_z[slot],
            );
            let viscosity = Vector::new(
                self.output.viscosity_x[slot],
                self.output.viscosity_y[slot],
                self.output.viscosity_z[slot],
            );
            // `a = -pressure + μ·viscosity`, matching the legacy expression.
            accel += -pressure;
            accel += viscosity * mu;
            if surface_tension > 0.0 && neighbors > 0.0 {
                let centroid = Vector::new(
                    self.output.centroid_x[slot],
                    self.output.centroid_y[slot],
                    self.output.centroid_z[slot],
                ) / neighbors;
                accel += (centroid - pi) * surface_tension;
            }
            if n_external == n {
                // The persistent fields were evaluated in canonical order.
                let canonical = self.cloud.permutation()[slot] as usize;
                accel += self.external[canonical];
            }
            self.cloud.accel.set(slot, accel);
        }

        // Integration: `v += (a + g) dt; p += v dt`, SIMD lane groups or scalar.
        if self.options.cpu_simd && SIMD_AVAILABLE {
            simd::integrate_soa_simd(&mut self.cloud, step.gravity, step.dt);
        } else {
            simd::integrate_soa_scalar(&mut self.cloud, step.gravity, step.dt);
        }
    }
}
