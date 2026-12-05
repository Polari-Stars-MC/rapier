//! Configuration of the particle pipeline: GPU policy, kernel preferences, limits.
//!
//! # The GPU contract
//!
//! The pipeline is **heterogeneous by construction**: the same algorithmic stages
//! exist twice — a CPU implementation (scalar + explicit SIMD + thread-parallel
//! work queue) and a GPU implementation (wgpu compute shaders over the same SoA
//! buffers). [`GpuConfig`] decides, once per pipeline construction, which one a
//! given run uses:
//!
//! * [`GpuMode::Off`] — the GPU is **never** touched. No wgpu instance is
//!   created, no driver is loaded. This is the "permanently disable GPU
//!   compute" switch, and it is honoured before *any* probing, so a machine with
//!   a broken driver can always run the CPU path.
//! * [`GpuMode::Auto`] (default) — the first usable adapter is used; if there is
//!   none (no GPU, unsupported driver, headless CI, wasm without WebGPU, …) the
//!   pipeline transparently runs the CPU implementation. A GPU that fails
//!   *after* initialisation (device lost, shader validation error, OOM) demotes
//!   the pipeline to the CPU path for the rest of the run instead of failing the
//!   simulation.
//!
//! # Every market GPU
//!
//! The GPU backend is [wgpu], i.e. the WebGPU implementation, which speaks
//!
//! | vendor | Windows | Linux | macOS | Android |
//! |---|---|---|---|---|
//! | NVIDIA (GeForce/Quadro/Tesla) | Vulkan, DX12 | Vulkan | — | Vulkan |
//! | AMD (Radeon/RDNA/CDNA) | Vulkan, DX12 | Vulkan | — | Vulkan |
//! | Intel (Arc/Iris/UHD) | Vulkan, DX12 | Vulkan | — | Vulkan |
//! | Apple (M-series, Intel iGPU) | — | — | Metal | — |
//! | Qualcomm/ARM Mali/Imagination | — | — | — | Vulkan |
//! | Microsoft "Basic Render Driver" (WARP) | DX12 | — | — | — |
//! | any OpenGL 4.3+/ES 3.1 device (legacy fallback) | GL | GL | GL | GL |
//!
//! so any GPU that exposes a Vulkan, DX12, Metal or GL 4.3 driver is usable.
//! Adapters are ranked ([`GpuConfig::prefer_discrete`], [`GpuConfig::allow_cpu_adapters`],
//! [`GpuConfig::backend_order`]): discrete > integrated > virtual > software.
//!
//! [wgpu]: https://wgpu.rs

use crate::alloc_prelude::String;
use core::fmt;

/// Environment variable that permanently disables GPU compute without a code change.
///
/// Any value but `0` / `false` / `off` / `no` (case-insensitive) disables it. The
/// variable is read when a pipeline is constructed — i.e. when a [`FluidWorld`]
/// steps for the first time — and re-read by [`GpuConfig::from_env`] on demand.
/// Tests can override the process-wide switch with [`GpuConfig::set_globally_forced_off`].
///
/// [`FluidWorld`]: crate::dynamics::fluid::FluidWorld
pub const GPU_DISABLE_ENV: &str = "RAPIER_GPU";

/// Process-wide, permanently latched "no GPU compute" switch.
///
/// It is *latching on purpose*: once enabled there is no API to re-enable GPU
/// compute in the same process, which is what "permanently disable GPU compute" has to mean for
/// a long-running simulation or a shipped game (a stray `set_gpu_config` cannot
/// resurrect the GPU path).
static GPU_FORCED_OFF: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// Whether GPU compute has been globally disabled in this process.
#[inline]
pub fn gpu_globally_disabled() -> bool {
    GPU_FORCED_OFF.load(core::sync::atomic::Ordering::Relaxed)
}

/// Permanently disable GPU compute for the rest of the process.
///
/// Idempotent; there is deliberately **no** counterpart to re-enable it. Pipelines
/// that already own a device release it on their next step (they re-check the
/// switch every step), and pipelines created afterwards never probe the GPU.
pub fn disable_gpu_globally() {
    GPU_FORCED_OFF.store(true, core::sync::atomic::Ordering::Relaxed);
}

/// Parse a value of [`GPU_DISABLE_ENV`] into "should GPU compute be disabled".
///
/// `None` (unset) and the values `0`, `false`, `off`, `no`, `cpu` (any case) mean
/// "GPU allowed"; every other value means "disabled".
pub fn parse_gpu_disable_env(value: Option<&str>) -> bool {
    match value {
        None => false,
        Some(v) => {
            let v = v.trim();
            !(v.is_empty()
                || v.eq_ignore_ascii_case("0")
                || v.eq_ignore_ascii_case("false")
                || v.eq_ignore_ascii_case("off")
                || v.eq_ignore_ascii_case("no")
                || v.eq_ignore_ascii_case("cpu"))
        }
    }
}

/// GPU usage policy of one particle pipeline.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GpuMode {
    /// Use a GPU when one is usable, otherwise run on the CPU (default).
    #[default]
    Auto,
    /// Never touch a GPU: no driver load, no probing, no fallback retry.
    ///
    /// This is stronger than "prefer CPU": it also forbids the runtime probe, so
    /// it is safe on machines where enumerating adapters crashes or is slow
    /// (remote sessions, some VM/VDI drivers).
    Off,
}

impl GpuMode {
    /// `true` when the pipeline may attempt GPU execution.
    #[inline]
    pub fn allows_gpu(self) -> bool {
        matches!(self, GpuMode::Auto)
    }
}

/// Preferred graphics backend ordering, used to rank adapters when several are
/// available for the same physical device.
///
/// All markets' GPUs are reached through one of these; the field only decides the
/// *preference* when the same card is exposed by two APIs (e.g. NVIDIA on both
/// Vulkan and DX12 — Vulkan is preferred by default because it is portable to
/// Linux/Android and has lower dispatch overhead in wgpu).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BackendPreference {
    /// Vulkan → Metal → DX12 → GL (default).
    #[default]
    Portable,
    /// DX12 → Vulkan → Metal → GL (Windows-native).
    Direct3d12,
    /// Metal → Vulkan → DX12 → GL (Apple-native).
    Metal,
    /// GL → Vulkan → DX12 → Metal (oldest drivers).
    OpenGl,
}

impl BackendPreference {
    /// The backend list this preference implies, best first.
    pub fn order(self) -> &'static [GpuBackend] {
        match self {
            BackendPreference::Portable => &[
                GpuBackend::Vulkan,
                GpuBackend::Metal,
                GpuBackend::Dx12,
                GpuBackend::Gl,
            ],
            BackendPreference::Direct3d12 => &[
                GpuBackend::Dx12,
                GpuBackend::Vulkan,
                GpuBackend::Metal,
                GpuBackend::Gl,
            ],
            BackendPreference::Metal => &[
                GpuBackend::Metal,
                GpuBackend::Vulkan,
                GpuBackend::Dx12,
                GpuBackend::Gl,
            ],
            BackendPreference::OpenGl => &[
                GpuBackend::Gl,
                GpuBackend::Vulkan,
                GpuBackend::Dx12,
                GpuBackend::Metal,
            ],
        }
    }
}

/// A graphics API the GPU backend can run on (a wgpu backend).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GpuBackend {
    /// Vulkan: NVIDIA, AMD, Intel, Qualcomm, ARM, Imagination (Windows/Linux/Android).
    Vulkan,
    /// Direct3D 12: NVIDIA, AMD, Intel, Microsoft WARP (Windows).
    Dx12,
    /// Metal: Apple silicon and Intel/AMD GPUs on macOS (Apple platforms).
    Metal,
    /// OpenGL ES 3.1 / GL 4.3: last-resort fallback on every desktop OS.
    Gl,
}

impl GpuBackend {
    /// Human-readable name.
    pub fn name(self) -> &'static str {
        match self {
            GpuBackend::Vulkan => "Vulkan",
            GpuBackend::Dx12 => "DX12",
            GpuBackend::Metal => "Metal",
            GpuBackend::Gl => "OpenGL",
        }
    }
}

impl fmt::Display for GpuBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// What kind of device an adapter is (mirrors wgpu's `DeviceType`, kept as our own
/// enum so the CPU build of this module has no wgpu dependency).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DeviceClass {
    /// Discrete GPU with its own VRAM (GeForce, Radeon, Arc, ...).
    Discrete,
    /// Integrated GPU sharing system memory (Intel UHD/Iris, AMD APU, Apple M-series).
    Integrated,
    /// A GPU exposed by a virtualisation / remote-desktop layer.
    Virtual,
    /// A CPU implementation of the graphics API (WARP, lavapipe, SwiftShader).
    Software,
    /// The API did not report a class.
    #[default]
    Unknown,
}

impl DeviceClass {
    /// Ranking bonus: lower is better.
    pub(crate) fn rank(self) -> u32 {
        match self {
            DeviceClass::Discrete => 0,
            DeviceClass::Integrated => 1,
            DeviceClass::Virtual => 2,
            DeviceClass::Unknown => 3,
            DeviceClass::Software => 4,
        }
    }

    /// Human-readable name.
    pub fn name(self) -> &'static str {
        match self {
            DeviceClass::Discrete => "discrete gpu",
            DeviceClass::Integrated => "integrated gpu",
            DeviceClass::Virtual => "virtual gpu",
            DeviceClass::Software => "software (cpu) adapter",
            DeviceClass::Unknown => "unknown adapter",
        }
    }
}

/// Numeric precision a GPU path can run in.
///
/// The final-pass constants, the SoA buffers and the CPU kernels use the build's
/// [`Real`]; the device is free to run in `f32` (WebGPU has no `f64`). When that
/// would be lossy (`f64` build) the CPU f64 path is preferred unless the user
/// explicitly accepts the precision drop ([`GpuConfig::allow_f32_on_f64`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuPrecision {
    /// 32-bit floats (every WebGPU device).
    F32,
    /// 64-bit floats — only reachable through a native backend extension; no
    /// stock WebGPU device advertises it, so this is currently reserved.
    F64,
}

/// How the GPU backend accumulates pair contributions when float atomics are
/// unavailable (e.g. older Intel iGPUs).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PairAccumulation {
    /// Build the pair list on the device (deterministic atomic counter) and run a
    /// second pass that reads pairs; no float atomics are needed at all.
    #[default]
    PairList,
    /// Let the device reject itself if `SHADER_FLOAT32_ATOMIC` is missing instead
    /// of falling back to the pair-list layout.
    RequireFloatAtomics,
}

/// Settings of one particle pipeline's GPU status probe.
#[derive(Clone, Copy, Debug)]
pub struct GpuConfig {
    /// GPU usage policy (see [`GpuMode`]).
    pub mode: GpuMode,
    /// Preferred backend ordering.
    pub backend: BackendPreference,
    /// Prefer a discrete GPU over an integrated one when both are present.
    pub prefer_discrete: bool,
    /// Allow software rasterisers (WARP, lavapipe, SwiftShader) as a *last*
    /// resort. They usually lose to the CPU SIMD path; `false` (default) keeps
    /// them out of the candidate list.
    pub allow_software_adapters: bool,
    /// Never select an adapter of class [`DeviceClass::Virtual`] (VDI, remote
    /// desktop). Some of those drivers hang on compute dispatch.
    pub reject_virtual_adapters: bool,
    /// On an `f64` build, accept an `f32` GPU instead of the f64 CPU path.
    pub allow_f32_on_f64: bool,
    /// Below this many particles, run on the CPU even when a GPU is available:
    /// a dispatch plus read-back costs ~0.1 ms, which dominates tiny clouds.
    pub min_particles_for_gpu: usize,
    /// Hard cap on particles handled by one pipeline (any backend). `0` = no cap.
    /// Guards against a stray `add_particle` loop exhausting 32-bit pair indices.
    pub max_particles: usize,
    /// Pair accumulation strategy on the GPU.
    pub pair_accumulation: PairAccumulation,
}

impl Default for GpuConfig {
    fn default() -> Self {
        Self {
            mode: GpuMode::Auto,
            backend: BackendPreference::Portable,
            prefer_discrete: true,
            allow_software_adapters: false,
            reject_virtual_adapters: true,
            allow_f32_on_f64: false,
            min_particles_for_gpu: 512,
            max_particles: 4 * 1024 * 1024,
            pair_accumulation: PairAccumulation::PairList,
        }
    }
}

impl GpuConfig {
    /// A configuration that never touches a GPU.
    pub fn cpu_only() -> Self {
        Self {
            mode: GpuMode::Off,
            ..Self::default()
        }
    }

    /// Reads the disable switch from the environment ([`GPU_DISABLE_ENV`]) and
    /// latches it process-wide, then returns a config that honours it.
    ///
    /// Useful for tests and for applications that want the same rules as a
    /// default-constructed pipeline: setting `RAPIER_GPU=0` before launching
    /// keeps every pipeline of the process on the CPU.
    pub fn from_env() -> Self {
        let mut config = Self::default();
        if parse_gpu_disable_env(std::env::var(GPU_DISABLE_ENV).ok().as_deref()) {
            disable_gpu_globally();
        }
        if gpu_globally_disabled() {
            config.mode = GpuMode::Off;
        }
        config
    }

    /// Latch the process-wide switch on or off. Returns the previous value.
    ///
    /// Tests use this to exercise both paths in one process; production code
    /// should call [`disable_gpu_globally`] (one-way) or set [`GpuConfig::mode`].
    #[doc(hidden)]
    pub fn set_globally_forced_off(off: bool) -> bool {
        GPU_FORCED_OFF.swap(off, core::sync::atomic::Ordering::Relaxed)
    }

    /// Whether the GPU may be probed at all under this configuration.
    #[inline]
    pub fn gpu_allowed(&self) -> bool {
        self.mode.allows_gpu() && !gpu_globally_disabled()
    }

    /// Whether an adapter of `class` may be used.
    ///
    /// Software rasterisers (WARP, lavapipe, SwiftShader) are opt-in because they
    /// usually lose to the CPU SIMD path; virtual GPUs are opt-out because some
    /// remote-desktop drivers hang on compute dispatch.
    #[inline]
    pub fn adapter_allowed(&self, class: DeviceClass) -> bool {
        match class {
            DeviceClass::Software => self.allow_software_adapters,
            DeviceClass::Virtual => !self.reject_virtual_adapters,
            DeviceClass::Discrete | DeviceClass::Integrated | DeviceClass::Unknown => true,
        }
    }
}

/// How the pair list is traversed by the force kernel.
///
/// Both modes produce *bit-identical* results (each pair contributes to both of
/// its particles exactly once, in a fixed order); they differ only in which
/// thread does the work.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StackMode {
    /// One stack per particle: the gather pass pushes the cell slot of each of
    /// the 27 neighbourhood cells (in reverse, so a pop yields ascending cell
    /// order) and the force pass pops them one after the other. This is the
    /// cache-friendly formulation for moderately dense scenes (a stack slot is
    /// one `u32` cell id) but re-reads the per-cell particle list once per
    /// particle.
    PerParticle,
    /// One parallel stack per *cell*: the histogram pass pushes every particle
    /// into its cell slot (an atomic pop/get on a shared cursor) and the force
    /// pass pops the particles of a cell to emit its pairs. Each particle is
    /// visited once instead of 27 times, which wins on large scenes.
    #[default]
    PerCell,
}

/// Which implementation of the kernels a single step used.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BackendKind {
    /// Scalar CPU code, one thread.
    #[default]
    CpuScalar,
    /// Explicitly vectorised CPU code (4- or 8-wide lanes).
    CpuSimd,
    /// CPU code parallelised over the pipeline's worker threads.
    CpuParallel,
    /// wgpu compute on a GPU adapter.
    Gpu,
}

impl BackendKind {
    /// `true` when the step ran on a GPU.
    pub fn is_gpu(self) -> bool {
        matches!(self, BackendKind::Gpu)
    }
}

impl fmt::Display for BackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            BackendKind::CpuScalar => "cpu-scalar",
            BackendKind::CpuSimd => "cpu-simd",
            BackendKind::CpuParallel => "cpu-parallel",
            BackendKind::Gpu => "gpu",
        })
    }
}

/// Why a pipeline is not running on a GPU.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GpuUnavailable {
    /// [`GpuMode::Off`] or the process-wide switch / [`GPU_DISABLE_ENV`].
    Disabled,
    /// The build has no `gpu` feature: no GPU code was linked in.
    FeatureNotEnabled,
    /// No adapter matched the configuration.
    NoAdapter,
    /// The target platform cannot host a compute device (wasm, no_std, spirv).
    UnsupportedPlatform,
    /// The `f64` build refused an `f32` device (see [`GpuConfig::allow_f32_on_f64`]).
    PrecisionMismatch,
    /// Adapter/device initialisation failed.
    InitFailed(String),
    /// The device was lost or a submission failed after initialisation.
    DeviceLost(String),
    /// The particle count is below [`GpuConfig::min_particles_for_gpu`].
    TooFewParticles,
    /// The step would need more GPU working memory than the configured budget
    /// ([`PipelineLimits::max_pairs`]; the neighbour buckets of a very dense cloud
    /// can exceed it) — the step runs on the CPU instead.
    BudgetExceeded(String),
}

impl fmt::Display for GpuUnavailable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GpuUnavailable::Disabled => f.write_str("gpu compute disabled by configuration"),
            GpuUnavailable::FeatureNotEnabled => {
                f.write_str("the `gpu` cargo feature is not enabled for this build")
            }
            GpuUnavailable::NoAdapter => f.write_str("no usable gpu adapter"),
            GpuUnavailable::UnsupportedPlatform => {
                f.write_str("this platform cannot host a gpu compute device")
            }
            GpuUnavailable::PrecisionMismatch => {
                f.write_str("f64 build refuses an f32-only gpu (set `allow_f32_on_f64`)")
            }
            GpuUnavailable::InitFailed(reason) => write!(f, "gpu initialisation failed: {reason}"),
            GpuUnavailable::DeviceLost(reason) => write!(f, "gpu device lost: {reason}"),
            GpuUnavailable::TooFewParticles => {
                f.write_str("particle count below `min_particles_for_gpu`")
            }
            GpuUnavailable::BudgetExceeded(reason) => {
                write!(f, "gpu working set exceeds the budget: {reason}")
            }
        }
    }
}

/// Identity of the GPU a pipeline ended up on (or of the CPU fallback).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuInfo {
    /// Adapter name as reported by the driver (`"NVIDIA GeForce GTX 1060"`, ...).
    pub name: String,
    /// Backend the device runs on.
    pub backend: GpuBackend,
    /// Adapter class.
    pub class: DeviceClass,
    /// PCI/USB vendor id (`0x10DE` = NVIDIA, `0x1002` = AMD, `0x8086` = Intel,
    /// `0x106B` = Apple).
    pub vendor: u32,
    /// Vendor id as a short string, for logs and UI.
    pub vendor_name: &'static str,
    /// Driver description (version / driver info as reported).
    pub driver: String,
    /// Precision the kernels actually run in.
    pub precision: GpuPrecision,
    /// Compute workgroup size the kernels were compiled with.
    pub workgroup_size: u32,
}

impl fmt::Display for GpuInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} [{} / {} / {}, precision {:?}, wg {}]",
            self.name,
            self.backend,
            self.class.name(),
            self.vendor_name,
            self.precision,
            self.workgroup_size
        )
    }
}

/// Vendor id to a human-readable name (PCI ids).
pub fn vendor_name(vendor: u32) -> &'static str {
    match vendor {
        0x10DE => "NVIDIA",
        0x1002 | 0x1022 => "AMD",
        0x8086 => "Intel",
        0x106B => "Apple",
        0x5143 => "Qualcomm",
        0x13B5 => "ARM",
        0x1010 => "Imagination",
        0x1414 => "Microsoft",
        0x1AF4 => "Red Hat (virtio)",
        _ => "unknown vendor",
    }
}

/// Statistics of the last step: the observable side of the "streaming, stacked,
/// SIMD" design. Cheap to copy, useful in a debug UI.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ParticleStats {
    /// Particles simulated by the last step.
    pub particles: usize,
    /// Unordered neighbour pairs the force kernel visited (`0` when the cloud has
    /// no neighbour: the step is then pure integration).
    pub pairs: usize,
    /// Stack pushes of the last step: one per (particle, accepted neighbour) for
    /// [`StackMode::PerParticle`], one per placed particle for
    /// [`StackMode::PerCell`].
    pub stack_pushes: usize,
    /// Stack pops of the last step.
    pub stack_pops: usize,
    /// Stack slots that had to spill into the overflow stack (dynamic scenes
    /// where the 27-cell neighbourhood overflows the static capacity).
    pub stack_overflows: usize,
    /// Occupied grid cells.
    pub cells: usize,
    /// Work items (cells for [`StackMode::PerCell`], particles otherwise) that the
    /// parallel work queue distributed among threads / workgroups.
    pub work_items: usize,
    /// Number of threads (CPU) or workgroups (GPU) that participated.
    pub lanes: usize,
    /// Backend the step ran on.
    pub backend: BackendKind,
    /// Flops-ish accounting: neighbour pair evaluations, i.e. kernel calls.
    pub kernel_invocations: usize,
}

/// Per-step run options that control how a single [`step`] executes.
///
/// [`step`]: crate::dynamics::fluid::FluidWorld::step
#[derive(Clone, Copy, Debug)]
pub struct StepOptions {
    /// Stack traversal mode.
    pub stack_mode: StackMode,
    /// Use explicit SIMD kernels when the CPU path runs (ignored on GPU).
    pub cpu_simd: bool,
    /// Parallelise over threads when the CPU path runs (ignored on GPU).
    pub cpu_parallel: bool,
    /// Skip the per-step NaN containment sweep (slightly faster; only for trusted
    /// input where a NaN cannot appear).
    pub skip_containment: bool,
}

impl Default for StepOptions {
    fn default() -> Self {
        Self {
            stack_mode: StackMode::default(),
            cpu_simd: true,
            cpu_parallel: true,
            skip_containment: false,
        }
    }
}

/// Simulation-wide limits of the particle pipeline (particles, cells, pairs).
#[derive(Clone, Copy, Debug)]
pub struct PipelineLimits {
    /// Hard cap on particles handled by one pipeline (any backend). `0` = no cap.
    /// Guards against a stray `add_particle` loop exhausting 32-bit pair indices.
    pub max_particles: usize,
    /// Maximum number of cell slots in one grid dimension (clamps the bounding
    /// box so a single escaping particle cannot allocate a huge grid).
    pub max_cells_per_axis: u32,
    /// Maximum number of cells in the grid (clamps memory: 4 M cells is ~16 MB of
    /// `u32` counts).
    pub max_cells: u32,
    /// Maximum number of pairs emitted in one step (diagnostic; the pair list
    /// grows dynamically until this cap).
    pub max_pairs: u32,
}

impl Default for PipelineLimits {
    fn default() -> Self {
        Self {
            max_particles: 4 * 1024 * 1024,
            max_cells_per_axis: 1024,
            max_cells: 1 << 20,
            max_pairs: 96 * 1024 * 1024,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_environment_switch_is_parsed_conservatively() {
        // Unset means "gpu allowed".
        assert!(!parse_gpu_disable_env(None));
        for allowed in ["", "0", "false", "OFF", "No", " cpu ", "fAlSe"] {
            assert!(
                !parse_gpu_disable_env(Some(allowed)),
                "{allowed:?} should allow the gpu"
            );
        }
        for disabled in ["1", "true", "yes", "on", "gpu", "0.0", "nope"] {
            assert!(
                parse_gpu_disable_env(Some(disabled)),
                "{disabled:?} should disable the gpu"
            );
        }
    }

    #[test]
    fn the_global_latch_is_one_way_and_decides_gpu_allowed() {
        // Serialised by construction: one test owns the process-wide latch, so it
        // restores the previous value at the end instead of assuming it was false.
        let previous = GpuConfig::set_globally_forced_off(false);
        let config = GpuConfig::default();
        assert!(
            config.gpu_allowed(),
            "auto mode with a clear latch allows the gpu"
        );

        assert!(!GpuConfig::set_globally_forced_off(true));
        assert!(gpu_globally_disabled());
        assert!(
            !config.gpu_allowed(),
            "the process-wide latch must win over an auto config"
        );
        assert!(
            !GpuConfig::default().gpu_allowed(),
            "configs created after the latch are off too"
        );
        assert_eq!(
            GpuConfig::from_env().mode,
            GpuMode::Off,
            "from_env must honour the latch"
        );

        // Restore so a later test in this process starts from a known state.
        GpuConfig::set_globally_forced_off(previous);
    }

    #[test]
    fn cpu_only_never_allows_the_gpu() {
        let config = GpuConfig::cpu_only();
        assert_eq!(config.mode, GpuMode::Off);
        assert!(!config.gpu_allowed());
        assert!(!GpuMode::Off.allows_gpu());
        assert!(GpuMode::Auto.allows_gpu());
    }

    #[test]
    fn software_and_virtual_adapters_are_opt_in() {
        let config = GpuConfig::default();
        assert!(config.adapter_allowed(DeviceClass::Discrete));
        assert!(config.adapter_allowed(DeviceClass::Integrated));
        assert!(
            !config.adapter_allowed(DeviceClass::Software),
            "a software rasteriser must lose to the cpu path by default"
        );
        assert!(
            !config.adapter_allowed(DeviceClass::Virtual),
            "virtual adapters are rejected by default"
        );

        let permissive = GpuConfig {
            allow_software_adapters: true,
            reject_virtual_adapters: false,
            ..GpuConfig::default()
        };
        assert!(permissive.adapter_allowed(DeviceClass::Software));
        assert!(permissive.adapter_allowed(DeviceClass::Virtual));
    }

    #[test]
    fn backend_preferences_are_total_orders_over_the_four_backends() {
        for preference in [
            BackendPreference::Portable,
            BackendPreference::Direct3d12,
            BackendPreference::Metal,
            BackendPreference::OpenGl,
        ] {
            let order = preference.order();
            assert_eq!(order.len(), 4, "{preference:?} must rank every backend");
            let mut sorted = order.to_vec();
            sorted.sort_unstable();
            sorted.dedup();
            assert_eq!(sorted.len(), 4, "{preference:?} repeats a backend");
        }
        assert_eq!(BackendPreference::default(), BackendPreference::Portable);
        assert_eq!(BackendPreference::Portable.order()[0], GpuBackend::Vulkan);
        assert_eq!(BackendPreference::Direct3d12.order()[0], GpuBackend::Dx12);
        assert_eq!(BackendPreference::Metal.order()[0], GpuBackend::Metal);
        assert_eq!(BackendPreference::OpenGl.order()[0], GpuBackend::Gl);
    }

    #[test]
    fn vendor_ids_map_to_vendors() {
        assert_eq!(vendor_name(0x10DE), "NVIDIA");
        assert_eq!(vendor_name(0x1002), "AMD");
        assert_eq!(vendor_name(0x8086), "Intel");
        assert_eq!(vendor_name(0x106B), "Apple");
        assert_eq!(vendor_name(0x13B5), "ARM");
        assert_eq!(vendor_name(0x5143), "Qualcomm");
        assert_eq!(vendor_name(0xDEAD), "unknown vendor");
        // Class ranking: a discrete device must always sort before an integrated one.
        assert!(DeviceClass::Discrete.rank() < DeviceClass::Integrated.rank());
        assert!(DeviceClass::Integrated.rank() < DeviceClass::Virtual.rank());
        assert!(DeviceClass::Virtual.rank() < DeviceClass::Software.rank());
    }
}
