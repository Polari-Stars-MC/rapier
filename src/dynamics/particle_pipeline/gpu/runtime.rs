//! Adapter discovery and device creation — the "which GPU, if any" half of the
//! backend.
//!
//! Everything here is the *only* place that touches a driver, and it is reached
//! only after [`super::super::config::GpuConfig::gpu_allowed`] and the
//! process-wide latch have said yes. That ordering is what makes
//! [`GpuMode::Off`](super::super::config::GpuMode::Off) and `RAPIER_GPU` a real
//! guarantee: with either switch set, no `wgpu::Instance` is ever created and no
//! device driver is loaded.
//!
//! # Adapter ranking
//!
//! `wgpu` exposes every adapter the platform has, on every compiled backend. The
//! ranking turns that list into a stable choice:
//!
//! 1. filter out what the configuration forbids (software adapters unless
//!    [`GpuConfig::allow_software_adapters`], virtual adapters unless
//!    [`GpuConfig::reject_virtual_adapters`] is off, backends outside
//!    [`GpuConfig::backend`]);
//! 2. sort by device class — discrete > integrated > virtual > software — when
//!    [`GpuConfig::prefer_discrete`] (the default), then by backend preference
//!    (Vulkan > DX12 > Metal > GL on Windows, etc.);
//! 3. keep the first one, and only that one, so the choice is reproducible.
//!
//! [`GpuConfig::backend`]: super::super::config::GpuConfig::backend
//! [`GpuConfig::allow_software_adapters`]: super::super::config::GpuConfig::allow_software_adapters
//! [`GpuConfig::prefer_discrete`]: super::super::config::GpuConfig::prefer_discrete

use alloc::format;

use crate::alloc_prelude::*;

use super::super::config::{
    DeviceClass, GpuBackend, GpuConfig, GpuInfo, GpuPrecision, GpuUnavailable, vendor_name,
};

/// The workgroup size of every kernel of this backend.
///
/// 64 invocations is the portable choice: it is a multiple of the 32/64-wide
/// subgroups of every desktop and mobile GPU, and well below the guaranteed
/// `max_compute_invocations_per_workgroup` of 256.
pub(crate) const WORKGROUP_SIZE: u32 = 64;

/// A live device: the queue plus the identity of the adapter behind it.
pub(crate) struct Runtime {
    /// The wgpu device.
    pub device: wgpu::Device,
    /// The queue submissions are sent to.
    pub queue: wgpu::Queue,
    /// Identity of the adapter, for statistics and `ParticleBackend::Gpu`.
    pub info: GpuInfo,
}

impl Runtime {
    /// Probe every backend the platform offers and open the best adapter.
    ///
    /// Returns [`GpuUnavailable::NoAdapter`] when nothing matches, and
    /// [`GpuUnavailable::InitFailed`] when an adapter exists but a device cannot be
    /// created on it (an old driver refusing the requested limits, for example).
    pub fn probe(config: &GpuConfig) -> Result<Self, GpuUnavailable> {
        let (backends, flags) = instance_options(config);
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends,
            flags,
            memory_budget_thresholds: Default::default(),
            backend_options: Default::default(),
            display: None,
        });

        // `enumerate_adapters` is async in wgpu 29; the pipeline is synchronous, so
        // block on the trivial future with `pollster`.
        let candidates = pollster::block_on(instance.enumerate_adapters(backends));
        let adapter = pick_adapter(candidates, config)?;
        let info = describe(&adapter, config)?;

        let limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("rapier particle pipeline"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .map_err(|error| GpuUnavailable::InitFailed(format!("{error}")))?;

        Ok(Self {
            device,
            queue,
            info,
        })
    }
}

/// The backend set and instance flags implied by the configuration.
///
/// Every backend the build has is enabled, because the *ranking* is what expresses
/// the preference ([`GpuConfig::backend`]) — an instance restricted to one backend
/// could not fall back to a second one on a machine whose preferred driver is
/// missing or broken.
fn instance_options(_config: &GpuConfig) -> (wgpu::Backends, wgpu::InstanceFlags) {
    (wgpu::Backends::all(), wgpu::InstanceFlags::default())
}

/// Rank the adapters the way [`GpuConfig`] asks and return the winner.
fn pick_adapter(
    candidates: Vec<wgpu::Adapter>,
    config: &GpuConfig,
) -> Result<wgpu::Adapter, GpuUnavailable> {
    let mut best: Option<(Rank, wgpu::Adapter)> = None;
    for adapter in candidates {
        let info = adapter.get_info();
        if !config.adapter_allowed(info.device_type.into()) {
            continue;
        }
        let rank = Rank::of(&info, config);
        match &best {
            Some((current, _)) if *current <= rank => {}
            _ => best = Some((rank, adapter)),
        }
    }
    best.map(|(_, adapter)| adapter)
        .ok_or(GpuUnavailable::NoAdapter)
}

/// Total ordering of adapters: class first, then backend.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Rank {
    class: u8,
    backend: u8,
}

impl Rank {
    fn of(info: &wgpu::AdapterInfo, config: &GpuConfig) -> Self {
        // A configuration that does not prefer discrete adapters keeps every adapter
        // on one class, so the backend preference alone decides.
        let class = if config.prefer_discrete {
            DeviceClass::from(info.device_type).rank() as u8
        } else {
            0
        };
        let ours = gpu_backend(info.backend);
        let backend = config
            .backend
            .order()
            .iter()
            .position(|candidate| *candidate == ours)
            .unwrap_or(usize::MAX);
        Self {
            class,
            backend: backend.min(u8::MAX as usize) as u8,
        }
    }
}

/// Our own name for a wgpu backend (the ranking is expressed in those terms).
fn gpu_backend(backend: wgpu::Backend) -> GpuBackend {
    match backend {
        wgpu::Backend::Vulkan => GpuBackend::Vulkan,
        wgpu::Backend::Dx12 => GpuBackend::Dx12,
        wgpu::Backend::Metal => GpuBackend::Metal,
        // `Gl`, and anything a future backend adds, go through the OpenGL slot so
        // that they are always reachable even if the preference list does not name
        // them.
        _ => GpuBackend::Gl,
    }
}

/// Build the [`GpuInfo`] of the chosen adapter, and enforce the precision policy.
fn describe(adapter: &wgpu::Adapter, config: &GpuConfig) -> Result<GpuInfo, GpuUnavailable> {
    let info = adapter.get_info();
    // The kernels are written in WGSL over `f32` storage buffers; an `f64` build can
    // only use them when the application explicitly accepts the precision drop.
    let native_is_f32 = core::mem::size_of::<crate::math::Real>() == 4;
    if !native_is_f32 && !config.allow_f32_on_f64 {
        return Err(GpuUnavailable::PrecisionMismatch);
    }
    Ok(GpuInfo {
        name: info.name,
        backend: gpu_backend(info.backend),
        class: info.device_type.into(),
        vendor: info.vendor,
        vendor_name: vendor_name(info.vendor),
        driver: if info.driver_info.is_empty() {
            info.driver
        } else {
            format!("{} {}", info.driver, info.driver_info)
        },
        precision: GpuPrecision::F32,
        workgroup_size: WORKGROUP_SIZE,
    })
}

impl From<wgpu::DeviceType> for DeviceClass {
    fn from(value: wgpu::DeviceType) -> Self {
        match value {
            wgpu::DeviceType::DiscreteGpu => DeviceClass::Discrete,
            wgpu::DeviceType::IntegratedGpu => DeviceClass::Integrated,
            wgpu::DeviceType::VirtualGpu => DeviceClass::Virtual,
            wgpu::DeviceType::Cpu => DeviceClass::Software,
            _ => DeviceClass::Unknown,
        }
    }
}
