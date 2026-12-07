//! The seam between the three GPU stages and whatever device implementation the
//! host installed.
//!
//! # Why this module exists
//!
//! The engine used to compile its device code in: a `gpu` cargo feature pulled in
//! `wgpu` and every pipeline called a `GpuParticleBackend` living in this crate.
//! Every deployment therefore shipped a graphics stack it usually never used, and
//! the choice was frozen at build time.
//!
//! Now the device code lives in separately loaded libraries (`mps-wgpu`,
//! `mps-cuda`, behind the `mps-gpu` dispatcher), and this module is the only thing
//! that connects to them. It owns no device type: it defines the shapes of one
//! step and asks the host for an implementation.
//!
//! # What stays here, and why
//!
//! Everything that is not device work:
//!
//! * the policy (`GpuConfig`): which mode, which adapter, which thresholds;
//! * the two one-way latches (`ParticlePipeline::gpu_failed` and
//!   [`disable_gpu_globally`](super::particle_pipeline::disable_gpu_globally)),
//!   which must stay a single instance in the process, not one per library;
//! * the CPU half of each stage - the grid build, the bucket reservation, the
//!   packing into flat arrays, the unpacking of results, the epilogue.
//!
//! The device only ever sees flat `f32`/`u32` slices that this crate filled, so
//! the precision conversions, the accumulation order and every statistic remain
//! here, where they are testable without a driver.
//!
//! # Installing an implementation
//!
//! [`install`] is called once by the host, usually from its own library-loader
//! module. Until it is called, [`probe`] answers
//! [`GpuUnavailable::LibraryMissing`] - which is exactly what "the GPU library is
//! not there" means, and what the host reports as reason code 10.

use std::sync::OnceLock;

use crate::alloc_prelude::*;
use crate::dynamics::particle_pipeline::config::{GpuConfig, GpuInfo, GpuUnavailable};

/// The kernel constants of the fluid pair stage, one uniform block's worth.
///
/// The device layout of this struct is part of the ABI: the host flattens it
/// field by field, so it is deliberately plain `f32`/`u32` even when the engine
/// runs in `f64`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FluidParams {
    /// Smoothing radius `h`.
    pub h: f32,
    /// `h * h`.
    pub h2: f32,
    /// Poly6 normalisation `315 / (64 pi h^9)`.
    pub poly6_k: f32,
    /// Spiky normalisation `45 / (pi h^6)`.
    pub spiky_k: f32,
    /// Viscosity normalisation `45 / (pi h^6)`.
    pub visc_k: f32,
    /// Equation-of-state stiffness.
    pub gas_constant: f32,
    /// Rest density.
    pub rest_density: f32,
    /// Particle count.
    pub count: u32,
    /// The "coincident pair" threshold of the CPU kernel (`1e-18`).
    pub coincident_epsilon: f32,
    /// Padding to a 16-byte multiple.
    pub pad: [f32; 3],
}

/// The fluid pair stage's input: the cloud, already in cell-slot order.
///
/// Preconditions the device relies on and cannot check:
///
/// * `pos_mass`/`vel` hold `count * 4` reals (`x, y, z, mass` and
///   `vx, vy, vz, 0`);
/// * `cells` holds `count * 28` words - the 27 neighbour cell slots of every
///   particle with `u32::MAX` for an empty one, plus one pad word;
/// * `offsets[i + 1] - offsets[i]` is the exact number of neighbour slots
///   particle `i` may write, which is what makes the gather atomic-free;
/// * `cell_starts` holds `cell_count + 1` words.
pub struct FluidStep<'a> {
    /// Particle count.
    pub count: u32,
    /// Reserved neighbour slots, i.e. `offsets[count]`.
    pub bucket_total: u32,
    /// Occupied cells.
    pub cell_count: u32,
    /// `count * 4` reals: position and mass.
    pub pos_mass: &'a [f32],
    /// `count * 4` reals: velocity.
    pub vel: &'a [f32],
    /// `count * 28` words: neighbour cells.
    pub cells: &'a [u32],
    /// `count + 1` words: bucket prefix sum.
    pub offsets: &'a [u32],
    /// `cell_count + 1` words: the first slot of every occupied cell.
    pub cell_starts: &'a [u32],
    /// The kernel constants.
    pub params: FluidParams,
}

/// The fluid pair stage's output.
pub struct FluidOutput<'a> {
    /// `count * 4` reals: `density, pressure, 0, 0`.
    pub rho_pres: &'a mut [f32],
    /// `count * 12` reals: three `vec4` lanes - pressure force with the
    /// neighbour count, viscosity, centroid.
    pub acc: &'a mut [f32],
}

/// The soft strain limiter's input.
pub struct SoftStep<'a> {
    /// Particle count.
    pub particle_count: u32,
    /// Edge count.
    pub edge_count: u32,
    /// Total incident entries.
    pub incidence_count: u32,
    /// Iterations to run on the device.
    pub iterations: u32,
    /// Over-relaxation factor, already clamped.
    pub omega: f32,
    /// The strain limit as a ratio.
    pub limit: f32,
    /// `particle_count * 4` reals.
    pub positions: &'a [f32],
    /// `particle_count` reals.
    pub inv_mass: &'a [f32],
    /// `edge_count * 2` words.
    pub edge_ends: &'a [u32],
    /// `edge_count` reals.
    pub edge_rest: &'a [f32],
    /// `particle_count + 1` words.
    pub incidence_starts: &'a [u32],
    /// `incidence_count` words, ascending per particle.
    pub incidence_entries: &'a [u32],
}

/// The soft strain limiter's output.
pub struct SoftOutput<'a> {
    /// `particle_count * 4` reals: the projected positions.
    pub positions: &'a mut [f32],
}

/// The rigid contact relaxation's input.
pub struct RigidStep<'a> {
    /// Body count.
    pub body_count: u32,
    /// Contact point count.
    pub point_count: u32,
    /// Total incidence entries.
    pub entry_count: u32,
    /// Iterations to run on the device.
    pub iterations: u32,
    /// Over-relaxation factor, already clamped.
    pub omega: f32,
    /// `body_count * 24` reals: six `vec4` rows per body.
    pub body_rows: &'a [f32],
    /// `point_count * 16` reals: four `vec4` rows per point.
    pub point_geo: &'a [f32],
    /// `point_count * 2` words.
    pub point_ids: &'a [u32],
    /// `body_count + 1` words.
    pub csr_offsets: &'a [u32],
    /// `entry_count * 2` words.
    pub csr_entries: &'a [u32],
}

/// The rigid contact relaxation's output.
pub struct RigidOutput<'a> {
    /// `body_count * 4` reals: relaxed linear velocity.
    pub linear: &'a mut [f32],
    /// `body_count * 4` reals: relaxed angular velocity.
    pub angular: &'a mut [f32],
}

/// A device implementation, as the host supplies it.
///
/// One implementation serves all three stages, because a machine either has a
/// usable device or it does not; a backend that cannot run one of them answers
/// [`GpuUnavailable::BackendUnavailable`] for that stage only.
pub trait GpuDevice: Send + Sync {
    /// The adapter behind this device.
    fn info(&self) -> &GpuInfo;

    /// Run the fluid pair stage.
    fn fluid_step(
        &mut self,
        _step: &FluidStep<'_>,
        _out: &mut FluidOutput<'_>,
    ) -> Result<(), GpuUnavailable> {
        Err(GpuUnavailable::BackendUnavailable)
    }

    /// Run the soft strain limiter.
    fn soft_step(
        &mut self,
        _step: &SoftStep<'_>,
        _out: &mut SoftOutput<'_>,
    ) -> Result<(), GpuUnavailable> {
        Err(GpuUnavailable::BackendUnavailable)
    }

    /// Run the rigid contact relaxation.
    fn rigid_step(
        &mut self,
        _step: &RigidStep<'_>,
        _out: &mut RigidOutput<'_>,
    ) -> Result<(), GpuUnavailable> {
        Err(GpuUnavailable::BackendUnavailable)
    }
}

/// A device factory: create a device under a policy, or say why not.
pub type GpuProbe = fn(&GpuConfig) -> Result<Box<dyn GpuDevice>, GpuUnavailable>;

/// The installed factory, if the host installed one.
static PROBE: OnceLock<GpuProbe> = OnceLock::new();

/// Install the host's device factory.
///
/// The first call wins; a second one is refused rather than replacing a device
/// factory under a running simulation. Returns whether the factory was stored.
pub fn install(probe: GpuProbe) -> bool {
    PROBE.set(probe).is_ok()
}

/// Whether a device factory is installed.
pub fn is_installed() -> bool {
    PROBE.get().is_some()
}

/// Create a device under `config`.
///
/// Without an installed factory this answers [`GpuUnavailable::LibraryMissing`],
/// which the host reports as reason code 10 - "the GPU library is not there" -
/// where the old build-time feature answered "not compiled in".
pub fn probe(config: &GpuConfig) -> Result<Box<dyn GpuDevice>, GpuUnavailable> {
    match PROBE.get() {
        Some(probe) => probe(config),
        None => Err(GpuUnavailable::LibraryMissing),
    }
}
