//! The host half of the soft-body strain limiter: packing and unpacking.
//!
//! The device runs the same two-dispatch sweep as the CPU reference: one dispatch
//! measures every edge from a frozen position snapshot (Jacobi, so the order does
//! not matter), the next reduces each particle's incident edges in incidence order
//! and moves it. Everything around it stays here - the arrays this module fills are
//! plain `f32`/`u32`, and the projected positions are scattered back into the set by
//! the pipeline.

use crate::alloc_prelude::*;
use crate::dynamics::gpu_host::{GpuDevice, SoftOutput, SoftStep};
use crate::dynamics::particle_pipeline::config::GpuUnavailable;
use crate::dynamics::soft_pipeline::soa::SoftSoa;
use crate::dynamics::soft_pipeline::strain::{EdgePack, Incidence};
use crate::math::Real;

/// Reals per particle on the device (`vec4`, the fourth lane unused).
const POSITION_STRIDE: usize = 4;

/// The host buffers a projection is packed into, kept across calls.
#[derive(Clone, Default)]
pub(crate) struct ProjectScratch {
    /// `particle_count * 4` reals: positions, `[x, y, z, 0]`.
    pub(crate) positions: Vec<f32>,
    /// `particle_count` reals.
    pub(crate) inv_mass: Vec<f32>,
    /// `edge_count * 2` words.
    pub(crate) edge_ends: Vec<u32>,
    /// `edge_count` reals.
    pub(crate) edge_rest: Vec<f32>,
    /// `particle_count + 1` words.
    pub(crate) incidence_starts: Vec<u32>,
    /// `incidence_count` words.
    pub(crate) incidence_entries: Vec<u32>,
    /// `particle_count * 4` reals: the device's projected positions.
    pub(crate) projected: Vec<f32>,
}

/// Run `iterations` strain-limit sweeps on `device` and write the projected
/// positions back into `soa`.
pub(crate) fn project(
    device: &mut dyn GpuDevice,
    scratch: &mut ProjectScratch,
    soa: &mut SoftSoa,
    pack: &EdgePack,
    incidence: &Incidence,
    limit: Real,
    omega: Real,
    iterations: u32,
) -> Result<(), GpuUnavailable> {
    let particles = soa.len();
    let edges = pack.len();
    if particles == 0 || edges == 0 || iterations == 0 {
        return Ok(());
    }

    // ── Pack ────────────────────────────────────────────────────────────────
    scratch.positions.clear();
    scratch.positions.reserve(particles * POSITION_STRIDE);
    scratch.inv_mass.clear();
    scratch.inv_mass.reserve(particles);
    let positions = soa.pos();
    for i in 0..particles {
        let p = positions.get(i);
        #[allow(clippy::unnecessary_cast)]
        {
            scratch.positions.push(p.x as f32);
            scratch.positions.push(p.y as f32);
            scratch.positions.push(p.z as f32);
            scratch.positions.push(0.0);
            scratch.inv_mass.push(soa.inv_mass()[i] as f32);
        }
    }
    scratch.edge_ends.clear();
    scratch.edge_ends.reserve(edges * 2);
    scratch.edge_rest.clear();
    scratch.edge_rest.reserve(edges);
    for e in 0..edges {
        scratch.edge_ends.push(pack.a()[e]);
        scratch.edge_ends.push(pack.b()[e]);
        #[allow(clippy::unnecessary_cast)]
        scratch.edge_rest.push(pack.rest()[e] as f32);
    }
    scratch.incidence_starts.clear();
    scratch
        .incidence_starts
        .extend_from_slice(incidence.starts());
    scratch.incidence_entries.clear();
    scratch
        .incidence_entries
        .extend_from_slice(incidence.entries());

    scratch.projected.clear();
    scratch.projected.resize(particles * POSITION_STRIDE, 0.0);

    let step = SoftStep {
        particle_count: particles as u32,
        edge_count: edges as u32,
        incidence_count: scratch.incidence_entries.len() as u32,
        iterations,
        #[allow(clippy::unnecessary_cast)]
        omega: omega as f32,
        #[allow(clippy::unnecessary_cast)]
        limit: limit as f32,
        positions: &scratch.positions,
        inv_mass: &scratch.inv_mass,
        edge_ends: &scratch.edge_ends,
        edge_rest: &scratch.edge_rest,
        incidence_starts: &scratch.incidence_starts,
        incidence_entries: &scratch.incidence_entries,
    };
    let mut out = SoftOutput {
        positions: &mut scratch.projected,
    };
    device.soft_step(&step, &mut out)?;

    // ── Unpack ──────────────────────────────────────────────────────────────
    let axes = soa.pos_mut().axes_mut();
    for i in 0..particles {
        #[allow(clippy::unnecessary_cast)]
        {
            axes[0][i] = scratch.projected[i * POSITION_STRIDE] as Real;
            axes[1][i] = scratch.projected[i * POSITION_STRIDE + 1] as Real;
            axes[2][i] = scratch.projected[i * POSITION_STRIDE + 2] as Real;
        }
    }
    Ok(())
}
