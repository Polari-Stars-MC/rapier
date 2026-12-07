//! The host half of the fluid pair stage: planning, packing, unpacking.
//!
//! The device only walks flat arrays, so everything that turns a cloud into those
//! arrays lives here, on the CPU, where it is cheap and deterministic:
//!
//! ```text
//! CPU: grid build + cell-ordered reorder      (done by the pipeline, before this)
//!      neighbourhood table + bucket plan      (plan_buckets)
//!      pack pos/mass, vel, cells, offsets     (run_step)
//!         |
//!         v
//! device: gather -> density -> force          (the O(n * k) half of the step)
//!         |
//!         v
//! CPU: unpack density/pressure and the pair accumulators, then the shared
//!      epilogue and semi-implicit Euler        (apply_epilogue, in the pipeline)
//! ```
//!
//! # Why the bucket plan is a host concern
//!
//! The reservation is an exact upper bound: a particle can only push one pair per
//! particle of its 27-cell neighbourhood, so `bound_i = sum(occupancy of the 27
//! cells)`. Reserving exactly that keeps the buckets compact and is what lets the
//! gather run without atomics - the device writes only inside the range the host
//! reserved for it. Keeping the plan here also means the device never needs to
//! know what a `Grid` is.

use crate::alloc_prelude::*;
use crate::dynamics::gpu_host::{FluidOutput, FluidParams, FluidStep, GpuDevice};
use crate::dynamics::particle_pipeline::PipelineLimits;
use crate::dynamics::particle_pipeline::config::GpuUnavailable;
use crate::dynamics::particle_pipeline::grid::Grid;
use crate::dynamics::particle_pipeline::passes::PairOutput;
use crate::dynamics::particle_pipeline::simd::KernelCoefficients;
use crate::dynamics::particle_pipeline::soa::SoaParticles;
use crate::math::Real;
use alloc::format;

/// Neighbour cells a particle can touch (`3 x 3 x 3`).
pub(crate) const NEIGHBOR_CELLS: usize = 27;

/// The host buffers a fluid step is packed into, kept across steps.
///
/// Capacity is retained between steps, so a steady simulation does not allocate
/// per step; only a growing cloud does.
#[derive(Clone, Default)]
pub(crate) struct FluidScratch {
    /// `n * 28` words: the 27 neighbour cell slots per particle plus one pad.
    pub(crate) cells: Vec<u32>,
    /// `n + 1` words: the bucket prefix sum.
    pub(crate) offsets: Vec<u32>,
    /// `table_size * 27` words: the per-cell neighbourhood table.
    cell_table: Vec<u32>,
    /// `table_size` words: the per-cell bucket reservation.
    cell_bounds: Vec<u32>,
    /// `n * 4` reals: position and mass.
    pub(crate) pos_mass: Vec<f32>,
    /// `n * 4` reals: velocity.
    pub(crate) vel: Vec<f32>,
    /// `n * 4` reals: the device's density and pressure read-back.
    pub(crate) rho_pres: Vec<f32>,
    /// `n * 12` reals: the device's pair accumulators.
    pub(crate) acc: Vec<f32>,
    /// Scratch for one cell's neighbourhood.
    slots: Vec<u32>,
}

/// Run the pair stage on `device`, filling the cloud's density and pressure and
/// returning the pair output the epilogue consumes.
///
/// `cloud` must already be in cell-slot order, which the pipeline guarantees by
/// building the grid and reordering before the call.
pub(crate) fn run_step(
    device: &mut dyn GpuDevice,
    scratch: &mut FluidScratch,
    cloud: &mut SoaParticles,
    grid: &Grid,
    coefficients: &KernelCoefficients,
    limits: &PipelineLimits,
) -> Result<PairOutput, GpuUnavailable> {
    let n = cloud.len();
    if n == 0 {
        return Ok(PairOutput::with_len(0));
    }
    if grid.table_size() == 0 {
        // Every particle is non-finite or the cloud is a single point: the gather
        // has nothing to walk, so the CPU path - which handles the degenerate grid -
        // takes this step.
        return Err(GpuUnavailable::BudgetExceeded(
            "the spatial grid is empty for this step".into(),
        ));
    }

    let bucket_total = plan_buckets(scratch, cloud, grid, limits)?;

    // 鈹€鈹€ Pack 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    scratch.pos_mass.clear();
    scratch.pos_mass.reserve(n * 4);
    scratch.vel.clear();
    scratch.vel.reserve(n * 4);
    for slot in 0..n {
        let position = cloud.pos.get(slot);
        let velocity = cloud.vel.get(slot);
        #[allow(clippy::unnecessary_cast)]
        {
            scratch.pos_mass.push(position.x as f32);
            scratch.pos_mass.push(position.y as f32);
            scratch.pos_mass.push(position.z as f32);
            scratch.pos_mass.push(cloud.mass.as_slice()[slot] as f32);
            scratch.vel.push(velocity.x as f32);
            scratch.vel.push(velocity.y as f32);
            scratch.vel.push(velocity.z as f32);
            scratch.vel.push(0.0);
        }
    }
    scratch.rho_pres.clear();
    scratch.rho_pres.resize(n * 4, 0.0);
    scratch.acc.clear();
    scratch.acc.resize(n * 12, 0.0);

    #[allow(clippy::unnecessary_cast)]
    let params = FluidParams {
        h: coefficients.h as f32,
        h2: coefficients.h2 as f32,
        poly6_k: coefficients.poly6_k as f32,
        spiky_k: coefficients.spiky_k as f32,
        visc_k: coefficients.visc_k as f32,
        gas_constant: coefficients.gas_constant as f32,
        rest_density: coefficients.rest_density as f32,
        count: n as u32,
        // The CPU kernel treats a pair closer than this as coincident.
        coincident_epsilon: 1.0e-18,
        pad: [0.0; 3],
    };

    let step = FluidStep {
        count: n as u32,
        bucket_total: bucket_total as u32,
        cell_count: grid.table_size() as u32,
        pos_mass: &scratch.pos_mass,
        vel: &scratch.vel,
        cells: &scratch.cells,
        offsets: &scratch.offsets,
        cell_starts: grid.starts(),
        params,
    };
    let mut out = FluidOutput {
        rho_pres: &mut scratch.rho_pres,
        acc: &mut scratch.acc,
    };
    device.fluid_step(&step, &mut out)?;

    // 鈹€鈹€ Unpack 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    let mut output = PairOutput::with_len(n);
    for slot in 0..n {
        let rho = &scratch.rho_pres[slot * 4..slot * 4 + 4];
        let pressure = &scratch.acc[slot * 12..slot * 12 + 12];
        #[allow(clippy::unnecessary_cast)]
        {
            cloud.density.as_mut_slice()[slot] = rho[0] as Real;
            cloud.pressure.as_mut_slice()[slot] = rho[1] as Real;
            output.pressure_x[slot] = pressure[0] as Real;
            output.pressure_y[slot] = pressure[1] as Real;
            output.pressure_z[slot] = pressure[2] as Real;
            output.neighbors[slot] = pressure[3] as Real;
            output.viscosity_x[slot] = pressure[4] as Real;
            output.viscosity_y[slot] = pressure[5] as Real;
            output.viscosity_z[slot] = pressure[6] as Real;
            output.centroid_x[slot] = pressure[8] as Real;
            output.centroid_y[slot] = pressure[9] as Real;
            output.centroid_z[slot] = pressure[10] as Real;
        }
    }
    Ok(output)
}

/// Build the 27-cell neighbourhood table and the bucket reservation of every
/// particle, and return the number of reserved bucket slots.
///
/// The table is derived **per cell**, not per particle: the cloud arriving here is
/// in cell-slot order, so every particle of a cell shares one neighbourhood list
/// and one bound. That turns the planning from `n * 27` hash lookups into
/// `occupied_cells * 27`, which is what keeps this pass cheap next to the
/// dispatches it feeds.
fn plan_buckets(
    scratch: &mut FluidScratch,
    cloud: &SoaParticles,
    grid: &Grid,
    limits: &PipelineLimits,
) -> Result<usize, GpuUnavailable> {
    let n = cloud.len();
    let cells = grid.table_size();
    scratch.cells.clear();
    scratch.cells.resize(n * (NEIGHBOR_CELLS + 1), u32::MAX);
    scratch.offsets.clear();
    scratch.offsets.resize(n + 1, 0);
    scratch.cell_table.clear();
    scratch.cell_table.resize(cells * NEIGHBOR_CELLS, u32::MAX);
    scratch.cell_bounds.clear();
    scratch.cell_bounds.resize(cells, 0);

    let starts = grid.starts();
    scratch.slots.clear();
    scratch.slots.reserve(NEIGHBOR_CELLS);
    for cell_slot in 0..cells {
        let range = grid.slot_range(cell_slot as u32);
        if range.is_empty() {
            continue;
        }
        // The first particle of the range *is* in this cell (cell-slot order).
        let cell = grid.cell_of(cloud.pos.get(range.start as usize));
        grid.neighborhood_slots(cell, &mut scratch.slots);
        let base = cell_slot * NEIGHBOR_CELLS;
        let mut bound: u32 = 0;
        for (k, &neighbor) in scratch.slots.iter().enumerate() {
            scratch.cell_table[base + k] = neighbor;
            bound += starts[neighbor as usize + 1] - starts[neighbor as usize];
        }
        scratch.cell_bounds[cell_slot] = bound;
    }

    let mut total: u64 = 0;
    for cell_slot in 0..cells {
        let range = grid.slot_range(cell_slot as u32);
        if range.is_empty() {
            continue;
        }
        let base = cell_slot * NEIGHBOR_CELLS;
        let table = &scratch.cell_table[base..base + NEIGHBOR_CELLS];
        let bound = scratch.cell_bounds[cell_slot] as u64;
        for slot in range {
            let target = slot as usize * (NEIGHBOR_CELLS + 1);
            scratch.cells[target..target + NEIGHBOR_CELLS].copy_from_slice(table);
            total += bound;
            scratch.offsets[slot as usize + 1] = total as u32;
        }
    }

    // The budget protects both the device allocation and the 32-bit indices.
    let budget = if limits.max_pairs == 0 {
        u32::MAX as u64
    } else {
        limits.max_pairs as u64
    };
    if total > budget {
        return Err(GpuUnavailable::BudgetExceeded(format!(
            "{total} neighbour slots exceed the budget of {budget} (max_pairs); \
             the cloud is too dense for the gpu bucket layout"
        )));
    }
    Ok(total as usize)
}
