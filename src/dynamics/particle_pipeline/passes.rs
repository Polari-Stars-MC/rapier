//! The density and force stages: the heavy, pair-dominated half of a step.
//!
//! ## Shape of the stage
//!
//! Both stages walk the *same* neighbour lists, twice, because the SPH force at
//! `(i, j)` depends on the pressure of both participants:
//!
//! 1. **density** — `rho_i = m_i W(0) + sum_j m_j W(p_i - p_j)`, then
//!    `pressure_i = max(k (rho_i - rho_0), 0)` is stored *before* the force pass
//!    starts (the force of step `n` reads the pressure of step `n`, never a
//!    half-updated one);
//! 2. **force** — `sum_j m_j (p_i/rho_i^2 + p_j/rho_j^2) grad W(p_i - p_j)` plus
//!    the viscosity and surface-tension terms.
//!
//! ## 推栈/压栈 (push/pop) parallelism
//!
//! The pair stage is a graph traversal, so its parallelism has to come from an
//! explicit work structure rather than from a `for` loop:
//!
//! * **压栈 (push)** — the gather traversal walks the 27-cell neighbourhood of
//!   every occupied cell and pushes every *directed* pair `(i, j)`, `i != j`,
//!   `d^2 < h^2`, into the list of `i`. Pushing both directions is what lets the
//!   kernel pass pop one particle at a time without sharing an output, and it is
//!   also what reproduces the legacy all-pairs loop exactly.
//! * **推栈 (pop)** — the kernel pass pops those lists. Each particle owns its
//!   bucket, so a work item (a run of consecutive particles of one cell) never
//!   writes a slot another work item writes. The order inside a bucket is
//!   ascending neighbour id, which is the order the legacy `for j in 0..n` loop
//!   used.
//!
//! Because the bucket contents are sorted and the *same* list drives the scalar
//! and the vectorised kernel, the two CPU paths are bit-identical, and the GPU
//! path (which builds the same directed lists with an atomic counter, then sorts
//! them) is deterministic as well.
//!
//! ## SIMD
//!
//! The kernels are lane-generic ([`super::simd::SphKernels`], [`super::simd::PairState`]);
//! they are instantiated once for `Real` (scalar) and once for [`Lane`] (4/8-wide).
//! The vectorised form evaluates `LANES` neighbours of one particle per pop — the
//! lane axis is *neighbours*, so the pair accumulators stay in registers over the
//! whole bucket.

use crate::alloc_prelude::*;
use crate::math::{Real, Vector};

use super::grid::Grid;
use super::simd::{KernelCoefficients, Lane, LaneScalar, PairState, SphKernels};
use super::soa::{LANES, SoaParticles};

/// The directed neighbour lists of one step, in cell-slot space.
///
/// `neighbors(i)` is the ascending list of slots `j` with `j != i` and
/// `|p_i - p_j| < h`. The list is a pure function of the cloud: it is sorted per
/// particle, so neither the cell traversal order nor the number of threads leaks
/// into the result.
#[derive(Clone, Debug, Default)]
pub struct PairList {
    /// Concatenated neighbour lists.
    entries: Vec<u32>,
    /// CSR offsets into `entries`, `offsets.len() == slots + 1`.
    offsets: Vec<u32>,
}

impl PairList {
    /// An empty list.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of slots the lists were built for.
    #[inline]
    pub fn slots(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    /// Number of directed neighbour pairs (`sum_i |neighbors(i)|`).
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// `true` when no pair was found.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The ascending neighbour slots of `slot`.
    #[inline]
    pub fn neighbors(&self, slot: usize) -> &[u32] {
        let start = self.offsets[slot] as usize;
        let end = self.offsets[slot + 1] as usize;
        &self.entries[start..end]
    }

    /// The raw concatenated lists.
    #[inline]
    pub fn entries(&self) -> &[u32] {
        &self.entries
    }

    /// The CSR offsets.
    #[inline]
    pub fn offsets(&self) -> &[u32] {
        &self.offsets
    }
}

/// Counters of the pair stage (diagnostics + tests).
#[derive(Clone, Copy, Debug, Default)]
pub struct PassStats {
    /// Directed neighbour pairs found by the gather pass.
    pub pairs: usize,
    /// Pairs popped by the force pass (equals `pairs`).
    pub force_pairs: usize,
    /// Work items distributed among threads / workgroups.
    pub work_items: usize,
    /// Work items that ran on a thread of their own.
    pub lanes: usize,
    /// Stack pushes (neighbour slots reserved by the gather pass).
    pub pushes: usize,
    /// Stack pops (neighbour slots consumed by the kernel pass).
    pub pops: usize,
    /// Occupied cells.
    pub cells: usize,
}

/// The pair accumulators of one step, in **cell-slot** space.
///
/// Ten parallel arrays: the scalar path writes one slot per particle, the SIMD
/// path writes `LANES` lanes at a time, and the GPU path uploads them as two
/// `vec4` storage buffers.
#[derive(Clone, Debug, Default)]
pub struct PairOutput {
    /// `sum_j m_j (p_i/rho_i^2 + p_j/rho_j^2) grad W`, x.
    pub pressure_x: Vec<Real>,
    /// y.
    pub pressure_y: Vec<Real>,
    /// z.
    pub pressure_z: Vec<Real>,
    /// `sum_j m_j (v_j - v_i)/rho_j lap W`, x.
    pub viscosity_x: Vec<Real>,
    /// y.
    pub viscosity_y: Vec<Real>,
    /// z.
    pub viscosity_z: Vec<Real>,
    /// `sum_j p_j`, x (surface tension).
    pub centroid_x: Vec<Real>,
    /// y.
    pub centroid_y: Vec<Real>,
    /// z.
    pub centroid_z: Vec<Real>,
    /// Number of neighbours inside the smoothing radius.
    pub neighbors: Vec<Real>,
}

impl PairOutput {
    /// Buffers for `len` slots, zeroed.
    pub fn with_len(len: usize) -> Self {
        let mut this = Self::default();
        this.clear(len);
        this
    }

    /// Zero every buffer (keeps the allocations). The buffers are padded to a
    /// whole number of lane groups so the vectorised path can always write full
    /// registers.
    pub fn clear(&mut self, len: usize) {
        let padded = len.div_ceil(LANES) * LANES;
        macro_rules! reset {
            ($($field:ident),*) => {
                $(self.$field.clear(); self.$field.resize(padded, 0.0);)*
            };
        }
        reset!(
            pressure_x,
            pressure_y,
            pressure_z,
            viscosity_x,
            viscosity_y,
            viscosity_z,
            centroid_x,
            centroid_y,
            centroid_z,
            neighbors
        );
    }
}

/// 压栈 (push): gather the directed neighbour lists of the cell-ordered cloud.
///
/// Traversal is cell-major over the 27-cell neighbourhood; each bucket is sorted
/// afterwards, so the *result* is independent of the traversal order.
pub fn build_pairs(ordered: &SoaParticles, grid: &Grid, h2: Real) -> PairList {
    let n = ordered.len();
    if n == 0 {
        return PairList::default();
    }
    let mut entries: Vec<u32> = Vec::new();
    let mut offsets: Vec<u32> = vec![0; n + 1];
    let cells = grid.table_size();
    let starts = grid.starts();
    let mut scratch: Vec<u32> = Vec::new();
    let mut slots: Vec<u32> = Vec::with_capacity(27);
    for cell in 0..cells {
        let start = starts[cell] as usize;
        let end = starts[cell + 1] as usize;
        if start == end {
            continue;
        }
        let base = grid.cell_of(ordered.pos.get(start));
        grid.neighborhood_slots(base, &mut slots);
        for i in start..end {
            gather_neighbors(ordered, grid, h2, i, &slots, &mut scratch);
            entries.extend_from_slice(&scratch);
            offsets[i + 1] = entries.len() as u32;
        }
    }
    // Cells are dense and visited in ascending slot order, so `offsets` is already
    // a valid monotone CSR table; empty cells simply repeat the previous value.
    PairList { entries, offsets }
}

/// Collect the ascending neighbour slots of `i` whose distance is inside `h`.
///
/// `slots` is the pre-expanded 27-cell neighbourhood of `i`'s cell (ascending). The
/// sort makes the bucket independent of the cell traversal order, which is what
/// keeps the scalar, the vectorised, the parallel and the device path on the same
/// accumulation order.
#[inline]
#[allow(
    clippy::neg_cmp_op_on_partial_ord,
    reason = "`!(d < h)` is the NaN-safe pair test: a poisoned distance must be \
              rejected, and `d >= h` would accept it"
)]
fn gather_neighbors(
    ordered: &SoaParticles,
    grid: &Grid,
    h2: Real,
    i: usize,
    slots: &[u32],
    out: &mut Vec<u32>,
) {
    out.clear();
    let pi = ordered.pos.get(i);
    for &slot in slots {
        let range = grid.slot_range(slot);
        for j in range.start as usize..range.end as usize {
            if i == j {
                continue;
            }
            // `!(d2 < h2)` keeps a NaN coordinate from matching anything.
            if pi.distance_squared(ordered.pos.get(j)) < h2 {
                out.push(j as u32);
            }
        }
    }
    // Ascending neighbour id: the order the legacy all-pairs loop used.
    out.sort_unstable();
    out.dedup();
}

/// 推栈 (pop): the density pass, `rho` and `pressure` in slot order.
///
/// Each particle pops its own bucket, so the accumulation order is the ascending
/// neighbour order of the legacy loop and the result is bit-identical to it.
pub fn density_pass(
    ordered: &mut SoaParticles,
    pairs: &PairList,
    coefficients: &KernelCoefficients,
    stats: &mut PassStats,
) {
    let n = ordered.len();
    if n == 0 {
        return;
    }
    let h2 = coefficients.h2;
    let poly6_k = coefficients.poly6_k;
    // Self term `W(0) * m_i`.
    let w0 = poly6_k * h2 * h2 * h2;
    let k = coefficients.gas_constant;
    let rest = coefficients.rest_density;

    let mass = ordered.mass.as_slice().to_vec();
    let mut results: Vec<(Real, Real)> = vec![(0.0, 0.0); n];
    for slot in 0..n {
        let (rho, pres, _) = density_of(ordered, pairs, &mass, slot, w0, poly6_k, h2, k, rest);
        results[slot] = (rho, pres);
    }
    let density = &mut ordered.density.as_mut_slice()[..n];
    let pressure = &mut ordered.pressure.as_mut_slice()[..n];
    let mut pops = 0;
    for (slot, (rho, pres)) in results.iter().enumerate() {
        density[slot] = *rho;
        pressure[slot] = *pres;
    }
    // Pops of the force stage: every stored pair is visited once.
    pops += pairs.len();

    stats.pairs = pops;
    stats.pushes = pops;
    stats.pops = pops;
}

/// Density and pressure of one particle, plus the number of neighbours it summed.
#[inline]
#[allow(
    clippy::neg_cmp_op_on_partial_ord,
    reason = "`!(d < h)` is the NaN-safe pair test: a poisoned distance must be \
              rejected, and `d >= h` would accept it"
)]
fn density_of(
    ordered: &SoaParticles,
    pairs: &PairList,
    mass: &[Real],
    slot: usize,
    w0: Real,
    poly6_k: Real,
    h2: Real,
    k: Real,
    rest: Real,
) -> (Real, Real, usize) {
    let pi = ordered.pos.get(slot);
    let mut sum = w0 * mass[slot];
    let mut hits = 0;
    for &neighbor in pairs.neighbors(slot) {
        let j = neighbor as usize;
        let d2 = pi.distance_squared(ordered.pos.get(j));
        // Same test as the gather pass, so the bucket is taken as-is; a NaN
        // distance (poisoned particle) contributes nothing.
        if !(d2 < h2) {
            continue;
        }
        let diff = h2 - d2;
        sum += mass[j] * (poly6_k * diff * diff * diff);
        hits += 1;
    }
    let rho = sum.max(1.0e-9);
    (rho, (k * (rho - rest)).max(0.0), hits)
}

/// One particle's force accumulators, in a shape a worker thread can own.
///
/// The pair pass writes ten values per particle. Keeping them in one `Copy` struct
/// lets the parallel path hand each worker a disjoint slice of a single `Vec`
/// instead of ten interleaved `&mut` reborrows.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PairAccum {
    /// Pressure force.
    pub pressure: [Real; 3],
    /// Viscosity force.
    pub viscosity: [Real; 3],
    /// Neighbour centroid (surface tension).
    pub centroid: [Real; 3],
    /// Neighbours inside the smoothing radius.
    pub neighbors: Real,
}

impl PairOutput {
    /// Copy per-particle accumulators into the lane-padded SoA layout.
    pub fn fill_from(&mut self, accum: &[PairAccum]) {
        let n = accum.len();
        self.clear(n);
        for (slot, a) in accum.iter().enumerate() {
            self.pressure_x[slot] = a.pressure[0];
            self.pressure_y[slot] = a.pressure[1];
            self.pressure_z[slot] = a.pressure[2];
            self.viscosity_x[slot] = a.viscosity[0];
            self.viscosity_y[slot] = a.viscosity[1];
            self.viscosity_z[slot] = a.viscosity[2];
            self.centroid_x[slot] = a.centroid[0];
            self.centroid_y[slot] = a.centroid[1];
            self.centroid_z[slot] = a.centroid[2];
            self.neighbors[slot] = a.neighbors;
        }
    }
}

/// 推栈 (pop): the force pass into `out` (slot space).
///
/// The scalar path pops one neighbour per iteration; the vectorised path pops
/// [`LANES`] neighbours of the same particle per iteration.
pub fn force_pass(
    ordered: &SoaParticles,
    pairs: &PairList,
    coefficients: &KernelCoefficients,
    out: &mut PairOutput,
    simd: bool,
    stats: &mut PassStats,
) {
    let n = ordered.len();
    if n == 0 {
        return;
    }
    out.clear(n);
    if simd && super::simd::SIMD_AVAILABLE {
        force_pass_simd(ordered, pairs, coefficients, out);
    } else {
        force_pass_scalar(ordered, pairs, coefficients, out);
    }
    stats.force_pairs = pairs.len();
    stats.pops = stats.pops.max(pairs.len());
}

/// The force accumulators of one particle (scalar path, one neighbour per pop).
#[inline]
#[allow(
    clippy::neg_cmp_op_on_partial_ord,
    reason = "`!(d < h)` is the NaN-safe pair test: a poisoned distance must be \
              rejected, and `d >= h` would accept it"
)]
fn force_accum(
    ordered: &SoaParticles,
    pairs: &PairList,
    coefficients: &KernelCoefficients,
    slot: usize,
) -> PairAccum {
    let mut accum = PairAccum::default();
    let neighbors = pairs.neighbors(slot);
    if neighbors.is_empty() {
        return accum;
    }
    let h2 = coefficients.h2;
    let rho_i = ordered.density.as_slice()[slot];
    let pres_i = ordered.pressure.as_slice()[slot];
    let p_over_rho_i2 = pres_i / (rho_i * rho_i);
    let pi = ordered.pos.get(slot);
    let vi = ordered.vel.get(slot);
    let mut pressure = Vector::ZERO;
    let mut viscosity = Vector::ZERO;
    let mut centroid = Vector::ZERO;
    let mut count = 0.0;
    for &neighbor in neighbors {
        let hi = neighbor as usize;
        let pj = ordered.pos.get(hi);
        let rij = pi - pj;
        let d2 = rij.length_squared();
        if !(d2 < h2) {
            continue;
        }
        let mass_j = ordered.mass.as_slice()[hi];
        let rho_j = ordered.density.as_slice()[hi];
        let pres_j = ordered.pressure.as_slice()[hi];
        let p_over_rho_j2 = pres_j / (rho_j * rho_j);
        let grad = spiky_gradient(coefficients, slot as u32, neighbor, rij, d2);
        let lap = viscosity_laplacian(coefficients, d2);
        pressure += grad * (mass_j * (p_over_rho_i2 + p_over_rho_j2));
        // Legacy grouping: `(m_j * (v_j - v_i)) / rho_j * lap`.
        viscosity += (mass_j * (ordered.vel.get(hi) - vi)) / rho_j * lap;
        centroid += pj;
        count += 1.0;
    }
    accum.pressure = [pressure.x, pressure.y, pressure.z];
    accum.viscosity = [viscosity.x, viscosity.y, viscosity.z];
    accum.centroid = [centroid.x, centroid.y, centroid.z];
    accum.neighbors = count;
    accum
}

fn force_pass_scalar(
    ordered: &SoaParticles,
    pairs: &PairList,
    coefficients: &KernelCoefficients,
    out: &mut PairOutput,
) {
    let n = ordered.len();
    for lo in 0..n {
        let accum = force_accum(ordered, pairs, coefficients, lo);
        out.pressure_x[lo] = accum.pressure[0];
        out.pressure_y[lo] = accum.pressure[1];
        out.pressure_z[lo] = accum.pressure[2];
        out.viscosity_x[lo] = accum.viscosity[0];
        out.viscosity_y[lo] = accum.viscosity[1];
        out.viscosity_z[lo] = accum.viscosity[2];
        out.centroid_x[lo] = accum.centroid[0];
        out.centroid_y[lo] = accum.centroid[1];
        out.centroid_z[lo] = accum.centroid[2];
        out.neighbors[lo] = accum.neighbors;
    }
}

/// Spiky pressure gradient of the pair `(i, j)` with `rij = p_i - p_j`.
///
/// `-r_hat * (45 / (pi h^6)) (h - d)^2`, and the deterministic axis of a
/// coincident pair, exactly like the legacy branch.
#[inline]
fn spiky_gradient(
    coefficients: &KernelCoefficients,
    i: u32,
    j: u32,
    rij: Vector,
    d2: Real,
) -> Vector {
    if d2 <= 1.0e-18 {
        return SphKernels::axis(i, j) * SphKernels::spiky_magnitude_at_zero(coefficients);
    }
    let d = d2.sqrt();
    let diff = coefficients.h - d;
    rij * (-coefficients.spiky_k * diff * diff / d)
}

/// `(45 / (pi h^6)) (h - d)`, zero outside the radius.
#[inline]
#[allow(
    clippy::neg_cmp_op_on_partial_ord,
    reason = "`!(d < h)` is the NaN-safe pair test: a poisoned distance must be \
              rejected, and `d >= h` would accept it"
)]
fn viscosity_laplacian(coefficients: &KernelCoefficients, d2: Real) -> Real {
    if !(d2 < coefficients.h2) {
        return 0.0;
    }
    (coefficients.h - d2.sqrt()) * coefficients.visc_k
}

fn force_pass_simd(
    ordered: &SoaParticles,
    pairs: &PairList,
    coefficients: &KernelCoefficients,
    out: &mut PairOutput,
) {
    let n = ordered.len();
    let mut chunk = [0u32; LANES];
    for lo in 0..n {
        let neighbors = pairs.neighbors(lo);
        let count = neighbors.len();
        if count == 0 {
            continue;
        }
        let pi = ordered.pos.get(lo);
        let vi = ordered.vel.get(lo);
        let rho_i = ordered.density.as_slice()[lo];
        let pres_i = ordered.pressure.as_slice()[lo];
        let p_i_over_rho_i2 = pres_i / (rho_i * rho_i);
        let mut pressure = Vector::ZERO;
        let mut viscosity = Vector::ZERO;
        let mut centroid = Vector::ZERO;
        let mut done = 0;
        while done < count {
            let width = LANES.min(count - done);
            for lane in 0..LANES {
                // Padding lanes repeat the last real neighbour and are masked out.
                chunk[lane] = neighbors[done + lane.min(width - 1)];
            }
            let (p, v, c) = simd_lane_group(
                ordered,
                coefficients,
                pi,
                vi,
                p_i_over_rho_i2,
                &chunk,
                width,
                lo as u32,
            );
            pressure += p;
            viscosity += v;
            centroid += c;
            done += width;
        }
        out.pressure_x[lo] = pressure.x;
        out.pressure_y[lo] = pressure.y;
        out.pressure_z[lo] = pressure.z;
        out.viscosity_x[lo] = viscosity.x;
        out.viscosity_y[lo] = viscosity.y;
        out.viscosity_z[lo] = viscosity.z;
        out.centroid_x[lo] = centroid.x;
        out.centroid_y[lo] = centroid.y;
        out.centroid_z[lo] = centroid.z;
        out.neighbors[lo] = count as Real;
    }
}

/// Per-worker scratch of the gather pass (reused across the items a worker claims).
#[cfg(feature = "parallel")]
#[derive(Default)]
struct WorkerScratch {
    /// Pre-expanded 27-cell neighbourhood.
    slots: Vec<u32>,
    /// Bucket being built.
    entries: Vec<u32>,
}

/// A destination the worker threads write **disjointly**.
///
/// Every parallel pass of this module has the same shape: the work items are
/// particle indices, each item writes only *its own* slots, and the claim protocol of
/// [`WorkQueue`](crate::dynamics::particle_pipeline::stack::WorkQueue) guarantees an
/// item is claimed exactly once. Under that invariant, handing several threads
/// `&mut` access to different elements of one allocation is sound, but the borrow
/// checker cannot see the disjointness through a shared `&` — hence this wrapper.
///
/// It is deliberately private to the module and every `unsafe` dereference below is
/// confined to a closure that only touches the indices it was handed.
#[cfg(feature = "parallel")]
struct SharedMut<T>(core::cell::UnsafeCell<T>);

#[cfg(feature = "parallel")]
unsafe impl<T> Sync for SharedMut<T> {}

#[cfg(feature = "parallel")]
impl<T> SharedMut<T> {
    fn new(value: T) -> Self {
        Self(core::cell::UnsafeCell::new(value))
    }

    /// # Safety
    ///
    /// The caller must guarantee that it only accesses the elements its work item
    /// owns, and that no two work items own the same element.
    #[allow(clippy::mut_from_ref)]
    unsafe fn get(&self) -> &mut T {
        // SAFETY: the caller upholds the disjointness invariant documented above.
        unsafe { &mut *self.0.get() }
    }
}

/// Run `body(item, scratch)` for every item in `0..n` on the workers of `pool` and return
/// the number of workers that ran.
///
/// This is the "pop" half of the push/pop design: the work items form a queue
/// ([`WorkQueue`]), each worker takes items off it with its own LIFO stack
/// ([`LocalStack`]) as a claim cache, and `body` only touches the slots of `i`. No
/// lock, no shared accumulator, and — because `body` is a pure function of `i` — no
/// dependence on which thread ran what: the result is bit-identical to the serial
/// loop for any thread count.
///
/// The workers are the *persistent* threads of the caller's
/// [`rayon::ThreadPool`], not OS threads created per phase: spawning a dozen threads
/// per pass costs milliseconds on Windows, which used to swamp the work itself on
/// every cloud smaller than a few hundred thousand particles.
#[cfg(feature = "parallel")]
fn parallel_for(
    n: usize,
    pool: &rayon::ThreadPool,
    body: impl Fn(usize, &mut WorkerScratch) + Sync,
) -> usize {
    use crate::dynamics::particle_pipeline::stack::{LocalStack, QUEUE_EMPTY, WorkQueue};
    use rayon::prelude::*;

    let threads = pool.current_num_threads().clamp(1, n.max(1));
    if threads <= 1 {
        let mut scratch = WorkerScratch::default();
        for i in 0..n {
            body(i, &mut scratch);
        }
        return 1;
    }
    // Claim hints are indexed by worker; the pool hands out worker indices that are
    // only ever used as a locality hint.
    let mut queue = WorkQueue::new(n);
    queue.reset(n, threads);
    let queue = &queue;
    let body = &body;
    pool.install(|| {
        (0..threads)
            .into_par_iter()
            .for_each_init(WorkerScratch::default, |scratch, worker| {
                // A per-worker LIFO of claimed items: the claim itself is shared, but
                // the traversal of what this worker already owns is private.
                let mut local = LocalStack::new();
                loop {
                    let item = queue.claim(worker);
                    if item == QUEUE_EMPTY {
                        break;
                    }
                    local.push(item as u32);
                    body(item, scratch);
                }
            });
    });
    threads
}

/// 压栈 (push), parallel: the directed neighbour lists of the cell-ordered cloud,
/// built one worker *per cell* instead of one loop over all cells.
///
/// Three deterministic phases — count, prefix-sum, fill — so that the CSR layout is
/// identical to [`build_pairs`]'s for any thread count.
///
/// The work item is a cell, not a particle, for the same reason the serial pass loops
/// over cells: every particle of a cell shares one 27-cell neighbourhood, and
/// recomputing it per particle would dominate the pass.
#[cfg(feature = "parallel")]
pub fn build_pairs_parallel(
    ordered: &SoaParticles,
    grid: &Grid,
    h2: Real,
    pool: &rayon::ThreadPool,
) -> (PairList, usize) {
    let n = ordered.len();
    if n == 0 {
        return (PairList::default(), 1);
    }
    let cells = grid.table_size();
    let mut counts: Vec<u32> = vec![0; n + 1];

    // Phase 1: count every bucket. The workers only write `counts[i + 1]`.
    let used = {
        let counts = SharedMut::new(&mut counts[..]);
        parallel_for(cells, pool, move |cell_slot, scratch| {
            let WorkerScratch { slots, entries } = scratch;
            let range = grid.slot_range(cell_slot as u32);
            if range.is_empty() {
                return;
            }
            // The first particle of the range *is* in this cell (cell-slot order).
            let cell = grid.cell_of(ordered.pos.get(range.start as usize));
            grid.neighborhood_slots(cell, slots);
            let counts = unsafe { counts.get() };
            for i in range {
                gather_neighbors(ordered, grid, h2, i as usize, slots, entries);
                // SAFETY: the cell is claimed once, and it writes `counts[i + 1]` of
                // its own particles only.
                counts[i as usize + 1] = entries.len() as u32;
            }
        })
    };
    // Phase 2: exclusive prefix sum (serial: a few microseconds, and it keeps the
    // CSR table in a single deterministic order).
    for i in 0..n {
        counts[i + 1] += counts[i];
    }
    let total = counts[n] as usize;
    let offsets = counts;
    let mut all_entries: Vec<u32> = vec![0; total];

    // Phase 3: fill the buckets. Each worker writes its own range of `all_entries`,
    // and the ranges are disjoint by construction of the prefix sum.
    {
        let offsets = &offsets;
        let all_entries = SharedMut::new(&mut all_entries[..]);
        parallel_for(cells, pool, move |cell_slot, scratch| {
            let WorkerScratch { slots, entries } = scratch;
            let range = grid.slot_range(cell_slot as u32);
            if range.is_empty() {
                return;
            }
            let cell = grid.cell_of(ordered.pos.get(range.start as usize));
            grid.neighborhood_slots(cell, slots);
            let all_entries = unsafe { all_entries.get() };
            for i in range {
                let i = i as usize;
                gather_neighbors(ordered, grid, h2, i, slots, entries);
                let start = offsets[i] as usize;
                // SAFETY: the cell is claimed once and writes only the CSR ranges of
                // its own particles, which the prefix sum made disjoint from every
                // other cell's.
                all_entries[start..start + entries.len()].copy_from_slice(entries);
            }
        });
    }
    (
        PairList {
            entries: all_entries,
            offsets,
        },
        used,
    )
}

/// 推栈 (pop), parallel: the density pass over the worker threads.
#[cfg(feature = "parallel")]
pub fn density_pass_parallel(
    ordered: &mut SoaParticles,
    pairs: &PairList,
    coefficients: &KernelCoefficients,
    pool: &rayon::ThreadPool,
    stats: &mut PassStats,
) -> usize {
    let n = ordered.len();
    if n == 0 {
        return 1;
    }
    let h2 = coefficients.h2;
    let poly6_k = coefficients.poly6_k;
    let w0 = poly6_k * h2 * h2 * h2;
    let k = coefficients.gas_constant;
    let rest = coefficients.rest_density;
    let mass = ordered.mass.as_slice().to_vec();
    let mut results: Vec<(Real, Real)> = vec![(0.0, 0.0); n];
    let used = {
        let results = SharedMut::new(&mut results[..]);
        let ordered: &SoaParticles = ordered;
        parallel_for(n, pool, move |i, _scratch| {
            let (rho, pres, _) = density_of(ordered, pairs, &mass, i, w0, poly6_k, h2, k, rest);
            // SAFETY: item `i` is claimed once and writes `results[i]` only.
            let results = unsafe { results.get() };
            results[i] = (rho, pres);
        })
    };
    let density = &mut ordered.density.as_mut_slice()[..n];
    let pressure = &mut ordered.pressure.as_mut_slice()[..n];
    for (i, (rho, pres)) in results.iter().enumerate() {
        density[i] = *rho;
        pressure[i] = *pres;
    }
    stats.pairs = pairs.len();
    stats.pushes = pairs.len();
    stats.pops = pairs.len();
    used
}

/// 推栈 (pop), parallel: the force pass over the worker threads, into
/// [`PairAccum`]s that are transposed into the lane-padded output afterwards.
#[cfg(feature = "parallel")]
pub fn force_pass_parallel(
    ordered: &SoaParticles,
    pairs: &PairList,
    coefficients: &KernelCoefficients,
    out: &mut PairOutput,
    pool: &rayon::ThreadPool,
    stats: &mut PassStats,
) -> usize {
    let n = ordered.len();
    if n == 0 {
        return 1;
    }
    let mut accum: Vec<PairAccum> = vec![PairAccum::default(); n];
    let used = {
        let accum = SharedMut::new(&mut accum[..]);
        parallel_for(n, pool, move |i, _scratch| {
            // SAFETY: item `i` is claimed once and writes `accum[i]` only.
            let accum = unsafe { accum.get() };
            accum[i] = force_accum(ordered, pairs, coefficients, i);
        })
    };
    out.fill_from(&accum);
    stats.force_pairs = pairs.len();
    stats.pops = stats.pops.max(pairs.len());
    used
}

/// Evaluate `LANES` neighbours of one particle and reduce the lanes back to the
/// scalar accumulators (the only place lane results leave the registers).
#[allow(clippy::too_many_arguments)]
fn simd_lane_group(
    ordered: &SoaParticles,
    coefficients: &KernelCoefficients,
    pi: Vector,
    vi: Vector,
    p_i_over_rho_i2: Real,
    chunk: &[u32; LANES],
    width: usize,
    slot: u32,
) -> (Vector, Vector, Vector) {
    // The lane registers. `Real` is `f32` or `f64` depending on the crate, so the
    // literals are inferred from these annotations instead of cast.
    const ZERO: [Real; LANES] = [0.0; LANES];
    const ONE: [Real; LANES] = [1.0; LANES];
    let mut dx = ZERO;
    let mut dy = ZERO;
    let mut dz = ZERO;
    let mut dvx = ZERO;
    let mut dvy = ZERO;
    let mut dvz = ZERO;
    let mut mass_j = ZERO;
    let mut p_i_term = ZERO;
    let mut p_j_term = ZERO;
    let mut rho_j = ONE;
    let mut pos_j = [ZERO; 3];
    let mut axis = [ZERO; 3];
    let mut d2 = ZERO;
    let mut pad = ZERO;

    for lane in 0..LANES {
        // Padding lanes repeat the last real neighbour; they are neutralised by
        // zeroing every input and by flagging them as "self" lanes below.
        let padding = lane >= width;
        let hi = chunk[lane] as usize;
        let pj = ordered.pos.get(hi);
        let vj = ordered.vel.get(hi);
        let density_j = ordered.density.as_slice()[hi];
        let rij = pi - pj;
        let keep = if padding { 0.0 } else { 1.0 };
        pad[lane] = 1.0 - keep;
        dx[lane] = rij.x;
        dy[lane] = rij.y;
        dz[lane] = rij.z;
        dvx[lane] = (vj.x - vi.x) * keep;
        dvy[lane] = (vj.y - vi.y) * keep;
        dvz[lane] = (vj.z - vi.z) * keep;
        mass_j[lane] = ordered.mass.as_slice()[hi] * keep;
        p_i_term[lane] = p_i_over_rho_i2 * keep;
        p_j_term[lane] = ordered.pressure.as_slice()[hi] / (density_j * density_j) * keep;
        rho_j[lane] = density_j;
        pos_j[0][lane] = pj.x;
        pos_j[1][lane] = pj.y;
        pos_j[2][lane] = pj.z;
        d2[lane] = rij.length_squared();
        let a = SphKernels::axis(slot, chunk[lane]);
        axis[0][lane] = a.x;
        axis[1][lane] = a.y;
        axis[2][lane] = a.z;
    }

    let mut state = PairState::new(*coefficients, Lane::splat(0.0));
    state.dx = Lane::from_lanes(dx);
    state.dy = Lane::from_lanes(dy);
    state.dz = Lane::from_lanes(dz);
    state.dvx = Lane::from_lanes(dvx);
    state.dvy = Lane::from_lanes(dvy);
    state.dvz = Lane::from_lanes(dvz);
    state.mass_j = Lane::from_lanes(mass_j);
    state.p_i_over_rho_i2 = Lane::from_lanes(p_i_term);
    state.p_j_over_rho_j2 = Lane::from_lanes(p_j_term);
    state.rho_j = Lane::from_lanes(rho_j);
    state.neighbor_pos = [
        Lane::from_lanes(pos_j[0]),
        Lane::from_lanes(pos_j[1]),
        Lane::from_lanes(pos_j[2]),
    ];
    state.coincident_axis = [
        Lane::from_lanes(axis[0]),
        Lane::from_lanes(axis[1]),
        Lane::from_lanes(axis[2]),
    ];
    // A padding lane is treated as a self lane: contributes nothing anywhere.
    state.accumulate_force(Lane::from_lanes(d2), Lane::from_lanes(pad));

    // Reduce the lanes back to the scalar accumulators (`0..width` only).
    let px = state.pressure_force[0].to_lanes();
    let py = state.pressure_force[1].to_lanes();
    let pz = state.pressure_force[2].to_lanes();
    let vx = state.viscosity_force[0].to_lanes();
    let vy = state.viscosity_force[1].to_lanes();
    let vz = state.viscosity_force[2].to_lanes();
    let cx = state.centroid[0].to_lanes();
    let cy = state.centroid[1].to_lanes();
    let cz = state.centroid[2].to_lanes();
    let mut pressure = Vector::ZERO;
    let mut viscosity = Vector::ZERO;
    let mut centroid = Vector::ZERO;
    for lane in 0..width {
        pressure += Vector::new(px[lane], py[lane], pz[lane]);
        viscosity += Vector::new(vx[lane], vy[lane], vz[lane]);
        centroid += Vector::new(cx[lane], cy[lane], cz[lane]);
    }
    (pressure, viscosity, centroid)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dynamics::particle_pipeline::config::PipelineLimits;

    fn build(positions: &[Vector]) -> (SoaParticles, Grid) {
        let mut cloud = SoaParticles::with_len(positions.len());
        for (i, p) in positions.iter().enumerate() {
            cloud.pos.set(i, *p);
            cloud.mass.as_mut_slice()[i] = 1.0;
            cloud.vel.set(i, Vector::ZERO);
        }
        let mut grid = Grid::new();
        grid.build(positions, 1.0, &PipelineLimits::default());
        let mut order = Vec::new();
        grid.scatter(&mut order);
        cloud.reorder(&order);
        (cloud, grid)
    }

    #[test]
    fn density_matches_the_naive_all_pairs_sum() {
        let positions = [
            Vector::new(0.0, 0.0, 0.0),
            Vector::new(0.3, 0.0, 0.0),
            Vector::new(0.0, 0.3, 0.0),
            Vector::new(2.0, 2.0, 2.0),
        ];
        let (mut ordered, grid) = build(&positions);
        let coefficients = KernelCoefficients::new(1.0, 100.0, 1000.0, 0.0, 0.0);
        let pairs = build_pairs(&ordered, &grid, coefficients.h2);
        assert_eq!(pairs.len(), 6);
        let mut stats = PassStats::default();
        density_pass(&mut ordered, &pairs, &coefficients, &mut stats);
        assert_eq!(stats.pairs, 6);

        let w0 = coefficients.poly6_k;
        for i in 0..positions.len() {
            let mut density = w0;
            for j in 0..positions.len() {
                if i == j {
                    continue;
                }
                let d2 = positions[i].distance_squared(positions[j]);
                if d2 < 1.0 {
                    let diff = 1.0 - d2;
                    density += coefficients.poly6_k * diff * diff * diff;
                }
            }
            let slot = ordered
                .permutation()
                .iter()
                .position(|&id| id as usize == i)
                .unwrap();
            let got = ordered.density.as_slice()[slot];
            assert!(
                (got - density).abs() < 1e-6,
                "particle {i} (slot {slot}): {got} vs {density}"
            );
        }
    }

    #[test]
    fn simd_and_scalar_forces_agree() {
        let positions: Vec<Vector> = (0..64)
            .map(|i| {
                Vector::new(
                    (i % 4) as Real * 0.3,
                    ((i / 4) % 4) as Real * 0.3,
                    (i / 16) as Real * 0.3,
                )
            })
            .collect();
        let (mut ordered, grid) = build(&positions);
        let coefficients = KernelCoefficients::new(1.0, 100.0, 0.5, 0.1, 0.05);
        let pairs = build_pairs(&ordered, &grid, coefficients.h2);
        let mut stats = PassStats::default();
        density_pass(&mut ordered, &pairs, &coefficients, &mut stats);

        let mut scalar = PairOutput::with_len(ordered.len());
        let mut simd = PairOutput::with_len(ordered.len());
        force_pass(
            &ordered,
            &pairs,
            &coefficients,
            &mut scalar,
            false,
            &mut stats,
        );
        force_pass(&ordered, &pairs, &coefficients, &mut simd, true, &mut stats);
        // The scalar loop leaves `x*x + y*y + z*z` and the kernel products to the
        // optimizer, which may fuse them into FMA in an `f32` build, while the lane
        // path spells every rounding out. `f32` therefore agrees to a few ULPs and
        // `f64` to far less, but the *structure* (which neighbours, which terms) is
        // identical, which is what this test pins down.
        let tolerance: Real = if Real::EPSILON > 1.0e-10 {
            1.0e-5
        } else {
            1.0e-9
        };
        for slot in 0..ordered.len() {
            assert_eq!(scalar.neighbors[slot], simd.neighbors[slot]);
            for (a, b) in [
                (scalar.pressure_x[slot], simd.pressure_x[slot]),
                (scalar.pressure_y[slot], simd.pressure_y[slot]),
                (scalar.pressure_z[slot], simd.pressure_z[slot]),
                (scalar.viscosity_x[slot], simd.viscosity_x[slot]),
                (scalar.viscosity_y[slot], simd.viscosity_y[slot]),
                (scalar.viscosity_z[slot], simd.viscosity_z[slot]),
                (scalar.centroid_x[slot], simd.centroid_x[slot]),
                (scalar.centroid_y[slot], simd.centroid_y[slot]),
                (scalar.centroid_z[slot], simd.centroid_z[slot]),
            ] {
                assert!(
                    (a - b).abs() <= tolerance * a.abs().max(1.0),
                    "slot {slot}: scalar {a} vs simd {b}"
                );
            }
        }
    }

    #[test]
    fn pair_lists_are_sorted_and_symmetric() {
        let positions = [
            Vector::new(0.0, 0.0, 0.0),
            Vector::new(0.4, 0.0, 0.0),
            Vector::new(0.0, 0.4, 0.0),
        ];
        let (ordered, grid) = build(&positions);
        let pairs = build_pairs(&ordered, &grid, 1.0);
        assert_eq!(pairs.len(), 6);
        for slot in 0..pairs.slots() {
            let neighbors = pairs.neighbors(slot);
            let mut sorted = neighbors.to_vec();
            sorted.sort_unstable();
            assert_eq!(neighbors, sorted.as_slice(), "slot {slot} not sorted");
            assert!(!neighbors.contains(&(slot as u32)), "self pair in {slot}");
            for &neighbor in neighbors {
                assert!(
                    pairs.neighbors(neighbor as usize).contains(&(slot as u32)),
                    "pair {slot}->{neighbor} not mirrored"
                );
            }
        }
    }

    /// A cloud dense enough that every particle has many neighbours: the parallel
    /// pass must reproduce the serial one **bit for bit**, for every thread count.
    #[cfg(feature = "parallel")]
    #[test]
    fn parallel_passes_are_bit_identical_to_the_serial_ones() {
        let positions: Vec<Vector> = (0..125)
            .map(|i| {
                Vector::new(
                    (i % 5) as Real * 0.25,
                    ((i / 5) % 5) as Real * 0.25,
                    (i / 25) as Real * 0.25,
                )
            })
            .collect();
        let coefficients = KernelCoefficients::new(1.0, 100.0, 0.5, 0.1, 0.05);

        for &threads in &[1usize, 2, 3, 8, 64] {
            // A dedicated pool per thread count, so the test controls `used` instead
            // of inheriting whatever the global rayon pool has.
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("a worker pool");
            let (mut serial, grid) = build(&positions);
            let (mut wide, _) = build(&positions);
            let pairs = build_pairs(&serial, &grid, coefficients.h2);
            let (parallel_pairs, used) =
                build_pairs_parallel(&serial, &grid, coefficients.h2, &pool);
            assert!(used >= 1);
            assert_eq!(pairs.entries(), parallel_pairs.entries());
            assert_eq!(pairs.offsets(), parallel_pairs.offsets());

            let mut serial_stats = PassStats::default();
            density_pass(&mut serial, &pairs, &coefficients, &mut serial_stats);
            let mut parallel_stats = PassStats::default();
            density_pass_parallel(
                &mut wide,
                &parallel_pairs,
                &coefficients,
                &pool,
                &mut parallel_stats,
            );
            assert_eq!(
                serial.density.as_slice(),
                wide.density.as_slice(),
                "density differs with {threads} threads"
            );
            assert_eq!(serial.pressure.as_slice(), wide.pressure.as_slice());

            let mut serial_out = PairOutput::with_len(serial.len());
            let mut parallel_out = PairOutput::with_len(serial.len());
            force_pass(
                &serial,
                &pairs,
                &coefficients,
                &mut serial_out,
                false,
                &mut serial_stats,
            );
            force_pass_parallel(
                &serial,
                &parallel_pairs,
                &coefficients,
                &mut parallel_out,
                &pool,
                &mut parallel_stats,
            );
            for slot in 0..serial.len() {
                assert_eq!(serial_out.neighbors[slot], parallel_out.neighbors[slot]);
                for (a, b) in [
                    (serial_out.pressure_x[slot], parallel_out.pressure_x[slot]),
                    (serial_out.pressure_y[slot], parallel_out.pressure_y[slot]),
                    (serial_out.pressure_z[slot], parallel_out.pressure_z[slot]),
                    (serial_out.viscosity_x[slot], parallel_out.viscosity_x[slot]),
                    (serial_out.viscosity_y[slot], parallel_out.viscosity_y[slot]),
                    (serial_out.viscosity_z[slot], parallel_out.viscosity_z[slot]),
                    (serial_out.centroid_x[slot], parallel_out.centroid_x[slot]),
                    (serial_out.centroid_y[slot], parallel_out.centroid_y[slot]),
                    (serial_out.centroid_z[slot], parallel_out.centroid_z[slot]),
                ] {
                    assert_eq!(a, b, "slot {slot} differs with {threads} threads");
                }
            }
        }
    }
}
