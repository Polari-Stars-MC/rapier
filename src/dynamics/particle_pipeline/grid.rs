//! Uniform grid: the 3D→1D flattening the streaming passes run on.
//!
//! # The flattening
//!
//! A particle cloud has no intrinsic order; the SPH kernels only need "everything
//! within `h`". The grid turns that into a **one-dimensional** order:
//!
//! 1. the step's bounding box is divided into cells of side `h`, so the
//!    neighbourhood of a particle is its own cell plus the 26 neighbours — a
//!    `3×3×3` stencil in *cell-id* space;
//! 2. every occupied cell gets a dense slot, and slots are numbered in
//!    `(x, y, z)` lexicographic order of the cell coordinates, so consecutive
//!    slots are *spatially* consecutive too (a run of slots is a slab of the
//!    world, which is what makes the streaming passes prefetch-friendly);
//! 3. the particles are *counting-sorted* by cell slot, so cell `c` owns the
//!    contiguous range `starts[c]..starts[c+1]` of the cell-ordered buffer and the
//!    force stage walks the cloud front to back.
//!
//! A hash table maps `(ix, iy, iz)` to its slot, so a lookup is O(1) during
//! construction and O(1) per pop on the CPU. The table is collision-free by
//! construction (open addressing on the full 63-bit cell key), so a cell never
//! aliases another.
//!
//! # Determinism
//!
//! Slots are a pure function of the occupied cell set, particles are placed in
//! ascending id inside each cell (a stable counting sort), and the 27-neighbour
//! stencil has a fixed order — so the flattened order, and therefore the order in
//! which the kernels see pairs, is a pure function of the input positions.

use crate::alloc_prelude::*;
use crate::math::{Real, Vector};

use super::config::PipelineLimits;
use super::index::CsrIndex;

/// Bits per axis in a packed cell coordinate (21 → ±1 048 575 cells per axis).
const CELL_BITS: u32 = 21;
/// Mask of one packed axis.
const CELL_MASK: u64 = (1 << CELL_BITS) - 1;

/// The 27 neighbour offsets of one cell, as `(dx, dy, dz)`.
///
/// The order is `z` innermost and `x` outermost, which matches the lexicographic
/// slot numbering — so popping the stencil walks the cells in ascending slot
/// order, i.e. in increasing address order of the cell-ordered buffer.
pub const NEIGHBOR_OFFSETS: [(i32, i32, i32); 27] = {
    let mut offsets = [(0i32, 0i32, 0i32); 27];
    let mut k = 0;
    let mut x = -1;
    while x <= 1 {
        let mut y = -1;
        while y <= 1 {
            let mut z = -1;
            while z <= 1 {
                offsets[k] = (x, y, z);
                k += 1;
                z += 1;
            }
            y += 1;
        }
        x += 1;
    }
    offsets
};

/// Pack cell coordinates into one sortable key.
#[inline]
fn cell_key(ix: i32, iy: i32, iz: i32) -> u64 {
    let x = (ix as i64 as u64) & CELL_MASK;
    let y = (iy as i64 as u64) & CELL_MASK;
    let z = (iz as i64 as u64) & CELL_MASK;
    (x << (2 * CELL_BITS)) | (y << CELL_BITS) | z
}

/// Unpack a cell key back into coordinates.
///
/// The documented inverse of [`cell_key`]; the debug statistics and the tests decode
/// keys with it even though no hot path needs it.
#[inline]
#[allow(dead_code)]
fn cell_coords(key: u64) -> (i32, i32, i32) {
    let x = (key >> (2 * CELL_BITS)) & CELL_MASK;
    let y = (key >> CELL_BITS) & CELL_MASK;
    let z = key & CELL_MASK;
    let sign = |v: u64| -> i32 {
        if v & (1 << (CELL_BITS - 1)) != 0 {
            (v | !CELL_MASK) as i32
        } else {
            v as i32
        }
    };
    (sign(x), sign(y), sign(z))
}

/// A uniform grid over the step's bounding box.
#[derive(Clone, Debug, Default)]
pub struct Grid {
    /// Cell side length (`== h` unless the grid had to be coarsened).
    cell_size: Real,
    /// Inverse of [`Self::cell_size`].
    inv_cell: Real,
    /// World-space origin of cell `(0, 0, 0)`.
    origin: Vector,
    /// Number of dense slots (= number of occupied cells).
    table_size: u32,
    /// `slot → start` in the slot-ordered buffer (length `table_size + 1`).
    starts: Vec<u32>,
    /// `slot → cell key` (lexicographically sorted).
    keys: Vec<u64>,
    /// Open-addressing table: `key + 1` per bucket (0 = empty).
    map_keys: Vec<u64>,
    /// Open-addressing table: slot per bucket.
    map_slots: Vec<u32>,
    /// Mask of the open-addressing tables (`size - 1`).
    map_mask: u64,
    /// Scratch: one cell key per particle.
    item_keys: Vec<u64>,
    /// Scratch: one slot per particle.
    item_slots: Vec<u32>,
}

impl Grid {
    /// An empty grid.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of dense cell slots.
    #[inline]
    pub fn table_size(&self) -> usize {
        self.table_size as usize
    }

    /// The `slot → start` table (length `table_size + 1`).
    #[inline]
    pub fn starts(&self) -> &[u32] {
        &self.starts
    }

    /// The `slot → cell key` table (lexicographically sorted).
    #[inline]
    pub fn cell_keys(&self) -> &[u64] {
        &self.keys
    }

    /// Number of occupied cells.
    #[inline]
    pub fn occupied_cells(&self) -> usize {
        self.table_size as usize
    }

    /// The world-space side of one cell.
    #[inline]
    pub fn cell_size(&self) -> Real {
        self.cell_size
    }

    /// The cell coordinates of world position `p`.
    #[inline]
    pub fn cell_of(&self, p: Vector) -> (i32, i32, i32) {
        (
            ((p.x - self.origin.x) * self.inv_cell).floor() as i32,
            ((p.y - self.origin.y) * self.inv_cell).floor() as i32,
            ((p.z - self.origin.z) * self.inv_cell).floor() as i32,
        )
    }

    /// The dense slot of cell `(ix, iy, iz)`, if it is occupied.
    #[inline]
    pub fn slot_of(&self, ix: i32, iy: i32, iz: i32) -> Option<u32> {
        let key = cell_key(ix, iy, iz) + 1;
        let mut bucket = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 24) & self.map_mask;
        loop {
            let probe = self.map_keys[bucket as usize];
            if probe == 0 {
                return None;
            }
            if probe == key {
                return Some(self.map_slots[bucket as usize]);
            }
            bucket = (bucket + 1) & self.map_mask;
        }
    }

    /// The dense slot of the cell holding `p`.
    #[inline]
    pub fn slot_at(&self, p: Vector) -> Option<u32> {
        let (ix, iy, iz) = self.cell_of(p);
        self.slot_of(ix, iy, iz)
    }

    /// The `(start, end)` range of `slot` in the slot-ordered buffer.
    #[inline]
    pub fn slot_range(&self, slot: u32) -> core::ops::Range<u32> {
        let start = self.starts[slot as usize];
        let end = self.starts[slot as usize + 1];
        start..end
    }

    /// Build the grid for `positions` (canonical order) with cell side `h`.
    ///
    /// After this, call [`Self::scatter`] to obtain the slot-ordered particle
    /// permutation.
    pub fn build(&mut self, positions: &[Vector], h: Real, limits: &PipelineLimits) {
        let n = positions.len();
        if n == 0 {
            self.clear();
            return;
        }

        // Bounding box (non-finite positions are ignored: the containment sweep
        // neutralises them and they must not poison the grid).
        let mut min = Vector::splat(Real::MAX);
        let mut max = Vector::splat(-Real::MAX);
        for p in positions {
            if !p.is_finite() {
                continue;
            }
            min = min.min(*p);
            max = max.max(*p);
        }
        if !min.is_finite() || !max.is_finite() {
            // Every position was non-finite: there is no box to bin, so bin a single
            // cell at the origin. The containment sweep of the step replaces those
            // particles with zeros anyway.
            min = Vector::ZERO;
        }

        // Coarsen the cell side until the *occupied* cell count fits the limits
        // (a cloud that exploded over a huge box must not allocate a grid per
        // cell of the box).
        let mut cell = h.max(1.0e-6);
        for _ in 0..32 {
            self.cell_size = cell;
            self.inv_cell = 1.0 / cell;
            self.origin = min;
            self.collect_cells(positions);
            if self.keys.len() <= limits.max_cells as usize {
                break;
            }
            cell *= 2.0;
        }
        self.assemble();

        // Histogram of particles per slot.
        let n_particles = positions.len();
        self.starts.clear();
        self.starts.resize(self.table_size as usize + 1, 0);
        for (i, p) in positions.iter().enumerate() {
            let slot = if p.is_finite() {
                self.slot_at(*p).unwrap_or(0)
            } else {
                0
            };
            self.item_slots[i] = slot;
            self.starts[slot as usize + 1] += 1;
        }
        for slot in 0..self.table_size as usize {
            self.starts[slot + 1] += self.starts[slot];
        }
        let _ = n_particles;
    }

    /// Reset to an empty grid.
    pub fn clear(&mut self) {
        self.cell_size = 0.0;
        self.inv_cell = 0.0;
        self.origin = Vector::ZERO;
        self.table_size = 0;
        self.starts.clear();
        self.keys.clear();
        self.map_keys.clear();
        self.map_slots.clear();
        self.map_mask = 0;
        self.item_keys.clear();
        self.item_slots.clear();
    }

    /// Collect the distinct cell keys of every position, sorted.
    fn collect_cells(&mut self, positions: &[Vector]) {
        self.item_keys.clear();
        self.item_keys.reserve(positions.len());
        for p in positions {
            let (ix, iy, iz) = if p.is_finite() {
                self.cell_of(*p)
            } else {
                (0, 0, 0)
            };
            self.item_keys.push(cell_key(ix, iy, iz));
        }
        self.keys.clear();
        self.keys.extend_from_slice(&self.item_keys);
        self.keys.sort_unstable();
        self.keys.dedup();
    }

    /// Build the key→slot open-addressing tables from the sorted key list.
    fn assemble(&mut self) {
        self.table_size = self.keys.len() as u32;
        let map_size = (self.keys.len() * 2).max(8).next_power_of_two();
        self.map_mask = (map_size - 1) as u64;
        self.map_keys.clear();
        self.map_keys.resize(map_size, 0);
        self.map_slots.clear();
        self.map_slots.resize(map_size, 0);
        for (slot, &key) in self.keys.iter().enumerate() {
            let stored = key + 1;
            let mut bucket = (stored.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 24) & self.map_mask;
            loop {
                let bucket_index = bucket as usize;
                if self.map_keys[bucket_index] == 0 {
                    self.map_keys[bucket_index] = stored;
                    self.map_slots[bucket_index] = slot as u32;
                    break;
                }
                bucket = (bucket + 1) & self.map_mask;
            }
        }
        self.item_slots.clear();
        self.item_slots.resize(self.item_keys.len(), 0);
    }

    /// Counting-sort the particles into slot order.
    ///
    /// `out[slot] = canonical particle id`, with the ids of one cell ascending.
    pub fn scatter(&mut self, out: &mut Vec<u32>) {
        out.clear();
        out.resize(self.item_keys.len(), 0);
        let mut cursor: Vec<u32> = self.starts[..self.table_size as usize].to_vec();
        for (id, &slot) in self.item_slots.iter().enumerate() {
            let at = cursor[slot as usize] as usize;
            out[at] = id as u32;
            cursor[slot as usize] += 1;
        }
    }

    /// The 27 neighbour slots of `cell`, in ascending slot order, skipping empty
    /// cells.
    pub fn neighborhood_slots(&self, cell: (i32, i32, i32), out: &mut Vec<u32>) {
        out.clear();
        for &(dx, dy, dz) in NEIGHBOR_OFFSETS.iter() {
            if let Some(slot) = self.slot_of(cell.0 + dx, cell.1 + dy, cell.2 + dz) {
                out.push(slot);
            }
        }
        out.sort_unstable();
    }
}

/// The neighbour structure of one particle as a CSR table.
///
/// `csr.range(i)` is particle `i`'s neighbour ids, ascending. This dense form is
/// what the [`StackMode::PerParticle`] pair walk pops.
///
/// [`StackMode::PerParticle`]: super::config::StackMode::PerParticle
#[derive(Clone, Debug, Default)]
pub struct NeighborIndex {
    csr: CsrIndex,
    counts: Vec<u32>,
}

impl NeighborIndex {
    /// An empty index.
    pub fn new() -> Self {
        Self::default()
    }

    /// The CSR table.
    #[inline]
    pub fn csr(&self) -> &CsrIndex {
        &self.csr
    }

    /// Number of neighbour pairs (counted once: the table stores both
    /// directions, so this is `2 × unordered pairs`).
    #[inline]
    pub fn pairs(&self) -> usize {
        self.csr.entries.len() / 2
    }

    /// Number of particles described.
    #[inline]
    pub fn len(&self) -> usize {
        self.csr.len()
    }

    /// `true` when no particle is described.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.csr.is_empty()
    }

    /// Build the tables from the cell-ordered layout.
    #[allow(
        clippy::neg_cmp_op_on_partial_ord,
        reason = "`!(d < h)` is the NaN-safe pair test: a poisoned distance must be \
                  rejected, and `d >= h` would accept it"
    )]
    pub fn build(&mut self, grid: &Grid, order: &[u32], positions: &[Vector], h2: Real) {
        let n = positions.len();
        self.csr.reset(n);
        self.counts.clear();
        self.counts.resize(n + 1, 0);
        if n == 0 {
            return;
        }
        let mut slots: Vec<u32> = Vec::with_capacity(27);
        let mut lists: Vec<Vec<u32>> = vec![Vec::new(); n];

        for id in 0..n {
            let p = positions[id];
            let cell = grid.cell_of(p);
            grid.neighborhood_slots(cell, &mut slots);
            let out = &mut lists[id];
            out.clear();
            for &slot in &slots {
                let range = grid.slot_range(slot);
                for &j in &order[range.start as usize..range.end as usize] {
                    let j = j as usize;
                    if j == id || !(positions[j].distance_squared(p) < h2) {
                        // `!(d2 < h2)`: a NaN neighbour is skipped too.
                        continue;
                    }
                    out.push(j as u32);
                }
            }
            out.sort_unstable();
            self.counts[id + 1] = out.len() as u32;
        }
        for i in 0..n {
            self.counts[i + 1] += self.counts[i];
        }
        self.csr.offsets.copy_from_slice(&self.counts[..n + 1]);
        self.csr.entries.resize(self.csr.offsets[n] as usize, 0);
        for (id, list) in lists.iter().enumerate() {
            let start = self.csr.offsets[id] as usize;
            self.csr.entries[start..start + list.len()].copy_from_slice(list);
        }
    }
}

/// The width of the one-dimensional particle streams the kernels consume (a
/// multiple of the SIMD width, so one stream chunk is a whole number of lane
/// groups).
pub const STREAM_STRIDE: usize = super::soa::LANES * 8;

#[cfg(test)]
mod tests {
    use super::*;

    fn limits() -> PipelineLimits {
        PipelineLimits::default()
    }

    #[test]
    fn cells_slots_and_scatter_are_consistent() {
        let mut grid = Grid::new();
        let positions = [
            Vector::new(0.0, 0.0, 0.0),
            Vector::new(0.1, 0.0, 0.0),
            Vector::new(5.0, 5.0, 5.0),
        ];
        grid.build(&positions, 1.0, &limits());
        assert_eq!(grid.occupied_cells(), 2);
        let mut order = Vec::new();
        grid.scatter(&mut order);
        assert_eq!(order.len(), 3);
        let pos_of = |id: u32| order.iter().position(|&x| x == id).unwrap();
        assert_eq!(pos_of(1), pos_of(0) + 1);
    }

    #[test]
    fn slots_are_lexicographically_ordered() {
        let mut grid = Grid::new();
        let positions = [
            Vector::new(3.0, 0.0, 0.0),
            Vector::new(0.0, 0.0, 0.0),
            Vector::new(0.0, 3.0, 0.0),
        ];
        grid.build(&positions, 1.0, &limits());
        let keys = grid.cell_keys();
        assert!(keys.windows(2).all(|w| w[0] <= w[1]));
        let (x0, ..) = cell_coords(keys[0]);
        assert_eq!(x0, 0, "the lexicographically first cell is the x=0 one");
    }

    #[test]
    fn neighborhood_skips_empty_cells() {
        let mut grid = Grid::new();
        let positions = [Vector::new(0.0, 0.0, 0.0)];
        grid.build(&positions, 1.0, &limits());
        let mut slots = Vec::new();
        grid.neighborhood_slots(grid.cell_of(positions[0]), &mut slots);
        assert_eq!(slots.len(), 1);
        assert_eq!(grid.slot_range(slots[0]), 0..1);
    }

    #[test]
    fn neighbor_index_finds_pairs_once_per_direction() {
        let mut grid = Grid::new();
        let positions = [
            Vector::new(0.0, 0.0, 0.0),
            Vector::new(0.5, 0.0, 0.0),
            Vector::new(10.0, 0.0, 0.0),
        ];
        grid.build(&positions, 1.0, &limits());
        let mut order = Vec::new();
        grid.scatter(&mut order);
        let mut index = NeighborIndex::new();
        index.build(&grid, &order, &positions, 1.0);
        assert_eq!(index.len(), 3);
        assert_eq!(index.csr().range(0), &[1]);
        assert_eq!(index.csr().range(1), &[0]);
        assert!(index.csr().range(2).is_empty());
        assert_eq!(index.pairs(), 1);
    }
}
