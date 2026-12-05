//! Compact ids and index structures shared by the CPU and GPU kernels.
//!
//! Everything the GPU shaders touch is `u32`/`f32`, so the CPU side keeps the
//! same widths (`u32` particle ids up to 4 G, `u32` pair slots) and the two
//! implementations exchange exactly the same bytes.

use core::fmt;

/// A particle id local to one pipeline step (an index into the SoA buffers).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct ParticleId(pub u32);

/// The id of the particle that did not exist (the "empty" slot of a stack).
pub const EMPTY_PARTICLE: ParticleId = ParticleId(u32::MAX);

impl ParticleId {
    /// The id as an index.
    #[inline]
    pub fn index(self) -> usize {
        self.0 as usize
    }

    /// `true` for the sentinel (and for anything out of range of `len`).
    #[inline]
    pub fn is_empty_for(self, len: usize) -> bool {
        self.0 as usize >= len
    }
}

impl fmt::Display for ParticleId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if *self == EMPTY_PARTICLE {
            f.write_str("-")
        } else {
            write!(f, "{}", self.0)
        }
    }
}

/// One slot of the neighbour stack.
///
/// The stack is the deferred-work structure the force kernel pops: instead of
/// recursing into the 27 neighbourhood cells, the gather pass *pushes* a cell
/// slot and the force pass *pops* it back. Keeping the slot as `(start, len)` —
/// i.e. a view on the cell's contiguous particle range — is what makes the pop
/// a single sequential read of the one-dimensional cell-ordered particle list.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct StackSlot {
    /// First particle of the cell inside [`crate::dynamics::particle_pipeline::SoaParticles`]'s
    /// cell-ordered mirror (or inside the canonical buffer for a direct slot).
    pub start: u32,
    /// Number of particles of the cell.
    pub len: u32,
}

impl StackSlot {
    /// An empty slot.
    pub const EMPTY: StackSlot = StackSlot { start: 0, len: 0 };

    /// Build a slot from a `Range` (as produced by the cell-start table).
    #[inline]
    pub fn new(start_or_end: core::ops::Range<u32>) -> Self {
        Self {
            start: start_or_end.start,
            len: start_or_end.end - start_or_end.start,
        }
    }

    /// `true` when the pop yields nothing.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Exclusive end of the slot.
    #[inline]
    pub fn end(&self) -> u32 {
        self.start + self.len
    }
}

/// An unordered pair of particles, always stored with the smaller id first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(C)]
pub struct PairKey {
    /// Smaller particle id.
    pub a: ParticleId,
    /// Larger particle id.
    pub b: ParticleId,
}

impl PairKey {
    /// Canonicalise the pair (smaller id first).
    #[inline]
    pub fn new(i: ParticleId, j: ParticleId) -> Self {
        if i <= j {
            PairKey { a: i, b: j }
        } else {
            PairKey { a: j, b: i }
        }
    }
}

/// A flat per-step index: `offsets[i]..offsets[i + 1]` is the range owned by item `i`.
///
/// Used for the neighbour-list table (`neighbors_of_particle`) and for the
/// cell-start table of the grid; both are CSR-style so the GPU can read them as
/// plain storage buffers.
#[derive(Clone, Debug, Default)]
pub struct CsrIndex {
    /// `len + 1` offsets.
    pub offsets: Vec<u32>,
    /// `offsets[len]` entries.
    pub entries: Vec<u32>,
}

impl CsrIndex {
    /// Empty index over `len` items.
    pub fn with_len(len: usize) -> Self {
        Self {
            offsets: vec![0; len + 1],
            entries: Vec::new(),
        }
    }

    /// Number of items the index describes.
    #[inline]
    pub fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    /// `true` when no item is described.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The entries of item `i`.
    #[inline]
    pub fn range(&self, i: usize) -> &[u32] {
        let start = self.offsets[i] as usize;
        let end = self.offsets[i + 1] as usize;
        &self.entries[start..end]
    }

    /// Reset to `len` empty items, keeping the allocations.
    pub fn reset(&mut self, len: usize) {
        self.offsets.clear();
        self.offsets.resize(len + 1, 0);
        self.entries.clear();
    }
}

use crate::alloc_prelude::*;
