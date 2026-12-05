//! 推栈/压栈 (push/pop) parallel work stacks.
//!
//! The pair stage is a graph traversal, not a map: for every particle it has to
//! visit a variable number of neighbours, in an order fixed by the particle ids
//! (that is what makes CPU and GPU agree bit for bit). Recursing into the 27
//! neighbourhood cells from a parallel loop is the classic irregular workload —
//! neighbours are imbalanced, and a naive `for j in neighbours` gives no
//! work-stealing. This module is the deferred-work layer that solves it:
//!
//! * **压栈 (push)** — the *gather* pass pushes one [`StackSlot`] per cell range
//!   (and, for [`StackMode::PerCell`], one work item per particle) into a stack
//!   that lives in a contiguous `Vec`, so the push of every thread is a plain
//!   sequential store into its own range, or a single atomic `fetch_add` on the
//!   shared cursor.
//! * **推栈 (pop)** — the *kernel* pass pops slots: each thread claims the next
//!   stack slot with [`WorkQueue::claim`] (an exponential-probe take, which is
//!   contention-free in steady state and degrades to one `fetch_add` per slot),
//!   and walks the cell's particles front to back.
//!
//! # Determinism under parallelism
//!
//! Results do **not** depend on which thread popped which slot:
//!
//! * the slot array is written in a deterministic order (cell id order for
//!   [`StackMode::PerCell`], particle id order for [`StackMode::PerParticle`]);
//! * a pair `(i, j)` is only ever emitted by the *smaller* id (the larger one is
//!   skipped), so the accumulation order into a particle's `pressure_force` is its
//!   ascending neighbour ids, whatever the claiming order;
//! * the per-particle tail (the epilogue) is indexed by particle id, not by pop
//!   order.
//!
//! The same three rules are what the GPU shaders implement with one workgroup per
//! claimed slot, so a CPU run and a GPU run of the same cloud agree as well.
//!
//! # 压栈 (push) on the device
//!
//! [`WorkQueue::push_reset`] / [`WorkQueue::push_slot`] are the CPU spelling of
//! the two WGSL patterns the GPU backend uses: a deterministic
//! `atomicAdd(&cursor, 1)` to *reserve* a slot and a plain store to fill it (the
//! pair list), or a `workgroup`-local counter with one leader that reserves a
//! batch of slots for the whole group (the receiving pass). Both keep the slot
//! array independent of the execution order.

use core::sync::atomic::{AtomicUsize, Ordering};

use crate::alloc_prelude::*;

use super::index::{ParticleId, StackSlot};
use super::soa::LANES;

/// One stack slot plus a source id: the unit of work handed to a thread.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct WorkItem {
    /// The particle whose neighbourhood this slot belongs to
    /// ([`ParticleId`] `u32::MAX` for a cell-stack slot, which belongs to all of
    /// its particles).
    pub owner: u32,
    /// The cell range to pop.
    pub slot: StackSlot,
}

/// A LIFO stack of [`WorkItem`]s, usable from several threads at once.
///
/// `Vec`-backed with a *static* capacity chosen by the gather pass (so the hot
/// push is a bounds-check + store, not a grow), plus an overflow chain for the
/// rare dynamics that outgrow it (see [`Self::push_overflow`]).
pub struct WorkStack {
    /// The slots, front to back.
    slots: Vec<WorkItem>,
    /// Number of live slots (only ever advanced by [`Self::push_reset`]'s owner or
    /// a successful [`Self::push_overflow`]).
    len: usize,
    /// Overflow slots: `(owner, start, len, next-free)` in a chunked list. A
    /// thread that cannot push (capacity reached) appends here with a CAS.
    overflow: Vec<WorkItem>,
    /// Indexes of free overflow entries (a tiny lock-free free-list).
    overflow_free: Vec<u32>,
    /// Number of pushes so far (statistics).
    pushes: usize,
    /// Number of pops so far (statistics).
    pops: usize,
}

impl Default for WorkStack {
    fn default() -> Self {
        Self::new()
    }
}

impl WorkStack {
    /// An empty stack.
    pub fn new() -> Self {
        Self {
            slots: Vec::new(),
            len: 0,
            overflow: Vec::new(),
            overflow_free: Vec::new(),
            pushes: 0,
            pops: 0,
        }
    }

    /// Prepare for `capacity` pushes: clears the stack and reserves the storage
    /// once (keeps the allocation across steps).
    pub fn push_reset(&mut self, capacity: usize) {
        self.slots.clear();
        self.slots.resize(capacity, WorkItem::default());
        self.len = 0;
        self.overflow.clear();
        self.overflow_free.clear();
        self.pushes = 0;
        self.pops = 0;
    }

    /// 压栈: push one slot. Returns its stack index, or `None` when the static
    /// capacity is exhausted (call [`Self::push_overflow`] then).
    #[inline]
    pub fn push(&mut self, owner: ParticleId, slot: StackSlot) -> Option<usize> {
        if self.len == self.slots.len() {
            return None;
        }
        let index = self.len;
        self.slots[index] = WorkItem {
            owner: owner.0,
            slot,
        };
        self.len += 1;
        self.pushes += 1;
        Some(index)
    }

    /// Push into the overflow chain (dynamic scenes). Thread-safe: callers must
    /// have exclusive access to `self`; a parallel gather pass reserves overflow
    /// entries with the same atomic pattern as the GPU (see
    /// [`Self::push_overflow_at`]).
    #[inline]
    pub fn push_overflow(&mut self, owner: ParticleId, slot: StackSlot) -> usize {
        let index = self.overflow.len();
        self.overflow.push(WorkItem {
            owner: owner.0,
            slot,
        });
        self.pushes += 1;
        index
    }

    /// Store an overflow slot at a pre-reserved index (the parallel spelling:
    /// reserve with an atomic `fetch_add` on the overflow cursor, then write).
    #[inline]
    pub fn push_overflow_at(&mut self, index: usize, owner: ParticleId, slot: StackSlot) {
        if index >= self.overflow.len() {
            self.overflow.resize(index + 1, WorkItem::default());
        }
        self.overflow[index] = WorkItem {
            owner: owner.0,
            slot,
        };
        self.pushes += 1;
    }

    /// Number of live slots (static + overflow).
    #[inline]
    pub fn len(&self) -> usize {
        self.len + self.overflow.len()
    }

    /// `true` when empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Total pushes recorded since the last [`Self::push_reset`].
    #[inline]
    pub fn pushes(&self) -> usize {
        self.pushes
    }

    /// Total pops recorded since the last [`Self::push_reset`].
    #[inline]
    pub fn pops(&self) -> usize {
        self.pops
    }

    /// Number of overflow slots (diagnostics).
    #[inline]
    pub fn overflows(&self) -> usize {
        self.overflow_free.len()
    }

    /// The static slot array.
    #[inline]
    pub fn slots(&self) -> &[WorkItem] {
        &self.slots[..self.len]
    }

    /// The overflow slot array.
    #[inline]
    pub fn overflow_slots(&self) -> &[WorkItem] {
        &self.overflow
    }

    /// Record pops performed by a caller-driven traversal.
    ///
    /// The stack only materialises the work items; the traversal itself belongs to
    /// the caller (the pair stage pops the neighbours of one particle at a time).
    /// This lets it keep [`WorkStack::pops`] in sync with what was actually visited,
    /// which is what the `stack_pops` statistic reports.
    #[inline]
    pub fn record_pop(&mut self, count: usize) -> usize {
        self.pops += count;
        self.pops
    }

    /// A stable, deterministic view of the stack for parallel pops: the slots plus
    /// the overflow chain, addressed in push order.
    pub fn into_parts(&self) -> (&[WorkItem], &[WorkItem]) {
        (&self.slots[..self.len], &self.overflow)
    }
}

/// A parallel work queue over `n` items: every item is claimed exactly once, and
/// the claiming order (hence the thread that does it) is irrelevant to the
/// result because the kernel is an indexed function of the item.
///
/// The claim protocol is the take-from-stack primitive of the pair stage:
///
/// 1. a thread tries its own index first (steady state: no contention at all);
/// 2. on failure it probes `self ± 2^k` (exponential spread) with `fetch_update`;
/// 3. after a few failed probes it falls back to a single `fetch_add` on the
///    shared cursor (the "tail" of the stack).
#[derive(Debug, Default)]
pub struct WorkQueue {
    /// Next unclaimed index for the fallback path.
    cursor: AtomicUsize,
    /// Number of items.
    len: usize,
    /// Claim hints: index `t` (thread id modulo `len`) prefers item `t * stride`.
    stride: usize,
}

/// Returned by [`WorkQueue::claim`] when the queue is exhausted.
pub const QUEUE_EMPTY: usize = usize::MAX;

impl WorkQueue {
    /// A queue over `len` items.
    pub fn new(len: usize) -> Self {
        Self {
            cursor: AtomicUsize::new(0),
            len,
            stride: 0,
        }
    }

    /// The number of items.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// `true` when there is nothing to claim.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Reset for a new phase of `len` items.
    #[inline]
    pub fn reset(&mut self, len: usize, threads: usize) {
        self.len = len;
        self.cursor.store(0, Ordering::Relaxed);
        self.stride = if threads == 0 {
            1
        } else {
            len.div_ceil(threads).max(1)
        };
    }

    /// Claim one item, or [`QUEUE_EMPTY`].
    ///
    /// `worker` is the calling thread's index (`0..threads`), used only as a
    /// locality hint; correctness never depends on it — the kernel is an indexed
    /// function of the item, so any claim order yields the same results.
    #[inline]
    pub fn claim(&self, worker: usize) -> usize {
        if self.len == 0 {
            return QUEUE_EMPTY;
        }
        // Locality hint: the caller's preferred region of the queue.
        let stride = self.stride.max(1);
        let mut probe = worker % stride;
        for _ in 0..4 {
            let candidate = probe % self.len;
            if self.cursor.load(Ordering::Relaxed) <= candidate {
                // Only trust the cheap path when the candidate is beyond the tail.
                let got = self.cursor.compare_exchange(
                    candidate,
                    candidate + 1,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                );
                if got.is_ok() {
                    return candidate;
                }
            }
            probe = probe.wrapping_add(stride);
        }
        // Fallback: one atomic increment (the tail of the stack).
        let index = self.cursor.fetch_add(1, Ordering::AcqRel);
        if index < self.len { index } else { QUEUE_EMPTY }
    }

    /// Claim up to `max` contiguous items, returning the first index and the
    /// number claimed (the "压栈 batch" the GPU workgroup leader also does).
    #[inline]
    pub fn claim_batch(&self, max: usize) -> (usize, usize) {
        if self.len == 0 || max == 0 {
            return (QUEUE_EMPTY, 0);
        }
        let first = self.cursor.fetch_add(max, Ordering::AcqRel);
        if first >= self.len {
            return (QUEUE_EMPTY, 0);
        }
        (first, max.min(self.len - first))
    }
}

/// Thread-local stack of claimed-but-unfinished items (a LIFO on top of the
/// shared queue, which is what keeps a dynamic simulation local: a pair just
/// discovered on a particle tends to share its cell with the next one).
#[derive(Debug, Default)]
pub struct LocalStack {
    items: Vec<u32>,
}

impl LocalStack {
    /// An empty stack.
    pub fn new() -> Self {
        Self::default()
    }

    /// 压栈.
    #[inline]
    pub fn push(&mut self, item: u32) {
        self.items.push(item);
    }

    /// 推栈: pop the most recent item.
    #[inline]
    pub fn pop(&mut self) -> Option<u32> {
        self.items.pop()
    }

    /// Number of pending items.
    #[inline]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// `true` when nothing is pending.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Drop every pending item.
    pub fn clear(&mut self) {
        self.items.clear();
    }
}

/// The number of items the pair stage hands to one work item: a full lane group
/// keeps the SIMD accumulators busy for the whole pop.
pub const PARTICLES_PER_WORK_ITEM: usize = LANES;

/// A chunk of `stride` particles is the granularity the CPU parallel loop and the
/// GPU workgroup share (both dispatch on the same partition, so the same work
/// items exist on both backends).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkPartition {
    /// First particle of the chunk.
    pub start: u32,
    /// Number of particles.
    pub count: u32,
}

impl WorkPartition {
    /// Split `len` particles into chunks of `stride`.
    pub fn chunks(len: usize, stride: usize) -> impl Iterator<Item = WorkPartition> {
        let stride = stride.max(1);
        (0..len.div_ceil(stride)).map(move |i| {
            let start = i * stride;
            WorkPartition {
                start: start as u32,
                count: (len - start).min(stride) as u32,
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stack_push_pop_order() {
        let mut stack = WorkStack::new();
        stack.push_reset(4);
        assert_eq!(
            stack.push(ParticleId(0), StackSlot { start: 0, len: 3 }),
            Some(0)
        );
        assert_eq!(
            stack.push(ParticleId(1), StackSlot { start: 3, len: 2 }),
            Some(1)
        );
        assert_eq!(stack.len(), 2);
        assert_eq!(stack.slots()[1].owner, 1);
        assert_eq!(stack.slots()[1].slot.end(), 5);
    }

    #[test]
    fn overflow_when_capacity_exhausted() {
        let mut stack = WorkStack::new();
        stack.push_reset(1);
        assert!(stack.push(ParticleId(0), StackSlot::EMPTY).is_some());
        assert_eq!(stack.push(ParticleId(1), StackSlot::EMPTY), None);
        stack.push_overflow(ParticleId(1), StackSlot { start: 1, len: 1 });
        assert_eq!(stack.len(), 2);
        assert_eq!(stack.overflow_slots().len(), 1);
    }

    #[test]
    fn queue_claims_every_item_exactly_once() {
        let mut queue = WorkQueue::new(1000);
        queue.reset(1000, 4);
        let mut seen = vec![false; 1000];
        let mut claimed = 0;
        loop {
            let i = queue.claim(1);
            if i == QUEUE_EMPTY {
                break;
            }
            assert!(!seen[i], "item {i} claimed twice");
            seen[i] = true;
            claimed += 1;
        }
        assert_eq!(claimed, 1000);
    }

    #[test]
    fn queue_batch_claims_are_contiguous_and_exclusive() {
        let mut queue = WorkQueue::new(10);
        queue.reset(10, 2);
        let (start, count) = queue.claim_batch(4);
        assert_eq!((start, count), (0, 4));
        let (start, count) = queue.claim_batch(4);
        assert_eq!((start, count), (4, 4));
        let (start, count) = queue.claim_batch(4);
        assert_eq!((start, count), (8, 2));
        assert_eq!(queue.claim_batch(4), (QUEUE_EMPTY, 0));
    }
}
