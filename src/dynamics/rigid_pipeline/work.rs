//! 推栈/压栈 (push/pop) work distribution for the rigid-body passes.
//!
//! Both passes of this subsystem (`poses`, `cancel`) are *indexed* functions of a
//! dense body index: what one item computes never depends on any other item. That
//! makes them perfect candidates for the push/pop discipline the particle pair
//! stage uses (see [`crate::dynamics::particle_pipeline::stack`]):
//!
//! * **压栈 (push)** — a worker claims a *batch* of dense indices from the shared
//!   [`WorkQueue`] with one atomic `fetch_add` and pushes it onto its own
//!   [`LocalStack`], as one slot holding the batch's first index;
//! * **推栈 (pop)** — it then pops the slot (LIFO, so the batch it just claimed stays
//!   hot in cache) and walks the batch, computing one item's *value* per index.
//!
//! A slot is a whole batch rather than a single index on purpose: the callback then
//! gets a contiguous run, so it can take the world borrows once and walk the run,
//! instead of paying an atomic load and a pointer cast per body.
//!
//! # 给值 (assigning the values)
//!
//! A pop must not simply append to a shared list: the append order would depend on
//! which worker popped what, and the downstream stages (broad-phase AABB feeding,
//! per-body force write-back) are order-sensitive. Every value therefore carries its
//! dense index, and the merge sorts by `(dense index, sequence within the item)` —
//! which reproduces exactly the order a serial walk over the active list would have
//! produced. The parallel result is therefore **identical** to the serial one, bit for
//! bit, for any worker count.
//!
//! Without the `parallel` feature [`WorkEngine::run`] walks the batches in order on
//! the calling thread, so callers never need a second implementation.

#[cfg(feature = "parallel")]
use crate::alloc_prelude::*;

#[cfg(feature = "parallel")]
use crate::dynamics::particle_pipeline::stack::LocalStack;
use crate::dynamics::particle_pipeline::stack::{QUEUE_EMPTY, WorkQueue};

/// Push/pop distribution over dense indices, reused across steps.
pub struct WorkEngine {
    /// Shared claim cursor.
    queue: WorkQueue,
    /// One LIFO per worker, kept allocated across steps. Only a `parallel` build
    /// claims batches, so only it needs stacks.
    #[cfg(feature = "parallel")]
    stacks: Vec<LocalStack>,
    /// Items claimed and popped since the last [`Self::reset_stats`] (diagnostics).
    pushes: usize,
    pops: usize,
    /// Whether [`Self::run`] spreads the batches over the pool. A pass that wants the
    /// serial walk on a `parallel` build turns this off; the work and the values are
    /// the same either way.
    distributed: bool,
}

impl Default for WorkEngine {
    fn default() -> Self {
        Self {
            queue: WorkQueue::default(),
            #[cfg(feature = "parallel")]
            stacks: Vec::new(),
            pushes: 0,
            pops: 0,
            distributed: true,
        }
    }
}

impl WorkEngine {
    /// An empty engine.
    pub fn new() -> Self {
        Self::default()
    }

    /// Turns the parallel distribution of [`Self::run`] on or off. Off runs the same
    /// batches on the calling thread, in order.
    pub fn set_distributed(&mut self, distributed: bool) {
        self.distributed = distributed;
    }

    /// Whether [`Self::run`] spreads the batches over the pool.
    pub fn distributed(&self) -> bool {
        self.distributed
    }

    /// Pushes recorded since the last reset.
    pub fn pushes(&self) -> usize {
        self.pushes
    }

    /// Pops recorded since the last reset.
    pub fn pops(&self) -> usize {
        self.pops
    }

    /// Clears the diagnostics counters (they accumulate across the two passes of a
    /// single step on purpose, so one step reports one number).
    pub fn reset_stats(&mut self) {
        self.pushes = 0;
        self.pops = 0;
    }

    /// Runs `body(worker, first, count)` once for every *batch* of
    /// `first..first + count` indices covering `0..items`, distributed by push/pop.
    ///
    /// A batch is one work item — one slot on a worker stack — so the callback gets a
    /// contiguous run it can walk with a single borrow of the world. `chunk` is the
    /// claim granularity: a bigger batch means fewer atomics and better locality, a
    /// smaller one means finer work stealing.
    #[cfg(feature = "parallel")]
    pub fn run<F>(&mut self, items: usize, chunk: usize, body: F)
    where
        F: Fn(usize, usize, usize) + Send + Sync,
    {
        use rayon::prelude::*;

        if items == 0 {
            return;
        }
        if !self.distributed {
            self.walk_in_order(items, chunk, &body);
            return;
        }
        let workers = rayon::current_num_threads().max(1);
        let chunk = chunk.max(1);
        self.queue.reset(items, workers);
        self.stacks.resize_with(workers, LocalStack::new);

        let queue = &self.queue;
        let stacks = &mut self.stacks;
        // `pushes`/`pops` are only diagnostics; they are folded back after the join
        // because the workers cannot touch `self` while `stacks` is borrowed.
        let (pushes, pops) = stacks
            .par_iter_mut()
            .enumerate()
            .map(|(worker, stack)| {
                let mut batches = 0;
                stack.clear();
                loop {
                    // 压栈: claim a batch and push its first index as the slot.
                    let (first, count) = queue.claim_batch(chunk);
                    if count == 0 {
                        break;
                    }
                    stack.push(first as u32);
                    batches += 1;
                    // 推栈: drain what we just pushed (LIFO keeps it cache-hot). The
                    // batch length follows from its first index, since every batch but
                    // the last one holds `chunk` items.
                    while let Some(first) = stack.pop() {
                        let first = first as usize;
                        let count = (items - first).min(chunk);
                        body(worker, first, count);
                    }
                }
                (batches, batches)
            })
            .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        self.pushes += pushes;
        self.pops += pops;
    }

    /// Serial fallback (no `parallel` feature, or a single-threaded build): the
    /// same batched work, walked in order.
    #[cfg(not(feature = "parallel"))]
    pub fn run<F>(&mut self, items: usize, chunk: usize, body: F)
    where
        F: Fn(usize, usize, usize),
    {
        self.walk_in_order(items, chunk, &body);
    }

    /// The batches, walked in order on the calling thread.
    fn walk_in_order<F>(&mut self, items: usize, chunk: usize, body: &F)
    where
        F: Fn(usize, usize, usize),
    {
        let chunk = chunk.max(1);
        let mut first = 0;
        while first < items {
            let count = (items - first).min(chunk);
            body(0, first, count);
            self.pushes += 1;
            self.pops += 1;
            first += count;
        }
    }

    /// Runs `body(index)` for every index, single-threaded, whatever the feature
    /// set. Used by the deterministic tests of the passes.
    pub fn run_serial<F>(&mut self, items: usize, mut body: F)
    where
        F: FnMut(u32),
    {
        for index in 0..items {
            body(index as u32);
            self.pushes += 1;
            self.pops += 1;
        }
    }

    /// `true` when the caller should keep the serial order (used by the tests).
    pub fn is_parallel() -> bool {
        cfg!(feature = "parallel")
    }

    /// How many worker stacks the passes must preallocate: the pool width on a
    /// `parallel` build, one otherwise.
    pub fn worker_count() -> usize {
        #[cfg(feature = "parallel")]
        {
            rayon::current_num_threads().max(1)
        }
        #[cfg(not(feature = "parallel"))]
        {
            1
        }
    }

    /// The queue's reported length (diagnostics).
    pub fn queued(&self) -> usize {
        self.queue.len()
    }

    /// The claim granularity that a work item of `items` bodies should use: a
    /// quarter of the per-worker share, clamped to `[16, 512]`, so a step with few
    /// bodies still spreads over the pool.
    pub fn suggested_chunk(items: usize, workers: usize) -> usize {
        let per_worker = items.div_ceil(workers.max(1));
        (per_worker / 4).clamp(16, 512)
    }

    /// The sentinel [`crate::dynamics::particle_pipeline::stack::QUEUE_EMPTY`].
    pub const EMPTY: usize = QUEUE_EMPTY;
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(not(feature = "parallel"))]
    use crate::alloc_prelude::*;
    use core::sync::atomic::{AtomicU32, Ordering};

    #[test]
    fn serial_run_visits_every_index_once() {
        let mut engine = WorkEngine::new();
        let mut hits = vec![0u32; 100];
        engine.run_serial(100, |index| hits[index as usize] += 1);
        assert!(hits.iter().all(|h| *h == 1));
        assert_eq!(engine.pops(), 100);
    }

    #[test]
    fn push_pop_run_visits_every_index_exactly_once() {
        let mut engine = WorkEngine::new();
        let counters: Vec<AtomicU32> = (0..1024).map(|_| AtomicU32::new(0)).collect();
        engine.run(1024, 32, |_, first, count| {
            for index in first..first + count {
                counters[index].fetch_add(1, Ordering::Relaxed);
            }
        });
        assert!(counters.iter().all(|c| c.load(Ordering::Relaxed) == 1));
        // Pops count batches (one slot per batch), not bodies.
        assert_eq!(engine.pops(), 1024 / 32);
    }

    #[test]
    fn suggested_chunk_clamps() {
        assert_eq!(WorkEngine::suggested_chunk(4, 8), 16);
        assert_eq!(WorkEngine::suggested_chunk(100_000, 8), 512);
    }
}
