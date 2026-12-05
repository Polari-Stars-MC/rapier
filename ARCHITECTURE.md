## Repository architecture

The architecture of this repository is a bit unusual because we are using some tricks to have both
the 2D and 3D version of Rapier share the same code-base. Here are the main folders:
- **`build/`**: contains one folder per Rapier crate (for the 2D, 3D, `f32`, and `f64` versions). Each
  crate has its own `Cargo.toml` file that adjusts some cargo features, and reference the `src` folder.
- **`src/`**: contains the actual `.rs` source code of the Rapier physics engine.
- **`src_testbed/`**: contains the `.rs` source code of the Rapier testbed (which our examples are based on).
- **`examples2d/`**: simple 2D scenes showcasing some of Rapier's capabilities.
  Run them with `cargo run --release --bin all_examples2`.
- **`examples3d/`**: simple 3D scenes showcasing some of Rapier's capabilities.
  Run them with `cargo run --release --bin all_examples3`.
- **`benchmarks2d/`**: a set of 2D stress-tests, to see how Rapier performs when it has lots of elements
  to simulate.
- **`benchmarks3d/`**: a set of 3D stress-tests, to see how Rapier performs when it has lots of elements
  to simulate. We use the these benchmarks to track the performances of Rapier after some changes,
  and spot unexpected regressions: https://www.rapier.rs/benchmarks/

## The particle pipeline

`src/dynamics/particle_pipeline/` is the data-oriented substrate of the SPH fluid
layer (`src/dynamics/fluid.rs`, surfaced as `FluidWorld` and as
`PhysicsWorld::fluids`). It is a 3D-only, `std`+`alloc` subsystem: 2D clouds are
not simulated yet.

| File | Role |
| --- | --- |
| `soa.rs` | `SoaParticles`: the structure-of-arrays cloud (`pos`, `vel`, `accel`, `mass`, `density`, `pressure` as parallel arrays), plus the permutation that maps canonical → cell-slot order |
| `simd.rs` | the lane abstraction: 4/8-wide `f32` and 2/4-wide `f64` groups, with a scalar fallback on targets without SIMD |
| `grid.rs` | the uniform grid: key→slot open-addressing table, cell-ordered scatter, 27-cell neighbourhoods, and the CSR neighbour lists |
| `stack.rs` | the push/pop work distribution: `WorkQueue` (atomic claim cursor) + `LocalStack` (per-worker LIFO), which make the parallel passes order-independent |
| `passes.rs` | the three passes — `build_pairs` (push), `density_pass`, `force_pass` (pop) — in scalar, SIMD and parallel forms, all bit-identical to each other |
| `config.rs` | `GpuConfig`, `GpuMode`, `BackendPreference`, `DeviceClass`, `PipelineLimits`, `StepOptions`, and the latching GPU-disable switches |
| `gpu/` | the optional device backend: wgpu instance/device selection (`runtime.rs`), the WGSL kernels (`kernel.rs`), and the host-side buffer management and step orchestration (`mod.rs`) |
| `mod.rs` | `ParticlePipeline`: the per-step driver (load → grid → device or CPU passes → epilogue → write-back) and the backend selection/latching logic |

Design invariants worth knowing before touching it:

- **Bit-exactness across CPU paths.** Every pass writes only the slots of the
  particle it was given, and the arithmetic grouping is fixed (no `mul_add`, no
  reassociation, NaN-safe `!(d² < h²)` pair test). Scalar, SIMD and parallel
  therefore produce identical results for any thread count, which the test suite
  asserts for 1/2/3/8/64 workers.
- **The GPU mirrors the CPU rather than replacing its structure.** The host
  builds the grid, reorders the cloud into cell-slot order, and uploads a 27-cell
  neighbourhood table plus the exact per-particle bucket offsets; the device only
  gathers, sums density and accumulates force. The epilogue and the integration
  stay on the CPU, so the two backends differ only in the middle of the step.
- **GPU absence is normal.** No adapter, an `f32`/`f64` precision mismatch, a
  cloud below the configured threshold or a device fault all demote the step to
  the CPU; only an explicit configuration or `disable_gpu_globally()` latches the
  CPU permanently. Nothing in the pipeline aborts a simulation because a device
  is missing.

## The rigid-body contact relaxation

`src/dynamics/rigid_gpu/` is the rigid-body counterpart of the particle pipeline's
GPU stage: an extra, order-independent projection of the step's contacts that runs
on a device when one is configured and available, on the CPU otherwise. It is 3D-only
and `std`+`alloc` (like the fluid backend) and it is **off by default**.

Why it is not a GPU port of the solver: the staged solver is Gauss-Seidel, and its
coloring plus its chunk order are what make it deterministic. A device cannot replay
that ordering, so replacing the solver would silently change every scene's dynamics.
The stage instead runs *after* the solver and relaxes the same contact set with a
Jacobi sweep, which has no ordering at all.

| File | Role |
| --- | --- |
| `contacts.rs` | the contact pack: `BodyPack` (linear/angular velocity, per-axis effective inverse mass, symmetric inverse inertia, plus the `handle -> slot` map and the write-back) and `ContactPack` (normal, arms, effective mass, speculative bias, accumulated impulse, and the body-major CSR of point ordinals) |
| `relax.rs` | `relax_cpu`: the reference implementation of the two-pass sweep (per-point impulse delta from the frozen snapshot, then a per-body reduction in CSR order) |
| `gpu_kernel.rs` | the WGSL source: `solve_points` (pass A) and `scatter_bodies` (pass B), both 64-thread workgroups |
| `gpu.rs` | the device side: buffer growth, bind group, one compute pass per step holding all `2 × iterations` dispatches, and the read-back |
| `mod.rs` | `RigidGpu`, `RigidGpuConfig`, `RelaxStats`, the backend policy (probe, latch, demote) and the tests |

Design invariants worth knowing before touching it:

- **Two passes, no atomics.** Every contact point computes its delta from the same
  frozen velocities, so the result does not depend on a constraint ordering, on the
  thread count, or on the device. The two backends therefore agree to float
  tolerance (2e-3 in the tests, because a device runs in `f32`), and the CPU path is
  bit-identical to itself across steps.
- **No energy injection.** The accumulated impulse is clamped at `max(0, ·)`, so a
  contact can push a pair apart but never pull it together. The stage is additive:
  disabling it restores the solver's output exactly.
- **Speculative points are kept, not skipped.** A resting stack keeps producing
  contact points that are a fraction of a millimetre apart. Each such point carries a
  bias of `dist / dt` — the closing speed it may still have before it would
  penetrate within the step — so the sweep removes only the excess. Skipping them
  would make the stage do nothing on exactly the scenes it is meant for.
- **Under-relaxation.** A body receives one impulse from each of its contacts, all
  from the same snapshot, so a full Jacobi step overshoots on tall stacks.
  `RigidGpuConfig::over_relaxation` (0.7) damps that; with `1.0` the residual closing
  speed can grow instead of shrink.
- **The device is a scalability path, not a default.** Submit plus read-back costs a
  fixed ~0.4 ms per step, which no point count can amortize below
  `RigidGpuConfig::min_points` (8192 by default). The CPU sweep is what ordinary
  scenes get, and the device only wins as the iteration count and the point count
  grow. Measured per step on a GTX 1060 (`bench_relaxation` in
  `crates/rapier3d/tests/rigid_gpu.rs`):

  | contact points | iterations | CPU | GPU |
  | --- | --- | --- | --- |
  | 480 | 8 | 0.12 ms | 0.52 ms |
  | 2400 | 24 | 1.21 ms | 1.09 ms |
  | 9600 | 24 | 6.23 ms | 3.57 ms |
  | 38400 | 24 | 24.9 ms | 15.1 ms |
- **GPU absence is normal.** No adapter, a `f64` build without
  `allow_f32_on_f64`, a point count under the threshold or a device fault all demote
  the step to the CPU. Only an explicit configuration or `disable_gpu_globally()`
  latches the CPU permanently, and nothing here aborts a simulation because a device
  is missing.

## The rigid-body push/pop pipeline

`src/dynamics/rigid_pipeline/` holds two more rigid-body stages, both distributed by
the push/pop (推栈/压栈) engine the particle pair stage uses. It is `std`+`alloc`,
is 3D-only like the particle pipeline it borrows its push/pop primitive from, and both halves are **off by default**.

| File | Role |
| --- | --- |
| `work.rs` | `WorkEngine`: the claim cursor (`WorkQueue::claim_batch`), one `LocalStack` per worker, and the LIFO drain — the same primitives as `particle_pipeline::stack` |
| `poses.rs` | the coordinate pass: `next_position` into `position`, colliders follow their `pos_wrt_parent`, world mass-properties refresh, and the fresh AABB of every moved collider |
| `cancel.rs` | 力抵消: the cancellation policy (`ForceCancelConfig`, `CancelKinds`, `ForceCancelMode`) and the per-body rule |
| `mod.rs` | `RigidPipeline`, `RigidPipelineConfig`, `RigidPipelineStats`, and the driver the pipeline calls |

Why push/pop, given the passes are already parallel: the work is an *indexed* function
of a dense body index, so the claim order is free. A worker claims a batch with a
single atomic, pushes it on its own LIFO (压栈) and pops it back (推栈), which keeps
the batch it just claimed cache-hot. The values ("给值") carry their dense index and
are merged by `(dense index, sequence within the body)`, which is exactly a serial
walk's order, so both passes are bit-identical for any worker count — including the
broad-phase AABB feed, whose order decides the BVH's shape.

The coordinate pass runs inside `advance_to_final_positions`, i.e. where the poses are
committed, and is a drop-in for the chunked loop. The cancellation pass runs once per
step, right before the transient force containers are drained, because the resistance
it consumes is the contact solver's readout of *this* step.

It is **not** a speedup, and it is off by default for that reason. Measured with
`bench_pose_pass` (`crates/rapier3d/tests/rigid_pipeline.rs`, 8-core machine, release,
whole-step time with bodies carrying up to 7 extra colliders):

| bodies | colliders | chunked loop | push/pop |
| --- | --- | --- | --- |
| 512 | 2304 | 1.64 ms | 1.55 ms |
| 2048 | 9216 | 4.47 ms | 4.91 ms |
| 8192 | 36864 | 14.4 ms | 16.8 ms |

The work is identical; the difference is the claim protocol plus the deterministic
merge of the per-worker value buffers, which grows with the number of emitted values
(36k AABBs here). What the pass buys is the property the rest of this fork's parallel
code is built on — one claim/pop engine shared with the particle stage, and a result
that does not depend on the worker count — not throughput. Scenes where the per-body
cost is irregular (varying collider counts, soft-CCD sweeps) are where a stealing
scheme would eventually pay off; the chunked loop's `par_chunks` already balances by
body count, so today the two are within noise there.

力抵消 closes a loop the persistent force registry otherwise leaves open. A stored
force keeps its magnitude while a contact cancels it every step; when the obstruction
goes away, the body jumps. The pass therefore removes `rate × absorbed × dt` from
every cancellable entry that the world is demonstrably holding off:

- **What may be eaten** is a policy over `ForceKind`: `Gravity`, `Friction`,
  `ContactReaction` and `Event` never (the contact force *is* the resistance, gravity
  is not something a contact absorbs, an event force is a one-shot impulse);
  `Thrust`, `Wind`, `Magnetic`, `User` and `Custom` do.
- **When** — only while the body is blocked along the force (`blocked_speed`) *and*
  touching something. A force that moves the body is doing work; a body in free space
  keeps its thrust however slow it is (which is what stops the fallback below from
  eating a hovering thruster).
- **How much** — the part of the recorded contact reaction that points straight back
  at the force, or the entry's own magnitude when the body is merely stalled in reach
  of contacts. The second signal exists because a resting contact's static friction is
  not a journaled impulse: the bridge records the normal reaction only, yet a crate
  held by friction plainly does not move.
- Enabling the pass enables `IntegrationParameters::bridge_contact_forces`
  automatically — the containers it reads are exactly that bridge's output.
## The soft-body pipeline

`src/dynamics/soft_pipeline/` is the soft-body counterpart of the two stages above:
same six optimizations, same push/pop engine, same off-by-default rule, and 3D-only
for the same reason (it borrows `particle_pipeline`'s SoA/SIMD buffers and
`rigid_pipeline`'s `WorkEngine`).

| File | Role |
| --- | --- |
| `soa.rs` | `SoftSoa`: the particles of every body as `SoaVec` (`pos`, `vel`, `force`, `rest`) + `SoaScalar` (`mass`, `inv_mass`), one `BodyRange` per body, and the 一维化 record stream (`STREAM_STRIDE` = four vectors) |
| `strain.rs` | the edge stream: `EdgePack` (ends, rest lengths, tension-only flags), the SIMD 4/8-wide `evaluate` (direction, stretch, strain), the CSR `Incidence`, the elastic load and the Jacobi `limit_strain` |
| `forces.rs` | `SoftForceRegistry` (per body, entries by `ForceKind` and `Persistence`), accumulation into the SoA force stream, and the 力抵消 rule |
| `gpu.rs` | the device half of the projection (`gpu` feature): two dispatches per iteration, one read-back per stage, `f32` with the adapter policy of the particle pipeline |
| `mod.rs` | `SoftPipeline`, `SoftPipelineConfig`, `SoftPipelineStats`, and the `prepare`/`finish` pair the step calls |

A step does this, in this order, in `PhysicsPipeline::step_inner`:

1. `prepare` — retain live registries, gather the set into the SoA view, pack the edges,
   build the incidence table, evaluate the edge stream.
2. the strain limiter, when configured: `strain_iterations` sweeps of
   "measure every edge over the limit → move every particle by its incident edges'
   average". On a device when the policy allows one, on the CPU reference otherwise.
3. 力抵消 — the elastic load is the resistance; the registries fade what the material
   holds off.
4. accumulate the surviving registry forces into the SoA force stream, scatter them into
   `particle.force` (`+1`), and snapshot the composition they were written to.
5. the solver runs the step, reading `particle.force` as usual.
6. `finish` subtracts exactly what was added (`-1`), so a user-set `force` is never
   destroyed; if a tear or a split changed the set's composition mid-step, the write-back
   is skipped rather than subtracted from the wrong particles.

Determinism, as everywhere else in this fork: every kernel writes edge `e`'s columns at
`e`; every reduction walks a particle's incident edges in ascending edge order (the CSR
is filled sequentially in edge order); the registries are summed in `ForceKind` order,
then insertion order, then ascending particle index; the reports are single ordered
folds. The parallel result is the serial result for any worker count — and the device
result is the CPU reference to `f32` rounding (asserted by
`the_device_projection_matches_the_cpu_reference`).

The cancellation rule is the rigid one transplanted onto particles: `Gravity`,
`Friction`, `ContactReaction` and `Event` are never eaten; an entry fades only while its
particles are blocked along it (`blocked_speed`) *and* either the material's elastic load
opposes it (`-load · dir > 0`) or the body has a contact (`contact_load > 0` from the
previous step, since `prepare` runs before this one). The budget is `|F| · held_fraction`
— see `cancel.rs` for the rigid-body derivation, which is the same formula.

The projection is deliberately conservative: it only ever pulls over-stretched ends
together (a compressed or `tension_only` edge produces no excess), splits the correction
by inverse mass, and under-relaxes by `omega / degree`, so a full sweep can never
overshoot below the rest length. Because it is Jacobi, a uniform chain converges from its
ends inwards over several steps rather than in one — which is why `strain_iterations`
exists.