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
