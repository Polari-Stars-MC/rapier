<p align="center">
  <img src="./assets/rapier-logo.jpg" alt="crates.io">
</p>
<p align="center">
    <a href="https://discord.gg/vt9DJSW">
        <img src="https://img.shields.io/discord/507548572338880513.svg?logo=discord&colorB=7289DA">
    </a>
    <a href="https://github.com/dimforge/rapier/actions">
        <img src="https://github.com/dimforge/rapier/workflows/Rapier%20CI%20build/badge.svg" alt="Build status">
    </a>
    <a href="https://crates.io/crates/rapier2d">
         <img src="https://img.shields.io/crates/v/rapier2d.svg?style=flat-square" alt="crates.io">
    </a>
    <a href="https://crates.io/crates/rapier3d">
         <img src="https://img.shields.io/crates/v/rapier3d.svg?style=flat-square" alt="crates.io">
    </a>
    <a href="https://opensource.org/licenses/Apache-2.0">
        <img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg">
    </a>
</p>
<p align = "center">
    <strong>
        <a href="https://rapier.rs">Website</a> | <a href="https://rapier.rs/docs/">Documentation</a>
    </strong>
</p>

-----

<p align = "center">
<b>2D and 3D physics engines</b>
<i>for the Rust programming language.</i>
</p>

-----

## What is Rapier?

Rapier is a set of 2D and 3D physics engines for games, animation, and robotics. These crates
are `rapier2d`, `rapier3d`, `rapier2d-f64`, and `rapier3d-f64`. They are written with the Rust
programming language, by the [Dimforge](https://dimforge.com) organization. It is forever free
and open-source!

## Getting started

The easiest way to get started with Rapier is to:

1. Read the [user-guides](https://www.rapier.rs/docs/).
2. Play with the examples: `cargo run --release --bin all_examples2` and `cargo run --release --bin all_examples3`.
   The examples of every language and integration are listed [below](#examples).
3. Don't hesitate to ask for help on [Discord](https://discord.gg/vt9DJSW), or by opening an issue on GitHub.

## Examples

| Variant | Examples | User-guide snippets |
| --- | --- | --- |
| Rust | [`examples2d/`](examples2d/), [`examples3d/`](examples3d/), [`examples3d-f64/`](examples3d-f64/) | [2D](website/docs-examples/2d/rust/examples/), [3D](website/docs-examples/3d/rust/examples/) |
| C | [`bindings/c/examples/`](bindings/c/examples/), testbed scenes in [`bindings/c/testbed/examples2d/`](bindings/c/testbed/examples2d/) and [`bindings/c/testbed/examples3d/`](bindings/c/testbed/examples3d/) | [2D](website/docs-examples/2d/c/examples/), [3D](website/docs-examples/3d/c/examples/) |
| JavaScript | testbed demos in [`bindings/typescript/testbed2d/src/demos/`](bindings/typescript/testbed2d/src/demos/) and [`bindings/typescript/testbed3d/src/demos/`](bindings/typescript/testbed3d/src/demos/) | [2D](website/docs-examples/2d/javascript/src/snippets/), [3D](website/docs-examples/3d/javascript/src/snippets/) |
| Python | [`bindings/python/examples/`](bindings/python/examples/), testbed scenes in [`bindings/python/rapier-testbed/rapier_testbed/examples3/`](bindings/python/rapier-testbed/rapier_testbed/examples3/) | [3D](website/docs-examples/3d/python/) |
| Bevy plugin | [`bindings/bevy_rapier/bevy_rapier2d/examples/`](bindings/bevy_rapier/bevy_rapier2d/examples/) and [`bindings/bevy_rapier/bevy_rapier3d/examples/`](bindings/bevy_rapier/bevy_rapier3d/examples/) | [2D](website/docs-examples/2d/bevy/examples/), [3D](website/docs-examples/3d/bevy/examples/) |

The user-guide snippets are the code shown in the [user guide](https://rapier.rs/docs/): they are compiled (and, for
C and Python, run) to make sure the guide stays up to date. The bindings and the Bevy plugin live in the
[`bindings/`](bindings/) directory.

## Performance

SIMD-batched constraint solving and contact processing are always on: the
solver processes 4 contact manifolds per instruction, falling back to scalar
code on targets without SIMD support. For performance-sensitive applications,
also enable:

- **`parallel`** — multithreading of the whole physics step (broad phase,
  narrow phase, solver) through rayon. On CPUs with heterogeneous cores
  (Apple silicon, Intel hybrid), also call
  `PhysicsPipeline::set_dedicated_thread_pool(None)` to run the step on a
  pool sized to the performance cores only: the solver's barrier-paced stages
  otherwise run at the speed of the slowest (efficiency) core.

```toml
rapier3d = { version = "*", features = ["parallel"] }
```

### Rigid bodies: GPU contact relaxation

Rigid-body contacts already get the same data-oriented treatment as everything else
(structure-of-arrays bodies, explicit 4/8-wide SIMD constraint chunks, parallel
push/pop islands, a one-dimensional chunk stream, persistent contacts with warm
starting). What is *not* ported to the GPU is the solver itself: it is Gauss-Seidel,
and its ordering is what makes it reproducible, which a device cannot replay.

Instead, `rapier3d` (3D only) offers an **additive** relaxation stage: after the
solver, the step's contacts get a Jacobi projection — order-independent, atomic-free,
bit-identical across thread counts, and portable to a device. It only removes closing
velocity, so it cannot inject energy, and it is **off by default**:

```rust
// Off (the default): nothing is probed, nothing changes.
let mut world = PhysicsWorld::default();

// Four extra relaxation iterations per step: on a GPU when this build has the `gpu`
// feature and the machine has an adapter, on the CPU otherwise.
world.set_rigid_gpu(RigidGpuConfig::enabled());

// Or the same relaxation with no device access at all.
world.set_rigid_gpu(RigidGpuConfig::cpu_only(4));

// Permanently: the process-wide latch, shared with the fluid backend.
world.disable_rigid_gpu();
// ...or set RAPIER_RIGID_GPU=off (or RAPIER_GPU=off) in the environment.
```

The device path is a scalability path rather than a default: submit plus read-back
costs a fixed ~0.4 ms per step, so a scene under `min_points` (8192 contact points)
never touches the adapter, and the CPU sweep is what ordinary scenes get. On a
mid-range discrete GPU the device breaks even at a few thousand contact points when
many iterations are requested, and around ten thousand at four; past that it stays
flat while the CPU scales with both points and iterations.

```toml
rapier3d = { version = "*", features = ["gpu", "parallel"] }
```

### Rigid bodies: push/pop coordinates and 力抵消 force cancellation

Two more stages run on the rigid side, both distributed by the same 推栈/压栈
(push/pop) work engine the particle pair stage uses: a worker claims a batch of body
indices from an atomic cursor, pushes them on its own LIFO and pops them back one at a
time. Every pop carries its dense body index with its values, so the merge reproduces
a serial walk and the parallel result is bit-identical for any worker count.

* **The coordinate pass** commits each moved body's `next_position` into its pose,
  propagates it to the colliders, refreshes the world mass-properties and assigns every
  moved collider's fresh broad-phase AABB. It replaces the pipeline's chunked advance
  loop, and is **off by default** — turning it on changes no result. It is not a
  speedup (the claim protocol and the deterministic merge cost a few percent; see
  `ARCHITECTURE.md` for measurements): it is the same engine the particle stage uses,
  with a result that cannot depend on the worker count.

  ```rust
  world.set_rigid_pipeline(RigidPipelineConfig::push_pop());
  ```

* **力抵消 (force cancellation)** lets contact resistance *consume* the persistent
  forces it holds off, instead of leaving them wound up. A thruster pressed onto a wall
  or a crate held by friction keeps its stored force at full magnitude while nothing
  moves — and the step the obstruction goes away, the body jumps with everything that
  was "saved up". With cancellation on, such a force fades:

  ```rust
  // Fade the forces contact resistance is absorbing, at half per second.
  world.set_force_cancel(ForceCancelConfig::gradual(0.5));

  // Only some kinds, with a floor of 20% and a per-step cap:
  world.set_force_cancel(ForceCancelConfig {
      kinds: CancelKinds::THRUST.union(CancelKinds::WIND),
      residual: 0.2,
      max_cancel_per_step: 25.0,
      ..ForceCancelConfig::gradual(1.0)
  });
  ```

  Which forces may be eaten is a policy: `Gravity`, `Friction`, `ContactReaction` and
  `Event` never are (the contact force *is* the resistance, and an event force is a
  one-shot impulse); thrust, wind, magnetic, user and custom forces are. A force is
  only eaten while the body is **blocked** along it (`blocked_speed`, default 5 cm/s)
  *and* touching something — a free-flying thruster keeps its thrust however slow it is.
  The budget comes from the recorded contact reaction when it points straight back at
  the force, and from the entry's own magnitude when the body is merely stalled in
  reach of contacts (a resting contact's static friction is not a journaled impulse,
  but the crate plainly does not move). `PhysicsWorld::rigid_pipeline_stats()` reports
  what the pass absorbed; `ForceCancelMode::Instant` removes the absorbed part in one
  step instead of fading it.

### Soft bodies: the same six optimizations

Soft bodies (3D, like the rigid stages) get a pipeline of their own, wired into the
step and **off by default**:

| Optimization | Where it lives |
| --- | --- |
| SoA layout | `soft_pipeline::soa::SoftSoa` — `pos`/`vel`/`force`/`rest` as `SoaVec` (x, y, z, …), `mass`/`inv_mass` as `SoaScalar`, one range per body |
| 一维化 stream | the four vectors of every particle packed into one record (`STREAM_STRIDE` Reals, `STREAM_POSITION`/`…_VELOCITY`/`…_FORCE`/`…_REST` offsets) so a pass walks a single contiguous stream |
| Explicit SIMD 4/8-wide | `soft_pipeline::strain::evaluate` — one edge per lane (`LANES` = 4, or 8 with `simd8`), no cross-lane operation, buffers padded to the lane width |
| Push/pop parallelism | every pass runs through `rigid_pipeline::WorkEngine`: claim a batch, push its first index, pop it back; the merge is a fixed-slot write, so the result cannot depend on the worker count |
| Persistent forces + force computation | `soft_pipeline::forces::SoftForceRegistry`, one per body: entries classified by `ForceKind`, kept across steps, applied on top of `particle.force` for the step and taken back out afterwards |
| GPU heterogeneity | the strain projection runs on a device when this build has `gpu`, the machine has an adapter and the edge count is past `min_edges`; the CPU reference otherwise, with no behaviour change |

```rust
use rapier3d::dynamics::soft_pipeline::SoftPipelineConfig;

// Particles in SoA + the edge stream + the registries: the values the passes compute.
world.set_soft_pipeline(SoftPipelineConfig::push_pop());

// A force that lives across steps, applied to the first three particles.
world.soft_registry_mut(handle).add(
    ForceKind::Thrust, Persistence::Persistent, 0, 3, Vector::new(0.0, 40.0, 0.0),
);

// A strain limiter: edges stretched past 5% are folded back (Jacobi, never apart).
world.set_soft_pipeline(SoftPipelineConfig::strain_limited(0.05));

// The same limiter, on a device when one is usable.
world.set_soft_pipeline(SoftPipelineConfig::strain_limited_on_gpu(0.05));

// Permanently off, for every pipeline of the process.
world.disable_soft_gpu();          // or RAPIER_SOFT_GPU=off / RAPIER_GPU=off
```

The **力抵消** policy is the same one the rigid bodies use, with the material's elastic
load as the resistance: `Σ stretch · unit(a → b)` over a particle's incident edges
(falling back to the body's last contact load). A thrust on particles the cloth holds
in place fades; the same thrust on a free-flying body keeps its magnitude.

```rust
world.set_soft_force_cancel(ForceCancelConfig::gradual(0.5));
```

The projection is a Jacobi average of the corrections the edges ask for: it only ever
pulls over-stretched ends *together*, so it cannot inject stretch, cannot compress the
material below what the solver decided, and gives the same answer on any worker count
and on the device (to `f32` rounding). `PhysicsWorld::soft_pipeline_stats()` reports
the strain, the projection (`limit`, `limit_on_gpu`) and what 力抵消 absorbed.

### Building a soft body that is not at rest

A soft body is not only a shape: it carries the elastic and plastic state of its elements
(the rest length each edge has *now*, the permanent set it took, the tear load it reached,
its warm-start impulses), the velocities and forces of its particles, and the flowed rest
shape of its cells. A world that streams its bodies needs all of it — a body crushed by a
heavy object, removed while deformed, stored and put back must come back *crushed*, and
spring back only the elastic part.

```rust
let sb = &world.soft_bodies[handle];
SoftBodyBuilder::new(sb.particle_positions().collect())            // where the particles are now
    .rest_positions(sb.particle_initial_rest_positions().collect()) // the pose it was created in
    .edge_rest_lengths(sb.edges().iter().map(|e| e.rest_length))    // the crimp it took
    .edge_impulses(sb.edges().iter().map(|e| e.impulse()))
    .edge_stresses(sb.edges().iter().map(|e| e.stress()))
    .particle_velocities(sb.particle_velocities().collect())
    .edges(edges)   // ... and the topology, the material and the settings as they were
    .cells(cells);
```

`positions` is the *current* state; `rest_positions` is the shape the elements measure
their rest lengths, angles and volumes against and the shape the material pulls back
toward. An edge whose `edge_rest_lengths` entry differs from its length in the rest pose
carries that much permanent set, so the body keeps the deformation it took and recovers
from it instead of pretending the deformed pose is its rest pose. A body rebuilt this way
goes on simulating exactly as the body it was read from
(`crates/rapier3d/tests/soft_body_state.rs`).

Rigid-body attachment points restore the same way: `attach_particle_at_local` anchors a
particle at the anchor it had, and `attach_particle_with_offset` at a point `offset` away
from where the particle is now — neither needs the particle moved into its rest position
first.

## C and C++ bindings

See [`bindings/c/README.md`](bindings/c/README.md) for the C ABI, C++ ownership helpers, native build instructions,
and Unity/Unreal integration guidance. The bindings cover 2D/3D and f32/f64, including soft bodies.

## Python bindings

The Python bindings ship as a single package, `rapier3d`, wrapping the 3D engine with 32-bit floats (there
are no 2D or f64 Python bindings yet). See [`bindings/python/README.md`](bindings/python/README.md) for how to build the bindings,
the docs, and the testbed from a checkout, [`bindings/python/docs/`](bindings/python/docs/) for the API documentation, and the
[user guide](https://rapier.rs/docs/) for its Python version.

## AI coding disclaimer and policy

AI coding is extensively used for the implementation and maintenance of the following crates: `mjcf-rs`,
`rapier3d-mjcf`, as well as the Python bindings (`bindings/python/rapier-py*`), including their tests, examples, and docs.

We actively use AI assistance (with human reviews) for the following tasks:
- Documentation generation.
- Changelogs generation.
- Tests generation.
- CI configuration and scripts.

We accept contributions involving AI coding as long as:
- They are verified to work properly by a human.
- The code quality is up to human-written code standards.
- Include non-regression tests whenever applicable (which itself can be AI-generated).

## Resources and discussions

- [Dimforge](https://dimforge.com): See all the open-source projects we are working on! Follow our announcements
  on our [blog](https://www.dimforge.com/blog).
- [User guide](https://www.rapier.rs/docs/): Learn to use Rapier in your project by reading the official User Guides.
- [Discord](https://discord.gg/vt9DJSW): Come chat with us, get help, suggest features, on Discord!
- [NPM packages](https://www.npmjs.com/search?q=%40dimforge): Check out our NPM packages for Rapier, if you need to
  use it with JavaScript/Typescript.

Please make sure to familiarize yourself with our [Code of Conduct](CODE_OF_CONDUCT.md)
and our [Contribution Guidelines](CONTRIBUTING.md) before contributing or participating in
discussions with the community.
