//! Structures related to dynamics: bodies, impulse_joints, etc.

#[cfg(feature = "alloc")]
pub use self::ccd::CCDSolver;
pub use self::coefficient_combine_rule::CoefficientCombineRule;
#[cfg(feature = "dim3")]
pub use self::integration_parameters::FrictionModel;
pub use self::integration_parameters::{IntegrationParameters, SpringCoefficients};
#[cfg(feature = "alloc")]
pub use self::island_manager::IslandManager;
#[cfg(feature = "alloc")]
pub(crate) use self::island_manager::{INVALID_ISLAND, ImpulseJointIslandEvent, PersistentIslands};

#[cfg(feature = "alloc")]
pub(crate) use self::joint::JointGraphEdge;
#[cfg(feature = "alloc")]
pub(crate) use self::joint::JointIndex;
pub use self::joint::*;
#[cfg(feature = "alloc")]
pub use self::rigid_body_components::*;
pub use self::rigid_body_handle::RigidBodyHandle;
#[cfg(feature = "alloc")]
pub(crate) use self::rigid_body_set::ModifiedRigidBodies;
#[cfg(all(feature = "alloc", feature = "std", feature = "dim3"))]
pub use self::rigid_gpu::{RelaxStats, RigidGpuBackend, RigidGpuConfig};
#[cfg(feature = "alloc")]
pub(crate) use self::solver::StagedIslandSolver;
pub use parry::mass_properties::MassProperties;

#[cfg(feature = "alloc")]
pub use self::rigid_body::{RigidBody, RigidBodyBuilder};
#[cfg(feature = "alloc")]
pub use self::rigid_body_set::{BodyPair, RigidBodySet};
#[cfg(feature = "alloc")]
pub(crate) use self::soft_body::soft_body_crossing_tests;
#[cfg(feature = "alloc")]
pub use self::soft_body::*;

// Force containers: kind-classified, self-integrating {persistent, transient}
// force model. Declared AFTER `rigid_body` so the `RigidBody` type it depends
// on is already visible in this namespace.
#[cfg(feature = "alloc")]
pub use self::force_containers::*;

// Soft-body (deformable body) support — this fork's own implementation. Kept
// under its own module name because upstream v0.36 shipped an independent

// Fluid-body (SPH) support — Phase 0 foundation. Independent of the SoA SIMD
// solver boundary (roadmap history lives in the project's planning docs).
//
// The step itself runs on the heterogeneous particle pipeline below, whose SoA
// layout, 4/8-wide kernels and GPU backend are three-dimensional, so the fluid
// layer follows it.
#[cfg(all(feature = "alloc", feature = "std", feature = "dim3"))]
pub mod fluid;

// Heterogeneous particle pipeline: SoA storage, 4/8-wide SIMD kernels, push/pop
// parallel pair stage, persistent force fields, one-dimensional streaming layout,
// and a wgpu backend with an automatic CPU fallback (`gpu` feature).
#[cfg(all(feature = "alloc", feature = "std", feature = "dim3"))]
pub mod particle_pipeline;

// The seam between the three GPU stages and a device implementation that lives in
// a loadable library. This is the only module that knows the shape of a device
// step; the stages themselves stay free of any graphics dependency.
#[cfg(all(feature = "alloc", feature = "std", feature = "dim3"))]
pub mod gpu_host;

// Rigid-body contact relaxation: the same design on the other side of the pipeline —
// flat SoA contact packing from the narrow phase, a Jacobi (order-independent) impulse
// projection, and the same device backend / CPU fallback / permanent disable switch.
// Opt-in: `RigidGpuConfig::default()` runs nothing.
#[cfg(all(feature = "alloc", feature = "std", feature = "dim3"))]
pub mod rigid_gpu;

// 刚体流水线: the push/pop (推栈/压栈) coordinate pass — poses and collider AABBs
// committed through a claim/pop work engine with values assigned in dense body order
// — plus the 力抵消 (force cancellation) pass, which lets contact resistance
// gradually absorb the persistent forces it opposes. `parallel` distributes both
// passes; off by default. Three-dimensional, like the particle pipeline whose
// push/pop primitive it shares.
#[cfg(all(feature = "alloc", feature = "std", feature = "dim3"))]
pub mod rigid_pipeline;

// 软体流水线: the same six data-oriented optimizations applied to the soft bodies —
// an SoA view of the particles plus their 一维化 stream (one flat slab for the whole
// set), the per-particle force registry (`ForceKind` / `Persistence`, the rigid
// registry at particle granularity) with the same 力抵消 policy, the elastic-load
// pass on the edge stream distributed by the push/pop engine with 4/8-wide lanes,
// and the optional Jacobi strain limiter --- which runs on a device when the build has
// `gpu` and the machine has an adapter (GPU 异构), and on the CPU reference otherwise.
// Off by default; three-dimensional, like the rigid pipeline whose push/pop engine and
// cancellation policy it shares.
#[cfg(all(feature = "alloc", feature = "std", feature = "dim3"))]
pub mod soft_pipeline;

// Granular-body (DEM) support — Phase 0 foundation. Same scaffolding as
// `fluid.rs` (particle cloud, naive O(n²) neighbours, semi-implicit Euler)
// with a spring-damper + Coulomb-friction contact model.
#[cfg(all(feature = "alloc", feature = "dim3"))]
pub mod granular;

#[cfg(feature = "alloc")]
mod ccd;
mod coefficient_combine_rule;
mod integration_parameters;
#[cfg(feature = "alloc")]
mod island_manager;
mod joint;
#[cfg(feature = "alloc")]
mod rigid_body_components;
mod rigid_body_handle;
#[cfg(feature = "alloc")]
pub(crate) mod solver;

#[cfg(feature = "alloc")]
pub mod force_containers;
#[cfg(feature = "alloc")]
mod rigid_body;
#[cfg(feature = "alloc")]
mod rigid_body_set;
#[cfg(feature = "alloc")]
mod soft_body;
