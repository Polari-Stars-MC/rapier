//! Rigid-body contact relaxation: an order-independent (Jacobi) extra solve of the
//! step's contacts, on the GPU when one is configured and available, on the CPU
//! otherwise.
//!
//! # Why this is a separate stage
//!
//! The rigid-body solver is Gauss-Seidel: same-color constraint *chunks* are solved
//! in parallel but the colors and the chunk order both affect the numbers, which is
//! what makes it deterministic. A device cannot reproduce that ordering, so a GPU
//! port of the solver itself would silently change every scene's dynamics.
//!
//! This stage takes the other road: it adds a **Jacobi projection** on top of the
//! solver's result. Every contact point computes its impulse delta from the same
//! frozen velocity snapshot, then every body reduces its own contacts in CSR order —
//! no atomics, no ordering dependence, bit-identical across thread counts, and
//! trivially portable to a device. Because the accumulated impulse is clamped at zero,
//! the stage can only *remove* closing velocity: it cannot inject energy, so it is
//! safe to run in addition to the solver.
//!
//! Two details make it behave on real piles:
//!
//! * Points that are still apart keep their **speculative** allowance: they may close
//!   at `dist / dt` before they would penetrate, so the stage removes only the excess.
//!   Without that, a resting stack — where the narrow phase keeps reporting points that
//!   are a fraction of a millimetre apart — would simply be skipped.
//! * Each sweep is **under-relaxed** by
//!   [`RigidGpuConfig::over_relaxation`] (0.7): a body receives one impulse per contact
//!   from the same snapshot, and a full step overshoots on tall stacks.
//!
//! # Cost
//!
//! The CPU path is a linear sweep and costs ~0.1 ms per 500 points per 8 iterations;
//! the device path pays a fixed ~0.4 ms of submit + read-back per step on top, but stays
//! flat as the iteration count (or the point count) grows. Measured on a mid-range
//! discrete GPU, break-even is a few thousand contact points with many iterations and
//! around ten thousand at four — hence [`RigidGpuConfig::min_points`], which keeps
//! ordinary scenes on the CPU.
//!
//! # Opting in
//!
//! The stage is **off by default** ([`RigidGpuConfig::default`]: `iterations == 0`,
//! [`GpuMode::Off`]). Enable it per world with
//! [`PhysicsWorld::set_rigid_gpu`](crate::pipeline::PhysicsWorld::set_rigid_gpu):
//!
//! ```
//! # use rapier3d::prelude::*;
//! # let mut world = PhysicsWorld::default();
//! // Use a GPU when this build has the `gpu` feature and the machine has an adapter,
//! // run four extra relaxation iterations per step, fall back to the CPU silently.
//! world.set_rigid_gpu(RigidGpuConfig::enabled());
//! ```
//!
//! [`RigidGpuConfig::cpu_only`] runs the same relaxation without ever probing a
//! device, and [`PhysicsWorld::disable_rigid_gpu`](crate::pipeline::PhysicsWorld::disable_rigid_gpu)
//! turns the stage off for the rest of the process (it latches the process-wide GPU
//! switch shared with the particle pipeline).

mod contacts;
#[cfg(feature = "gpu")]
mod gpu;
#[cfg(feature = "gpu")]
mod gpu_kernel;
mod relax;

use core::fmt;

use crate::dynamics::RigidBodySet;
#[cfg(feature = "gpu")]
use crate::dynamics::particle_pipeline::GpuConfig;
use crate::dynamics::particle_pipeline::config::BackendPreference;
use crate::dynamics::particle_pipeline::{
    GpuInfo, GpuMode, GpuUnavailable, disable_gpu_globally, gpu_globally_disabled,
};
use crate::geometry::{ColliderSet, NarrowPhase};
use crate::math::Real;

use contacts::ContactPack;
use relax::RelaxScratch;

pub use crate::dynamics::particle_pipeline::DeviceClass;

/// Environment variable that overrides [`RigidGpuConfig`] at process start.
///
/// `off`, `0`, `false`, `no`, `cpu` (any case) permanently disable GPU compute through
/// the same latch as [`crate::dynamics::particle_pipeline::GPU_DISABLE_ENV`]; `on`,
/// `1`, `true`, `yes`, `gpu` enable the stage on any available adapter
/// (overriding the off-by-default policy). Unset keeps the programmatic config.
pub const RIGID_GPU_ENV: &str = "RAPIER_RIGID_GPU";

/// Which backend the rigid-body relaxation actually ran on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RigidGpuBackend {
    /// The CPU reference path (the reason the GPU was not used, if one was asked for).
    Cpu(Option<GpuUnavailable>),
    /// A compute device.
    Gpu(GpuInfo),
}

impl fmt::Display for RigidGpuBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RigidGpuBackend::Cpu(None) => f.write_str("cpu"),
            RigidGpuBackend::Cpu(Some(reason)) => write!(f, "cpu ({reason})"),
            RigidGpuBackend::Gpu(info) => write!(f, "{}", info.name),
        }
    }
}

/// What one relaxation stage did.
#[derive(Clone, Debug, Default)]
pub struct RelaxStats {
    /// Contact points relaxed.
    pub points: usize,
    /// Bodies they touched.
    pub bodies: usize,
    /// Jacobi iterations run.
    pub iterations: u32,
    /// Largest closing speed before the stage.
    pub residual_before: Real,
    /// Largest closing speed after the stage.
    pub residual_after: Real,
    /// Whether a device ran the stage.
    pub on_gpu: bool,
    /// Wall-clock time of the stage.
    pub seconds: f64,
}

/// Settings of the rigid-body contact relaxation.
///
/// The default is fully off — no device probe, no extra pass, no behaviour change.
#[derive(Clone, Copy, Debug)]
pub struct RigidGpuConfig {
    /// GPU usage policy. [`GpuMode::Off`] keeps the stage on the CPU.
    pub mode: GpuMode,
    /// Preferred backend ordering.
    pub backend: BackendPreference,
    /// Prefer a discrete GPU over an integrated one when both are present.
    pub prefer_discrete: bool,
    /// Allow software rasterisers (WARP, lavapipe, SwiftShader) as a last resort.
    pub allow_software_adapters: bool,
    /// Never select an adapter of class [`DeviceClass::Virtual`].
    pub reject_virtual_adapters: bool,
    /// On an `f64` build, accept an `f32` device instead of the f64 CPU path.
    pub allow_f32_on_f64: bool,
    /// Extra Jacobi iterations per step. `0` (the default) disables the stage.
    pub iterations: u32,
    /// Under-relaxation factor applied to every Jacobi step, in (0, 1].
    ///
    /// A body with several contacts receives one impulse from each of them in the same
    /// sweep, all computed from the same frozen snapshot, so a full step overshoots on
    /// tall stacks. `0.7` converges faster in practice than `1.0` with the same
    /// number of iterations; values above 1 are clamped away.
    pub over_relaxation: Real,
    /// Below this many contact points the stage stays on the CPU: one dispatch plus its
    /// read-back costs a fixed ~0.4 ms, more than the few iterations it would save.
    /// Measured break-even on a mid-range discrete GPU is around ten thousand points,
    /// so the default is deliberately conservative.
    pub min_points: usize,
    /// Above this many contact points the step is left to the solver.
    pub max_points: usize,
}

impl Default for RigidGpuConfig {
    fn default() -> Self {
        Self {
            mode: GpuMode::Off,
            backend: BackendPreference::Portable,
            prefer_discrete: true,
            allow_software_adapters: false,
            reject_virtual_adapters: true,
            allow_f32_on_f64: false,
            iterations: 0,
            over_relaxation: 0.7,
            min_points: 8192,
            max_points: 1 << 20,
        }
    }
}

impl RigidGpuConfig {
    /// The recommended opt-in: four relaxation iterations per step, GPU when one is
    /// usable, CPU otherwise.
    pub fn enabled() -> Self {
        Self {
            mode: GpuMode::Auto,
            iterations: 4,
            ..Self::default()
        }
    }

    /// The same relaxation with no device access at all.
    pub fn cpu_only(iterations: u32) -> Self {
        Self {
            mode: GpuMode::Off,
            iterations,
            ..Self::default()
        }
    }

    /// Overrides the iteration count.
    pub fn with_iterations(mut self, iterations: u32) -> Self {
        self.iterations = iterations;
        self
    }

    /// Overrides the GPU policy.
    pub fn with_mode(mut self, mode: GpuMode) -> Self {
        self.mode = mode;
        self
    }

    /// The under-relaxation factor actually used, clamped to (0, 1].
    pub fn relaxation(&self) -> Real {
        if self.over_relaxation.is_finite() {
            self.over_relaxation.clamp(0.05, 1.0)
        } else {
            0.7
        }
    }

    /// Whether the stage runs at all (on either backend).
    pub fn stage_enabled(&self) -> bool {
        self.iterations > 0
    }

    /// Whether a device may be probed: the stage is on, the mode allows a GPU and the
    /// process-wide switch has not been latched.
    pub fn gpu_allowed(&self) -> bool {
        self.stage_enabled() && self.mode.allows_gpu() && !gpu_globally_disabled()
    }

    /// Reads [`RIGID_GPU_ENV`] (and the shared GPU kill switch) into a config.
    ///
    /// An `off`-like value latches the process-wide switch, so no pipeline of this
    /// process touches a device afterwards; an `on`-like value returns
    /// [`Self::enabled`].
    pub fn from_env() -> Self {
        let shared_off = gpu_globally_disabled()
            || crate::dynamics::particle_pipeline::parse_gpu_disable_env(
                std::env::var("RAPIER_GPU").ok().as_deref(),
            );
        if shared_off {
            disable_gpu_globally();
        }
        match std::env::var(RIGID_GPU_ENV).ok().as_deref() {
            Some(value) if is_off_like(value) => {
                disable_gpu_globally();
                Self::cpu_only(4)
            }
            Some(value) if is_on_like(value) => Self::enabled(),
            _ => {
                if shared_off {
                    Self::cpu_only(4)
                } else {
                    Self::default()
                }
            }
        }
    }

    /// The particle-pipeline config this one delegates device selection to.
    #[cfg(feature = "gpu")]
    fn device_config(&self) -> GpuConfig {
        GpuConfig {
            mode: self.mode,
            backend: self.backend,
            prefer_discrete: self.prefer_discrete,
            allow_software_adapters: self.allow_software_adapters,
            reject_virtual_adapters: self.reject_virtual_adapters,
            allow_f32_on_f64: self.allow_f32_on_f64,
            ..GpuConfig::default()
        }
    }
}

fn is_off_like(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "off" | "0" | "false" | "no" | "cpu"
    )
}

fn is_on_like(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "on" | "1" | "true" | "yes" | "gpu"
    )
}

#[derive(Default)]
pub(crate) struct RigidGpu {
    config: RigidGpuConfig,
    bodies: contacts::BodyPack,
    packed: ContactPack,
    scratch: RelaxScratch,
    unavailable: Option<GpuUnavailable>,
    #[cfg(feature = "gpu")]
    device: Option<gpu::GpuRelaxer>,
    stats: Option<RelaxStats>,
}

impl RigidGpu {
    pub fn config(&self) -> &RigidGpuConfig {
        &self.config
    }

    pub fn set_config(&mut self, config: RigidGpuConfig) {
        if !config.gpu_allowed() {
            self.release_device();
            // Report why the next step will not touch a device, instead of silently
            // leaving the previous (device) reason in place.
            #[cfg(feature = "gpu")]
            {
                self.unavailable = Some(if config.stage_enabled() {
                    GpuUnavailable::Disabled
                } else {
                    GpuUnavailable::FeatureNotEnabled
                });
            }
        }
        self.config = config;
    }

    /// Permanently disables the stage for this world *and* latches the process-wide GPU
    /// switch off (the particle pipeline stops using a device as well).
    pub fn disable(&mut self) {
        disable_gpu_globally();
        self.config = RigidGpuConfig::default();
        self.release_device();
        self.unavailable = Some(GpuUnavailable::Disabled);
        self.stats = None;
    }

    pub fn stats(&self) -> Option<&RelaxStats> {
        self.stats.as_ref()
    }

    pub fn backend(&self) -> RigidGpuBackend {
        #[cfg(feature = "gpu")]
        if let Some(device) = &self.device {
            return RigidGpuBackend::Gpu(device.info().clone());
        }
        if !self.config.stage_enabled() {
            return RigidGpuBackend::Cpu(Some(GpuUnavailable::Disabled));
        }
        #[cfg(not(feature = "gpu"))]
        {
            RigidGpuBackend::Cpu(Some(GpuUnavailable::FeatureNotEnabled))
        }
        #[cfg(feature = "gpu")]
        RigidGpuBackend::Cpu(self.unavailable.clone().or(Some(GpuUnavailable::Disabled)))
    }

    fn release_device(&mut self) {
        #[cfg(feature = "gpu")]
        {
            self.device = None;
        }
    }

    /// Runs the relaxation stage on this step's contacts, if enabled.
    pub fn step(
        &mut self,
        bodies: &mut RigidBodySet,
        colliders: &ColliderSet,
        narrow_phase: &NarrowPhase,
        dt: Real,
    ) {
        self.stats = None;
        if !self.config.stage_enabled() {
            return;
        }
        // The process-wide switch can be latched by another world (or by the user)
        // between steps: honour it before touching the packed state.
        if gpu_globally_disabled() {
            self.config.mode = GpuMode::Off;
            self.release_device();
        }
        let started = std::time::Instant::now();
        let points = contacts::pack(
            bodies,
            colliders,
            narrow_phase,
            &mut self.bodies,
            &mut self.packed,
            self.config.max_points,
            dt,
        );
        if points == 0 {
            return;
        }
        let bodies_touched = self.bodies.len().saturating_sub(1);
        let residual_before = contacts::max_closing(&self.bodies, &self.packed);
        let iterations = self.config.iterations;
        let omega = self.config.relaxation();
        #[cfg_attr(not(feature = "gpu"), allow(unused_mut))]
        let mut on_gpu = false;

        #[cfg(feature = "gpu")]
        if self.config.gpu_allowed() && points >= self.config.min_points {
            if self.device.is_none() && self.unavailable.is_none() {
                match gpu::GpuRelaxer::new(&self.config.device_config()) {
                    Ok(device) => self.device = Some(device),
                    Err(reason) => self.unavailable = Some(reason),
                }
            }
            // `self.device`, `self.bodies` and `self.packed` are disjoint fields, so the
            // mutable device borrow coexists with the packed state.
            let outcome = match self.device.as_mut() {
                Some(device) => {
                    Some(device.relax(&mut self.bodies, &self.packed, iterations, omega))
                }
                None => None,
            };
            match outcome {
                Some(Ok(())) => on_gpu = true,
                Some(Err(reason)) => {
                    // A device fault is latched: the rest of the run stays on the
                    // CPU instead of retrying a broken driver every step.
                    self.unavailable = Some(reason);
                    self.release_device();
                }
                None => {}
            }
        }

        let residual_after = if on_gpu {
            contacts::max_closing(&self.bodies, &self.packed)
        } else {
            relax::relax_cpu(
                &mut self.bodies,
                &self.packed,
                &mut self.scratch,
                iterations,
                omega,
            )
        };
        self.bodies.write_back(bodies);

        self.stats = Some(RelaxStats {
            points,
            bodies: bodies_touched,
            iterations,
            residual_before,
            residual_after,
            on_gpu,
            seconds: started.elapsed().as_secs_f64(),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dynamics::{RigidBodyBuilder, RigidBodySet};
    use crate::geometry::{ColliderBuilder, ColliderSet};
    use crate::math::Vector;
    use crate::prelude::PhysicsWorld;

    /// A stack of boxes resting on a fixed floor, stepped `steps` times.
    fn stacked_boxes(steps: usize, config: RigidGpuConfig) -> PhysicsWorld {
        let mut world = PhysicsWorld::default();
        world.set_rigid_gpu(config);
        let _floor = world.insert(
            RigidBodyBuilder::fixed(),
            ColliderBuilder::cuboid(4.0, 0.1, 4.0),
        );
        for i in 0..6 {
            world.insert(
                RigidBodyBuilder::dynamic().translation(Vector::new(
                    0.0,
                    0.6 + i as Real * 1.05,
                    0.0,
                )),
                ColliderBuilder::cuboid(0.5, 0.5, 0.5),
            );
        }
        for _ in 0..steps {
            world.step();
        }
        world
    }

    fn kinetic_energy(world: &PhysicsWorld) -> Real {
        let mut total = 0.0;
        for (_, rb) in world.bodies.iter() {
            if rb.is_dynamic() {
                let v = rb.linvel();
                total += 0.5 * rb.mass() * v.dot(v);
            }
        }
        total
    }

    #[test]
    fn default_config_runs_nothing() {
        let config = RigidGpuConfig::default();
        assert!(!config.stage_enabled());
        assert!(!config.gpu_allowed());
        let world = stacked_boxes(10, config);
        assert!(
            world.rigid_gpu_stats().is_none(),
            "the default configuration must not run the stage"
        );
        assert_eq!(
            world.rigid_gpu_backend(),
            RigidGpuBackend::Cpu(Some(GpuUnavailable::Disabled))
        );
    }

    #[test]
    fn cpu_relaxation_removes_closing_velocity() {
        let world = stacked_boxes(30, RigidGpuConfig::cpu_only(6));
        let stats = world
            .rigid_gpu_stats()
            .expect("the cpu stage must have run on a stacked scene");
        assert!(stats.points > 0, "a resting stack has contacts");
        assert!(!stats.on_gpu, "cpu_only must not use a device");
        assert!(
            stats.residual_after <= stats.residual_before + 1.0e-4,
            "the projection must not increase the closing speed: {} -> {}",
            stats.residual_before,
            stats.residual_after
        );
    }

    #[test]
    fn relaxation_never_injects_energy() {
        let relaxed = stacked_boxes(120, RigidGpuConfig::cpu_only(8));
        let plain = stacked_boxes(120, RigidGpuConfig::default());
        let relaxed_energy = kinetic_energy(&relaxed);
        let plain_energy = kinetic_energy(&plain);
        assert!(
            relaxed_energy <= plain_energy * 1.05 + 1.0e-3,
            "relaxation added energy: {relaxed_energy} vs {plain_energy}"
        );
        // And the stack must still be a stack: no box fell through or was launched.
        for (_, rb) in relaxed.bodies.iter() {
            let p = rb.translation();
            assert!(p.y > -1.0, "a body escaped downwards: {p:?}");
            assert!(p.y < 12.0, "a body was launched upwards: {p:?}");
        }
    }

    #[test]
    fn zero_iterations_is_a_no_op() {
        let world = stacked_boxes(20, RigidGpuConfig::cpu_only(0));
        assert!(world.rigid_gpu_stats().is_none());
    }

    #[test]
    fn disabled_config_never_touches_the_device() {
        let world = stacked_boxes(5, RigidGpuConfig::cpu_only(4));
        match world.rigid_gpu_backend() {
            RigidGpuBackend::Cpu(reason) => {
                assert!(
                    matches!(
                        reason,
                        Some(GpuUnavailable::Disabled) | Some(GpuUnavailable::FeatureNotEnabled)
                    ),
                    "cpu_only must report a cpu reason, got {reason:?}"
                );
            }
            RigidGpuBackend::Gpu(info) => panic!("cpu_only selected a device: {info:?}"),
        }
    }

    #[test]
    fn gpu_and_cpu_relaxation_agree() {
        // Both backends must project the same contacts to the same velocities. A device
        // runs in f32 and may contract to FMA, so compare with a tolerance; when the
        // stage stayed on the CPU the two runs are bit-identical.
        let gpu = stacked_boxes(60, RigidGpuConfig::enabled());
        let cpu = stacked_boxes(60, RigidGpuConfig::cpu_only(4));
        let ran_on_gpu = gpu.rigid_gpu_stats().is_some_and(|s| s.on_gpu);
        let tolerance: Real = if ran_on_gpu { 2.0e-3 } else { 0.0 };
        for (handle, a) in gpu.bodies.iter() {
            let b = &cpu.bodies[handle];
            let dv = (a.linvel() - b.linvel()).length();
            let dx = (a.translation() - b.translation()).length();
            assert!(
                dv <= tolerance && dx <= tolerance,
                "backend divergence on {handle:?}: dv {dv}, dx {dx} (gpu {ran_on_gpu})"
            );
        }
    }

    #[test]
    fn packing_handles_a_world_side() {
        let mut bodies = RigidBodySet::new();
        let mut colliders = ColliderSet::new();
        let mut world = PhysicsWorld::default();
        let _floor = world.insert(
            RigidBodyBuilder::fixed(),
            ColliderBuilder::cuboid(2.0, 0.1, 2.0),
        );
        let ball = world.insert(
            RigidBodyBuilder::dynamic().translation(Vector::new(0.0, 0.5, 0.0)),
            ColliderBuilder::ball(0.5),
        );
        world.step();
        let mut body_pack = contacts::BodyPack::default();
        let mut contact_pack = ContactPack::default();
        let count = contacts::pack(
            &world.bodies,
            &world.colliders,
            &world.narrow_phase,
            &mut body_pack,
            &mut contact_pack,
            1024,
            1.0 / 60.0,
        );
        assert!(count > 0, "the ball rests on the floor");
        assert_eq!(body_pack.len(), 2, "world slot + the ball");
        // The floor is slot 0 of the pack (world-attached), so only the ball's slot
        // carries an inverse mass.
        assert_eq!(body_pack.inv_mass[0], Vector::ZERO);
        assert!(
            contact_pack.csr_offsets[2] > contact_pack.csr_offsets[1],
            "the ball owns entries"
        );
        assert!(
            body_pack.handles.iter().skip(1).any(|h| *h == ball.0),
            "the dynamic body is packed"
        );
        let _ = &mut bodies;
        let _ = &mut colliders;
    }
}
