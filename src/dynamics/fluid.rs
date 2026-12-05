//! Fluid-body (SPH — Smoothed-Particle Hydrodynamics) support — Phase 0.
//!
//! This module is the **data-structure + particle integrator** skeleton for
//! incompressible-fluid simulation, on par with `soft_body.rs` (Phase 0). It is
//! intentionally independent of the SoA SIMD solver boundary so it can be
//! compiled and unit-tested in isolation.
//!
//! ## Design notes
//!
//! Roadmap history is tracked in the project's planning docs (not shipped).
//!
//! * A fluid is a cloud of `FluidParticle`s. Each carries position, velocity,
//!   accumulated force, mass, and (per-step) density / pressure.
//! * Integration is **semi-implicit (symplectic) Euler**: velocities first
//!   (`v += dt·a`), then positions (`x += dt·v`) — the same operation order used
//!   by `SoftBody::integrate` and the rigid-body integrator, keeping the
//!   floating-point sequence bit-identical across runs under
//!   `enhanced-determinism`.
//! * SPH kernels (Poly6 density, Spiky pressure gradient, viscosity Laplacian)
//!   are implemented locally in `f64` (reusing `crate::math::Vector`/`Real`),
//!   so the fork stays self-contained — it does **not** depend on `mps-formula`
//!   (which keeps its own SPH formula layer for the mps-core estimation FFI).
//! * Neighbour search is naive O(n²) in the reference implementation, and a
//!   spill-free uniform grid in the pipeline (see
//!   [`particle_pipeline::grid`](crate::dynamics::particle_pipeline::grid)).
//!
//! Phase 0 = data structures + SPH force model + integrator + tests. Later
//! phases wire `FluidWorld` into `PhysicsWorld` and add rigid-body coupling.

use crate::alloc_prelude::Vec;
use crate::dynamics::particle_pipeline::{
    ForceFieldSet, GpuConfig, GpuMode, ParticleBackend, ParticlePipeline, ParticleStats,
    PipelineLimits, SoaParticles, StepOptions, StepParams,
};
use crate::math::{Real, Vector};

/// A single SPH fluid particle.
#[derive(Clone, Debug)]
pub struct FluidParticle {
    /// Current world-space position.
    pub pos: Vector,
    /// Current world-space linear velocity.
    pub vel: Vector,
    /// Accumulated acceleration for the current step (cleared each `step`).
    pub accel: Vector,
    /// Particle mass (> 0).
    pub mass: Real,
    /// Recomputed each step: local SPH density (Poly6 sum of neighbour masses).
    pub density: Real,
    /// Recomputed each step: pressure `max(gas·(density − rest_density), 0)`.
    pub pressure: Real,
}

impl FluidParticle {
    /// Creates a free fluid particle.
    pub fn new(pos: Vector, vel: Vector, mass: Real) -> Self {
        Self {
            pos,
            vel,
            accel: Vector::ZERO,
            mass,
            density: 0.0,
            pressure: 0.0,
        }
    }
}

/// SPH tunable parameters for a [`FluidWorld`].
#[derive(Clone, Copy, Debug)]
pub struct FluidParams {
    /// Smoothing radius `h` — kernel cutoff. Particles farther than `h` do not
    /// interact. Must be `> 0`.
    pub smoothing_radius: Real,
    /// Equation-of-state gas constant `k` (Tait/Murnaghan stiffness).
    pub gas_constant: Real,
    /// Rest density `ρ₀` (target density at rest). Must be `> 0`.
    pub rest_density: Real,
    /// Dynamic viscosity `μ` (velocity-diffusion / cohesion). `>= 0`.
    pub viscosity: Real,
    /// Surface tension coefficient `σ` (optional, Phase 0 keeps it for API
    /// completeness; the force model uses it as an extra inward pull toward the
    /// local centroid of neighbours). `>= 0`.
    pub surface_tension: Real,
    /// Constant body acceleration (typically gravity).
    pub gravity: Vector,
}

impl Default for FluidParams {
    fn default() -> Self {
        Self {
            smoothing_radius: 1.0,
            gas_constant: 100.0,
            rest_density: 1000.0,
            viscosity: 0.1,
            surface_tension: 0.0,
            gravity: Vector::ZERO,
        }
    }
}

/// A cloud of `FluidParticle`s sharing one set of [`FluidParams`].
///
/// # Execution model
///
/// A fluid runs on the [`particle_pipeline`] — SoA storage, 4/8-wide SIMD kernels,
/// a push/pop-parallel pair stage, persistent force fields and a one-dimensional
/// (cell-ordered) streaming layout. The pipeline picks its backend once, on the
/// first step:
///
/// * a usable GPU (Vulkan/DX12/Metal/GL through wgpu) runs the pair stage on the
///   device,
/// * anything else (no GPU, unsupported driver, the `gpu` cargo feature disabled,
///   [`GpuMode::Off`], [`RAPIER_GPU`](crate::dynamics::particle_pipeline::GPU_DISABLE_ENV))
///   runs the CPU implementation,
/// * a device that fails *during* the run demotes the fluid to the CPU for the
///   rest of its life instead of failing the simulation.
///
/// [`particle_pipeline`]: crate::dynamics::particle_pipeline
#[derive(Clone, Debug)]
pub struct FluidWorld {
    /// Particles. Index into this `Vec` is the particle id.
    pub particles: Vec<FluidParticle>,
    /// Shared SPH parameters.
    pub params: FluidParams,
    /// Execution settings of the particle pipeline (stack mode, SIMD, GPU policy).
    pub pipeline_settings: ParticleSettings,
    /// The heterogeneous pipeline (SoA buffers, grid, pair list, GPU device).
    pub(crate) pipeline: ParticlePipeline,
}

/// Execution settings of one [`FluidWorld`].
///
/// The GPU policy is read once, when the fluid steps for the first time, and is
/// consulted again on every step so the permanent switches
/// ([`disable_gpu_globally`], [`FluidWorld::disable_gpu`]) apply immediately.
#[derive(Clone, Debug, Default)]
pub struct ParticleSettings {
    /// GPU policy, adapter ranking, particle threshold, precision policy.
    pub gpu: GpuConfig,
    /// Per-step kernel options (stack traversal mode, SIMD, parallelism).
    pub options: StepOptions,
    /// Structural limits (cells, pairs, particles).
    pub limits: PipelineLimits,
}

impl ParticleSettings {
    /// Settings that never touch a GPU.
    pub fn cpu_only() -> Self {
        Self {
            gpu: GpuConfig::cpu_only(),
            ..Self::default()
        }
    }
}

impl FluidWorld {
    /// Creates an empty fluid world with the given parameters.
    pub fn new(params: FluidParams) -> Self {
        Self {
            particles: Vec::new(),
            params,
            pipeline_settings: ParticleSettings::default(),
            pipeline: ParticlePipeline::new(),
        }
    }

    /// Number of particles.
    pub fn len(&self) -> usize {
        self.particles.len()
    }

    /// True when there are no particles.
    pub fn is_empty(&self) -> bool {
        self.particles.is_empty()
    }

    /// Replaces the execution settings (GPU policy, stack mode, limits).
    ///
    /// The GPU policy is resolved on the next step, so switching to
    /// [`ParticleSettings::cpu_only`] releases the device.
    pub fn set_pipeline_settings(&mut self, settings: ParticleSettings) {
        self.pipeline.gpu = settings.gpu;
        self.pipeline.options = settings.options;
        self.pipeline.limits = settings.limits;
        if !self.pipeline.gpu.gpu_allowed() {
            self.pipeline.disable_gpu();
        }
        self.pipeline_settings = settings;
    }

    /// Permanently disable GPU compute for this fluid (releases the device now).
    ///
    /// This is the per-fluid switch; [`disable_gpu_globally`] is the process-wide
    /// one and [`RAPIER_GPU`](crate::dynamics::particle_pipeline::GPU_DISABLE_ENV)
    /// is the environment-level one. All three latch: there is no re-enable.
    pub fn disable_gpu(&mut self) {
        self.pipeline_settings.gpu.mode = GpuMode::Off;
        self.pipeline.gpu.mode = GpuMode::Off;
        self.pipeline.disable_gpu();
    }

    /// Where the last step ran (GPU identity, or the CPU and why it is not on a GPU).
    pub fn backend(&self) -> &ParticleBackend {
        self.pipeline.backend()
    }

    /// `true` when the last step ran on a GPU.
    pub fn is_gpu(&self) -> bool {
        self.pipeline.backend().is_gpu()
    }

    /// Statistics of the last step (particles, pairs, stack pushes/pops, backend).
    pub fn stats(&self) -> ParticleStats {
        self.pipeline.stats()
    }

    /// The persistent force fields acting on this fluid (gravity-like fields,
    /// wind, vortices, attractors, drag).
    pub fn fields(&self) -> &ForceFieldSet {
        &self.pipeline.fields
    }

    /// The persistent force fields, mutably (register/remove fields).
    pub fn fields_mut(&mut self) -> &mut ForceFieldSet {
        &mut self.pipeline.fields
    }

    /// The SoA view of the last step (read-only).
    ///
    /// The pipeline keeps the cloud in structure-of-arrays form between steps; this
    /// gives access to the per-attribute arrays, the cell-ordered mirror and the
    /// one-dimensional stream view.
    pub fn soa(&self) -> &SoaParticles {
        self.pipeline.cloud()
    }

    /// Appends a particle, returning its index.
    pub fn add_particle(&mut self, pos: Vector, vel: Vector, mass: Real) -> usize {
        let i = self.particles.len();
        self.particles.push(FluidParticle::new(pos, vel, mass));
        i
    }

    /// SPH Poly6 kernel `W(r, h)` — used for density estimation.
    ///
    /// Kept as the documentation-grade reference of the kernel the pipeline
    /// vectorises ([`SphKernels::poly6`]); the step itself does not call it.
    ///
    /// [`SphKernels::poly6`]: crate::dynamics::particle_pipeline::simd::SphKernels::poly6
    #[allow(dead_code, clippy::unnecessary_cast)]
    fn poly6(distance: Real, h: Real) -> Real {
        if distance >= h {
            return 0.0;
        }
        let h2 = h * h;
        let r2 = distance * distance;
        let diff = h2 - r2;
        if diff <= 0.0 {
            return 0.0;
        }
        315.0 / (64.0 * core::f64::consts::PI as Real * h.powi(9)) * diff.powi(3)
    }

    /// SPH Spiky pressure-gradient kernel `∇W(r, h)` (points from neighbour to
    /// self, i.e. along `-r̂` scaled by the spiky slope). Returns the zero vector
    /// when `distance <= 0` or `>= h`.
    ///
    /// Reference implementation of [`SphKernels::spiky`], not called by the step.
    ///
    /// [`SphKernels::spiky`]: crate::dynamics::particle_pipeline::simd::SphKernels::spiky
    #[allow(dead_code, clippy::unnecessary_cast)]
    fn spiky_gradient(offset: Vector, h: Real) -> Vector {
        let distance = offset.length();
        if distance <= 1e-9 || distance >= h {
            return Vector::ZERO;
        }
        let diff = h - distance;
        // -r̂ · (45 / (π h⁶)) · (h - r)²  — standard spiky gradient.
        -offset / distance * (45.0 / (core::f64::consts::PI as Real * h.powi(6)) * diff * diff)
    }

    /// SPH viscosity Laplacian `∇²W(r, h)`.
    ///
    /// Reference implementation of
    /// [`SphKernels::viscosity_laplacian`], not called by the step.
    ///
    /// [`SphKernels::viscosity_laplacian`]: crate::dynamics::particle_pipeline::simd::SphKernels::viscosity_laplacian
    #[allow(dead_code, clippy::unnecessary_cast)]
    fn viscosity_laplacian(distance: Real, h: Real) -> Real {
        if distance >= h {
            return 0.0;
        }
        45.0 / (core::f64::consts::PI as Real * h.powi(6)) * (h - distance)
    }

    /// Advance the fluid by one timestep `dt` using semi-implicit Euler.
    ///
    /// The step runs on the [`particle_pipeline`](crate::dynamics::particle_pipeline):
    ///
    /// 1. **persistent fields** — every registered [`ForceFieldSet`] entry plus
    ///    `params.gravity` are (re)applied (they persist across steps; transient
    ///    entries drain at the end of the step);
    /// 2. **density / pressure** — the SPH Poly6 kernel over the neighbour pairs of
    ///    the uniform grid, `LANES` particles at a time (explicit SIMD) on the CPU
    ///    or on the GPU when one is available;
    /// 3. **force** — pressure + viscosity + surface tension, pushed as canonical
    ///    pairs and popped per particle bucket;
    /// 4. **integration** — semi-implicit Euler, then containment of non-finite
    ///    states.
    pub fn step(&mut self, dt: Real) {
        let n = self.particles.len();
        if n == 0 {
            return;
        }

        // Keep the pipeline settings in sync with the public field, so a user who
        // assigned `FluidWorld::pipeline_settings` directly gets them honoured.
        self.pipeline.gpu = self.pipeline_settings.gpu;
        self.pipeline.options = self.pipeline_settings.options;
        self.pipeline.limits = self.pipeline_settings.limits;
        let step = StepParams {
            dt,
            gravity: self.params.gravity,
        };
        let params = self.params;
        self.pipeline.step(&mut self.particles, &params, step);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params() -> FluidParams {
        FluidParams {
            smoothing_radius: 1.0,
            gas_constant: 100.0,
            rest_density: 1000.0,
            viscosity: 0.0,
            surface_tension: 0.0,
            gravity: Vector::new(0.0, -9.81, 0.0),
        }
    }

    #[test]
    fn sph_single_particle_free_fall_is_analytic() {
        // One particle, no neighbours → no pressure/viscosity, pure gravity.
        let mut fw = FluidWorld::new(params());
        fw.add_particle(Vector::new(0.0, 0.0, 0.0), Vector::ZERO, 1.0);
        let dt = 1.0 / 60.0;
        for _ in 0..60 {
            fw.step(dt);
        }
        let p = &fw.particles[0];
        // Semi-implicit Euler under constant gravity: x(t) = ½ g t² + ½ g·dt·t
        // (an O(dt) drift vs the analytic ½ g t²). With dt = 1/60 and t = 1 s the
        // drift is ≈ 0.082, so we assert within 0.1 and that it falls monotonically.
        let expected = 0.5 * (-9.81) * 1.0 * 1.0;
        assert!(
            (p.pos.y - expected).abs() < 0.1,
            "free-fall y={} expected≈{}",
            p.pos.y,
            expected
        );
        assert!(p.pos.y < -4.0, "particle fell downward under gravity");
        assert!(p.pos.x.abs() < 1e-12 && p.pos.z.abs() < 1e-12);
    }

    #[test]
    fn sph_two_particles_repel_under_compression() {
        // Two particles closer than rest spacing → local density > rest_density
        // → positive pressure → they push apart (centre of mass stays fixed).
        // rest_density is set low (2.0) so the ~3.1 local density of two unit-mass
        // particles 0.1 apart exceeds it and yields positive pressure.
        let mut p = params();
        p.rest_density = 2.0;
        p.gas_constant = 200.0;
        p.viscosity = 0.0;
        let mut fw = FluidWorld::new(p);
        fw.add_particle(Vector::new(-0.05, 0.0, 0.0), Vector::ZERO, 1.0);
        fw.add_particle(Vector::new(0.05, 0.0, 0.0), Vector::ZERO, 1.0);
        let dt = 1.0 / 120.0;
        for _ in 0..60 {
            fw.step(dt);
        }
        let sep = (fw.particles[1].pos - fw.particles[0].pos).length();
        assert!(
            sep > 0.1,
            "compressed particles should repel, sep={sep} (started 0.1)"
        );
        // Centre of mass x/z stay at origin (symmetric start, symmetric forces).
        // y is free to fall under gravity (both particles drop together).
        let com = (fw.particles[0].pos + fw.particles[1].pos) / 2.0;
        assert!(
            com.x.abs() < 1e-9 && com.z.abs() < 1e-9,
            "centre of mass x/z should stay at origin, com={com:?}"
        );
    }

    #[test]
    fn sph_step_is_deterministic() {
        let mut a = FluidWorld::new(params());
        a.add_particle(Vector::new(0.0, 0.0, 0.0), Vector::ZERO, 1.0);
        a.add_particle(Vector::new(0.2, 0.1, 0.0), Vector::ZERO, 1.0);
        a.add_particle(Vector::new(-0.15, 0.05, 0.1), Vector::ZERO, 1.0);
        let mut b = a.clone();
        let dt = 1.0 / 60.0;
        for _ in 0..20 {
            a.step(dt);
            b.step(dt);
        }
        for (pa, pb) in a.particles.iter().zip(b.particles.iter()) {
            assert_eq!(pa.pos, pb.pos, "positions bit-identical across runs");
            assert_eq!(pa.vel, pb.vel, "velocities bit-identical across runs");
        }
    }

    /// A small block of fluid: enough particles for the pair stage to matter.
    fn block(n: usize) -> FluidWorld {
        let mut fw = FluidWorld::new(params());
        let side = (n as Real).cbrt().ceil().max(1.0) as usize;
        for i in 0..n {
            let x = (i % side) as Real * 0.4;
            let y = ((i / side) % side) as Real * 0.4;
            let z = (i / (side * side)) as Real * 0.4;
            fw.add_particle(Vector::new(x, y, z), Vector::ZERO, 1.0);
        }
        fw
    }

    #[test]
    fn gpu_and_cpu_fluid_steps_agree() {
        let settings = ParticleSettings {
            gpu: GpuConfig {
                // The device kernels are `f32`; accept that in this (possibly `f64`)
                // build, and let even a small cloud go to the device.
                allow_f32_on_f64: true,
                min_particles_for_gpu: 0,
                ..GpuConfig::default()
            },
            ..ParticleSettings::default()
        };

        let n = 64;
        let dt = 1.0 / 120.0;
        let mut cpu = block(n);
        cpu.set_pipeline_settings(ParticleSettings::cpu_only());
        let mut gpu = block(n);
        gpu.set_pipeline_settings(settings);

        for _ in 0..10 {
            cpu.step(dt);
            gpu.step(dt);
        }

        if !gpu.is_gpu() {
            // No adapter on this machine: the pipeline must still have run, on the
            // CPU, and produced bit-identical results.
            log::info!(
                "no gpu adapter available: the fluid ran on the cpu ({})",
                gpu.backend()
            );
            for (a, b) in cpu.particles.iter().zip(gpu.particles.iter()) {
                assert_eq!(a.pos, b.pos);
                assert_eq!(a.vel, b.vel);
            }
            return;
        }

        let tolerance = 1.0e-3;
        for (a, b) in cpu.particles.iter().zip(gpu.particles.iter()) {
            let scale = a.pos.length().max(1.0);
            assert!(
                (a.pos - b.pos).length() <= tolerance * scale,
                "position drift: cpu {:?} vs gpu {:?}",
                a.pos,
                b.pos
            );
            assert!(
                (a.vel - b.vel).length() <= tolerance * a.vel.length().max(1.0),
                "velocity drift: cpu {:?} vs gpu {:?}",
                a.vel,
                b.vel
            );
        }
    }

    #[test]
    fn disabling_the_gpu_latches_the_cpu_backend() {
        let mut fw = block(16);
        fw.set_pipeline_settings(ParticleSettings {
            gpu: GpuConfig {
                allow_f32_on_f64: true,
                min_particles_for_gpu: 0,
                ..GpuConfig::default()
            },
            ..ParticleSettings::default()
        });
        fw.step(1.0 / 60.0);
        fw.disable_gpu();
        assert!(
            !fw.is_gpu(),
            "a disabled fluid must not report a gpu backend"
        );
        assert_eq!(
            fw.backend().cpu_reason(),
            Some(&crate::dynamics::particle_pipeline::GpuUnavailable::Disabled),
            "the reason must be the permanent switch, not a device failure"
        );
        // And it stays on the CPU: the switch latches.
        fw.step(1.0 / 60.0);
        assert!(!fw.is_gpu());
        assert!(!fw.pipeline_settings.gpu.gpu_allowed());
    }

    /// Per-step timings of the three CPU/GPU configurations on a lattice.
    ///
    /// Ignored by default (it is a benchmark, not a test): run it with
    ///
    /// ```text
    /// cargo test -p rapier3d-f64 --features "gpu parallel" --lib \
    ///     bench_backends -- --ignored --nocapture
    /// ```
    ///
    /// to see the backend this machine actually picks, and whether the device is
    /// worth it at a given cloud size.
    #[test]
    #[ignore = "manual benchmark: prints per-step timings of every backend"]
    fn bench_backends() {
        fn lattice(side: usize, h: Real, mass: Real) -> FluidWorld {
            let mut p = params();
            p.smoothing_radius = h;
            p.rest_density = 320.0;
            p.gas_constant = 200.0;
            p.viscosity = 0.05;
            let mut fw = FluidWorld::new(p);
            let spacing = h * 0.5;
            for i in 0..side {
                for j in 0..side {
                    for k in 0..side {
                        fw.add_particle(
                            Vector::new(
                                i as Real * spacing,
                                j as Real * spacing,
                                k as Real * spacing,
                            ),
                            Vector::ZERO,
                            mass,
                        );
                    }
                }
            }
            fw
        }

        let dt = 1.0 / 120.0;
        for &side in &[16usize, 24] {
            let n = side * side * side;
            for mode in 0..3 {
                let mut fw = lattice(side, 0.3, 1.0);
                let settings = match mode {
                    0 => ParticleSettings::cpu_only(),
                    1 => ParticleSettings {
                        options: StepOptions {
                            cpu_parallel: false,
                            ..StepOptions::default()
                        },
                        ..ParticleSettings::cpu_only()
                    },
                    _ => ParticleSettings {
                        gpu: GpuConfig {
                            allow_f32_on_f64: true,
                            min_particles_for_gpu: 0,
                            ..GpuConfig::default()
                        },
                        ..ParticleSettings::default()
                    },
                };
                fw.set_pipeline_settings(settings);
                // Warm-up (device creation, first dispatch, allocation growth).
                for _ in 0..3 {
                    fw.step(dt);
                }
                let steps = if n > 50_000 { 5 } else { 20 };
                let started = std::time::Instant::now();
                for _ in 0..steps {
                    fw.step(dt);
                }
                let per_step = started.elapsed().as_secs_f64() / steps as f64;
                let stats = fw.stats();
                std::println!(
                    "n={:6} {:<44} {:9.3} ms/step  pairs={:9}  cells={:5}",
                    n,
                    match mode {
                        0 => alloc::format!("cpu parallel ({} workers)", stats.lanes),
                        1 => alloc::format!("cpu serial"),
                        _ => alloc::format!("{}", fw.backend()),
                    },
                    per_step * 1.0e3,
                    stats.pairs,
                    stats.cells,
                );
            }
        }
    }
}
