//! SoA storage for particle clouds.
//!
//! # Why SoA
//!
//! The legacy particle path ([`FluidParticle`]) is an array of structs: one
//! cache line holds *one* particle's position, velocity, mass, density, pressure
//! and force. Any kernel that walks one attribute of many particles (density
//! pass: `Σ m_j W ;` force pass: `Σ … ∇W ;` integration: `v += a dt`) drags the
//! other attributes into cache and cannot be vectorised: the lanes of a SIMD
//! register would be different attributes of the same particle.
//!
//! This module stores the same data **structure of arrays**: one array per
//! attribute, each padded to a multiple of the SIMD width, so
//!
//! * a kernel chunk is `LANES` consecutive particles of *one* attribute, i.e. a
//!   register's worth of independent work (explicit SIMD, see
//!   [`crate::dynamics::particle_pipeline::simd`]),
//! * a GPU storage buffer is a single contiguous `array<f32>` per attribute
//!   ([`SoaParticles::pack_gpu`]),
//! * the streaming passes of the force stage read the one-dimensional
//!   cell-ordered mirror in plain increasing address order
//!   (see [`SoaParticles::stream`]).
//!
//! # The two buffers
//!
//! [`SoaParticles`] owns the *canonical* SoA (slice order == particle id order,
//! so it is the buffer that is written back to the user-visible particle list),
//! plus a *reordered* SoA ([`SoaParticles::reorder`]) whose slice order is the
//! grid's cell-major order. The density and force kernels run over the reordered
//! buffer (so a cell's particles are contiguous, and popping a cell slot is a
//! sequential read) while writing results through a `perm` indirection to the
//! canonical buffer.

use crate::alloc_prelude::*;
use crate::math::{Real, Vector};

/// The number of `Real`s a lane group holds: the engine's SIMD width (4 by
/// default, 8 with the `simd8` feature).
pub const LANES: usize = parry::math::SIMD_WIDTH;

/// A structure-of-arrays position or velocity buffer: `LANES` unit-stride arrays.
///
/// `chunks` is the number of complete lane groups; the tail
/// (`len % LANES`) particles live in the same arrays at the same indices, so
/// `data[axis][i]` is always particle `i` component `axis`, for every `i`. A
/// partial chunk is simply masked by the kernel (its padding lanes are zero and
/// flagged by [`SoaParticles::padded_len`]).
#[derive(Clone, Debug, Default)]
pub struct SoaVec {
    data: [Vec<Real>; 3],
    len: usize,
    padded_len: usize,
}

impl SoaVec {
    /// Empty buffer.
    pub fn new() -> Self {
        Self::with_len(0)
    }

    /// Empty buffer with room for `len` particles.
    pub fn with_len(len: usize) -> Self {
        let padded_len = len.div_ceil(LANES) * LANES;
        Self {
            data: [
                vec![0.0; padded_len],
                vec![0.0; padded_len],
                vec![0.0; padded_len],
            ],
            len,
            padded_len,
        }
    }

    /// Number of particles.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// `true` when the buffer holds no particle.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Number of slots (`len` rounded up to the SIMD width).
    #[inline]
    pub fn padded_len(&self) -> usize {
        self.padded_len
    }

    /// The `axis` component array (length [`Self::padded_len`]).
    #[inline]
    pub fn axis(&self, axis: usize) -> &[Real] {
        &self.data[axis]
    }

    /// The `axis` component array, mutable.
    #[inline]
    pub fn axis_mut(&mut self, axis: usize) -> &mut [Real] {
        &mut self.data[axis]
    }

    /// The three component arrays.
    #[inline]
    pub fn axes(&self) -> &[Vec<Real>; 3] {
        &self.data
    }

    /// The three component arrays, mutable.
    #[inline]
    pub fn axes_mut(&mut self) -> &mut [Vec<Real>; 3] {
        &mut self.data
    }

    /// Resize, zero-filling new slots (keeps the allocations).
    pub fn resize(&mut self, len: usize) {
        let padded = len.div_ceil(LANES) * LANES;
        for axis in &mut self.data {
            axis.clear();
            axis.resize(padded, 0.0);
        }
        self.len = len;
        self.padded_len = padded;
    }

    /// Copy every component of `src` into this buffer (resizing as needed).
    pub fn copy_from(&mut self, src: &SoaVec) {
        if self.len != src.len {
            self.resize(src.len);
        }
        for axis in 0..3 {
            self.data[axis].copy_from_slice(&src.data[axis]);
        }
    }

    /// Gather one particle into a `Vector`.
    #[inline]
    pub fn get(&self, i: usize) -> Vector {
        Vector::new(self.data[0][i], self.data[1][i], self.data[2][i])
    }

    /// Scatter a `Vector` into one particle.
    #[inline]
    pub fn set(&mut self, i: usize, v: Vector) {
        self.data[0][i] = v.x;
        self.data[1][i] = v.y;
        self.data[2][i] = v.z;
    }

    /// Iterate `LANES` particles at a time (the SIMD kernel boundary).
    ///
    /// The returned iterator yields `(offset, [&[Real]; 3])` where every slice has
    /// exactly [`LANES`] entries, so a kernel can load a lane group with
    /// `SimdReal::from_arr([x[0], x[1], x[2], x[3]])`.
    pub fn lane_chunks(&self) -> impl Iterator<Item = (usize, [&[Real]; LANES])> {
        (0..self.chunks()).map(move |c| (c, self.chunk_slices(c)))
    }

    /// The `LANES` component slices of lane group `chunk`.
    #[inline]
    pub fn chunk_slices(&self, chunk: usize) -> [&[Real]; LANES] {
        let start = chunk * LANES;
        core::array::from_fn(|axis| &self.data[axis][start..start + LANES])
    }

    /// Number of complete lane groups.
    #[inline]
    pub fn chunks(&self) -> usize {
        self.padded_len / LANES
    }
}

/// A structure-of-arrays scalar buffer (one `Real` per particle).
#[derive(Clone, Debug, Default)]
pub struct SoaScalar {
    data: Vec<Real>,
    len: usize,
}

impl SoaScalar {
    /// Empty buffer.
    pub fn new() -> Self {
        Self::default()
    }

    /// Empty buffer with room for `len` particles.
    pub fn with_len(len: usize) -> Self {
        let padded = len.div_ceil(LANES) * LANES;
        Self {
            data: vec![0.0; padded],
            len,
        }
    }

    /// Number of particles.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// `true` when empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Resize, zero-filling new slots (keeps the allocation).
    pub fn resize(&mut self, len: usize) {
        let padded = len.div_ceil(LANES) * LANES;
        self.data.clear();
        self.data.resize(padded, 0.0);
        self.len = len;
    }

    /// The whole (padded) buffer.
    #[inline]
    pub fn as_slice(&self) -> &[Real] {
        &self.data
    }

    /// The whole (padded) buffer, mutable.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [Real] {
        &mut self.data
    }

    /// `LANES` consecutive values.
    #[inline]
    pub fn chunk(&self, chunk: usize) -> &[Real] {
        let start = chunk * LANES;
        &self.data[start..start + LANES]
    }

    /// Fill every slot with `value`.
    pub fn fill(&mut self, value: Real) {
        self.data.fill(value);
    }
}

/// The particle cloud in structure-of-arrays form.
///
/// Invariants: every buffer has the same `len`; every physical buffer is padded
/// to a multiple of [`LANES`] with zeros, so a SIMD chunk may read one lane past
/// `len` without reading another particle's data.
#[derive(Clone, Debug, Default)]
pub struct SoaParticles {
    /// World-space positions.
    pub pos: SoaVec,
    /// World-space velocities.
    pub vel: SoaVec,
    /// Accumulated acceleration of the current step.
    pub accel: SoaVec,
    /// Particle masses.
    pub mass: SoaScalar,
    /// SPH density (recomputed each step).
    pub density: SoaScalar,
    /// SPH pressure (recomputed each step).
    pub pressure: SoaScalar,
    /// Number of neighbours within the smoothing radius.
    pub neighbors: SoaScalar,
    /// Id of the particle each slot of the canonical buffer came from. Only
    /// identity before [`Self::reorder`]; afterwards `perm[slot] = original id`.
    perm: Vec<u32>,
    /// The cell-ordered mirror (slice order == grid slot order). Only filled by
    /// [`Self::reorder`].
    ordered: Option<Box<SoaParticles>>,
}

impl SoaParticles {
    /// Empty cloud.
    pub fn new() -> Self {
        Self::default()
    }

    /// Cloud with room for `len` particles, all attributes zeroed.
    pub fn with_len(len: usize) -> Self {
        Self {
            pos: SoaVec::with_len(len),
            vel: SoaVec::with_len(len),
            accel: SoaVec::with_len(len),
            mass: SoaScalar::with_len(len),
            density: SoaScalar::with_len(len),
            pressure: SoaScalar::with_len(len),
            neighbors: SoaScalar::with_len(len),
            perm: (0..len as u32).collect(),
            ordered: None,
        }
    }

    /// Number of particles.
    #[inline]
    pub fn len(&self) -> usize {
        self.pos.len()
    }

    /// `true` when there is no particle.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// `len` rounded up to the SIMD width.
    #[inline]
    pub fn padded_len(&self) -> usize {
        self.pos.padded_len()
    }

    /// Resize every attribute to `len` particles (keeps allocations).
    pub fn resize(&mut self, len: usize) {
        self.pos.resize(len);
        self.vel.resize(len);
        self.accel.resize(len);
        self.mass.resize(len);
        self.density.resize(len);
        self.pressure.resize(len);
        self.neighbors.resize(len);
        self.perm.clear();
        self.perm.extend(0..len as u32);
        self.ordered = None;
    }

    /// The permutation recorded by the last [`Self::reorder`] (`perm[slot]` is the
    /// canonical id of the particle stored at `slot` of the ordered buffer).
    #[inline]
    pub fn permutation(&self) -> &[u32] {
        &self.perm
    }

    /// The cell-ordered mirror produced by [`Self::reorder`] (if any).
    #[inline]
    pub fn ordered(&self) -> Option<&SoaParticles> {
        self.ordered.as_deref()
    }

    /// The cell-ordered mirror, mutably (if any).
    #[inline]
    pub fn ordered_mut(&mut self) -> Option<&mut SoaParticles> {
        self.ordered.as_deref_mut()
    }

    /// Read every attribute of particle `i`.
    #[inline]
    pub fn particle(&self, i: usize) -> SoaParticleView {
        SoaParticleView {
            pos: self.pos.get(i),
            vel: self.vel.get(i),
            accel: self.accel.get(i),
            mass: self.mass.as_slice()[i],
            density: self.density.as_slice()[i],
            pressure: self.pressure.as_slice()[i],
        }
    }

    /// Rebuild the cell-ordered mirror.
    ///
    /// `order[slot] = canonical id`: the grid's cell-major slot order (cells in
    /// ascending id, particles inside a cell in ascending id). The mirror holds
    /// every attribute copied to its slot, and `self.perm` records `order` so a
    /// write-back to the canonical buffer is a plain indexed store.
    pub fn reorder(&mut self, order: &[u32]) {
        debug_assert_eq!(order.len(), self.len());
        let mut ordered = match self.ordered.take() {
            Some(mut buffer) => {
                buffer.resize(self.len());
                buffer
            }
            None => Box::new(SoaParticles::with_len(self.len())),
        };
        let src_pos = &self.pos;
        let src_vel = &self.vel;
        // Gather by permutation. Axis-major so each source axis streams once.
        for axis in 0..3 {
            let dst = ordered.pos.axis_mut(axis);
            let src = src_pos.axis(axis);
            for (slot, &id) in order.iter().enumerate() {
                dst[slot] = src[id as usize];
            }
            let dst = ordered.vel.axis_mut(axis);
            let src = src_vel.axis(axis);
            for (slot, &id) in order.iter().enumerate() {
                dst[slot] = src[id as usize];
            }
        }
        {
            let src = self.mass.as_slice();
            let dst = ordered.mass.as_mut_slice();
            for (slot, &id) in order.iter().enumerate() {
                dst[slot] = src[id as usize];
            }
            let src = self.density.as_slice();
            let dst = ordered.density.as_mut_slice();
            for (slot, &id) in order.iter().enumerate() {
                dst[slot] = src[id as usize];
            }
            let src = self.pressure.as_slice();
            let dst = ordered.pressure.as_mut_slice();
            for (slot, &id) in order.iter().enumerate() {
                dst[slot] = src[id as usize];
            }
        }
        ordered.accel.resize(ordered.accel.len());
        ordered.neighbors.resize(ordered.neighbors.len());
        self.perm.clear();
        self.perm.extend_from_slice(order);
        self.ordered = Some(ordered);
    }

    /// Load the cloud from the user-facing array-of-structures representation.
    pub fn from_particles<I>(particles: I) -> Self
    where
        I: ExactSizeIterator<Item = (Vector, Vector, Real)>,
    {
        let mut this = SoaParticles::with_len(particles.len());
        for (i, (pos, vel, mass)) in particles.enumerate() {
            this.pos.set(i, pos);
            this.vel.set(i, vel);
            this.mass.as_mut_slice()[i] = mass;
        }
        this
    }

    /// Write positions and velocities back into the user-facing
    /// array-of-structures representation.
    pub fn write_back<F>(&self, mut set: F)
    where
        F: FnMut(usize, Vector, Vector),
    {
        for i in 0..self.len() {
            set(i, self.pos.get(i), self.vel.get(i));
        }
    }

    /// One-dimensional streaming view seen by the force stage.
    ///
    /// This is the "一维化流处理" contract: whatever the dimensionality of the
    /// world, the stage that touches the most data per particle — the force and
    /// density kernels — sees *one* linear address space. The grid part of
    /// [`ParticlePipeline::step`] is what builds that order:
    ///
    /// 1. every particle is placed in a cell, cells are numbered so that
    ///    neighbours are (mostly) consecutive ids;
    /// 2. the cloud is permuted into that order ([`SoaParticles::reorder`]);
    /// 3. the stage walks the permuted buffers front to back, one cell slot at a
    ///    time, so the streaming cores see a monotonic address stream and the
    ///    hardware prefetcher is never wrong, instead of a random gather over the
    ///    whole cloud per particle.
    ///
    /// [`ParticlePipeline::step`]: crate::dynamics::particle_pipeline::ParticlePipeline::step
    pub fn stream(&self) -> StreamView<'_> {
        match &self.ordered {
            Some(ordered) => StreamView {
                pos: &ordered.pos,
                vel: &ordered.vel,
                mass: &ordered.mass,
                density: &ordered.density,
                pressure: &ordered.pressure,
                perm: &self.perm,
            },
            None => StreamView {
                pos: &self.pos,
                vel: &self.vel,
                mass: &self.mass,
                density: &self.density,
                pressure: &self.pressure,
                perm: &self.perm,
            },
        }
    }

    /// Pack the attributes the GPU kernels read into three contiguous buffers
    /// (`pos_vel`: `xyzw` per particle, `props`: `mass, inv_density, pressure,
    /// neighbors`) in **slot order** of the cell-ordered layout.
    ///
    /// `f32` because every WebGPU device runs compute in `f32`; the `f64` build
    /// only packs for the GPU when [`crate::dynamics::particle_pipeline::GpuConfig::allow_f32_on_f64`]
    /// is set.
    // Same `f32`-packing cast as the device path: required for `f64`, a no-op in
    // the `f32` build.
    #[allow(clippy::unnecessary_cast)]
    pub fn pack_gpu(&self, use_ordered: bool) -> GpuPackedSoa {
        let source = if use_ordered {
            self.ordered.as_deref().unwrap_or(self)
        } else {
            self
        };
        let len = source.len();
        let mut pos_vel = Vec::with_capacity(len * 8);
        let mut props = Vec::with_capacity(len * 4);
        for i in 0..len {
            let pos = source.pos.get(i);
            let vel = source.vel.get(i);
            let density = source.density.as_slice()[i];
            let inv_density = if density > 0.0 { 1.0 / density } else { 0.0 };
            pos_vel.extend_from_slice(&[
                pos.x as f32,
                pos.y as f32,
                pos.z as f32,
                0.0,
                vel.x as f32,
                vel.y as f32,
                vel.z as f32,
                source.mass.as_slice()[i] as f32,
            ]);
            props.extend_from_slice(&[
                source.mass.as_slice()[i] as f32,
                inv_density as f32,
                source.pressure.as_slice()[i] as f32,
                source.neighbors.as_slice()[i] as f32,
            ]);
        }
        GpuPackedSoa {
            pos_vel,
            props,
            len,
        }
    }
}

/// One particle's attributes, read out of a [`SoaParticles`].
#[derive(Clone, Copy, Debug, Default)]
pub struct SoaParticleView {
    /// World-space position.
    pub pos: Vector,
    /// World-space velocity.
    pub vel: Vector,
    /// Accumulated acceleration.
    pub accel: Vector,
    /// Mass.
    pub mass: Real,
    /// Density.
    pub density: Real,
    /// Pressure.
    pub pressure: Real,
}

/// The linear view the density/force kernels iterate ([`SoaParticles::stream`]).
#[derive(Clone, Copy)]
pub struct StreamView<'a> {
    pos: &'a SoaVec,
    vel: &'a SoaVec,
    mass: &'a SoaScalar,
    density: &'a SoaScalar,
    pressure: &'a SoaScalar,
    perm: &'a [u32],
}

impl<'a> StreamView<'a> {
    /// Number of particles in the stream.
    #[inline]
    pub fn len(&self) -> usize {
        self.pos.len()
    }

    /// `true` when the stream is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Position of stream slot `i`.
    #[inline]
    pub fn pos(&self, i: usize) -> Vector {
        self.pos.get(i)
    }

    /// Velocity of stream slot `i`.
    #[inline]
    pub fn vel(&self, i: usize) -> Vector {
        self.vel.get(i)
    }

    /// Mass of stream slot `i`.
    #[inline]
    pub fn mass(&self, i: usize) -> Real {
        self.mass.as_slice()[i]
    }

    /// Density of stream slot `i`.
    #[inline]
    pub fn density(&self, i: usize) -> Real {
        self.density.as_slice()[i]
    }

    /// Pressure of stream slot `i`.
    #[inline]
    pub fn pressure(&self, i: usize) -> Real {
        self.pressure.as_slice()[i]
    }

    /// Canonical id of stream slot `i`.
    #[inline]
    pub fn id(&self, i: usize) -> u32 {
        self.perm.get(i).copied().unwrap_or(i as u32)
    }

    /// The three position component arrays (padded to [`LANES`]).
    #[inline]
    pub fn pos_axes(&self) -> &[Vec<Real>; 3] {
        self.pos.axes()
    }

    /// The three velocity component arrays (padded to [`LANES`]).
    #[inline]
    pub fn vel_axes(&self) -> &[Vec<Real>; 3] {
        self.vel.axes()
    }
}

/// The three buffers a GPU dispatch uploads/reads back.
#[derive(Clone, Debug, Default)]
pub struct GpuPackedSoa {
    /// `[x, y, z, _ , vx, vy, vz, mass]` per particle.
    pub pos_vel: Vec<f32>,
    /// `[mass, inv_density, pressure, neighbors]` per particle.
    pub props: Vec<f32>,
    /// Number of particles.
    pub len: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn soa_is_padded_to_lane_width() {
        let soa = SoaParticles::with_len(LANES + 1);
        assert_eq!(soa.padded_len(), 2 * LANES);
        assert_eq!(soa.pos.axis(0).len(), 2 * LANES);
        assert_eq!(soa.pos.chunks(), 2);
    }

    #[test]
    fn reorder_keeps_every_attribute() {
        let mut soa = SoaParticles::with_len(7);
        for i in 0..7 {
            soa.pos.set(i, Vector::new(i as Real, 2.0 * i as Real, 0.0));
            soa.vel.set(i, Vector::new(0.0, 0.0, i as Real));
            soa.mass.as_mut_slice()[i] = 1.0 + i as Real;
            soa.density.as_mut_slice()[i] = 10.0 + i as Real;
            soa.pressure.as_mut_slice()[i] = 100.0 + i as Real;
        }
        // Reverse order.
        let order: Vec<u32> = (0..7).rev().collect();
        soa.reorder(&order);
        let stream = soa.stream();
        for (slot, &id) in order.iter().enumerate() {
            assert_eq!(stream.id(slot), id);
            assert_eq!(stream.pos(slot), soa.pos.get(id as usize));
            assert_eq!(stream.mass(slot), soa.mass.as_slice()[id as usize]);
            assert_eq!(stream.density(slot), soa.density.as_slice()[id as usize]);
            assert_eq!(stream.pressure(slot), soa.pressure.as_slice()[id as usize]);
        }
    }

    #[test]
    fn pack_gpu_keeps_slot_order() {
        let mut soa = SoaParticles::with_len(3);
        soa.pos.set(0, Vector::new(1.0, 2.0, 3.0));
        soa.density.as_mut_slice()[0] = 4.0;
        soa.reorder(&[2, 0, 1]);
        let packed = soa.pack_gpu(true);
        assert_eq!(packed.len, 3);
        // Slot 1 holds canonical id 0 -> position (1, 2, 3).
        assert_eq!(&packed.pos_vel[8..11], &[1.0, 2.0, 3.0]);
        assert_eq!(packed.props[4 + 1], 0.25);
    }
}
