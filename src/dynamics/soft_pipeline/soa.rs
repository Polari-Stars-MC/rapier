//! SoA memory layout and the 一维化 stream (1D slab) of the soft bodies' particles.
//!
//! A [`SoftBody`](crate::dynamics::SoftBody) stores its particles as one array of
//! [`SoftBodyParticle`](crate::dynamics::SoftBodyParticle) records. That is the right
//! layout for a body that is edited particle by particle (insert, split, tear, cut)
//! and the wrong one for the passes that run every step over *every* particle: an
//! AoS record scatters `position`, `velocity`, `force` and `rest_position` across
//! `~200` bytes, so a pass that only reads positions still streams the whole record.
//!
//! This module gives those passes a second view of the same data:
//!
//! * **SoA** — one [`SoaVec`] per vector field ([`SoaVec`] is three axis arrays,
//!   padded to [`LANES`] so a lane chunk may read one lane past the end), one
//!   [`SoaScalar`] per scalar field. A pass walks one axis at a time, which is
//!   what makes the SIMD lanes in [`super::strain`] line up with memory.
//! * **一维化流 (one-dimensional stream)** — the same particles as one flat
//!   `[Real]` slab with a fixed [`STREAM_STRIDE`] per particle, over *all* soft
//!   bodies of the set at once: one linear index space, one contiguous buffer.
//!   That buffer is what a bandwidth-bound pass walks and what the device backend
//!   uploads; the per-body slices are described by [`BodyRange`].
//!
//! Both views are *derived*: [`SoftSoa::gather`] reads them out of the set,
//! [`SoftSoa::scatter_positions`] / [`SoftSoa::scatter_forces`] write back. The
//! `SoftBody` itself stays the single source of truth, so a body that is torn,
//! split or removed mid-step cannot desynchronize a persistent mirror.

use crate::alloc_prelude::*;
use crate::dynamics::particle_pipeline::soa::{LANES, SoaScalar, SoaVec};
use crate::dynamics::{SoftBodyHandle, SoftBodySet};
use crate::math::{DIM, Real, Vector};

/// Reals per particle in the 一维化 stream: `position`, `velocity`, `force`,
/// `rest_position` — four vectors, in that order.
pub const STREAM_STRIDE: usize = 4 * DIM;

/// Offset of the `position` vector of a stream record.
pub const STREAM_POSITION: usize = 0;
/// Offset of the `velocity` vector of a stream record.
pub const STREAM_VELOCITY: usize = DIM;
/// Offset of the `force` vector of a stream record.
pub const STREAM_FORCE: usize = 2 * DIM;
/// Offset of the `rest_position` vector of a stream record.
pub const STREAM_REST: usize = 3 * DIM;

/// The flat particle indices of one soft body: `first..first + count`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct BodyRange {
    /// First flat index of the body.
    pub first: u32,
    /// Number of particles.
    pub count: u32,
}

impl BodyRange {
    /// The flat indices `first..first + count`.
    #[inline]
    pub fn indices(&self) -> core::ops::Range<usize> {
        self.first as usize..(self.first + self.count) as usize
    }

    /// `true` when the body has no particle.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
}

/// The particles of every soft body of a set, in SoA form, plus their 一维化 stream.
///
/// The struct keeps its allocations across steps: [`Self::gather`] only grows.
#[derive(Clone, Debug, Default)]
pub struct SoftSoa {
    /// World-space positions.
    pos: SoaVec,
    /// World-space velocities.
    vel: SoaVec,
    /// The particles' forces (the solver's `particle.force`, or this pipeline's).
    force: SoaVec,
    /// Rest positions, relative to the rest center of mass.
    rest: SoaVec,
    /// Nominal masses (`mass`, even for pinned particles).
    mass: SoaScalar,
    /// `0.0` for pinned particles.
    inv_mass: SoaScalar,
    /// The body of each flat index, in gathering order.
    handles: Vec<SoftBodyHandle>,
    /// The flat slice of each entry of `handles`.
    ranges: Vec<BodyRange>,
    /// The 一维化 stream: [`STREAM_STRIDE`] reals per flat particle.
    stream: Vec<Real>,
}

impl SoftSoa {
    /// An empty view.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of particles over every soft body of the last [`Self::gather`].
    #[inline]
    pub fn len(&self) -> usize {
        self.pos.len()
    }

    /// `true` when no particle was gathered.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Number of particles rounded up to the SIMD width.
    #[inline]
    pub fn padded_len(&self) -> usize {
        self.pos.padded_len()
    }

    /// The SIMD width the SoA buffers are padded to.
    #[inline]
    pub const fn lanes() -> usize {
        LANES
    }

    /// The gathered bodies, in gathering order.
    #[inline]
    pub fn handles(&self) -> &[SoftBodyHandle] {
        &self.handles
    }

    /// The flat slice of the `i`-th gathered body.
    #[inline]
    pub fn range(&self, i: usize) -> BodyRange {
        self.ranges[i]
    }

    /// The flat slices of every gathered body.
    #[inline]
    pub fn ranges(&self) -> &[BodyRange] {
        &self.ranges
    }

    /// The flat index range of `handle`, if it was gathered.
    pub fn range_of(&self, handle: SoftBodyHandle) -> Option<BodyRange> {
        self.handles
            .iter()
            .position(|h| *h == handle)
            .map(|i| self.ranges[i])
    }

    /// Positions.
    #[inline]
    pub fn pos(&self) -> &SoaVec {
        &self.pos
    }

    /// Positions, mutable.
    #[inline]
    pub fn pos_mut(&mut self) -> &mut SoaVec {
        &mut self.pos
    }

    /// Velocities.
    #[inline]
    pub fn vel(&self) -> &SoaVec {
        &self.vel
    }

    /// Forces.
    #[inline]
    pub fn force(&self) -> &SoaVec {
        &self.force
    }

    /// Forces, mutable.
    #[inline]
    pub fn force_mut(&mut self) -> &mut SoaVec {
        &mut self.force
    }

    /// Rest positions.
    #[inline]
    pub fn rest(&self) -> &SoaVec {
        &self.rest
    }

    /// The inverse masses (`0.0` for a pinned particle), padded to [`LANES`].
    #[inline]
    pub fn inv_mass(&self) -> &[Real] {
        self.inv_mass.as_slice()
    }

    /// The inverse masses, mutable.
    #[inline]
    pub fn inv_mass_mut(&mut self) -> &mut [Real] {
        self.inv_mass.as_mut_slice()
    }

    /// The nominal masses, padded to [`LANES`].
    #[inline]
    pub fn mass(&self) -> &[Real] {
        self.mass.as_slice()
    }

    /// The 一维化 stream of the last [`Self::flatten`]: [`STREAM_STRIDE`] reals per
    /// flat particle, in flat index order.
    #[inline]
    pub fn stream(&self) -> &[Real] {
        &self.stream
    }

    /// The stream record of flat particle `i`.
    #[inline]
    pub fn stream_record(&self, i: usize) -> &[Real] {
        let start = i * STREAM_STRIDE;
        &self.stream[start..start + STREAM_STRIDE]
    }

    /// Rewrites the view from the set. `handles` are visited in set order, so the
    /// flat index of a particle only changes when the set's composition does.
    pub fn gather(&mut self, set: &SoftBodySet) {
        self.handles.clear();
        self.ranges.clear();
        let mut total = 0usize;
        for (handle, sb) in set.iter() {
            self.handles.push(handle);
            let count = sb.num_particles() as u32;
            self.ranges.push(BodyRange {
                first: total as u32,
                count,
            });
            total += count as usize;
        }

        self.pos.resize(total);
        self.vel.resize(total);
        self.force.resize(total);
        self.rest.resize(total);
        self.mass.resize(total);
        self.inv_mass.resize(total);

        // Fill one axis at a time: the loops the passes downstream will look like.
        let (pos, vel, force, rest) = (
            self.pos.axes_mut(),
            self.vel.axes_mut(),
            self.force.axes_mut(),
            self.rest.axes_mut(),
        );
        let (mass, inv_mass) = (self.mass.as_mut_slice(), self.inv_mass.as_mut_slice());
        let mut flat = 0usize;
        for (_, sb) in set.iter() {
            for p in &sb.particles {
                pos[0][flat] = p.position.x;
                pos[1][flat] = p.position.y;
                pos[2][flat] = p.position.z;
                vel[0][flat] = p.velocity.x;
                vel[1][flat] = p.velocity.y;
                vel[2][flat] = p.velocity.z;
                force[0][flat] = p.force.x;
                force[1][flat] = p.force.y;
                force[2][flat] = p.force.z;
                rest[0][flat] = p.rest_position.x;
                rest[1][flat] = p.rest_position.y;
                rest[2][flat] = p.rest_position.z;
                mass[flat] = p.mass;
                inv_mass[flat] = p.inv_mass;
                flat += 1;
            }
        }

        self.flatten();
    }

    /// Rewrites the 一维化 stream from the SoA axes (one linear pass per field).
    pub fn flatten(&mut self) {
        let len = self.len();
        self.stream.clear();
        self.stream.resize(len * STREAM_STRIDE, 0.0);
        let axes = [
            self.pos.axes(),
            self.vel.axes(),
            self.force.axes(),
            self.rest.axes(),
        ];
        for (field, axes) in axes.iter().enumerate() {
            let base = field * DIM;
            for axis in 0..DIM {
                let column = &axes[axis];
                for (i, value) in column[..len].iter().enumerate() {
                    self.stream[i * STREAM_STRIDE + base + axis] = *value;
                }
            }
        }
    }

    /// Reads the 一维化 stream back into the SoA axes (the reverse of
    /// [`Self::flatten`]), for a backend that computed on the stream.
    pub fn unflatten(&mut self) {
        let len = self.len();
        // Take the slabs out of `self` first: one borrow of the stream, one of the
        // axes, no aliasing between them.
        let stream = core::mem::take(&mut self.stream);
        let pos = self.pos.axes_mut();
        let vel = self.vel.axes_mut();
        let force = self.force.axes_mut();
        let rest = self.rest.axes_mut();
        for i in 0..len {
            let record = &stream[i * STREAM_STRIDE..(i + 1) * STREAM_STRIDE];
            for axis in 0..DIM {
                pos[axis][i] = record[STREAM_POSITION + axis];
                vel[axis][i] = record[STREAM_VELOCITY + axis];
                force[axis][i] = record[STREAM_FORCE + axis];
                rest[axis][i] = record[STREAM_REST + axis];
            }
        }
        self.stream = stream;
    }

    /// Adds `sign * force` of the SoA view to every particle's `force` field.
    ///
    /// `sign = 1.0` applies the view's forces for the step, `sign = -1.0` takes
    /// them back out, leaving whatever the user set untouched — see
    /// [`super::SoftPipeline::prepare`].
    pub fn scatter_forces(&self, set: &mut SoftBodySet, sign: Real) -> usize {
        scatter_forces(&self.force, self.len(), set, sign)
    }

    /// Writes the SoA positions back into the set, flagging the bodies whose
    /// particles actually moved (their colliders are refreshed next step).
    pub fn scatter_positions(&self, set: &mut SoftBodySet) {
        let axes = self.pos.axes();
        let mut flat = 0usize;
        for (_, sb) in set.iter_mut() {
            let mut moved = false;
            for p in &mut sb.particles {
                if flat >= self.len() {
                    break;
                }
                let mut position = p.position;
                for axis in 0..DIM {
                    position[axis] = axes[axis][flat];
                }
                if position != p.position {
                    p.position = position;
                    moved = true;
                }
                flat += 1;
            }
            if moved {
                sb.positions_modified = true;
            }
        }
    }
}

/// Adds `sign * axis` to every particle's `force`, in flat order over `set`.
///
/// `axis` is the SoA column ([`SoftSoa::force`] for this pipeline's own view, or the
/// registry's sum), `len` its particle count. Returns the number of particles the
/// column covered — a set whose composition changed since the column was filled
/// (a tear, a split) stops there, so nothing is written past it.
pub fn scatter_forces(axis: &SoaVec, len: usize, set: &mut SoftBodySet, sign: Real) -> usize {
    let axes = axis.axes();
    let mut flat = 0usize;
    for (_, sb) in set.iter_mut() {
        for p in &mut sb.particles {
            if flat >= len {
                return flat;
            }
            let mut f = Vector::ZERO;
            for axis in 0..DIM {
                f[axis] = axes[axis][flat] * sign;
            }
            p.force += f;
            flat += 1;
        }
    }
    flat
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::dynamics::{RigidBodySet, SoftBodyBuilder};
    use crate::geometry::ColliderSet;
    use crate::math::Vector;

    fn scene() -> (SoftBodySet, RigidBodySet, ColliderSet) {
        let mut bodies = RigidBodySet::new();
        let mut colliders = ColliderSet::new();
        let mut set = SoftBodySet::new();
        for i in 0..6 {
            let positions: Vec<Vector> = (0..5)
                .map(|j| Vector::new(j as Real, i as Real, 0.0))
                .collect();
            let handle = set.insert(SoftBodyBuilder::new(positions), &mut bodies, &mut colliders);
            let sb = set.get_mut(handle).unwrap();
            // Give every particle a distinct state, so a mis-indexed gather shows.
            for (j, p) in sb.particles.iter_mut().enumerate() {
                p.position = Vector::new(j as Real, i as Real, -(j as Real));
                p.velocity = Vector::new(j as Real * 0.5, 0.0, 1.0);
                p.force = Vector::new(0.0, j as Real, 0.0);
                p.rest_position = Vector::new(1.0, 2.0, 3.0) * (j as Real);
            }
        }
        (set, bodies, colliders)
    }

    fn forces(set: &SoftBodySet) -> Vec<Vector> {
        let mut out = Vec::new();
        for (_, sb) in set.iter() {
            out.extend(sb.particles.iter().map(|p| p.force));
        }
        out
    }

    #[test]
    fn gather_covers_every_particle_once() {
        let (set, _bodies, _colliders) = scene();
        let mut soa = SoftSoa::new();
        soa.gather(&set);
        let total: usize = set.iter().map(|(_, sb)| sb.num_particles()).sum();
        assert_eq!(soa.len(), total);
        assert_eq!(soa.handles().len(), set.len());
        assert_eq!(soa.range(0).first, 0);
        let last = soa.ranges().last().copied().unwrap();
        assert_eq!((last.first + last.count) as usize, total);
        assert_eq!(soa.stream().len(), total * STREAM_STRIDE);
        assert!(soa.range_of(soa.handles()[2]).is_some());
    }

    #[test]
    fn the_stream_round_trips_through_the_axes() {
        let (set, _bodies, _colliders) = scene();
        let mut soa = SoftSoa::new();
        soa.gather(&set);
        let expected: Vec<Real> = soa.stream().to_vec();
        soa.flatten();
        assert_eq!(soa.stream(), &expected[..]);
        // `unflatten` reads the stream back: it must not change anything either.
        soa.unflatten();
        soa.flatten();
        assert_eq!(soa.stream(), &expected[..]);
    }

    #[test]
    fn scattered_forces_add_and_are_taken_back_out() {
        let (mut set, _bodies, _colliders) = scene();
        let mut soa = SoftSoa::new();
        soa.gather(&set);
        let before = forces(&set);
        soa.scatter_forces(&mut set, 1.0);
        for (a, b) in before.iter().zip(forces(&set)) {
            assert!((b - *a * 2.0).length() < 1.0e-9);
        }
        soa.scatter_forces(&mut set, -1.0);
        for (a, b) in before.iter().zip(forces(&set)) {
            assert!((b - *a).length() < 1.0e-9);
        }
    }

    #[test]
    fn scattered_positions_only_flag_bodies_that_moved() {
        let (mut set, _bodies, _colliders) = scene();
        let mut soa = SoftSoa::new();
        soa.gather(&set);
        for (_, sb) in set.iter_mut() {
            sb.positions_modified = false;
        }
        soa.scatter_positions(&mut set);
        assert!(set.iter().all(|(_, sb)| !sb.positions_modified));
        // Move one particle in the view: only that body is flagged.
        soa.pos.axes_mut()[1][0] += 1.0;
        soa.scatter_positions(&mut set);
        let flagged: Vec<bool> = set.iter().map(|(_, sb)| sb.positions_modified).collect();
        assert_eq!(flagged.iter().filter(|f| **f).count(), 1);
        assert!(flagged[0]);
    }

    #[test]
    fn padded_axes_are_a_multiple_of_the_lane_width() {
        let (set, _bodies, _colliders) = scene();
        let mut soa = SoftSoa::new();
        soa.gather(&set);
        assert_eq!(soa.padded_len() % SoftSoa::lanes(), 0);
        assert_eq!(soa.inv_mass().len(), soa.padded_len());
        assert_eq!(soa.pos().axis(0).len(), soa.padded_len());
    }
}
