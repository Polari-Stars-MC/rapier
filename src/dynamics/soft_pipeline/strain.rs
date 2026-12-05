//! The edge stream of the soft bodies: 一维化 pack, the explicit 4/8-wide elastic
//! kernel, the push/pop (推栈/压栈) reduction, and the optional Jacobi strain limiter.
//!
//! # Why the edges
//!
//! A soft body's elasticity is what holds a persistent force back: the material
//! pulls a particle that a thrust is dragging away. The passes here read exactly
//! that: for every edge, the unit direction `a → b` and the signed stretch
//! `|ab| - rest`; for every particle, the accumulated pull of its edges. That
//! direction is what the 力抵消 policy ([`super::forces`]) needs to decide whether a
//! persistent force is being absorbed by the body rather than accelerating it, and
//! the stretch is what the strain limiter projects back.
//!
//! # Layout
//!
//! The edge stream is packed once per pass into four parallel columns
//! (`a`, `b`, `rest`, `tension_only`) over the *flat* particle index space of
//! [`SoftSoa`], so an edge is a pair of integers into one linear buffer — the
//! 一维化 view again, this time of the connectivity. Per-edge results live in
//! [`EdgeState`] (SoA columns, padded to [`LANES`]), and the per-particle results in
//! the flat particle axes.
//!
//! # Determinism
//!
//! The kernels are vectorized over edges and distributed by the push/pop engine, but
//! every value lands in a *fixed slot*: the kernel writes edge `e`'s columns at `e`,
//! and the reduction walks each particle's incident edges in ascending edge order
//! (the [`Incidence`] table is filled in edge order). So the parallel result is the
//! serial result, whatever the worker count — the same rule the rigid passes follow.

use crate::alloc_prelude::*;
use crate::dynamics::particle_pipeline::simd::{Lane, LaneMask, LaneScalar};
use crate::dynamics::particle_pipeline::soa::{LANES, SoaScalar, SoaVec};
use crate::dynamics::rigid_pipeline::WorkEngine;
use crate::dynamics::{SoftBodyHandle, SoftBodySet};
use crate::math::{Real, Vector};

use super::soa::{BodyRange, SoftSoa};

const ZERO: [Real; LANES] = [0.0; LANES];

/// Raw per-axis pointers into a [`SoaVec`]'s padded buffers, for the parallel passes.
///
/// The buffers are padded to [`LANES`] and never reallocated while a pass runs, so a
/// worker may write any slot of the ranges it claimed through these without
/// aliasing another worker's. The three pointers are published as atomics because a
/// `*mut` is not `Send`; they are only *read* by the workers.
struct AxisPtrs {
    x: core::sync::atomic::AtomicPtr<Real>,
    y: core::sync::atomic::AtomicPtr<Real>,
    z: core::sync::atomic::AtomicPtr<Real>,
}

impl AxisPtrs {
    fn new(v: &mut SoaVec) -> Self {
        let axes = v.axes_mut();
        Self {
            x: core::sync::atomic::AtomicPtr::new(axes[0].as_mut_ptr()),
            y: core::sync::atomic::AtomicPtr::new(axes[1].as_mut_ptr()),
            z: core::sync::atomic::AtomicPtr::new(axes[2].as_mut_ptr()),
        }
    }

    /// # SAFETY
    ///
    /// The caller must guarantee that no other worker writes the slots it writes.
    #[inline]
    unsafe fn load(&self) -> [*mut Real; 3] {
        [
            self.x.load(core::sync::atomic::Ordering::Relaxed),
            self.y.load(core::sync::atomic::Ordering::Relaxed),
            self.z.load(core::sync::atomic::Ordering::Relaxed),
        ]
    }
}

/// The edges of every soft body of a set, as one flat stream.
#[derive(Clone, Debug, Default)]
pub struct EdgePack {
    /// The two ends of each edge, as flat particle indices.
    a: Vec<u32>,
    /// The other end (see [`Self::a`]).
    b: Vec<u32>,
    /// The distance the edge tries to maintain.
    rest: Vec<Real>,
    /// `true` when the edge only resists stretching.
    tension_only: Vec<bool>,
    /// Each gathered body's slice of the stream.
    ranges: Vec<BodyRange>,
    /// The gathered bodies, in gathering order.
    handles: Vec<SoftBodyHandle>,
}

impl EdgePack {
    /// An empty stream.
    pub fn new() -> Self {
        Self::default()
    }

    /// Repacks the stream from `set`, using `soa`'s flat particle numbering.
    pub fn pack(&mut self, set: &SoftBodySet, soa: &SoftSoa) {
        self.a.clear();
        self.b.clear();
        self.rest.clear();
        self.tension_only.clear();
        self.ranges.clear();
        self.handles.clear();
        for (handle, sb) in set.iter() {
            let Some(range) = soa.range_of(handle) else {
                continue;
            };
            let first = self.a.len() as u32;
            for edge in &sb.edges {
                let offset = |v: u32| (v < range.count).then(|| range.first + v);
                // An edge that lost a particle to a tear mid-step is skipped, not
                // remapped: the next pack sees the rebuilt topology.
                let (Some(a), Some(b)) = (offset(edge.vertices[0]), offset(edge.vertices[1]))
                else {
                    continue;
                };
                self.a.push(a);
                self.b.push(b);
                self.rest.push(edge.rest_length);
                self.tension_only.push(edge.tension_only);
            }
            let count = self.a.len() as u32 - first;
            self.ranges.push(BodyRange { first, count });
            self.handles.push(handle);
        }
    }

    /// Number of edges over every gathered body.
    #[inline]
    pub fn len(&self) -> usize {
        self.a.len()
    }

    /// `true` when no edge was packed.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.a.is_empty()
    }

    /// Number of edges rounded up to the lane width.
    #[inline]
    pub fn padded_len(&self) -> usize {
        self.len().div_ceil(LANES) * LANES
    }

    /// The flat indices of one end of each edge.
    #[inline]
    pub fn a(&self) -> &[u32] {
        &self.a
    }

    /// The flat indices of the other end of each edge.
    #[inline]
    pub fn b(&self) -> &[u32] {
        &self.b
    }

    /// The rest lengths.
    #[inline]
    pub fn rest(&self) -> &[Real] {
        &self.rest
    }

    /// Whether each edge only resists stretching.
    #[inline]
    pub fn tension_only(&self) -> &[bool] {
        &self.tension_only
    }

    /// The edge slice of the `i`-th gathered body.
    #[inline]
    pub fn range(&self, i: usize) -> BodyRange {
        self.ranges[i]
    }

    /// The gathered bodies, in gathering order.
    #[inline]
    pub fn handles(&self) -> &[SoftBodyHandle] {
        &self.handles
    }
}

/// Per-edge values of the last [`evaluate`]: the unit direction `a → b`, the signed
/// stretch and the strain ratio, in SoA columns padded to [`LANES`].
#[derive(Clone, Debug, Default)]
pub struct EdgeState {
    dir: SoaVec,
    stretch: SoaScalar,
    strain: SoaScalar,
}

impl EdgeState {
    /// Empty state.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of evaluated edges.
    #[inline]
    pub fn len(&self) -> usize {
        self.dir.len()
    }

    /// `true` when nothing was evaluated.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The unit direction from `a` to `b` of edge `e`.
    #[inline]
    pub fn direction(&self, e: usize) -> Vector {
        self.dir.get(e)
    }

    /// The signed stretch `|b - a| - rest` of edge `e` (`> 0`: stretched).
    #[inline]
    pub fn stretch(&self, e: usize) -> Real {
        self.stretch.as_slice()[e]
    }

    /// The strain ratio `stretch / rest` of edge `e`.
    #[inline]
    pub fn strain(&self, e: usize) -> Real {
        self.strain.as_slice()[e]
    }

    /// The strain ratios, padded to [`LANES`].
    #[inline]
    pub fn strain_slice(&self) -> &[Real] {
        self.strain.as_slice()
    }

    fn resize(&mut self, len: usize) {
        self.dir.resize(len);
        self.stretch.resize(len);
        self.strain.resize(len);
    }
}

/// The deformation read out of the edge stream by [`evaluate`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct StrainReport {
    /// Number of evaluated edges.
    pub edges: usize,
    /// Edges with `stretch > 0`.
    pub stretched: usize,
    /// Largest `|strain|` over the stream.
    pub max_strain: Real,
    /// Mean `|strain|` over the stream.
    pub mean_strain: Real,
    /// `true` when some edge could not be evaluated (non-finite position).
    pub non_finite: bool,
}

/// Evaluates the edge stream: direction, stretch and strain of every edge.
///
/// Distributed by the push/pop engine in batches of edges; each batch runs the
/// explicit [`LANES`]-wide kernel (4 or 8 edges at a time, one edge per lane, no
/// cross-lane operation, so it computes exactly what the scalar walk would).
pub fn evaluate(engine: &mut WorkEngine, pack: &EdgePack, soa: &SoftSoa, state: &mut EdgeState) {
    let len = pack.len();
    state.resize(len);
    if len == 0 {
        return;
    }
    let chunk = WorkEngine::suggested_chunk(len, WorkEngine::worker_count());
    let pos = soa.pos();
    let (px, py, pz) = (pos.axis(0), pos.axis(1), pos.axis(2));
    let (ends_a, ends_b, rest) = (pack.a(), pack.b(), pack.rest());
    let tension_only = pack.tension_only();
    let safe_len = Lane::splat(1.0e-9);
    {
        let dir_ptrs = AxisPtrs::new(&mut state.dir);
        let stretch_ptr =
            core::sync::atomic::AtomicPtr::new(state.stretch.as_mut_slice().as_mut_ptr());
        let strain_ptr =
            core::sync::atomic::AtomicPtr::new(state.strain.as_mut_slice().as_mut_ptr());
        engine.run(len, chunk, |_, first, count| {
            // SAFETY: the three columns are distinct buffers, each worker writes only
            //         the edge slots of the batches it claimed (the queue hands every
            //         slot to exactly one worker), and the read-only inputs are shared.
            unsafe {
                let dir = dir_ptrs.load();
                let stretch = stretch_ptr.load(core::sync::atomic::Ordering::Relaxed);
                let strain = strain_ptr.load(core::sync::atomic::Ordering::Relaxed);
                let last = first + count;
                let mut lane_first = first;
                while lane_first < last {
                    let lanes = LANES.min(last - lane_first);
                    let mut dx = ZERO;
                    let mut dy = ZERO;
                    let mut dz = ZERO;
                    let mut rest_lanes = ZERO;
                    for lane in 0..lanes {
                        let e = lane_first + lane;
                        let (ia, ib) = (ends_a[e] as usize, ends_b[e] as usize);
                        dx[lane] = px[ib] - px[ia];
                        dy[lane] = py[ib] - py[ia];
                        dz[lane] = pz[ib] - pz[ia];
                        rest_lanes[lane] = rest[e].max(1.0e-9);
                    }
                    let d = [
                        Lane::from_lanes(dx),
                        Lane::from_lanes(dy),
                        Lane::from_lanes(dz),
                    ];
                    let len_l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).lanewise_sqrt();
                    let evaluable = len_l.gt_mask(safe_len);
                    // A degenerate edge (both ends at the same point) has no
                    // direction; it contributes nothing instead of dividing by zero.
                    let divisor = len_l.select(evaluable, Lane::splat(1.0));
                    let unit = [d[0] / divisor, d[1] / divisor, d[2] / divisor];
                    let rest_l = Lane::from_lanes(rest_lanes);
                    let stretch_l = (len_l - rest_l).select(evaluable, Lane::splat(0.0));
                    let strain_l =
                        (len_l / rest_l - Lane::splat(1.0)).select(evaluable, Lane::splat(0.0));
                    let unit_x = unit[0].to_lanes();
                    let unit_y = unit[1].to_lanes();
                    let unit_z = unit[2].to_lanes();
                    let stretch_v = stretch_l.to_lanes();
                    let strain_v = strain_l.to_lanes();
                    for lane in 0..lanes {
                        let e = lane_first + lane;
                        // A tension-only edge (a rope segment) does not push back when
                        // compressed: its stretch is reported, its pull is not.
                        let pull = if tension_only[e] && stretch_v[lane] < 0.0 {
                            0.0
                        } else {
                            stretch_v[lane]
                        };
                        *dir[0].add(e) = unit_x[lane];
                        *dir[1].add(e) = unit_y[lane];
                        *dir[2].add(e) = unit_z[lane];
                        *stretch.add(e) = pull;
                        *strain.add(e) = strain_v[lane];
                    }
                    lane_first += lanes;
                }
            }
        });
    }
}

/// Reports the deformation of the edge stream (a single ordered fold, so the
/// statistics are reproducible).
pub fn strain_report(pack: &EdgePack, state: &EdgeState) -> StrainReport {
    let len = pack.len();
    let mut report = StrainReport {
        edges: len,
        ..StrainReport::default()
    };
    if len == 0 {
        return report;
    }
    let mut total = 0.0;
    for e in 0..len {
        let strain = state.strain(e);
        if !strain.is_finite() {
            report.non_finite = true;
            continue;
        }
        if state.stretch(e) > 0.0 {
            report.stretched += 1;
        }
        let magnitude = strain.abs();
        if magnitude > report.max_strain {
            report.max_strain = magnitude;
        }
        total += magnitude;
    }
    report.mean_strain = total / len as Real;
    report
}

/// Where each particle's edges are: `edges[starts[i]..starts[i + 1]]`, ascending.
///
/// Built in edge order (a single sequential pass of `u32` writes), so the reduction
/// that walks it adds contributions in the same order a serial edge walk would —
/// which is what makes the parallel result bit-identical.
#[derive(Clone, Debug, Default)]
pub struct Incidence {
    starts: Vec<u32>,
    edges: Vec<u32>,
}

impl Incidence {
    /// Empty table.
    pub fn new() -> Self {
        Self::default()
    }

    /// Rebuilds the table for `particles` particles over `pack`.
    pub fn build(&mut self, particles: usize, pack: &EdgePack) {
        self.starts.clear();
        self.starts.resize(particles + 1, 0);
        for &a in pack.a() {
            self.starts[a as usize + 1] += 1;
        }
        for &b in pack.b() {
            self.starts[b as usize + 1] += 1;
        }
        for i in 0..particles {
            self.starts[i + 1] += self.starts[i];
        }
        let total = self.starts[particles] as usize;
        self.edges.clear();
        self.edges.resize(total, 0);
        // Per-particle cursors: filled in edge order, so a particle's list is
        // ascending in the edge stream.
        let mut cursor: Vec<u32> = self.starts[..particles].to_vec();
        for e in 0..pack.len() {
            let a = pack.a()[e] as usize;
            self.edges[cursor[a] as usize] = e as u32;
            cursor[a] += 1;
            let b = pack.b()[e] as usize;
            self.edges[cursor[b] as usize] = e as u32;
            cursor[b] += 1;
        }
    }

    /// The incident edges of particle `i`, ascending.
    #[inline]
    pub fn edges_of(&self, i: usize) -> &[u32] {
        &self.edges[self.starts[i] as usize..self.starts[i + 1] as usize]
    }

    /// The per-particle offsets into [`Self::entries`] (`particles + 1` of them).
    #[inline]
    pub fn starts(&self) -> &[u32] {
        &self.starts
    }

    /// The incident edges of every particle, one ascending run per particle.
    #[inline]
    pub fn entries(&self) -> &[u32] {
        &self.edges
    }

    /// Number of particles the table covers.
    #[inline]
    pub fn particles(&self) -> usize {
        self.starts.len().saturating_sub(1)
    }
}

/// Counts the edges over `limit` and the particles they touch.
///
/// A single ordered pass over the edge stream, so both backends report the same
/// numbers (the device path cannot count while it projects).
pub fn over_limit_counts(
    pack: &EdgePack,
    state: &EdgeState,
    incidence: &Incidence,
    limit: Real,
) -> (usize, usize) {
    let mut over = 0usize;
    let mut touched = alloc::vec![false; incidence.particles()];
    for e in 0..pack.len() {
        let rest = pack.rest()[e];
        if rest <= 0.0 {
            continue;
        }
        let strain = state.stretch(e) / rest;
        if strain.is_finite() && strain > limit {
            over += 1;
            touched[pack.a()[e] as usize] = true;
            touched[pack.b()[e] as usize] = true;
        }
    }
    (over, touched.into_iter().filter(|t| *t).count())
}

/// The elastic load of every particle: `Σ over its edges of stretch · unit(a → b)`,
/// signed towards the neighbour that pulls it.
///
/// This is the direction the material resists a motion with; the 力抵消 policy reads
/// it. Distributed by the push/pop engine over particles, one value per particle
/// slot, reduced in [`Incidence`] order.
pub fn elastic_load(
    engine: &mut WorkEngine,
    pack: &EdgePack,
    incidence: &Incidence,
    state: &EdgeState,
    out: &mut SoaVec,
) {
    let particles = incidence.particles();
    out.resize(particles);
    if particles == 0 {
        return;
    }
    let chunk = WorkEngine::suggested_chunk(particles, WorkEngine::worker_count());
    {
        let out_ptrs = AxisPtrs::new(out);
        engine.run(particles, chunk, |_, first, count| {
            // SAFETY: each worker writes only the particle slots of the batches it
            //         claimed; the incident-edge lists, the per-edge columns and the
            //         edge columns are read-only.
            unsafe {
                let out = out_ptrs.load();
                for i in first..first + count {
                    let mut load = Vector::ZERO;
                    for &e in incidence.edges_of(i) {
                        let e = e as usize;
                        let sign = if pack.a()[e] as usize == i { 1.0 } else { -1.0 };
                        load += state.direction(e) * (state.stretch(e) * sign);
                    }
                    *out[0].add(i) = load.x;
                    *out[1].add(i) = load.y;
                    *out[2].add(i) = load.z;
                }
            }
        });
    }
}

/// What [`limit_strain`] did.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct StrainLimitReport {
    /// Edges over the limit before the projection.
    pub over_limit: usize,
    /// Particles with at least one edge over the limit.
    pub moved: usize,
    /// The largest `|strain|` seen while projecting.
    pub max_strain: Real,
}

/// The strain limiter: a Jacobi projection of the edges stretched past `limit`,
/// under-relaxed by `omega`.
///
/// Only over-stretched edges move, and they only move *towards* each other: an edge
/// at or below `rest · (1 + limit)` is left alone, so the limiter can never inject
/// stretch and can never compress the material below what the solver decided. Each
/// particle takes the average of the corrections its edges ask for (Jacobi, so the
/// result does not depend on the edge order), split by inverse mass — a pinned end
/// gives the whole correction to the other one.
pub fn limit_strain(
    engine: &mut WorkEngine,
    pack: &EdgePack,
    incidence: &Incidence,
    state: &EdgeState,
    soa: &mut SoftSoa,
    limit: Real,
    omega: Real,
) -> StrainLimitReport {
    let mut report = StrainLimitReport::default();
    let particles = incidence.particles();
    if particles == 0 || pack.is_empty() {
        return report;
    }
    let limit = limit.max(0.0);
    let omega = omega.clamp(0.0, 1.0);
    let inv_mass = soa.inv_mass().to_vec();

    // Per-edge excess over the limit, in edge-order slots (0.0: the edge is fine).
    let mut excess: Vec<Real> = vec![0.0; pack.len()];
    let mut touched: Vec<bool> = vec![false; particles];
    let mut over_limit = 0usize;
    let mut max_strain: Real = 0.0;
    for e in 0..pack.len() {
        // `stretch` is already zero for a tension-only edge in compression, so the
        // limiter never pulls a slack rope straight.
        let stretch = state.stretch(e);
        let rest = pack.rest()[e];
        if !stretch.is_finite() || rest <= 0.0 {
            continue;
        }
        let strain = stretch / rest;
        max_strain = max_strain.max(strain.abs());
        if strain <= limit {
            continue;
        }
        let (ia, ib) = (pack.a()[e] as usize, pack.b()[e] as usize);
        if inv_mass[ia] + inv_mass[ib] <= 0.0 {
            // Both ends pinned: nothing can move, nothing is reported.
            continue;
        }
        over_limit += 1;
        excess[e] = stretch - rest * limit;
        touched[ia] = true;
        touched[ib] = true;
    }
    report.over_limit = over_limit;
    report.max_strain = max_strain;
    report.moved = touched.iter().filter(|t| **t).count();
    if over_limit == 0 {
        return report;
    }

    // Per-particle sum of the corrections, under-relaxed by the particle's degree.
    let chunk = WorkEngine::suggested_chunk(particles, WorkEngine::worker_count());
    {
        let pos_ptrs = AxisPtrs::new(soa.pos_mut());
        engine.run(particles, chunk, |_, first, count| {
            // SAFETY: each worker writes only the position slots of the particles it
            //         claimed (every particle is claimed exactly once); the edge
            //         columns, the excesses and the incidence table are read-only.
            unsafe {
                let pos = pos_ptrs.load();
                for i in first..first + count {
                    if !touched[i] || inv_mass[i] <= 0.0 {
                        continue;
                    }
                    let incident = incidence.edges_of(i);
                    if incident.is_empty() {
                        continue;
                    }
                    let mut delta = Vector::ZERO;
                    for &e in incident {
                        let e = e as usize;
                        if excess[e] == 0.0 {
                            continue;
                        }
                        let (ia, ib) = (pack.a()[e] as usize, pack.b()[e] as usize);
                        let (wa, wb) = (inv_mass[ia], inv_mass[ib]);
                        let total = wa + wb;
                        if total <= 0.0 {
                            continue;
                        }
                        let share = excess[e] / total;
                        let pull = state.direction(e);
                        delta += if ia == i {
                            pull * (share * wa)
                        } else {
                            pull * (-share * wb)
                        };
                    }
                    delta *= omega / incident.len() as Real;
                    if delta != Vector::ZERO {
                        *pos[0].add(i) += delta.x;
                        *pos[1].add(i) += delta.y;
                        *pos[2].add(i) += delta.z;
                    }
                }
            }
        });
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dynamics::{RigidBodySet, SoftBodyBuilder};
    use crate::geometry::ColliderSet;

    /// A five-particle chain along `x`: rest length `rest_spacing`, particles placed
    /// `spacing` apart (`spacing != rest_spacing` is what strains the edges).
    fn chain(
        rest_spacing: Real,
        spacing: Real,
        tension_only: bool,
    ) -> (SoftBodySet, RigidBodySet, ColliderSet, SoftBodyHandle) {
        let mut bodies = RigidBodySet::new();
        let mut colliders = ColliderSet::new();
        let mut set = SoftBodySet::new();
        let positions: Vec<Vector> = (0..5)
            .map(|i| Vector::new(i as Real * rest_spacing, 0.0, 0.0))
            .collect();
        let mut builder =
            SoftBodyBuilder::new(positions)
                .mass(1.0)
                .edges(vec![[0, 1], [1, 2], [2, 3], [3, 4]]);
        if tension_only {
            builder = builder.tension_only();
        }
        let handle = set.insert(builder, &mut bodies, &mut colliders);
        if spacing != rest_spacing {
            // Stretch the body after the insertion: the rest lengths stay what the
            // builder made them, the world positions are what the pass reads.
            let sb = set.get_mut(handle).unwrap();
            for (i, p) in sb.particles.iter_mut().enumerate() {
                p.position = Vector::new(i as Real * spacing, 0.0, 0.0);
            }
        }
        (set, bodies, colliders, handle)
    }

    #[test]
    fn the_edge_kernel_reads_direction_and_stretch() {
        let (set, _b, _c, _h) = chain(1.0, 2.0, false);
        let mut soa = SoftSoa::new();
        soa.gather(&set);
        let mut pack = EdgePack::new();
        pack.pack(&set, &soa);
        assert_eq!(pack.len(), 4);
        let mut state = EdgeState::new();
        let mut engine = WorkEngine::new();
        evaluate(&mut engine, &pack, &soa, &mut state);
        for e in 0..pack.len() {
            assert!((state.direction(e) - Vector::new(1.0, 0.0, 0.0)).length() < 1.0e-6);
            assert!((state.stretch(e) - 1.0).abs() < 1.0e-6);
            assert!((state.strain(e) - 1.0).abs() < 1.0e-6);
        }
        let report = strain_report(&pack, &state);
        assert_eq!(report.edges, pack.len());
        assert_eq!(report.stretched, pack.len());
        assert!((report.max_strain - 1.0).abs() < 1.0e-6);
        assert!(!report.non_finite);
    }

    #[test]
    fn a_scalar_walk_agrees_with_the_kernel() {
        let (set, _b, _c, _h) = chain(1.0, 1.7, false);
        let mut soa = SoftSoa::new();
        soa.gather(&set);
        let mut pack = EdgePack::new();
        pack.pack(&set, &soa);
        let mut state = EdgeState::new();
        let mut engine = WorkEngine::new();
        evaluate(&mut engine, &pack, &soa, &mut state);
        for e in 0..pack.len() {
            let a = pack.a()[e] as usize;
            let b = pack.b()[e] as usize;
            let d = soa.pos().get(b) - soa.pos().get(a);
            let len = d.length();
            let expected_stretch = len - pack.rest()[e];
            assert!((state.direction(e) - d / len).length() < 1.0e-6);
            assert!((state.stretch(e) - expected_stretch).abs() < 1.0e-6);
            assert!((state.strain(e) - expected_stretch / pack.rest()[e]).abs() < 1.0e-6);
        }
    }

    #[test]
    fn tension_only_edges_do_not_push_back() {
        let (set, _b, _c, _h) = chain(1.0, 0.5, true);
        let mut soa = SoftSoa::new();
        soa.gather(&set);
        let mut pack = EdgePack::new();
        pack.pack(&set, &soa);
        let mut state = EdgeState::new();
        let mut engine = WorkEngine::new();
        evaluate(&mut engine, &pack, &soa, &mut state);
        for e in 0..pack.len() {
            // The stretch is still reported (the rope is slack)...
            assert!(state.strain(e) < 0.0);
            // ...but it does not pull.
            assert_eq!(state.stretch(e), 0.0);
        }
        let mut incidence = Incidence::new();
        incidence.build(soa.len(), &pack);
        let mut load = SoaVec::new();
        elastic_load(&mut engine, &pack, &incidence, &state, &mut load);
        for i in 0..soa.len() {
            assert!(load.get(i).length() < 1.0e-9, "particle {i} was pushed");
        }
    }

    #[test]
    fn the_load_points_towards_the_neighbour_that_pulls() {
        let (set, _b, _c, _h) = chain(1.0, 2.0, false);
        let mut soa = SoftSoa::new();
        soa.gather(&set);
        let mut pack = EdgePack::new();
        pack.pack(&set, &soa);
        let mut state = EdgeState::new();
        let mut engine = WorkEngine::new();
        evaluate(&mut engine, &pack, &soa, &mut state);
        let mut incidence = Incidence::new();
        incidence.build(soa.len(), &pack);
        let mut load = SoaVec::new();
        elastic_load(&mut engine, &pack, &incidence, &state, &mut load);
        // Stretched: every end is pulled towards the neighbour it is stretched with, so
        // the two ends point inwards and the middle particle cancels out.
        assert!(load.get(0).x > 0.0);
        assert!(load.get(0).y.abs() < 1.0e-9);
        assert!(load.get(4).x < 0.0);
        assert!(load.get(2).x.abs() < 1.0e-9);
        // Compressed: the pulls reverse.
        let (set, _b, _c, _h) = chain(1.0, 0.5, false);
        let mut soa = SoftSoa::new();
        soa.gather(&set);
        pack.pack(&set, &soa);
        evaluate(&mut engine, &pack, &soa, &mut state);
        incidence.build(soa.len(), &pack);
        elastic_load(&mut engine, &pack, &incidence, &state, &mut load);
        assert!(load.get(0).x < 0.0);
        assert!(load.get(4).x > 0.0);
    }

    #[test]
    fn the_incidence_lists_are_ascending() {
        let (set, _b, _c, _h) = chain(1.0, 1.0, false);
        let mut soa = SoftSoa::new();
        soa.gather(&set);
        let mut pack = EdgePack::new();
        pack.pack(&set, &soa);
        let mut incidence = Incidence::new();
        incidence.build(soa.len(), &pack);
        assert_eq!(incidence.particles(), soa.len());
        assert_eq!(incidence.edges_of(0), &[0]);
        assert_eq!(incidence.edges_of(1), &[0, 1]);
        assert_eq!(incidence.edges_of(2), &[1, 2]);
        assert_eq!(incidence.edges_of(4), &[3]);
        for i in 0..soa.len() {
            let list = incidence.edges_of(i);
            assert!(list.windows(2).all(|w| w[0] < w[1]), "not ascending at {i}");
        }
    }

    #[test]
    fn a_degenerate_edge_contributes_nothing() {
        let mut bodies = RigidBodySet::new();
        let mut colliders = ColliderSet::new();
        let mut set = SoftBodySet::new();
        set.insert(
            SoftBodyBuilder::new(vec![Vector::new(1.0, 0.0, 0.0), Vector::new(1.0, 0.0, 0.0)])
                .mass(1.0)
                .edges(vec![[0, 1]]),
            &mut bodies,
            &mut colliders,
        );
        let mut soa = SoftSoa::new();
        soa.gather(&set);
        let mut pack = EdgePack::new();
        pack.pack(&set, &soa);
        let mut state = EdgeState::new();
        let mut engine = WorkEngine::new();
        evaluate(&mut engine, &pack, &soa, &mut state);
        assert_eq!(state.stretch(0), 0.0);
        assert_eq!(state.strain(0), 0.0);
        let report = strain_report(&pack, &state);
        assert!(!report.non_finite);
        assert_eq!(report.stretched, 0);
    }

    #[test]
    fn the_limiter_pulls_a_stretched_chain_back() {
        let (mut set, _b, _c, _h) = chain(1.0, 2.0, false);
        let mut soa = SoftSoa::new();
        let mut pack = EdgePack::new();
        let mut state = EdgeState::new();
        let mut incidence = Incidence::new();
        let mut engine = WorkEngine::new();
        let mut max_strain = Real::MAX;
        for _ in 0..40 {
            soa.gather(&set);
            pack.pack(&set, &soa);
            incidence.build(soa.len(), &pack);
            evaluate(&mut engine, &pack, &soa, &mut state);
            let report = strain_report(&pack, &state);
            assert!(report.max_strain <= max_strain + 1.0e-6, "the strain grew");
            max_strain = report.max_strain;
            let limit = limit_strain(&mut engine, &pack, &incidence, &state, &mut soa, 0.1, 1.0);
            // Only over-stretched edges are touched, so the strain the projection sees
            // is at least the limit it targets.
            if limit.over_limit > 0 {
                assert!(limit.max_strain >= 0.1);
            }
            soa.scatter_positions(&mut set);
        }
        // Stretched 2x (strain 1.0): the limiter must bring it well down, and it must
        // never overshoot into compression (it only pulls towards the rest length).
        assert!(max_strain < 0.6, "max strain stayed at {max_strain}");
        // It converges towards the limit, and never past it (it only ever pulls the two
        // ends towards their rest distance, never below).
        assert!(max_strain >= 0.09, "the limiter overshot: {max_strain}");
        let sb = set.iter().next().unwrap().1;
        let positions: Vec<Real> = sb.particles().iter().map(|p| p.position.x).collect();
        assert!(
            positions.windows(2).all(|w| w[1] > w[0]),
            "the chain folded"
        );
    }

    #[test]
    fn the_limiter_leaves_a_resting_body_alone() {
        let (mut set, _b, _c, _h) = chain(1.0, 1.0, false);
        let mut soa = SoftSoa::new();
        soa.gather(&set);
        let mut pack = EdgePack::new();
        pack.pack(&set, &soa);
        let mut incidence = Incidence::new();
        incidence.build(soa.len(), &pack);
        let mut state = EdgeState::new();
        let mut engine = WorkEngine::new();
        evaluate(&mut engine, &pack, &soa, &mut state);
        let report = limit_strain(&mut engine, &pack, &incidence, &state, &mut soa, 0.1, 1.0);
        assert_eq!(report.over_limit, 0);
        assert_eq!(report.moved, 0);
        soa.scatter_positions(&mut set);
        for (i, p) in set.iter().next().unwrap().1.particles().iter().enumerate() {
            assert!((p.position - Vector::new(i as Real, 0.0, 0.0)).length() < 1.0e-12);
        }
    }
}
