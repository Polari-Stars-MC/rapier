//! Explicit SIMD (4- or 8-wide) kernels for the particle stage.
//!
//! # What is vectorised, and why exactly that
//!
//! The particle stage is pair-dominated: for every particle it applies the SPH
//! kernels to each neighbour inside the smoothing radius. The lane axis of the
//! SIMD registers is therefore **particles**, not coordinates: one lane group is
//! `LANES` particles that all evaluate the *same* kernel against their own
//! neighbour, so the branchy inner test
//!
//! ```text
//! if !(d2 < h2) { continue }
//! let grad = if d2 <= 1e-18 { axis(i,j) } else { spiky(rij) };
//! ```
//!
//! becomes one masked vector operation over `LANES` independent neighbour
//! distances, and the pair accumulators (grad W, viscosity, density) stay in
//! registers across the whole stack pop.
//!
//! # Bit-exactness with the scalar path
//!
//! [`LaneScalar`] has two implementations: `Real` (the scalar kernel) and
//! [`Lane`] (the SIMD kernel). Both run the *same* generic code; the scalar
//! implementation resolves every mask with a branch. Because `sqrt`, `/`, `+`
//! and `*` are IEEE-754 correctly rounded on every supported target, and no
//! expression is fused into an FMA by this crate (see the workspace note on
//! `fast-math`), the two paths produce identical bits — the tests of
//! [`crate::dynamics::particle_pipeline`] assert exactly that.
//!
//! # Lane count
//!

//! on aarch64, scalar elsewhere) and 8 with the `simd8` feature on `f32` builds
//! (AVX when the target enables it, otherwise two 128-bit halves — still the
//! same results). The padding lanes of the last chunk are masked out, so the
//! width is invisible above this module.

use crate::math::{Real, Vector};

use super::soa::LANES;

/// Lane-parallel scalar: either one `Real` or a `LANES`-wide SIMD register.
///
/// The trait is deliberately tiny: everything the kernels need that is *not* a
/// plain arithmetic operator (`+ - * /`, `sqrt`) lives here.
pub trait LaneScalar:
    Copy
    + Clone
    + core::ops::Add<Output = Self>
    + core::ops::Sub<Output = Self>
    + core::ops::Mul<Output = Self>
    + core::ops::Div<Output = Self>
    + core::ops::Neg<Output = Self>
    + core::ops::AddAssign
    + core::ops::MulAssign
{
    /// Distributes `value` to every lane.
    fn splat(value: Real) -> Self;

    /// Reads one lane out of this value.
    fn lane_of(&self, lane: usize) -> Real;

    /// Builds a value from `LANES` lanes.
    fn from_lanes(lanes: [Real; LANES]) -> Self;

    /// Reads every lane.
    fn to_lanes(self) -> [Real; LANES];

    /// Lane-wise `if mask { self } else { other }` (`mask` is 1.0 / 0.0 per lane).
    fn select(self, mask: Self, other: Self) -> Self;

    /// `true` when every lane is finite (NaN and infinities reject).
    fn is_finite(&self) -> bool;

    /// Lane-wise `sqrt`.
    fn lanewise_sqrt(self) -> Self;
}

/// Lane-wise comparisons producing a [`LaneScalar`] mask (`1.0` / `0.0`).
pub trait LaneMask: LaneScalar {
    /// `self <= other`.
    fn le_mask(self, other: Self) -> Self;
    /// `self < other`.
    fn lt_mask(self, other: Self) -> Self;
    /// `self >= other`.
    fn ge_mask(self, other: Self) -> Self;
    /// `self > other`.
    fn gt_mask(self, other: Self) -> Self;
}

impl LaneScalar for Real {
    #[inline(always)]
    fn splat(value: Real) -> Self {
        value
    }
    #[inline(always)]
    fn lane_of(&self, _lane: usize) -> Real {
        *self
    }
    #[inline(always)]
    fn from_lanes(lanes: [Real; LANES]) -> Self {
        lanes[0]
    }
    #[inline(always)]
    fn to_lanes(self) -> [Real; LANES] {
        [self; LANES]
    }
    #[inline(always)]
    fn select(self, mask: Self, other: Self) -> Self {
        if mask != 0.0 { self } else { other }
    }
    #[inline(always)]
    fn is_finite(&self) -> bool {
        Real::is_finite(*self)
    }
    #[inline(always)]
    fn lanewise_sqrt(self) -> Self {
        self.sqrt()
    }
}

impl LaneMask for Real {
    #[inline(always)]
    fn le_mask(self, other: Self) -> Self {
        if self <= other { 1.0 } else { 0.0 }
    }
    #[inline(always)]
    fn lt_mask(self, other: Self) -> Self {
        if self < other { 1.0 } else { 0.0 }
    }
    #[inline(always)]
    fn ge_mask(self, other: Self) -> Self {
        if self >= other { 1.0 } else { 0.0 }
    }
    #[inline(always)]
    fn gt_mask(self, other: Self) -> Self {
        if self > other { 1.0 } else { 0.0 }
    }
}

/// The SIMD register type used by the vectorised kernels.
#[cfg(all(feature = "std", not(target_arch = "spirv")))]
pub type Lane = parry::math::SimdReal;

#[cfg(all(feature = "std", not(target_arch = "spirv")))]
impl LaneScalar for Lane {
    #[inline(always)]
    fn splat(value: Real) -> Self {
        <Self as simba::simd::SimdValue>::splat(value)
    }
    #[inline(always)]
    fn lane_of(&self, lane: usize) -> Real {
        <Self as simba::simd::SimdValue>::extract(self, lane)
    }
    #[inline(always)]
    fn from_lanes(lanes: [Real; LANES]) -> Self {
        Self::from_arr(lanes)
    }
    #[inline(always)]
    fn to_lanes(self) -> [Real; LANES] {
        self.into_arr()
    }
    #[inline(always)]
    fn select(self, mask: Self, other: Self) -> Self {
        use simba::simd::{SimdPartialOrd, SimdValue};
        // `mask != 0` per lane, as a SIMD predicate of the same width.
        let cond: <Self as SimdValue>::SimdBool = mask.simd_ne(Self::ZERO);
        <Self as SimdValue>::select(self, cond, other)
    }
    #[inline(always)]
    fn is_finite(&self) -> bool {
        use simba::simd::{SimdBool, SimdPartialOrd};
        let below = self.simd_lt(Self::splat(Real::INFINITY));
        let above = self.simd_gt(Self::splat(Real::NEG_INFINITY));
        (below & above).all()
    }
    #[inline(always)]
    fn lanewise_sqrt(self) -> Self {
        use simba::simd::SimdComplexField;
        self.simd_sqrt()
    }
}

#[cfg(all(feature = "std", not(target_arch = "spirv")))]
impl LaneMask for Lane {
    #[inline(always)]
    fn le_mask(self, other: Self) -> Self {
        use simba::simd::{SimdBool, SimdPartialOrd};
        SimdBool::if_else(
            self.simd_le(other),
            || Self::splat(1.0),
            || Self::splat(0.0),
        )
    }
    #[inline(always)]
    fn lt_mask(self, other: Self) -> Self {
        use simba::simd::{SimdBool, SimdPartialOrd};
        SimdBool::if_else(
            self.simd_lt(other),
            || Self::splat(1.0),
            || Self::splat(0.0),
        )
    }
    #[inline(always)]
    fn ge_mask(self, other: Self) -> Self {
        use simba::simd::{SimdBool, SimdPartialOrd};
        SimdBool::if_else(
            self.simd_ge(other),
            || Self::splat(1.0),
            || Self::splat(0.0),
        )
    }
    #[inline(always)]
    fn gt_mask(self, other: Self) -> Self {
        use simba::simd::{SimdBool, SimdPartialOrd};
        SimdBool::if_else(
            self.simd_gt(other),
            || Self::splat(1.0),
            || Self::splat(0.0),
        )
    }
}

/// Normalisation constants of the SPH kernels, precomputed once per step.
#[derive(Clone, Copy, Debug, Default)]
pub struct KernelCoefficients {
    /// Smoothing radius.
    pub h: Real,
    /// Squared smoothing radius `h²`.
    pub h2: Real,
    /// Equation-of-state stiffness.
    pub gas_constant: Real,
    /// Rest density.
    pub rest_density: Real,
    /// Dynamic viscosity.
    pub viscosity: Real,
    /// Surface-tension coefficient.
    pub surface_tension: Real,
    /// Poly6: `315 / (64 pi h^9)`.
    pub poly6_k: Real,
    /// Spiky gradient: `45 / (pi h^6)`.
    pub spiky_k: Real,
    /// Viscosity Laplacian: `45 / (pi h^6)`.
    pub visc_k: Real,
}

impl KernelCoefficients {
    /// Build the constants of a [`FluidParams`].
    ///
    /// [`FluidParams`]: crate::dynamics::fluid::FluidParams
    pub fn new(
        h: Real,
        gas_constant: Real,
        rest_density: Real,
        viscosity: Real,
        surface_tension: Real,
    ) -> Self {
        // Real is 32 or 64 depending on the crate: the cast is required in one
        // build and redundant in the other.
        #[allow(clippy::unnecessary_cast)]
        let pi = core::f64::consts::PI as Real;
        Self {
            h,
            h2: h * h,
            gas_constant,
            rest_density,
            viscosity,
            surface_tension,
            poly6_k: 315.0 / (64.0 * pi * h.powi(9)),
            spiky_k: 45.0 / (pi * h.powi(6)),
            visc_k: 45.0 / (pi * h.powi(6)),
        }
    }
}

/// The SPH kernels, generic over the lane width.
///
/// Every function takes the *squared* distance for the cutoff test (that is what
/// the caller has) and returns exactly zero for a masked lane, so masked lanes
/// leave the force accumulation untouched.
pub struct SphKernels;

impl SphKernels {
    /// Poly6 weight `W(d^2, h)`, zero outside the radius.
    #[inline(always)]
    pub fn poly6<L: LaneScalar + LaneMask>(c: &KernelCoefficients, d2: L) -> L {
        let h2 = L::splat(c.h2);
        let inside = h2.ge_mask(d2);
        let diff = h2 - d2;
        let w = diff * diff * diff * L::splat(c.poly6_k);
        w.select(inside, L::splat(0.0))
    }

    /// Spiky pressure-gradient kernel `grad W(r_ij, h)`, pointing from `j` to `i`.
    ///
    /// `rij` is `p_i - p_j`; `d2` its squared length. A coincident pair is
    /// handled by the caller: the spiky direction is undefined there, so this
    /// returns zero and [`PairState::accumulate_force`] substitutes the
    /// deterministic axis scaled by [`Self::spiky_magnitude_at_zero`].
    #[inline(always)]
    pub fn spiky<L: LaneScalar + LaneMask>(c: &KernelCoefficients, rij: &[L; 3], d2: L) -> [L; 3] {
        let h = L::splat(c.h);
        let inside = L::splat(c.h2).gt_mask(d2);
        let regular = L::splat(1.0e-18).lt_mask(d2);
        let one = L::splat(1.0);
        // Masked lanes must not turn the division into NaN/inf; they are zeroed
        // by the final select anyway, so any positive divisor does.
        let d = d2.lanewise_sqrt().select(inside, one).select(regular, one);
        let diff = h - d;
        let mag = diff * diff * L::splat(-c.spiky_k) / d;
        let zero = L::splat(0.0);
        [
            (rij[0] * mag).select(inside, zero),
            (rij[1] * mag).select(inside, zero),
            (rij[2] * mag).select(inside, zero),
        ]
    }

    /// Viscosity Laplacian `lap W(d, h)`.
    #[inline(always)]
    pub fn viscosity_laplacian<L: LaneScalar + LaneMask>(c: &KernelCoefficients, d2: L) -> L {
        let inside = L::splat(c.h2).gt_mask(d2);
        let zero = L::splat(0.0);
        let d = d2.lanewise_sqrt().select(inside, zero);
        let diff = L::splat(c.h) - d;
        (diff * L::splat(c.visc_k)).select(inside, zero)
    }

    /// The deterministic separation axis of a coincident pair `(i, j)`.
    ///
    /// The pair must not explode (the spiky direction is `0/0` there), so the
    /// direction is chosen from the `(i + j) % 3` index pair and the magnitude is
    /// the spiky slope evaluated at a nominal distance. The result is a pure
    /// function of the two ids, which is what keeps the vectorised and scalar paths
    /// identical, and reproduces the legacy all-pairs behaviour bit for bit.
    #[inline(always)]
    pub fn axis(i: u32, j: u32) -> Vector {
        #[cfg(feature = "dim3")]
        {
            match (i.wrapping_add(j)) % 3 {
                0 => Vector::new(-1.0, 0.0, 0.0),
                1 => Vector::new(0.0, -1.0, 0.0),
                _ => Vector::new(0.0, 0.0, -1.0),
            }
        }
        #[cfg(feature = "dim2")]
        {
            let _ = j;
            Vector::new(-1.0, 0.0)
        }
    }

    /// The spiky magnitude at (almost) zero distance, used for coincident pairs.
    #[inline(always)]
    pub fn spiky_magnitude_at_zero(c: &KernelCoefficients) -> Real {
        let dist: Real = 1.0e-9;
        let diff = c.h - dist;
        c.spiky_k * diff * diff
    }
}

/// Per-lane state of the pop of one particle's neighbour stack.
///
/// The accumulators mirror the legacy force loop *exactly*: `pressure_force` and
/// `viscosity_force` are summed independently over the neighbours (in ascending
/// particle id) and combined only in [`Self::epilogue`]. That is what keeps the
/// vectorised path bit-identical to the scalar one.
pub struct PairState<L: LaneScalar + LaneMask> {
    /// Kernel constants of this step.
    pub coefficients: KernelCoefficients,
    /// `p_i - p_j`, x.
    pub dx: L,
    /// `p_i - p_j`, y.
    pub dy: L,
    /// `p_i - p_j`, z.
    pub dz: L,
    /// `v_j - v_i`, x.
    pub dvx: L,
    /// `v_j - v_i`, y.
    pub dvy: L,
    /// `v_j - v_i`, z.
    pub dvz: L,
    /// Neighbour mass `m_j`.
    pub mass_j: L,
    /// `p_i / rho_i^2` of the source particle.
    pub p_i_over_rho_i2: L,
    /// `p_j / rho_j^2` of the neighbour.
    pub p_j_over_rho_j2: L,
    /// Density of the neighbour `rho_j` (the viscosity scale divides by it).
    pub rho_j: L,
    /// Position of the neighbour `p_j` (the surface-tension centroid sums it).
    pub neighbor_pos: [L; 3],
    /// `sum m_j (p_i/rho_i^2 + p_j/rho_j^2) grad W`, the pressure accumulator.
    pub pressure_force: [L; 3],
    /// `sum m_j (v_j - v_i) / rho_j lap W`, the viscosity accumulator.
    pub viscosity_force: [L; 3],
    /// `sum p_j`, the neighbour-centroid accumulator (surface tension).
    pub centroid: [L; 3],
    /// Number of accepted neighbours.
    pub neighbors: L,
    /// Density accumulator (see [`Self::accumulate_density`]).
    pub density: L,
    /// Deterministic axis of a coincident lane, in lane space (`(i + j) % 3`).
    pub coincident_axis: [L; 3],
}

impl<L: LaneScalar + LaneMask> PairState<L> {
    /// Clear the accumulators and seed the density with the self contribution.
    #[inline]
    pub fn new(coefficients: KernelCoefficients, mass_i: L) -> Self {
        // `W(0) = poly6_k * h^6`: the legacy self term `poly6(0) * m_i`.
        let w0 =
            L::splat(coefficients.poly6_k * coefficients.h2 * coefficients.h2 * coefficients.h2);
        Self {
            coefficients,
            dx: L::splat(0.0),
            dy: L::splat(0.0),
            dz: L::splat(0.0),
            dvx: L::splat(0.0),
            dvy: L::splat(0.0),
            dvz: L::splat(0.0),
            mass_j: L::splat(0.0),
            p_i_over_rho_i2: L::splat(0.0),
            p_j_over_rho_j2: L::splat(0.0),
            rho_j: L::splat(1.0),
            neighbor_pos: [L::splat(0.0); 3],
            pressure_force: [L::splat(0.0); 3],
            viscosity_force: [L::splat(0.0); 3],
            centroid: [L::splat(0.0); 3],
            neighbors: L::splat(0.0),
            density: w0 * mass_i,
            coincident_axis: [L::splat(0.0); 3],
        }
    }

    /// Apply the density kernel of one popped neighbour.
    #[inline(always)]
    pub fn accumulate_density(&mut self, d2: L) {
        self.density += self.mass_j * SphKernels::poly6(&self.coefficients, d2);
    }

    /// Apply the pressure / viscosity / surface-tension kernels of one popped
    /// neighbour.
    ///
    /// `self_lane` is `1.0` in the lanes whose neighbour *is* the particle itself
    /// (`j == i`): the legacy loop skips those, and so must this.
    #[inline(always)]
    pub fn accumulate_force(&mut self, d2: L, self_lane: L) {
        let c = self.coefficients;
        let mut grad = SphKernels::spiky(&c, &[self.dx, self.dy, self.dz], d2);
        let inside = L::splat(c.h2).gt_mask(d2);
        // Coincident pair: substitute the deterministic axis.
        let coincident = L::splat(1.0e-18).ge_mask(d2) * inside;
        let mag = L::splat(SphKernels::spiky_magnitude_at_zero(&c));
        let zero = L::splat(0.0);
        for k in 0..3 {
            let fallback = self.coincident_axis[k] * mag;
            grad[k] = fallback.select(coincident, grad[k]);
            // A self lane contributes nothing (`j == i` is skipped by the old loop).
            grad[k] = zero.select(self_lane, grad[k]);
        }

        let lap = SphKernels::viscosity_laplacian(&c, d2);
        let pressure_scale = (self.p_i_over_rho_i2 + self.p_j_over_rho_j2) * self.mass_j;
        let dv = [self.dvx, self.dvy, self.dvz];
        // Centroid / neighbour count only cover accepted (in range, non-self) pairs.
        let accepted = inside * (L::splat(1.0) - self_lane);
        for k in 0..3 {
            // Legacy grouping: `((m_j * dv) / rho_j) * lap`, kept element-wise so no
            // fused multiply-add can creep in and break bit-exactness.
            let visc = (self.mass_j * dv[k]) / self.rho_j * lap;
            self.pressure_force[k] += grad[k] * pressure_scale;
            self.viscosity_force[k] += visc;
            self.centroid[k] += self.neighbor_pos[k].select(accepted, zero);
        }
        self.neighbors += accepted;
    }

    /// Force epilogue: `-pressure + mu * viscosity + gravity + external`.
    ///
    /// Mirrors the legacy expression
    /// `a = -pressure_force + mu * viscosity_force + gravity (+ surface tension)`
    /// operation for operation, so the accumulated values agree bit for bit.
    #[inline]
    pub fn epilogue(
        &self,
        accel_external: [L; 3],
        pi: [L; 3],
        gravity: [L; 3],
        apply_surface_tension: bool,
    ) -> [L; 3] {
        let mu = L::splat(self.coefficients.viscosity);
        let st = L::splat(self.coefficients.surface_tension);
        let one = L::splat(1.0);
        let zero = L::splat(0.0);
        let has_neighbors = L::splat(0.5).lt_mask(self.neighbors);
        let mut a = [zero; 3];
        for k in 0..3 {
            let pressure_accel = -self.pressure_force[k];
            let viscosity_accel = mu * self.viscosity_force[k];
            let mut acc = pressure_accel + viscosity_accel + gravity[k] + accel_external[k];
            if apply_surface_tension {
                let centroid = self.centroid[k] / self.neighbors.select(has_neighbors, one);
                let pull = st * (centroid - pi[k]);
                acc += pull.select(has_neighbors, zero);
            }
            a[k] = acc;
        }
        a
    }
}

/// Semi-implicit Euler epilogue over lane groups: `v += a * dt; p += v * dt`.
///
/// `acceleration` is the uniform per-particle acceleration added at integration
/// time (gravity); the pair-accumulated part is already in
/// [`super::soa::SoaParticles::accel`]. Operation order matches the legacy
/// `FluidWorld::step`: `vel += a * dt` then `pos += vel * dt` with the *updated*
/// velocity.
pub fn integrate_soa_simd(cloud: &mut super::soa::SoaParticles, acceleration: Vector, dt: Real) {
    let n = cloud.len();
    if n == 0 {
        return;
    }
    let g = [acceleration.x, acceleration.y, acceleration.z];
    let dt_l = Lane::splat(dt);

    const ZERO: [Real; LANES] = [0.0; LANES];
    let mut a = [ZERO; 3];
    let mut p = [ZERO; 3];
    let mut v = [ZERO; 3];

    let mut chunk = 0;
    while chunk < n {
        let count = LANES.min(n - chunk);
        for lane in 0..LANES {
            let i = chunk + lane;
            let ok = lane < count;
            for axis in 0..3 {
                a[axis][lane] = if ok {
                    cloud.accel.axis(axis)[i] + g[axis]
                } else {
                    0.0
                };
                p[axis][lane] = cloud.pos.axis(axis)[i];
                v[axis][lane] = cloud.vel.axis(axis)[i];
            }
        }
        let mut new_p = [ZERO; 3];
        let mut new_v = [ZERO; 3];
        for axis in 0..3 {
            let vel = Lane::from_lanes(v[axis]) + Lane::from_lanes(a[axis]) * dt_l;
            let pos = Lane::from_lanes(p[axis]) + vel * dt_l;
            new_v[axis] = vel.to_lanes();
            new_p[axis] = pos.to_lanes();
        }
        for lane in 0..count {
            let i = chunk + lane;
            for axis in 0..3 {
                cloud.pos.axis_mut(axis)[i] = new_p[axis][lane];
                cloud.vel.axis_mut(axis)[i] = new_v[axis][lane];
            }
        }
        chunk += count;
    }
}

/// The scalar reference epilogue (used by the non-SIMD build and by the
/// SIMD-vs-scalar equality test).
pub fn integrate_soa_scalar(cloud: &mut super::soa::SoaParticles, acceleration: Vector, dt: Real) {
    for i in 0..cloud.len() {
        let a = cloud.accel.get(i) + acceleration;
        let v = cloud.vel.get(i) + a * dt;
        cloud.vel.set(i, v);
        cloud.pos.set(i, v * dt + cloud.pos.get(i));
    }
}

/// `true` when this build has explicit SIMD kernels linked in.
pub const SIMD_AVAILABLE: bool = cfg!(all(feature = "std", not(target_arch = "spirv")));

/// The lane width the kernels were compiled with.
pub const fn lane_width() -> usize {
    LANES
}
