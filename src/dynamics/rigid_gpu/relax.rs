//! The CPU reference implementation of the contact relaxation.
//!
//! This is the *same* algorithm the GPU kernels run, and it is the definition the
//! GPU path is tested against: a Jacobi (simultaneous, order-independent) projection
//! of the accumulated contact impulses, split into two passes so no atomics are
//! needed on the device —
//!
//! 1. every contact point computes its impulse delta from the *frozen* velocities,
//! 2. every body sums the deltas of its contacts (CSR order) and applies them.
//!
//! Unlike the solver's Gauss-Seidel sweeps, the result does not depend on a constraint
//! ordering, which is what makes it portable to a device. It therefore runs **in
//! addition to** the solver's own sweeps: it only ever removes closing velocity
//! (the accumulated impulse is clamped at zero), so it cannot inject energy.

use crate::alloc_prelude::*;
use crate::math::Real;

use super::contacts::{ContactPack, mul_sym};

/// Scratch reused across steps (and across both backends' calls).
#[derive(Default)]
pub(crate) struct RelaxScratch {
    /// Current accumulated normal impulse per point.
    lambda: Vec<Real>,
    /// Impulse delta of the current iteration per point.
    delta: Vec<Real>,
}

/// Runs `iterations` Jacobi relaxation iterations on the packed state.
///
/// `omega` is the under-relaxation factor: `1.0` is a full Jacobi step, smaller values
/// damp the overshoot a tall stack exhibits when every contact of a body fires from the
/// same frozen snapshot.
///
/// Writes the resulting velocities into `bodies` (the packed arrays) and returns the
/// largest remaining closing speed of the contact points.
pub(crate) fn relax_cpu(
    bodies: &mut super::contacts::BodyPack,
    contacts: &ContactPack,
    scratch: &mut RelaxScratch,
    iterations: u32,
    omega: Real,
) -> Real {
    let count = contacts.len();
    scratch.lambda.clear();
    scratch.lambda.resize(count, 0.0);
    scratch.delta.clear();
    scratch.delta.resize(count, 0.0);
    if count == 0 {
        return 0.0;
    }

    for _ in 0..iterations {
        // ── Pass A: one impulse delta per contact point, from frozen velocities ──
        for (ordinal, point) in contacts.points.iter().enumerate() {
            let a = point.body_a as usize;
            let b = point.body_b as usize;
            let va = point_velocity(bodies, a, point.arm_a);
            let vb = point_velocity(bodies, b, point.arm_b);
            // `vn + bias` is the excess closing speed: zero for a touching point, and
            // `dist / dt`-limited for a speculative one (it may still close its gap).
            let vn = point.normal.dot(vb - va) + point.bias;
            // Target: `vn == 0`. The clamp keeps the accumulated impulse non-negative,
            // i.e. contacts can push but never pull.
            let next = (scratch.lambda[ordinal] - omega * point.inv_mass * vn).max(0.0);
            scratch.delta[ordinal] = next - scratch.lambda[ordinal];
            scratch.lambda[ordinal] = next;
        }

        // ── Pass B: reduce the deltas onto the bodies, in CSR order ──
        for body in 1..bodies.len() {
            let start = contacts.csr_offsets[body] as usize;
            let end = contacts.csr_offsets[body + 1] as usize;
            if start == end {
                continue;
            }
            let mut linear = bodies.linear[body];
            let mut angular = bodies.angular[body];
            let inv_mass = bodies.inv_mass[body];
            let inv_inertia = bodies.inv_inertia[body];
            for &(ordinal, side) in &contacts.csr_entries[start..end] {
                let ordinal = ordinal as usize;
                let point = &contacts.points[ordinal];
                let impulse = point.normal * scratch.delta[ordinal];
                // Per-axis inverse mass: a body with a locked axis does not respond
                // along it (the packed mass is the per-axis vector).
                let delta = impulse * inv_mass;
                if side == 1 {
                    linear += delta;
                    angular += mul_sym(&inv_inertia, point.arm_b.cross(impulse));
                } else {
                    linear -= delta;
                    angular -= mul_sym(&inv_inertia, point.arm_a.cross(impulse));
                }
            }
            bodies.linear[body] = linear;
            bodies.angular[body] = angular;
        }
    }

    super::contacts::max_closing(bodies, contacts)
}

/// Velocity of the contact point of the packed body `slot`.
#[inline]
fn point_velocity(
    bodies: &super::contacts::BodyPack,
    slot: usize,
    arm: crate::math::Vector,
) -> crate::math::Vector {
    super::contacts::point_velocity(bodies.linear[slot], bodies.angular[slot], arm)
}
