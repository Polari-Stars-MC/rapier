//! The host half of the rigid contact relaxation: packing and unpacking.
//!
//! The device runs one Jacobi sweep: `solve_points` turns the frozen velocity
//! snapshot into one impulse delta per contact point, `scatter_bodies` reduces those
//! deltas onto the bodies in CSR order. Both passes work on flat rows this module
//! fills, so the device never needs to know what a `RigidBodySet` or a manifold is,
//! and the float-sum order stays a host decision.
//!
//! ```text
//! hosts packs:  body rows (6 vec4), point rows (4 vec4), ids, CSR
//! device runs:  solve_points <-> scatter_bodies, `iterations` times
//! host unpacks: linear/angular velocity back into the dense body slots
//! ```

use crate::alloc_prelude::*;
use crate::dynamics::gpu_host::{GpuDevice, RigidOutput, RigidStep};
use crate::dynamics::particle_pipeline::config::GpuUnavailable;
use crate::dynamics::rigid_gpu::contacts::{BodyPack, ContactPack};
use crate::math::Real;

/// `vec4` rows per body: linear, angular, inverse mass, then the three rows of the
/// symmetric world inverse inertia.
const BODY_ROWS: usize = 6;
/// `vec4` rows per contact point: normal with the effective inverse mass, the two
/// arms, and the bias.
const POINT_ROWS: usize = 4;

/// The host buffers a relaxation is packed into, kept across calls.
#[derive(Clone, Default)]
pub(crate) struct RelaxScratch {
    /// `body_count * 24` reals.
    pub(crate) bodies: Vec<f32>,
    /// `point_count * 16` reals.
    pub(crate) geo: Vec<f32>,
    /// `point_count * 2` words.
    pub(crate) ids: Vec<u32>,
    /// `body_count + 1` words.
    pub(crate) offsets: Vec<u32>,
    /// `entry_count * 2` words.
    pub(crate) entries: Vec<u32>,
    /// `body_count * 4` reals: relaxed linear velocity.
    pub(crate) linear: Vec<f32>,
    /// `body_count * 4` reals: relaxed angular velocity.
    pub(crate) angular: Vec<f32>,
}

/// Relax the packed contact velocities on `device`, writing the result back into
/// `bodies`.
pub(crate) fn relax(
    device: &mut dyn GpuDevice,
    scratch: &mut RelaxScratch,
    bodies: &mut BodyPack,
    contacts: &ContactPack,
    iterations: u32,
    omega: Real,
) -> Result<(), GpuUnavailable> {
    let body_count = bodies.len();
    let point_count = contacts.len();
    if point_count == 0 || body_count == 0 || iterations == 0 {
        return Ok(());
    }

    // ── Pack ────────────────────────────────────────────────────────────────
    scratch.bodies.clear();
    scratch.bodies.reserve(body_count * BODY_ROWS * 4);
    for slot in 0..body_count {
        let linear = bodies.linear[slot];
        let angular = bodies.angular[slot];
        let inv_mass = bodies.inv_mass[slot];
        let inertia = bodies.inv_inertia[slot];
        #[allow(clippy::unnecessary_cast)]
        {
            scratch.bodies.extend_from_slice(&[
                linear.x as f32,
                linear.y as f32,
                linear.z as f32,
                0.0,
            ]);
            scratch.bodies.extend_from_slice(&[
                angular.x as f32,
                angular.y as f32,
                angular.z as f32,
                0.0,
            ]);
            scratch.bodies.extend_from_slice(&[
                inv_mass.x as f32,
                inv_mass.y as f32,
                inv_mass.z as f32,
                0.0,
            ]);
            // The symmetric 3x3 inverse inertia, one row of the triangle per row.
            scratch.bodies.extend_from_slice(&[
                inertia[0] as f32,
                inertia[1] as f32,
                inertia[2] as f32,
                0.0,
            ]);
            scratch.bodies.extend_from_slice(&[
                inertia[1] as f32,
                inertia[3] as f32,
                inertia[4] as f32,
                0.0,
            ]);
            scratch.bodies.extend_from_slice(&[
                inertia[2] as f32,
                inertia[4] as f32,
                inertia[5] as f32,
                0.0,
            ]);
        }
    }

    scratch.geo.clear();
    scratch.geo.reserve(point_count * POINT_ROWS * 4);
    scratch.ids.clear();
    scratch.ids.reserve(point_count * 2);
    for point in &contacts.points {
        #[allow(clippy::unnecessary_cast)]
        {
            scratch.geo.extend_from_slice(&[
                point.normal.x as f32,
                point.normal.y as f32,
                point.normal.z as f32,
                point.inv_mass as f32,
            ]);
            scratch.geo.extend_from_slice(&[
                point.arm_a.x as f32,
                point.arm_a.y as f32,
                point.arm_a.z as f32,
                0.0,
            ]);
            scratch.geo.extend_from_slice(&[
                point.arm_b.x as f32,
                point.arm_b.y as f32,
                point.arm_b.z as f32,
                0.0,
            ]);
            scratch
                .geo
                .extend_from_slice(&[point.bias as f32, 0.0, 0.0, 0.0]);
        }
        scratch.ids.push(point.body_a);
        scratch.ids.push(point.body_b);
    }

    scratch.offsets.clear();
    scratch.offsets.extend_from_slice(&contacts.csr_offsets);
    scratch.entries.clear();
    scratch.entries.reserve(contacts.csr_entries.len() * 2);
    for &(point, side) in &contacts.csr_entries {
        scratch.entries.push(point);
        scratch.entries.push(side);
    }

    scratch.linear.clear();
    scratch.linear.resize(body_count * 4, 0.0);
    scratch.angular.clear();
    scratch.angular.resize(body_count * 4, 0.0);

    let entry_count = (scratch.entries.len() / 2) as u32;
    let step = RigidStep {
        body_count: body_count as u32,
        point_count: point_count as u32,
        entry_count,
        iterations,
        #[allow(clippy::unnecessary_cast)]
        omega: omega as f32,
        body_rows: &scratch.bodies,
        point_geo: &scratch.geo,
        point_ids: &scratch.ids,
        csr_offsets: &scratch.offsets,
        csr_entries: &scratch.entries,
    };
    let mut out = RigidOutput {
        linear: &mut scratch.linear,
        angular: &mut scratch.angular,
    };
    device.rigid_step(&step, &mut out)?;

    // ── Unpack ──────────────────────────────────────────────────────────────
    for slot in 0..body_count {
        #[allow(clippy::unnecessary_cast)]
        {
            let linear = crate::math::Vector::new(
                scratch.linear[slot * 4] as Real,
                scratch.linear[slot * 4 + 1] as Real,
                scratch.linear[slot * 4 + 2] as Real,
            );
            let angular = crate::math::Vector::new(
                scratch.angular[slot * 4] as Real,
                scratch.angular[slot * 4 + 1] as Real,
                scratch.angular[slot * 4 + 2] as Real,
            );
            bodies.set(slot, linear, angular);
        }
    }
    Ok(())
}
