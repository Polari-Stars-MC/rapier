//! Packing of one step's narrow-phase contacts into the flat, dense form the
//! relaxation kernels (CPU reference and GPU) operate on.
//!
//! Everything here is SoA: one array per attribute, indexed by contact-point ordinal
//! (or by dense body ordinal). The layout is the same on both backends, so the GPU
//! path uploads these arrays verbatim and the CPU path iterates them directly.

use crate::alloc_prelude::*;
use crate::dynamics::{RigidBodyHandle, RigidBodySet};
use crate::geometry::{ColliderSet, NarrowPhase, SolverFlags};
use crate::math::{Real, Vector};

/// Dense slot reserved for "no body" (a world-attached contact side).
///
/// Slot `0` is never a real body: it holds zero inverse mass, zero inverse inertia
/// and zero velocity, so a kernel that reads it computes a zero response instead of
/// branching on a sentinel.
pub(crate) const WORLD_SLOT: u32 = 0;

/// One contact point of the manifold, in the solver's own conventions.
#[derive(Copy, Clone, Debug)]
pub(crate) struct ContactPointData {
    pub body_a: u32,
    pub body_b: u32,
    /// World-space contact normal, pointing from body A towards body B.
    pub normal: Vector,
    /// Arm from body A's center of mass to the contact point on A.
    pub arm_a: Vector,
    /// Arm from body B's center of mass to the contact point on B.
    pub arm_b: Vector,
    /// Effective inverse mass of the normal row (`1 / K`), `0` for a world-world point.
    pub inv_mass: Real,
    /// Speculative bias: the closing speed this point may still have before it would
    /// penetrate within the step (`dist / dt` for a separated point, `0` when touching).
    pub bias: Real,
}

/// Per-body relaxation state, dense in `0..len`. Slot `0` is the world slot.
#[derive(Default)]
pub(crate) struct BodyPack {
    pub handles: Vec<RigidBodyHandle>,
    pub linear: Vec<Vector>,
    pub angular: Vec<Vector>,
    /// Per-axis inverse mass (translation locking included), dense like the rest.
    pub inv_mass: Vec<Vector>,
    /// Symmetric world-space inverse inertia, packed as
    /// `[m11, m12, m13, m22, m23, m33]`.
    pub inv_inertia: Vec<[Real; 6]>,
    /// Dense slot by raw body index (`u32::MAX` = not packed this step).
    dense_of: Vec<u32>,
}

impl BodyPack {
    pub fn len(&self) -> usize {
        self.handles.len()
    }

    pub fn clear(&mut self) {
        for raw in self.dense_of.iter_mut() {
            *raw = u32::MAX;
        }
        self.handles.clear();
        self.linear.clear();
        self.angular.clear();
        self.inv_mass.clear();
        self.inv_inertia.clear();
        // Slot 0 is the world slot, present from the start of every pack.
        self.handles.push(RigidBodyHandle::default());
        self.linear.push(Vector::ZERO);
        self.angular.push(Vector::ZERO);
        self.inv_mass.push(Vector::ZERO);
        self.inv_inertia.push([0.0; 6]);
    }

    fn dense_slot(&mut self, handle: RigidBodyHandle) -> u32 {
        let key = handle.into_raw_parts().0 as usize;
        if key >= self.dense_of.len() {
            self.dense_of.resize(key + 1, u32::MAX);
        }
        let slot = self.dense_of[key];
        if slot != u32::MAX {
            return slot;
        }
        let slot = self.handles.len() as u32;
        self.dense_of[key] = slot;
        self.handles.push(handle);
        self.linear.push(Vector::ZERO);
        self.angular.push(Vector::ZERO);
        self.inv_mass.push(Vector::ZERO);
        self.inv_inertia.push([0.0; 6]);
        slot
    }

    /// Appends `handle`'s state if it is a dynamic body, or returns `WORLD_SLOT`.
    fn push_dynamic(&mut self, bodies: &RigidBodySet, handle: Option<RigidBodyHandle>) -> u32 {
        let Some(handle) = handle else {
            return WORLD_SLOT;
        };
        let Some(rb) = bodies.get(handle) else {
            return WORLD_SLOT;
        };
        if !rb.is_dynamic() {
            return WORLD_SLOT;
        }
        let slot = self.dense_slot(handle);
        let idx = slot as usize;
        self.linear[idx] = rb.linvel();
        self.angular[idx] = rb.angvel();
        self.inv_mass[idx] = rb.mass_properties().effective_inv_mass;
        let ii = &rb.mass_properties().effective_world_inv_inertia;
        self.inv_inertia[idx] = [ii.m11, ii.m12, ii.m13, ii.m22, ii.m23, ii.m33];
        slot
    }

    /// World-space center of mass of the packed slot (`0` → origin).
    pub fn center_of_mass(&self, bodies: &RigidBodySet, slot: u32) -> Vector {
        if slot == WORLD_SLOT {
            return Vector::ZERO;
        }
        bodies
            .get(self.handles[slot as usize])
            .map(|rb| rb.mass_properties().world_com)
            .unwrap_or(Vector::ZERO)
    }

    #[cfg(feature = "gpu")]
    pub fn set(&mut self, slot: usize, linear: Vector, angular: Vector) {
        self.linear[slot] = linear;
        self.angular[slot] = angular;
    }

    /// Writes the packed velocities of the real bodies back into the body set.
    ///
    /// Sleeping bodies keep their velocities (the relaxation never wakes a body);
    /// the packed set only contains the bodies a contact reached, which the solver
    /// has already marked awake-or-asleep for this step.
    pub fn write_back(&self, bodies: &mut RigidBodySet) {
        for slot in 1..self.len() {
            if let Some(rb) = bodies.get_mut(self.handles[slot]) {
                rb.set_linvel(self.linear[slot], false);
                rb.set_angvel(self.angular[slot], false);
            }
        }
    }
}

/// The flat contact list plus its body→contact CSR adjacency.
#[derive(Default)]
pub(crate) struct ContactPack {
    pub points: Vec<ContactPointData>,
    /// Offsets into `csr_entries`, one per body slot plus a terminator.
    pub csr_offsets: Vec<u32>,
    /// `(point ordinal, side)` with `side = 0` for body A and `1` for body B.
    pub csr_entries: Vec<(u32, u32)>,
    /// Accumulated normal impulse per point, carried across the iterations.
    pub lambda: Vec<Real>,
    /// Impulse delta of the current iteration, per point.
    pub delta: Vec<Real>,
    /// Scratch of the CSR counting sort.
    counts: Vec<u32>,
}

impl ContactPack {
    pub fn len(&self) -> usize {
        self.points.len()
    }

    fn clear(&mut self) {
        self.points.clear();
        self.csr_offsets.clear();
        self.csr_entries.clear();
        self.lambda.clear();
        self.delta.clear();
    }

    /// Builds the CSR adjacency from `points` (counting sort, so the entry order is
    /// the point order inside each body list and the sum order is deterministic).
    fn build_csr(&mut self, num_bodies: usize) {
        self.counts.clear();
        self.counts.resize(num_bodies + 1, 0);
        for point in &self.points {
            for body in [point.body_a, point.body_b] {
                if body != WORLD_SLOT {
                    self.counts[body as usize + 1] += 1;
                }
            }
        }
        for i in 1..self.counts.len() {
            self.counts[i] += self.counts[i - 1];
        }
        // `counts` is now the inclusive prefix sum, i.e. exactly the CSR offsets: the
        // world slot (0) owns no entry, so its range is empty.
        self.csr_offsets.clear();
        self.csr_offsets.extend_from_slice(&self.counts);
        self.csr_entries.clear();
        self.csr_entries
            .resize(self.csr_offsets[num_bodies] as usize, (0, 0));
        let mut cursor = self.csr_offsets.clone();
        for (ordinal, point) in self.points.iter().enumerate() {
            for (body, side) in [(point.body_a, 0u32), (point.body_b, 1u32)] {
                if body == WORLD_SLOT {
                    continue;
                }
                let entry = &mut cursor[body as usize];
                self.csr_entries[*entry as usize] = (ordinal as u32, side);
                *entry += 1;
            }
        }
        self.lambda.clear();
        self.lambda.resize(self.points.len(), 0.0);
        self.delta.clear();
        self.delta.resize(self.points.len(), 0.0);
    }
}

/// Packs every solver-active contact manifold point of `narrow_phase`.
///
/// Returns the number of packed points. `max_points` bounds the work: a scene above
/// it is left entirely to the solver (no partial packing, so results stay
/// all-or-nothing).
pub(crate) fn pack(
    bodies: &RigidBodySet,
    colliders: &ColliderSet,
    narrow_phase: &NarrowPhase,
    body_pack: &mut BodyPack,
    out: &mut ContactPack,
    max_points: usize,
    dt: Real,
) -> usize {
    body_pack.clear();
    out.clear();
    // Points beyond this gap cannot be reached within the step, whatever the velocity.
    let step_len = dt.max(0.0);

    for pair in narrow_phase.contact_pairs() {
        let (Some(collider1), Some(collider2)) =
            (colliders.get(pair.collider1), colliders.get(pair.collider2))
        else {
            continue;
        };
        let pose1 = collider1.position();
        let pose2 = collider2.position();
        for manifold in pair.manifolds() {
            if !manifold
                .data
                .solver_flags
                .contains(SolverFlags::COMPUTE_RIGID_IMPULSES)
            {
                continue;
            }
            let normal = manifold.data.normal;
            let slot_a = body_pack.push_dynamic(bodies, manifold.data.rigid_body1);
            let slot_b = body_pack.push_dynamic(bodies, manifold.data.rigid_body2);
            if slot_a == WORLD_SLOT && slot_b == WORLD_SLOT {
                // Two fixed colliders: nothing to relax.
                continue;
            }
            let com_a = body_pack.center_of_mass(bodies, slot_a);
            let com_b = body_pack.center_of_mass(bodies, slot_b);
            for point in &manifold.points {
                if out.points.len() >= max_points {
                    out.clear();
                    return 0;
                }
                let arm_a = pose1.translation + pose1.rotation * point.local_p1 - com_a;
                let arm_b = pose2.translation + pose2.rotation * point.local_p2 - com_b;
                let inv_mass = effective_inv_mass(body_pack, slot_a, slot_b, arm_a, arm_b, normal);
                // Speculative bias: a point that is still `dist` apart may close at
                // `dist / dt` before it would penetrate, so only the excess closing
                // speed is removed. Touching and penetrating points (: `bias == 0`) are
                // driven to zero relative normal velocity.
                let bias = if point.dist > 0.0 {
                    if step_len > 0.0 {
                        point.dist / step_len
                    } else {
                        Real::MAX
                    }
                } else {
                    0.0
                };
                out.points.push(ContactPointData {
                    body_a: slot_a,
                    body_b: slot_b,
                    normal,
                    arm_a,
                    arm_b,
                    inv_mass,
                    bias,
                });
            }
        }
    }

    if out.points.is_empty() {
        return 0;
    }
    out.build_csr(body_pack.len());
    out.points.len()
}

/// `1 / (n·(M⁻¹ + r×I⁻¹r)·n)` of the two-sided normal row, `0` when immovable.
fn effective_inv_mass(
    bodies: &BodyPack,
    slot_a: u32,
    slot_b: u32,
    arm_a: Vector,
    arm_b: Vector,
    normal: Vector,
) -> Real {
    let mut k = 0.0;
    for (slot, arm) in [(slot_a, arm_a), (slot_b, arm_b)] {
        if slot == WORLD_SLOT {
            continue;
        }
        let idx = slot as usize;
        // `nᵀ M⁻¹ n` with a per-axis inverse mass (translation-locking aware).
        k += normal.dot(bodies.inv_mass[idx] * normal);
        let torque = arm.cross(normal);
        k += torque.dot(mul_sym(&bodies.inv_inertia[idx], torque));
    }
    if k > 0.0 { 1.0 / k } else { 0.0 }
}

/// Multiplies a symmetric `3×3` matrix, packed as `[m11, m12, m13, m22, m23, m33]`,
/// by `v`.
#[inline]
pub(crate) fn mul_sym(m: &[Real; 6], v: Vector) -> Vector {
    Vector::new(
        m[0] * v.x + m[1] * v.y + m[2] * v.z,
        m[1] * v.x + m[3] * v.y + m[4] * v.z,
        m[2] * v.x + m[4] * v.y + m[5] * v.z,
    )
}

/// Velocity of the contact point of `slot` (`v + ω × arm`).
#[inline]
pub(crate) fn point_velocity(linear: Vector, angular: Vector, arm: Vector) -> Vector {
    linear + angular.cross(arm)
}

/// Largest *excess* closing speed over the packed points (`> 0` while a point closes
/// faster than its gap allows: `dist / dt` for a speculative point, `0` when touching).
pub(crate) fn max_closing(bodies: &BodyPack, contacts: &ContactPack) -> Real {
    let mut worst: Real = 0.0;
    for point in &contacts.points {
        let va = point_velocity(
            bodies.linear[point.body_a as usize],
            bodies.angular[point.body_a as usize],
            point.arm_a,
        );
        let vb = point_velocity(
            bodies.linear[point.body_b as usize],
            bodies.angular[point.body_b as usize],
            point.arm_b,
        );
        let closing = -(point.normal.dot(vb - va) + point.bias);
        if closing > worst {
            worst = closing;
        }
    }
    worst
}
