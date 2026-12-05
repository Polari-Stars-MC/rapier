//! The coordinate (pose) pass: 推栈/压栈 commit of this step's final body poses.
//!
//! Every body the solver moved owns a `next_position`. This pass materializes it:
//!
//! 1. the pose becomes the body's current pose,
//! 2. every collider of the body follows (parent-relative transform),
//! 3. the body's world mass-properties are refreshed (so user code between steps
//!    applies forces with respect to the fresh center of mass),
//! 4. every moved collider yields the **value** the broad phase needs — its fresh
//!    AABB — which is the 给值 half of the push/pop discipline: the value is
//!    attached to its dense body index and only ordered at merge time.
//!
//! The pass is a pure per-body function, so the push/pop distribution cannot change
//! its result; the merge sorts by `(dense index, sequence)`, which is exactly the
//! order a serial walk over the active list produces.

use parry::bounding_volume::BoundingVolume;

use crate::alloc_prelude::*;
use crate::dynamics::rigid_pipeline::work::WorkEngine;
use crate::dynamics::{RigidBody, RigidBodyHandle, RigidBodySet};
use crate::geometry::{Aabb, Collider, ColliderHandle, ColliderSet};
use crate::math::{Pose, Real};

/// One collider's fresh broad-phase AABB, tagged with the body that moved it.
#[derive(Clone, Copy, Debug)]
struct MovedAabb {
    /// Dense position of the body in the active list.
    body: u32,
    /// Emission order inside the body (colliders of one body keep their order).
    seq: u32,
    /// The moved collider.
    handle: ColliderHandle,
    /// Its fresh AABB.
    aabb: Aabb,
}

/// A body whose integrated pose went non-finite, and the last valid pose.
#[derive(Clone, Copy, Debug)]
struct QuarantinedBody {
    body: u32,
    handle: RigidBodyHandle,
    pose: Pose,
}

/// A collider whose geometry produced a non-finite AABB.
#[derive(Clone, Copy, Debug)]
struct QuarantinedCollider {
    body: u32,
    seq: u32,
    handle: ColliderHandle,
}

/// The values one run of the pass assigned, already in dense order.
#[derive(Default)]
pub struct PoseOutput {
    /// `(collider, fresh AABB)` for every moved, enabled collider.
    pub moved: Vec<(ColliderHandle, Aabb)>,
    /// Bodies to neutralize (non-finite integrated pose) with their last valid pose.
    pub quarantined_bodies: Vec<(RigidBodyHandle, Pose)>,
    /// Colliders to neutralize (non-finite AABB).
    pub quarantined_colliders: Vec<ColliderHandle>,
}

impl PoseOutput {
    /// Drop the previous step's values, keeping the allocations.
    pub fn clear(&mut self) {
        self.moved.clear();
        self.quarantined_bodies.clear();
        self.quarantined_colliders.clear();
    }
}

/// How tall the broad-phase AABB of a just-moved collider is: the collision AABB
/// grown by the prediction margin and the collider's soft-body motion margin, plus
/// the swept box of a soft-CCD collider.
fn collider_aabb(co: &Collider, rb: &RigidBody, prediction: Real, dt: Real) -> Aabb {
    let mut aabb = co.compute_collision_aabb(prediction / 2.0 + co.soft_motion_margin(rb));
    if rb.soft_ccd_prediction() > 0.0 {
        let next_pose = rb
            .predict_position_using_velocity_and_forces_with_max_dist(dt, rb.soft_ccd_prediction())
            * co.parent.as_ref().unwrap().pos_wrt_parent;
        let next_aabb = co
            .shape
            .compute_aabb(&next_pose)
            .loosened(co.contact_skin() + prediction / 2.0);
        aabb.merge(&next_aabb);
    }
    aabb
}

/// Commits `next_position` for one body and assigns its colliders' AABBs.
///
/// Returns `true` when the body was processed, `false` when its integrated pose was
/// non-finite (the caller then quarantines it and leaves the body untouched).
///
/// # Safety
///
/// `bodies` and `colliders` must be valid, and the caller must guarantee that no two
/// concurrent calls name the same body or collider (each collider has exactly one
/// parent body, so distinct bodies imply distinct colliders).
unsafe fn commit_one(
    bodies: *mut RigidBodySet,
    colliders: *mut ColliderSet,
    dense: u32,
    handle: RigidBodyHandle,
    prediction: Real,
    dt: Real,
    moved: &mut Vec<MovedAabb>,
    quarantined_bodies: &mut Vec<QuarantinedBody>,
    quarantined_colliders: &mut Vec<QuarantinedCollider>,
) {
    // SAFETY: forwarded from the caller's contract.
    let bodies = unsafe { &mut *bodies };
    // SAFETY: forwarded from the caller's contract.
    let colliders = unsafe { &mut *colliders };
    let rb = bodies.index_mut_internal(handle);

    if !rb.pos.next_position.is_finite() {
        quarantined_bodies.push(QuarantinedBody {
            body: dense,
            handle,
            pose: rb.pos.position,
        });
        return;
    }
    rb.pos.position = rb.pos.next_position;

    // A cluster proxy's pose isn't integrated: the end-of-step soft-body sync moves
    // its colliders to its fresh pose and refreshes their AABBs instead.
    if !rb.is_soft_frame() {
        for (seq, co_handle) in rb.colliders.0.iter().enumerate() {
            let co = colliders.index_mut_internal(*co_handle);
            let new_pos = rb.pos.position * co.parent.as_ref().unwrap().pos_wrt_parent;
            co.pos = crate::geometry::ColliderPosition(new_pos);
            if co.is_enabled() {
                let aabb = collider_aabb(co, rb, prediction, dt);
                if aabb.mins.is_finite() && aabb.maxs.is_finite() {
                    moved.push(MovedAabb {
                        body: dense,
                        seq: seq as u32,
                        handle: *co_handle,
                        aabb,
                    });
                } else {
                    quarantined_colliders.push(QuarantinedCollider {
                        body: dense,
                        seq: seq as u32,
                        handle: *co_handle,
                    });
                }
            }
        }
    }

    rb.mprops
        .update_world_mass_properties(rb.body_type, &rb.pos.position);
}

/// Runs the coordinate pass over `handles` (the active bodies, in dense order).
///
/// The result is written into `out` in dense order, i.e. **identically** to a
/// serial walk, whatever the push/pop claim order was.
pub fn commit_poses(
    engine: &mut super::WorkEngine,
    handles: &[RigidBodyHandle],
    bodies: &mut RigidBodySet,
    colliders: &mut ColliderSet,
    prediction: Real,
    dt: Real,
    chunk: usize,
    out: &mut PoseOutput,
) {
    out.clear();
    if handles.is_empty() {
        return;
    }

    let mut moved: Vec<MovedAabb> = Vec::new();
    let mut quarantined_bodies: Vec<QuarantinedBody> = Vec::new();
    let mut quarantined_colliders: Vec<QuarantinedCollider> = Vec::new();

    {
        let bodies_ptr = core::sync::atomic::AtomicPtr::new(bodies as *mut RigidBodySet);
        let colliders_ptr = core::sync::atomic::AtomicPtr::new(colliders as *mut ColliderSet);

        // The per-worker value buffers are allocated once and merged afterwards, so
        // the push of one worker never contends with another.
        let workers = WorkEngine::worker_count();
        let mut worker_moved: Vec<Vec<MovedAabb>> = Vec::new();
        let mut worker_bodies: Vec<Vec<QuarantinedBody>> = Vec::new();
        let mut worker_colliders: Vec<Vec<QuarantinedCollider>> = Vec::new();
        // One AABB per collider, so the body count is a decent first guess: without a
        // reserve every worker buffer would regrow while the pass runs.
        let per_worker = handles.len() / workers + 1;
        worker_moved.resize_with(workers, || Vec::with_capacity(per_worker));
        worker_bodies.resize_with(workers, Vec::new);
        worker_colliders.resize_with(workers, Vec::new);

        {
            let worker_moved_ptr = core::sync::atomic::AtomicPtr::new(worker_moved.as_mut_ptr());
            let worker_bodies_ptr = core::sync::atomic::AtomicPtr::new(worker_bodies.as_mut_ptr());
            let worker_colliders_ptr =
                core::sync::atomic::AtomicPtr::new(worker_colliders.as_mut_ptr());

            engine.run(handles.len(), chunk, |worker, first, count| {
                // SAFETY: every dense index is claimed exactly once (the queue
                //         guarantees it), each worker only touches its own slot, and
                //         `commit_one` only writes the body/colliders it is given —
                //         which are distinct across indices (a collider has exactly
                //         one parent body). The two world pointers are loaded once per
                //         batch, not once per body.
                unsafe {
                    let bodies = bodies_ptr.load(core::sync::atomic::Ordering::Relaxed);
                    let colliders = colliders_ptr.load(core::sync::atomic::Ordering::Relaxed);
                    let moved = &mut *worker_moved_ptr
                        .load(core::sync::atomic::Ordering::Relaxed)
                        .add(worker);
                    let quarantined_bodies = &mut *worker_bodies_ptr
                        .load(core::sync::atomic::Ordering::Relaxed)
                        .add(worker);
                    let quarantined_colliders = &mut *worker_colliders_ptr
                        .load(core::sync::atomic::Ordering::Relaxed)
                        .add(worker);
                    for dense in first..first + count {
                        commit_one(
                            bodies,
                            colliders,
                            dense as u32,
                            handles[dense],
                            prediction,
                            dt,
                            moved,
                            quarantined_bodies,
                            quarantined_colliders,
                        );
                    }
                }
            });
        }

        // 给值: merge the per-worker values in dense order, which is the order a
        // serial walk would have produced.
        for buffer in &mut worker_moved {
            moved.append(buffer);
        }
        for buffer in &mut worker_bodies {
            quarantined_bodies.append(buffer);
        }
        for buffer in &mut worker_colliders {
            quarantined_colliders.append(buffer);
        }
    }

    // 给值: restore the serial order. `(body, seq)` is unique, so an unstable sort on
    // the packed key is deterministic and much cheaper than a comparator on tuples.
    moved.sort_unstable_by_key(|m| ((m.body as u64) << 32) | m.seq as u64);
    quarantined_bodies.sort_unstable_by_key(|q| q.body);
    quarantined_colliders.sort_unstable_by_key(|q| ((q.body as u64) << 32) | q.seq as u64);

    out.moved.reserve(moved.len());
    for m in moved {
        out.moved.push((m.handle, m.aabb));
    }
    out.quarantined_bodies
        .extend(quarantined_bodies.into_iter().map(|q| (q.handle, q.pose)));
    out.quarantined_colliders
        .extend(quarantined_colliders.into_iter().map(|q| q.handle));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dynamics::RigidBodyBuilder;
    use crate::geometry::ColliderBuilder;
    use crate::math::Vector;

    fn scene() -> (RigidBodySet, ColliderSet, Vec<RigidBodyHandle>) {
        let mut bodies = RigidBodySet::new();
        let mut colliders = ColliderSet::new();
        let mut handles = Vec::new();
        for i in 0..32 {
            let handle = bodies.insert(
                RigidBodyBuilder::dynamic()
                    .translation(Vector::new(i as Real * 0.5, 1.0, 0.0))
                    .build(),
            );
            let co = ColliderBuilder::cuboid(0.25, 0.25, 0.25).build();
            colliders.insert_with_parent(co, handle, &mut bodies);
            // Pretend the solver moved the body this step.
            let rb = bodies.get_mut(handle).unwrap();
            rb.pos.next_position = rb.pos.position;
            handles.push(handle);
        }
        (bodies, colliders, handles)
    }

    #[test]
    fn pose_pass_is_identical_to_a_serial_walk() {
        let (mut bodies_a, mut colliders_a, handles) = scene();
        let (mut bodies_b, mut colliders_b, _) = scene();

        let mut engine = super::super::WorkEngine::new();
        let mut out = PoseOutput::default();
        commit_poses(
            &mut engine,
            &handles,
            &mut bodies_a,
            &mut colliders_a,
            0.02,
            1.0 / 60.0,
            8,
            &mut out,
        );

        // Reference: the same pass, one body at a time, in dense order.
        let mut serial = PoseOutput::default();
        let mut moved = Vec::new();
        let mut qb = Vec::new();
        let mut qc = Vec::new();
        for (dense, handle) in handles.iter().enumerate() {
            // SAFETY: one call at a time, distinct bodies.
            unsafe {
                commit_one(
                    &mut bodies_b as *mut RigidBodySet,
                    &mut colliders_b as *mut ColliderSet,
                    dense as u32,
                    *handle,
                    0.02,
                    1.0 / 60.0,
                    &mut moved,
                    &mut qb,
                    &mut qc,
                );
            }
        }
        serial
            .moved
            .extend(moved.iter().map(|m| (m.handle, m.aabb)));
        serial
            .quarantined_bodies
            .extend(qb.iter().map(|q| (q.handle, q.pose)));
        serial
            .quarantined_colliders
            .extend(qc.iter().map(|q| q.handle));

        assert_eq!(out.moved.len(), serial.moved.len());
        for (a, b) in out.moved.iter().zip(serial.moved.iter()) {
            assert_eq!(a.0, b.0, "the merge must restore the serial order");
            assert_eq!(a.1.mins, b.1.mins);
            assert_eq!(a.1.maxs, b.1.maxs);
        }
        assert_eq!(
            out.quarantined_bodies.len(),
            serial.quarantined_bodies.len()
        );
        assert_eq!(
            out.quarantined_colliders.len(),
            serial.quarantined_colliders.len()
        );
        for handle in handles.iter() {
            let a = bodies_a.get(*handle).unwrap();
            let b = bodies_b.get(*handle).unwrap();
            assert_eq!(a.position().translation, b.position().translation);
            assert_eq!(a.position().rotation, b.position().rotation);
        }
    }
}
