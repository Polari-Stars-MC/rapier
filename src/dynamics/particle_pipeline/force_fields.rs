//! 持久力 (persistent forces) for particle clouds.
//!
//! # Persistent vs transient
//!
//! The force model has two halves, exactly like the rigid-body
//! [`force_containers`] model:
//!
//! * **Persistent** fields — gravity, wind, a vortex, a point attractor, drag.
//!   They are registered once with [`ForceFieldSet::add_wind`] & co. and are
//!   re-applied every step until removed. This is the part of the force stage a
//!   user configures, and it survives across steps by design (no per-frame
//!   re-add ritual). Their *evaluation* is re-done every step because it depends
//!   on the current positions/velocities; what persists is the *field definition*
//!   and its parameters.
//! * **Transient** contributions — the SPH pair forces (pressure, viscosity,
//!   surface tension) and any per-step impulse. They are recomputed from the
//!   current state and cleared at the end of each step
//!   ([`ForceFieldSet::end_frame`] drains the transient entries only, mirroring
//!   [`crate::dynamics::force_containers::ForceContainer::end_frame`]).
//!
//! # Determinism
//!
//! Fields are evaluated in registration order ([`ForceFieldSet::fields`] is a
//! `Vec`); for each particle the contributions are summed in that order, so two
//! runs agree bit for bit regardless of backend. (A `HashMap` keyed by field id
//! would have made the summation order depend on insertion history.)
//!
//! [`force_containers`]: crate::dynamics::force_containers

use crate::alloc_prelude::*;
use crate::math::{Real, Vector};

/// Identifies one field inside a [`ForceFieldSet`] (stable until removal).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct ForceFieldId(pub u64);

/// Whether a field survives the end of the step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ForcePersistence {
    /// Re-applied every step until explicitly removed (world gravity, wind, …).
    #[default]
    Persistent,
    /// Applied once and dropped by [`ForceFieldSet::end_frame`] (an explosion
    /// impulse, an event-driven gust, …).
    Transient,
}

/// The shape of the field: what acceleration it produces for a particle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ForceFieldKind {
    /// Constant acceleration (world gravity, a conveyor belt, a bobbing wind).
    Uniform(Vector),
    /// Uniform but velocity-dependent: pulls the velocity towards `velocity`
    /// with a first-order rate (aerodynamic drag / wind).
    VelocityTarget {
        /// Velocity the field drives towards.
        velocity: Vector,
        /// First-order rate (`1/s`); `0` disables the field.
        rate: Real,
    },
    /// Attraction towards a world-space point (planet, magnet, sink).
    PointGravity {
        /// World-space centre.
        center: Vector,
        /// Strength (`> 0` attracts).
        strength: Real,
        /// Softening radius, avoids the singularity at the centre.
        softening: Real,
    },
    /// Rotation around an axis (tornado, swirl).
    Vortex {
        /// World-space axis origin.
        center: Vector,
        /// Rotation axis (need not be normalised).
        axis: Vector,
        /// Angular strength (`1/s`).
        strength: Real,
    },
}

/// One registered field.
#[derive(Clone, Copy, Debug)]
pub struct ForceField {
    /// Unique id.
    pub id: ForceFieldId,
    /// The field shape.
    pub kind: ForceFieldKind,
    /// Persistent or transient.
    pub persistence: ForcePersistence,
    /// Optional per-particle mask (`None` = every particle). Masks are stored
    /// out-of-line to keep the field `Copy` for the GPU uniform buffers.
    pub mask: Option<u32>,
}

/// A per-cloud set of persistent force fields.
///
/// The SPH pair forces are *not* stored here: they are recomputed by the pair
/// stage every step (they are functions of the current neighbour state, not
/// user configuration).
#[derive(Clone, Debug, Default)]
pub struct ForceFieldSet {
    fields: Vec<ForceField>,
    next_id: u64,
    /// Scratch: the per-particle external acceleration of the last evaluation.
    scratch: Vec<Vector>,
}

impl ForceFieldSet {
    /// An empty set.
    pub fn new() -> Self {
        Self {
            fields: Vec::new(),
            next_id: 1,
            scratch: Vec::new(),
        }
    }

    /// The registered fields, in evaluation order.
    #[inline]
    pub fn fields(&self) -> &[ForceField] {
        &self.fields
    }

    /// Number of registered fields.
    #[inline]
    pub fn len(&self) -> usize {
        self.fields.len()
    }

    /// `true` when no field is registered.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.fields.is_empty()
    }

    /// Register a field and return its id.
    pub fn add(&mut self, kind: ForceFieldKind, persistence: ForcePersistence) -> ForceFieldId {
        let id = ForceFieldId(self.next_id);
        self.next_id += 1;
        self.fields.push(ForceField {
            id,
            kind,
            persistence,
            mask: None,
        });
        id
    }

    /// Register a persistent uniform acceleration.
    pub fn add_uniform(&mut self, acceleration: Vector) -> ForceFieldId {
        self.add(
            ForceFieldKind::Uniform(acceleration),
            ForcePersistence::Persistent,
        )
    }

    /// Register a persistent wind (velocity target).
    pub fn add_wind(&mut self, velocity: Vector, drag_rate: Real) -> ForceFieldId {
        self.add(
            ForceFieldKind::VelocityTarget {
                velocity,
                rate: drag_rate,
            },
            ForcePersistence::Persistent,
        )
    }

    /// Register a persistent point attractor.
    pub fn add_point_gravity(
        &mut self,
        center: Vector,
        strength: Real,
        softening: Real,
    ) -> ForceFieldId {
        self.add(
            ForceFieldKind::PointGravity {
                center,
                strength,
                softening: softening.max(1.0e-6),
            },
            ForcePersistence::Persistent,
        )
    }

    /// Register a persistent vortex.
    pub fn add_vortex(&mut self, center: Vector, axis: Vector, strength: Real) -> ForceFieldId {
        self.add(
            ForceFieldKind::Vortex {
                center,
                axis,
                strength,
            },
            ForcePersistence::Persistent,
        )
    }

    /// Register a one-shot transient force (a single-step acceleration).
    pub fn add_impulse(&mut self, acceleration: Vector) -> ForceFieldId {
        self.add(
            ForceFieldKind::Uniform(acceleration),
            ForcePersistence::Transient,
        )
    }

    /// Restrict a field to the particles whose bit is set in `mask`
    /// (bit `i % 32` of word `i / 32`; a `None` mask means "all").
    pub fn set_mask(&mut self, id: ForceFieldId, mask: Option<u32>) -> bool {
        match self.field_mut(id) {
            Some(field) => {
                field.mask = mask;
                true
            }
            None => false,
        }
    }

    /// Remove a field by id.
    pub fn remove(&mut self, id: ForceFieldId) -> bool {
        if let Some(index) = self.fields.iter().position(|f| f.id == id) {
            self.fields.remove(index);
            true
        } else {
            false
        }
    }

    /// Remove every field.
    pub fn clear(&mut self) {
        self.fields.clear();
    }

    /// Drop the transient fields at the end of the step (persistent ones stay).
    pub fn end_frame(&mut self) {
        self.fields
            .retain(|f| f.persistence == ForcePersistence::Persistent);
    }

    /// Number of transient fields that will act this step.
    pub fn transient_len(&self) -> usize {
        self.fields
            .iter()
            .filter(|f| f.persistence == ForcePersistence::Transient)
            .count()
    }

    /// Mutable access to one field.
    pub fn field_mut(&mut self, id: ForceFieldId) -> Option<&mut ForceField> {
        self.fields.iter_mut().find(|f| f.id == id)
    }

    /// The acceleration a field produces at `(pos, vel)`.
    #[inline]
    pub fn accel_at(kind: &ForceFieldKind, pos: Vector, vel: Vector) -> Vector {
        match *kind {
            ForceFieldKind::Uniform(a) => a,
            ForceFieldKind::VelocityTarget { velocity, rate } => (velocity - vel) * rate,
            ForceFieldKind::PointGravity {
                center,
                strength,
                softening,
            } => {
                let d = center - pos;
                let r2 = d.length_squared() + softening * softening;
                let inv_r = 1.0 / r2.sqrt();
                d * (strength * inv_r * inv_r * inv_r)
            }
            ForceFieldKind::Vortex {
                center,
                axis,
                strength,
            } => {
                let d = pos - center;
                let inv_len = 1.0 / axis.length().max(1.0e-9);
                (axis * inv_len).cross(d) * strength
            }
        }
    }

    /// Sum every field into `out` (`out.len()` must be the particle count).
    ///
    /// `positions` and `velocities` are the canonical SoA arrays. Fields are
    /// summed in registration order, so the result is a pure function of the set.
    pub fn accumulate(&self, positions: &[Vector], velocities: &[Vector], out: &mut [Vector]) {
        debug_assert_eq!(positions.len(), out.len());
        out.fill(Vector::ZERO);
        for field in &self.fields {
            for (i, slot) in out.iter_mut().enumerate() {
                if !Self::mask_allows(field.mask, i) {
                    continue;
                }
                *slot += Self::accel_at(
                    &field.kind,
                    positions.get(i).copied().unwrap_or(Vector::ZERO),
                    velocities.get(i).copied().unwrap_or(Vector::ZERO),
                );
            }
        }
    }

    /// Evaluate the fields into the internal scratch buffer and return it.
    pub fn evaluate(&mut self, positions: &[Vector], velocities: &[Vector]) -> &[Vector] {
        self.scratch.clear();
        self.scratch.resize(positions.len(), Vector::ZERO);
        // `accumulate` needs `&mut self` only for the scratch buffer; the loop
        // above must not alias it, so split the borrow manually.
        let fields = &self.fields;
        for (i, slot) in self.scratch.iter_mut().enumerate() {
            let pos = positions.get(i).copied().unwrap_or(Vector::ZERO);
            let vel = velocities.get(i).copied().unwrap_or(Vector::ZERO);
            let mut accel = Vector::ZERO;
            for field in fields {
                if Self::mask_allows(field.mask, i) {
                    accel += Self::accel_at(&field.kind, pos, vel);
                }
            }
            *slot = accel;
        }
        &self.scratch
    }

    /// Whether `mask` lets particle `i` through.
    #[inline]
    fn mask_allows(mask: Option<u32>, i: usize) -> bool {
        match mask {
            None => true,
            // The mask is a single 32-bit word in the public API: particles
            // outside the first word are unmasked, so a partial mask never
            // silently disables a field for a large cloud.
            Some(mask) => {
                if i >= 32 {
                    true
                } else {
                    mask & (1 << i) != 0
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn persistent_field_survives_end_of_frame() {
        let mut set = ForceFieldSet::new();
        set.add_uniform(Vector::new(0.0, -9.8, 0.0));
        set.add_impulse(Vector::new(100.0, 0.0, 0.0));
        assert_eq!(set.len(), 2);
        assert_eq!(set.transient_len(), 1);
        set.end_frame();
        assert_eq!(set.len(), 1);
        assert_eq!(
            set.fields()[0].kind,
            ForceFieldKind::Uniform(Vector::new(0.0, -9.8, 0.0))
        );
    }

    #[test]
    fn wind_drives_velocity_towards_target() {
        let kind = ForceFieldKind::VelocityTarget {
            velocity: Vector::new(1.0, 0.0, 0.0),
            rate: 2.0,
        };
        let a = ForceFieldSet::accel_at(&kind, Vector::ZERO, Vector::ZERO);
        assert_eq!(a, Vector::new(2.0, 0.0, 0.0));
        let b = ForceFieldSet::accel_at(&kind, Vector::ZERO, Vector::new(1.0, 0.0, 0.0));
        assert_eq!(b, Vector::ZERO);
    }

    #[test]
    fn point_gravity_matches_newtonian_falloff() {
        let kind = ForceFieldKind::PointGravity {
            center: Vector::ZERO,
            strength: 10.0,
            softening: 0.0,
        };
        let a = ForceFieldSet::accel_at(&kind, Vector::new(2.0, 0.0, 0.0), Vector::ZERO);
        assert!((a.x + 10.0 / 4.0).abs() < 1e-6);
        assert_eq!(a.y, 0.0);
    }

    #[test]
    fn fields_sum_in_registration_order() {
        let mut set = ForceFieldSet::new();
        set.add_uniform(Vector::new(1.0, 0.0, 0.0));
        set.add_uniform(Vector::new(0.0, 2.0, 0.0));
        let positions = [Vector::ZERO; 3];
        let velocities = [Vector::ZERO; 3];
        let accel = set.evaluate(&positions, &velocities);
        assert_eq!(accel[0], Vector::new(1.0, 2.0, 0.0));
    }
}
