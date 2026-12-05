//! 力抵消 (force cancellation): the mechanism that lets contact resistance *consume*
//! a stored force gradually instead of leaving it wound up.
//!
//! # The problem it solves
//!
//! The persistent force registry ([`crate::dynamics::force_containers`]) keeps a
//! thrust (or wind, or a magnetic pull) alive across steps: that is exactly what
//! "persistent" means, and it is why gravity and steady thrust no longer need the
//! `add_force`-then-`reset_forces` ritual. But a body can be *pushed against
//! something*: a thruster pressed onto a wall, a conveyor pushing a crate that
//! friction holds. The solver cancels that force every step with contact impulses,
//! while the registry keeps re-applying it. Nothing moves, the stored force keeps
//! its full magnitude, and the moment the obstruction disappears the body jumps
//! with all the force that had been "saved up".
//!
//! Cancellation closes that loop:
//!
//! * the contact solver's emergent reaction and friction are bridged into the body's
//!   observation containers (`ForceKind::ContactReaction` / `Friction`), so the step
//!   *knows* which direction the world is resisting in and how hard;
//! * for every stored force whose kind is **cancellable** (see [`CancelKinds`]) the
//!   pass removes a slice — `rate × absorbed × dt` per step — until only the
//!   configured [`ForceCancelConfig::residual`] fraction is left.
//!
//! Which forces are cancellable is a policy, not a law: gravity never is (it is not
//! in any [`CancelKinds`] preset), thrust/wind/magnetic/user forces are. That is the
//! "哪些力可以慢慢抵消" half of the question; the other half — "比如前进的力和摩擦力"
//! — is the shape of the rule: a force only fades while the body is **blocked** along
//! it ([`ForceCancelConfig::blocked_speed`]) *and* in contact with something. A body
//! that is actually advancing through the resistance is doing work, so its thrust is
//! left alone, and a body in free space keeps its thrust however slow it is.
//!
//! What is "absorbed" comes from two signals, because the solver's readouts only
//! cover one of them:
//!
//! | Situation | Signal | Budget |
//! | --- | --- | --- |
//! | thruster pressed onto a wall | the recorded reaction points straight back at the force | the opposed part (`≤` the entry) |
//! | crate held still by static friction | no tangential impulse is journaled, but the crate does not move either | the whole entry |
//!
//! See [`cancel_body`] for the details and why the fallback cannot eat a hovering
//! thruster.
//!
//! # Determinism
//!
//! The pass is a per-body function: one body's entries are only read and written by
//! the worker that popped that body. The per-body values it returns (the resistance
//! it saw, the force it cancelled) are merged in dense body order, so the aggregate
//! statistics are identical for any worker count, and the entry magnitudes are
//! bit-identical to a serial walk.

use crate::alloc_prelude::*;
use crate::dynamics::force_containers::{ForceKind, KindContainer};
use crate::dynamics::{RigidBody, RigidBodyHandle, RigidBodySet};
use crate::math::{Real, Vector};

/// Which force kinds may be *gradually cancelled* by contact resistance.
///
/// A bitmask rather than a per-entry flag: cancellation is a property of the kind
/// (a thruster can be cancelled, gravity cannot), and the caller decides once for the
/// whole world. `Gravity`, `Friction`, `ContactReaction` and `Event` are never
/// cancellable — friction and reaction *are* the resistance, gravity is not
/// something a contact can absorb, and an event force is a one-shot impulse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CancelKinds(u32);

impl CancelKinds {
    /// Nothing is cancellable (the stage does nothing even when enabled).
    pub const NONE: Self = Self(0);
    /// Steady / pulsed thrust ([`ForceKind::Thrust`]).
    pub const THRUST: Self = Self(1 << 0);
    /// Aerodynamic / fluid wind ([`ForceKind::Wind`]).
    pub const WIND: Self = Self(1 << 1);
    /// Magnetic / electromagnetic pull ([`ForceKind::Magnetic`]).
    pub const MAGNETIC: Self = Self(1 << 2);
    /// Legacy user forces ([`ForceKind::User`]).
    pub const USER: Self = Self(1 << 3);
    /// User-defined kinds ([`ForceKind::Custom`]).
    pub const CUSTOM: Self = Self(1 << 4);
    /// Every kind a contact is allowed to absorb: thrust, wind, magnetic, user and
    /// custom. This is the default.
    pub const ALL_APPLIED: Self = Self(0b1_1111);

    /// Union of two masks.
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Whether `kind` is cancellable under this mask.
    pub fn contains(self, kind: ForceKind) -> bool {
        let bit = match kind {
            ForceKind::Thrust => Self::THRUST,
            ForceKind::Wind => Self::WIND,
            ForceKind::Magnetic => Self::MAGNETIC,
            ForceKind::User => Self::USER,
            ForceKind::Custom(_) => Self::CUSTOM,
            // Never cancellable, whatever the mask says.
            ForceKind::Gravity
            | ForceKind::Friction
            | ForceKind::ContactReaction
            | ForceKind::Event => return false,
        };
        self.0 & bit.0 != 0
    }

    /// The cancellable kinds, in the fixed order of [`ForceKind`] used by the pass.
    fn kinds(self) -> impl Iterator<Item = ForceKind> {
        [
            ForceKind::Gravity,
            ForceKind::Thrust,
            ForceKind::Magnetic,
            ForceKind::Wind,
            ForceKind::Friction,
            ForceKind::ContactReaction,
            ForceKind::Event,
            ForceKind::User,
        ]
        .into_iter()
        .filter(move |kind| self.contains(*kind))
    }
}

impl Default for CancelKinds {
    fn default() -> Self {
        Self::ALL_APPLIED
    }
}

/// How fast a cancellable force is absorbed by the resistance it meets.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum ForceCancelMode {
    /// Cancellation is off: the registry behaves exactly as before.
    #[default]
    Off,
    /// **慢慢抵消** (the default once enabled): every step removes
    /// `rate_per_s × opposed × dt` from the stored force, so a force that is fully
    /// resisted fades over `1 / rate_per_s` seconds instead of popping.
    Gradual {
        /// Fraction of the opposed force absorbed per second. `1.0` fades a fully
        /// resisted force in about a second; `0.1` in about ten.
        rate_per_s: Real,
    },
    /// The opposed part is removed in a single step (useful for tests and for
    /// servo-like forces that must never wind up).
    Instant,
}

/// Configuration of the cancellation pass.
#[derive(Clone, Copy, Debug)]
pub struct ForceCancelConfig {
    /// Whether cancellation runs, and how fast ([`ForceCancelMode`]). Default:
    /// [`ForceCancelMode::Off`], i.e. the registry is untouched.
    pub mode: ForceCancelMode,
    /// Which kinds may be cancelled. Default: [`CancelKinds::ALL_APPLIED`].
    pub kinds: CancelKinds,
    /// Resistances weaker than this (`N`) are ignored, so a resting contact's
    /// numerical noise cannot nibble at a thrust.
    pub min_resistance: Real,
    /// A body whose speed *along the force* stays below this (`m/s`) counts as
    /// blocked, and its force becomes cancellable. Above it the force is moving the
    /// body, so it is doing work and is left alone.
    pub blocked_speed: Real,
    /// Fraction of each entry that is never cancelled, in `[0, 1)`. Keeps a floor
    /// under the force so a cancelled thruster still simmers instead of dying.
    pub residual: Real,
    /// Hard cap on how much force (`N`) one body may lose per step.
    pub max_cancel_per_step: Real,
}

impl Default for ForceCancelConfig {
    fn default() -> Self {
        Self {
            mode: ForceCancelMode::Off,
            kinds: CancelKinds::ALL_APPLIED,
            min_resistance: 1.0e-3,
            blocked_speed: 0.05,
            residual: 0.0,
            max_cancel_per_step: Real::MAX,
        }
    }
}

impl ForceCancelConfig {
    /// The recommended opt-in: gradual cancellation at `rate_per_s`, applied to
    /// thrust/wind/magnetic/user forces.
    pub fn gradual(rate_per_s: Real) -> Self {
        Self {
            mode: ForceCancelMode::Gradual { rate_per_s },
            ..Self::default()
        }
    }

    /// Cancellation in one step, for tests and servo-like forces.
    pub fn instant() -> Self {
        Self {
            mode: ForceCancelMode::Instant,
            ..Self::default()
        }
    }

    /// Whether the pass does anything at all.
    pub fn enabled(&self) -> bool {
        !matches!(self.mode, ForceCancelMode::Off) && self.kinds != CancelKinds::NONE
    }

    /// The residual fraction, clamped into `[0, 1)`.
    pub fn residual(&self) -> Real {
        if self.residual.is_finite() {
            self.residual.clamp(0.0, 0.999)
        } else {
            0.0
        }
    }
}

/// What the cancellation pass did, for one body or for the whole step.
#[derive(Clone, Copy, Debug, Default)]
pub struct ForceCancelValues {
    /// Resistance the contacts exerted on this body (`Σ(friction + reaction)`, in
    /// the contacts' sign).
    pub resistance: Vector,
    /// Force absorbed by that resistance this step (a magnitude, always `>= 0`
    /// along the cancelled direction).
    pub cancelled: Vector,
    /// How many stored entries were touched.
    pub entries: usize,
}

impl ForceCancelValues {
    /// Fold another body's values in.
    pub fn merge(&mut self, other: &Self) {
        self.resistance += other.resistance;
        self.cancelled += other.cancelled;
        self.entries += other.entries;
    }
}

/// What one run of the cancellation pass did.
#[derive(Clone, Copy, Debug, Default)]
pub struct ForceCancelStats {
    /// Bodies whose stored forces were examined.
    pub bodies: usize,
    /// Bodies that had something cancelled.
    pub cancelled_bodies: usize,
    /// Stored entries that lost magnitude.
    pub entries: usize,
    /// Sum of the resistance the contacts exerted on those bodies.
    pub resistance: Vector,
    /// Sum of the force absorbed by that resistance.
    pub cancelled: Vector,
}

/// Sums the observation-only force containers of a body into the **resistance** the
/// contacts exerted on it: the force the contacts pushed the body with this step.
///
/// Its sign is the contact's, so a wall blocking a body pushed towards `+x` reads
/// `(-F, 0, 0)`. [`cancel_body`] therefore measures what that resistance opposes as
/// `resistance · -dir`.
fn contact_resistance(rb: &RigidBody) -> Vector {
    let mut resistance = Vector::ZERO;
    for kind in [ForceKind::ContactReaction, ForceKind::Friction] {
        if let Some(container) = rb.force_container(kind) {
            resistance += container_force(container);
        }
    }
    resistance
}

/// Cancels what the resistance opposes on one body, and returns the values.
///
/// This is the whole mechanism. Two signals decide how much a stored force loses:
///
/// * **recorded opposition** — the part of the contact force that points straight
///   against the stored force (`resistance · -dir`, clamped to the entry). A thruster
///   pressed onto a wall measures its whole magnitude here;
/// * **stalled with contacts** — the body has contacts, yet its speed *along* the
///   force stays below [`ForceCancelConfig::blocked_speed`]. Something is holding the
///   force off, and since the body is not accelerating the whole force is being
///   absorbed, so the entry's magnitude is the budget. This covers the case the
///   bridge cannot journal: friction that holds a crate still by *reducing* the
///   relative tangential velocity — the solver reports no tangential impulse to read
///   (a resting contact's friction is not a stored impulse), but the crate plainly
///   does not move.
///
/// Both signals require a contact (`resistance.length() >= min_resistance`), so a
/// body in free space never loses a force: a hovering thruster is not "absorbed" by
/// anything, and its upward force is not contact resistance even though the body is
/// not moving.
fn cancel_body(rb: &mut RigidBody, config: &ForceCancelConfig, dt: Real) -> ForceCancelValues {
    let mut values = ForceCancelValues::default();
    if !rb.is_dynamic() || !rb.is_enabled() {
        return values;
    }
    let resistance = contact_resistance(rb);
    let resistance_len = resistance.length();
    values.resistance = resistance;
    if !resistance_len.is_finite() || resistance_len < config.min_resistance {
        // No contact: nothing can absorb a force here.
        return values;
    }

    let linvel = rb.vels.linvel;
    let residual = config.residual();
    let residual_scale = 1.0 - residual;
    let dt = dt.max(0.0);

    for kind in config.kinds.kinds() {
        let container = rb.force_container_mut_with(
            kind,
            crate::dynamics::force_containers::Persistence::Persistent,
        );
        // The container is created on first use, so the loop below sees every entry
        // of this kind.
        let entries = container.entries_mut();
        for entry in entries.iter_mut() {
            let magnitude = entry.force.length();
            if magnitude <= 0.0 || !magnitude.is_finite() {
                continue;
            }
            let dir = entry.force / magnitude;
            // Is the force actually moving the body? If so it is doing work and the
            // resistance is not absorbing it.
            if linvel.dot(dir).abs() > config.blocked_speed {
                continue;
            }
            // How much of the resistance points against this force. Zero means the
            // contacts absorb it tangentially (static friction), which the bridge
            // cannot journal — hence the fallback to the entry's own magnitude.
            let opposed = resistance.dot(-dir);
            let absorbed = if opposed > 0.0 {
                opposed.min(magnitude)
            } else {
                magnitude
            };
            let mut budget = match config.mode {
                ForceCancelMode::Off => return ForceCancelValues::default(),
                ForceCancelMode::Instant => absorbed,
                ForceCancelMode::Gradual { rate_per_s } => absorbed * rate_per_s.max(0.0) * dt,
            };
            // Never eat into the residual floor, nor more than the entry holds.
            budget = budget.min(magnitude * residual_scale);
            budget = budget.min(config.max_cancel_per_step.max(0.0));
            if !budget.is_finite() || budget <= 0.0 {
                continue;
            }
            let scale = (magnitude - budget) / magnitude;
            entry.force *= scale;
            entry.torque *= scale;
            values.cancelled += dir * budget;
            values.entries += 1;
        }
    }

    values
}

/// Runs the cancellation pass over `handles` (the active bodies, in dense order).
///
/// Returns the aggregated [`ForceCancelStats`] of the step. The per-body values are
/// merged in dense order, so the statistics are deterministic.
pub fn cancel_forces(
    engine: &mut super::WorkEngine,
    handles: &[RigidBodyHandle],
    bodies: &mut RigidBodySet,
    config: &ForceCancelConfig,
    dt: Real,
    chunk: usize,
) -> ForceCancelStats {
    let mut stats = ForceCancelStats::default();
    if !config.enabled() || handles.is_empty() {
        return stats;
    }

    let mut per_body: Vec<ForceCancelValues> = Vec::new();
    per_body.resize(handles.len(), ForceCancelValues::default());

    {
        let bodies_ptr = core::sync::atomic::AtomicPtr::new(bodies as *mut RigidBodySet);
        let out_ptr = core::sync::atomic::AtomicPtr::new(per_body.as_mut_ptr());
        let config = *config;
        engine.run(handles.len(), chunk, |_, first, count| {
            // SAFETY: each dense index is claimed exactly once, so each `per_body`
            //         slot and each body is written by exactly one worker. The world
            //         and output pointers are loaded once per batch, not once per body.
            unsafe {
                let bodies = &mut *bodies_ptr.load(core::sync::atomic::Ordering::Relaxed);
                let out = out_ptr.load(core::sync::atomic::Ordering::Relaxed);
                for dense in first..first + count {
                    let rb = bodies.index_mut_internal(handles[dense]);
                    *out.add(dense) = cancel_body(rb, &config, dt);
                }
            }
        });
    }

    // 给值: fold the per-body values in dense order.
    stats.bodies = handles.len();
    for values in &per_body {
        if values.entries == 0 {
            continue;
        }
        stats.cancelled_bodies += 1;
        stats.entries += values.entries;
        stats.resistance += values.resistance;
        stats.cancelled += values.cancelled;
    }
    stats
}

/// Sums the stored force of one container (helper for tests and diagnostics).
pub fn container_force(container: &KindContainer) -> Vector {
    let mut sum = Vector::ZERO;
    for entry in container.entries_slice() {
        sum += entry.force;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dynamics::force_containers::{ForceEntry, Persistence};
    use crate::dynamics::{RigidBodyBuilder, RigidBodyType};

    fn body_with_thrust(thrust: Vector) -> RigidBody {
        let mut rb = RigidBodyBuilder::dynamic().build();
        rb.add_thrust(
            1,
            thrust,
            Default::default(),
            None,
            Persistence::Persistent,
            false,
        );
        rb
    }

    fn with_resistance(rb: &mut RigidBody, resistance: Vector) {
        let container =
            rb.force_container_mut_with(ForceKind::ContactReaction, Persistence::Transient);
        container.push(ForceEntry {
            id: 1,
            force: resistance,
            torque: Default::default(),
            point: None,
        });
    }

    fn thrust_of(rb: &RigidBody) -> Vector {
        rb.force_container(ForceKind::Thrust)
            .map(container_force)
            .unwrap_or(Vector::ZERO)
    }

    #[test]
    fn off_by_default() {
        let mut rb = body_with_thrust(Vector::new(10.0, 0.0, 0.0));
        with_resistance(&mut rb, Vector::new(-10.0, 0.0, 0.0));
        let values = cancel_body(&mut rb, &ForceCancelConfig::default(), 1.0 / 60.0);
        assert_eq!(values.entries, 0);
        assert_eq!(thrust_of(&rb), Vector::new(10.0, 0.0, 0.0));
    }

    #[test]
    fn gradual_cancellation_bleeds_a_blocked_thrust() {
        let mut rb = body_with_thrust(Vector::new(10.0, 0.0, 0.0));
        with_resistance(&mut rb, Vector::new(-10.0, 0.0, 0.0));
        // 1/s: about 1/60 of the force per step at 60 Hz.
        let config = ForceCancelConfig::gradual(1.0);
        let before = thrust_of(&rb).x;
        let values = cancel_body(&mut rb, &config, 1.0 / 60.0);
        assert_eq!(values.entries, 1);
        let after = thrust_of(&rb).x;
        assert!(after < before, "{after} should be below {before}");
        assert!(
            after > before * 0.9,
            "cancellation must be *gradual*, got {after}"
        );
        assert!((values.cancelled.x - (before - after)).abs() < 1.0e-5);
    }

    #[test]
    fn a_moving_body_keeps_its_thrust() {
        let mut rb = body_with_thrust(Vector::new(10.0, 0.0, 0.0));
        rb.vels.linvel = Vector::new(1.0, 0.0, 0.0);
        with_resistance(&mut rb, Vector::new(-10.0, 0.0, 0.0));
        let values = cancel_body(&mut rb, &ForceCancelConfig::gradual(1.0), 1.0 / 60.0);
        assert_eq!(
            values.entries, 0,
            "a force that moves the body is doing work"
        );
        assert_eq!(thrust_of(&rb), Vector::new(10.0, 0.0, 0.0));
    }

    #[test]
    fn friction_absorbs_a_force_the_bridge_cannot_journal() {
        // A resting contact's static friction is not a stored impulse, so the bridge
        // reports only the normal reaction. The crate still doesn't move, which is
        // the evidence the mechanism falls back to.
        let mut rb = body_with_thrust(Vector::new(10.0, 0.0, 0.0));
        // Support only: nothing opposes the thrust by direction.
        with_resistance(&mut rb, Vector::new(0.0, 490.0, 0.0));
        let values = cancel_body(&mut rb, &ForceCancelConfig::instant(), 1.0 / 60.0);
        assert_eq!(values.entries, 1);
        assert_eq!(
            thrust_of(&rb),
            Vector::ZERO,
            "a stalled force with contacts in reach is fully absorbed"
        );
    }

    #[test]
    fn a_body_without_contacts_never_loses_a_force() {
        // Gravity is not a contact: a hovering thruster must not be eaten.
        let mut rb = body_with_thrust(Vector::new(0.0, 9.81, 0.0));
        let values = cancel_body(&mut rb, &ForceCancelConfig::instant(), 1.0 / 60.0);
        assert_eq!(values.entries, 0);
        assert_eq!(thrust_of(&rb), Vector::new(0.0, 9.81, 0.0));
    }

    #[test]
    fn gravity_is_never_cancellable() {
        let mut rb = RigidBodyBuilder::dynamic().build();
        let container = rb.force_container_mut_with(ForceKind::Gravity, Persistence::Persistent);
        container.push(ForceEntry {
            id: 1,
            force: Vector::new(-9.81, 0.0, 0.0),
            torque: Default::default(),
            point: None,
        });
        with_resistance(&mut rb, Vector::new(9.81, 0.0, 0.0));
        let values = cancel_body(
            &mut rb,
            &ForceCancelConfig {
                kinds: CancelKinds::ALL_APPLIED,
                ..ForceCancelConfig::instant()
            },
            1.0 / 60.0,
        );
        assert_eq!(values.entries, 0, "a contact cannot absorb gravity");
    }

    #[test]
    fn residual_floor_survives() {
        let mut rb = body_with_thrust(Vector::new(10.0, 0.0, 0.0));
        with_resistance(&mut rb, Vector::new(-10.0, 0.0, 0.0));
        let config = ForceCancelConfig {
            residual: 0.25,
            ..ForceCancelConfig::instant()
        };
        cancel_body(&mut rb, &config, 1.0 / 60.0);
        let left = thrust_of(&rb).x;
        assert!((left - 2.5).abs() < 1.0e-4, "25% must survive, got {left}");
    }

    #[test]
    fn instant_mode_removes_the_whole_opposed_part() {
        let mut rb = body_with_thrust(Vector::new(10.0, 0.0, 0.0));
        // Only half the thrust is resisted.
        with_resistance(&mut rb, Vector::new(-4.0, 0.0, 0.0));
        let values = cancel_body(&mut rb, &ForceCancelConfig::instant(), 1.0 / 60.0);
        assert_eq!(values.entries, 1);
        let left = thrust_of(&rb).x;
        assert!((left - 6.0).abs() < 1.0e-4, "expected 6, got {left}");
    }

    #[test]
    fn the_per_step_cap_is_respected() {
        let mut rb = body_with_thrust(Vector::new(10.0, 0.0, 0.0));
        with_resistance(&mut rb, Vector::new(-10.0, 0.0, 0.0));
        let config = ForceCancelConfig {
            max_cancel_per_step: 1.5,
            ..ForceCancelConfig::instant()
        };
        cancel_body(&mut rb, &config, 1.0 / 60.0);
        let left = thrust_of(&rb).x;
        assert!((left - 8.5).abs() < 1.0e-4, "expected 8.5, got {left}");
    }

    #[test]
    fn kinematic_bodies_are_left_alone() {
        let mut rb = RigidBodyBuilder::kinematic_position_based().build();
        assert_eq!(rb.body_type(), RigidBodyType::KinematicPositionBased);
        let values = cancel_body(&mut rb, &ForceCancelConfig::instant(), 1.0 / 60.0);
        assert_eq!(values.entries, 0);
    }
}
