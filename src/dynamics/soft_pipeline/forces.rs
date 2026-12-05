//! 持久力 (persistent forces) for soft-body particles, and their 力抵消.
//!
//! A [`SoftBody`](crate::dynamics::SoftBody) carries one `force` vector per particle,
//! reset by [`SoftBody::reset_forces`](crate::dynamics::SoftBody::reset_forces). That
//! is the flat ritual [`RigidBody`](crate::dynamics::RigidBody) moved away from with
//! its force registry: a thruster you have to re-`add` every step, and no way to tell
//! a gravity-like field from an event impulse. This module is the same registry at
//! *particle* granularity — same [`ForceKind`] classification, same
//! [`Persistence`], same fixed kind order, and the same
//! [`ForceCancelConfig`](crate::dynamics::rigid_pipeline::ForceCancelConfig) policy
//! driving the cancellation:
//!
//! | kind | cancellable |
//! | --- | --- |
//! | `Gravity`, `Friction`, `ContactReaction`, `Event` | never |
//! | `Thrust`, `Wind`, `Magnetic`, `User`, `Custom` | yes |
//!
//! An entry applies its force to a **range of the body's particles**, so one entry
//! can drive a whole body (`0..num_particles`) or a single vertex.
//!
//! # 力抵消 for particles
//!
//! The rigid-body policy cancels a force while the body is *blocked* along it and a
//! contact reaction holds it. A particle has no contact reaction readout, but it has
//! something better: the **elastic load** of its edges ([`super::strain`]), which is
//! the direction the material pulls it in. A particle whose displacement along the
//! force is below `blocked_speed` while its edges pull the other way (or while its
//! body is resting on a contact, `contact_load > 0`) is being *held*, not pushed: the
//! part of the force that the material absorbs is cancelled at
//! `rate · budget · dt` per step, floored at `residual` and capped by
//! `max_cancel_per_step` — exactly the rigid policy, with "the fraction of the
//! entry's particles that are held" as the budget instead of a contact reaction.
//!
//! Nothing here runs unless the pipeline is configured with an enabled
//! [`ForceCancelConfig`]: [`ForceCancelConfig::default`] is `Off`.

use crate::alloc_prelude::*;
use crate::dynamics::SoftBodyHandle;
use crate::dynamics::force_containers::{ForceKind, Persistence};
use crate::dynamics::particle_pipeline::soa::SoaVec;
use crate::dynamics::rigid_pipeline::{ForceCancelConfig, ForceCancelMode, ForceCancelStats};
use crate::math::{Real, Vector};
use alloc::collections::BTreeMap;

/// One persistent force applied to a range of a soft body's particles.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ParticleForceEntry {
    /// Id returned by [`SoftForceRegistry::add`], for [`SoftForceRegistry::remove`].
    pub id: u64,
    /// First particle of the range (in the body's own indexing).
    pub first: u32,
    /// Number of particles the force applies to.
    pub count: u32,
    /// The force applied to each of them, every step until removed.
    pub force: Vector,
    /// Whether the entry survives the next [`SoftForceRegistry::drain_transient`].
    pub persistence: Persistence,
}

impl ParticleForceEntry {
    /// The particles of the range, clamped to `particles`.
    #[inline]
    fn indices(&self, particles: usize) -> core::ops::Range<usize> {
        let first = (self.first as usize).min(particles);
        let last = first.saturating_add(self.count as usize).min(particles);
        first..last
    }
}

/// The persistent forces of one soft body: one bucket per [`ForceKind`], in kind
/// order, entries in insertion order.
#[derive(Clone, Debug, Default)]
pub struct SoftForceRegistry {
    kinds: BTreeMap<ForceKind, Vec<ParticleForceEntry>>,
    next_id: u64,
}

impl SoftForceRegistry {
    /// An empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds `force` to `first..first + count` of the body's particles and returns the
    /// entry's id. Additive with the body's own `force` vector: the pipeline applies
    /// the registry on top of it for the step and takes it back out afterwards.
    pub fn add(
        &mut self,
        kind: ForceKind,
        persistence: Persistence,
        first: u32,
        count: u32,
        force: Vector,
    ) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.kinds
            .entry(kind)
            .or_default()
            .push(ParticleForceEntry {
                id,
                first,
                count,
                force,
                persistence,
            });
        id
    }

    /// Adds a force to every particle of a body with `particles` particles.
    pub fn add_body(
        &mut self,
        kind: ForceKind,
        persistence: Persistence,
        particles: usize,
        force: Vector,
    ) -> u64 {
        self.add(kind, persistence, 0, particles as u32, force)
    }

    /// Removes an entry, returning whether it was there.
    pub fn remove(&mut self, kind: ForceKind, id: u64) -> bool {
        let Some(entries) = self.kinds.get_mut(&kind) else {
            return false;
        };
        let before = entries.len();
        entries.retain(|entry| entry.id != id);
        before != entries.len()
    }

    /// Drops every entry of `kind`.
    pub fn clear_kind(&mut self, kind: ForceKind) {
        self.kinds.remove(&kind);
    }

    /// Drops every entry.
    pub fn clear(&mut self) {
        self.kinds.clear();
    }

    /// Drops every transient entry (the ones an event pushed for this step only).
    pub fn drain_transient(&mut self) -> usize {
        let mut drained = 0;
        for entries in self.kinds.values_mut() {
            let before = entries.len();
            entries.retain(|entry| entry.persistence == Persistence::Persistent);
            drained += before - entries.len();
        }
        drained
    }

    /// The kinds with at least one entry, in `ForceKind` order.
    pub fn kinds(&self) -> impl Iterator<Item = ForceKind> + '_ {
        self.kinds.keys().copied()
    }

    /// The entries of `kind`, in insertion order.
    pub fn entries(&self, kind: ForceKind) -> &[ParticleForceEntry] {
        self.kinds.get(&kind).map(|e| &e[..]).unwrap_or(&[])
    }

    /// Number of entries over every kind.
    pub fn len(&self) -> usize {
        self.kinds.values().map(|e| e.len()).sum()
    }

    /// `true` when the registry holds nothing.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The sum of every entry's force (the total the registry pushes with).
    pub fn total_force(&self) -> Vector {
        let mut total = Vector::ZERO;
        for entries in self.kinds.values() {
            for entry in entries {
                total += entry.force * entry.count as Real;
            }
        }
        total
    }

    /// Accumulates the entries into a per-particle SoA force view: entry `kind` order,
    /// then insertion order, then ascending particle index — a fixed summation order,
    /// so the result does not depend on any hashing.
    pub fn accumulate(&self, particles: usize, target: &mut SoaVec, first: usize) {
        for entries in self.kinds.values() {
            for entry in entries {
                let range = entry.indices(particles);
                for p in range {
                    let flat = first + p;
                    debug_assert!(flat < target.len());
                    target.set(flat, target.get(flat) + entry.force);
                }
            }
        }
    }

    /// Applies the 力抵消 policy to the entries, returning what it did.
    ///
    /// `context` carries what a decision needs: the particle velocities (is the
    /// particle moving along the force?), the elastic load (what is holding it?),
    /// whether the body rests on a contact, and the step length.
    pub fn cancel(
        &mut self,
        config: &ForceCancelConfig,
        context: &CancelContext<'_>,
    ) -> ForceCancelStats {
        let mut stats = ForceCancelStats {
            bodies: 0,
            cancelled_bodies: 0,
            entries: 0,
            resistance: Vector::ZERO,
            cancelled: Vector::ZERO,
        };
        if !config.enabled() {
            return stats;
        }
        stats.bodies = 1;
        for (kind, entries) in self.kinds.iter_mut() {
            if !config.kinds.contains(*kind) {
                continue;
            }
            for entry in entries.iter_mut() {
                let magnitude = entry.force.length();
                if magnitude <= 0.0 || magnitude < config.min_resistance {
                    continue;
                }
                stats.entries += 1;
                let dir = entry.force / magnitude;
                let range = entry.indices(context.particles);
                let count = range.len();
                if count == 0 {
                    continue;
                }
                // How much of the range is held: not moving along the force, and the
                // material pulling against it (or the body resting on a contact).
                let mut held = 0usize;
                for p in range {
                    let flat = context.first + p;
                    let velocity = context.velocity(flat);
                    if velocity.dot(dir).abs() > config.blocked_speed {
                        continue;
                    }
                    let material = -context.load(flat).dot(dir);
                    if material <= 0.0 && !context.has_contact {
                        continue;
                    }
                    held += 1;
                }
                if held == 0 {
                    continue;
                }
                let fraction = held as Real / count as Real;
                let budget = magnitude * fraction;
                let removed = match config.mode {
                    ForceCancelMode::Off => 0.0,
                    ForceCancelMode::Instant => budget,
                    ForceCancelMode::Gradual { rate_per_s } => budget * rate_per_s * context.dt,
                };
                // The same clamps as the rigid policy: never below the residual floor,
                // never more than the per-step cap.
                let removed = removed
                    .min(magnitude * (1.0 - config.residual()))
                    .min(config.max_cancel_per_step)
                    .max(0.0);
                if removed <= 0.0 {
                    continue;
                }
                let scale = ((magnitude - removed) / magnitude).clamp(0.0, 1.0);
                entry.force *= scale;
                stats.cancelled_bodies = 1;
                // The part of the persistent force the material is holding off (N).
                stats.resistance += dir * budget;
                stats.cancelled += dir * removed;
            }
        }
        stats
    }
}

/// What a cancellation decision reads.
pub struct CancelContext<'a> {
    /// Velocities of the flat particle space.
    pub velocity: &'a SoaVec,
    /// Elastic load of the flat particle space (see [`super::strain::elastic_load`]).
    pub load: &'a SoaVec,
    /// Flat index of the body's first particle.
    pub first: usize,
    /// Number of the body's particles.
    pub particles: usize,
    /// Whether the body rested on a contact last step (`SoftBody::contact_load`).
    pub has_contact: bool,
    /// The step length.
    pub dt: Real,
}

impl CancelContext<'_> {
    #[inline]
    fn velocity(&self, flat: usize) -> Vector {
        self.velocity.get(flat)
    }

    #[inline]
    fn load(&self, flat: usize) -> Vector {
        self.load.get(flat)
    }
}

/// Every soft body's registry, keyed by handle, in insertion order (deterministic:
/// no hashing, and the passes visit the bodies in the order they were first given a
/// force).
#[derive(Clone, Debug, Default)]
pub struct SoftForces {
    bodies: Vec<(SoftBodyHandle, SoftForceRegistry)>,
}

impl SoftForces {
    /// Empty set of registries.
    pub fn new() -> Self {
        Self::default()
    }

    /// The registry of `handle`, if it has one.
    pub fn get(&self, handle: SoftBodyHandle) -> Option<&SoftForceRegistry> {
        self.bodies
            .iter()
            .find(|(h, _)| *h == handle)
            .map(|(_, r)| r)
    }

    /// The registry of `handle`, if it has one.
    pub fn get_mut(&mut self, handle: SoftBodyHandle) -> Option<&mut SoftForceRegistry> {
        self.bodies
            .iter_mut()
            .find(|(h, _)| *h == handle)
            .map(|(_, r)| r)
    }

    /// The registry of `handle`, created empty if needed.
    pub fn entry(&mut self, handle: SoftBodyHandle) -> &mut SoftForceRegistry {
        let index = match self.bodies.iter().position(|(h, _)| *h == handle) {
            Some(index) => index,
            None => {
                self.bodies.push((handle, SoftForceRegistry::new()));
                self.bodies.len() - 1
            }
        };
        &mut self.bodies[index].1
    }

    /// Forgets `handle`'s registry (the body was removed).
    pub fn remove(&mut self, handle: SoftBodyHandle) -> bool {
        let before = self.bodies.len();
        self.bodies.retain(|(h, _)| *h != handle);
        before != self.bodies.len()
    }

    /// Drops the registries of bodies that are no longer in `set`.
    pub fn retain_live(&mut self, set: &crate::dynamics::SoftBodySet) {
        self.bodies.retain(|(h, _)| set.get(*h).is_some());
    }

    /// The bodies with a registry, in insertion order.
    pub fn bodies(&self) -> impl Iterator<Item = (SoftBodyHandle, &SoftForceRegistry)> + '_ {
        self.bodies.iter().map(|(h, r)| (*h, r))
    }

    /// The registries, mutable, in insertion order.
    pub fn bodies_mut(
        &mut self,
    ) -> impl Iterator<Item = (SoftBodyHandle, &mut SoftForceRegistry)> + '_ {
        self.bodies.iter_mut().map(|(h, r)| (*h, r))
    }

    /// Number of bodies with a registry.
    pub fn len(&self) -> usize {
        self.bodies.len()
    }

    /// `true` when no body has a registry.
    pub fn is_empty(&self) -> bool {
        self.bodies.is_empty()
    }

    /// Total number of entries over every body.
    pub fn entries(&self) -> usize {
        self.bodies.iter().map(|(_, r)| r.len()).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dynamics::particle_pipeline::soa::SoaVec;

    fn x() -> Vector {
        Vector::new(1.0, 0.0, 0.0)
    }

    fn y() -> Vector {
        Vector::new(0.0, 1.0, 0.0)
    }

    fn z() -> Vector {
        Vector::new(0.0, 0.0, 1.0)
    }

    fn context<'a>(
        velocity: &'a SoaVec,
        load: &'a SoaVec,
        particles: usize,
        dt: Real,
    ) -> CancelContext<'a> {
        CancelContext {
            velocity,
            load,
            first: 0,
            particles,
            has_contact: false,
            dt,
        }
    }

    fn view(values: &[Vector]) -> SoaVec {
        let mut v = SoaVec::with_len(values.len());
        for (i, value) in values.iter().enumerate() {
            v.set(i, *value);
        }
        v
    }

    #[test]
    fn the_registry_sums_in_kind_order() {
        let mut registry = SoftForceRegistry::new();
        registry.add(ForceKind::Wind, Persistence::Persistent, 0, 4, x() * 1.0);
        registry.add(ForceKind::Thrust, Persistence::Persistent, 1, 2, y() * 10.0);
        assert_eq!(registry.len(), 2);
        let mut target = SoaVec::with_len(4);
        registry.accumulate(4, &mut target, 0);
        assert_eq!(target.get(0), x() * 1.0);
        assert_eq!(target.get(1), x() + y() * 10.0);
        assert_eq!(target.get(2), x() + y() * 10.0);
        assert_eq!(target.get(3), x());
    }

    #[test]
    fn transient_entries_are_drained() {
        let mut registry = SoftForceRegistry::new();
        registry.add(ForceKind::Thrust, Persistence::Persistent, 0, 1, y());
        registry.add(ForceKind::Event, Persistence::Transient, 0, 1, z());
        assert_eq!(registry.drain_transient(), 1);
        assert_eq!(registry.len(), 1);
        assert!(registry.entries(ForceKind::Event).is_empty());
    }

    #[test]
    fn nothing_is_cancelled_by_default() {
        let mut registry = SoftForceRegistry::new();
        registry.add_body(ForceKind::Thrust, Persistence::Persistent, 4, y() * 400.0);
        let velocity = view(&[Vector::ZERO; 4]);
        let load = view(&[y() * -1.0; 4]);
        let ctx = context(&velocity, &load, 4, 1.0 / 60.0);
        let stats = registry.cancel(&ForceCancelConfig::default(), &ctx);
        assert_eq!(stats.entries, 0);
        assert_eq!(registry.total_force(), y() * 1600.0);
    }

    #[test]
    fn a_held_particle_bleeds_its_force() {
        let mut registry = SoftForceRegistry::new();
        registry.add_body(ForceKind::Thrust, Persistence::Persistent, 2, y() * 100.0);
        let velocity = view(&[Vector::ZERO; 2]);
        // The material pulls down against an upward thrust.
        let load = view(&[y() * -1.0; 2]);
        let config = ForceCancelConfig::gradual(1.0);
        let ctx = context(&velocity, &load, 2, 0.5);
        let stats = registry.cancel(&config, &ctx);
        assert_eq!(stats.entries, 1);
        assert_eq!(stats.cancelled_bodies, 1);
        // Half of the force per step (rate 1.0 x dt 0.5).
        assert!((registry.entries(ForceKind::Thrust)[0].force.y - 50.0).abs() < 1.0e-6);
    }

    #[test]
    fn a_moving_particle_keeps_its_force() {
        let mut registry = SoftForceRegistry::new();
        registry.add_body(ForceKind::Thrust, Persistence::Persistent, 2, y() * 100.0);
        let velocity = view(&[y() * 3.0; 2]);
        let load = view(&[y() * -1.0; 2]);
        let ctx = context(&velocity, &load, 2, 0.5);
        registry.cancel(&ForceCancelConfig::gradual(1.0), &ctx);
        assert_eq!(registry.total_force(), y() * 200.0);
    }

    #[test]
    fn a_particle_without_material_or_contact_keeps_its_force() {
        let mut registry = SoftForceRegistry::new();
        registry.add_body(ForceKind::Thrust, Persistence::Persistent, 2, y() * 100.0);
        let velocity = view(&[Vector::ZERO; 2]);
        // Nothing pulls back: a free particle in vacuum.
        let load = view(&[Vector::ZERO; 2]);
        let ctx = context(&velocity, &load, 2, 0.5);
        registry.cancel(&ForceCancelConfig::gradual(1.0), &ctx);
        assert_eq!(registry.total_force(), y() * 200.0);
    }

    #[test]
    fn gravity_is_never_cancelled() {
        let mut registry = SoftForceRegistry::new();
        registry.add_body(ForceKind::Gravity, Persistence::Persistent, 1, y() * -9.81);
        let velocity = view(&[Vector::ZERO]);
        let load = view(&[y(); 1]);
        let ctx = context(&velocity, &load, 1, 1.0);
        registry.cancel(&ForceCancelConfig::instant(), &ctx);
        assert_eq!(registry.total_force(), y() * -9.81);
    }

    #[test]
    fn only_the_held_fraction_of_a_range_is_cancelled() {
        let mut registry = SoftForceRegistry::new();
        registry.add_body(ForceKind::Thrust, Persistence::Persistent, 4, y() * 80.0);
        // Two particles moving, two held.
        let velocity = view(&[y() * 10.0, Vector::ZERO, Vector::ZERO, y() * -10.0]);
        let load = view(&[y() * -1.0; 4]);
        let ctx = context(&velocity, &load, 4, 0.25);
        registry.cancel(&ForceCancelConfig::gradual(1.0), &ctx);
        // rate 1.0 x dt 0.25 of half the force.
        let expected = 80.0 * (1.0 - 0.25 * 0.5);
        assert!((registry.entries(ForceKind::Thrust)[0].force.y - expected).abs() < 1.0e-6);
    }

    #[test]
    fn the_per_step_cap_and_the_residual_share_hold() {
        // The cap bounds what one step may remove...
        let mut registry = SoftForceRegistry::new();
        registry.add_body(ForceKind::Thrust, Persistence::Persistent, 1, y() * 100.0);
        let velocity = view(&[Vector::ZERO]);
        let load = view(&[y() * -1.0]);
        let ctx = context(&velocity, &load, 1, 1.0);
        let capped = ForceCancelConfig {
            mode: ForceCancelMode::Instant,
            max_cancel_per_step: 10.0,
            ..ForceCancelConfig::default()
        };
        registry.cancel(&capped, &ctx);
        assert!((registry.total_force().y - 90.0).abs() < 1.0e-6);

        // ...and `residual` the share of the *current* magnitude that one step keeps,
        // exactly like the rigid policy: with a residual of a quarter, an instantaneous
        // cancellation leaves a quarter of what the entry had.
        let mut registry = SoftForceRegistry::new();
        registry.add_body(ForceKind::Thrust, Persistence::Persistent, 1, y() * 100.0);
        let share = ForceCancelConfig {
            mode: ForceCancelMode::Instant,
            residual: 0.25,
            ..ForceCancelConfig::default()
        };
        registry.cancel(&share, &ctx);
        assert!((registry.total_force().y - 25.0).abs() < 1.0e-6);
    }
}
