//! The particle settings, the builder struct and its `Default` and `From` impls.

use crate::alloc_prelude::*;
use crate::dynamics::SpringCoefficients;
use crate::geometry::ColliderBuilder;
use crate::math::{DIM, Matrix, Real, Vector};
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use simba::scalar::{ComplexField as _, RealField as _};

use super::super::{SoftBody, SoftBodyCellModel, SoftBodyMaterial};

/// The dynamics settings shared by every particle of a soft body.
#[derive(Copy, Clone, Debug)]
#[cfg_attr(feature = "serde-serialize", derive(Serialize, Deserialize))]
pub struct SoftBodyParticleSettings {
    /// Linear damping of the particles (air friction).
    pub linear_damping: Real,
    /// Gravity scale of the particles.
    pub gravity_scale: Real,
    /// Extra solver substeps requested for the particles (and everything they touch).
    pub additional_solver_iterations: usize,
    /// Extra internal PGS iterations per substep for the particles and everything they touch, on
    /// top of `IntegrationParameters::num_internal_pgs_iterations`; stamped on the root proxy each
    /// step (see [`crate::dynamics::RigidBody::set_additional_pgs_iterations`]) (default: `3`).
    pub additional_pgs_iterations: usize,
    /// Whether the soft body may fall asleep.
    pub can_sleep: bool,
    /// Dominance group of the soft body (see [`crate::dynamics::RigidBody::dominance_group`]).
    pub dominance_group: i8,
}

impl Default for SoftBodyParticleSettings {
    fn default() -> Self {
        Self {
            linear_damping: 0.0,
            gravity_scale: 1.0,
            additional_solver_iterations: 0,
            additional_pgs_iterations: 3,
            can_sleep: true,
            dominance_group: 0,
        }
    }
}

/// A builder for [`crate::dynamics::SoftBody`]s: particles are given in world space and elements
/// reference particles by index. The generators ([`Self::rope`], plus `cloth`/`cuboid`/`sphere`
/// in 3D and `polygon`/`disk`/`grid` in 2D) make complete bodies; the setters build any body.
///
/// # Building a body that is not at rest
///
/// A soft body is not only a shape: it carries the elastic and plastic state of its elements
/// (rest lengths, permanent set, tear load, warm-start impulses), the velocities and forces of its
/// particles, and the flowed rest shape of its cells. All of it is settable here, so a body can be
/// rebuilt mid-simulation — the world-streaming case, where a body is crushed, removed while
/// deformed, stored, and put back at the state it was removed in
/// (see [`Self::rest_positions`] and [`Self::edge_rest_lengths`]):
///
/// * [`Self::positions`] is the *current* state of the particles.
/// * [`Self::rest_positions`] is the pose the body was *created* in: the shape its elements and
///   cells measure their rest lengths and rest volumes against, and the shape the material
///   springs back toward.
/// * [`Self::edge_rest_lengths`] is the rest length each edge has *now*: the rest pose's length,
///   flowed by whatever permanent set (plastic strain) the edge took. An edge whose rest length
///   differs from the rest pose's length carries that permanent set.
///
/// The rest of the state ([`Self::velocities`], [`Self::edge_impulses`], [`Self::edge_stresses`],
/// [`Self::cell_plastic_stretches`], …) is copied as given. A body built this way is exactly a
/// body that reached that state by simulating.
#[derive(Clone, Debug)]
pub struct SoftBodyBuilder {
    /// World-space particle positions.
    pub positions: Vec<Vector>,
    /// The pose the body was created in, in world space, one per particle (empty: `positions`).
    ///
    /// The rest lengths, rest angles and rest volumes of the elements are read from it, and it is
    /// the shape the material pulls back toward. Set it (rather than [`Self::positions`]) whenever
    /// the body must be built in a state its rest shape does not describe: a crushed body whose
    /// elements have taken a permanent set, a body reloaded from disk in its deformed pose.
    /// Particle masses and the shape-matching goal shape follow it, so it must have one entry per
    /// particle and be a plausible version of the same body (same topology).
    pub rest_positions: Vec<Vector>,
    /// Per-particle masses (empty = uniform `particle_mass`).
    pub masses: Vec<Real>,
    /// Uniform particle mass, used when `masses` is empty.
    pub particle_mass: Real,
    /// Indices of the pinned particles.
    pub pinned: Vec<u32>,
    /// Structural edges (particle index pairs).
    pub edges: Vec<[u32; 2]>,
    /// Bending edges (particle index pairs).
    pub bend_edges: Vec<[u32; 2]>,
    /// Edges that only resist stretching, never compression (indices into the concatenation of
    /// `edges` then `bend_edges`).
    pub tension_only_edges: Vec<u32>,
    /// Per-edge softness overrides (indices into the concatenation of `edges` then
    /// `bend_edges`); the material's softness applies to the others.
    pub edge_softness: Vec<(u32, SpringCoefficients<Real>)>,
    /// Per-edge tear-threshold multipliers (indices into the concatenation of `edges` then
    /// `bend_edges`, see [`crate::dynamics::SoftBodyEdge::tear_resistance`]); `1.0` for the others.
    pub edge_tear_resistance: Vec<(u32, Real)>,
    /// Rest lengths the edges have *now*, in the order of the concatenation of `edges` then
    /// `bend_edges` (empty: the length of each edge in `rest_positions`).
    ///
    /// This is the state the solver reads every step, so it is what a body built mid-simulation
    /// must be given: an edge whose entry differs from its length in the rest pose has taken a
    /// permanent set (plastic strain), which is what makes a crushed body stay crushed — and what
    /// makes it spring back a little rather than all the way when the load goes away. A non-finite
    /// or non-positive entry keeps the rest pose's length for that edge.
    pub edge_rest_lengths: Vec<Real>,
    /// Warm-start impulses of the edges, in the order of the concatenation of `edges` then
    /// `bend_edges` (empty: `0.0`).
    pub edge_impulses: Vec<Real>,
    /// Smoothed tear loads of the edges (`0.0` slack, `1.0` tearing; see
    /// [`crate::dynamics::SoftBodyEdge::stress`]), in the same order (empty: `0.0`).
    pub edge_stresses: Vec<Real>,
    /// Dihedral bending constraints: shared edge then the two opposite vertices.
    #[cfg(feature = "dim3")]
    pub dihedrals: Vec<[u32; 4]>,
    /// Rest angles the dihedrals have *now*, in the order of `dihedrals` (empty: the angle in
    /// `rest_positions`). The counterpart of [`Self::edge_rest_lengths`] for bending: a bent body
    /// keeps its bend through it.
    #[cfg(feature = "dim3")]
    pub dihedral_rest_angles: Vec<Real>,
    /// Per-particle velocities (empty: zero).
    pub velocities: Vec<Vector>,
    /// Per-particle user forces, persistent like [`crate::dynamics::SoftBody::add_particle_force`]
    /// (empty: zero).
    pub forces: Vec<Vector>,
    /// The particles marked damaged, as a flag per particle (empty: none). See
    /// [`crate::dynamics::SoftBody::set_particle_damaged`].
    pub damaged: Vec<bool>,
    /// Simplex cells (triangles in 2D, tetrahedra in 3D).
    pub cells: Vec<[u32; DIM + 1]>,
    /// Permanent stretches (plastic flow) the cells have taken, in the order of `cells` (empty:
    /// identity, no flow). The counterpart of [`Self::edge_rest_lengths`] for the cells' rest
    /// shapes: it is what a body reloaded mid-plastic-flow must be given for its cells to keep the
    /// shape they flowed into instead of treating the deformed shape as their rest shape. Entries
    /// that are not finite, or that would collapse a cell, are ignored.
    pub cell_plastic_stretches: Vec<Matrix>,
    /// Boundary elements (segments in 2D, triangles in 3D), oriented outward. Derived from the
    /// cells when empty.
    pub surface: Vec<[u32; DIM]>,
    /// The material.
    pub material: SoftBodyMaterial,
    /// The constitutive model of the cells.
    pub cell_model: SoftBodyCellModel,
    /// Which solver simulates the body's elasticity.
    #[cfg(feature = "fem")]
    pub solver: super::SoftBodySolver,
    /// Whether area/volume preservation is enabled (one constraint per piece of material enclosed
    /// by a closed surface).
    pub volume_preservation: bool,
    /// Target volume multiplier (`> 1` inflates the body).
    pub volume_factor: Real,
    /// Whether shape matching is enabled.
    pub shape_matching: bool,
    /// Whether the body's surface collides with itself.
    pub self_contacts: bool,
    /// Whether the default collision surface's shape is built with parry's `ORIENTED` flag
    /// (see [`Self::oriented`]); `None`: when the surface is closed.
    pub oriented: Option<bool>,
    /// Thickness of the particles: the contact skin of the body's surface collider.
    pub particle_radius: Real,
    /// Template of the colliders of the body's collision meshes (their shape is the mesh's own);
    /// `None` disables collisions.
    pub collider_template: Option<ColliderBuilder>,
    /// Mesh held by the cells, if any: `(vertices, elements)` in world space, bound to the
    /// cells at build time.
    pub skin: Option<(Vec<Vector>, Vec<[u32; DIM]>)>,
    /// The segments the body collides through when it has no surface: a rope or a wire (3D
    /// only; in 2D the surface is already made of segments).
    #[cfg(feature = "dim3")]
    pub wire: Vec<[u32; 2]>,
    /// Whether the body meets the world through its skin rather than through its cells' boundary
    /// (off by default, and no effect without a skin).
    pub skin_collision: bool,
    /// Dynamics settings of the particles.
    pub particle_settings: SoftBodyParticleSettings,
    /// User data of the soft body.
    pub user_data: u128,
}

impl Default for SoftBodyBuilder {
    fn default() -> Self {
        Self::new(Vec::new())
    }
}

impl From<SoftBodyBuilder> for SoftBody {
    fn from(builder: SoftBodyBuilder) -> Self {
        builder.build()
    }
}
