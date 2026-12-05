//! The build path of the soft-body builder: the soft body itself and its collision meshes.

use crate::alloc_prelude::*;
use crate::dynamics::RigidBodyHandle;
use crate::math::{DIM, Matrix, Real, Rotation, Vector};
use parry::utils::hashmap::HashMap;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use simba::scalar::{ComplexField as _, RealField as _};

#[cfg(feature = "dim3")]
use super::super::SoftBodyDihedral;
use super::super::{
    SoftBody, SoftBodyCell, SoftBodyCellModel, SoftBodyEdge, SoftBodyEdgeKind, SoftBodyParticle,
    SoftCollisionMesh, soft_body_coloring,
};
use super::SoftBodyBuilder;
#[cfg(feature = "dim3")]
use super::soft_body_builder_mesh_helpers::dihedral_angle;
use super::soft_body_builder_mesh_helpers::{
    cell_boundary, surface_element_cells, surface_is_closed,
};

/// One entry of a per-particle state list, `Vector::ZERO` for a particle the list does not cover
/// (or whose entry is not finite).
fn state_vector(list: &[Vector], i: usize) -> Vector {
    match list.get(i) {
        Some(v) if v.is_finite() => *v,
        _ => Vector::ZERO,
    }
}

impl SoftBodyBuilder {
    /*
     * Build.
     */

    /// Builds the soft body (not yet inserted in a set: its root rigid body and colliders are
    /// created by [`super::SoftBodySet::insert`]).
    ///
    /// Defensive against caller input: primitive entries referencing out-of-bounds particle
    /// indices are dropped (instead of panicking), a `masses` slice of the wrong length or
    /// with non-positive/non-finite entries falls back to the uniform `particle_mass`, and a
    /// non-positive/non-finite `particle_mass` itself falls back to `1.0`.
    pub(crate) fn build(&self) -> SoftBody {
        let num_particles = self.positions.len();
        let masses: Vec<Real> = if self.masses.len() == num_particles
            && self.masses.iter().all(|m| m.is_finite() && *m > 0.0)
        {
            self.masses.clone()
        } else {
            let fallback = if self.particle_mass.is_finite() && self.particle_mass > 0.0 {
                self.particle_mass
            } else {
                1.0
            };
            vec![fallback; num_particles]
        };
        let mut pinned = vec![false; num_particles];
        for &i in &self.pinned {
            if let Some(p) = pinned.get_mut(i as usize) {
                *p = true;
            }
        }

        // The pose the body was created in: where the particles are belongs to `positions`, what
        // the elements measure their rest shape from belongs to `rest_positions`.
        let rest_pose: &[Vector] = if self.rest_positions.len() == num_particles
            && self.rest_positions.iter().all(|p| p.is_finite())
        {
            &self.rest_positions
        } else {
            &self.positions
        };

        // Rest center of mass and rest positions.
        let mut rest_com = Vector::ZERO;
        let mut total_mass = 0.0;
        for (p, m) in rest_pose.iter().zip(masses.iter()) {
            rest_com += *p * *m;
            total_mass += *m;
        }
        if total_mass > 0.0 {
            rest_com /= total_mass;
        }

        // Per-particle state: a list that does not have one entry per particle is ignored, like the
        // masses (the state of the other particles is then at rest).
        let velocities: &[Vector] = if self.velocities.len() == num_particles {
            &self.velocities
        } else {
            &[]
        };
        let forces: &[Vector] = if self.forces.len() == num_particles {
            &self.forces
        } else {
            &[]
        };
        let damaged: &[bool] = if self.damaged.len() == num_particles {
            &self.damaged
        } else {
            &[]
        };

        let particles: Vec<SoftBodyParticle> = self
            .positions
            .iter()
            .zip(masses.iter())
            .zip(pinned.iter())
            .enumerate()
            .map(|(i, ((p, m), pinned))| SoftBodyParticle {
                position: *p,
                velocity: state_vector(velocities, i),
                rest_position: rest_pose[i] - rest_com,
                initial_rest_position: rest_pose[i] - rest_com,
                mass: *m,
                inv_mass: if *pinned { 0.0 } else { crate::utils::inv(*m) },
                force: state_vector(forces, i),
                next_position: None,
                damaged: damaged.get(i).copied().unwrap_or(false),
                on_surface: false,
                split_root: i as u32,
            })
            .collect();

        // Cells: positive orientation, rest matrices. Drop cells referencing out-of-bounds particle
        // indices (would panic on `rest_pose[vertices[k]]`). The rest shape is the cell in the rest
        // pose, flowed by whatever plastic stretch the cell has taken.
        let mut cells = Vec::with_capacity(self.cells.len());
        for (index, c) in self.cells.iter().enumerate() {
            if c.iter().any(|&k| k as usize >= num_particles) {
                continue;
            }
            let mut vertices = *c;
            let mut x: [Vector; DIM + 1] =
                core::array::from_fn(|k| rest_pose[vertices[k] as usize]);
            if SoftBody::cell_volume(x) < 0.0 {
                vertices.swap(1, 2);
                x = core::array::from_fn(|k| rest_pose[vertices[k] as usize]);
            }
            let rest_volume = SoftBody::cell_volume(x);
            let edge_matrix = SoftBody::cell_edge_matrix(x);
            let inv_rest_matrix = if rest_volume.abs() > Real::EPSILON {
                edge_matrix.inverse()
            } else {
                Matrix::ZERO
            };
            let mut cell = SoftBodyCell {
                vertices,
                rest_volume,
                inv_rest_matrix,
                plastic_stretch: Matrix::IDENTITY,
                impulses: [0.0; super::super::CELL_IMPULSES],
                rotation: Rotation::IDENTITY,
                stiffness_scale: 1.0,
                tear_resistance: 1.0,
                color: 0,
                torn: false,
                stress: 0.0,
            };
            if let Some(stretch) = self.cell_plastic_stretches.get(index).copied() {
                cell.apply_plastic_stretch(stretch, &x);
            }
            cells.push(cell);
        }

        // Surface: given, or the boundary of the cells. Drop surface primitives with
        // out-of-bounds particle indices (same defensive rule as cells/edges).
        let surface = if !self.surface.is_empty() {
            self.surface
                .iter()
                .filter(|t| t.iter().all(|&k| (k as usize) < num_particles))
                .copied()
                .collect()
        } else {
            cell_boundary(&cells)
        };

        // Edges: given, or the cell edges for the volume model (the corotational cells provide the
        // whole material response: springs on top would add a stiffness floor of their own,
        // independent of the Young modulus, and hold the original shape against plastic flow).
        let mut edge_list: Vec<([u32; 2], SoftBodyEdgeKind)> = Vec::new();
        if self.edges.is_empty()
            && !cells.is_empty()
            && self.cell_model == SoftBodyCellModel::Volume
        {
            let mut seen: HashMap<[u32; 2], ()> = HashMap::default();
            for c in &cells {
                for a in 0..DIM + 1 {
                    for b in a + 1..DIM + 1 {
                        let key = [
                            c.vertices[a].min(c.vertices[b]),
                            c.vertices[a].max(c.vertices[b]),
                        ];
                        if seen.insert(key, ()).is_none() {
                            edge_list.push((key, SoftBodyEdgeKind::Structural));
                        }
                    }
                }
            }
        } else {
            edge_list.extend(
                self.edges
                    .iter()
                    .filter(|e| (e[0] as usize) < num_particles && (e[1] as usize) < num_particles)
                    .map(|e| (*e, SoftBodyEdgeKind::Structural)),
            );
        }
        edge_list.extend(
            self.bend_edges
                .iter()
                .filter(|e| (e[0] as usize) < num_particles && (e[1] as usize) < num_particles)
                .map(|e| (*e, SoftBodyEdgeKind::Bend)),
        );
        let mut edges: Vec<SoftBodyEdge> = edge_list
            .iter()
            .map(|(vertices, kind)| SoftBodyEdge {
                vertices: *vertices,
                rest_length: (rest_pose[vertices[0] as usize] - rest_pose[vertices[1] as usize])
                    .length(),
                kind: *kind,
                tension_only: false,
                softness: None,
                compression_softness: None,
                tear_resistance: 1.0,
                impulse: 0.0,
                plastic_strain: 0.0,
                color: 0,
                torn: false,
                stress: 0.0,
            })
            .collect();
        // The elastic and plastic state the edges have now: a rest length away from the rest pose's
        // is a permanent set, which is what keeps a body built crushed crushed.
        for (i, edge) in edges.iter_mut().enumerate() {
            if let Some(&length) = self.edge_rest_lengths.get(i)
                && length.is_finite()
                && length > 0.0
                && edge.rest_length > 0.0
            {
                edge.plastic_strain = length / edge.rest_length - 1.0;
                edge.rest_length = length;
            }
            if let Some(&impulse) = self.edge_impulses.get(i)
                && impulse.is_finite()
            {
                edge.impulse = impulse;
            }
            if let Some(&stress) = self.edge_stresses.get(i)
                && stress.is_finite()
            {
                edge.stress = stress.max(0.0);
            }
        }
        for &i in &self.tension_only_edges {
            if let Some(e) = edges.get_mut(i as usize) {
                e.tension_only = true;
            }
        }
        for &(i, resistance) in &self.edge_tear_resistance {
            if let Some(e) = edges.get_mut(i as usize) {
                e.tear_resistance = resistance.max(0.0);
            }
        }
        for &(i, softness) in &self.edge_softness {
            if let Some(e) = edges.get_mut(i as usize) {
                e.softness = Some(softness);
            }
        }

        #[cfg(feature = "dim3")]
        let mut dihedrals: Vec<SoftBodyDihedral> = self
            .dihedrals
            .iter()
            .filter(|v| v.iter().all(|&k| (k as usize) < num_particles))
            .map(|v| SoftBodyDihedral {
                vertices: *v,
                rest_angle: dihedral_angle(
                    rest_pose[v[0] as usize],
                    rest_pose[v[1] as usize],
                    rest_pose[v[2] as usize],
                    rest_pose[v[3] as usize],
                ),
                plastic_set: 0.0,
                impulse: 0.0,
                color: 0,
            })
            .collect();
        // The rest angle a dihedral has now: a bend away from the rest pose's is a permanent set.
        #[cfg(feature = "dim3")]
        for (i, dihedral) in dihedrals.iter_mut().enumerate() {
            if let Some(&angle) = self.dihedral_rest_angles.get(i)
                && angle.is_finite()
            {
                dihedral.plastic_set = angle - dihedral.rest_angle;
                dihedral.rest_angle = angle;
            }
        }

        let (num_colors, has_overflow_color) = soft_body_coloring::assign_colors(
            num_particles,
            &mut edges,
            &mut cells,
            #[cfg(feature = "dim3")]
            &mut dihedrals,
        );

        let boundary_closed = surface_is_closed(&surface);
        let boundary_element_cells = surface_element_cells(&surface, &cells);
        let mut particles = particles;
        for element in &surface {
            for &v in element {
                if let Some(p) = particles.get_mut(v as usize) {
                    p.on_surface = true;
                }
            }
        }

        // Whether the elements came flowed: their rest shapes are no longer the rest pose's.
        let cells_flow = cells.iter().any(|c| c.plastic_stretch != Matrix::IDENTITY);
        let edges_flow = edges.iter().any(|e| e.plastic_strain != 0.0);
        #[cfg(feature = "dim3")]
        let bends_flow = dihedrals.iter().any(|d| d.plastic_set != 0.0);
        #[cfg(feature = "dim2")]
        let bends_flow = false;
        let flowed = cells_flow || edges_flow || bends_flow;

        let mut body = SoftBody {
            particles,
            clusters: vec![],
            cluster_refs: Vec::new(),
            root_body: RigidBodyHandle::invalid(),
            attachments: Vec::new(),
            sleeping: false,
            enabled: true,
            positions_modified: false,
            attachments_modified: false,
            edges,
            #[cfg(feature = "dim3")]
            dihedrals,
            cells,
            volume_preservation: self.volume_preservation,
            boundary: surface,
            boundary_closed,
            boundary_element_cells,
            material: self.material,
            fork: super::super::ForkExtras::default(),
            cell_model: self.cell_model,
            #[cfg(feature = "fem")]
            solver: self.solver,
            volume_pieces: Vec::new(),
            volume_factor: self.volume_factor,
            rest_com,
            particle_radius: self.particle_radius,
            particle_settings: self.particle_settings,
            num_colors,
            has_overflow_color,
            modified: false,
            plastic_flowing: false,
            rest_fit_pending: false,
            sleep_speed: 0.0,
            tearing_pending: false,
            topology_version: 0,
            contact_approach_speeds: [None; 2],
            contact_approach_step_open: false,
            contact_load: 0.0,
            load_extra_substeps: 0,
            origin: None,
            pieces: Vec::new(),
            user_data: self.user_data,
        };
        // From the builder's rest pose: the particles' rest positions are centered on `rest_com`,
        // and the volume each piece of material holds is the volume it held at rest — not the one
        // the deformed pose happens to enclose.
        let rest_pos = |i: u32| rest_pose[i as usize];
        body.volume_pieces = body.compute_volume_pieces(&[], rest_pos);
        body.volume_preservation &= !body.volume_pieces.is_empty();
        // A body built already flowed has a goal shape (the shape shape matching and the clusters
        // pull toward) behind its elements' rest shapes: re-fit it now, the way the simulation
        // does while a body flows. The fit is a Jacobi iteration that a step only advances by a few
        // sweeps, but a build can afford to see it settle, so a rebuilt body's goal shape does not
        // trail its elements for the first steps.
        if flowed {
            let mut settled = false;
            for _ in 0..64 {
                if body.refit_rest_positions(cells_flow, edges_flow) {
                    settled = true;
                    break;
                }
            }
            body.rest_fit_pending = !settled;
        }
        body
    }
}

impl SoftBodyBuilder {
    /// The meshes of `body`, built at insertion once it has its whole-body cluster: its skin,
    /// bound to the cells at the rest positions, and its boundary, kept only when the body collides
    /// through it (a body with a collision skin collides through the skin alone).
    pub(crate) fn build_meshes(&self, body: &SoftBody) -> Vec<SoftCollisionMesh> {
        let has_collider = self.collider_template.is_some();
        let skin = self.skin.as_ref().and_then(|(vertices, indices)| {
            SoftCollisionMesh::skinned(
                vertices,
                indices,
                &body.cells,
                &self.positions,
                self.self_contacts,
                has_collider && self.skin_collision,
            )
        });
        let skin_collides = skin.as_ref().is_some_and(|mesh| mesh.collision_enabled());
        let mut meshes = Vec::new();
        if let Some(skin) = skin {
            meshes.push(skin);
        }
        // A wire replaces the boundary mesh: a body made of segments has no surface.
        #[cfg(feature = "dim3")]
        let wire = !skin_collides && !self.wire.is_empty();
        #[cfg(feature = "dim2")]
        let wire = false;
        #[cfg(feature = "dim3")]
        if wire {
            meshes.push(SoftCollisionMesh::wire(
                body,
                &self.wire,
                self.self_contacts,
                has_collider,
            ));
        }
        if !skin_collides && !wire {
            meshes.push(SoftCollisionMesh::boundary(
                body,
                self.self_contacts,
                has_collider,
            ));
        }
        for mesh in &mut meshes {
            mesh.oriented = self.oriented.unwrap_or(mesh.closed);
        }
        meshes
    }
}
