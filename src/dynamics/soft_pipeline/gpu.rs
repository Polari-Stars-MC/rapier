//! The device half of the soft-body strain limiter (`gpu` feature).
//!
//! The pass is the same two-dispatch structure as the CPU reference
//! ([`super::strain::limit_strain`]): one dispatch measures every edge (direction
//! and over-limit excess from a frozen position snapshot — Jacobi, so no ordering
//! anywhere), the next reduces each particle's incident edges in [`Incidence`] order
//! and moves it. One read-back per stage, not per iteration: the positions stay on
//! the device while the iterations run.
//!
//! Every failure — no adapter, a lost device, an `f32` device on an `f64` build
//! without opt-in — is returned as [`GpuUnavailable`] and latched by
//! [`super::SoftPipeline`], which keeps running the CPU pass instead of retrying a
//! broken driver. The device is chosen by the particle pipeline's runtime, so the
//! whole crate has one adapter policy.

use crate::alloc_prelude::*;
use crate::dynamics::particle_pipeline::gpu::runtime::Runtime;
use crate::dynamics::particle_pipeline::{GpuConfig, GpuInfo, GpuUnavailable};
use crate::math::Real;
use alloc::format;

use super::soa::SoftSoa;
use super::strain::{EdgePack, Incidence};

/// Reals per particle on the device (`vec4<f32>`, the fourth lane unused).
const POSITION_STRIDE: usize = 4;

/// One device buffer plus the capacity it was allocated with.
struct Buffer {
    buffer: wgpu::Buffer,
    capacity: u64,
}

impl Buffer {
    fn new(device: &wgpu::Device, label: &str, bytes: u64) -> Self {
        let size = bytes.max(16);
        Self {
            buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            capacity: size,
        }
    }

    /// Grows to `bytes` if needed (never shrinks); returns whether it reallocated.
    fn ensure(&mut self, device: &wgpu::Device, label: &str, bytes: u64) -> bool {
        if bytes <= self.capacity {
            return false;
        }
        let grown = bytes.next_power_of_two().max(64);
        self.buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: grown,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        self.capacity = grown;
        true
    }
}

/// A host-readable staging buffer (map target of the read-back copy).
fn staging_buffer(device: &wgpu::Device, bytes: u64) -> Buffer {
    let size = bytes.next_power_of_two().max(64);
    Buffer {
        buffer: device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("soft strain limiter readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }),
        capacity: size,
    }
}

/// The limiter's device state: two pipelines plus the working buffers.
pub(crate) struct GpuProjector {
    runtime: Runtime,
    info: GpuInfo,
    measure_edges: wgpu::ComputePipeline,
    project_particles: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    bind_group: Option<wgpu::BindGroup>,

    params: wgpu::Buffer,
    positions: Buffer,
    inv_mass: Buffer,
    edge_ends: Buffer,
    edge_rest: Buffer,
    inc_starts: Buffer,
    inc_edges: Buffer,
    edge_dir: Buffer,
    edge_excess: Buffer,
    staging: Buffer,

    /// Reusable host-side upload buffers.
    upload_positions: Vec<[f32; POSITION_STRIDE]>,
    upload_inv_mass: Vec<f32>,
    upload_edges: Vec<[u32; 2]>,
    upload_rest: Vec<f32>,
    upload_starts: Vec<u32>,
    upload_inc: Vec<u32>,
    encoder: Vec<[f32; POSITION_STRIDE]>,
}

impl GpuProjector {
    pub fn new(config: &GpuConfig) -> Result<Self, GpuUnavailable> {
        if core::mem::size_of::<Real>() == 8 && !config.allow_f32_on_f64 {
            return Err(GpuUnavailable::PrecisionMismatch);
        }
        let runtime = Runtime::probe(config)?;
        let info = runtime.info.clone();
        if info.precision != crate::dynamics::particle_pipeline::GpuPrecision::F32 {
            return Err(GpuUnavailable::PrecisionMismatch);
        }

        let device = &runtime.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("soft strain limiter"),
            source: wgpu::ShaderSource::Wgsl(SOURCE.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("soft strain limiter"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // positions: read_write.
                storage_entry(1, false),
                // inv_mass / edge_ends / edge_rest / inc_starts / inc_edges: read-only.
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, true),
                // edge_dir / edge_excess: read_write.
                storage_entry(7, false),
                storage_entry(8, false),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("soft strain limiter"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let measure_edges = pipeline("measure_edges");
        let project_particles = pipeline("project_particles");

        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("soft strain limiter params"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let positions = Buffer::new(device, "soft positions", 64);
        let inv_mass = Buffer::new(device, "soft inverse masses", 64);
        let edge_ends = Buffer::new(device, "soft edge ends", 64);
        let edge_rest = Buffer::new(device, "soft rest lengths", 64);
        let inc_starts = Buffer::new(device, "soft incidence starts", 64);
        let inc_edges = Buffer::new(device, "soft incidence edges", 64);
        let edge_dir = Buffer::new(device, "soft edge directions", 64);
        let edge_excess = Buffer::new(device, "soft edge excesses", 64);
        let staging = staging_buffer(device, 64);

        Ok(Self {
            runtime,
            info,
            measure_edges,
            project_particles,
            layout,
            bind_group: None,
            params,
            positions,
            inv_mass,
            edge_ends,
            edge_rest,
            inc_starts,
            inc_edges,
            edge_dir,
            edge_excess,
            staging,
            upload_positions: Vec::new(),
            upload_inv_mass: Vec::new(),
            upload_edges: Vec::new(),
            upload_rest: Vec::new(),
            upload_starts: Vec::new(),
            upload_inc: Vec::new(),
            encoder: Vec::new(),
        })
    }

    pub fn info(&self) -> &GpuInfo {
        &self.info
    }

    /// Runs `iterations` Jacobi strain-limit passes on the device and writes the
    /// projected positions back into `soa`.
    pub fn project(
        &mut self,
        soa: &mut SoftSoa,
        pack: &EdgePack,
        incidence: &Incidence,
        limit: Real,
        omega: Real,
        iterations: u32,
    ) -> Result<(), GpuUnavailable> {
        let particles = soa.len();
        let edges = pack.len();
        if particles == 0 || edges == 0 || iterations == 0 {
            return Ok(());
        }

        let device = &self.runtime.device;
        let queue = &self.runtime.queue;

        // ── 1. Pack the SoA arrays for upload ──
        self.upload_positions.clear();
        self.upload_positions.reserve(particles);
        self.upload_inv_mass.clear();
        self.upload_inv_mass.reserve(particles);
        let pos = soa.pos();
        for i in 0..particles {
            let p = pos.get(i);
            self.upload_positions
                .push([to_f32(p.x), to_f32(p.y), to_f32(p.z), 0.0]);
            self.upload_inv_mass.push(to_f32(soa.inv_mass()[i]));
        }
        self.upload_edges.clear();
        self.upload_edges.reserve(edges);
        self.upload_rest.clear();
        self.upload_rest.reserve(edges);
        for e in 0..edges {
            self.upload_edges.push([pack.a()[e], pack.b()[e]]);
            self.upload_rest.push(to_f32(pack.rest()[e]));
        }
        self.upload_starts.clear();
        self.upload_starts.extend_from_slice(incidence.starts());
        self.upload_inc.clear();
        self.upload_inc.extend_from_slice(incidence.entries());

        // ── 2. Grow the buffers if needed, then upload ──
        let position_bytes = (particles * POSITION_STRIDE * 4) as u64;
        let inv_mass_bytes = (particles * 4) as u64;
        let edge_bytes = (edges * 8) as u64;
        let rest_bytes = (edges * 4) as u64;
        let starts_bytes = ((particles + 1) * 4) as u64;
        let inc_bytes = (self.upload_inc.len() * 4) as u64;

        let mut reallocated = false;
        reallocated |= self
            .positions
            .ensure(device, "soft positions", position_bytes);
        reallocated |= self
            .inv_mass
            .ensure(device, "soft inverse masses", inv_mass_bytes);
        reallocated |= self.edge_ends.ensure(device, "soft edge ends", edge_bytes);
        reallocated |= self
            .edge_rest
            .ensure(device, "soft rest lengths", rest_bytes);
        reallocated |= self
            .inc_starts
            .ensure(device, "soft incidence starts", starts_bytes);
        reallocated |= self
            .inc_edges
            .ensure(device, "soft incidence edges", inc_bytes);
        // `edge_dir` is `array<vec4<f32>>`: sixteen bytes per edge, not eight.
        let dir_bytes = (edges * 16) as u64;
        reallocated |= self
            .edge_dir
            .ensure(device, "soft edge directions", dir_bytes);
        reallocated |= self
            .edge_excess
            .ensure(device, "soft edge excesses", (edges * 4) as u64);
        if self.staging.capacity < position_bytes {
            self.staging = staging_buffer(device, position_bytes);
        }
        if reallocated || self.bind_group.is_none() {
            self.bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("soft strain limiter"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.params.as_entire_binding(),
                    },
                    bind(1, &self.positions),
                    bind(2, &self.inv_mass),
                    bind(3, &self.edge_ends),
                    bind(4, &self.edge_rest),
                    bind(5, &self.inc_starts),
                    bind(6, &self.inc_edges),
                    bind(7, &self.edge_dir),
                    bind(8, &self.edge_excess),
                ],
            }));
        }

        queue.write_buffer(
            &self.params,
            0,
            bytemuck::cast_slice(&[
                edges as u32,
                particles as u32,
                to_f32(omega).to_bits(),
                to_f32(limit).to_bits(),
            ]),
        );
        queue.write_buffer(
            &self.positions.buffer,
            0,
            bytemuck::cast_slice(&self.upload_positions),
        );
        queue.write_buffer(
            &self.inv_mass.buffer,
            0,
            bytemuck::cast_slice(&self.upload_inv_mass),
        );
        queue.write_buffer(
            &self.edge_ends.buffer,
            0,
            bytemuck::cast_slice(&self.upload_edges),
        );
        queue.write_buffer(
            &self.edge_rest.buffer,
            0,
            bytemuck::cast_slice(&self.upload_rest),
        );
        queue.write_buffer(
            &self.inc_starts.buffer,
            0,
            bytemuck::cast_slice(&self.upload_starts),
        );
        if inc_bytes > 0 {
            queue.write_buffer(
                &self.inc_edges.buffer,
                0,
                bytemuck::cast_slice(&self.upload_inc),
            );
        }

        // ── 3. Dispatch both passes `iterations` times ──
        let bind_group = self
            .bind_group
            .as_ref()
            .ok_or_else(|| GpuUnavailable::DeviceLost("missing bind group".into()))?;
        let edge_groups = (edges as u32).div_ceil(WORKGROUP_SIZE);
        let particle_groups = (particles as u32).div_ceil(WORKGROUP_SIZE);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("soft strain limiter"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("soft strain limiter"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, bind_group, &[]);
            for _ in 0..iterations {
                pass.set_pipeline(&self.measure_edges);
                pass.dispatch_workgroups(edge_groups, 1, 1);
                pass.set_pipeline(&self.project_particles);
                pass.dispatch_workgroups(particle_groups, 1, 1);
            }
        }
        encoder.copy_buffer_to_buffer(
            &self.positions.buffer,
            0,
            &self.staging.buffer,
            0,
            position_bytes,
        );
        queue.submit(Some(encoder.finish()));

        // ── 4. Read the positions back ──
        let data = self.read_back(position_bytes)?;
        let words: &[[f32; POSITION_STRIDE]] = bytemuck::cast_slice(&data);
        self.encoder.clear();
        self.encoder.extend_from_slice(words);
        let axes = soa.pos_mut().axes_mut();
        for i in 0..particles {
            let p = self.encoder[i];
            #[allow(clippy::unnecessary_cast)]
            {
                axes[0][i] = p[0] as Real;
                axes[1][i] = p[1] as Real;
                axes[2][i] = p[2] as Real;
            }
        }
        Ok(())
    }

    fn read_back(&self, bytes: u64) -> Result<Vec<u8>, GpuUnavailable> {
        let slice = self.staging.buffer.slice(0..bytes);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        self.runtime
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .map_err(|error| GpuUnavailable::DeviceLost(format!("poll failed: {error}")))?;
        match receiver.recv() {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                return Err(GpuUnavailable::DeviceLost(format!(
                    "buffer mapping failed: {error}"
                )));
            }
            Err(_) => {
                return Err(GpuUnavailable::DeviceLost(
                    "buffer mapping callback dropped".into(),
                ));
            }
        }
        let data = slice.get_mapped_range().to_vec();
        self.staging.buffer.unmap();
        Ok(data)
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bind(binding: u32, buffer: &Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.buffer.as_entire_binding(),
    }
}

/// Narrows a scalar to the device's `f32` (a no-op on an `f32` build).
#[allow(clippy::unnecessary_cast)]
fn to_f32(value: Real) -> f32 {
    value as f32
}

const WORKGROUP_SIZE: u32 = 64;

const SOURCE: &str = r#"
struct Params {
    edge_count: u32,
    particle_count: u32,
    omega_bits: u32,
    limit_bits: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> positions: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> inv_mass: array<f32>;
@group(0) @binding(3) var<storage, read> edge_ends: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> edge_rest: array<f32>;
@group(0) @binding(5) var<storage, read> inc_starts: array<u32>;
@group(0) @binding(6) var<storage, read> inc_edges: array<u32>;
@group(0) @binding(7) var<storage, read_write> edge_dir: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> edge_excess: array<f32>;

fn omega() -> f32 {
    return bitcast<f32>(params.omega_bits);
}

fn limit() -> f32 {
    return bitcast<f32>(params.limit_bits);
}

// One edge per invocation: the direction `a -> b` and, when the edge is stretched
// past the limit, how much of it has to be folded back. Everything is read from the
// frozen position snapshot, which is what makes the sweep order-independent.
@compute @workgroup_size(64)
fn measure_edges(@builtin(global_invocation_id) id: vec3<u32>) {
    let e = id.x;
    if (e >= params.edge_count) {
        return;
    }
    let ends = edge_ends[e];
    let d = positions[ends.y].xyz - positions[ends.x].xyz;
    let len = length(d);
    let rest = max(edge_rest[e], 1.0e-9);
    var dir = vec3<f32>(0.0, 0.0, 0.0);
    var excess = 0.0;
    if (len > 1.0e-9) {
        dir = d / len;
        // `strain = len / rest - 1`; the excess is measured against `rest * (1 + limit)`,
        // so a compressed or a tension-only edge produces none.
        let strain = len / rest - 1.0;
        if (strain > limit()) {
            excess = len - rest - rest * limit();
        }
    }
    edge_dir[e] = vec4<f32>(dir, 0.0);
    edge_excess[e] = excess;
}

// One particle per invocation: reduce its incident edges in ascending edge order
// (the incidence table is built in edge order) and take one under-relaxed step.
@compute @workgroup_size(64)
fn project_particles(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= params.particle_count) {
        return;
    }
    let im = inv_mass[i];
    if (im <= 0.0) {
        return;
    }
    let first = inc_starts[i];
    let last = inc_starts[i + 1u];
    if (last <= first) {
        return;
    }
    var delta = vec3<f32>(0.0, 0.0, 0.0);
    for (var k = first; k < last; k = k + 1u) {
        let e = inc_edges[k];
        let excess = edge_excess[e];
        if (excess <= 0.0) {
            continue;
        }
        let ends = edge_ends[e];
        let ima = inv_mass[ends.x];
        let imb = inv_mass[ends.y];
        let total = ima + imb;
        if (total <= 0.0) {
            continue;
        }
        let share = excess / total;
        let dir = edge_dir[e].xyz;
        if (ends.x == i) {
            delta += dir * (share * ima);
        } else {
            delta -= dir * (share * imb);
        }
    }
    let degree = f32(last - first);
    delta = delta * (omega() / degree);
    positions[i] = vec4<f32>(positions[i].xyz + delta, 0.0);
}
"#;
