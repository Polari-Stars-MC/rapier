//! The device half of the rigid-body contact relaxation.
//!
//! The device is created and chosen by the particle pipeline's runtime (one adapter
//! policy for the whole crate), then kept for the world's lifetime. Every failure —
//! no adapter, an `f32` device on an `f64` build without opt-in, a lost device — is
//! returned as [`GpuUnavailable`] and latched by [`super::RigidGpu`], which keeps the
//! step on the CPU instead of retrying a broken driver.

use crate::alloc_prelude::*;
use crate::dynamics::particle_pipeline::gpu::runtime::Runtime;
use crate::dynamics::particle_pipeline::{GpuConfig, GpuInfo, GpuUnavailable};
use crate::math::Real;
use alloc::format;
use std::eprintln;

use super::contacts::{BodyPack, ContactPack};
use super::gpu_kernel::{BODY_STRIDE, SOURCE, WORKGROUP_SIZE};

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
            label: Some("rigid relaxation readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }),
        capacity: size,
    }
}

/// The stage's device state: pipelines plus the working buffers.
pub(crate) struct GpuRelaxer {
    runtime: Runtime,
    info: GpuInfo,
    solve_points: wgpu::ComputePipeline,
    scatter_bodies: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    bind_group: Option<wgpu::BindGroup>,

    params: wgpu::Buffer,
    body_data: Buffer,
    point_geo: Buffer,
    point_ids: Buffer,
    point_impulse: Buffer,
    csr_offsets: Buffer,
    csr_entries: Buffer,
    staging: Buffer,

    /// Reusable host-side upload buffers.
    geo: Vec<[f32; 4]>,
    ids: Vec<[u32; 2]>,
    impulse: Vec<[f32; 4]>,
    offsets: Vec<u32>,
    entries: Vec<[u32; 2]>,
    bodies: Vec<[f32; 4]>,
}

impl GpuRelaxer {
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
            label: Some("rigid contact relaxation"),
            source: wgpu::ShaderSource::Wgsl(SOURCE.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rigid contact relaxation"),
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
                // body_data: read_write.
                storage_entry(1, false),
                // point_geo / point_ids: read-only.
                storage_entry(2, true),
                storage_entry(3, true),
                // point_impulse: read_write.
                storage_entry(4, false),
                // csr_offsets / csr_entries: read-only.
                storage_entry(5, true),
                storage_entry(6, true),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rigid contact relaxation"),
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
        let solve_points = pipeline("solve_points");
        let scatter_bodies = pipeline("scatter_bodies");

        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rigid relaxation params"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let body_data = Buffer::new(device, "rigid bodies", 64);
        let point_geo = Buffer::new(device, "rigid contact geo", 64);
        let point_ids = Buffer::new(device, "rigid contact ids", 64);
        let point_impulse = Buffer::new(device, "rigid contact impulses", 64);
        let csr_offsets = Buffer::new(device, "rigid csr offsets", 64);
        let csr_entries = Buffer::new(device, "rigid csr entries", 64);
        let staging = staging_buffer(device, 64);
        // The `device` borrow of `runtime` ends here, so `runtime` can be moved below.

        Ok(Self {
            runtime,
            info,
            solve_points,
            scatter_bodies,
            layout,
            bind_group: None,
            params,
            body_data,
            point_geo,
            point_ids,
            point_impulse,
            csr_offsets,
            csr_entries,
            staging,
            geo: Vec::new(),
            ids: Vec::new(),
            impulse: Vec::new(),
            offsets: Vec::new(),
            entries: Vec::new(),
            bodies: Vec::new(),
        })
    }

    pub fn info(&self) -> &GpuInfo {
        &self.info
    }

    /// Runs `iterations` Jacobi iterations on the device and writes the resulting
    /// velocities back into `bodies`. `omega` is the under-relaxation factor.
    pub fn relax(
        &mut self,
        bodies: &mut BodyPack,
        contacts: &ContactPack,
        iterations: u32,
        omega: Real,
    ) -> Result<(), GpuUnavailable> {
        let point_count = contacts.len();
        let body_count = bodies.len();
        if point_count == 0 || iterations == 0 {
            return Ok(());
        }

        let device = &self.runtime.device;
        let queue = &self.runtime.queue;

        // ── 1. Pack the SoA arrays for upload ──
        self.bodies.clear();
        self.bodies.reserve(body_count * BODY_STRIDE);
        for slot in 0..body_count {
            let linear = bodies.linear[slot];
            let angular = bodies.angular[slot];
            let inv_mass = bodies.inv_mass[slot];
            let ii = bodies.inv_inertia[slot];
            self.bodies
                .push([to_f32(linear.x), to_f32(linear.y), to_f32(linear.z), 0.0]);
            self.bodies
                .push([to_f32(angular.x), to_f32(angular.y), to_f32(angular.z), 0.0]);
            self.bodies.push([
                to_f32(inv_mass.x),
                to_f32(inv_mass.y),
                to_f32(inv_mass.z),
                0.0,
            ]);
            self.bodies
                .push([to_f32(ii[0]), to_f32(ii[1]), to_f32(ii[2]), 0.0]);
            self.bodies
                .push([to_f32(ii[1]), to_f32(ii[3]), to_f32(ii[4]), 0.0]);
            self.bodies
                .push([to_f32(ii[2]), to_f32(ii[4]), to_f32(ii[5]), 0.0]);
        }

        self.geo.clear();
        self.ids.clear();
        self.impulse.clear();
        for point in &contacts.points {
            self.geo.push([
                to_f32(point.normal.x),
                to_f32(point.normal.y),
                to_f32(point.normal.z),
                to_f32(point.inv_mass),
            ]);
            self.geo.push([
                to_f32(point.arm_a.x),
                to_f32(point.arm_a.y),
                to_f32(point.arm_a.z),
                0.0,
            ]);
            self.geo.push([
                to_f32(point.arm_b.x),
                to_f32(point.arm_b.y),
                to_f32(point.arm_b.z),
                0.0,
            ]);
            self.geo.push([to_f32(point.bias), 0.0, 0.0, 0.0]);
            self.ids.push([point.body_a, point.body_b]);
            self.impulse.push([0.0, 0.0, 0.0, 0.0]);
        }

        self.offsets.clear();
        self.offsets.extend_from_slice(&contacts.csr_offsets);
        self.entries.clear();
        self.entries
            .extend(contacts.csr_entries.iter().map(|&(p, side)| [p, side]));

        // ── 2. Grow the buffers if needed, then upload ──
        let body_bytes = (self.bodies.len() * 16) as u64;
        let geo_bytes = (self.geo.len() * 16) as u64;
        let id_bytes = (self.ids.len() * 8) as u64;
        let impulse_bytes = (self.impulse.len() * 16) as u64;
        let offset_bytes = (self.offsets.len() * 4) as u64;
        let entry_bytes = (self.entries.len() * 8) as u64;

        let mut reallocated = false;
        reallocated |= self.body_data.ensure(device, "rigid bodies", body_bytes);
        reallocated |= self
            .point_geo
            .ensure(device, "rigid contact geo", geo_bytes);
        reallocated |= self.point_ids.ensure(device, "rigid contact ids", id_bytes);
        reallocated |= self
            .point_impulse
            .ensure(device, "rigid contact impulses", impulse_bytes);
        reallocated |= self
            .csr_offsets
            .ensure(device, "rigid csr offsets", offset_bytes);
        reallocated |= self
            .csr_entries
            .ensure(device, "rigid csr entries", entry_bytes);
        if self.staging.capacity < body_bytes {
            self.staging = staging_buffer(device, body_bytes);
            // Readback only: the staging buffer is not part of the bind group.
        }
        if reallocated || self.bind_group.is_none() {
            self.bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rigid contact relaxation"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.params.as_entire_binding(),
                    },
                    bind(1, &self.body_data),
                    bind(2, &self.point_geo),
                    bind(3, &self.point_ids),
                    bind(4, &self.point_impulse),
                    bind(5, &self.csr_offsets),
                    bind(6, &self.csr_entries),
                ],
            }));
        }

        queue.write_buffer(
            &self.params,
            0,
            bytemuck::cast_slice(&[
                point_count as u32,
                body_count as u32,
                to_f32(omega).to_bits(),
                0u32,
            ]),
        );
        queue.write_buffer(
            &self.body_data.buffer,
            0,
            bytemuck::cast_slice(&self.bodies),
        );
        queue.write_buffer(&self.point_geo.buffer, 0, bytemuck::cast_slice(&self.geo));
        queue.write_buffer(&self.point_ids.buffer, 0, bytemuck::cast_slice(&self.ids));
        queue.write_buffer(
            &self.point_impulse.buffer,
            0,
            bytemuck::cast_slice(&self.impulse),
        );
        queue.write_buffer(
            &self.csr_offsets.buffer,
            0,
            bytemuck::cast_slice(&self.offsets),
        );
        queue.write_buffer(
            &self.csr_entries.buffer,
            0,
            bytemuck::cast_slice(&self.entries),
        );

        // ── 3. Dispatch both passes `iterations` times ──
        let dispatch_started = std::time::Instant::now();
        let bind_group = self
            .bind_group
            .as_ref()
            .ok_or_else(|| GpuUnavailable::DeviceLost("missing bind group".into()))?;
        let point_groups = (point_count as u32).div_ceil(WORKGROUP_SIZE);
        let body_groups = (body_count as u32).div_ceil(WORKGROUP_SIZE);
        let mut encoder =
            self.runtime
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("rigid contact relaxation"),
                });
        // One compute pass for the whole sweep: WebGPU orders and barriers the storage
        // accesses of consecutive dispatches inside a pass, and a single pass costs one
        // pipeline bind instead of two per iteration.
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rigid contact relaxation"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, bind_group, &[]);
            for _ in 0..iterations {
                pass.set_pipeline(&self.solve_points);
                pass.dispatch_workgroups(point_groups, 1, 1);
                pass.set_pipeline(&self.scatter_bodies);
                pass.dispatch_workgroups(body_groups, 1, 1);
            }
        }
        encoder.copy_buffer_to_buffer(
            &self.body_data.buffer,
            0,
            &self.staging.buffer,
            0,
            body_bytes,
        );
        self.runtime.queue.submit(Some(encoder.finish()));

        // ── 4. Read the velocities back ──
        let submitted = dispatch_started.elapsed();
        let readback_started = std::time::Instant::now();
        let data = self.read_back(body_bytes)?;
        if std::env::var_os("RAPIER_GPU_TRACE").is_some() {
            eprintln!(
                "[rapier::gpu] rigid relax: {point_count} points, {body_count} bodies, \
                 {iterations} iters — submit {:.3} ms, readback {:.3} ms",
                submitted.as_secs_f64() * 1.0e3,
                readback_started.elapsed().as_secs_f64() * 1.0e3,
            );
        }
        let words: &[[f32; 4]] = bytemuck::cast_slice(&data);
        for slot in 0..body_count {
            let linear = words[slot * BODY_STRIDE];
            let angular = words[slot * BODY_STRIDE + 1];
            bodies.set(
                slot,
                crate::math::Vector::new(linear[0] as Real, linear[1] as Real, linear[2] as Real),
                crate::math::Vector::new(
                    angular[0] as Real,
                    angular[1] as Real,
                    angular[2] as Real,
                ),
            );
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
