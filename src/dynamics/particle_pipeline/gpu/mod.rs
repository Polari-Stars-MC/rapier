//! wgpu compute backend (`gpu` feature).
//!
//! The device runs the *same* stages as the CPU one — neighbour gather, density,
//! force — over the same SoA buffers, and hands the per-particle accumulators back
//! for the shared integration epilogue:
//!
//! ```text
//! CPU: grid build + cell-ordered reorder (cheap, deterministic)
//!        │  upload  pos/mass, vel, 27-cell neighbourhood, bucket offsets
//!        ▼
//! GPU: gather → density → force         (the O(n·k) half of the step)
//!        │  download  rho, pressure, pressure-force, viscosity, centroid
//!        ▼
//! CPU: epilogue + semi-implicit Euler   (shared with the CPU backend)
//! ```
//!
//! Splitting the step there has a precise reason: the *cost* lives in the pair
//! kernels, and everything they need is a flat array plus an index table, which is
//! exactly what a storage buffer is good at. The bookkeeping that wants random
//! access and dynamic allocation (hashing particles into cells, prefix sums) stays
//! on the CPU where it is a few microseconds and stays deterministic.
//!
//! The device is reached through [`wgpu`], i.e. Vulkan / DX12 / Metal / GL, which is
//! how one binary reaches every GPU on the market (see [`super::config`] for the
//! vendor matrix). The adapter is chosen with [`GpuConfig`], and every failure —
//! no adapter, lost device, unsupported limits, a working set beyond the budget —
//! demotes the pipeline to the CPU rather than aborting the simulation. See
//! [`runtime`] for the probing half and [`kernel`] for the shaders.

mod kernel;
// Shared with the rigid-body contact relaxation (`crate::dynamics::rigid_gpu`): one
// adapter-selection policy and one device-description path for the whole crate.
pub(crate) mod runtime;

use alloc::format;

use std::sync::{Arc, Mutex};

use crate::alloc_prelude::*;
use crate::math::Real;

use super::config::{DeviceClass, GpuConfig, GpuInfo, GpuUnavailable, PipelineLimits};
use super::grid::Grid;
use super::passes::PairOutput;
use super::simd::KernelCoefficients;
use super::soa::SoaParticles;

use kernel::KernelParams;
use runtime::WORKGROUP_SIZE;

/// Neighbour cells a particle can touch (3×3×3).
const NEIGHBOR_CELLS: usize = 27;

/// One device buffer plus the capacity it was allocated with.
struct Buffer {
    buffer: wgpu::Buffer,
    capacity: u64,
}

impl Buffer {
    fn new(device: &wgpu::Device, label: &str, usage: wgpu::BufferUsages, bytes: u64) -> Self {
        Self {
            buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes.max(4),
                usage,
                mapped_at_creation: false,
            }),
            capacity: bytes.max(4),
        }
    }

    /// Grow to `bytes` if needed (never shrinks), then return the buffer.
    fn ensure(
        &mut self,
        device: &wgpu::Device,
        label: &str,
        usage: wgpu::BufferUsages,
        bytes: u64,
    ) {
        if bytes > self.capacity {
            let grown = (bytes.next_power_of_two()).max(64);
            self.buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: grown,
                usage,
                mapped_at_creation: false,
            });
            self.capacity = grown;
        }
    }

    fn upload(&self, queue: &wgpu::Queue, bytes: &[u8]) {
        if !bytes.is_empty() {
            queue.write_buffer(&self.buffer, 0, bytes);
        }
    }

    /// The whole buffer as a bind-group entry.
    fn binding(&self) -> wgpu::BindingResource<'_> {
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &self.buffer,
            offset: 0,
            size: None,
        })
    }
}

/// Shorthand for [`Buffer::binding`].
fn bind(buffer: &Buffer) -> wgpu::BindingResource<'_> {
    buffer.binding()
}

/// The three compute pipelines of the backend.
struct Pipelines {
    gather: wgpu::ComputePipeline,
    density: wgpu::ComputePipeline,
    force: wgpu::ComputePipeline,
    gather_layout: wgpu::BindGroupLayout,
    density_layout: wgpu::BindGroupLayout,
    force_layout: wgpu::BindGroupLayout,
}

impl Pipelines {
    fn new(device: &wgpu::Device) -> Self {
        fn storage(device: &wgpu::Device, label: &str, slots: &[bool]) -> wgpu::BindGroupLayout {
            let entries: Vec<wgpu::BindGroupLayoutEntry> = (0..slots.len())
                .map(|binding| wgpu::BindGroupLayoutEntry {
                    binding: binding as u32,
                    // Binding 0 of every layout is the uniform parameter block.
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: if binding == 0 {
                        wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        }
                    } else {
                        wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage {
                                read_only: slots[binding],
                            },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        }
                    },
                    count: None,
                })
                .collect();
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries: &entries,
            })
        }

        fn pipeline(
            device: &wgpu::Device,
            label: &str,
            source: &str,
            layout: &wgpu::BindGroupLayout,
        ) -> wgpu::ComputePipeline {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            })
        }

        // One boolean per binding after the uniform: `true` = read-only storage.
        let gather_layout = storage(
            device,
            "particle gather layout",
            &[false, true, true, true, false, true, false],
        );
        let density_layout = storage(
            device,
            "particle density layout",
            &[false, true, true, true, false, true],
        );
        let force_layout = storage(
            device,
            "particle force layout",
            &[false, true, true, true, true, true, true, false],
        );

        let gather = pipeline(
            device,
            "particle gather",
            kernel::GATHER_WGSL,
            &gather_layout,
        );
        let density = pipeline(
            device,
            "particle density",
            kernel::DENSITY_WGSL,
            &density_layout,
        );
        let force = pipeline(device, "particle force", kernel::FORCE_WGSL, &force_layout);
        Self {
            gather,
            density,
            force,
            gather_layout,
            density_layout,
            force_layout,
        }
    }
}

/// The GPU device plus the per-step buffers.
pub struct GpuParticleBackend {
    runtime: runtime::Runtime,
    pipelines: Pipelines,
    /// Uniform parameters.
    params: Buffer,
    // ── per-step storage ──
    pos_mass: Buffer,
    vel: Buffer,
    rho_pres: Buffer,
    cells: Buffer,
    offsets: Buffer,
    neighbors: Buffer,
    bucket_len: Buffer,
    out: Buffer,
    cell_starts: Buffer,
    /// Read-back staging buffers.
    staging_a: Buffer,
    staging_b: Buffer,
    /// Scratch, reused every step.
    cells_host: Vec<u32>,
    offsets_host: Vec<u32>,
    /// Per-cell 27-entry neighbourhood table (built once per step, then copied into
    /// `cells_host` for every particle of the cell).
    cell_table: Vec<u32>,
    /// Per-cell bucket reservation (the same upper bound for every particle of the
    /// cell).
    cell_bounds: Vec<u32>,
    params_host: KernelParams,
}

impl GpuParticleBackend {
    /// Return the initialised backend, creating it on first use.
    ///
    /// The policy check is the first thing that happens: with
    /// [`GpuMode::Off`](super::super::config::GpuMode::Off), a latched
    /// [`disable_gpu_globally`](super::super::config::disable_gpu_globally) or
    /// `RAPIER_GPU`, this returns [`GpuUnavailable::Disabled`] without creating a
    /// `wgpu::Instance`, i.e. without loading a single device driver.
    pub(crate) fn get_or_init(
        slot: &mut Option<Arc<Mutex<GpuParticleBackend>>>,
        config: &GpuConfig,
        _particle_count: usize,
    ) -> Result<GpuInfo, GpuUnavailable> {
        if !config.gpu_allowed() {
            return Err(GpuUnavailable::Disabled);
        }
        if let Some(backend) = slot.as_ref() {
            return Ok(backend.lock().unwrap().info().clone());
        }
        let backend = Self::create(config)?;
        let info = backend.info().clone();
        *slot = Some(Arc::new(Mutex::new(backend)));
        Ok(info)
    }

    /// Open the device and build the pipelines.
    fn create(config: &GpuConfig) -> Result<Self, GpuUnavailable> {
        let runtime = runtime::Runtime::probe(config)?;
        let device = &runtime.device;
        let storage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let staging = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;
        let pipelines = Pipelines::new(device);
        Ok(Self {
            pipelines,
            params: Buffer::new(
                device,
                "particle params",
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                core::mem::size_of::<KernelParams>() as u64,
            ),
            pos_mass: Buffer::new(device, "particle pos/mass", storage, 4),
            vel: Buffer::new(device, "particle vel", storage, 4),
            rho_pres: Buffer::new(device, "particle rho/pressure", storage, 4),
            cells: Buffer::new(device, "particle neighbour cells", storage, 4),
            offsets: Buffer::new(device, "particle bucket offsets", storage, 4),
            neighbors: Buffer::new(device, "particle neighbour buckets", storage, 4),
            bucket_len: Buffer::new(device, "particle bucket lengths", storage, 4),
            out: Buffer::new(device, "particle pair accumulators", storage, 4),
            cell_starts: Buffer::new(device, "cell starts", storage, 4),
            staging_a: Buffer::new(device, "particle readback a", staging, 4),
            staging_b: Buffer::new(device, "particle readback b", staging, 4),
            cells_host: Vec::new(),
            offsets_host: Vec::new(),
            cell_table: Vec::new(),
            cell_bounds: Vec::new(),
            params_host: KernelParams::default(),
            runtime,
        })
    }

    /// Identity of the device.
    pub fn info(&self) -> &GpuInfo {
        &self.runtime.info
    }

    /// The device class, for statistics.
    pub fn class(&self) -> DeviceClass {
        self.runtime.info.class
    }

    /// Run the pair stage on the device.
    ///
    /// `cloud` must already be in cell-slot order (the pipeline builds the grid and
    /// reorders before calling this), so that a cell's slot range indexes the SoA
    /// arrays directly.
    // The host packs `Real` into the `f32` the kernels run on. In an `f32` build
    // those casts are no-ops, which clippy reports; the `f64` build needs them.
    #[allow(clippy::unnecessary_cast)]
    pub(crate) fn run_step(
        &mut self,
        cloud: &mut SoaParticles,
        grid: &Grid,
        coefficients: &KernelCoefficients,
        limits: &PipelineLimits,
    ) -> Result<PairOutput, GpuUnavailable> {
        let n = cloud.len();
        if n == 0 {
            return Ok(PairOutput::with_len(0));
        }
        if grid.table_size() == 0 {
            // Every particle is non-finite or the cloud is a single point: the
            // gather has nothing to walk. Fall back to the CPU path, which handles
            // the degenerate grid.
            return Err(GpuUnavailable::BudgetExceeded(
                "the spatial grid is empty for this step".into(),
            ));
        }

        // Opt-in stage timings (`RAPIER_GPU_TRACE=1`), to diagnose a device that is
        // unexpectedly slower than the CPU on the user's machine.
        let trace = Self::trace_enabled();
        let started = std::time::Instant::now();

        // ── 1. CPU planning: neighbourhood table + bucket reservation ────────
        let bucket_total = self.plan_buckets(cloud, grid, limits)?;
        let planned = started.elapsed();

        // ── 2. Upload ───────────────────────────────────────────────────────
        let device = &self.runtime.device;
        let queue = &self.runtime.queue;
        let storage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;

        let mut pos_mass: Vec<[f32; 4]> = Vec::with_capacity(n);
        let mut vel: Vec<[f32; 4]> = Vec::with_capacity(n);
        for slot in 0..n {
            let p = cloud.pos.get(slot);
            let v = cloud.vel.get(slot);
            pos_mass.push([
                p.x as f32,
                p.y as f32,
                p.z as f32,
                cloud.mass.as_slice()[slot] as f32,
            ]);
            vel.push([v.x as f32, v.y as f32, v.z as f32, 0.0]);
        }

        self.pos_mass
            .ensure(device, "particle pos/mass", storage, (n * 16) as u64);
        self.vel
            .ensure(device, "particle vel", storage, (n * 16) as u64);
        self.rho_pres
            .ensure(device, "particle rho/pressure", storage, (n * 16) as u64);
        self.cells.ensure(
            device,
            "particle neighbour cells",
            storage,
            (self.cells_host.len() * 4) as u64,
        );
        self.offsets.ensure(
            device,
            "particle bucket offsets",
            storage,
            ((n + 1) * 4) as u64,
        );
        self.neighbors.ensure(
            device,
            "particle neighbour buckets",
            storage,
            (bucket_total.max(1) * 4) as u64,
        );
        self.bucket_len
            .ensure(device, "particle bucket lengths", storage, (n * 4) as u64);
        self.out.ensure(
            device,
            "particle pair accumulators",
            storage,
            (n * kernel::OUT_STRIDE * 16) as u64,
        );
        self.cell_starts.ensure(
            device,
            "cell starts",
            storage,
            ((grid.table_size() + 1) * 4) as u64,
        );

        self.pos_mass.upload(queue, bytemuck::cast_slice(&pos_mass));
        self.vel.upload(queue, bytemuck::cast_slice(&vel));
        self.cells
            .upload(queue, bytemuck::cast_slice(&self.cells_host));
        self.offsets
            .upload(queue, bytemuck::cast_slice(&self.offsets_host));
        self.cell_starts
            .upload(queue, bytemuck::cast_slice(grid.starts()));
        // A stale length would make the read passes walk another step's bucket, so
        // the array is cleared on every step (the gather overwrites it anyway).
        self.bucket_len
            .upload(queue, bytemuck::cast_slice(&vec![0u32; n]));

        self.params_host = KernelParams {
            h: coefficients.h as f32,
            h2: coefficients.h2 as f32,
            poly6_k: coefficients.poly6_k as f32,
            spiky_k: coefficients.spiky_k as f32,
            visc_k: coefficients.visc_k as f32,
            gas_constant: coefficients.gas_constant as f32,
            rest_density: coefficients.rest_density as f32,
            count: n as u32,
            coincident_epsilon: 1.0e-18,
            pad: [0.0; 3],
        };
        self.params
            .upload(queue, bytemuck::bytes_of(&self.params_host));

        // ── 3. Bind groups + dispatches ─────────────────────────────────────
        let uniform = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &self.params.buffer,
            offset: 0,
            size: None,
        });

        let gather_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("particle gather bind group"),
            layout: &self.pipelines.gather_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.clone(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: bind(&self.pos_mass),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: bind(&self.cells),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: bind(&self.offsets),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: bind(&self.neighbors),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: bind(&self.cell_starts),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: bind(&self.bucket_len),
                },
            ],
        });
        let density_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("particle density bind group"),
            layout: &self.pipelines.density_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.clone(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: bind(&self.pos_mass),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: bind(&self.offsets),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: bind(&self.neighbors),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: bind(&self.rho_pres),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: bind(&self.bucket_len),
                },
            ],
        });
        let force_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("particle force bind group"),
            layout: &self.pipelines.force_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform,
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: bind(&self.pos_mass),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: bind(&self.vel),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: bind(&self.rho_pres),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: bind(&self.offsets),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: bind(&self.neighbors),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: bind(&self.bucket_len),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: bind(&self.out),
                },
            ],
        });

        let groups = (n as u32).div_ceil(WORKGROUP_SIZE);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("particle pipeline"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("particle gather"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipelines.gather);
            pass.set_bind_group(0, &gather_bind, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("particle density"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipelines.density);
            pass.set_bind_group(0, &density_bind, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("particle force"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipelines.force);
            pass.set_bind_group(0, &force_bind, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }

        // ── 4. Read back rho/pressure and the pair accumulators ─────────────
        let rho_bytes = (n * 16) as u64;
        let out_bytes = (n * kernel::OUT_STRIDE * 16) as u64;
        self.staging_a.ensure(
            device,
            "particle readback a",
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            rho_bytes,
        );
        self.staging_b.ensure(
            device,
            "particle readback b",
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            out_bytes,
        );
        encoder.copy_buffer_to_buffer(
            &self.rho_pres.buffer,
            0,
            &self.staging_a.buffer,
            0,
            rho_bytes,
        );
        encoder.copy_buffer_to_buffer(&self.out.buffer, 0, &self.staging_b.buffer, 0, out_bytes);
        let uploaded = started.elapsed();
        queue.submit(Some(encoder.finish()));

        let rho_map = self.read_back(&self.staging_a, rho_bytes)?;
        let out_map = self.read_back(&self.staging_b, out_bytes)?;

        // ── 5. Unpack ───────────────────────────────────────────────────────
        let rho: &[[f32; 4]] = bytemuck::cast_slice(&rho_map);
        let acc: &[[f32; 4]] = bytemuck::cast_slice(&out_map);
        let mut output = PairOutput::with_len(n);
        for slot in 0..n {
            cloud.density.as_mut_slice()[slot] = rho[slot][0] as Real;
            cloud.pressure.as_mut_slice()[slot] = rho[slot][1] as Real;
            let pressure = acc[slot * kernel::OUT_STRIDE];
            let viscosity = acc[slot * kernel::OUT_STRIDE + 1];
            let centroid = acc[slot * kernel::OUT_STRIDE + 2];
            output.pressure_x[slot] = pressure[0] as Real;
            output.pressure_y[slot] = pressure[1] as Real;
            output.pressure_z[slot] = pressure[2] as Real;
            output.neighbors[slot] = pressure[3] as Real;
            output.viscosity_x[slot] = viscosity[0] as Real;
            output.viscosity_y[slot] = viscosity[1] as Real;
            output.viscosity_z[slot] = viscosity[2] as Real;
            output.centroid_x[slot] = centroid[0] as Real;
            output.centroid_y[slot] = centroid[1] as Real;
            output.centroid_z[slot] = centroid[2] as Real;
        }
        if trace {
            let total = started.elapsed();
            log::debug!(
                target: "rapier::gpu",
                "gpu step n={} plan={:.3}ms upload={:.3}ms total={:.3}ms buckets={}",
                n,
                planned.as_secs_f64() * 1.0e3,
                (uploaded - planned).as_secs_f64() * 1.0e3,
                total.as_secs_f64() * 1.0e3,
                bucket_total,
            );
        }
        Ok(output)
    }

    /// Whether per-stage GPU timings were requested through `RAPIER_GPU_TRACE`.
    fn trace_enabled() -> bool {
        static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *TRACE.get_or_init(|| {
            std::env::var_os("RAPIER_GPU_TRACE").is_some_and(|value| {
                let value = value.to_string_lossy();
                !matches!(
                    value.trim().to_ascii_lowercase().as_str(),
                    "" | "0" | "false" | "off" | "no"
                )
            })
        })
    }

    /// Copy a staging buffer into a host `Vec`, leaving the buffer unmapped again.
    fn read_back(&self, staging: &Buffer, bytes: u64) -> Result<Vec<u8>, GpuUnavailable> {
        let slice = staging.buffer.slice(0..bytes);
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
        staging.buffer.unmap();
        Ok(data)
    }

    /// Build the 27-cell neighbourhood table and the bucket reservation of every
    /// particle, and return the number of reserved bucket slots.
    ///
    /// The reservation is an exact upper bound: a particle can only push one pair
    /// per particle of its 27-cell neighbourhood, so
    /// `bound_i = sum(occupancy of the 27 cells)`. Reserving exactly that keeps the
    /// buckets compact and makes the gather pass atomic-free.
    ///
    /// The table is derived **per cell**, not per particle: the cloud arriving here
    /// is in cell-slot order, so every particle of a cell shares one neighbourhood
    /// list and one bound. That turns the planning from
    /// `n × 27` hash lookups into `occupied_cells × 27`, which is what keeps this
    /// host-side pass cheap next to the dispatches it feeds.
    fn plan_buckets(
        &mut self,
        cloud: &SoaParticles,
        grid: &Grid,
        limits: &PipelineLimits,
    ) -> Result<usize, GpuUnavailable> {
        let n = cloud.len();
        let cells = grid.table_size();
        self.cells_host.clear();
        self.cells_host.resize(n * (NEIGHBOR_CELLS + 1), u32::MAX);
        self.offsets_host.clear();
        self.offsets_host.resize(n + 1, 0);
        self.cell_table.clear();
        self.cell_table.resize(cells * NEIGHBOR_CELLS, u32::MAX);
        self.cell_bounds.clear();
        self.cell_bounds.resize(cells, 0);

        let starts = grid.starts();
        let mut slots: Vec<u32> = Vec::with_capacity(NEIGHBOR_CELLS);
        for cell_slot in 0..cells {
            let range = grid.slot_range(cell_slot as u32);
            if range.is_empty() {
                continue;
            }
            // The first particle of the range *is* in this cell (cell-slot order).
            let cell = grid.cell_of(cloud.pos.get(range.start as usize));
            grid.neighborhood_slots(cell, &mut slots);
            let table =
                &mut self.cell_table[cell_slot * NEIGHBOR_CELLS..(cell_slot + 1) * NEIGHBOR_CELLS];
            let mut bound: u32 = 0;
            for (k, &neighbor) in slots.iter().enumerate() {
                table[k] = neighbor;
                let start = starts[neighbor as usize];
                let end = starts[neighbor as usize + 1];
                bound += end - start;
            }
            self.cell_bounds[cell_slot] = bound;
        }

        let mut total: u64 = 0;
        for cell_slot in 0..cells {
            let range = grid.slot_range(cell_slot as u32);
            if range.is_empty() {
                continue;
            }
            let table =
                &self.cell_table[cell_slot * NEIGHBOR_CELLS..(cell_slot + 1) * NEIGHBOR_CELLS];
            let bound = self.cell_bounds[cell_slot] as u64;
            for slot in range {
                let base = slot as usize * (NEIGHBOR_CELLS + 1);
                self.cells_host[base..base + NEIGHBOR_CELLS].copy_from_slice(table);
                total += bound;
                self.offsets_host[slot as usize + 1] = total as u32;
            }
        }

        // The budget protects both the device allocation and the 32-bit indices.
        let budget = if limits.max_pairs == 0 {
            u32::MAX as u64
        } else {
            limits.max_pairs as u64
        };
        if total > budget {
            return Err(GpuUnavailable::BudgetExceeded(format!(
                "{total} neighbour slots exceed the budget of {budget} (max_pairs); \
                 the cloud is too dense for the gpu bucket layout"
            )));
        }
        Ok(total as usize)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use super::super::config::{GpuConfig, GpuMode, GpuUnavailable, PipelineLimits};
    use super::super::grid::Grid;
    use super::super::passes::{self, PassStats};
    use super::super::simd::KernelCoefficients;
    use super::super::soa::SoaParticles;
    use crate::math::{Real, Vector};

    /// A dense cloud: every particle has ~30 neighbours inside `h = 1`.
    fn cloud(n: usize) -> SoaParticles {
        let mut cloud = SoaParticles::with_len(n);
        let side = (n as Real).cbrt().ceil().max(1.0) as usize;
        for i in 0..n {
            let x = (i % side) as Real * 0.25;
            let y = ((i / side) % side) as Real * 0.25;
            let z = (i / (side * side)) as Real * 0.25;
            cloud.pos.set(i, Vector::new(x, y, z));
            cloud.vel.set(i, Vector::new(0.1 * x, -0.1 * y, 0.05 * z));
            cloud.mass.as_mut_slice()[i] = 1.0;
        }
        cloud
    }

    /// Open a device, or `None` when this machine has no usable adapter (CI, a
    /// headless container, a driver-less VM). The GPU test then reports success
    /// without comparing anything — the CPU paths carry the coverage there.
    fn open(config: &GpuConfig) -> Option<GpuParticleBackend> {
        match GpuParticleBackend::create(config) {
            Ok(backend) => Some(backend),
            Err(GpuUnavailable::NoAdapter) | Err(GpuUnavailable::InitFailed(_)) => None,
            Err(other) => panic!("unexpected gpu error: {other}"),
        }
    }

    /// The configuration a GPU test needs: auto mode, and the `f32` kernels accepted
    /// even in the `f64` build.
    fn test_config() -> GpuConfig {
        GpuConfig {
            mode: GpuMode::Auto,
            allow_f32_on_f64: true,
            min_particles_for_gpu: 0,
            ..GpuConfig::default()
        }
    }

    #[test]
    fn off_never_touches_the_device() {
        // `probe` is the only door to a driver; a disabled config must not reach it.
        let config = GpuConfig::cpu_only();
        assert!(!config.gpu_allowed());
        let mut slot: Option<Arc<Mutex<GpuParticleBackend>>> = None;
        let result = GpuParticleBackend::get_or_init(&mut slot, &config, 100_000);
        assert_eq!(result.err(), Some(GpuUnavailable::Disabled));
        assert!(slot.is_none());
    }

    #[test]
    fn gpu_step_matches_the_cpu_step() {
        let Some(mut backend) = open(&test_config()) else {
            log::info!("no gpu adapter available: skipping the gpu/cpu comparison");
            return;
        };
        let coefficients = KernelCoefficients::new(1.0, 100.0, 200.0, 0.1, 0.0);
        let limits = PipelineLimits::default();
        let n = 200;

        // CPU reference.
        let mut cpu = cloud(n);
        let mut grid = Grid::new();
        let positions: Vec<Vector> = (0..n).map(|i| cpu.pos.get(i)).collect();
        grid.build(&positions, coefficients.h, &limits);
        let mut order = Vec::new();
        grid.scatter(&mut order);
        cpu.reorder(&order);
        let pairs = passes::build_pairs(&cpu, &grid, coefficients.h2);
        let mut cpu_stats = PassStats::default();
        passes::density_pass(&mut cpu, &pairs, &coefficients, &mut cpu_stats);
        let mut cpu_out = passes::PairOutput::with_len(n);
        passes::force_pass(
            &cpu,
            &pairs,
            &coefficients,
            &mut cpu_out,
            false,
            &mut cpu_stats,
        );

        // Device.
        let mut gpu = cloud(n);
        let gpu_out = backend
            .run_step(&mut gpu, &grid, &coefficients, &limits)
            .expect("the device must accept the same cloud the cpu handled");

        let tolerance = 1.0e-4;
        for slot in 0..n {
            let (rho_cpu, rho_gpu) = (cpu.density.as_slice()[slot], gpu.density.as_slice()[slot]);
            assert!(
                (rho_cpu - rho_gpu).abs() <= tolerance * rho_cpu.abs().max(1.0),
                "slot {slot}: density {rho_cpu} vs {rho_gpu}"
            );
            let (p_cpu, p_gpu) = (cpu.pressure.as_slice()[slot], gpu.pressure.as_slice()[slot]);
            assert!(
                (p_cpu - p_gpu).abs() <= tolerance * p_cpu.abs().max(1.0),
                "slot {slot}: pressure {p_cpu} vs {p_gpu}"
            );
            assert_eq!(
                cpu_out.neighbors[slot], gpu_out.neighbors[slot],
                "slot {slot}: neighbour count"
            );
            for (a, b) in [
                (cpu_out.pressure_x[slot], gpu_out.pressure_x[slot]),
                (cpu_out.pressure_y[slot], gpu_out.pressure_y[slot]),
                (cpu_out.pressure_z[slot], gpu_out.pressure_z[slot]),
                (cpu_out.viscosity_x[slot], gpu_out.viscosity_x[slot]),
                (cpu_out.viscosity_y[slot], gpu_out.viscosity_y[slot]),
                (cpu_out.viscosity_z[slot], gpu_out.viscosity_z[slot]),
            ] {
                assert!(
                    (a - b).abs() <= tolerance * a.abs().max(1.0),
                    "slot {slot}: force {a} vs {b}"
                );
            }
        }

        // And a second step on the same backend must give the same answer again:
        // the device state (buckets, offsets) is fully re-derived from the cloud.
        let mut again = cloud(n);
        let repeat = backend
            .run_step(&mut again, &grid, &coefficients, &limits)
            .expect("the second device step must succeed");
        for slot in 0..n {
            assert_eq!(
                gpu_out.pressure_x[slot], repeat.pressure_x[slot],
                "slot {slot}: the device is not deterministic"
            );
        }
    }

    #[test]
    fn a_cloud_beyond_the_pair_budget_is_refused_not_crashed() {
        let Some(mut backend) = open(&test_config()) else {
            log::info!("no gpu adapter available: skipping the budget test");
            return;
        };
        let coefficients = KernelCoefficients::new(1.0, 100.0, 200.0, 0.0, 0.0);
        // One bucket slot of budget against a cloud that needs thousands.
        let limits = PipelineLimits {
            max_pairs: 1,
            ..PipelineLimits::default()
        };
        let mut cloud = cloud(64);
        let mut grid = Grid::new();
        let positions: Vec<Vector> = (0..64).map(|i| cloud.pos.get(i)).collect();
        grid.build(&positions, coefficients.h, &limits);
        let mut order = Vec::new();
        grid.scatter(&mut order);
        cloud.reorder(&order);
        match backend.run_step(&mut cloud, &grid, &coefficients, &limits) {
            Err(GpuUnavailable::BudgetExceeded(_)) => {}
            other => panic!("expected a budget refusal, got {other:?}"),
        }
    }
}
