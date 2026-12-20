use bytemuck::{Pod, Zeroable};
use glam::{Quat, Vec3};
use rand::Rng;
use std::{
    cell::RefCell,
    path::{Path, PathBuf},
    sync::Arc,
    time,
};
use worse_core::{
    log::{self, LogConfig, error, info},
    window::{Event, Window, WindowDesc},
};
use worse_render::{self as render, DescriptorIndex, Image, ImageCreateFlags};
use worse_rhi::core::{self as rhi, BufferSlice, TargetView};
use worse_shader_compiler as compile;

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;
const SWAPCHAIN_IMAGE_COUNT: u32 = 2;
const FRAMES_IN_FLIGHT: u32 = 1;
const PARTICLE_COUNT: usize = 1024;
const CAMERA_MOVE_STEP: f32 = 0.25;
const CAMERA_FOV_STEP: f32 = 5.0_f32.to_radians();
const CAMERA_CLIP_STEP: f32 = 0.1;

fn main() {
    run(None);
}

#[test]
#[ignore = "opens a Vulkan window and renders four frames"]
fn deferred_descriptors() {
    run(Some(4));
}

fn run(frame_limit: Option<u64>) {
    let mut log_cfg = LogConfig::engine_preset();
    log_cfg.filter = "debug".to_string();
    let _log_guard = log::init(log_cfg).unwrap();
    let window = Arc::new(Window::new(&WindowDesc::default().initial_size(WIDTH, HEIGHT)).unwrap());

    let render_device = render::Device::with_resource_managers(
        rhi::InstanceCreateOptions::default()
            .enable_debug(true)
            .window(Box::new(window.clone())),
        rhi::DeviceCreateOptions::default(),
        |core_device| render::ResourceManagers::new(core_device, 3),
    )
    .unwrap();
    let core_device = render_device.core_device();
    let completion_timeline = render_device.completion_timeline();
    let root_allocator = RootBumpAllocator::new(512, &render_device);
    let gbuffer_allocator = GBufferImageAllocator::new(256 * 1024 * 1024, &render_device);
    let mut frame_signal_value: u64 = 0;

    let mut compile_service = compile::CompileService::new().unwrap();
    let simulation_pipeline = make_simulation_pipeline(core_device, &mut compile_service);
    let gbuffer_pipeline = make_gbuffer_pipeline(core_device, &mut compile_service);
    let shading_pipeline = make_shading_pipeline(core_device, &mut compile_service);

    let simulation_buffer = make_simulation_buffer(&render_device);

    let mut swapchain = rhi::Swapchain::new(
        core_device,
        rhi::SwapchainCreateOptions::default_with_count(SWAPCHAIN_IMAGE_COUNT, FRAMES_IN_FLIGHT),
    )
    .expect("failed to create swapchain");

    let main_queue = core_device.main_queue();
    let mut cmd_frame = rhi::CmdFrame::new(main_queue, "cmd_frame");

    let mut previous_time = time::Instant::now();
    let mut camera = CameraSettings::default();
    info!("Controls: WASD move, Q/E move vertically, +/- adjust FOV, J/K adjust near, N/M adjust far, R reset");

    let mut running = true;
    while running && frame_limit.is_none_or(|limit| frame_signal_value < limit) {
        for event in window.pump_events() {
            match event {
                Event::CloseRequested => running = false,
                Event::Char(character) => camera.handle_char(character),
                _ => {}
            }
        }

        let window_extent = rhi::Extent2D {
            width: window.width(),
            height: window.height(),
        };

        let swapchain_frame = match swapchain.begin_frame(completion_timeline, window_extent) {
            Ok(Some(frame)) => frame,
            Ok(None) => {
                continue; // Nothing to render
            }
            Err(err) => {
                error!("failed to begin frame: {err}");
                continue;
            }
        };

        let current_time = time::Instant::now();
        let delta_seconds = current_time.duration_since(previous_time).as_secs_f32();
        previous_time = current_time;

        let active_cmd_frame = cmd_frame.wait_and_reset().begin();

        // The previous frame has finished. Destroy its placed images before
        // resetting their shared memory block and reusing the three heap slots.
        render_device.collect_completed_releases();
        root_allocator.reset();
        gbuffer_allocator.reset();

        frame_signal_value += 1;
        let frame_complete = completion_timeline.sync_point(frame_signal_value, rhi::StageFlags::ALL_COMMANDS);
        let encoder = active_cmd_frame.bump_encoder();
        let gbuffer = GBuffer::create(&encoder, window_extent, &gbuffer_allocator);
        encoder.bind_descriptor_heap(render_device.image_heap_binding());

        encoder.barrier(
            rhi::StageFlags::MESH,
            rhi::AccessFlags::SHADER_READ,
            rhi::StageFlags::COMPUTE,
            rhi::AccessFlags::SHADER_WRITE,
        );
        simulation_pass(
            &encoder,
            &simulation_pipeline,
            &root_allocator,
            simulation_buffer.raw(),
            delta_seconds,
        );
        encoder.barrier(
            rhi::StageFlags::COMPUTE,
            rhi::AccessFlags::SHADER_WRITE,
            rhi::StageFlags::MESH,
            rhi::AccessFlags::SHADER_READ,
        );
        gbuffer_pass(
            &encoder,
            &gbuffer_pipeline,
            &gbuffer,
            &root_allocator,
            simulation_buffer.raw(),
            &camera,
        );
        encoder.barrier(
            rhi::StageFlags::COLOR_OUTPUT | rhi::StageFlags::DEPTH_STENCIL_TEST,
            rhi::AccessFlags::COLOR_WRITE | rhi::AccessFlags::DPETH_STENICL_WRITE,
            rhi::StageFlags::FRAGMENT,
            rhi::AccessFlags::SHADER_READ,
        );
        encoder.swapchain_frame_acquisition_barrier(&swapchain_frame);
        shading_pass(
            &encoder,
            &shading_pipeline,
            &gbuffer,
            &swapchain_frame,
            &root_allocator,
            &camera,
        );
        encoder.swapchain_frame_presentation_barrier(&swapchain_frame);

        active_cmd_frame.batch(
            [encoder.finish()],
            [swapchain_frame.acquisition_wait()],
            [swapchain_frame.presentation_signal(), frame_complete],
        );
        cmd_frame = active_cmd_frame.end_and_submit(frame_complete);
        // Include these views in the batch guarded by this frame's signal.
        drop(gbuffer);
        render_device.schedule_releases(frame_signal_value);
        swapchain
            .present(main_queue, swapchain_frame, frame_signal_value)
            .unwrap();
    }

    let _ = cmd_frame.wait_and_reset();
    swapchain.wait_last_blocking(completion_timeline);
    core_device.wait_idle_blocking();
    core_device.destroy_pipeline(gbuffer_pipeline);
    core_device.destroy_pipeline(simulation_pipeline);
    core_device.destroy_pipeline(shading_pipeline);
    drop(simulation_buffer);
    drop(root_allocator);
    render_device.schedule_releases(frame_signal_value);
    render_device.collect_completed_releases();
    swapchain.destroy();
    if let Some(limit) = frame_limit {
        assert_eq!(frame_signal_value, limit);
    }
}

fn make_simulation_pipeline(device: &rhi::Device, compile_service: &mut compile::CompileService) -> rhi::Pipeline {
    let cs_spirv = compile_program(
        compile_service,
        Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/assets/simulation.slang"),
        "compute_main",
        compile::Stage::Compute,
    );
    device
        .create_compute_pipeline(
            rhi::ShaderStage::new(&cs_spirv.words().unwrap(), "compute_main"),
            "simulation",
        )
        .unwrap()
}

fn make_gbuffer_pipeline(device: &rhi::Device, compile_service: &mut compile::CompileService) -> rhi::Pipeline {
    let [ms_spirv, fs_spirv] = compile_programs(
        compile_service,
        Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/assets/gbuffer.slang"),
        [
            compile::EntryPointRef::new("mesh_main", compile::Stage::Mesh),
            compile::EntryPointRef::new("fragment_main", compile::Stage::Fragment),
        ],
    );
    device
        .create_raster_pipeline(
            rhi::RasterPipelineDesc {
                primitive: rhi::PrimitiveStages::Mesh {
                    task: None,
                    mesh: rhi::ShaderStage::new(&ms_spirv.words().unwrap(), "mesh_main"),
                },
                fragment: rhi::ShaderStage::new(&fs_spirv.words().unwrap(), "fragment_main"),
                rasterizer: rhi::RasterizerState {
                    cull_mode: rhi::CullMode::Back,
                    front_face: rhi::FrontFace::CounterClockwise,
                    ..Default::default()
                },
                color_targets: &[
                    rhi::ColorTargetDesc::default_with_format(rhi::PixelFormat::RGBA8Unorm),
                    rhi::ColorTargetDesc::default_with_format(rhi::PixelFormat::RGBA16Float),
                ],
                depth_format: rhi::PixelFormat::D32Float,
                stencil_format: rhi::PixelFormat::Undefined,
            },
            "gbuffer",
        )
        .expect("failed to create pipeline")
}

fn make_shading_pipeline(device: &rhi::Device, compile_service: &mut compile::CompileService) -> rhi::Pipeline {
    let [vs_spirv, fs_spirv] = compile_programs(
        compile_service,
        Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/assets/deferred_shading.slang"),
        [
            compile::EntryPointRef::new("vertex_main", compile::Stage::Vertex),
            compile::EntryPointRef::new("fragment_main", compile::Stage::Fragment),
        ],
    );
    device
        .create_raster_pipeline(
            rhi::RasterPipelineDesc {
                primitive: rhi::PrimitiveStages::Vertex {
                    vertex: rhi::ShaderStage::new(&vs_spirv.words().unwrap(), "vertex_main"),
                },
                fragment: rhi::ShaderStage::new(&fs_spirv.words().unwrap(), "fragment_main"),
                rasterizer: rhi::RasterizerState { ..Default::default() },
                color_targets: &[rhi::ColorTargetDesc::default_with_format(rhi::PixelFormat::RGBA8Srgb)],
                depth_format: rhi::PixelFormat::Undefined,
                stencil_format: rhi::PixelFormat::Undefined,
            },
            "shading",
        )
        .expect("failed to create pipeline")
}

fn simulation_pass(
    enc: &rhi::CmdEncoder<'_, rhi::state::Active>,
    pipeline: &rhi::Pipeline,
    root_allocator: &RootBumpAllocator,
    buffer: &rhi::Buffer,
    delta_seconds: f32,
) {
    let _label = rhi::LabelScope::new(enc, "simulation", rhi::LabelColor::BLUE);
    enc.bind_pipeline(pipeline);
    let mut root = root_allocator.allocate();
    *root.as_mut() = SimulationRoot {
        particles: buffer.device_address,
        delta_seconds,
        _pad: 0.0,
    };
    enc.emit_root(&root);
    enc.dispatch(1, 1, 1);
}

fn gbuffer_pass(
    enc: &rhi::CmdEncoder<'_, rhi::state::Active>,
    pipeline: &rhi::Pipeline,
    gbuffer: &GBuffer,
    root_allocator: &RootBumpAllocator,
    simulation_buffer: &rhi::Buffer,
    camera: &CameraSettings,
) {
    let _label = rhi::LabelScope::new(enc, "gbuffer", rhi::LabelColor::CYAN);
    enc.begin_rendering(rhi::RenderingDesc {
        area: rhi::Rect2D {
            extent: gbuffer.extent,
            offset: rhi::Offset2D::default(),
        },
        colors: &[
            rhi::ColorTarget {
                view: gbuffer.albedo_target,
                load: rhi::LoadOp::Clear,
                store: rhi::StoreOp::Store,
                clear: rhi::ClearColor::EMPTY,
            },
            rhi::ColorTarget {
                view: gbuffer.normal_roughness_target,
                load: rhi::LoadOp::Clear,
                store: rhi::StoreOp::Store,
                clear: rhi::ClearColor::EMPTY,
            },
        ],
        depth: Some(rhi::DepthTarget {
            view: gbuffer.depth_target,
            load: rhi::LoadOp::Clear,
            store: rhi::StoreOp::Store,
            clear: 1.0,
        }),
        stencil: None,
    });
    enc.bind_pipeline(&pipeline);
    let aspect_ratio = gbuffer.extent.width.max(1) as f32 / gbuffer.extent.height.max(1) as f32;
    let view = glam::camera::rh::view::look_at_mat4(camera.position, camera.target, camera.up);
    let projection =
        glam::camera::rh::proj::vulkan::perspective(camera.vertical_fov, aspect_ratio, camera.near, camera.far);
    let orientation = Quat::IDENTITY;
    let view_projection = (projection * view).to_cols_array_2d();
    let mut root = root_allocator.allocate();
    *root.as_mut() = GBufferRoot {
        view_projection,
        orientation: [orientation.x, orientation.y, orientation.z, orientation.w],
        particles: simulation_buffer.device_address,
        _padding: [0; 2],
    };
    enc.emit_root(&root);
    enc.set_viewport(rhi::Viewport {
        width: gbuffer.extent.width as f32,
        height: gbuffer.extent.height as f32,
        min_depth: 0.0,
        max_depth: 1.0,
        ..Default::default()
    });
    enc.set_scissor(rhi::Rect2D {
        extent: gbuffer.extent,
        offset: rhi::Offset2D::default(),
    });
    enc.set_stencil(rhi::DepthStencilState {
        depth: rhi::DepthState {
            test: true,
            write: true,
            compare: rhi::CompareOp::Less,
            ..Default::default()
        },
        ..Default::default()
    });
    enc.draw_mesh(PARTICLE_COUNT as u32, 1, 1);
    enc.end_rendering();
}

fn shading_pass(
    enc: &rhi::CmdEncoder<'_, rhi::state::Active>,
    pipeline: &rhi::Pipeline,
    gbuffer: &GBuffer,
    swapchain_frame: &rhi::SwapchainFrame,
    root_allocator: &RootBumpAllocator,
    camera: &CameraSettings,
) {
    let _label = rhi::LabelScope::new(enc, "shading", rhi::LabelColor::GREEN);
    let extent = gbuffer.extent;
    enc.begin_rendering(rhi::RenderingDesc {
        area: rhi::Rect2D {
            extent,
            offset: rhi::Offset2D::default(),
        },
        colors: &[rhi::ColorTarget {
            view: TargetView::from_swapchain_frame(swapchain_frame),
            load: rhi::LoadOp::Clear,
            store: rhi::StoreOp::Store,
            clear: rhi::ClearColor::EMPTY,
        }],
        depth: None,
        stencil: None,
    });
    enc.bind_pipeline(&pipeline);
    let mut root = root_allocator.allocate();
    let aspect_ratio = extent.width.max(1) as f32 / extent.height.max(1) as f32;
    let tan_half_fov = (camera.vertical_fov * 0.5).tan();
    let forward = (camera.target - camera.position).normalize();
    let right = forward.cross(camera.up).normalize();
    let camera_up = right.cross(forward).normalize();
    *root.as_mut() = ShadingRoot {
        camera_position: [camera.position.x, camera.position.y, camera.position.z, 1.0],
        ray_center: [forward.x, forward.y, forward.z, 0.0],
        ray_horizontal: [
            right.x * tan_half_fov * aspect_ratio,
            right.y * tan_half_fov * aspect_ratio,
            right.z * tan_half_fov * aspect_ratio,
            0.0,
        ],
        ray_vertical: [
            camera_up.x * tan_half_fov,
            camera_up.y * tan_half_fov,
            camera_up.z * tan_half_fov,
            0.0,
        ],
        depth_linearize: [
            camera.near * camera.far / (camera.far - camera.near),
            camera.far / (camera.far - camera.near),
        ],
        gbuffer_pixel_scale: [1.0, 1.0],
        gbuffer_image_indices: gbuffer.sampled_indices(),
    };
    enc.emit_root(&root);
    enc.set_viewport(rhi::Viewport {
        width: extent.width as f32,
        height: extent.height as f32,
        ..Default::default()
    });
    enc.set_scissor(rhi::Rect2D {
        extent,
        offset: rhi::Offset2D::default(),
    });
    enc.set_stencil(rhi::DepthStencilState::default());
    enc.draw(3, 1, 0, 0);
    enc.end_rendering();
}

fn make_simulation_buffer(device: &render::Device) -> render::Buffer {
    let simulation_buffer_desc = rhi::BufferDescriptor {
        size: size_of::<Particle>() * PARTICLE_COUNT,
        usage: rhi::BufferUsageFlags::SHADER_DEVICE_ADDRESS | rhi::BufferUsageFlags::STORAGE,
    };
    let mut simulation_buffer = device
        .create_buffer(
            rhi::MemoryDomain::HostVisible,
            simulation_buffer_desc,
            "simulation_buffer",
        )
        .unwrap();

    let mut rng = rand::rng();
    for particle in simulation_buffer.as_slice_mut::<Particle>() {
        *particle = Particle {
            position: [
                rng.random_range(-1.0..1.0),
                rng.random_range(-1.0..1.0),
                rng.random_range(-0.75..0.75),
            ],
            velocity: [
                rng.random_range(-0.1..0.1),
                rng.random_range(-0.1..0.1),
                rng.random_range(-0.1..0.1) * rng.random_range(-2.0..2.0),
            ],
        };
    }

    simulation_buffer
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct Particle {
    position: [f32; 3],
    velocity: [f32; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct SimulationRoot {
    particles: u64,
    delta_seconds: f32,
    _pad: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GBufferRoot {
    view_projection: [[f32; 4]; 4],
    orientation: [f32; 4],
    particles: u64,
    _padding: [u32; 2],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ShadingRoot {
    camera_position: [f32; 4],
    ray_center: [f32; 4],
    ray_horizontal: [f32; 4],
    ray_vertical: [f32; 4],
    depth_linearize: [f32; 2],
    gbuffer_pixel_scale: [f32; 2],
    // Matches the uint4 in deferred_shading.slang. The fourth component is padding.
    gbuffer_image_indices: [DescriptorIndex; 4],
}

struct CameraSettings {
    position: Vec3,
    target: Vec3,
    up: Vec3,
    vertical_fov: f32,
    near: f32,
    far: f32,
}

impl Default for CameraSettings {
    fn default() -> Self {
        Self {
            position: Vec3::new(0.0, 0.0, 4.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            vertical_fov: 60.0_f32.to_radians(),
            near: 0.1,
            far: 100.0,
        }
    }
}

impl CameraSettings {
    fn handle_char(&mut self, character: char) {
        let forward = (self.target - self.position).normalize();
        let right = forward.cross(self.up).normalize();

        match character.to_ascii_lowercase() {
            'w' => self.translate(forward * CAMERA_MOVE_STEP),
            's' => self.translate(-forward * CAMERA_MOVE_STEP),
            'a' => self.translate(-right * CAMERA_MOVE_STEP),
            'd' => self.translate(right * CAMERA_MOVE_STEP),
            'q' => self.translate(-self.up * CAMERA_MOVE_STEP),
            'e' => self.translate(self.up * CAMERA_MOVE_STEP),
            '+' | '=' => {
                self.vertical_fov = (self.vertical_fov + CAMERA_FOV_STEP).min(120.0_f32.to_radians());
            }
            '-' => {
                self.vertical_fov = (self.vertical_fov - CAMERA_FOV_STEP).max(20.0_f32.to_radians());
            }
            'j' => self.near = (self.near - CAMERA_CLIP_STEP).max(0.05),
            'k' => self.near = (self.near + CAMERA_CLIP_STEP).min(self.far - 1.0),
            'n' => self.far = (self.far - 1.0).max(self.near + 1.0),
            'm' => self.far += 1.0,
            'r' => *self = Self::default(),
            _ => {}
        }
    }

    fn translate(&mut self, offset: Vec3) {
        self.position += offset;
        self.target += offset;
    }
}

fn align_up(value: usize, align: usize) -> usize {
    let zero = usize::from(0u8);
    let mask = align - usize::from(1u8);
    debug_assert!(align != zero && (align & mask) == zero, "align must be a power of two");
    (value + mask) & !mask
}

fn aligned_size<T: bytemuck::Pod>() -> usize {
    align_up(std::mem::size_of::<T>(), std::mem::align_of::<T>())
}

struct RootBumpAllocator {
    state: RefCell<RootBumpAllocatorState>,
    buffer: render::Buffer,
}

#[derive(Clone, Copy)]
struct RootBumpAllocatorState {
    next_offset: usize,
    capacity_bytes: usize,
}

impl RootBumpAllocator {
    pub fn new(capacity_bytes: usize, device: &render::Device) -> Self {
        let buffer = device
            .create_buffer(
                rhi::MemoryDomain::HostVisible,
                rhi::BufferDescriptor {
                    size: capacity_bytes,
                    usage: rhi::BufferUsageFlags::UNIFORM | rhi::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                },
                "root_bump_allocator_underlying",
            )
            .unwrap();

        Self {
            state: RefCell::new(RootBumpAllocatorState {
                next_offset: 0,
                capacity_bytes,
            }),
            buffer,
        }
    }

    pub fn allocate<T: bytemuck::Pod>(&self) -> BufferSlice<'_, T> {
        let state = self.state.borrow().clone();
        let required_bytes = aligned_size::<T>();
        assert!(state.next_offset + required_bytes <= state.capacity_bytes);
        let slice = self.buffer.raw().slice(state.next_offset, 1);
        self.state.borrow_mut().next_offset += required_bytes;
        slice
    }

    pub fn reset(&self) {
        self.state.borrow_mut().next_offset = 0;
    }
}

/// Places all G-buffer images in one block and reuses it after frame completion.
struct GBufferImageAllocator<'a> {
    device: &'a render::Device,
    memory: rhi::MemoryBlock,
    state: RefCell<GBufferAllocationState>,
}

#[derive(Clone, Copy)]
struct GBufferAllocationState {
    next_offset: usize,
    capacity_bytes: usize,
}

impl<'a> GBufferImageAllocator<'a> {
    pub fn new(capacity_bytes: usize, render_device: &'a render::Device) -> Self {
        let core_device = render_device.core_device();
        let compatible_memory_types = core_device
            .query_image_memory_requirements(
                &rhi::ImageDescriptor::new_default_2d(1, 1)
                    .format(rhi::PixelFormat::RGBA8Unorm)
                    .usage(rhi::ImageUsageFlags::SAMPLED | rhi::ImageUsageFlags::COLOR_ATTACHMENT),
            )
            .memory_type_bits
            & core_device
                .query_image_memory_requirements(
                    &rhi::ImageDescriptor::new_default_2d(1, 1)
                        .format(rhi::PixelFormat::RGBA16Float)
                        .usage(rhi::ImageUsageFlags::SAMPLED | rhi::ImageUsageFlags::COLOR_ATTACHMENT),
                )
                .memory_type_bits
            & core_device
                .query_image_memory_requirements(&rhi::ImageDescriptor::new_default_depth(1, 1))
                .memory_type_bits;

        let memory = core_device
            .create_memory_block(
                rhi::MemoryDomain::DeviceLocal,
                capacity_bytes,
                compatible_memory_types,
                "image_allocator_back_memory",
            )
            .unwrap();

        Self {
            device: render_device,
            memory,
            state: RefCell::new(GBufferAllocationState {
                next_offset: 0,
                capacity_bytes,
            }),
        }
    }

    pub fn allocate(&self, desc: &rhi::ImageDescriptor, name: impl AsRef<str>) -> Image {
        let state = self.state.borrow().clone();

        let requirements = self.device.core_device().query_image_memory_requirements(desc);

        let aligned_offset = align_up(state.next_offset, requirements.device_alignment as usize);
        let end_offset = aligned_offset + requirements.device_size as usize;
        assert!(end_offset <= state.capacity_bytes);

        let image = self
            .device
            .create_image_placed(
                &self.memory,
                aligned_offset,
                desc,
                ImageCreateFlags::DEFAULT_SAMPLED_VIEW,
                name,
            )
            .unwrap();
        self.state.borrow_mut().next_offset = end_offset;
        image
    }

    pub fn reset(&self) {
        self.state.borrow_mut().next_offset = 0;
    }
}

impl Drop for GBufferImageAllocator<'_> {
    fn drop(&mut self) {
        self.device.core_device().destroy_memory_block(self.memory);
    }
}

struct GBuffer {
    extent: rhi::Extent2D,
    albedo: Image,
    normal_roughness: Image,
    depth: Image,
    albedo_target: rhi::TargetView,
    normal_roughness_target: rhi::TargetView,
    depth_target: rhi::TargetView,
}

impl GBuffer {
    fn sampled_indices(&self) -> [DescriptorIndex; 4] {
        [
            self.albedo.default_sampled_index().unwrap(),
            self.normal_roughness.default_sampled_index().unwrap(),
            self.depth.default_sampled_index().unwrap(),
            DescriptorIndex::zeroed(),
        ]
    }

    pub fn create(
        encoder: &rhi::CmdEncoder<'_, rhi::state::Active>,
        extent: rhi::Extent2D,
        allocator: &GBufferImageAllocator<'_>,
    ) -> Self {
        let albedo_desc = rhi::ImageDescriptor::new_default_2d(extent.width, extent.height)
            .format(rhi::PixelFormat::RGBA8Unorm)
            .usage(rhi::ImageUsageFlags::COLOR_ATTACHMENT | rhi::ImageUsageFlags::SAMPLED);
        let normal_roughness_desc = rhi::ImageDescriptor::new_default_2d(extent.width, extent.height)
            .format(rhi::PixelFormat::RGBA16Float)
            .usage(rhi::ImageUsageFlags::COLOR_ATTACHMENT | rhi::ImageUsageFlags::SAMPLED);
        let depth_desc = rhi::ImageDescriptor::new_default_2d(extent.width, extent.height)
            .format(rhi::PixelFormat::D32Float)
            .usage(rhi::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | rhi::ImageUsageFlags::SAMPLED);

        // Allocate in a different order from the shader inputs to exercise index lookup.
        let mut depth = allocator.allocate(&depth_desc, "depth");
        let mut albedo = allocator.allocate(&albedo_desc, "albedo");
        let mut normal_roughness = allocator.allocate(&normal_roughness_desc, "normal_roughness");
        let create_target = |image: &mut Image, aspect| {
            encoder.initialize_image_layout(image.raw(), aspect);
            let view_desc = image.raw().whole_range_descriptor(rhi::ImageViewKind::D2, aspect);
            image.create_target_view(&view_desc)
        };
        let albedo_target = create_target(&mut albedo, rhi::ImageAspect::Color);
        let normal_roughness_target = create_target(&mut normal_roughness, rhi::ImageAspect::Color);
        let depth_target = create_target(&mut depth, rhi::ImageAspect::Depth);

        Self {
            extent,
            albedo,
            normal_roughness,
            depth,
            albedo_target,
            normal_roughness_target,
            depth_target,
        }
    }
}

fn compile_program(
    service: &mut compile::CompileService,
    path: PathBuf,
    entry_point: &str,
    stage: compile::Stage,
) -> compile::Spirv {
    let [result] = compile_programs(service, path, [compile::EntryPointRef::new(entry_point, stage)]);
    result
}

fn compile_programs<const N: usize>(
    service: &mut compile::CompileService,
    path: PathBuf,
    entries: [compile::EntryPointRef<'_>; N],
) -> [compile::Spirv; N] {
    let source = service.sources().enqueue_file(path).unwrap();
    let jobs = entries.map(|entry| compile::CompileDesc::new(source, entry));
    let mut output = compile::MemoryOutput::default();
    let report = service
        .compile_batch(&compile::BatchConfig::default(), &jobs, &mut output)
        .unwrap();
    for job in report.jobs {
        for diagnostic in job.diagnostics {
            eprint!("{diagnostic}");
        }
        job.result.unwrap();
    }
    service.sources().release(source).unwrap();
    output
        .artifacts
        .into_iter()
        .map(|(_, artifact)| artifact)
        .collect::<Vec<_>>()
        .try_into()
        .unwrap()
}
