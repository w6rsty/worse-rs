use arrayvec::ArrayVec;
use slang_inline::{SlangSource, slang_inline};
use std::sync::Arc;
use worse_core::{
    log::{self, LogConfig, error},
    window::{Event, Window, WindowDesc},
};
use worse_rhi::core as rhi;
use worse_shader_compiler as compile;

const WIDTH: u32 = 720;
const HEIGHT: u32 = 480;
const SPWAPCHAIN_IMAGE_COUNT: u32 = 2;
const FRAMES_IN_FLIGHT: u32 = 2;

const SHADER_SOURCE: SlangSource = slang_inline! {
    static const float2 positions[3] = {
        float2(0.0f, -0.5f),
        float2(0.5f, 0.5f),
        float2(-0.5f, 0.5f),
    };

    static const float3 colors[3] = {
        float3(1.0f, 0.0f, 0.0f),
        float3(0.0f, 1.0f, 0.0f),
        float3(0.0f, 0.0f, 1.0f),
    };

    static const float3 barycentrics[3] = {
        float3(1.0f, 0.0f, 0.0f),
        float3(0.0f, 1.0f, 0.0f),
        float3(0.0f, 0.0f, 1.0f),
    };

    struct VertexOutput {
        float4 position : SV_Position;
        float3 color : COLOR0;
        float3 barycentric : TEXCOORD0;
    };

    [shader("vertex")]
    VertexOutput vertex_main(uint vertex_index: SV_VertexID) {
        VertexOutput output;
        output.position = float4(positions[vertex_index], 0.0f, 1.0f);
        output.color = colors[vertex_index];
        output.barycentric = barycentrics[vertex_index];

        return output;
    }

    static float line_width  = 5.0f;
    static float4 line_color = float4(1.0f, 1.0f, 0.0f, 1.0f);

    [shader("fragment")]
    float4 fragment_main(VertexOutput input) : SV_Target0 {
        float3 d = fwidth(input.barycentric);
        float3 a3 = smoothstep(float3(0.0f), d * line_width, input.barycentric);
        float edge_factor = min(min(a3.x, a3.y), a3.z);

        float3 final_color = lerp(line_color.rgb, input.color, edge_factor);
        float final_alpha = lerp(line_color.a, 1.0f, edge_factor);
        return float4(final_color, final_alpha);
    }
};

fn main() {
    let mut log_cfg = LogConfig::engine_preset();
    log_cfg.filter = "debug".to_string();
    let _log_guard = log::init(log_cfg).unwrap();
    let window = Arc::new(Window::new(&WindowDesc::default().initial_size(WIDTH, HEIGHT).resizable(false)).unwrap());

    let instance = rhi::Instance::new(
        rhi::InstanceCreateOptions::default()
            .enable_debug(true)
            .window(Box::new(window.clone())),
    )
    .expect("failed to create instance");
    let device = rhi::Device::new(&instance, rhi::DeviceCreateOptions::default()).expect("failed to create device");

    let pipeline = {
        let mut compile_service = compile::CompileService::new().unwrap();
        let shader_file_name = "triangle";
        let shader_file_path = "triangle";
        let shader_source_token = compile_service
            .sources()
            .enqueue_memory(shader_file_name, shader_file_path, SHADER_SOURCE.as_str())
            .unwrap();
        let mut compile_output = compile::MemoryOutput::default();
        let report = compile_service
            .compile_batch(
                &compile::BatchConfig::default(),
                &[
                    compile::CompileDesc::new(
                        shader_source_token,
                        compile::EntryPointRef::new("vertex_main", compile::Stage::Vertex),
                    ),
                    compile::CompileDesc::new(
                        shader_source_token,
                        compile::EntryPointRef::new("fragment_main", compile::Stage::Fragment),
                    ),
                ],
                &mut compile_output,
            )
            .unwrap();
        for job in report.jobs {
            for diagnostic in job.diagnostics {
                error!("{diagnostic}");
            }
            job.result.unwrap();
        }
        compile_service.sources().release(shader_source_token).unwrap();

        device
            .create_raster_pipeline(
                rhi::RasterPipelineDesc {
                    primitive: rhi::PrimitiveStages::Vertex {
                        vertex: rhi::ShaderStage::new(&compile_output.artifacts[0].1.words().unwrap(), "vertex_main"),
                    },
                    fragment: rhi::ShaderStage::new(&compile_output.artifacts[1].1.words().unwrap(), "fragment_main"),
                    rasterizer: rhi::RasterizerState::default(),
                    color_targets: &[rhi::ColorTargetDesc::default_with_format(rhi::PixelFormat::RGBA8Srgb)],
                    depth_format: rhi::PixelFormat::D32Float,
                    stencil_format: rhi::PixelFormat::Undefined,
                },
                "shading",
            )
            .expect("failed to create pipeline")
    };

    let mut swapchain = rhi::Swapchain::new(
        &device,
        rhi::SwapchainCreateOptions::default_with_count(SPWAPCHAIN_IMAGE_COUNT, FRAMES_IN_FLIGHT),
    )
    .expect("failed to create swapchain");

    let cmd_queue = device.main_queue();
    let mut cmd_frames = ArrayVec::from([
        Some(rhi::CmdFrame::new(&cmd_queue, "cmd_frame_0")),
        Some(rhi::CmdFrame::new(&cmd_queue, "cmd_frame_1")),
    ]);

    let timeline = rhi::Timeline::new(&device, 0, "main_timeline");
    let mut last_finish_value = 0;

    let mut running = true;
    while running {
        for event in window.pump_events() {
            match event {
                Event::CloseRequested => running = false,
                _ => {}
            }
        }

        let viewport = rhi::Rect2D {
            extent: rhi::Extent2D {
                width: window.width(),
                height: window.height(),
            },
            ..Default::default()
        };

        let swapchain_frame = match swapchain.begin_frame(&timeline, viewport.extent) {
            Ok(Some(frame)) => frame,
            Ok(None) => {
                continue; // Nothing to render
            }
            Err(err) => {
                error!("failed to begin frame {err}");
                continue;
            }
        };

        let solt_index = (last_finish_value % FRAMES_IN_FLIGHT as u64) as usize;
        let cmd_frame = cmd_frames[solt_index].take().unwrap().wait_and_reset().begin();

        let enc = cmd_frame.bump_encoder();
        enc.swapchain_frame_acquisition_barrier(&swapchain_frame);
        enc.begin_rendering(rhi::RenderingDesc {
            area: viewport,
            colors: &[rhi::ColorTarget {
                view: rhi::TargetView::from_swapchain_frame(&swapchain_frame),
                load: rhi::LoadOp::Clear,
                store: rhi::StoreOp::Store,
                clear: rhi::ClearColor::EMPTY,
            }],
            depth: None,
            stencil: None,
        });
        enc.bind_pipeline(&pipeline);
        enc.set_viewport(rhi::Viewport {
            width: viewport.extent.width as f32,
            height: viewport.extent.height as f32,
            ..Default::default()
        });
        enc.set_scissor(viewport);
        enc.set_stencil(rhi::DepthStencilState::default());
        enc.draw(3, 1, 0, 0);
        enc.end_rendering();
        enc.swapchain_frame_presentation_barrier(&swapchain_frame);

        last_finish_value += 1;
        let frame_end_point = timeline.sync_point(last_finish_value, rhi::StageFlags::ALL_COMMANDS);
        cmd_frame.batch(
            [enc.finish()],
            [swapchain_frame.acquisition_wait()],
            [swapchain_frame.presentation_signal(), frame_end_point],
        );
        cmd_frames[solt_index] = Some(cmd_frame.end_and_submit(frame_end_point));

        swapchain
            .present(&cmd_queue, swapchain_frame, last_finish_value)
            .expect("presentation failed");
    }

    for mut cmd_frame in cmd_frames {
        let _ = cmd_frame.take().unwrap().wait_and_reset();
    }

    swapchain.wait_last_blocking(&timeline);
    device.wait_idle_blocking();
    swapchain.destroy();
    device.destroy_pipeline(pipeline);
}
