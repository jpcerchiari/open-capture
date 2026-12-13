//! Uploads captured frames to the GPU and converts YUV to RGB there, into a texture egui can draw,
//! optionally upscaled to the on-screen size with AMD FSR 1.

use eframe::egui;
use std::sync::Arc;

use eframe::egui::mutex::RwLock;
use eframe::egui_wgpu::{self, wgpu};

use crate::capture::{Frame, Pixels};

pub struct Converter {
    device: wgpu::Device,
    queue: wgpu::Queue,
    /// egui's renderer, to register the output texture with; `None` in tests.
    renderer: Option<Arc<RwLock<egui_wgpu::Renderer>>>,
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    params: wgpu::Buffer,
    target: Option<Target>,
    texture_id: Option<egui::TextureId>,
    easu: wgpu::RenderPipeline,
    rcas: wgpu::RenderPipeline,
    fsr_layout: wgpu::BindGroupLayout,
    fsr_params: wgpu::Buffer,
    upscale: Option<Upscale>,
    upscaled_id: Option<egui::TextureId>,
}

/// FSR resources for one input and output size.
struct Upscale {
    from: [u32; 2],
    to: [u32; 2],
    easu_group: wgpu::BindGroup,
    easu_out: wgpu::Texture,
    rcas_group: wgpu::BindGroup,
    output: wgpu::Texture,
}

/// RCAS sharpening in stops below the strongest; AMD's suggested default.
const SHARPNESS_STOPS: f32 = 0.2;

fn texture_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// A pipeline drawing one fullscreen triangle into an Rgba8Unorm target.
fn fullscreen_pipeline(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    fragment: &str,
    layout: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(fragment),
        bind_group_layouts: &[Some(layout)],
        ..Default::default()
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(fragment),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(fragment),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
        }),
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    })
}

fn draw(
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &wgpu::RenderPipeline,
    group: &wgpu::BindGroup,
    target: &wgpu::Texture,
) {
    let view = target.create_view(&Default::default());
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: None,
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: &view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        })],
        ..Default::default()
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, group, &[]);
    pass.draw(0..3, 0..1);
}

fn create_texture(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    [width, height]: [u32; 2],
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    })
}

/// Output of a pass: drawn into, then read by the next pass or by egui.
const OUTPUT_USAGE: wgpu::TextureUsages = wgpu::TextureUsages::RENDER_ATTACHMENT
    .union(wgpu::TextureUsages::TEXTURE_BINDING)
    .union(wgpu::TextureUsages::COPY_SRC);

/// Points the egui texture `id` at `texture`, registering it the first time.
fn register(
    renderer: &Option<Arc<RwLock<egui_wgpu::Renderer>>>,
    device: &wgpu::Device,
    texture: &wgpu::Texture,
    id: &mut Option<egui::TextureId>,
) {
    let Some(renderer) = renderer else { return };
    let (mut renderer, view) = (renderer.write(), texture.create_view(&Default::default()));
    let filter = wgpu::FilterMode::Linear;
    match *id {
        Some(id) => renderer.update_egui_texture_from_wgpu_texture(device, &view, filter, id),
        None => *id = Some(renderer.register_native_texture(device, &view, filter)),
    }
}

/// GPU resources for one frame size and pixel layout; rebuilt when either changes.
struct Target {
    size: [u32; 2],
    mode: u32,
    planes: [wgpu::Texture; 2],
    bind_group: wgpu::BindGroup,
    output: wgpu::Texture,
}

/// A plane to upload: its texture format, size in texels, bytes per row and byte range.
struct Plane {
    format: wgpu::TextureFormat,
    size: [u32; 2],
    bytes_per_row: u32,
    range: std::ops::Range<usize>,
}

fn layout_of(frame: &Frame) -> (u32, [Plane; 2]) {
    use wgpu::TextureFormat::*;
    let [w, h] = frame.size;
    let luma = (w * h) as usize;
    let none = || Plane {
        format: R8Unorm,
        size: [1, 1],
        bytes_per_row: 1,
        range: 0..0,
    };
    match frame.pixels {
        Pixels::Rgba(_) => (
            0,
            [
                Plane {
                    format: Rgba8Unorm,
                    size: [w, h],
                    bytes_per_row: 4 * w,
                    range: 0..luma * 4,
                },
                none(),
            ],
        ),
        Pixels::Nv12(_) => (
            1,
            [
                Plane {
                    format: R8Unorm,
                    size: [w, h],
                    bytes_per_row: w,
                    range: 0..luma,
                },
                Plane {
                    format: Rg8Unorm,
                    size: [w / 2, h / 2],
                    bytes_per_row: w,
                    range: luma..luma * 3 / 2,
                },
            ],
        ),
        Pixels::Yuyv(_) => (
            2,
            [
                Plane {
                    format: Rgba8Unorm,
                    size: [w / 2, h],
                    bytes_per_row: 2 * w,
                    range: 0..luma * 2,
                },
                none(),
            ],
        ),
    }
}

impl Converter {
    pub fn for_egui(rs: &egui_wgpu::RenderState) -> Self {
        Self::new(
            rs.device.clone(),
            rs.queue.clone(),
            Some(rs.renderer.clone()),
        )
    }

    fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        renderer: Option<Arc<RwLock<egui_wgpu::Renderer>>>,
    ) -> Self {
        let module = device.create_shader_module(wgpu::include_wgsl!("convert.wgsl"));
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("convert"),
            entries: &[texture_entry(0), texture_entry(1), uniform_entry(2)],
        });
        let pipeline = fullscreen_pipeline(&device, &module, "fs", &layout);
        let fsr = device.create_shader_module(wgpu::include_wgsl!("fsr.wgsl"));
        let fsr_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fsr"),
            entries: &[texture_entry(0), uniform_entry(1)],
        });
        let easu = fullscreen_pipeline(&device, &fsr, "easu", &fsr_layout);
        let rcas = fullscreen_pipeline(&device, &fsr, "rcas", &fsr_layout);
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("convert params"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let fsr_params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fsr params"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            device,
            queue,
            renderer,
            pipeline,
            layout,
            params,
            target: None,
            texture_id: None,
            easu,
            rcas,
            fsr_layout,
            fsr_params,
            upscale: None,
            upscaled_id: None,
        }
    }

    /// Converts `frame` on the GPU and returns the egui texture that now shows it. With
    /// `upscale_to` (the on-screen size in physical pixels) larger than the frame, it is
    /// upscaled to exactly that size with FSR 1.
    pub fn show(&mut self, frame: &Frame, upscale_to: Option<[u32; 2]>) -> egui::TextureId {
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.convert(frame, &mut encoder);
        let upscale_to = upscale_to.filter(|to| to[0] > frame.size[0] && to[1] > frame.size[1]);
        let id = match upscale_to {
            Some(to) => {
                self.upscale(to, &mut encoder);
                self.upscaled_id
            }
            None => self.texture_id,
        };
        self.queue.submit([encoder.finish()]);
        id.expect("registered when built")
    }

    fn upscale(&mut self, to: [u32; 2], encoder: &mut wgpu::CommandEncoder) {
        let from = self.target.as_ref().expect("converted first").size;
        if self
            .upscale
            .as_ref()
            .is_none_or(|u| u.from != from || u.to != to)
        {
            let params: Vec<u8> = [to[0] as f32, to[1] as f32, (-SHARPNESS_STOPS).exp2(), 0.0]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            self.queue.write_buffer(&self.fsr_params, 0, &params);
            let source = &self.target.as_ref().expect("converted first").output;
            let easu_out = create_texture(
                &self.device,
                wgpu::TextureFormat::Rgba8Unorm,
                to,
                OUTPUT_USAGE,
            );
            let output = create_texture(
                &self.device,
                wgpu::TextureFormat::Rgba8Unorm,
                to,
                OUTPUT_USAGE,
            );
            let group = |input: &wgpu::Texture| {
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("fsr"),
                    layout: &self.fsr_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(
                                &input.create_view(&Default::default()),
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self.fsr_params.as_entire_binding(),
                        },
                    ],
                })
            };
            let (easu_group, rcas_group) = (group(source), group(&easu_out));
            register(&self.renderer, &self.device, &output, &mut self.upscaled_id);
            self.upscale = Some(Upscale {
                from,
                to,
                easu_group,
                easu_out,
                rcas_group,
                output,
            });
        }
        let u = self.upscale.as_ref().expect("built above");
        draw(encoder, &self.easu, &u.easu_group, &u.easu_out);
        draw(encoder, &self.rcas, &u.rcas_group, &u.output);
    }

    fn convert(&mut self, frame: &Frame, encoder: &mut wgpu::CommandEncoder) {
        let (mode, planes) = layout_of(frame);
        if self
            .target
            .as_ref()
            .is_none_or(|t| t.size != frame.size || t.mode != mode)
        {
            self.rebuild(frame.size, mode, &planes);
        }
        let target = self.target.as_ref().expect("built above");
        let bytes = match &frame.pixels {
            Pixels::Nv12(b) | Pixels::Yuyv(b) | Pixels::Rgba(b) => b,
        };
        for (texture, plane) in target.planes.iter().zip(&planes) {
            if plane.range.is_empty() {
                continue;
            }
            self.queue.write_texture(
                texture.as_image_copy(),
                &bytes[plane.range.clone()],
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(plane.bytes_per_row),
                    rows_per_image: None,
                },
                wgpu::Extent3d {
                    width: plane.size[0],
                    height: plane.size[1],
                    depth_or_array_layers: 1,
                },
            );
        }
        draw(encoder, &self.pipeline, &target.bind_group, &target.output);
    }

    fn rebuild(&mut self, size: [u32; 2], mode: u32, planes: &[Plane; 2]) {
        let texture = |format, size, usage| create_texture(&self.device, format, size, usage);
        let input = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
        let planes = [
            texture(planes[0].format, planes[0].size, input),
            texture(planes[1].format, planes[1].size, input),
        ];
        let output = texture(wgpu::TextureFormat::Rgba8Unorm, size, OUTPUT_USAGE);

        // SD sources use BT.601 colors, HD ones BT.709.
        let bt709 = u32::from(size[1] >= 720);
        let params: Vec<u8> = [mode, bt709, 0, 0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        self.queue.write_buffer(&self.params, 0, &params);

        let views: Vec<_> = planes
            .iter()
            .map(|t| t.create_view(&Default::default()))
            .collect();
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("convert"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&views[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&views[1]),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.params.as_entire_binding(),
                },
            ],
        });

        register(&self.renderer, &self.device, &output, &mut self.texture_id);
        // The FSR stage reads the old output texture.
        self.upscale = None;
        self.target = Some(Target {
            size,
            mode,
            planes,
            bind_group,
            output,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs the real shaders on a headless GPU and reads the result back, upscaled with FSR
    /// to `upscale_to` if given. Skipped when the machine has no GPU adapter (most CI runners).
    fn convert_on_gpu(frame: Frame, upscale_to: Option<[u32; 2]>) -> Option<Vec<[u8; 4]>> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Default::default())).ok()?;
        let mut conv = Converter::new(device.clone(), queue.clone(), None);
        let mut encoder = device.create_command_encoder(&Default::default());
        conv.convert(&frame, &mut encoder);
        if let Some(to) = upscale_to {
            conv.upscale(to, &mut encoder);
        }
        queue.submit([encoder.finish()]);
        let texture = match &conv.upscale {
            Some(u) => &u.output,
            None => &conv.target.as_ref()?.output,
        };
        let [w, h] = [texture.width(), texture.height()];

        let row = (4 * w).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (row * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: None,
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([encoder.finish()]);
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let data = buffer.slice(..).get_mapped_range().unwrap();
        Some(
            (0..h)
                .flat_map(|y| (0..w).map(move |x| (y, x)))
                .map(|(y, x)| {
                    let i = (y * row + x * 4) as usize;
                    [data[i], data[i + 1], data[i + 2], data[i + 3]]
                })
                .collect(),
        )
    }

    fn close(a: [u8; 4], b: [u8; 3]) -> bool {
        a.iter().zip(b).all(|(&x, y)| x.abs_diff(y) <= 3)
    }

    // 4x2 test frame in BT.601 limited range (height < 720):
    // left half pure red (Y 81, U 90, V 240), right half white (Y 235, U 128, V 128).
    const RED: [u8; 3] = [255, 0, 0];
    const WHITE: [u8; 3] = [255, 255, 255];

    #[test]
    fn nv12_converts_to_rgb() {
        let y = [81, 81, 235, 235, 81, 81, 235, 235];
        let uv = [90, 240, 128, 128];
        let pixels = Pixels::Nv12([&y[..], &uv[..]].concat());
        let Some(out) = convert_on_gpu(
            Frame {
                size: [4, 2],
                pixels,
                no_signal: false,
            },
            None,
        ) else {
            return eprintln!("no GPU adapter, skipped");
        };
        for row in out.chunks(4) {
            assert!(close(row[0], RED) && close(row[1], RED), "{row:?}");
            assert!(close(row[2], WHITE) && close(row[3], WHITE), "{row:?}");
        }
    }

    #[test]
    fn yuyv_converts_to_rgb() {
        // One texel = Y0 U Y1 V, covering two pixels.
        let line = [81, 90, 81, 240, 235, 128, 235, 128];
        let pixels = Pixels::Yuyv([line, line].concat());
        let Some(out) = convert_on_gpu(
            Frame {
                size: [4, 2],
                pixels,
                no_signal: false,
            },
            None,
        ) else {
            return eprintln!("no GPU adapter, skipped");
        };
        for row in out.chunks(4) {
            assert!(close(row[0], RED) && close(row[1], RED), "{row:?}");
            assert!(close(row[2], WHITE) && close(row[3], WHITE), "{row:?}");
        }
    }

    #[test]
    fn fsr_upscales_keeping_flat_areas_and_edges() {
        // 8x4 frame, left half red, right half white, upscaled 2x.
        let rgba: Vec<u8> = (0..4)
            .flat_map(|_| (0..8).flat_map(|x| if x < 4 { [255, 0, 0, 255] } else { [255; 4] }))
            .collect();
        let frame = Frame {
            size: [8, 4],
            pixels: Pixels::Rgba(rgba),
            no_signal: false,
        };
        let Some(out) = convert_on_gpu(frame, Some([16, 8])) else {
            return eprintln!("no GPU adapter, skipped");
        };
        assert_eq!(out.len(), 16 * 8);
        for row in out.chunks(16) {
            // Away from the edge, flat colours stay exactly flat (no ringing, no blur).
            assert!(row[..6].iter().all(|&p| close(p, RED)), "{row:?}");
            assert!(row[10..].iter().all(|&p| close(p, WHITE)), "{row:?}");
            // At the edge, values stay between the two colours.
            assert!(row.iter().all(|p| p[0] >= 252 && p[3] == 255), "{row:?}");
        }
    }
}
