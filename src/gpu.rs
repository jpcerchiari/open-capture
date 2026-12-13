//! Uploads captured frames to the GPU and converts YUV to RGB there, into a texture egui can draw,
//! optionally with a generated in-between frame (see `interp`) and upscaled to the on-screen
//! size with AMD FSR 1.

use eframe::egui;
use std::sync::Arc;

use eframe::egui::mutex::RwLock;
use eframe::egui_wgpu::{self, wgpu};

use crate::ambient::Ambient;
use crate::capture::{Frame, Pixels};
use crate::cnn;
use crate::interp::Interpolator;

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
    fxaa: wgpu::RenderPipeline,
    fxaa_layout: wgpu::BindGroupLayout,
    linear: wgpu::Sampler,
    /// Anti-alias the picture before upscaling it.
    smooth_edges: bool,
    upscaler: Upscaler,
    /// The network of the last neural upscaler used, kept while it is.
    network: Option<cnn::Network>,
    fsr_layout: wgpu::BindGroupLayout,
    fsr_params: wgpu::Buffer,
    upscale: Option<Upscale>,
    upscaled_id: Option<egui::TextureId>,
    interpolator: Interpolator,
    mid_id: Option<egui::TextureId>,
    /// Treat YCbCr as full range (0-255) instead of limited (16-235).
    full_range: bool,
    ambient: Ambient,
    ambient_id: Option<egui::TextureId>,
}

/// What [`Converter::show`] put on screen.
pub struct Shown {
    pub texture: egui::TextureId,
    /// A generated frame is showing: the next ones follow with [`Converter::show_generated`]
    /// and [`Converter::show_real`], evenly spread over the frame interval.
    pub real_pending: bool,
}

/// Which converted image to show or upscale.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Source {
    /// The latest captured frame.
    Real = 0,
    /// The generated frame between the previous and the latest one.
    Mid = 1,
}

/// How to upscale.
#[derive(Clone, Copy, PartialEq, Debug, Default, serde::Serialize, serde::Deserialize)]
pub enum Upscaler {
    /// AMD FSR 1.
    #[default]
    Fsr,
    /// Anime4K's network for 3D graphics, see [`cnn::Kind::Graphics3d`].
    Anime4k3d,
    /// Anime4K's network for animation, see [`cnn::Kind::Animation`].
    Anime4k,
}

/// Upscaling resources for one input and output size and upscaler.
struct Upscale {
    from: [u32; 2],
    to: [u32; 2],
    upscaler: Upscaler,
    /// For the neural upscalers.
    cnn: Option<cnn::Run>,
    /// Indexed by [`Source`].
    easu_groups: [wgpu::BindGroup; 2],
    /// FXAA from each [`Source`], into `smoothed` at the input size, read by `easu_smoothed`.
    fxaa_groups: [wgpu::BindGroup; 2],
    smoothed: wgpu::Texture,
    easu_smoothed: wgpu::BindGroup,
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

/// A pipeline drawing one fullscreen triangle into an Rgba8Unorm target. Without `layout`,
/// it is derived from the shader.
pub(crate) fn fullscreen_pipeline(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    fragment: &str,
    layout: Option<&wgpu::BindGroupLayout>,
) -> wgpu::RenderPipeline {
    let format = wgpu::TextureFormat::Rgba8Unorm;
    fullscreen_pipeline_to(device, module, fragment, layout, format)
}

/// [`fullscreen_pipeline`] into a target of another `format`.
pub(crate) fn fullscreen_pipeline_to(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    fragment: &str,
    layout: Option<&wgpu::BindGroupLayout>,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let pipeline_layout = layout.map(|layout| {
        device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(fragment),
            bind_group_layouts: &[Some(layout)],
            ..Default::default()
        })
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(fragment),
        layout: pipeline_layout.as_ref(),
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
            targets: &[Some(format.into())],
        }),
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    })
}

pub(crate) fn draw(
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

pub(crate) fn create_texture(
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
    /// The previous captured frame, kept for frame generation.
    prev: wgpu::Texture,
    /// `prev` holds a frame of this size and layout.
    has_prev: bool,
    mid: wgpu::Texture,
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
        let pipeline = fullscreen_pipeline(&device, &module, "fs", Some(&layout));
        let fsr = device.create_shader_module(wgpu::include_wgsl!("fsr.wgsl"));
        let fsr_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fsr"),
            entries: &[texture_entry(0), uniform_entry(1)],
        });
        let easu = fullscreen_pipeline(&device, &fsr, "easu", Some(&fsr_layout));
        let rcas = fullscreen_pipeline(&device, &fsr, "rcas", Some(&fsr_layout));
        let fxaa_module = device.create_shader_module(wgpu::include_wgsl!("fxaa.wgsl"));
        let fxaa = fullscreen_pipeline(&device, &fxaa_module, "fxaa", None);
        let fxaa_layout = fxaa.get_bind_group_layout(0);
        let linear = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let interpolator = Interpolator::new(&device);
        let ambient = Ambient::new(&device);
        let mut ambient_id = None;
        register(&renderer, &device, &ambient.texture, &mut ambient_id);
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
            fxaa,
            fxaa_layout,
            linear,
            smooth_edges: false,
            upscaler: Upscaler::Fsr,
            network: None,
            fsr_layout,
            fsr_params,
            upscale: None,
            upscaled_id: None,
            interpolator,
            mid_id: None,
            full_range: false,
            ambient,
            ambient_id,
        }
    }

    /// The latest captured frame as shown (colours converted, not upscaled or generated):
    /// its size and tightly packed RGBA bytes.
    pub fn snapshot(&self) -> Option<([u32; 2], Vec<u8>)> {
        let target = self.target.as_ref()?;
        Some((target.size, self.read_texture(&target.output)?))
    }

    /// Copies an Rgba8 texture back from the GPU, waiting for it.
    fn read_texture(&self, texture: &wgpu::Texture) -> Option<Vec<u8>> {
        let [w, h] = [texture.width(), texture.height()];
        let row = (4 * w).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: u64::from(row * h),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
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
            texture.size(),
        );
        self.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |r| drop(tx.send(r)));
        self.device.poll(wgpu::PollType::wait_indefinitely()).ok()?;
        rx.recv().ok()?.ok()?;
        let data = buffer.slice(..).get_mapped_range().ok()?;
        Some(
            data.chunks(row as usize)
                .flat_map(|r| &r[..4 * w as usize])
                .copied()
                .collect(),
        )
    }

    /// Sets whether captured YCbCr uses the full 0-255 range; applies from the next frame.
    pub fn set_upscaler(&mut self, upscaler: Upscaler) {
        self.upscaler = upscaler;
    }

    pub fn set_smooth_edges(&mut self, on: bool) {
        self.smooth_edges = on;
    }

    pub fn set_full_range(&mut self, full: bool) {
        if full != self.full_range {
            self.full_range = full;
            if let Some(t) = &self.target {
                self.write_params(t.size, t.mode);
            }
        }
    }

    fn write_params(&self, size: [u32; 2], mode: u32) {
        // SD sources use BT.601 colors, HD ones BT.709.
        let bt709 = u32::from(size[1] >= 720);
        let params: Vec<u8> = [mode, bt709, u32::from(self.full_range), 0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        self.queue.write_buffer(&self.params, 0, &params);
    }

    /// Converts `frame` on the GPU and shows it. With `upscale_to` (the on-screen size in
    /// physical pixels) larger than the frame, it is upscaled to exactly that size with FSR 1.
    /// With `generate`, what shows first is a frame generated between the previous one and
    /// this one; this one is then due half a frame interval later.
    pub fn show(&mut self, frame: &Frame, upscale_to: Option<[u32; 2]>, generate: u32) -> Shown {
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let source = self.render(frame, upscale_to, generate, &mut encoder);
        self.queue.submit([encoder.finish()]);
        Shown {
            texture: self.texture_of(source, upscale_to),
            real_pending: source == Source::Mid,
        }
    }

    /// A tiny blurred copy of the picture, eased over time, to light up the black bars.
    pub fn ambient(&self) -> Option<egui::TextureId> {
        self.ambient_id
    }

    /// Shows another generated frame, at time `t` between the previous and latest captured ones.
    pub fn show_generated(&mut self, upscale_to: Option<[u32; 2]>, t: f32) -> egui::TextureId {
        let mut encoder = self.device.create_command_encoder(&Default::default());
        if let Some(target) = &self.target {
            self.interpolator
                .draw(&self.queue, &mut encoder, &target.mid, t);
        }
        if let Some(to) = self.upscale_size(upscale_to) {
            self.upscale(to, Source::Mid, &mut encoder);
        }
        self.queue.submit([encoder.finish()]);
        self.texture_of(Source::Mid, upscale_to)
    }

    /// Shows the latest captured frame, after [`Shown::real_pending`].
    pub fn show_real(&mut self, upscale_to: Option<[u32; 2]>) -> egui::TextureId {
        if let Some(to) = self.upscale_size(upscale_to) {
            let mut encoder = self.device.create_command_encoder(&Default::default());
            self.upscale(to, Source::Real, &mut encoder);
            self.queue.submit([encoder.finish()]);
        }
        self.texture_of(Source::Real, upscale_to)
    }

    /// `upscale_to` if it is larger than the frame, so worth upscaling to.
    fn upscale_size(&self, upscale_to: Option<[u32; 2]>) -> Option<[u32; 2]> {
        let [w, h] = self.target.as_ref()?.size;
        upscale_to.filter(|to| to[0] > w && to[1] > h)
    }

    fn texture_of(&self, source: Source, upscale_to: Option<[u32; 2]>) -> egui::TextureId {
        let id = match (self.upscale_size(upscale_to), source) {
            (Some(_), _) => self.upscaled_id,
            (None, Source::Real) => self.texture_id,
            (None, Source::Mid) => self.mid_id,
        };
        id.expect("registered when built")
    }

    /// Records every pass for `frame` and returns which image ends up to be shown. With frame
    /// generation, `generate` is the frame rate multiplier and the first generated frame is
    /// drawn, a `1 / generate` of the way from the previous frame.
    fn render(
        &mut self,
        frame: &Frame,
        upscale_to: Option<[u32; 2]>,
        generate: u32,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Source {
        self.convert(frame, generate > 1, encoder);
        let output = &self.target.as_ref().expect("converted").output;
        self.ambient.update(&self.device, encoder, output);
        let target = self.target.as_ref().expect("converted");
        let source = if generate > 1 && target.has_prev {
            let t = target;
            self.interpolator.run(
                &self.device,
                &self.queue,
                encoder,
                &t.prev,
                &t.output,
                &t.mid,
                1.0 / generate as f32,
            );
            Source::Mid
        } else {
            Source::Real
        };
        if let Some(to) = self.upscale_size(upscale_to) {
            self.upscale(to, source, encoder);
        }
        source
    }

    fn upscale(&mut self, to: [u32; 2], source: Source, encoder: &mut wgpu::CommandEncoder) {
        let from = self.target.as_ref().expect("converted first").size;
        if self
            .upscale
            .as_ref()
            .is_none_or(|u| u.from != from || u.to != to || u.upscaler != self.upscaler)
        {
            let params: Vec<u8> = [to[0] as f32, to[1] as f32, (-SHARPNESS_STOPS).exp2(), 0.0]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            self.queue.write_buffer(&self.fsr_params, 0, &params);
            let target = self.target.as_ref().expect("converted first");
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
            let easu_groups = [group(&target.output), group(&target.mid)];
            let rcas_group = group(&easu_out);
            let smoothed = create_texture(
                &self.device,
                wgpu::TextureFormat::Rgba8Unorm,
                from,
                OUTPUT_USAGE,
            );
            let easu_smoothed = group(&smoothed);
            let fxaa_group = |input: &wgpu::Texture| {
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("fxaa"),
                    layout: &self.fxaa_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(
                                &input.create_view(&Default::default()),
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&self.linear),
                        },
                    ],
                })
            };
            let fxaa_groups = [fxaa_group(&target.output), fxaa_group(&target.mid)];
            let kind = match self.upscaler {
                Upscaler::Fsr => None,
                Upscaler::Anime4k3d => Some(cnn::Kind::Graphics3d),
                Upscaler::Anime4k => Some(cnn::Kind::Animation),
            };
            if let Some(kind) = kind
                && self.network.as_ref().is_none_or(|n| n.kind != kind)
            {
                self.network = Some(cnn::Network::new(&self.device, kind));
            }
            let cnn = kind.and(self.network.as_ref()).map(|n| {
                let pictures = [&target.output, &target.mid];
                n.prepare(&self.device, &self.queue, pictures, from, to)
            });
            register(&self.renderer, &self.device, &output, &mut self.upscaled_id);
            self.upscale = Some(Upscale {
                from,
                to,
                upscaler: self.upscaler,
                cnn,
                easu_groups,
                fxaa_groups,
                smoothed,
                easu_smoothed,
                easu_out,
                rcas_group,
                output,
            });
        }
        let u = self.upscale.as_ref().expect("built above");
        if let (Some(run), Some(network)) = (&u.cnn, &self.network) {
            return network.run(encoder, run, source as usize, &u.output);
        }
        let easu_group = if self.smooth_edges {
            draw(
                encoder,
                &self.fxaa,
                &u.fxaa_groups[source as usize],
                &u.smoothed,
            );
            &u.easu_smoothed
        } else {
            &u.easu_groups[source as usize]
        };
        draw(encoder, &self.easu, easu_group, &u.easu_out);
        draw(encoder, &self.rcas, &u.rcas_group, &u.output);
    }

    /// Converts `frame` into the target's output; with `keep_prev`, the frame there before
    /// is copied to `prev` first.
    fn convert(&mut self, frame: &Frame, keep_prev: bool, encoder: &mut wgpu::CommandEncoder) {
        let (mode, planes) = layout_of(frame);
        match &mut self.target {
            Some(t) if t.size == frame.size && t.mode == mode => {
                if keep_prev {
                    encoder.copy_texture_to_texture(
                        t.output.as_image_copy(),
                        t.prev.as_image_copy(),
                        t.output.size(),
                    );
                }
                t.has_prev = keep_prev;
            }
            _ => self.rebuild(frame.size, mode, &planes),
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
        let prev = texture(
            wgpu::TextureFormat::Rgba8Unorm,
            size,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        );
        let mid = texture(wgpu::TextureFormat::Rgba8Unorm, size, OUTPUT_USAGE);

        self.write_params(size, mode);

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
        register(&self.renderer, &self.device, &mid, &mut self.mid_id);
        // The FSR and frame generation passes read the old textures.
        self.upscale = None;
        self.interpolator.reset();
        self.ambient.reset();
        self.target = Some(Target {
            size,
            mode,
            planes,
            bind_group,
            output,
            prev,
            has_prev: false,
            mid,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A headless GPU, or `None` when the machine has none (most CI runners): tests skip then.
    fn gpu() -> Option<Converter> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Default::default())).ok()?;
        Some(Converter::new(device, queue, None))
    }

    /// Runs the real shaders and reads the result back, upscaled with FSR to `upscale_to` if
    /// given.
    fn convert_on_gpu(frame: Frame, upscale_to: Option<[u32; 2]>) -> Option<Vec<[u8; 4]>> {
        let mut conv = gpu()?;
        let mut encoder = conv.device.create_command_encoder(&Default::default());
        conv.render(&frame, upscale_to, 1, &mut encoder);
        conv.queue.submit([encoder.finish()]);
        let texture = match &conv.upscale {
            Some(u) => &u.output,
            None => &conv.target.as_ref()?.output,
        };
        Some(read(&conv, texture))
    }

    fn read(conv: &Converter, texture: &wgpu::Texture) -> Vec<[u8; 4]> {
        let bytes = conv.read_texture(texture).expect("readback");
        bytes.chunks(4).map(|p| [p[0], p[1], p[2], p[3]]).collect()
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
                full_range: false,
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
                full_range: false,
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
            full_range: false,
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

    #[test]
    fn anime4k_upscales_keeping_flat_areas_and_the_edge() {
        // 16x16, black above a diagonal, white below it.
        let rgba: Vec<u8> = (0..16)
            .flat_map(|y| (0..16).flat_map(move |x| if y > x { [255; 4] } else { [0, 0, 0, 255] }))
            .collect();
        let frame = Frame {
            size: [16, 16],
            pixels: Pixels::Rgba(rgba),
            no_signal: false,
            full_range: false,
        };
        for upscaler in [Upscaler::Anime4k3d, Upscaler::Anime4k] {
            let Some(mut conv) = gpu() else {
                return eprintln!("no GPU adapter, skipped");
            };
            conv.set_upscaler(upscaler);
            let mut encoder = conv.device.create_command_encoder(&Default::default());
            conv.render(&frame, Some([32, 32]), 1, &mut encoder);
            conv.queue.submit([encoder.finish()]);
            let out = read(&conv, &conv.upscale.as_ref().unwrap().output);
            let at = |x: usize, y: usize| out[y * 32 + x];
            // Far from the edge the picture stays flat, and the edge stays where it was.
            assert!(
                at(28, 2)[..3].iter().all(|&c| c <= 8),
                "{upscaler:?} {:?}",
                at(28, 2)
            );
            assert!(
                at(2, 28)[..3].iter().all(|&c| c >= 247),
                "{upscaler:?} {:?}",
                at(2, 28)
            );
            assert!(at(20, 8)[0] <= 8 && at(8, 20)[0] >= 247, "{upscaler:?}");
            assert!(
                out.iter()
                    .all(|p| p[3] == 255 && p[0] == p[1] && p[1] == p[2])
            );
        }
    }

    #[test]
    fn fxaa_softens_stair_steps_before_upscaling() {
        // 16x16, white below a staircase that climbs one row every four columns, as a game
        // rendered without anti-aliasing draws a shallow edge.
        let edge = |x: usize| 4 + x / 4;
        let rgba: Vec<u8> = (0..16)
            .flat_map(|y| {
                (0..16).flat_map(move |x| {
                    if y >= edge(x) {
                        [255; 4]
                    } else {
                        [0, 0, 0, 255]
                    }
                })
            })
            .collect();
        let frame = Frame {
            size: [16, 16],
            pixels: Pixels::Rgba(rgba),
            no_signal: false,
            full_range: false,
        };
        let Some(mut conv) = gpu() else {
            return eprintln!("no GPU adapter, skipped");
        };
        let mut run = |smooth| {
            conv.set_smooth_edges(smooth);
            let mut encoder = conv.device.create_command_encoder(&Default::default());
            conv.render(&frame, Some([32, 32]), 1, &mut encoder);
            conv.queue.submit([encoder.finish()]);
            read(&conv, &conv.upscale.as_ref().unwrap().smoothed)
        };
        run(false);
        let out = run(true);
        let grey = |x: usize, y: usize| out[y * 16 + x][0];
        // Along the edge, pixels next to a step take in-between values...
        let soft = (0..16)
            .filter(|&x| {
                (1..255).contains(&grey(x, edge(x))) || (1..255).contains(&grey(x, edge(x) - 1))
            })
            .count();
        assert!(soft >= 8, "{soft} columns softened");
        // ...while flat areas far from it stay as they were.
        assert_eq!(grey(8, 0), 0);
        assert_eq!(grey(8, 15), 255);
    }

    #[test]
    fn generated_frame_lands_halfway() {
        // Grey noise moving by (8, 4) px between frames: the middle frame is it moved by (4, 2).
        fn noise(x: i32, y: i32) -> u8 {
            let h = (x as u32).wrapping_mul(374_761_393) ^ (y as u32).wrapping_mul(668_265_263);
            ((h ^ (h >> 13)).wrapping_mul(1_274_126_177) >> 24) as u8
        }
        let (w, h) = (320, 192);
        let image = |dx: i32, dy: i32| -> Vec<u8> {
            (0..h)
                .flat_map(|y| (0..w).map(move |x| noise(x - dx, y - dy)))
                .flat_map(|v| [v, v, v, 255])
                .collect()
        };
        let frame = |dx, dy| Frame {
            size: [w as u32, h as u32],
            pixels: Pixels::Rgba(image(dx, dy)),
            no_signal: false,
            full_range: false,
        };
        let Some(mut conv) = gpu() else {
            return eprintln!("no GPU adapter, skipped");
        };
        let mut sources = vec![];
        for f in [frame(0, 0), frame(8, 4)] {
            let mut encoder = conv.device.create_command_encoder(&Default::default());
            sources.push(conv.render(&f, None, 2, &mut encoder));
            conv.queue.submit([encoder.finish()]);
        }
        assert_eq!(sources, [Source::Real, Source::Mid]);
        let mid = read(&conv, &conv.target.as_ref().unwrap().mid);

        let (want, a, b) = (image(4, 2), image(0, 0), image(8, 4));
        let mean_error = |got: &dyn Fn(usize) -> f32| {
            let interior: Vec<usize> = (16..h as usize - 16)
                .flat_map(|y| (16..w as usize - 16).map(move |x| y * w as usize + x))
                .collect();
            let sum: f32 = interior
                .iter()
                .map(|&i| (got(i) - want[i * 4] as f32).abs())
                .sum();
            sum / interior.len() as f32
        };
        let generated = mean_error(&|i| mid[i][0] as f32);
        let blended = mean_error(&|i| (a[i * 4] as f32 + b[i * 4] as f32) / 2.0);
        assert!(generated < 2.0, "generated frame off by {generated}");
        assert!(blended > 20.0, "blending alone should not pass: {blended}");
    }

    #[test]
    fn moving_object_keeps_its_edges() {
        // A 96 px noise square moving 12 px right over a still noise background. Around its
        // edges, background gets covered and uncovered: the hard case for frame generation.
        fn noise(x: i32, y: i32, seed: u32) -> u8 {
            let h =
                (x as u32).wrapping_mul(374_761_393) ^ (y as u32).wrapping_mul(668_265_263) ^ seed;
            ((h ^ (h >> 13)).wrapping_mul(1_274_126_177) >> 24) as u8
        }
        let (w, h) = (320, 192);
        let (x0, y0, side) = (96, 48, 96);
        let image = |dx: i32| -> Vec<u8> {
            (0..h)
                .flat_map(|y| {
                    (0..w).map(move |x| {
                        let inside =
                            (x0 + dx..x0 + dx + side).contains(&x) && (y0..y0 + side).contains(&y);
                        match inside {
                            true => noise(x - dx, y, 7),
                            false => noise(x, y, 1),
                        }
                    })
                })
                .flat_map(|v| [v, v, v, 255])
                .collect()
        };
        let frame = |dx| Frame {
            size: [w as u32, h as u32],
            pixels: Pixels::Rgba(image(dx)),
            no_signal: false,
            full_range: false,
        };
        let Some(mut conv) = gpu() else {
            return eprintln!("no GPU adapter, skipped");
        };
        for f in [frame(0), frame(12)] {
            let mut encoder = conv.device.create_command_encoder(&Default::default());
            conv.render(&f, None, 2, &mut encoder);
            conv.queue.submit([encoder.finish()]);
        }
        // Pixels within 16 px of the square's edges at any of the three times.
        let near_edge = |x: i32, y: i32| {
            let (l, r, t, b) = (x0 - 16, x0 + 12 + side + 16, y0 - 16, y0 + side + 16);
            let outer = (l..r).contains(&x) && (t..b).contains(&y);
            let inner = (x0 + 12 + 16..x0 + side - 16).contains(&x)
                && (y0 + 16..y0 + side - 16).contains(&y);
            outer && !inner
        };
        let band: Vec<usize> = (0..h)
            .flat_map(|y| {
                (0..w)
                    .filter(move |&x| near_edge(x, y))
                    .map(move |x| (y * w + x) as usize)
            })
            .collect();
        let error = |got: &[[u8; 4]], want: Vec<u8>| {
            band.iter()
                .map(|&i| (got[i][0] as f32 - want[i * 4] as f32).abs())
                .sum::<f32>()
                / band.len() as f32
        };
        let mid = &conv.target.as_ref().unwrap().mid;
        // Halfway, as with 2x; averaging the two vectors at the edges gave 14.4.
        let half = error(&read(&conv, mid), image(6));
        assert!(half < 9.0, "edges off by {half} halfway");
        // A third of the way, as the first frame of 3x.
        let mut encoder = conv.device.create_command_encoder(&Default::default());
        conv.interpolator
            .draw(&conv.queue, &mut encoder, mid, 1.0 / 3.0);
        conv.queue.submit([encoder.finish()]);
        let third = error(&read(&conv, mid), image(4));
        assert!(third < 9.0, "edges off by {third} a third of the way");
    }

    #[test]
    fn ambient_light_settles_on_the_picture() {
        let Some(mut conv) = gpu() else {
            return eprintln!("no GPU adapter, skipped");
        };
        let frame = |rgb: [u8; 3]| Frame {
            size: [64, 36],
            pixels: Pixels::Rgba([rgb[0], rgb[1], rgb[2], 255].repeat(64 * 36)),
            no_signal: false,
            full_range: false,
        };
        let mut show = |rgb, times| {
            for _ in 0..times {
                let mut encoder = conv.device.create_command_encoder(&Default::default());
                conv.render(&frame(rgb), None, 1, &mut encoder);
                conv.queue.submit([encoder.finish()]);
            }
            read(&conv, &conv.ambient.texture)
        };
        // Eases in rather than jumping on a cut...
        let first = show([200, 40, 40], 1);
        assert!(first[0][0] < 40, "jumped to {:?}", first[0]);
        // ...and settles on the colour; 8-bit blending stalls a few levels short.
        let settled = show([200, 40, 40], 120);
        assert!(
            settled.iter().all(|p| close_within(*p, [200, 40, 40], 8)),
            "{:?}",
            settled[0]
        );
    }

    fn close_within(a: [u8; 4], b: [u8; 3], tolerance: u8) -> bool {
        a.iter().zip(b).all(|(&x, y)| x.abs_diff(y) <= tolerance)
    }

    #[test]
    fn full_range_keeps_levels() {
        // Neutral grey at luma 235: white when limited, 235 when full range.
        let frame = || Frame {
            size: [2, 2],
            pixels: Pixels::Nv12(vec![235, 235, 235, 235, 128, 128]),
            no_signal: false,
            full_range: false,
        };
        let Some(mut conv) = gpu() else {
            return eprintln!("no GPU adapter, skipped");
        };
        let mut level = |full| {
            conv.set_full_range(full);
            let mut encoder = conv.device.create_command_encoder(&Default::default());
            conv.render(&frame(), None, 1, &mut encoder);
            conv.queue.submit([encoder.finish()]);
            read(&conv, &conv.target.as_ref().unwrap().output)[0]
        };
        assert!(close(level(false), WHITE));
        assert!(close(level(true), [235, 235, 235]));
    }
}
