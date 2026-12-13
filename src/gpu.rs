//! Uploads captured frames to the GPU and converts YUV to RGB there, into a texture egui can draw.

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
        let texture_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("convert"),
            entries: &[
                texture_entry(0),
                texture_entry(1),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("convert"),
            bind_group_layouts: &[Some(&layout)],
            ..Default::default()
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("convert"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("convert params"),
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
        }
    }

    /// Converts `frame` on the GPU and returns the egui texture that now shows it.
    pub fn show(&mut self, frame: &Frame) -> egui::TextureId {
        self.convert(frame);
        self.texture_id.expect("registered in rebuild")
    }

    fn convert(&mut self, frame: &Frame) {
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
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let output = target.output.create_view(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("convert"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &output,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &target.bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        self.queue.submit([encoder.finish()]);
    }

    fn rebuild(&mut self, size: [u32; 2], mode: u32, planes: &[Plane; 2]) {
        let texture = |format, [width, height]: [u32; 2], usage| {
            self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("convert"),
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
        };
        let input = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
        let planes = [
            texture(planes[0].format, planes[0].size, input),
            texture(planes[1].format, planes[1].size, input),
        ];
        let output_usage = wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC;
        let output = texture(wgpu::TextureFormat::Rgba8Unorm, size, output_usage);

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

        if let Some(renderer) = &self.renderer {
            let (mut renderer, view) = (renderer.write(), output.create_view(&Default::default()));
            let filter = wgpu::FilterMode::Linear;
            match self.texture_id {
                Some(id) => {
                    renderer.update_egui_texture_from_wgpu_texture(&self.device, &view, filter, id)
                }
                None => {
                    self.texture_id =
                        Some(renderer.register_native_texture(&self.device, &view, filter))
                }
            }
        }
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

    /// Runs the real shader on a headless GPU and reads the result back.
    /// Skipped when the machine has no GPU adapter (most CI runners).
    fn convert_on_gpu(frame: Frame) -> Option<Vec<[u8; 4]>> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Default::default())).ok()?;
        let [w, h] = frame.size;
        let mut conv = Converter::new(device.clone(), queue.clone(), None);
        conv.convert(&frame);

        let row = (4 * w).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (row * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            conv.target.as_ref()?.output.as_image_copy(),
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
        let Some(out) = convert_on_gpu(Frame {
            size: [4, 2],
            pixels,
            no_signal: false,
        }) else {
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
        let Some(out) = convert_on_gpu(Frame {
            size: [4, 2],
            pixels,
            no_signal: false,
        }) else {
            return eprintln!("no GPU adapter, skipped");
        };
        for row in out.chunks(4) {
            assert!(close(row[0], RED) && close(row[1], RED), "{row:?}");
            assert!(close(row[2], WHITE) && close(row[3], WHITE), "{row:?}");
        }
    }
}
