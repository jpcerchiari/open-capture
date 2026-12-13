//! Upscaling with Anime4K's small convolutional networks: a few 3x3 convolutions at the captured
//! size predict the detail of a picture twice as large, which is added to a plain bilinear
//! enlargement, resampled to the size shown.

use eframe::egui_wgpu::wgpu;

use crate::gpu::{create_texture, draw, fullscreen_pipeline_to};

/// Which network.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind {
    /// Trained on 3D graphics, and smooths jagged edges too. Small and quick.
    Graphics3d,
    /// Trained on animation; larger, for games drawn like it.
    Animation,
}

/// What a convolution reads: the picture, or the output of an earlier convolution.
#[derive(Clone, Copy)]
enum Input {
    Picture,
    Conv(usize),
}

use Input::{Conv, Picture};

const GRAPHICS_3D: &[&[Input]] = &[&[Picture], &[Conv(0)], &[Conv(1)]];
const ANIMATION: &[&[Input]] = &[
    &[Picture],
    &[Conv(0)],
    &[Conv(1)],
    &[Conv(2)],
    &[Conv(3)],
    &[Conv(4)],
    &[Conv(5)],
    &[
        Conv(0),
        Conv(1),
        Conv(2),
        Conv(3),
        Conv(4),
        Conv(5),
        Conv(6),
    ],
];

/// Convolution outputs are signed; 16-bit floats keep them.
const FEATURES: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

pub struct Network {
    pub kind: Kind,
    convs: Vec<wgpu::RenderPipeline>,
    inputs: &'static [&'static [Input]],
    depth_to_space: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
}

/// A network's textures and bind groups for one input and output size.
pub struct Run {
    _size: wgpu::Buffer,
    /// Per picture, per convolution.
    groups: [Vec<wgpu::BindGroup>; 2],
    features: Vec<wgpu::Texture>,
    finals: [wgpu::BindGroup; 2],
}

impl Network {
    pub fn new(device: &wgpu::Device, kind: Kind) -> Self {
        let (module, inputs) = match kind {
            Kind::Graphics3d => (
                device.create_shader_module(wgpu::include_wgsl!("anime4k_3d.wgsl")),
                GRAPHICS_3D,
            ),
            Kind::Animation => (
                device.create_shader_module(wgpu::include_wgsl!("anime4k_m.wgsl")),
                ANIMATION,
            ),
        };
        let convs = (0..inputs.len())
            .map(|k| fullscreen_pipeline_to(device, &module, &format!("conv{k}"), None, FEATURES))
            .collect();
        let depth_to_space = fullscreen_pipeline_to(
            device,
            &module,
            "depth_to_space",
            None,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self {
            kind,
            convs,
            inputs,
            depth_to_space,
            sampler,
        }
    }

    /// Sets up a run from either of `pictures`, both of size `from`, to a picture of size `to`.
    pub fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pictures: [&wgpu::Texture; 2],
        from: [u32; 2],
        to: [u32; 2],
    ) -> Run {
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let features: Vec<_> = (0..self.convs.len())
            .map(|_| create_texture(device, FEATURES, from, usage))
            .collect();
        let size = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("anime4k size"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bytes: Vec<u8> = [to[0] as f32, to[1] as f32, 0.0, 0.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        queue.write_buffer(&size, 0, &bytes);
        let view = |t: &wgpu::Texture| t.create_view(&Default::default());
        let groups = pictures.map(|picture| {
            self.convs
                .iter()
                .zip(self.inputs)
                .map(|(pipeline, inputs)| {
                    let views: Vec<_> = inputs
                        .iter()
                        .map(|input| match input {
                            Picture => view(picture),
                            Conv(k) => view(&features[*k]),
                        })
                        .collect();
                    let entries: Vec<_> = views
                        .iter()
                        .enumerate()
                        .map(|(i, v)| wgpu::BindGroupEntry {
                            binding: i as u32,
                            resource: wgpu::BindingResource::TextureView(v),
                        })
                        .collect();
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("anime4k conv"),
                        layout: &pipeline.get_bind_group_layout(0),
                        entries: &entries,
                    })
                })
                .collect()
        });
        let last = view(features.last().expect("one convolution at least"));
        let finals = pictures.map(|picture| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("anime4k depth to space"),
                layout: &self.depth_to_space.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&view(picture)),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&last),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: size.as_entire_binding(),
                    },
                ],
            })
        });
        Run {
            _size: size,
            groups,
            features,
            finals,
        }
    }

    /// Upscales picture `picture` (0 or 1, as given to [`Network::prepare`]) into `output`.
    pub fn run(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        run: &Run,
        picture: usize,
        output: &wgpu::Texture,
    ) {
        for ((pipeline, group), target) in self
            .convs
            .iter()
            .zip(&run.groups[picture])
            .zip(&run.features)
        {
            draw(encoder, pipeline, group, target);
        }
        draw(encoder, &self.depth_to_space, &run.finals[picture], output);
    }
}
