//! Frame generation: draws frames between two captured frames, see `interp.wgsl`.

use eframe::egui_wgpu::wgpu;
use wgpu::util::DeviceExt;

/// Smallest coarsest pyramid level: an 80 px wide level searched ±8 px finds motion up to
/// 128 px per frame at 1280 px.
const MIN_LEVEL: [u32; 2] = [80, 45];
const COARSE_RADIUS: i32 = 8;
/// Cost per pixel of motion, so flat areas and ties stay still.
const LAMBDA: f32 = 0.002;
const BLOCK: u32 = 8;

pub struct Interpolator {
    luma: wgpu::ComputePipeline,
    down: wgpu::ComputePipeline,
    search: wgpu::ComputePipeline,
    interp: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    /// Stands in for the parent vectors of the coarsest level, which it doesn't read.
    dummy: wgpu::Texture,
    /// The [`Interp`](interp.wgsl) uniform: the generated frame's time.
    params: wgpu::Buffer,
    steps: Option<Steps>,
}

/// Every pass for one set of textures; rebuilt when they change.
struct Steps {
    compute: Vec<(Kind, wgpu::BindGroup, [u32; 2])>,
    interp: wgpu::BindGroup,
}

#[derive(Clone, Copy)]
enum Kind {
    Luma,
    Down,
    Search,
}

fn storage_texture(device: &wgpu::Device, [width, height]: [u32; 2]) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("interp"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}

fn bind(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    entries: &[(u32, wgpu::BindingResource<'_>)],
) -> wgpu::BindGroup {
    let entries: Vec<_> = entries
        .iter()
        .map(|(binding, resource)| wgpu::BindGroupEntry {
            binding: *binding,
            resource: resource.clone(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("interp"),
        layout,
        entries: &entries,
    })
}

fn tex(view: &wgpu::TextureView) -> wgpu::BindingResource<'_> {
    wgpu::BindingResource::TextureView(view)
}

fn view(t: &wgpu::Texture) -> wgpu::TextureView {
    t.create_view(&Default::default())
}

fn grid([w, h]: [u32; 2]) -> [u32; 2] {
    [w.div_ceil(BLOCK), h.div_ceil(BLOCK)]
}

/// Sizes of the luma pyramid, full size first.
fn levels(size: [u32; 2]) -> Vec<[u32; 2]> {
    let mut levels = vec![size];
    while let Some(&[w, h]) = levels.last()
        && w / 2 >= MIN_LEVEL[0]
        && h / 2 >= MIN_LEVEL[1]
    {
        levels.push([w.div_ceil(2), h.div_ceil(2)]);
    }
    levels
}

impl Interpolator {
    pub fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::include_wgsl!("interp.wgsl"));
        let compute = |entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Self {
            luma: compute("luma"),
            down: compute("down"),
            search: compute("search"),
            interp: crate::gpu::fullscreen_pipeline(device, &module, "interp", None),
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            dummy: storage_texture(device, [1, 1]),
            params: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("interp params"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            steps: None,
        }
    }

    /// Forgets the textures `run` was last given; call when they are replaced.
    pub fn reset(&mut self) {
        self.steps = None;
    }

    /// Finds the motion from `a` to `b` and draws the frame at time `t` (0 = a, 1 = b) into
    /// `mid`, all three the same size and the same textures on every call until [`Self::reset`].
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        a: &wgpu::Texture,
        b: &wgpu::Texture,
        mid: &wgpu::Texture,
        t: f32,
    ) {
        if self.steps.is_none() {
            self.steps = Some(self.build(device, a, b));
        }
        let steps = self.steps.as_ref().expect("built above");
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            for (kind, group, [w, h]) in &steps.compute {
                pass.set_pipeline(match kind {
                    Kind::Luma => &self.luma,
                    Kind::Down => &self.down,
                    Kind::Search => &self.search,
                });
                pass.set_bind_group(0, group, &[]);
                pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
            }
        }
        self.draw(queue, encoder, mid, t);
    }

    /// Draws another frame at time `t` from the motion the last [`Self::run`] found. Each time
    /// needs its own submission, since they share one parameter buffer.
    pub fn draw(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        mid: &wgpu::Texture,
        t: f32,
    ) {
        let Some(steps) = &self.steps else { return };
        let params: Vec<u8> = [t, 0.0, 0.0, 0.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        queue.write_buffer(&self.params, 0, &params);
        crate::gpu::draw(encoder, &self.interp, &steps.interp, mid);
    }

    fn build(&self, device: &wgpu::Device, a: &wgpu::Texture, b: &wgpu::Texture) -> Steps {
        let sizes = levels([b.width(), b.height()]);
        let mut compute = vec![];

        // Luma pyramids of both frames.
        let mut pyramids = vec![];
        for rgb in [a, b] {
            let levels: Vec<_> = sizes.iter().map(|&s| storage_texture(device, s)).collect();
            compute.push((
                Kind::Luma,
                bind(
                    device,
                    &self.luma.get_bind_group_layout(0),
                    &[(0, tex(&view(rgb))), (2, tex(&view(&levels[0])))],
                ),
                sizes[0],
            ));
            for l in 1..levels.len() {
                compute.push((
                    Kind::Down,
                    bind(
                        device,
                        &self.down.get_bind_group_layout(0),
                        &[(1, tex(&view(&levels[l - 1]))), (2, tex(&view(&levels[l])))],
                    ),
                    sizes[l],
                ));
            }
            pyramids.push(levels);
        }

        // Motion search, coarsest level first, then one smoothing pass at full size that lets
        // each block try its neighbours' vectors.
        let flows: Vec<_> = sizes
            .iter()
            .map(|&s| storage_texture(device, grid(s)))
            .collect();
        let smooth = storage_texture(device, grid(sizes[0]));
        let coarsest = sizes.len() - 1;
        let mut search =
            |level: usize, parent: &wgpu::Texture, dst: &wgpu::Texture, params: [u32; 4]| {
                let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("search params"),
                    contents: &params
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<_>>(),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                compute.push((
                    Kind::Search,
                    bind(
                        device,
                        &self.search.get_bind_group_layout(0),
                        &[
                            (2, tex(&view(dst))),
                            (3, tex(&view(&pyramids[0][level]))),
                            (4, tex(&view(&pyramids[1][level]))),
                            (5, tex(&view(parent))),
                            (6, params.as_entire_binding()),
                        ],
                    ),
                    grid(sizes[level]),
                ));
            };
        let lambda = LAMBDA.to_bits();
        for level in (0..=coarsest).rev() {
            let (parent, first) = match level == coarsest {
                true => (&self.dummy, 1),
                false => (&flows[level + 1], 0),
            };
            search(
                level,
                parent,
                &flows[level],
                [first, COARSE_RADIUS as u32, 2, lambda],
            );
        }
        search(0, &flows[0], &smooth, [0, 0, 1, lambda]);

        let interp = bind(
            device,
            &self.interp.get_bind_group_layout(0),
            &[
                (7, tex(&view(a))),
                (8, tex(&view(b))),
                (9, tex(&view(&smooth))),
                (10, wgpu::BindingResource::Sampler(&self.sampler)),
                (11, self.params.as_entire_binding()),
            ],
        );
        Steps { compute, interp }
    }
}

#[cfg(test)]
mod tests {
    use super::levels;

    #[test]
    fn pyramid_reaches_about_80_px() {
        assert_eq!(levels([1280, 720]).last(), Some(&[80, 45]));
        assert_eq!(levels([1920, 1080]).len(), 5);
        assert_eq!(levels([64, 64]), [[64, 64]]);
    }
}
