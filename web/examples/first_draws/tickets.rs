//! Browser work fixture for a renderer whose asynchronously warmed variants are needed now.
use render_engine::{
    glam::{Mat4, Vec3},
    material::StandardMaterial,
    mesh::{MeshData, Shape},
    renderer::{Renderer, Viewport, Warmup},
    scene::Scene,
    wgpu,
    world::{Instance, ShadowCasting, World},
};
use render_engine_web::{Gpu, Options};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct PipelineTickets {
    gpu: Gpu,
    renderers: Vec<(Renderer, Viewport)>,
}

#[wasm_bindgen]
impl PipelineTickets {
    pub async fn create() -> Result<PipelineTickets, JsValue> {
        Ok(Self {
            gpu: Gpu::new(&Options::default()).await?,
            renderers: Vec::new(),
        })
    }

    pub fn reset(&mut self, count: u32) {
        self.renderers.clear();
        for _ in 0..count {
            let renderer = Renderer::new(&self.gpu.device, &self.gpu.queue, self.gpu.color_format);
            let viewport = Viewport::new(&renderer, 32, 32);
            self.renderers.push((renderer, viewport));
        }
    }

    /// One mesh large enough to stage its vertex and index streams together.
    pub fn upload_mesh(&self) {
        use render_engine::mesh::{MeshData, Shape};
        let mut world = World::new(&self.renderers[0].0);
        world.add_mesh(&MeshData::shape(Shape::Sphere {
            radius: 1.0,
            sectors: 32,
            stacks: 16,
        }));
    }

    /// One texture with every mip: rows that are aligned for a copy and rows that are not.
    pub fn upload_texture(&self) {
        use render_engine::{
            material::{Sampler, TextureData},
            wgpu,
        };
        let mut world = World::new(&self.renderers[0].0);
        world.add_texture(&TextureData {
            width: 256,
            height: 256,
            format: wgpu::TextureFormat::Rgba8Unorm,
            levels: (0..9).map(|mip| vec![127; 4 << (2 * (8 - mip))]).collect(),
            sampler: Sampler::default(),
        });
    }

    pub fn drop_first(&mut self) {
        self.renderers.remove(0);
    }

    pub fn warm(&self, asynchronous: bool) -> usize {
        let warmup = Warmup {
            masked: true,
            ..Default::default()
        };
        self.renderers
            .iter()
            .map(|(r, v)| {
                r.set_async_pipelines(asynchronous);
                r.warm_up(v, &warmup)
            })
            .sum()
    }

    /// Draw a frame synchronously while some of its pipelines are already queued.
    pub fn draw(&mut self) -> usize {
        self.frame(false, |world| {
            let scene = super::scene::build(world, super::scene::Ground::Plain);
            (super::scene::scene(0), scene.instances(0))
        })
    }

    /// A game's warm-up at startup under temporal anti-aliasing: a named material, the sky,
    /// water and grass, no particles and no scatter.
    pub fn warm_startup(&mut self) {
        for (renderer, viewport) in &mut self.renderers {
            renderer.set_async_pipelines(true);
            viewport.set_msaa(renderer, render_engine::renderer::Msaa::Off);
            viewport.set_temporal_anti_aliasing(
                renderer,
                Some(render_engine::renderer::TemporalAntiAliasing::DEFAULT),
            );
            let warmup = Warmup {
                sky: true,
                water: true,
                grass: true,
                ..Warmup::default()
            };
            renderer.warm_up(viewport, &warmup.materials(&[StandardMaterial::default()]));
        }
    }

    /// Queues a warm-up that crosses into variants no draw below uses.
    pub fn warm_crossed(&self) {
        for (renderer, viewport) in &self.renderers {
            renderer.set_async_pipelines(true);
            renderer.warm_up(
                viewport,
                &Warmup {
                    masked: true,
                    blended: true,
                    double_sided: true,
                    ..Default::default()
                },
            );
        }
    }

    /// One frame of a double-sided shape with background compiles, whose variants that warm-up
    /// queues behind the single-sided ones: how many draws it left out.
    pub fn draw_double_sided(&mut self) -> usize {
        self.frame(true, |world| {
            let mesh = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::ONE)));
            let material = world.add_material(&StandardMaterial {
                double_sided: true,
                ..Default::default()
            });
            let instance = Instance {
                mesh,
                material,
                world_from_local: Mat4::IDENTITY,
                previous_world_from_local: None,
                skin: None,
                shadow: ShadowCasting::ALL,
                appearance: Default::default(),
            };
            (super::scene::scene(0), vec![instance])
        })
    }
}

impl PipelineTickets {
    /// Draws `build`'s scene with every renderer, and counts the draws left out.
    fn frame(
        &mut self,
        asynchronous: bool,
        build: impl Fn(&mut World) -> (Scene, Vec<Instance>),
    ) -> usize {
        let target = self.gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pipeline ticket work target"),
            size: wgpu::Extent3d {
                width: 32,
                height: 32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.gpu.color_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = target.create_view(&Default::default());
        let mut omitted = 0;
        for (renderer, viewport) in &mut self.renderers {
            renderer.set_async_pipelines(asynchronous);
            let mut world = World::new(renderer);
            let (scene, instances) = build(&mut world);
            renderer.prepare(viewport, &world, &scene, &instances);
            let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
            omitted += renderer
                .encode(&mut encoder, viewport, &world, &view, None)
                .compiling as usize;
            self.gpu.queue.submit([encoder.finish()]);
        }
        omitted
    }
}

#[wasm_bindgen]
impl PipelineTickets {
    pub fn pending(&self) -> usize {
        self.renderers
            .iter()
            .map(|(r, _)| r.pipelines_compiling())
            .sum()
    }

    pub fn errors(&self) -> u32 {
        self.gpu.errors().0
    }
}
