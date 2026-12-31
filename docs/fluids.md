# Moving liquid and steam

`render_engine::fluid` draws what a fluid simulation has: droplets as one liquid surface, gas parcels as
soft lit particles. It simulates nothing. The input is plain positions, radii and depths in metres
(`Blob`, `Puff`), made for physics-engine's
[`fluid`](https://github.com/moritzbrantner/physics-engine/blob/main/docs/fluids.md); the adapter is a
few lines in the game (`examples/fluids.rs`). Its puddles are discs: scatter lying blobs over them, 10 to
15 cm apart, wherever the ground is under the disc.

![A jet of acid, its runs and puddles, water on steps, steam](fluids/sheet.jpg)

```rust,ignore
let acid = world.add_water_material(&WaterMaterial {
    absorption: Vec3::new(75.0, 14.0, 160.0),   // 1/m: opaque within centimetres
    scattering: Vec3::new(0.2, 0.5, 0.02),      // its own colour in the light
    glow: Vec3::new(260.0, 900.0, 20.0),        // cd/m² where it is thick
    ..WaterMaterial::liquid()
});
let mut surface = LiquidSurface::new(acid, LiquidSurfaceConfig::default());
let mut steam = Steam::new(&mut world, 2048, Vec3::splat(0.92));
// Every frame, after the simulation's step and `World::step_particles`:
surface.update(&mut world, &blobs);
steam.update(&mut world, &mut encoder, &puffs);
```

## The surface

- **In the air** droplets that touch are one body: a sum of smooth kernels, drawn out along each droplet's
  way, whose level set is the surface. A droplet on its own is an ellipsoid of its volume.
- **Lying** on something a droplet is a patch of film, not a ball: the film's height over the surface is the
  droplets' depth, weighted by distance. So a puddle is a smooth sheet millimetres thick on a grid of
  centimetres, on floors, slopes and walls alike. Its edge is rounded and ends in the floor, which hides
  the rest.
- **Meshing** is surface nets on the CPU over a sparse grid (`cell`, 3.5 cm), in chunks of 16³ cells. Each
  chunk is a retained mesh and instance; a chunk whose droplets rest is only compared
  (`LiquidSurface::work`). Of the films that changed, `LiquidSurfaceConfig::films` are meshed again per
  update, the stalest first: a wide puddle creeping everywhere costs no more than that. Liquid in the air
  is meshed every time and shares a mesh over 4³ chunks. It works on a mirrored world, so on WebGL 2 too.
- **Order.** Water draws have no depth of their own, so films draw before liquid in the air: their chunks'
  origin lies behind them. Within a mesh, bodies in the air draw in no particular order.

## The material

`WaterMaterial::liquid()` is the [water material](water.md) with two additions, each off for water:

- `vertex_thickness`: the vertex colour's blue is the liquid's thickness in metres, and the liquid is never
  taken for thicker. Without it a jet with the wall 5 m behind it would absorb like 5 m of water. The
  sky shows through too. Alpha tells a film (0) from liquid in the air (1): a film is not drawn where
  what is behind it is more than 5 cm further than it is thick, so a puddle ends at the edge of a step;
  liquid in the air bends the view by its shape, like a lens.
- `glow`: light the body gives off, `glow · (1 − transmittance)`.

Three more bring a film to life, each off at zero and all switched with `WaterEffects::foam`:

- `bubbles`, `bubble_size`: the share of the film where bubbles rise, swell into domes with a bright rim,
  burst and rise anew elsewhere. They are balls in a lattice in space that the surface cuts, in two sizes, so
  they lie on a wall as on a floor (fewer on a wall). Smaller than a few pixels they fade out.
- `marbling`: slow bright veins of the liquid's own colour and glow between darker, deeper cells,
  `ripple_scale` wide.
- `sheen`: the interference colours of a thin skin of oil, in patches that wander.

Liquid in the air has none of them: it would rush through patterns that stand in space.

Such a surface asks for no plane of the [local reflections](water.md#local-reflections-228); it reflects
the environment or sky.

## Steam

`Steam` is one emitter fed by `World::set_particles`. Each parcel is three billows, lit without a
specular highlight, fogged, fading out over 25 cm in front of what is behind them. Together they take
away as much light as the parcel's extinction says: `1 − exp(−extinction · 4/3 · radius)` through its
middle. A mirrored world has no emitters (`World::add_emitter`), so on WebGL 2 the page draws the steam
with three-lighting's `ParticleEmitter`.

## Limits

- The surface casts no shadow, like water; a thick acid puddle does not darken what is under it beyond its
  own absorption.
- Liquid seen through liquid is not drawn: a drop in front of a puddle shows the floor through it.
- A deep pool of many droplets has a bumpy top. A flat sheet with the water material is the better
  picture of a full basin.
- Sprites of steam within one parcel are not sorted; they are the same colour, so it does not show.
