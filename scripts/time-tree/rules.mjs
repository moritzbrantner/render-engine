// The engine's part of a time tree, for a scenario's rules: the functions of render-engine,
// render-engine-web and render-engine-kits by the phase they belong to, as a wasm build that
// kept its names (`--no-opt`, `strip = false`) shows them. A phase added to the engine and not
// here shows as unexplained.

/** One frame of `render-engine-web` (`draw`): the consumer's `App::frame`, then the engine's. */
export const FRAME = [
  { name: 'acquire canvas texture', match: 'Surface>?::get_current_texture' },
  {
    name: 'prepare',
    match: 'Renderer>::prepare',
    children: [
      { name: 'group instances', match: '::write_instances' },
      { name: 'cull', match: '::cull_views|Culler>::cull' },
      { name: 'grass and scatter', match: 'renderer::(grass|scatter)' },
      { name: 'shadow cascades', match: 'Cascade|::stagger' },
      { name: 'particles', match: '[Pp]article' },
      { name: 'lights', match: 'cluster|[Ll]ights' },
      { name: 'buffer uploads', match: 'write_buffer|BufferWrites|upload::' },
      { name: 'temporal history', match: 'renderer::taa' },
      { name: 'pipelines', match: '[Pp]ipelines?' },
      { name: 'bind groups', match: 'bind_group|bindings::' },
    ],
  },
  { name: 'encode', match: 'Renderer>::encode' },
  { name: 'submit', match: 'Queue>::submit|submit::<' },
  { name: 'read back timings', match: 'timing|map_async|get_mapped' },
];

/** Loading asset-tooling's kits through `render-engine-kits` into a `World`. */
export const KITS = [
  { name: 'transcode maps', match: 'texture::(decode|transcode)|basisu' },
  { name: 'upload textures', match: 'World>::(add_texture|insert_texture)|upload_texture' },
  { name: 'upload meshes', match: 'World>::(add|set)_(compact_|cluster_)?mesh|mesh_pool|MeshPool' },
  { name: 'read glTF', match: 'render_engine_kits::(scene|gltf)|gltf|mikktspace' },
  { name: 'read manifests', match: 'Kit<.*>::open|serde_json|descriptor' },
  { name: 'materials and instances', match: 'World>::(add|set|remove)_(material|instance)' },
];

/** `WorldMirror` and `Lighting` of three-lighting, a WebGL 2 page's frame. */
export const MIRROR = [
  { name: 'mirror apply', match: '^apply$' },
  { name: 'mirror prepare', match: '^prepare$' },
  { name: 'lighting render', match: '^render$' },
];
