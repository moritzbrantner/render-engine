// Build Shooter with scripts/build-web.sh (keep the Wasm names). End on the
// first WebGL menu draw with both the fighters and the arena installed.
export const query = 'renderer=webgl2';
export const frames = 0;
export const ready = 'window.shooterMenu && window.timeTreeKitsDrawn';
export function init() {
  localStorage.setItem('shooter.graphics', 'potato');
  window.shooterTraceFrame = (payload) => {
    const frame = JSON.parse(payload);
    if (frame.ok && frame.rendered && frame.assetsReady) window.timeTreeKitsDrawn = true;
  };
}

export const rules = [
  { name: 'texture staging', match: 'transcode::|unpack|add_texture|upload_textures|#texture|textureFromData|importTexture|import_texture' },
  { name: 'mirror', match: 'WorldMirror|mirror::|mirror_changes|flush_uploads' },
  { name: 'render', match: 'renderPasses|renderScene|renderObjects|renderBuffer|lighting|compileShader|WebGLRenderer|renderObject' },
  { name: 'kits', match: 'load_kit|kit::|read_tar|robots::load' },
];
