// The shooter's scripted battle on Drydock (`?frames=`, exactly one tick a frame, the same fight
// every time): startup to the first presented frame of the match, then the fight. Build it with
// scripts/build-web.sh without --pages, which keeps the names.
import { FRAME, KITS } from '../rules.mjs';

export const query = 'renderer=webgpu&frames=600&map=drydock&loadout=warden';
// The scripted run hides the overlay at once: its first frame is the canvas's first real size.
export const ready = "window.timeTreeSubmits > 2";
export const init = () => {
  // Frames the page handed the GPU with something drawn.
  globalThis.timeTreeSubmits = 0;
  const end = globalThis.GPURenderPassEncoder?.prototype.end;
  if (!end) return;
  let drawn = 0;
  const draw = GPURenderPassEncoder.prototype.drawIndexed;
  GPURenderPassEncoder.prototype.drawIndexed = function (...a) {
    drawn++;
    return draw.apply(this, a);
  };
  GPURenderPassEncoder.prototype.end = function () {
    if (drawn > 20) globalThis.timeTreeSubmits++;
    drawn = 0;
    return end.call(this);
  };
};
export const frames = 480;
export const rules = [
  {
    name: 'engine frame',
    match: 'render_engine::renderer::Renderer>?::(prepare|encode|draw)|Renderer>::(prepare|encode)|get_current_texture|Queue>::submit',
    children: FRAME,
  },
  { name: 'load kits', match: 'load_kit|kit::|read_tar|unpack|Loader', children: KITS },
  {
    name: 'simulation',
    match: 'shooter_sim|Match>::(step|tick)',
    children: [
      { name: 'physics', match: 'physics|move_character|broad|contact|solver' },
      { name: 'bots', match: '::(bot|ai|brain|nav)' },
      { name: 'shots and rays', match: 'shot|weapon|ray|projectile' },
      { name: 'movement', match: 'movement|player' },
    ],
  },
  { name: 'pose robots', match: 'robots|palette|skin|locomotion|motion' },
  { name: 'effects', match: 'effects|particle' },
  { name: 'HUD', match: '::(ui|hud|overlay)' },
  { name: 'sound', match: 'sound|audio' },
  { name: 'arena and materials', match: 'arena|scene::|materials|textures' },
];
