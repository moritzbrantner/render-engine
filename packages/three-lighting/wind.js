// Foliage wind (render-engine `wind`, #273): a LitMaterial's vertices move in the Lighting's wind
// as `lit.wgsl`'s `wind_displace` moves them, in the main pass and in its shadows. `windDisplace`
// is the same reference as render-engine's `wind::displace`.

/** Lighting.wind's defaults (render-engine `Wind::default`): a light breeze along +x. */
export const DEFAULT_WIND = Object.freeze({ direction: [1, 0], strength: 0.5, gustStrength: 0.6, gustSpacing: 25, gustSpeed: 6 });

/** Where a material's branch and leaf weights come from (render-engine `WindWeights`). */
export const WIND_WEIGHTS = Object.freeze(['height', 'vertexColor']);

/** Grass `height` metres tall (render-engine `FoliageWind::grass`). */
export function grassWind(height) {
  return { sway: 0.2 * height, height, branch: 0, flutter: 0.02 * height, weights: 'height' };
}

/** A tree `height` metres tall with weights in its vertex colours (render-engine `FoliageWind::tree`). */
export function treeWind(height) {
  return { sway: 0.02 * height, height, branch: 0.08, flutter: 0.03, weights: 'vertexColor' };
}

/** A LitMaterial's `wind` parameter checked and filled in, or null. */
export function resolveWind(wind) {
  if (!wind) return null;
  const weights = wind.weights ?? 'height';
  if (!WIND_WEIGHTS.includes(weights)) throw new Error(`unknown wind weights ${weights}`);
  return Object.freeze({ sway: wind.sway ?? 0, height: wind.height ?? 1, branch: wind.branch ?? 0, flutter: wind.flutter ?? 0, weights });
}

/** The frame's wind as the shader reads it (render-engine `wind::frame_fields`): two vec4s. */
export function windFrameFields(wind) {
  if (!wind || !(wind.strength > 0)) return [[0, 0, 0, 0], [0, 0, 0, 0]];
  const w = { ...DEFAULT_WIND, ...wind };
  const [x, z] = w.direction;
  const length = Math.hypot(x, z);
  const [dx, dz] = length > 0 ? [x / length, z / length] : [1, 0];
  return [
    [dx, dz, w.strength, Math.max(w.gustStrength, 0)],
    [Math.max(w.gustSpacing, 0.01), w.gustSpeed, 0, 0],
  ];
}

/** The material's response as the shader reads it: sway, height, branch, flutter. */
export function windMaterialFields(plant) {
  return [plant.sway, Math.max(plant.height, 0.01), plant.branch, plant.flutter];
}

const TAU = 2 * Math.PI;
const fract = (x) => x - Math.floor(x);

/**
 * Where a vertex at `world` is drawn at `time` (s) on a plant whose origin is `origin`, with world
 * normal `normal` and vertex colour `color` (render-engine `wind::displace`).
 */
export function windDisplace(wind, plant, time, world, origin, normal, color) {
  const [frame, gust] = windFrameFields(wind);
  if (frame[2] <= 0) return [...world];
  const m = windMaterialFields(resolveWind(plant));
  const dir = [frame[0], 0, frame[1]];
  const phase = fract(origin[0] * 0.1031 + origin[2] * 0.1137) * TAU;
  const along = origin[0] * frame[0] + origin[2] * frame[1];
  const g = 0.5 + 0.5 * Math.sin((along - time * gust[1]) * (TAU / gust[0]));
  const strength = frame[2] * (1 + frame[3] * g * g);
  const h = Math.min(Math.max(world[1] - origin[1], 0) / m[1], 1);
  const vertexColor = resolveWind(plant).weights === 'vertexColor';
  const [branchW, flutterW, offset] = vertexColor ? [color[0], color[1], color[2] * TAU] : [h, h, 0];
  const lean = m[0] * strength * (0.75 + 0.25 * Math.sin(time * 1.3 + phase)) * h * h;
  const rest = world.map((v, i) => v - origin[i]);
  const bent = rest.map((v, i) => v + dir[i] * lean);
  const bentLength = Math.hypot(...bent);
  let p = bentLength > 0 ? bent.map((v, i) => origin[i] + v * (Math.hypot(...rest) / bentLength)) : [...world];
  const b = phase + offset + (world[0] + world[1] + world[2]) * 0.7;
  const bob = m[2] * strength * branchW * Math.sin(time * 3.1 + b);
  const flutter = m[3] * strength * flutterW * Math.sin(time * 9.7 + 2.3 * b);
  const up = [dir[0] * 0.5, 1, dir[2] * 0.5];
  p = p.map((v, i) => v + up[i] * bob + normal[i] * flutter);
  return p;
}

// GLSL: `windDisplace` for the lit and shadow vertex stages under LIT_WIND, with the frame's wind
// (`windFrame`, `windGust`: Lighting's) and the material's (`windMaterial`).
export const windVertex = /* glsl */ `
#ifdef LIT_WIND
uniform vec4 windFrame;
uniform vec4 windGust;
uniform vec4 windMaterial;
vec3 windDisplace(vec3 world, vec3 origin, vec3 normal, vec4 color) {
    if (windFrame.z <= 0.0) {
        return world;
    }
    const float TAU = 6.283185307179586;
    float time = windGust.z;
    vec4 m = windMaterial;
    vec3 dir = vec3(windFrame.x, 0.0, windFrame.y);
    float phase = fract(origin.x * 0.1031 + origin.z * 0.1137) * TAU;
    float along = origin.x * windFrame.x + origin.z * windFrame.y;
    float g = 0.5 + 0.5 * sin((along - time * windGust.y) * (TAU / windGust.x));
    float strength = windFrame.z * (1.0 + windFrame.w * g * g);
    float h = min(max(world.y - origin.y, 0.0) / m.y, 1.0);
#ifdef LIT_WIND_VERTEX_COLOR
    float branchW = color.r;
    float flutterW = color.g;
    float offset = color.b * TAU;
#else
    float branchW = h;
    float flutterW = h;
    float offset = 0.0;
#endif
    float lean = m.x * strength * (0.75 + 0.25 * sin(time * 1.3 + phase)) * h * h;
    vec3 rest = world - origin;
    vec3 bent = rest + dir * lean;
    float bentLength = length(bent);
    vec3 p = bentLength > 0.0 ? origin + bent * (length(rest) / bentLength) : world;
    float b = phase + offset + (world.x + world.y + world.z) * 0.7;
    p += (dir * 0.5 + vec3(0.0, 1.0, 0.0)) * (m.z * strength * branchW * sin(time * 3.1 + b));
    p += normal * (m.w * strength * flutterW * sin(time * 9.7 + 2.3 * b));
    return p;
}
#endif
`;
