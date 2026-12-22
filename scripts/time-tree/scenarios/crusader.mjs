// Crusader's browser version (its own three.js renderer over `crusader-web`'s simulation): the
// startup to a playable menu, then a conquest of 24 a side with everyone on AI.
export const query = 'mode=conquest';
export const ready = "document.getElementById('watch')?.disabled === false";
export const frames = Number(process.env.FRAMES ?? 600);
export const play = async (page) => {
  await page.click('#battle');
  await page.click('#watch');
};
export const rules = [
  {
    name: 'game frame',
    match: '^loop$',
    children: [
      { name: 'simulation', match: '^step$|crusader_sim|crusader_web', children: [
        { name: 'physics', match: 'physics|move_characters|contact|broad' },
        { name: 'decisions', match: '::(ai|brain|bot|think)|decide' },
        { name: 'melee', match: 'melee|strike|blade' },
        { name: 'terrain', match: 'terrain|height|noise' },
        { name: 'posing', match: 'pose|figures|palette|skeleton' },
      ] },
      { name: 'draw', match: '^render$|renderBufferDirect|WebGLRenderer' },
      { name: 'compose', match: '^compose$' },
      { name: 'HUD', match: '^hud$' },
    ],
  },
  { name: 'decode and pack textures', match: '^(pixels|pack|decodeLayer|layers)$' },
  { name: 'load models and textures', match: 'GLTF|parse|[Ll]oader|[Mm]eshopt|decode|texImage|uploadTexture' },
  {
    name: 'build the field',
    match: '^create$|terrain|scenery|ground',
    children: [
      { name: 'navigation', match: 'nav::' },
      { name: 'terrain', match: 'terrain::' },
      { name: 'layout', match: 'layout::' },
      { name: 'physics', match: '[Pp]hysics' },
      { name: 'ground and scenery meshes', match: '^(Ground|Field|Scenery|raise|build)' },
    ],
  },
  { name: 'compile programs', match: 'compile|getProgram|WebGLProgram|linkProgram|getProgramParameter' },
];
