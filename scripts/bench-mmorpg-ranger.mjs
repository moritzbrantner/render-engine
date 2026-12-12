// Run under scripts/gpu-timing.sh against the MMORPG's built ranger-loader.html.
import { chromium } from 'playwright';

const url = new URL(process.argv[2]);
url.searchParams.set('time', '0.625');
const browser = await chromium.launch({ args: ['--use-angle=vulkan', '--enable-features=Vulkan', '--ignore-gpu-blocklist'] });
try {
  const page = await browser.newPage({ viewport: { width: 320, height: 240 } });
  const pageFailure = new Promise((_, reject) => page.once('pageerror', reject));
  await Promise.race([pageFailure, measure(page)]);
} finally {
  await browser.close();
}

async function measure(page) {
  // Take over the demo's self-scheduling frame callback once its posed Ranger has loaded.
  // Leave the browser event loop free while streaming the character and its equipment.
  await page.addInitScript(() => {
    const schedule = window.requestAnimationFrame.bind(window);
    let running, garmentFrame;
    const gl = WebGL2RenderingContext.prototype;
    const shaders = new WeakSet(), programs = new WeakSet();
    const { shaderSource, attachShader, drawElements } = gl;
    gl.shaderSource = function (shader, source) {
      if (source.includes('uniform highp sampler2DArray normalMapTexture;') && source.includes('vGarmentLayer')) shaders.add(shader);
      return shaderSource.call(this, shader, source);
    };
    gl.attachShader = function (program, shader) {
      if (shaders.has(shader)) programs.add(program);
      return attachShader.call(this, program, shader);
    };
    gl.drawElements = function (...args) {
      const result = drawElements.apply(this, args);
      if (running && programs.has(this.getParameter(this.CURRENT_PROGRAM))) garmentFrame = running;
      return result;
    };
    window.requestAnimationFrame = callback => {
      if (running === callback && garmentFrame === callback && document.querySelector('#status')?.textContent?.startsWith('Default Ranger:')) {
        Object.assign(gl, { shaderSource, attachShader, drawElements });
        window.rangerGarmentPrograms = programs;
        window.rangerBenchmarkFrame = callback;
        return 0;
      }
      if (callback === window.rangerBenchmarkFrame) return 0;
      return schedule(now => {
        running = callback;
        try { callback(now); } finally { running = undefined; }
      });
    };
  });
  await page.goto(url.href);
  try {
    await page.waitForFunction(() => window.rangerBenchmarkFrame !== undefined, null, { polling: 100, timeout: 60_000 });
  } catch (error) {
    throw new Error('Ranger garment draw unavailable: ' + await page.locator('#status').textContent(), { cause: error });
  }
  const result = await page.evaluate(async () => {
    const canvas = document.querySelector('#ranger');
    const gl = canvas.getContext('webgl2');
    const readImage = () => {
      const image = new Uint8Array(canvas.width * canvas.height * 4);
      gl.readPixels(0, 0, canvas.width, canvas.height, gl.RGBA, gl.UNSIGNED_BYTE, image);
      return image;
    };
    let stable = 0, lastColors = 0;
    const start = performance.now();
    while (stable < 15) {
      await new Promise(requestAnimationFrame);
      window.rangerBenchmarkFrame(performance.now());
      const colors = new Set(new Uint32Array(readImage().buffer)).size;
      stable = colors > 20 && colors === lastColors ? stable + 1 : 0;
      lastColors = colors;
      if (performance.now() - start > 60_000) throw new Error('Ranger image failed to stabilize');
    }
    const cpu = [], complete = [], pixel = new Uint8Array(4);
    for (let i = 0; i < 80; i++) {
      const begin = performance.now();
      window.rangerBenchmarkFrame(begin);
      const submitted = performance.now();
      gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
      const end = performance.now();
      if (i >= 20) {
        cpu.push(submitted - begin);
        complete.push(end - begin);
      }
    }
    // Count a separate frame so the interception and full-image read stay outside both timers.
    let draws = 0, garmentDraws = 0;
    for (const name of ['drawElements', 'drawArrays', 'drawElementsInstanced', 'drawArraysInstanced']) {
      const draw = gl[name].bind(gl);
      gl[name] = (...args) => {
        draws++;
        if (window.rangerGarmentPrograms.has(gl.getParameter(gl.CURRENT_PROGRAM))) garmentDraws++;
        return draw(...args);
      };
    }
    window.rangerBenchmarkFrame(performance.now());
    const pixels = readImage();
    const colors = new Set(new Uint32Array(pixels.buffer)).size;
    if (gl.getError() || !garmentDraws || colors < 20) throw new Error('Expected a drawn Ranger garment');
    const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', pixels));
    const hash = Array.from(digest, v => v.toString(16).padStart(2, '0')).join('');
    const percentiles = times => {
      times.sort((a, b) => a - b);
      return { p50: times[29], p95: times[56] };
    };
    const info = gl.getExtension('WEBGL_debug_renderer_info');
    return { gpu: info ? gl.getParameter(info.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER),
      isolated: crossOriginIsolated, width: canvas.width, height: canvas.height, draws, garmentDraws, colors, hash,
      submitMs: percentiles(cpu), completeMs: percentiles(complete) };
  });
  console.log(JSON.stringify(result));
}
