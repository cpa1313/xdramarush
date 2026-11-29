#!/usr/bin/env node
/* Functional test of the index.html engine outside the browser:
 * - extracts the first <script> block (engine) from index.html
 * - polyfills ImageData / window
 * - builds a synthetic 480x270 frame, mosaics + blurs a region
 * - runs detectFrame, then restoreRegion for both types
 * - reports detection boxes and PSNR before/after
 */
'use strict';
const fs = require('fs');
const path = require('path');
const html = fs.readFileSync(
  path.join(__dirname, '..', 'index.html'), 'utf8');
const m = html.match(/<script>([\s\S]*?)<\/script>/);
if (!m) { console.error('no script block found'); process.exit(1); }

global.window = globalThis;
global.ImageData = class {
  constructor(a, b, c) {
    if (typeof a === 'number') {
      this.width = a; this.height = b;
      this.data = new Uint8ClampedArray(a * b * 4);
    } else {
      this.data = a; this.width = b; this.height = c;
    }
  }
};

eval(m[1]);

const W = 480, H = 270;
const clamp = (v) => v < 0 ? 0 : v > 255 ? 255 : v;

/* ---- build the synthetic frame (mini version of the demo scene) ---- */
const orig = new ImageData(W, H);
const lum = (x, y, t) =>
  128 + 110 * Math.sin(0.022 * x + 0.014 * y + t) +
  90 * Math.sin(-0.016 * x + 0.024 * y + t + 2.1);
for (let y = 0; y < H; y++) {
  for (let x = 0; x < W; x++) {
    const i = (y * W + x) * 4;
    const v = lum(x, y, 0.3);
    orig.data[i] = clamp(128 + 100 * Math.sin(0.020 * x + 0.012 * y));
    orig.data[i + 1] = clamp(128 + 100 * Math.sin(0.024 * x - 0.016 * y + 2.1));
    orig.data[i + 2] = clamp(128 + 100 * Math.sin(-0.014 * x + 0.022 * y + 4.2));
    void v;
  }
}
// sign with text (rectangle + bars = high frequency)
for (let y = 60; y < 84; y++) {
  for (let x = 110; x < 186; x++) {
    const i = (y * W + x) * 4;
    orig.data[i] = 245; orig.data[i + 1] = 245; orig.data[i + 2] = 245;
  }
}
for (let y = 66; y < 76; y++) {
  for (let x = 118; x < 178; x++) {
    const i = (y * W + x) * 4;
    if ((x % 6) < 3) { orig.data[i] = 20; orig.data[i + 1] = 20; orig.data[i + 2] = 20; }
  }
}

/* gaussian blur helper for building the censored frame */
function blurCopy(src, x0, y0, x1, y1, sigma) {
  const W2 = src.width;
  const n = src.data.length;
  const out = new Uint8ClampedArray(src.data);
  // separable gaussian over the whole frame (small frame, fine for test)
  const planes = [[], [], []];
  for (let c = 0; c < 3; c++) {
    const p = new Float64Array(W2 * src.height);
    for (let i = 0; i < p.length; i++) p[i] = src.data[i * 4 + c];
    planes[c] = p;
  }
  const radius = Math.max(1, Math.round(sigma * 3));
  const k = [];
  let ksum = 0;
  for (let i = -radius; i <= radius; i++) {
    k.push(Math.exp(-i * i / (2 * sigma * sigma))); ksum += k[k.length - 1];
  }
  for (let i = 0; i < k.length; i++) k[i] /= ksum;
  const tmp = new Float64Array(n / 4);
  for (let c = 0; c < 3; c++) {
    const p = planes[c];
    for (let y = 0; y < src.height; y++) {
      for (let x = 0; x < W2; x++) {
        let acc = 0;
        for (let i = -radius; i <= radius; i++) {
          const xx = Math.min(W2 - 1, Math.max(0, x + i));
          acc += p[y * W2 + xx] * k[i + radius];
        }
        tmp[y * W2 + x] = acc;
      }
    }
    for (let y = 0; y < src.height; y++) {
      for (let x = 0; x < W2; x++) {
        let acc = 0;
        for (let i = -radius; i <= radius; i++) {
          const yy = Math.min(src.height - 1, Math.max(0, y + i));
          acc += tmp[yy * W2 + x] * k[i + radius];
        }
        if (x >= x0 && x < x1 && y >= y0 && y < y1) {
          out[(y * W2 + x) * 4 + c] = clamp(acc);
        }
      }
    }
  }
  return out;
}

/* censor: pixel box at (300,56)-(440,160) grid 8; blur box (150,75)-(285,175) */
const PX = { x0: 300, y0: 56, x1: 440, y1: 160 }, GRID = 8;
const BL = { x0: 150, y0: 75, x1: 285, y1: 175 };
const censored = new ImageData(new Uint8ClampedArray(orig.data), W, H);
// pixelate
{
  const x0 = PX.x0 - PX.x0 % GRID, y0 = PX.y0 - PX.y0 % GRID;
  const x1 = PX.x1, y1 = PX.y1;
  for (let cy = y0; cy < y1; cy += GRID) {
    for (let cx = x0; cx < x1; cx += GRID) {
      let sr = 0, sg = 0, sb = 0, n = 0;
      for (let y = cy; y < Math.min(cy + GRID, y1); y++) {
        for (let x = cx; x < Math.min(cx + GRID, x1); x++) {
          const i = (y * W + x) * 4;
          sr += censored.data[i]; sg += censored.data[i + 1]; sb += censored.data[i + 2]; n++;
        }
      }
      sr /= n; sg /= n; sb /= n;
      for (let y = cy; y < Math.min(cy + GRID, y1); y++) {
        for (let x = cx; x < Math.min(cx + GRID, x1); x++) {
          const i = (y * W + x) * 4;
          censored.data[i] = sr; censored.data[i + 1] = sg; censored.data[i + 2] = sb;
        }
      }
    }
  }
}
// blur
censored.data.set(blurCopy(censored, BL.x0, BL.y0, BL.x1, BL.y1, 4.5));

/* ---- detection ---- */
console.log('running detectFrame on synthetic frame...');
const t0 = Date.now();
const boxes = window.MRS.detectFrame(censored, W, H);
console.log(`detect: ${boxes.length} box(es) in ${Date.now() - t0} ms:`);
for (const b of boxes) {
  console.log(`  ${b.cls} (${b.x0},${b.y0})-(${b.x1},${b.y1}) g=${b.g}`);
}

/* ---- restoration with true boxes (manual mode) ---- */
function psnr(a, b) {
  let e = 0;
  for (let i = 0; i < a.data.length; i += 4) {
    for (let c = 0; c < 3; c++) {
      const d = a.data[i + c] - b.data[i + c];
      e += d * d;
    }
  }
  const mse = e / (a.data.length / 4 * 3);
  return 10 * Math.log10(255 * 255 / Math.max(mse, 1e-6));
}
function boxPSNR(a, b, box) {
  let e = 0, n = 0;
  for (let y = box.y0; y < box.y1; y++) {
    for (let x = box.x0; x < box.x1; x++) {
      for (let c = 0; c < 3; c++) {
        const d = a.data[(y * W + x) * 4 + c] - b.data[(y * W + x) * 4 + c];
        e += d * d; n++;
      }
    }
  }
  return 10 * Math.log10(255 * 255 / Math.max(e / n, 1e-6));
}

const restored = new ImageData(new Uint8ClampedArray(censored.data), W, H);
const settings = { sharpness: 0.35 * 0.8, feather: 8, sigmaOverride: 0, gridOverride: 0 };

// sigma estimate diagnostic
{
  const bw = BL.x1 - BL.x0, bh = BL.y1 - BL.y0;
  const rid = new ImageData(bw, bh);
  for (let y = 0; y < bh; y++) {
    for (let x = 0; x < bw; x++) {
      for (let c = 0; c < 3; c++) {
        rid.data[(y * bw + x) * 4 + c] =
          censored.data[((BL.y0 + y) * W + BL.x0 + x) * 4 + c];
      }
    }
  }
  const planes = window.MRS.planesFromImageData(rid);
  console.log('sigma estimate (true 4.5):', window.MRS.estimateSigmaPlanes(planes).toFixed(2));
}

let t1 = Date.now();
window.MRS.restoreRegion(restored,
  { x: PX.x0 - 16, y: PX.y0 - 16, w: PX.x1 - PX.x0 + 32, h: PX.y1 - PX.y0 + 32, type: 'pixel' },
  settings);
console.log(`pixel restore took ${Date.now() - t1} ms`);
t1 = Date.now();
window.MRS.restoreRegion(restored,
  { x: BL.x0, y: BL.y0, w: BL.x1 - BL.x0, h: BL.y1 - BL.y0, type: 'blur' }, settings);
console.log(`blur restore took ${Date.now() - t1} ms`);

console.log('\nPSNR vs original:');
console.log(`  pixel box: censored ${boxPSNR(censored, orig, PX).toFixed(2)} dB -> restored ${boxPSNR(restored, orig, PX).toFixed(2)} dB`);
console.log(`  blur  box: censored ${boxPSNR(censored, orig, BL).toFixed(2)} dB -> restored ${boxPSNR(restored, orig, BL).toFixed(2)} dB`);
console.log(`  whole frame: censored ${psnr(censored, orig).toFixed(2)} dB -> restored ${psnr(restored, orig).toFixed(2)} dB`);
console.log('\nENGINE TEST DONE');
