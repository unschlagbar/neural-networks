import {Gradient, Node, NodeProps, Rect} from '@motion-canvas/2d';

import data from '../data/wake.json';
import {C, FONT} from './viz';

// Real features from `cargo run --release --example viz_wake`, the pipeline of
// smart-light/src/features.rs: 20 ms frames, symmetric Hann, 512-point FFT,
// 80 HTK mel bands, log, frame mean removed.
export const SR = data.sampleRate;
export const FRAME = data.frame;
export const BINS = data.nFft / 2 + 1;
export const NMELS = data.centersHz.length;
export const corners: number[] = data.corners;
export const centersHz: number[] = data.centersHz;
export const hann = Array.from({length: FRAME}, (_, i) => 0.5 * (1 - Math.cos((2 * Math.PI * i) / (FRAME - 1))));

export const W = 1920;
export const H = 1080;
/** Warm dark neutrals shared by every wake scene; blue and orange are the accents. */
export const THEME = {
  bgInner: '#29231e',
  bgOuter: '#13100e',
  window: '#1f1b18',
  titleBar: '#29241f',
  border: '#3b342e',
  text: '#f1ebe3',
  dim: '#9a9189',
};

/** Full-frame radial glow behind a scene; add it first. */
export function backdrop() {
  return new Rect({
    width: 1920,
    height: 1080,
    fill: new Gradient({
      type: 'radial',
      fromRadius: 0,
      toRadius: 1150,
      stops: [
        {offset: 0, color: THEME.bgInner},
        {offset: 1, color: THEME.bgOuter},
      ],
    }),
  });
}

export const WAVE = '#6fb3e0';
export const ACCENT = C.orange;
export const TEAL = [80, 200, 200];

export const clamp = (v: number, a = 0, b = 1) => Math.max(a, Math.min(b, v));
export const lerp = (a: number, b: number, p: number) => a + (b - a) * p;
export const ease = (p: number) => (p < 0.5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2);

export interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
}
export const lerpBox = (a: Box, b: Box, p: number): Box => ({
  x: lerp(a.x, b.x, p),
  y: lerp(a.y, b.y, p),
  w: lerp(a.w, b.w, p),
  h: lerp(a.h, b.h, p),
});

function pct(values: number[], q: number) {
  const s = Float32Array.from(values).sort();
  return s[Math.min(s.length - 1, Math.max(0, Math.floor(q * (s.length - 1))))];
}

// Magma, sampled.
const STOPS = [
  [0, 0, 0, 4], [0.13, 28, 16, 68], [0.25, 79, 18, 123], [0.38, 129, 37, 129], [0.5, 181, 54, 122],
  [0.63, 229, 80, 100], [0.75, 251, 135, 97], [0.88, 254, 194, 135], [1, 252, 253, 191],
];
const LUT: number[][] = [];
for (let i = 0; i < 256; i++) {
  const v = i / 255;
  let j = 0;
  while (j < STOPS.length - 2 && v > STOPS[j + 1][0]) j++;
  const a = STOPS[j], b = STOPS[j + 1], f = (v - a[0]) / (b[0] - a[0]);
  LUT.push([0, 1, 2].map(c => Math.round(a[c + 1] + (b[c + 1] - a[c + 1]) * f)));
}
export const cmap = (v: number) => LUT[Math.round(clamp(v) * 255)];
export const rgb = (c: number[]) => `rgb(${c[0] | 0},${c[1] | 0},${c[2] | 0})`;
export const mixc = (a: number[], b: number[], p: number) => [0, 1, 2].map(i => a[i] + (b[i] - a[i]) * p);

export class WakeClip {
  readonly name: string;
  readonly loud: number;
  readonly logmel: number[][];
  readonly feat: number[][];
  readonly n: number;
  readonly samples: number[];
  readonly peak: number;
  readonly lo: number;
  readonly hi: number;
  readonly fr: number;
  imgLog: HTMLCanvasElement;
  imgFeat: HTMLCanvasElement;

  constructor(c: {name: string; loud: number; logmel: number[][]; feat: number[][]; samples?: number[]}) {
    this.name = c.name;
    this.loud = c.loud;
    this.logmel = c.logmel;
    this.feat = c.feat;
    this.n = c.logmel.length;
    this.samples = c.samples ?? [];
    this.peak = Math.max(1e-9, ...this.samples.map(Math.abs));
    this.lo = pct(c.logmel.flat(), 0.05);
    this.hi = Math.max(...c.logmel.flat());
    this.fr = Math.max(1e-3, ...c.feat.flat().map(Math.abs));
    this.imgLog = this.image(false);
    this.imgFeat = this.image(true);
  }

  get seconds() {
    return (this.n * FRAME) / SR;
  }

  nLog(v: number) {
    return clamp((v - this.lo) / (this.hi - this.lo));
  }

  nFeat(v: number) {
    return clamp(0.5 + v / (2 * this.fr));
  }

  private image(model: boolean) {
    const cv = document.createElement('canvas');
    cv.width = this.n;
    cv.height = NMELS;
    const g = cv.getContext('2d')!;
    const img = g.createImageData(this.n, NMELS);
    for (let x = 0; x < this.n; x++) {
      for (let m = 0; m < NMELS; m++) {
        const col = cmap(model ? this.nFeat(this.feat[x][m]) : this.nLog(this.logmel[x][m]));
        const o = ((NMELS - 1 - m) * this.n + x) * 4;
        img.data.set([col[0], col[1], col[2], 255], o);
      }
    }
    g.putImageData(img, 0, 0);
    return cv;
  }
}

export const clips = data.clips.map(c => new WakeClip(c));
export const keyword = clips[0];
export const loudRaw: number[] = data.clips[0].loudRaw!;
export const loudWin: number[] = data.clips[0].loudWin!;
export const loudPower: number[] = data.clips[0].loudPower!;

/**
 * Runs `paint` with plain canvas calls in a top-left 1920x1080 space, so the
 * animation state lives in signals the scene tweens.
 */
export class Paint extends Node {
  private readonly paint: (ctx: CanvasRenderingContext2D) => void;

  constructor(props: NodeProps & {paint: (ctx: CanvasRenderingContext2D) => void}) {
    super(props);
    this.paint = props.paint;
  }

  protected override draw(ctx: CanvasRenderingContext2D) {
    ctx.save();
    ctx.translate(-W / 2, -H / 2);
    this.paint(ctx);
    ctx.restore();
    this.drawChildren(ctx);
  }
}

export function text(
  ctx: CanvasRenderingContext2D,
  s: string,
  x: number,
  y: number,
  size: number,
  opt: {alpha?: number; color?: string; weight?: number; align?: CanvasTextAlign} = {},
) {
  if ((opt.alpha ?? 1) <= 0) return;
  ctx.save();
  ctx.globalAlpha *= opt.alpha ?? 1;
  ctx.fillStyle = opt.color ?? THEME.text;
  ctx.font = `${opt.weight ?? 600} ${size}px ${FONT}`;
  ctx.textAlign = opt.align ?? 'left';
  ctx.textBaseline = 'alphabetic';
  ctx.fillText(s, x, y);
  ctx.restore();
}

export function line(
  ctx: CanvasRenderingContext2D,
  x0: number, y0: number, x1: number, y1: number,
  color: string, lw = 1,
) {
  ctx.strokeStyle = color;
  ctx.lineWidth = lw;
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.lineTo(x1, y1);
  ctx.stroke();
}

/** Samples a..b of `arr` across width w; min/max per pixel when dense. */
export function drawWave(
  ctx: CanvasRenderingContext2D,
  arr: ArrayLike<number>,
  a: number, b: number,
  x: number, yc: number, w: number, hh: number,
  scale: number, color: string, lw = 2,
) {
  const spp = (b - a) / w;
  ctx.strokeStyle = color;
  ctx.beginPath();
  if (spp > 2) {
    ctx.lineWidth = 1.4;
    for (let px = 0; px < w; px++) {
      const i0 = Math.max(0, Math.floor(a + px * spp));
      const i1 = Math.min(arr.length, Math.floor(a + (px + 1) * spp));
      let mn = 0, mx = 0;
      for (let i = i0; i < i1; i++) {
        const v = arr[i];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
      }
      ctx.moveTo(x + px + 0.5, yc - mx * scale * hh);
      ctx.lineTo(x + px + 0.5, yc - mn * scale * hh + 1);
    }
  } else {
    ctx.lineWidth = lw;
    let first = true;
    for (let i = Math.max(0, Math.floor(a)); i <= Math.min(arr.length - 1, Math.ceil(b)); i++) {
      const px = x + (i - a) / spp, py = yc - arr[i] * scale * hh;
      if (first) {
        ctx.moveTo(px, py);
        first = false;
      } else ctx.lineTo(px, py);
    }
  }
  ctx.stroke();
}

/** Mel-axis labels left of a spectrogram, and seconds below it. */
export function specAxes(ctx: CanvasRenderingContext2D, b: Box, seconds: number, alpha = 1) {
  for (const hz of [250, 500, 1000, 2000, 4000, 7000]) {
    let best = 0;
    for (let m = 0; m < NMELS; m++) if (Math.abs(centersHz[m] - hz) < Math.abs(centersHz[best] - hz)) best = m;
    const y = b.y + b.h - ((best + 0.5) / NMELS) * b.h;
    text(ctx, hz >= 1000 ? `${hz / 1000} kHz` : `${hz} Hz`, b.x - 14, y + 8, 22, {align: 'right', color: THEME.dim, weight: 500, alpha});
  }
  const step = seconds > 4 ? 1 : 0.25;
  for (let s = 0; s <= seconds + 1e-6; s += step) {
    text(ctx, `${s}s`, b.x + (s / seconds) * b.w, b.y + b.h + 34, 22, {align: 'center', color: THEME.dim, weight: 500, alpha});
  }
}

/** Where frame i sits in the full-width waveform of `keyword`. */
export function frameBox(i: number): Box {
  const fw = (FRAME / keyword.samples.length) * 1720;
  return {x: 100 + i * fw, y: 260, w: fw, h: 560};
}
