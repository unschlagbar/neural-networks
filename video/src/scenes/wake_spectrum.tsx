import {makeScene2D, Txt} from '@motion-canvas/2d';
import {all, createRef, createSignal, easeInOutCubic, linear, waitFor, waitUntil} from '@motion-canvas/core';

import {FONT} from '../lib/viz';
import {
  ACCENT, backdrop, BINS, Box, clamp, cmap, corners, drawWave, ease, FRAME, frameBox, hann, keyword, lerp, lerpBox,
  line, loudPower, loudRaw, loudWin, mixc, NMELS, Paint, rgb, TEAL, text, THEME, WAVE,
} from '../lib/wake';

// One 20 ms slice of the "Jarvis" take through the feature pipeline:
// window → FFT power → 80 mel bands → log → mean removed.
const PLOT = {x: 160, y: 420, w: 1600, h: 480};
const BASE = PLOT.y + PLOT.h;
const BIG: Box = {x: 160, y: 260, w: 1600, h: 520};
const TOP: Box = {x: 160, y: 110, w: 1600, h: 220};
const binX = (k: number) => PLOT.x + ((k + 0.5) * PLOT.w) / BINS;

const loudLog = keyword.logmel[keyword.loud];
const loudFeat = keyword.feat[keyword.loud];
const db = loudPower.map(p => 10 * Math.log10(p + 1e-10));
const dbMax = Math.max(...db);
const rawPeak = Math.max(...loudRaw.map(Math.abs));
const winPeak = Math.max(...loudWin.map(Math.abs));

function melBar(m: number): Box {
  const h = keyword.nLog(loudLog[m]) * PLOT.h;
  return {x: PLOT.x + (m * PLOT.w) / NMELS + 2, y: BASE - h, w: PLOT.w / NMELS - 4, h};
}

function cell(m: number): Box {
  return {x: 900, y: 140 + (NMELS - 1 - m) * 10, w: 120, h: 10.5};
}

export default makeScene2D(function* (view) {
  view.fill(THEME.bgOuter);
  view.add(backdrop());

  const grow = createSignal(0);
  const envelope = createSignal(0);
  const apply = createSignal(0);
  const up = createSignal(0);
  const frameA = createSignal(1);
  const bars = createSignal(0);
  const specA = createSignal(1);
  const hzA = createSignal(0);
  const tri = createSignal(0);
  const triA = createSignal(1);
  const melGrow = createSignal(0);
  const melMove = createSignal(0);
  const bandA = createSignal(0);
  const colorP = createSignal(0);
  const stack = createSignal(0);
  const featP = createSignal(0);
  const colLabels = createSignal(0);
  const caption = createRef<Txt>();

  const paint = (ctx: CanvasRenderingContext2D) => {
    // The slice, lifted out of the waveform.
    if (frameA() > 0) {
      ctx.save();
      ctx.globalAlpha = frameA();
      const g = grow();
      ctx.globalAlpha = frameA() * (1 - g);
      drawWave(ctx, keyword.samples, 0, keyword.samples.length, 100, 540, 1720, 280, 0.95 / keyword.peak, WAVE);
      ctx.globalAlpha = frameA();
      const b = lerpBox(lerpBox(frameBox(keyword.loud), BIG, g), TOP, up());
      ctx.fillStyle = THEME.window;
      ctx.fillRect(b.x, b.y, b.w, b.h);
      ctx.strokeStyle = ACCENT;
      ctx.lineWidth = 3;
      ctx.strokeRect(b.x, b.y, b.w, b.h);
      const peak = lerp(rawPeak, winPeak, apply());
      const scale = lerp(0.95 / keyword.peak, 0.9 / peak, g);
      const samples = loudRaw.map((v, i) => v * lerp(1, hann[i], apply()));
      drawWave(ctx, samples, 0, FRAME - 1, b.x, b.y + b.h / 2, b.w, b.h / 2, scale, WAVE, 2.5);
      if (envelope() > 0) {
        ctx.globalAlpha = frameA() * envelope();
        ctx.strokeStyle = ACCENT;
        ctx.lineWidth = 2.5;
        ctx.setLineDash([10, 8]);
        for (const sign of [1, -1]) {
          ctx.beginPath();
          for (let i = 0; i < FRAME; i++) {
            const x = b.x + (i / (FRAME - 1)) * b.w, y = b.y + b.h / 2 - sign * hann[i] * 0.9 * (b.h / 2);
            if (i) ctx.lineTo(x, y);
            else ctx.moveTo(x, y);
          }
          ctx.stroke();
        }
        ctx.setLineDash([]);
      }
      ctx.restore();
    }

    // FFT power, dB, the top 70 dB.
    if (specA() > 0 && bars() > 0) {
      ctx.save();
      ctx.globalAlpha = specA();
      ctx.fillStyle = '#4fa3b8';
      const s = bars() * 1.2, bw = PLOT.w / BINS;
      for (let k = 0; k < BINS; k++) {
        const g = ease(clamp((s - (k / BINS) * 0.6) / 0.6));
        const h = clamp((db[k] - (dbMax - 70)) / 70) * PLOT.h * g;
        ctx.fillRect(PLOT.x + k * bw + 0.5, BASE - h, Math.max(1, bw - 1), h);
      }
      ctx.restore();
    }
    if (hzA() > 0) {
      ctx.save();
      ctx.globalAlpha = hzA();
      line(ctx, PLOT.x, BASE, PLOT.x + PLOT.w, BASE, THEME.dim, 1.5);
      ctx.restore();
      for (let hz = 0; hz <= 8000; hz += 1000) {
        const x = PLOT.x + (hz / 8000) * PLOT.w;
        text(ctx, hz ? `${hz / 1000} kHz` : '0', x, BASE + 40, 24, {align: 'center', color: THEME.dim, weight: 500, alpha: hzA()});
      }
      text(ctx, 'pitch →', PLOT.x + PLOT.w, BASE + 80, 24, {align: 'right', color: THEME.dim, weight: 500, alpha: hzA()});
    }

    // Mel triangles: narrow at low pitches, wide at high ones.
    const shown = Math.floor(tri() * NMELS);
    if (shown > 0 && triA() > 0) {
      ctx.save();
      ctx.globalAlpha = triA();
      ctx.lineWidth = 2;
      for (let m = 0; m < shown; m++) {
        const [l, c, r] = [corners[m], corners[m + 1], corners[m + 2]];
        ctx.strokeStyle = `hsl(${(m * 37) % 360} 75% 65%)`;
        ctx.beginPath();
        ctx.moveTo(binX(l), BASE);
        ctx.lineTo(binX(c), BASE - PLOT.h * 0.9);
        ctx.lineTo(binX(r), BASE);
        ctx.stroke();
      }
      ctx.restore();
    }

    // 80 band energies, then a column of colours.
    if (melGrow() > 0) {
      const stacking = colorP() > 0 || stack() > 0;
      const s = stack() * 1.84;
      for (let m = 0; m < NMELS; m++) {
        let b: Box;
        let col = TEAL;
        if (!stacking) {
          const [l, c, r] = [corners[m], corners[m + 1], corners[m + 2]];
          const h = keyword.nLog(loudLog[m]) * PLOT.h * melGrow();
          const w0 = Math.max(3, (binX(r) - binX(l)) * 0.5);
          b = lerpBox({x: binX(c) - w0 / 2, y: BASE - h, w: w0, h}, melBar(m), melMove());
        } else {
          b = lerpBox(melBar(m), cell(m), ease(clamp((s - m * 0.008) / 1.2)));
          col = mixc(mixc(TEAL, cmap(keyword.nLog(loudLog[m])), colorP()), cmap(keyword.nFeat(loudFeat[m])), featP());
        }
        ctx.fillStyle = rgb(col);
        ctx.fillRect(b.x, b.y, b.w, b.h);
      }
    }
    if (bandA() > 0) {
      ctx.save();
      ctx.globalAlpha = bandA();
      line(ctx, PLOT.x, BASE, PLOT.x + PLOT.w, BASE, THEME.dim, 1.5);
      ctx.restore();
      text(ctx, '80 bands, low → high', PLOT.x + PLOT.w / 2, BASE + 50, 28, {align: 'center', color: THEME.dim, weight: 500, alpha: bandA()});
    }
    if (colLabels() > 0) {
      const a = colLabels();
      text(ctx, 'low pitch', 870, 940, 26, {align: 'right', color: THEME.dim, weight: 500, alpha: a});
      text(ctx, 'high pitch', 870, 160, 26, {align: 'right', color: THEME.dim, weight: 500, alpha: a});
      ctx.save();
      ctx.globalAlpha = a;
      line(ctx, 1045, 140, 1045, 940, THEME.dim, 2);
      ctx.restore();
      text(ctx, '80 numbers', 1070, 552, 34, {alpha: a});
    }
  };

  view.add(
    <>
      <Paint paint={paint} />
      <Txt ref={caption} y={490} fontFamily={FONT} fontSize={36} fill={THEME.text} opacity={0} />
    </>,
  );

  caption().text('take one slice');
  yield* all(grow(1, 1, easeInOutCubic), caption().opacity(1, 0.5));

  yield* waitUntil('window');
  yield* all(caption().text('fade its edges in and out', 0.5), envelope(1, 0.6));
  yield* apply(1, 1.4, easeInOutCubic);
  yield* caption().text('so the cut itself does not sound like a click', 0.5);
  yield* envelope(0.4, 0.8);

  yield* waitUntil('fft');
  yield* all(up(1, 0.8, easeInOutCubic), caption().text('which pitches are in this slice?', 0.5));
  yield* all(bars(1, 1.6, linear), hzA(1, 0.6));
  yield* caption().text('the FFT measures each one: 257 values', 0.5);

  yield* waitUntil('mel');
  yield* all(frameA(0, 0.6), caption().text('we hear low pitches in much more detail', 0.5));
  yield* tri(1, 2.2, linear);
  yield* waitUntil('bands');
  yield* all(specA(0.25, 0.8), caption().text('so the pitches are grouped like an ear does it', 0.5));
  yield* melGrow(1, 0.6);
  yield* all(melMove(1, 1.6, easeInOutCubic), triA(0, 1), hzA(0, 0.8), specA(0, 1.2));
  yield* all(bandA(1, 0.5), caption().text('257 values become 80', 0.5));

  yield* waitUntil('column');
  yield* all(bandA(0, 0.4), colorP(1, 0.8), caption().text('each band becomes a colour', 0.5));
  yield* stack(1, 1.8, linear);
  yield* all(colLabels(1, 0.6), caption().text('stacked: low pitches at the bottom', 0.5));

  yield* waitUntil('mean');
  yield* all(featP(1, 1), caption().text('subtract the average: loud and quiet look alike', 0.5));
  yield* waitFor(1);
  yield* caption().text('80 numbers per slice. This is what the model gets.', 0.5);

  yield* waitFor(2);
});
