import {makeScene2D, Txt} from '@motion-canvas/2d';
import {all, createRef, createSignal, easeInOutCubic, linear, waitFor, waitUntil} from '@motion-canvas/core';

import {FONT} from '../lib/viz';
import {ACCENT, backdrop, THEME, Box, clamp, clips, drawWave, ease, keyword, line, NMELS, Paint, specAxes, text, WAVE} from '../lib/wake';

// Every slice's 80 numbers side by side: the word as a picture, then the
// other clips next to it.
const SPEC: Box = {x: 160, y: 380, w: 1600, h: 580};
const GRID: Box = {x: 100, y: 120, w: 1720, h: 820};
const SLOWDOWN = 3;

export default makeScene2D(function* (view) {
  view.fill(THEME.bgOuter);
  view.add(backdrop());

  const waveA = createSignal(0);
  const build = createSignal(0);
  const featP = createSignal(0);
  const soloA = createSignal(1);
  const grid = createSignal(0);
  const caption = createRef<Txt>();

  const shown = clips.slice(0, 6);
  const cols = shown.length <= 3 ? 1 : 2;
  const rows = Math.ceil(shown.length / cols);
  const maxSeconds = Math.max(...shown.map(c => c.seconds));

  const spectrogram = (ctx: CanvasRenderingContext2D, c: typeof keyword, b: Box, frames: number, alpha: number) => {
    if (frames <= 0 || alpha <= 0) return;
    const w = (frames / c.n) * b.w;
    ctx.save();
    ctx.imageSmoothingEnabled = false;
    ctx.globalAlpha = alpha;
    ctx.drawImage(c.imgLog, 0, 0, frames, NMELS, b.x, b.y, w, b.h);
    ctx.globalAlpha = alpha * featP();
    ctx.drawImage(c.imgFeat, 0, 0, frames, NMELS, b.x, b.y, w, b.h);
    ctx.restore();
  };

  const paint = (ctx: CanvasRenderingContext2D) => {
    const solo = soloA();
    if (solo > 0) {
      ctx.save();
      ctx.globalAlpha = solo * waveA();
      drawWave(ctx, keyword.samples, 0, keyword.samples.length, SPEC.x, 220, SPEC.w, 100, 0.95 / keyword.peak, WAVE);
      ctx.restore();
      ctx.save();
      ctx.globalAlpha = solo;
      ctx.fillStyle = THEME.window;
      ctx.fillRect(SPEC.x, SPEC.y, SPEC.w, SPEC.h);
      ctx.restore();
      const k = Math.min(keyword.n, Math.ceil(build() * keyword.n));
      spectrogram(ctx, keyword, SPEC, k, solo);
      if (build() > 0 && build() < 1) {
        const x = SPEC.x + build() * SPEC.w;
        ctx.save();
        ctx.globalAlpha = solo;
        line(ctx, x, 110, x, SPEC.y + SPEC.h, ACCENT, 3);
        ctx.restore();
      }
      specAxes(ctx, SPEC, Math.floor(keyword.seconds * 4) / 4, solo * waveA());
    }

    const g = grid();
    if (g > 0) {
      const gap = 30;
      const cw = (GRID.w - gap * (cols - 1)) / cols, ch = (GRID.h - gap * (rows - 1)) / rows;
      const s = g * (0.6 + 0.4 * (shown.length - 1));
      shown.forEach((c, i) => {
        const a = ease(clamp((s - i * 0.4) / 0.6));
        const x = GRID.x + (i % cols) * (cw + gap), y = GRID.y + Math.floor(i / cols) * (ch + gap);
        spectrogram(ctx, c, {x, y: y + 44, w: (cw * c.seconds) / maxSeconds, h: ch - 44}, c.n, a);
        text(ctx, c.name, x, y + 32, 30, {alpha: a, weight: 700, color: i === 0 ? ACCENT : THEME.text});
      });
    }
  };

  view.add(
    <>
      <Paint paint={paint} />
      <Txt ref={caption} y={505} fontFamily={FONT} fontSize={36} fill={THEME.text} opacity={0} />
    </>,
  );

  caption().text('do that 50 times per second');
  yield* all(waveA(1, 0.6), caption().opacity(1, 0.5));
  yield* build(1, keyword.seconds * SLOWDOWN, linear);
  yield* caption().text('and the word becomes a picture', 0.5);

  yield* waitUntil('model_view');
  yield* all(featP(1, 1, easeInOutCubic), caption().text('average removed: exactly what the model sees', 0.5));

  yield* waitUntil('compare');
  yield* all(soloA(0, 0.6), caption().text('different words, different pictures', 0.5));
  yield* grid(1, 2, linear);
  yield* waitFor(0.8);
  yield* caption().text('the model learns what "Jarvis" looks like', 0.5);

  yield* waitFor(2);
});
