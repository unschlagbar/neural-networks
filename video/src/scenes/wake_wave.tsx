import {makeScene2D, Txt} from '@motion-canvas/2d';
import {all, createRef, createSignal, easeInOutCubic, easeOutCubic, linear, waitFor, waitUntil} from '@motion-canvas/core';

import {FONT} from '../lib/viz';
import {ACCENT, backdrop, THEME, clamp, drawWave, FRAME, frameBox, keyword, lerp, line, Paint, text, WAVE} from '../lib/wake';

// A real "Jarvis" take: the waveform, zoomed down to single samples, then cut
// into the 20 ms frames the features are computed on.
const N = keyword.samples.length;
const CENTER = keyword.loud * FRAME + FRAME / 2;
const ZOOM_SAMPLES = 160;
const LABELLED = [CENTER - 24, CENTER, CENTER + 24];

export default makeScene2D(function* (view) {
  view.fill(THEME.bgOuter);
  view.add(backdrop());

  const reveal = createSignal(0);
  const zoom = createSignal(0);
  const labels = createSignal(0);
  const slices = createSignal(0);
  const highlight = createSignal(0);
  const caption = createRef<Txt>();

  const paint = (ctx: CanvasRenderingContext2D) => {
    const p = zoom();
    const w = N * Math.pow(ZOOM_SAMPLES / N, p);
    const a = CENTER - lerp(CENTER / N, 0.5, p) * w;
    const spp = w / 1720;
    const scale = 0.95 / keyword.peak;

    ctx.save();
    ctx.beginPath();
    ctx.rect(100, 0, 1720 * reveal(), 1080);
    ctx.clip();
    line(ctx, 100, 540, 1820, 540, THEME.border, 1);
    drawWave(ctx, keyword.samples, a, a + w, 100, 540, 1720, 280, scale, WAVE, spp < 0.6 ? 1.5 : 2.5);

    const dots = clamp((0.6 - spp) / 0.3);
    if (dots > 0) {
      ctx.globalAlpha = dots;
      const r = Math.min(7, 0.3 / spp);
      for (let i = Math.max(0, Math.ceil(a)); i <= Math.min(N - 1, Math.floor(a + w)); i++) {
        const x = 100 + (i - a) / spp, y = 540 - keyword.samples[i] * scale * 280;
        line(ctx, x, 540, x, y, WAVE + '55', 1);
        ctx.fillStyle = ACCENT;
        ctx.beginPath();
        ctx.arc(x, y, r, 0, 2 * Math.PI);
        ctx.fill();
      }
      ctx.globalAlpha = 1;
      for (const i of LABELLED) {
        const v = keyword.samples[i];
        const x = 100 + (i - a) / spp, y = 540 - v * scale * 280;
        text(ctx, v.toFixed(3), x, y + (v >= 0 ? -24 : 46), 26, {align: 'center', alpha: labels() * dots, weight: 700});
      }
    }
    ctx.restore();

    const k = Math.floor(slices() * keyword.n);
    for (let i = 0; i < k; i++) {
      const b = frameBox(i);
      ctx.fillStyle = i % 2 ? '#ffffff10' : '#ffffff22';
      ctx.fillRect(b.x, b.y, b.w, b.h);
      line(ctx, b.x, b.y, b.x, b.y + b.h, '#ffffff30', 1);
    }
    if (highlight() > 0) {
      const b = frameBox(keyword.loud);
      ctx.save();
      ctx.globalAlpha = highlight();
      ctx.strokeStyle = ACCENT;
      ctx.lineWidth = 4;
      ctx.strokeRect(b.x, b.y, b.w, b.h);
      ctx.restore();
      text(ctx, '20 ms = 320 numbers', b.x + b.w / 2, b.y - 20, 30, {align: 'center', color: ACCENT, alpha: highlight()});
    }
  };

  view.add(
    <>
      <Paint paint={paint} />
      <Txt ref={caption} y={470} fontFamily={FONT} fontSize={36} fill={THEME.text} opacity={0} />
    </>,
  );

  caption().text('a microphone measures air pressure');
  yield* all(reveal(1, 1.5, linear), caption().opacity(1, 0.5));
  yield* waitFor(0.6);
  yield* caption().text('16,000 times every second', 0.5);

  yield* waitUntil('zoom');
  yield* caption().text('zoom in…', 0.4);
  yield* zoom(1, 3.2, easeInOutCubic);
  yield* all(caption().text('…and sound is just a list of numbers', 0.5), labels(1, 0.6));

  yield* waitUntil('count');
  yield* caption().text(`this "Jarvis": ${N.toLocaleString('en')} numbers`, 0.5);

  yield* waitUntil('slice');
  yield* all(zoom(0, 1.6, easeInOutCubic), labels(0, 0.4), caption().text('cut it into short slices', 0.5));
  yield* slices(1, 2.4, easeOutCubic);
  yield* caption().text('20 ms each, 50 slices per second', 0.5);
  yield* highlight(1, 0.6);

  yield* waitFor(1.5);
});
