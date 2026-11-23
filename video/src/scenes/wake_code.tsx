import {Circle, Code, LezerHighlighter, lines, makeScene2D, Rect, Txt} from '@motion-canvas/2d';
import {all, createRef, DEFAULT, easeOutCubic, Reference, waitFor, waitUntil} from '@motion-canvas/core';
import {HighlightStyle} from '@codemirror/language';
import {tags as t} from '@lezer/highlight';
import {parser} from '@lezer/rust';

import {FONT} from '../lib/viz';
import {backdrop, THEME} from '../lib/wake';

// Raw audio to mel features as one short function, built up a line per step,
// with two helpers peeking out. A simplified view of smart-light/src/features.rs.

const STYLE = HighlightStyle.define([
  {tag: [t.keyword, t.definitionKeyword, t.controlKeyword, t.modifier, t.moduleKeyword, t.operatorKeyword, t.self], color: '#ff8f70'},
  {tag: [t.function(t.variableName), t.function(t.propertyName), t.function(t.definition(t.variableName))], color: '#ffc966'},
  {tag: [t.typeName, t.className, t.macroName, t.namespace], color: '#7cc4e8'},
  {tag: [t.integer, t.float, t.number, t.bool], color: '#c9a2f2'},
  {tag: [t.lineComment, t.blockComment], color: '#8a7d70'},
  {tag: [t.string, t.character], color: '#b5dc7a'},
  {tag: [t.variableName, t.definition(t.variableName), t.propertyName], color: THEME.text},
  {tag: [t.operator, t.arithmeticOperator, t.compareOperator, t.definitionOperator, t.updateOperator, t.derefOperator, t.punctuation], color: '#e0b9a0'},
  {tag: [t.paren, t.brace, t.squareBracket, t.angleBracket, t.separator], color: '#cfc3b6'},
]);
const CONSTANT = '#8ee0b0';

/** The Rust grammar tags SCREAMING_CASE names as plain identifiers; colour them as constants. */
class RustHighlighter extends LezerHighlighter {
  override prepare(code: string) {
    const cache = super.prepare(code);
    if (!cache) return cache;
    cache.tree.iterate({
      enter: node => {
        if (node.node.firstChild) return;
        if (/^[A-Z][A-Z0-9_]+$/.test(code.slice(node.from, node.to))) {
          cache.colorLookup.set(`${node.from}:${node.to}`, CONSTANT);
        }
      },
    });
    return cache;
  }
}
const RUST = new RustHighlighter(parser, STYLE);

const COMMENT_COL = 46;
const STEPS: [string, string, string][] = [
  ['let faded = fade_edges(slice);', '// window', 'fade the edges'],
  ['let pitches = fft(&faded);', '// 257 values', 'FFT: how strong is each pitch'],
  ['let bands = mel_bands(&pitches);', '// 80 values', 'group the pitches like an ear: 80 bands'],
  ['let logs = bands.map(f32::ln);', '// like loudness', 'take the log, like we hear loudness'],
  ['let avg = logs.iter().sum::<f32>() / 80.0;', '', 'subtract the average'],
  ['logs.map(|v| v - avg)', '', ''],
];

const FADE_EDGES = `fn fade_edges(slice: &[f32]) -> Vec<f32> {
    let n = slice.len() as f32;
    slice.iter().enumerate()
        .map(|(i, s)| s * 0.5 * (1.0 - (TAU * i as f32 / n).cos()))
        .collect()
}`;

const MEL_BANDS = `// each band's triangle: (pitch bin, weight) pairs
const TRIANGLES: [&[(usize, f32)]; 80] = [/* built once from the mel scale */];

fn mel_bands(pitches: &[f32]) -> [f32; 80] {
    let mut bands = [0.0; 80];
    for (band, triangle) in bands.iter_mut().zip(&TRIANGLES) {
        *band = triangle.iter().map(|&(bin, w)| pitches[bin] * w).sum();
    }
    bands
}`;

const pad = (code: string, comment: string) => (comment ? code.padEnd(COMMENT_COL) + comment : code);

function source(steps: number) {
  const body = STEPS.slice(0, steps).map(([c, m]) => '            ' + pad(c, m));
  return [
    'fn mel_features(audio: &[f32]) -> Vec<[f32; 80]> {',
    '    audio',
    '        ' + pad('.chunks(320)', '    // 20 ms slices'),
    '        .map(|slice| {',
    ...body,
    '        })',
    '        .collect()',
    '}',
  ].join('\n');
}

const FULL = source(STEPS.length);

/** Zero-based line range from the first line containing `from` to the first containing `to`. */
function sel(src: string, from: string, to = from) {
  const ls = src.split('\n');
  const a = ls.findIndex(l => l.includes(from));
  const b = ls.findIndex(l => l.includes(to));
  if (a < 0 || b < 0) throw new Error(`wake_code: no line with "${a < 0 ? from : to}"`);
  return lines(a, b);
}

const TITLE_BAR = 56;

/** An editor window: rounded panel, title bar with three dots, code inside. */
function Window(props: {
  ref: Reference<Rect>;
  code: Reference<Code>;
  title: string;
  source: string;
  x: number;
  y: number;
  width: number;
  height: number;
  fontSize: number;
  opacity?: number;
  scale?: number;
}) {
  const {width: w, height: h} = props;
  return (
    <Rect
      ref={props.ref}
      x={props.x}
      y={props.y}
      width={w}
      height={h}
      radius={18}
      fill={THEME.window}
      stroke={THEME.border}
      lineWidth={2}
      shadowColor={'#000000aa'}
      shadowBlur={60}
      shadowOffsetY={24}
      clip
      opacity={props.opacity ?? 1}
      scale={props.scale ?? 1}
    >
      <Rect y={-h / 2 + TITLE_BAR / 2} width={w} height={TITLE_BAR} fill={THEME.titleBar} />
      <Rect y={-h / 2 + TITLE_BAR} width={w} height={2} fill={THEME.border} />
      {['#ff6b5f', '#ffbd2e', '#28c840'].map((c, i) => (
        <Circle x={-w / 2 + 34 + i * 30} y={-h / 2 + TITLE_BAR / 2} size={16} fill={c} />
      ))}
      <Txt y={-h / 2 + TITLE_BAR / 2} fontFamily={FONT} fontSize={22} fill={THEME.dim} text={props.title} />
      <Code
        ref={props.code}
        highlighter={RUST}
        x={-w / 2 + 48}
        y={-h / 2 + TITLE_BAR + 36}
        offset={[-1, -1]}
        fontFamily={FONT}
        fontSize={props.fontSize}
        code={props.source}
      />
    </Rect>
  );
}

export default makeScene2D(function* (view) {
  view.fill(THEME.bgOuter);
  view.add(backdrop());

  const main = createRef<Rect>();
  const code = createRef<Code>();
  const fadeWin = createRef<Rect>();
  const fadeCode = createRef<Code>();
  const melWin = createRef<Rect>();
  const melCode = createRef<Code>();
  const caption = createRef<Txt>();

  view.add(
    <>
      <Txt y={-455} fontFamily={FONT} fontSize={26} fill={THEME.dim} text="raw audio → mel features (simplified)" />
      <Window ref={main} code={code} title="mel.rs" source={source(0)}
        x={0} y={-45} width={1580} height={760} fontSize={32} opacity={0} />
      <Window ref={fadeWin} code={fadeCode} title="fade_edges" source={FADE_EDGES}
        x={260} y={235} width={1300} height={330} fontSize={26} opacity={0} scale={0.92} />
      <Window ref={melWin} code={melCode} title="mel_bands" source={MEL_BANDS}
        x={260} y={215} width={1300} height={450} fontSize={26} opacity={0} scale={0.92} />
      <Txt ref={caption} y={470} fontFamily={FONT} fontSize={36} fill={THEME.text} opacity={0} />
    </>,
  );

  const open = (win: Reference<Rect>, y: number) =>
    all(win().opacity(1, 0.4), win().scale(1, 0.5, easeOutCubic), win().y(y, 0.5, easeOutCubic));
  const close = (win: Reference<Rect>, y: number) =>
    all(win().opacity(0, 0.3), win().scale(0.92, 0.3), win().y(y + 20, 0.3));

  caption().text('in: the raw samples, a list of numbers');
  yield* all(main().opacity(1, 0.6), caption().opacity(1, 0.6));
  yield* code().selection(sel(source(0), 'fn mel_features'), 0.6);

  yield* waitUntil('slices');
  yield* all(
    code().selection(sel(source(0), '.chunks(320)'), 0.6),
    caption().text('cut into slices of 320 samples (20 ms)', 0.5),
  );

  for (let i = 0; i < STEPS.length; i++) {
    const [line, , say] = STEPS[i];
    yield* waitUntil(`step${i + 1}`);
    const next = source(i + 1);
    yield* all(code().code(next, 0.6), code().selection(sel(next, line), 0.6));
    if (say) yield* caption().text(say, 0.5);
    else yield* code().selection(sel(next, STEPS[i - 1][0], line), 0.4);

    if (i === 0) {
      yield* waitUntil('peek_fade');
      yield* all(open(fadeWin, 230), caption().text('multiply each sample by a smooth hump', 0.5));
      yield* fadeCode().selection(sel(FADE_EDGES, '.map('), 0.6);
      yield* waitFor(3);
      yield* waitUntil('close_fade');
      yield* close(fadeWin, 230);
    }
    if (i === 2) {
      yield* waitUntil('peek_mel');
      yield* all(open(melWin, 195), caption().text('each band: add up its pitches, weighted by a triangle', 0.5));
      yield* melCode().selection(sel(MEL_BANDS, '*band ='), 0.6);
      yield* waitFor(3);
      yield* waitUntil('close_mel');
      yield* close(melWin, 195);
    }
  }

  yield* waitUntil('whole');
  yield* all(code().selection(DEFAULT, 0.6), caption().text('every 20 ms: 80 numbers for the model', 0.5));
  yield* waitFor(1);
  yield* code().selection(sel(FULL, '.collect()'), 0.6);
  yield* caption().text('out: one list of 80 numbers per slice', 0.5);

  yield* waitFor(2);
});
