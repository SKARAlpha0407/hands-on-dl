/** The pictures of the playground: the map, the small maps of the neurons, the points and the loss chart. */
import { EXTENT, type ActivationName, type Points } from '../../../lib/nn';
import { contourLines, fitCanvas, haloText, mix, niceStep, parseRgb, strokeLines, toCss, type Rgb } from '../canvas';
import type { Moment } from './session';

const FONT = '"Atkinson Hyperlegible Next Variable", Verdana, sans-serif';

export interface Palette {
  paper: Rgb; ink: Rgb; quiet: Rgb; rule: Rgb; water: Rgb; land: Rgb; hill: Rgb;
}
export const readPalette = (color: (token: string) => string): Palette => {
  const read = (token: string) => parseRgb(color(token));
  return {
    paper: read('--bg'), ink: read('--ink'), quiet: read('--ink-2'), rule: read('--rule'),
    water: read('--water'), land: read('--land-deep'), hill: read('--contour'),
  };
};

/** From -1 (surely water) through paper white to 1 (surely land). */
const tint = (palette: Palette, value: number): Rgb =>
  value < 0 ? mix(palette.paper, palette.water, -value * 0.55) : mix(palette.paper, mix(palette.land, palette.hill, 0.08), value);

/** Puts a neuron's answers on the scale from -1 to 1 that the colours use. */
export function toScale(answers: ArrayLike<number>, activation: ActivationName): Float64Array {
  if (activation === 'sigmoid') return Float64Array.from(answers, (a) => 2 * a - 1);
  let largest = 1e-9;
  for (let i = 0; i < answers.length; i++) largest = Math.max(largest, Math.abs(answers[i]!));
  return Float64Array.from(answers, (a) => a / largest);
}

const scratch = new Map<number, HTMLCanvasElement>();

/** Fills a square with the colours of a grid of values from -1 to 1. */
export function paintField(context: CanvasRenderingContext2D, field: ArrayLike<number>, size: number, palette: Palette, x: number, y: number, side: number): void {
  let small = scratch.get(size);
  if (!small) {
    small = Object.assign(document.createElement('canvas'), { width: size, height: size });
    scratch.set(size, small);
  }
  const own = small.getContext('2d')!;
  const steps = 32;
  const colors = Array.from({ length: 2 * steps + 1 }, (_, i) => tint(palette, (i - steps) / steps));
  const image = own.createImageData(size, size);
  for (let i = 0; i < size * size; i++) {
    const [r, g, b] = colors[Math.round(Math.min(1, Math.max(-1, field[i]!)) * steps) + steps]!;
    image.data.set([r, g, b, 255], i * 4);
  }
  own.putImageData(image, 0, 0);
  // The samples sit on the corners of the map, half a pixel in from the edge of the small picture.
  context.imageSmoothingEnabled = true;
  context.imageSmoothingQuality = 'high';
  context.drawImage(small, 0.5, 0.5, size - 1, size - 1, x, y, side, side);
}

/** Every nth sample of a square grid: a smaller picture of the same thing. */
export function shrink(field: ArrayLike<number>, size: number, step: number): { field: Float64Array; size: number } {
  const small = Math.floor((size - 1) / step) + 1;
  return { size: small, field: Float64Array.from({ length: small * small }, (_, i) => field[Math.floor(i / small) * step * size + (i % small) * step]!) };
}

function marker(context: CanvasRenderingContext2D, x: number, y: number, label: number, radius: number): void {
  context.beginPath();
  if (label) {
    context.moveTo(x, y - radius * 1.25);
    context.lineTo(x + radius * 1.15, y + radius * 0.85);
    context.lineTo(x - radius * 1.15, y + radius * 0.85);
    context.closePath();
  } else context.arc(x, y, radius, 0, 2 * Math.PI);
}

/** Round points are class 0 (water), triangles class 1 (land). `hollow` marks test points. */
export function paintPoints(context: CanvasRenderingContext2D, points: Points, palette: Palette, place: (x1: number, x2: number) => [number, number], radius: number, hollow = false): void {
  context.lineJoin = 'round';
  for (let i = 0; i < points.count; i++) {
    const [x, y] = place(points.x[i * 2]!, points.x[i * 2 + 1]!);
    const label = points.y[i]!;
    const color = toCss(label ? palette.hill : palette.water);
    marker(context, x, y, label, radius);
    context.strokeStyle = hollow ? color : toCss(palette.paper);
    context.lineWidth = 2;
    context.fillStyle = hollow ? toCss(palette.paper) : color;
    if (hollow) { context.fill(); context.stroke(); }
    else { context.stroke(); context.fill(); }
  }
}

export interface MapPicture {
  field: ArrayLike<number>;
  size: number;
  train: Points;
  /** Null when test points are not shown. */
  test: Points | null;
  probe: { x1: number; x2: number } | null;
}

export const MAP_EDGE = { left: 34, bottom: 30, top: 4, right: 4 };

/** Where a place on the map is on a canvas of this width, and back. */
export function mapFrame(width: number) {
  const side = width - MAP_EDGE.left - MAP_EDGE.right;
  const scale = side / (2 * EXTENT);
  return {
    side,
    height: side + MAP_EDGE.top + MAP_EDGE.bottom,
    place: (x1: number, x2: number): [number, number] => [MAP_EDGE.left + (x1 + EXTENT) * scale, MAP_EDGE.top + (EXTENT - x2) * scale],
    unplace: (x: number, y: number): [number, number] => [(x - MAP_EDGE.left) / scale - EXTENT, EXTENT - (y - MAP_EDGE.top) / scale],
  };
}

export function drawMap(canvas: HTMLCanvasElement, width: number, palette: Palette, picture: MapPicture): void {
  const { side, height, place } = mapFrame(width);
  const context = fitCanvas(canvas, width, height);
  const { left, top } = MAP_EDGE;
  paintField(context, picture.field, picture.size, palette, left, top, side);

  const at = (i: number) => (i / (picture.size - 1)) * side;
  context.save();
  context.beginPath();
  context.rect(left, top, side, side);
  context.clip();
  context.lineJoin = 'round';
  // Thin lines where the network is 10, 30, 70 and 90% sure of land. The shoreline is the 50% line.
  for (const [level, thick, color] of [[-0.8, 1, toCss(palette.hill, 0.6)], [-0.4, 1, toCss(palette.hill, 0.6)], [0.4, 1, toCss(palette.hill, 0.6)], [0.8, 1, toCss(palette.hill, 0.6)], [0, 3, toCss(palette.ink)]] as const) {
    context.strokeStyle = color;
    context.lineWidth = thick;
    strokeLines(context, contourLines(picture.field, picture.size, picture.size, level), (c) => left + at(c), (r) => top + at(r));
  }
  if (picture.test) paintPoints(context, picture.test, palette, place, 4, true);
  paintPoints(context, picture.train, palette, place, 4.5);
  if (picture.probe) {
    const [x, y] = place(picture.probe.x1, picture.probe.x2);
    for (const [color, thick] of [[toCss(palette.paper), 6], [toCss(palette.ink), 2.5]] as const) {
      context.strokeStyle = color;
      context.lineWidth = thick;
      context.beginPath();
      context.arc(x, y, 9, 0, 2 * Math.PI);
      for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]] as const) {
        context.moveTo(x + 9 * dx, y + 9 * dy);
        context.lineTo(x + 16 * dx, y + 16 * dy);
      }
      context.stroke();
    }
  }
  context.restore();

  context.strokeStyle = toCss(palette.hill);
  context.lineWidth = 1;
  context.strokeRect(left + 0.5, top + 0.5, side - 1, side - 1);
  context.fillStyle = toCss(palette.quiet);
  context.font = `400 14px ${FONT}`;
  for (let v = -EXTENT; v <= EXTENT; v++) {
    const [x] = place(v, 0);
    const [, y] = place(0, v);
    const text = v === 1 ? '' : String(v).replace('-', '−');
    context.textAlign = v === -EXTENT ? 'left' : v === EXTENT ? 'right' : 'center';
    context.textBaseline = 'top';
    context.fillText(v === 1 ? 'x₁' : text, x, top + side + 8);
    context.textAlign = 'right';
    context.textBaseline = v === -EXTENT ? 'bottom' : v === EXTENT ? 'top' : 'middle';
    context.fillText(v === 1 ? 'x₂' : text, left - 8, y);
  }
}

/** A small square picture of what one feature or neuron answers all over the map. */
export function drawThumb(canvas: HTMLCanvasElement, side: number, palette: Palette, field: ArrayLike<number>, size: number): void {
  paintField(fitCanvas(canvas, side, side), field, size, palette, 0, 0, side);
}

export const CHART_HEIGHT = 168;
const CHART_EDGE = { left: 40, right: 12, top: 10, bottom: 28 };

/** The epoch under a place on the chart, as the nearest entry of the history. */
export function momentAt(history: readonly Moment[], width: number, x: number): Moment {
  const last = Math.max(20, history.at(-1)!.epoch);
  const wanted = ((x - CHART_EDGE.left) / (width - CHART_EDGE.left - CHART_EDGE.right)) * last;
  return history.reduce((a, b) => (Math.abs(b.epoch - wanted) < Math.abs(a.epoch - wanted) ? b : a));
}

/** Training loss (dashed) and test loss (solid) over the epochs. */
export function drawChart(canvas: HTMLCanvasElement, width: number, palette: Palette, history: readonly Moment[], pointed: Moment | null): void {
  const context = fitCanvas(canvas, width, CHART_HEIGHT);
  const box = { left: CHART_EDGE.left, right: width - CHART_EDGE.right, top: CHART_EDGE.top, bottom: CHART_HEIGHT - CHART_EDGE.bottom };
  const last = Math.max(20, history.at(-1)!.epoch);
  const top = Math.max(0.7, ...history.flatMap((moment) => [moment.train, moment.test])) * 1.05;
  const x = (epoch: number) => box.left + ((box.right - box.left) * epoch) / last;
  const y = (loss: number) => box.bottom - ((box.bottom - box.top) * loss) / top;

  context.font = `400 14px ${FONT}`;
  context.fillStyle = toCss(palette.quiet);
  context.strokeStyle = toCss(palette.rule);
  context.lineWidth = 1;
  context.textAlign = 'right';
  context.textBaseline = 'middle';
  const tick = niceStep(top / 4.5);
  for (let value = 0; value <= top; value += tick) {
    const line = Math.round(y(value)) + 0.5;
    context.beginPath();
    context.moveTo(box.left, line);
    context.lineTo(box.right, line);
    context.stroke();
    context.fillText(String(Number(value.toFixed(3))), box.left - 8, y(value));
  }
  context.textBaseline = 'alphabetic';
  const stride = niceStep(last / 4);
  for (let epoch = 0; epoch <= last; epoch += stride) {
    context.textAlign = epoch === 0 ? 'left' : epoch > last * 0.95 ? 'right' : 'center';
    context.fillText(epoch === 0 ? '0 epochs' : epoch.toLocaleString('en'), x(epoch), CHART_HEIGHT - 8);
  }

  const curve = (key: 'train' | 'test', color: Rgb, thick: number, dash: number[]) => {
    context.setLineDash(dash);
    context.strokeStyle = toCss(color);
    context.lineWidth = thick;
    context.lineJoin = 'round';
    context.beginPath();
    history.forEach((moment, i) => (i ? context.lineTo(x(moment.epoch), y(moment[key])) : context.moveTo(x(moment.epoch), y(moment[key]))));
    context.stroke();
    context.setLineDash([]);
    if (!pointed) end(history.at(-1)!, key, color);
  };
  const end = (moment: Moment, key: 'train' | 'test', color: Rgb) => {
    context.beginPath();
    context.arc(x(moment.epoch), y(moment[key]), 4, 0, 2 * Math.PI);
    context.fillStyle = toCss(color);
    context.fill();
    context.strokeStyle = toCss(palette.paper);
    context.lineWidth = 2;
    context.stroke();
  };
  curve('test', palette.ink, 2.5, []);
  curve('train', palette.hill, 2, [6, 4]);

  if (pointed) {
    context.strokeStyle = toCss(palette.quiet);
    context.lineWidth = 1;
    context.beginPath();
    context.moveTo(x(pointed.epoch), box.top);
    context.lineTo(x(pointed.epoch), box.bottom);
    context.stroke();
    end(pointed, 'test', palette.ink);
    end(pointed, 'train', palette.hill);
    const side = x(pointed.epoch) > width / 2 ? 'right' : 'left';
    context.textAlign = side;
    context.textBaseline = 'top';
    haloText(context, `epoch ${pointed.epoch}`, x(pointed.epoch) + (side === 'left' ? 8 : -8), box.top, toCss(palette.ink), toCss(palette.paper));
  }
}
