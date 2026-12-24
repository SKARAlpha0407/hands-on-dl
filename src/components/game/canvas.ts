/** Drawing helpers shared by the mini games and the playground. */

export type Rgb = readonly [red: number, green: number, blue: number];

/** 'rgb(23, 35, 30)', as `api.color()` gives it, to its three numbers. */
export function parseRgb(color: string): Rgb {
  const numbers = /^rgba?\(([^)]+)\)$/.exec(color)?.[1]?.split(/[\s,/]+/).map(Number);
  if (!numbers || numbers.length < 3 || numbers.some(Number.isNaN)) throw new Error(`Not an rgb() colour: ${color}`);
  return [numbers[0]!, numbers[1]!, numbers[2]!];
}

export const mix = (a: Rgb, b: Rgb, amount: number): Rgb =>
  [a[0] + (b[0] - a[0]) * amount, a[1] + (b[1] - a[1]) * amount, a[2] + (b[2] - a[2]) * amount];

export const toCss = ([r, g, b]: Rgb, alpha = 1): string =>
  `rgb(${Math.round(r)} ${Math.round(g)} ${Math.round(b)} / ${alpha})`;

/**
 * Sizes a canvas for the screen's pixel density and returns a context in which one unit is one CSS
 * pixel. Setting the size also clears the canvas.
 */
export function fitCanvas(canvas: HTMLCanvasElement, width: number, height: number): CanvasRenderingContext2D {
  const density = Math.min(3, window.devicePixelRatio || 1);
  canvas.width = Math.round(width * density);
  canvas.height = Math.round(height * density);
  const context = canvas.getContext('2d');
  if (!context) throw new Error('This browser cannot draw on a canvas.');
  context.setTransform(canvas.width / width, 0, 0, canvas.height / height, 0, 0);
  return context;
}

/** x1, y1, x2, y2, ... A closed line ends at the point where it began. */
export type Polyline = number[];

/**
 * Contour lines (marching squares) through a grid of samples, `cols` by `rows`, one row after another.
 * The lines are in grid units: the sample in column c and row r is at (c, r).
 */
export function contourLines(field: ArrayLike<number>, cols: number, rows: number, level: number): Polyline[] {
  // A line crosses a grid edge at most once, so the edge's number names the point. Edge 2i runs right
  // from sample i and edge 2i + 1 runs down from it. Every point has one or two neighbours on its line.
  const edges = 2 * cols * rows;
  const px = new Float64Array(edges);
  const py = new Float64Array(edges);
  const links = new Int32Array(2 * edges).fill(-1);
  const used: number[] = [];
  const share = (a: number, b: number) => (level - a) / (b - a);
  const across = (c: number, r: number) => {
    const i = r * cols + c;
    px[2 * i] = c + share(field[i]!, field[i + 1]!);
    py[2 * i] = r;
    return 2 * i;
  };
  const down = (c: number, r: number) => {
    const i = r * cols + c;
    px[2 * i + 1] = c;
    py[2 * i + 1] = r + share(field[i]!, field[i + cols]!);
    return 2 * i + 1;
  };
  const link = (a: number, b: number) => {
    for (const [from, to] of [[a, b], [b, a]] as const) {
      if (links[2 * from] === -1) {
        links[2 * from] = to;
        used.push(from);
      } else links[2 * from + 1] = to;
    }
  };

  for (let r = 0; r < rows - 1; r++) {
    for (let c = 0; c < cols - 1; c++) {
      const i = r * cols + c;
      const tl = field[i]!;
      const tr = field[i + 1]!;
      const bl = field[i + cols]!;
      const br = field[i + cols + 1]!;
      const code = (tl < level ? 8 : 0) | (tr < level ? 4 : 0) | (br < level ? 2 : 0) | (bl < level ? 1 : 0);
      if (code === 0 || code === 15) continue;
      const top = () => across(c, r);
      const bottom = () => across(c, r + 1);
      const left = () => down(c, r);
      const right = () => down(c + 1, r);
      switch (code) {
        case 1: case 14: link(left(), bottom()); break;
        case 2: case 13: link(bottom(), right()); break;
        case 3: case 12: link(left(), right()); break;
        case 4: case 11: link(top(), right()); break;
        case 6: case 9: link(top(), bottom()); break;
        case 7: case 8: link(left(), top()); break;
        default: {
          // A saddle: the average of the corners says which pair of corners is joined.
          const middleIsLow = (tl + tr + bl + br) / 4 < level;
          if ((code === 5) === middleIsLow) { link(left(), top()); link(bottom(), right()); }
          else { link(top(), right()); link(left(), bottom()); }
        }
      }
    }
  }

  const lines: Polyline[] = [];
  const done = new Uint8Array(edges);
  const follow = (first: number) => {
    const line: Polyline = [];
    let at = first;
    while (at !== -1 && !done[at]) {
      done[at] = 1;
      line.push(px[at]!, py[at]!);
      const [a, b] = [links[2 * at]!, links[2 * at + 1]!];
      at = a !== -1 && !done[a] ? a : b !== -1 && !done[b] ? b : -1;
    }
    return line;
  };
  // Lines that end at the edge of the grid first, from one end to the other. What is left is closed.
  for (const edge of used) if (!done[edge] && links[2 * edge + 1] === -1) lines.push(follow(edge));
  for (const edge of used) {
    if (done[edge]) continue;
    const ring = follow(edge);
    lines.push([...ring, ring[0]!, ring[1]!]);
  }
  return lines;
}

/** Strokes lines from `contourLines`, placed on the canvas by `x` and `y`. */
export function strokeLines(
  context: CanvasRenderingContext2D, lines: readonly Polyline[], x: (c: number) => number, y: (r: number) => number,
): void {
  context.beginPath();
  for (const line of lines) {
    for (let i = 0; i < line.length; i += 2) {
      if (i) context.lineTo(x(line[i]!), y(line[i + 1]!));
      else context.moveTo(x(line[i]!), y(line[i + 1]!));
    }
  }
  context.stroke();
}

/** The round number (1, 2 or 5 times a power of ten) closest above `value`, for scales and contour lines. */
export function niceStep(value: number): number {
  const power = 10 ** Math.floor(Math.log10(value));
  const step = [1, 2, 5, 10].find((factor) => factor * power >= value * 0.999)!;
  return step * power;
}

/** Text with an outline in the background colour, so it stays readable on top of lines. */
export function haloText(context: CanvasRenderingContext2D, text: string, x: number, y: number, ink: string, halo: string): void {
  context.save();
  context.lineJoin = 'round';
  context.lineWidth = 4;
  context.strokeStyle = halo;
  context.strokeText(text, x, y);
  context.fillStyle = ink;
  context.fillText(text, x, y);
  context.restore();
}
