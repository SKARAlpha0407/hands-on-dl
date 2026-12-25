/** Draws Tangent Ranger and handles its controls. The rules and the maths are in logic.ts. */
import { fitCanvas, haloText, niceStep } from '../../components/game/canvas';
import type { GameApi } from '../../lib/game';
import {
  allReadings, clampTilt, done, explainRound, explainSpot, FLUSH, GRADES, lock, MAX_SCORE, meaning, mostSurprising, newRound, NUDGES, points, READINGS,
  readingsLeft, ROUND_POINTS, ROUNDS, show, SPOTS, spotNumber, stars, STEEPEST, takeReading, TAKEAWAYS, TASKS, TITLES, WIDTH, working, ZOOMS,
  type Hill, type Lock, type Round,
} from './logic';

const FONT = '"Atkinson Hyperlegible Next Variable", Verdana, sans-serif';
/** The picture shows heights from 0 to this many metres, at the same scale as the width. */
const TALL = 56;
/** Metres of cleared fog on each side of a spot. */
const CLEARING = 11;

const markup = `
  <div class="status">
    <p class="title" data-title></p>
    <p><span data-spot></span><span data-points></span></p>
  </div>
  <p class="task" data-task></p>
  <div class="board">
    <div class="scene" data-scene>
      <canvas role="img" data-view></canvas>
      <span class="grip" data-grip="-1" aria-hidden="true"></span><span class="grip" data-grip="1" aria-hidden="true"></span>
    </div>
    <div class="side">
      <form data-form>
        <label data-zoom-row hidden><span>Zoom <output data-zoom-text></output></span>
          <input type="range" min="0" max="${ZOOMS.length - 1}" step="1" value="0" data-zoom /></label>
        <dl data-heights hidden></dl>
        <div data-nudges role="group" aria-label="Take a reading" hidden>
          <p class="row"><strong>Take a reading</strong><span data-left></span></p>
          <div class="chips" data-chips></div>
          <p class="sum" data-sum></p>
        </div>
        <label><span>Tilt <output data-tilt-text></output></span>
          <input type="range" min="${-STEEPEST}" max="${STEEPEST}" step="0.01" data-tilt /></label>
        <p class="sum" data-meaning></p>
        <button class="button">Lock the plank</button>
      </form>
      <div class="card" data-card role="group" tabindex="-1" hidden></div>
    </div>
  </div>`;

function element<K extends keyof HTMLElementTagNameMap>(tag: K, text = '', className = ''): HTMLElementTagNameMap[K] {
  const made = document.createElement(tag);
  if (text) made.textContent = text;
  if (className) made.className = className;
  return made;
}

/** Where and how large the ground is drawn: the place (x, h) lands on (left, top) of the canvas. */
interface Camera { x: number; h: number; left: number; top: number; scale: number }

export function mount(root: HTMLElement, api: GameApi): () => void {
  root.innerHTML = markup;
  const part = <T extends HTMLElement = HTMLElement>(name: string) => root.querySelector<T>(`[data-${name}]`)!;
  const scene = part('scene');
  const canvas = part<HTMLCanvasElement>('view');
  const form = part<HTMLFormElement>('form');
  const tiltInput = part<HTMLInputElement>('tilt');
  const zoomInput = part<HTMLInputElement>('zoom');
  const card = part('card');
  const grips = [...root.querySelectorAll<HTMLElement>('[data-grip]')];
  const chips = NUDGES.map((nudge) => {
    const chip = element('button');
    chip.type = 'button';
    chip.addEventListener('click', () => read(nudge));
    return chip;
  });
  part('chips').append(...chips);

  const rounds: Round[] = [newRound(ROUNDS[0]!, api.rng)];
  let round = rounds[0]!;
  let index = 0;
  /** The spot that is on the screen. After a lock it stays here until the ranger walks on. */
  let at = 0;
  let tilt = 0;

  /* What moves. `shown` is what the picture has at the moment, and `moves` bring it to where it should be. */
  const shown = { zoom: 1, walker: 0, tilt: 0, clearing: 1, rings: 1, planks: false };
  type Move = { seconds: number; step(share: number): void };
  let moves: Move[] = [];
  let progress = 0;
  let stopLoop = () => {};
  let moving = false;

  /** Paints the three small pictures at the end of the second hill again, after a resize or a new theme. */
  let stripPictures: (() => void)[] = [];

  const total = () => rounds.reduce((sum, each) => sum + points(each), 0);
  const spot = () => round.spots[at]!;
  const locked = (): Lock | undefined => round.locks[at];
  const hidden = () => round.id === 'fog' || round.id === 'nudge';
  const zoomWanted = () => (round.id === 'zoom' && !done(round) ? ZOOMS[Number(zoomInput.value)]! : 1);

  /* ---------- Movement ---------- */

  /** Plays the moves one after another. With reduced motion only the end is shown. */
  function animate(list: Move[]): void {
    stopLoop();
    // Whatever was still under way jumps to its end, so that a fast player never waits.
    for (const move of moves) move.step(1);
    moves = list;
    progress = 0;
    moving = true;
    const finish = () => {
      stopLoop();
      stopLoop = () => {};
      moves = [];
      moving = false;
      if (!locked() && !shown.planks) shown.tilt = tilt;
      draw();
    };
    if (api.reducedMotion || list.length === 0) {
      for (const move of list) move.step(1);
      finish();
      return;
    }
    stopLoop = api.loop((seconds) => {
      const move = moves[0];
      if (!move) return finish();
      progress = Math.min(1, progress + seconds / move.seconds);
      move.step(progress * progress * (3 - 2 * progress));
      if (progress === 1) {
        moves.shift();
        progress = 0;
      }
      if (moves.length) draw();
      else finish();
    });
    draw();
  }
  function change(key: 'zoom' | 'walker' | 'tilt' | 'clearing' | 'rings', from: number, to: number, seconds: number): Move {
    // Zooming runs evenly in factors, so that each doubling takes the same time.
    return { seconds, step: (share) => (shown[key] = key === 'zoom' ? from * (to / from) ** share : from + (to - from) * share) };
  }

  /* ---------- The picture ---------- */

  const size = () => {
    const width = Math.max(240, Math.round(scene.clientWidth));
    return { width, height: Math.round((width * TALL) / WIDTH) };
  };
  const armLength = (width: number) => Math.min(100, Math.max(46, width * 0.14));

  /** The ranger's place on the hill. In the fog the path between two spots is a straight line, which gives nothing away. */
  function ranger(): { x: number; h: number } {
    const { hill, spots } = round;
    const from = spots[Math.floor(shown.walker)]!;
    const to = spots[Math.min(SPOTS - 1, Math.floor(shown.walker) + 1)]!;
    const share = shown.walker % 1;
    const x = from.x + (to.x - from.x) * share;
    if (!hidden() || share === 0) return { x, h: hill.height(x) };
    return { x, h: hill.height(from.x) + (hill.height(to.x) - hill.height(from.x)) * share };
  }

  /** From the whole hill at ×1 to the boots in the middle of the picture. */
  function camera(width: number, height: number, zoom: number, place: { x: number; h: number }): Camera {
    const base = width / WIDTH;
    const near = 1 - 1 / zoom;
    const left = place.x * base;
    const top = height - place.h * base;
    return { ...place, left: left + (width / 2 - left) * near, top: top + (height * 0.5 - top) * near, scale: base * zoom };
  }

  function drawGround(context: CanvasRenderingContext2D, hill: Hill, cam: Camera, width: number, height: number, labels: boolean): void {
    const ground = new Path2D();
    const line = new Path2D();
    ground.moveTo(-4, height + 4);
    for (let px = -4; px <= width + 4; px += 1) {
      const y = cam.top - (hill.height(cam.x + (px - cam.left) / cam.scale) - cam.h) * cam.scale;
      ground.lineTo(px, y);
      if (px === -4) line.moveTo(px, y);
      else line.lineTo(px, y);
    }
    ground.lineTo(width + 4, height + 4);
    ground.closePath();
    context.fillStyle = api.color('--land');
    context.fill(ground);

    // Contour lines, seen from the side: one at every even height.
    const step = niceStep(height / cam.scale / 14);
    const lowest = cam.h + (cam.top - height) / cam.scale;
    const highest = cam.h + cam.top / cam.scale;
    context.save();
    context.clip(ground);
    context.strokeStyle = api.color('--contour');
    const texts: { y: number; text: string }[] = [];
    for (let n = Math.ceil(lowest / step); n * step < highest; n++) {
      const main = n % 2 === 0;
      const y = cam.top - (n * step - cam.h) * cam.scale;
      context.globalAlpha = main ? 0.55 : 0.28;
      context.lineWidth = 1;
      context.beginPath();
      context.moveTo(0, y);
      context.lineTo(width, y);
      context.stroke();
      if (main && n > 0) texts.push({ y, text: `${n * step} m` });
    }
    context.restore();
    context.strokeStyle = api.color('--ink');
    context.lineWidth = 2.5;
    context.lineJoin = 'round';
    context.stroke(line);
    if (!labels) return;
    // Heights in the one place where the whole hill has them all: under the summit.
    context.font = `500 14px ${FONT}`;
    context.textAlign = 'center';
    context.textBaseline = 'middle';
    const x = cam.left + (hill.top - cam.x) * cam.scale;
    for (const { y, text } of texts) {
      if (y < cam.top - (hill.height(hill.top) - cam.h) * cam.scale + 40 || y > height - 12) continue;
      haloText(context, text, x, y, api.color('--ink-2'), api.color('--land'));
    }
  }

  /** Everything the ranger cannot see. Locked spots are clear, and so is the whole hill at the end. */
  function drawFog(context: CanvasRenderingContext2D, cam: Camera, width: number, height: number): void {
    const all = done(round) && shown.planks;
    if (all && shown.clearing === 1) return;
    const fog = new Path2D();
    fog.rect(-2, -2, width + 4, height + 4);
    const holes = new Path2D();
    round.locks.forEach((_, n) => {
      const { x } = round.spots[n]!;
      const share = n === at && !all ? shown.clearing : 1;
      const radius = (CLEARING * share + (all ? 100 * shown.clearing : 0)) * cam.scale;
      const [left, top] = [cam.left + (x - cam.x) * cam.scale, cam.top - (round.hill.height(x) - cam.h) * cam.scale];
      holes.moveTo(left + radius, top);
      holes.arc(left, top, radius, 0, 2 * Math.PI);
    });
    context.save();
    // Painted on a sheet of its own, so that overlapping holes stay holes.
    const sheet = document.createElement('canvas');
    const paint = fitCanvas(sheet, width, height);
    paint.fillStyle = api.color('--surface-2');
    paint.fill(fog);
    paint.strokeStyle = api.color('--rule');
    paint.lineWidth = 1.5;
    for (let row = 0; row * 22 < height + 22; row++) {
      paint.beginPath();
      for (let px = -10; px <= width + 10; px += 6) {
        const y = row * 22 + 6 * Math.sin(px / 38 + row * 1.9) + 3 * Math.sin(px / 17 + row);
        if (px < 0) paint.moveTo(px, y);
        else paint.lineTo(px, y);
      }
      paint.stroke();
    }
    paint.strokeStyle = api.color('--contour');
    paint.lineWidth = 3;
    paint.setLineDash([5, 5]);
    paint.stroke(holes);
    paint.globalCompositeOperation = 'destination-out';
    paint.fill(holes);
    context.drawImage(sheet, 0, 0, width, height);
    context.restore();
  }

  function drawPlank(context: CanvasRenderingContext2D, left: number, top: number, slope: number, arm: number, style: 'plank' | 'guess' | 'small'): void {
    const angle = -Math.atan(slope);
    context.save();
    context.translate(left, top);
    context.rotate(angle);
    context.lineCap = 'round';
    const stroke = (color: string, thick: number, dash: number[] = []) => {
      context.strokeStyle = color;
      context.lineWidth = thick;
      context.setLineDash(dash);
      context.beginPath();
      context.moveTo(-arm, 0);
      context.lineTo(arm, 0);
      context.stroke();
    };
    if (style === 'guess') {
      stroke(api.color('--bg'), 6);
      stroke(api.color('--blaze'), 3, [2, 7]);
    } else {
      stroke(api.color('--bg'), style === 'small' ? 9 : 11);
      stroke(api.color('--contour'), style === 'small' ? 5 : 7);
    }
    if (style === 'plank' && !locked()) {
      for (const end of [-arm, arm]) {
        context.beginPath();
        context.arc(end, 0, 10, 0, 2 * Math.PI);
        context.fillStyle = api.color('--bg');
        context.fill();
        context.strokeStyle = api.color('--contour');
        context.lineWidth = 3.5;
        context.stroke();
      }
    }
    context.restore();
  }

  /** The ranger: hat, red jacket, stick. Fades when the picture zooms in, where only the boots matter. */
  function drawRanger(context: CanvasRenderingContext2D, left: number, top: number, alpha: number): void {
    if (alpha <= 0) return;
    const stride = moving && shown.walker % 1 ? Math.sin(shown.walker * 46) * 3 : 2;
    context.save();
    context.globalAlpha = alpha;
    context.translate(left, top - 3);
    context.lineCap = 'round';
    context.lineJoin = 'round';
    let outline = 0;
    const limb = (color: string, thick: number, path: [number, number][]) => {
      context.strokeStyle = color;
      context.lineWidth = thick + outline;
      context.beginPath();
      path.forEach(([x, y], i) => (i ? context.lineTo(x, y) : context.moveTo(x, y)));
      context.stroke();
    };
    const [paper, ink, jacket, felt] = [api.color('--bg'), api.color('--ink'), api.color('--blaze'), api.color('--contour')];
    // Twice: first everything a little thicker in the paper colour, as an outline.
    for (const outlining of [true, false]) {
      outline = outlining ? 4 : 0;
      const tint = (color: string) => (outlining ? paper : color);
      limb(tint(ink), 2, [[9, 0], [8, -25]]);
      limb(tint(ink), 3.5, [[-stride - 1, 0], [0, -11], [stride + 1, 0]]);
      limb(tint(jacket), 9, [[0, -13], [0, -20]]);
      limb(tint(jacket), 3, [[2, -20], [8, -17]]);
      // The head is a dot. Some browsers skip a line without any length, so it has a little.
      limb(tint(ink), 9, [[0, -29], [0, -28.9]]);
      if (!outlining) limb(paper, 6, [[0, -29], [0, -28.9]]);
      limb(tint(felt), 3, [[-8, -32], [8, -32]]);
      limb(tint(felt), 6, [[-1.5, -35], [1.5, -35]]);
    }
    context.restore();
  }

  function draw(): void {
    const { width, height } = size();
    const context = fitCanvas(canvas, width, height);
    canvas.style.aspectRatio = `${width} / ${height}`;
    const place = ranger();
    const cam = camera(width, height, shown.zoom, place);
    const arm = armLength(width);
    const spotOn = (n: number): [number, number] => {
      const { x } = round.spots[n]!;
      return [cam.left + (x - cam.x) * cam.scale, cam.top - (round.hill.height(x) - cam.h) * cam.scale];
    };
    context.fillStyle = api.color('--water-soft');
    context.fillRect(0, 0, width, height);
    const clear = !hidden() || (done(round) && shown.planks);
    drawGround(context, round.hill, cam, width, height, shown.zoom === 1 && clear);
    if (hidden()) drawFog(context, cam, width, height);

    // A scale at the bottom, and which way is east.
    const metres = niceStep(WIDTH / shown.zoom / 8);
    const bar = metres * cam.scale;
    const scale = (color: string, thick: number) => {
      context.strokeStyle = color;
      context.lineWidth = thick;
      context.beginPath();
      context.moveTo(12, height - 18);
      context.lineTo(12, height - 12);
      context.lineTo(12 + bar, height - 12);
      context.lineTo(12 + bar, height - 18);
      context.stroke();
    };
    context.lineCap = 'round';
    scale(api.color('--bg'), 6);
    scale(api.color('--ink'), 2);
    context.font = `500 14px ${FONT}`;
    context.textBaseline = 'alphabetic';
    context.textAlign = 'left';
    haloText(context, `${Number(metres.toPrecision(1))} m`, 12, height - 24, api.color('--ink'), api.color('--bg'));
    context.textAlign = 'right';
    haloText(context, 'east →', width - 10, 22, api.color('--ink'), api.color('--bg'));
    context.textAlign = 'left';
    if (round.id === 'zoom' && !shown.planks) haloText(context, `×${Math.round(shown.zoom)}`, 12, 22, api.color('--ink'), api.color('--bg'));

    // Planks that lie already, each at the slope of the ground.
    const wide = shown.zoom < 1.5;
    if (wide) round.locks.forEach((_, n) => (shown.planks || n !== at) && drawPlank(context, ...spotOn(n), round.spots[n]!.slope, arm * 0.5, 'small'));

    if (!shown.planks) {
      const walking = shown.walker % 1 !== 0;
      if (!walking) {
        const held = locked();
        if (shown.rings < 1) {
          context.strokeStyle = api.color('--good');
          for (const ring of [0.35, 0.65, 1]) {
            context.globalAlpha = (1 - shown.rings) * 0.9;
            context.lineWidth = 2.5;
            context.beginPath();
            context.ellipse(cam.left, cam.top, arm * 1.5 * ring * (0.3 + shown.rings), arm * ring * (0.3 + shown.rings), 0, 0, 2 * Math.PI);
            context.stroke();
          }
          context.globalAlpha = 1;
        }
        if (held && held.error !== 0) drawPlank(context, cam.left, cam.top, held.tilt, arm, 'guess');
        drawPlank(context, cam.left, cam.top, shown.tilt, arm, 'plank');
      }
      drawRanger(context, cam.left, cam.top, 2 - shown.zoom);
      if (shown.zoom > 1.5) {
        context.beginPath();
        context.arc(cam.left, cam.top, 5, 0, 2 * Math.PI);
        context.fillStyle = api.color('--blaze');
        context.fill();
        context.strokeStyle = api.color('--bg');
        context.lineWidth = 2;
        context.stroke();
      }
    } else {
      context.font = `700 16px ${FONT}`;
      context.textAlign = 'center';
      context.textBaseline = 'middle';
      round.spots.forEach((each, n) => {
        const [left, top] = spotOn(n);
        haloText(context, show(each.slope), left, Math.max(14, top - 24 - 10 * Math.abs(each.slope)), api.color('--ink'), api.color('--bg'));
      });
    }

    // The other end of a large nudge, as a dot. The plank runs from the boots through it. A small one would lie on the boots.
    const reading = !shown.planks && !moving ? spot().readings.at(-1) : undefined;
    if (reading && !locked() && reading.nudge >= 3) {
      const [left, top] = [cam.left + reading.nudge * cam.scale, cam.top - reading.rise * cam.scale];
      context.beginPath();
      context.arc(left, top, 4, 0, 2 * Math.PI);
      context.fillStyle = api.color('--water');
      context.fill();
      context.strokeStyle = api.color('--bg');
      context.lineWidth = 1.5;
      context.stroke();
    }

    // The grips lie over the ends of the plank and catch fingers, so that the rest of the picture still scrolls.
    const holdable = !locked() && !shown.planks && shown.walker % 1 === 0;
    for (const grip of grips) {
      grip.hidden = !holdable;
      const end = Number(grip.dataset.grip) * arm;
      const angle = Math.atan(shown.tilt);
      grip.style.left = `${cam.left + end * Math.cos(angle)}px`;
      grip.style.top = `${cam.top - end * Math.sin(angle)}px`;
    }
    canvas.toggleAttribute('data-hold', holdable);
    describe();
  }

  /** The picture in words. It has the heights around the boots, so the game can be played without seeing it. */
  function describe(): void {
    const { hill, id } = round;
    let text: string;
    if (shown.planks) {
      text = `The whole hill with three planks on it. Their slopes from west to east: ${round.spots.map((each) => show(each.slope)).join(', ')}.`;
    } else if (hidden() && !locked()) {
      text = `A ranger with a plank in the fog, at a height of ${show(hill.height(spot().x), 0)} m. The ground cannot be seen.`;
    } else {
      const { x } = spot();
      const far = 16 / zoomWanted();
      const side = (d: number) => {
        const rise = hill.height(x + d) - hill.height(x);
        const decimals = zoomWanted() >= 64 ? 3 : zoomWanted() >= 4 ? 2 : 1;
        return `${Number(Math.abs(d).toPrecision(3))} m ${d > 0 ? 'east' : 'west'} it is ${show(Math.abs(rise), decimals)} m ${rise > 0 ? 'higher' : 'lower'}`;
      };
      text = `A hill from the side${id === 'zoom' ? ` at zoom ${zoomWanted()}` : ''}, with a ranger and a plank at the spot. Compared with the ground under the boots, ${[-far, -far / 4, far / 4, far].map(side).join(', ')}.`;
    }
    if (canvas.getAttribute('aria-label') !== text) canvas.setAttribute('aria-label', text);
  }

  /* ---------- Controls ---------- */

  function showTilt(): void {
    tiltInput.value = String(tilt);
    tiltInput.setAttribute('aria-valuetext', `${show(tilt)}, ${meaning(tilt)}`);
    part('tilt-text').textContent = show(tilt);
    part('meaning').textContent = `The plank ${tilt === 0 ? 'is ' : ''}${meaning(tilt)}.`;
  }
  function setTilt(to: number): void {
    if (locked() || shown.planks) return;
    tilt = clampTilt(to);
    shown.tilt = tilt;
    showTilt();
    draw();
  }

  function setZoom(level: number, tell = true): void {
    const wanted = Math.min(ZOOMS.length - 1, Math.max(0, level));
    zoomInput.value = String(wanted);
    const zoom = ZOOMS[wanted]!;
    part('zoom-text').textContent = `×${zoom}`;
    zoomInput.setAttribute('aria-valuetext', `${zoom} times`);
    if (!tell) return;
    animate([change('zoom', shown.zoom, zoom, 0.35)]);
    api.announce(canvas.getAttribute('aria-label')!);
  }

  function showReadings(): void {
    const left = readingsLeft(round);
    const { readings } = spot();
    part('left').textContent = `${left} left`;
    chips.forEach((chip, n) => {
      const nudge = NUDGES[n]!;
      const reading = readings.find((each) => each.nudge === nudge);
      chip.replaceChildren(element('span', `${nudge} m`), element('strong', reading ? show(reading.slope) : ''));
      chip.className = reading ? 'chip taken' : 'chip';
      chip.setAttribute('aria-disabled', String(!reading && left === 0));
      chip.setAttribute('aria-pressed', String(reading !== undefined && clampTilt(reading.slope) === tilt));
      chip.setAttribute('aria-label', `Nudge of ${nudge} m${reading ? `, slope ${show(reading.slope)}` : ''}`);
    });
  }

  function read(nudge: number): void {
    if (locked() || shown.planks) return;
    if (!spot().readings.some((each) => each.nudge === nudge) && readingsLeft(round) === 0) {
      part('sum').textContent = 'No readings left here. Pick one of those you took, then lock the plank.';
      api.announce(part('sum').textContent!);
      return;
    }
    const reading = takeReading(round, nudge);
    // The post in the picture belongs to the reading that the plank follows.
    spot().readings.sort((a, b) => Number(a === reading) - Number(b === reading));
    const text = `Height here ${show(reading.here)} m, one nudge east ${show(reading.there)} m. Rise ÷ nudge: ${working(reading, 2)}.`;
    part('sum').textContent = text;
    api.announce(`${text} ${readingsLeft(round)} left.`);
    tilt = clampTilt(reading.slope);
    showTilt();
    showReadings();
    animate([change('tilt', shown.tilt, tilt, 0.3)]);
  }

  /* ---------- Playing ---------- */

  function showStatus(): void {
    part('title').textContent = `Hill ${index + 1} of ${ROUNDS.length}: ${TITLES[round.id].toLowerCase()}`;
    part('spot').textContent = `Spot ${at + 1} of ${SPOTS}`;
    part('points').textContent = `${total()} of ${MAX_SCORE} points`;
  }

  /** Prepares the controls for the spot where the ranger stands now. */
  function arrive(tell: string): void {
    at = spotNumber(round);
    tilt = spot().tilt;
    shown.tilt = tilt;
    showStatus();
    form.hidden = false;
    card.hidden = true;
    part('zoom-row').hidden = round.id !== 'zoom';
    part('heights').hidden = round.id !== 'fog';
    part('nudges').hidden = round.id !== 'nudge';
    setZoom(0, false);
    if (round.id === 'fog') {
      const { here, there, rise, nudge } = spot().readings[0]!;
      const rows = [['Height here', `${show(here, 3)} m`], [`Height ${nudge} m further east`, `${show(there, 3)} m`], ['Rise', `${show(rise, 3)} m`], ['Nudge', `${nudge} m`]];
      part('heights').replaceChildren(...rows.map(([name, value]) => {
        const row = element('div');
        row.append(element('dt', name), element('dd', value));
        return row;
      }));
      tell += ` ${rows.map((row) => row.join(' ')).join(', ')}.`;
    }
    if (round.id === 'nudge') {
      part('sum').textContent = `Each button is a distance to the east. You have ${READINGS[at]} ${READINGS[at] === 1 ? 'reading' : 'readings'} here.`;
      tell += ` ${part('sum').textContent}`;
      showReadings();
    }
    showTilt();
    (round.id === 'nudge' ? chips[0]! : round.id === 'zoom' ? zoomInput : tiltInput).focus({ preventScroll: true });
    api.announce(tell);
  }

  function openRound(): void {
    round = rounds[index]!;
    Object.assign(shown, { zoom: 1, walker: 0, clearing: 1, rings: 1, planks: false });
    part('task').textContent = TASKS[round.id];
    stripPictures = [];
    arrive(`${TITLES[round.id]}. ${TASKS[round.id]} Spot 1 of ${SPOTS}.`);
    animate([]);
  }

  function goTo(next: number): void {
    index = next;
    rounds[index] = newRound(ROUNDS[index]!, api.rng);
    openRound();
    root.scrollIntoView?.({ block: 'nearest', behavior: api.reducedMotion ? 'auto' : 'smooth' });
  }

  function button(text: string, main: boolean, act: () => void): HTMLButtonElement {
    const made = element('button', text, main ? 'button' : 'button quiet');
    made.type = 'button';
    made.addEventListener('click', act);
    return made;
  }
  function showCard(label: string, content: Node[], focus: HTMLElement): void {
    form.hidden = true;
    card.setAttribute('aria-label', label);
    card.replaceChildren(...content);
    card.hidden = false;
    focus.focus({ preventScroll: true });
    card.scrollIntoView?.({ block: 'nearest', behavior: api.reducedMotion ? 'auto' : 'smooth' });
  }

  function lockNow(): void {
    if (locked() || shown.planks) return;
    const result = lock(round, tilt, zoomWanted());
    showStatus();
    const words = explainSpot(round, at);
    const title = element('p', `${GRADES[result.grade]}: ${result.points} points`, `title ${result.grade}`);
    const key = element('p', result.error === 0 ? 'Solid plank: yours, and the ground' : 'Dotted: your plank. Solid: the slope of the ground', 'key');
    const next = done(round) ? button('See the whole hill', true, closeRound) : button('Walk on', true, walkOn);
    showCard('How the plank fits', [title, element('p', words), key, next], next);
    api.announce(`${title.textContent}. ${words}`);
    shown.clearing = hidden() ? 0 : 1;
    shown.rings = 0;
    const settle = change('tilt', shown.tilt, spot().slope, 0.3);
    animate([
      ...(hidden() ? [change('clearing', 0, 1, 0.4)] : []), settle,
      ...(Math.abs(result.error) <= FLUSH ? [change('rings', 0, 1, 0.5)] : [change('rings', 1, 1, 0.01)]),
    ]);
  }

  function walkOn(): void {
    const from = at;
    arrive(`Spot ${from + 2} of ${SPOTS}.`);
    shown.walker = from;
    animate([...(shown.zoom > 1 ? [change('zoom', shown.zoom, 1, 0.4)] : []), change('walker', from, from + 1, 0.7)]);
  }

  /** The same spot at three zoom levels, each with the tangent. */
  function zoomStrip(): HTMLElement {
    const { x, slope } = mostSurprising(round);
    const strip = element('div', '', 'strip');
    for (const zoom of [1, 16, 256]) {
      const picture = element('canvas');
      picture.setAttribute('role', 'img');
      picture.setAttribute('aria-label', `The ground at zoom ${zoom}: ${zoom === 1 ? 'the whole hill, where the line seems to be wrong' : zoom === 16 ? 'a wave, and the line touches it at one point' : 'straight, and the line lies along it'}.`);
      const figure = element('figure');
      figure.append(picture, element('figcaption', `×${zoom}`));
      strip.append(figure);
      stripPictures.push(() => {
        const width = Math.max(60, Math.round(figure.clientWidth));
        const context = fitCanvas(picture, width, width);
        context.fillStyle = api.color('--water-soft');
        context.fillRect(0, 0, width, width);
        const cam = { x, h: round.hill.height(x), left: width / 2, top: width / 2, scale: (width / WIDTH) * zoom };
        drawGround(context, round.hill, cam, width, width, false);
        const [dx, dy] = [width, width * slope];
        for (const [color, thick] of [[api.color('--bg'), 5], [api.color('--blaze'), 2.5]] as const) {
          context.strokeStyle = color;
          context.lineWidth = thick;
          context.beginPath();
          context.moveTo(cam.left - dx, cam.top + dy);
          context.lineTo(cam.left + dx, cam.top - dy);
          context.stroke();
        }
      });
    }
    return strip;
  }

  function nudgeTable(): HTMLElement {
    const last = round.spots[SPOTS - 1]!;
    const table = element('table');
    const head = element('tr');
    head.append(...['Nudge', 'Rise', 'Slope'].map((text) => Object.assign(element('th', text), { scope: 'col' })));
    const body = element('tbody');
    for (const reading of allReadings(round, last)) {
      const row = element('tr', '', Math.abs(reading.slope - last.slope) <= FLUSH ? 'fits' : '');
      row.append(element('td', `${reading.nudge} m`), element('td', `${show(reading.rise)} m`), element('td', show(reading.slope)));
      if (row.className) row.lastElementChild!.append(element('span', ' fits'));
      body.append(row);
    }
    table.append(element('thead'), body);
    table.tHead!.append(head);
    return table;
  }

  function closeRound(): void {
    shown.planks = true;
    shown.clearing = hidden() ? 0 : 1;
    const flush = round.locks.filter((each) => each.grade === 'flush').length;
    const title = element('p', `${points(round)} of ${ROUND_POINTS} points, ${flush} of ${SPOTS} flush`, 'title');
    title.tabIndex = -1;
    const texts = explainRound(round).map((text) => element('p', text));
    const extra = round.id === 'zoom' ? [zoomStrip()] : round.id === 'nudge' ? [nudgeTable()] : [];
    const actions = element('div', '', 'link-row');
    const last = index === ROUNDS.length - 1;
    actions.append(last ? button('Finish', true, finish) : button('Next hill', true, () => goTo(index + 1)), button('New hill of this kind', false, () => goTo(index)));
    showCard('How this hill went', [title, texts[0]!, ...extra, ...texts.slice(1), actions], title);
    for (const paint of stripPictures) paint();
    animate([...(shown.zoom > 1 ? [change('zoom', shown.zoom, 1, 0.5)] : []), ...(hidden() ? [change('clearing', 0, 1, 0.8)] : [])]);
  }

  function finish(): void {
    const score = total();
    const flush = rounds.flatMap((each) => each.locks).filter((each) => each.grade === 'flush').length;
    const list = element('ul');
    list.append(...TAKEAWAYS.map((text) => element('li', text)));
    const title = element('p', 'What to take with you', 'title');
    card.replaceChildren(title, element('p', `${flush} of ${ROUNDS.length * SPOTS} planks were a flush fit. The hills are new every time.`), list);
    api.complete({ score, maxScore: MAX_SCORE, stars: stars(score) });
  }

  /* ---------- Listeners ---------- */

  form.addEventListener('submit', (event) => {
    event.preventDefault();
    lockNow();
  });
  tiltInput.addEventListener('input', () => {
    setTilt(Number(tiltInput.value));
    if (round.id === 'nudge') showReadings();
  });
  zoomInput.addEventListener('input', () => setZoom(Number(zoomInput.value)));
  form.addEventListener('keydown', (event) => {
    const { target, key } = event;
    if (target !== tiltInput && target !== zoomInput) return;
    // Browsers disagree on whether Enter in a slider submits its form.
    if (key === 'Enter') {
      event.preventDefault();
      if (!event.repeat) lockNow();
    } else if (round.id === 'zoom' && (key === '+' || key === '=' || key === '-')) {
      event.preventDefault();
      setZoom(Number(zoomInput.value) + (key === '-' ? -1 : 1));
    } else if (target === tiltInput && (key === 'ArrowUp' || key === 'ArrowDown')) {
      event.preventDefault();
      setTilt(tilt + (key === 'ArrowUp' ? 0.1 : -0.1));
      if (round.id === 'nudge') showReadings();
    }
  });

  /** Turns the plank so that it points at the pointer. */
  function pull(event: PointerEvent, side: number): void {
    const box = canvas.getBoundingClientRect();
    const { width, height } = size();
    const cam = camera(width, height, shown.zoom, ranger());
    const across = (event.clientX - box.left) * (width / box.width) - cam.left;
    const up = cam.top - (event.clientY - box.top) * (height / box.height);
    // Close to the boots, or past them, the smallest movement would swing the plank around.
    setTilt(up / (side * Math.max(12, side * across)));
    if (round.id === 'nudge') showReadings();
  }
  function hold(target: HTMLElement, sideOf: (event: PointerEvent) => number): void {
    let side = 0;
    target.addEventListener('pointerdown', (event) => {
      if (event.button !== 0 || locked() || shown.planks || shown.walker % 1 !== 0) return;
      side = sideOf(event);
      if (!side) return;
      event.preventDefault();
      target.setPointerCapture(event.pointerId);
      pull(event, side);
    });
    target.addEventListener('pointermove', (event) => {
      if (side && !locked()) pull(event, side);
    });
    for (const type of ['pointerup', 'pointercancel'] as const) target.addEventListener(type, () => (side = 0));
  }
  for (const grip of grips) hold(grip, () => Number(grip.dataset.grip));
  // With a mouse, anywhere in the picture will do. A finger there scrolls the page.
  hold(canvas, (event) => {
    if (event.pointerType !== 'mouse') return 0;
    const { width, height } = size();
    return event.offsetX * (width / canvas.clientWidth) < camera(width, height, shown.zoom, ranger()).left ? -1 : 1;
  });

  function redraw(): void {
    draw();
    for (const paint of stripPictures) paint();
  }
  const stopTheme = api.onThemeChange(redraw);
  let drawnAt = 0;
  const resize = new ResizeObserver(() => {
    const { width } = size();
    if (width === drawnAt) return;
    drawnAt = width;
    redraw();
  });

  openRound();
  drawnAt = size().width;
  resize.observe(scene);
  // Labels are drawn into the canvas, so they have to be drawn again once the font has arrived.
  let open = true;
  void document.fonts?.load(`500 14px ${FONT}`).then(() => {
    if (open) redraw();
  }, () => {});

  return () => {
    open = false;
    stopLoop();
    stopTheme();
    resize.disconnect();
  };
}
