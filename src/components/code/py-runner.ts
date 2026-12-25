/** Behaviour of <PyRunner>: the lazy editor, the buttons, and showing what a run produced. */
import { inlineCode } from '../../lib/exercise';
import type { CheckResult, Progress, PythonError, RunOutput, RunResult } from '../../lib/pyodide/protocol';
import { python, RUN_TIMEOUT_MS, type RunHandle, type RunOutcome, type RunStatus } from '../../lib/pyodide/runner';
import { codeStore, type CodeStore } from '../../lib/pyodide/saved-code';
import { getState, recordExercise, subscribe } from '../../lib/progress';
import type { CodeEditor } from './editor';

interface Source {
  lesson: string;
  exercise: string;
  title: string;
  starter: string;
  tests: string | null;
}

const SECONDS = RUN_TIMEOUT_MS / 1000;

type Child = Node | string | null | false;

function el<K extends keyof HTMLElementTagNameMap>(tag: K, className: string, ...children: Child[]): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (className) node.className = className;
  node.append(...children.filter((child): child is Node | string => child !== null && child !== false));
  return node;
}

function mark(passed: boolean): SVGSVGElement {
  const NS = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(NS, 'svg');
  const attributes = { width: 22, height: 22, viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor', 'stroke-width': 2.4, 'stroke-linecap': 'round', 'stroke-linejoin': 'round', 'aria-hidden': 'true' };
  for (const [name, value] of Object.entries(attributes)) svg.setAttribute(name, String(value));
  const path = document.createElementNS(NS, 'path');
  path.setAttribute('d', passed ? 'm5 12.5 4.5 4.5L19 7.5' : 'm7 7 10 10M17 7 7 17');
  svg.append(path);
  return svg;
}

const plural = (count: number, noun: string) => `${count} ${noun}${count === 1 ? '' : 's'}`;

class PyRunner extends HTMLElement {
  #source!: Source;
  #store!: CodeStore;
  #editor: CodeEditor | null = null;
  #editorLoading: Promise<CodeEditor | null> | null = null;
  #code = '';
  /** True while this tab holds edits that are not in storage. Only then may it write, or it would undo the work of another tab. */
  #unsaved = false;
  #beforeReset: string | null = null;
  #handle: RunHandle | null = null;
  #images: string[] = [];
  #saveTimer = 0;
  #slowTimer = 0;
  #cleanup = new AbortController();

  connectedCallback() {
    if (this.#source) return;
    this.#source = JSON.parse(this.#part('source').textContent!);
    const { lesson, exercise, starter } = this.#source;
    this.#store = codeStore(`${lesson}/${exercise}`, starter);
    this.#code = this.#store.load() ?? starter;

    const { signal } = this.#cleanup;
    this.#part('run').addEventListener('click', () => this.#run(false));
    this.#maybe('check')?.addEventListener('click', () => this.#run(true));
    this.#part('stop').addEventListener('click', () => this.#handle?.stop());
    this.#part('reset').addEventListener('click', () => this.#reset());
    this.#part('undo').addEventListener('click', () => this.#undoReset());
    if (/Mac|iPhone|iPad/.test(navigator.platform)) this.#part('mod').textContent = 'Cmd';

    // The editor is fetched when the block comes near the screen, or at once if it is used.
    const code = this.#part('code');
    const near = new IntersectionObserver(
      (entries) => {
        if (entries.some((entry) => entry.isIntersecting)) void this.#openEditor();
      },
      { rootMargin: '400px' },
    );
    near.observe(code);
    signal.addEventListener('abort', () => near.disconnect());
    code.addEventListener('pointerup', () => !this.#editor && void this.#openEditor().then((editor) => editor?.focus()), { signal });

    addEventListener('pagehide', () => this.#save(), { signal });
    // Another tab changed or erased this code, or did so while this page was asleep in the browser's cache.
    addEventListener('storage', ({ key }) => { if (key === null || key === this.#store.name) this.#follow(); }, { signal });
    addEventListener('pageshow', ({ persisted }) => { if (persisted) this.#follow(); }, { signal });
    python.onReady(() => (this.#part('first-run').hidden = true));

    const showSolved = () => (this.#part('solved').hidden = !(`${lesson}/${exercise}` in getState().exercises));
    signal.addEventListener('abort', subscribe(showSolved));
    showSolved();
  }

  disconnectedCallback() {
    // Moving an element also disconnects it for a moment; only clean up when it is really gone.
    queueMicrotask(() => {
      if (this.isConnected) return;
      this.#handle?.stop();
      this.#save();
      this.#clear();
      this.#cleanup.abort();
    });
  }

  #maybe<T extends HTMLElement = HTMLElement>(name: string): T | null {
    return this.querySelector<T>(`[data-${name}]`);
  }

  #part<T extends HTMLElement = HTMLElement>(name: string): T {
    return this.#maybe<T>(name)!;
  }

  /* ---------- editing ---------- */

  #openEditor(): Promise<CodeEditor | null> {
    return (this.#editorLoading ??= import('./editor').then(
      ({ createEditor }) => {
        const help = this.#part('help');
        const editor = createEditor({
          code: this.#code,
          label: `Python code: ${this.#source.title}`,
          describedBy: help.id,
          onChange: (code) => this.#changed(code),
          onRun: () => this.#run(false),
          onTabLeaves: (leaves) => {
            this.#part('tab-indents').hidden = leaves;
            this.#part('tab-leaves').hidden = !leaves;
          },
        });
        const place = this.#part('code');
        // Whoever was reading the plain block with the keyboard goes on in the editor that replaces it.
        const reading = place.contains(document.activeElement);
        place.replaceChildren(editor.dom);
        this.#editor = editor;
        if (reading) editor.focus();
        return editor;
      },
      () => {
        // Offline, most likely. The code can still be read, and run if Python is already here.
        this.#editorLoading = null;
        this.#say('The editor did not load, so this code cannot be changed yet. Check your connection and try again.');
        return null;
      },
    ));
  }

  #changed(code: string) {
    this.#code = code;
    this.#unsaved = true;
    this.#hideUndo();
    clearTimeout(this.#saveTimer);
    this.#saveTimer = window.setTimeout(() => this.#save(), 400);
  }

  #save() {
    clearTimeout(this.#saveTimer);
    if (this.#unsaved) this.#unsaved = !this.#store.save(this.#code);
  }

  #replaceCode(code: string) {
    this.#code = code;
    if (this.#editor) this.#editor.code = code;
    this.#unsaved = true;
    this.#save();
  }

  /** Shows what is in storage now, unless something was typed here in the last moment. */
  #follow() {
    const code = this.#store.load() ?? this.#source.starter;
    if (this.#unsaved || code === this.#code) return;
    this.#code = code;
    if (this.#editor) this.#editor.code = code;
    // The editor has just reported this as an edit, and it is not one.
    clearTimeout(this.#saveTimer);
    this.#unsaved = false;
  }

  #reset() {
    if (this.#handle) return;
    const { starter } = this.#source;
    if (this.#code === starter) return this.#say('This is the starting code already.');
    const before = this.#code;
    this.#replaceCode(starter);
    this.#clear();
    this.#beforeReset = before;
    this.#part('undo').hidden = false;
    this.#say('Back to the starting code.');
  }

  #undoReset() {
    const code = this.#beforeReset;
    if (code === null) return;
    this.#replaceCode(code);
    this.#hideUndo();
    this.#say('Your changes are back.');
    this.#part('reset').focus();
  }

  #hideUndo() {
    this.#beforeReset = null;
    this.#part('undo').hidden = true;
  }

  /* ---------- running ---------- */

  async #run(check: boolean) {
    if (this.#handle) return;
    this.#save();
    this.#clear();
    this.#hideUndo();
    this.#say('');
    this.#busy(true);
    this.#handle = python.run({
      code: this.#code,
      tests: check ? this.#source.tests : null,
      onStatus: (status) => this.#showStatus(status),
      onOutput: (output) => this.#showOutput(output),
    });
    const outcome = await this.#handle.outcome;
    this.#handle = null;
    if (!this.isConnected) return;
    this.#busy(false);
    this.#showOutcome(outcome, check);
  }

  #busy(busy: boolean) {
    // aria-disabled, not disabled: the pressed button must keep the keyboard focus.
    for (const name of ['run', 'check', 'reset']) this.#maybe(name)?.setAttribute('aria-disabled', String(busy));
    const stop = this.#part('stop');
    if (!busy) {
      clearTimeout(this.#slowTimer);
      this.#progress(null);
      if (document.activeElement === stop) this.#part('run').focus();
    }
    stop.hidden = !busy;
  }

  #showStatus(status: RunStatus) {
    clearTimeout(this.#slowTimer);
    if (status.phase === 'loading') {
      this.#say(status.text);
      this.#progress(status);
      return;
    }
    this.#progress(null);
    if (status.phase === 'waiting') return this.#say('Waiting for another code block to finish.');
    this.#say('Running.');
    this.#slowTimer = window.setTimeout(
      () => this.#say(`Still running. It stops by itself after ${SECONDS} seconds.`),
      3000,
    );
  }

  #showOutcome(outcome: RunOutcome, check: boolean) {
    switch (outcome.kind) {
      case 'done':
        return this.#showResult(outcome.result, check);
      case 'stopped':
        return this.#say('Stopped. Your code is still here.');
      case 'timeout':
        return this.#say(`Stopped after ${outcome.seconds} seconds. Look for a loop that never ends, or use fewer steps.`);
      case 'offline':
        return this.#say(
          navigator.onLine
            ? 'Python could not be downloaded. Check your internet connection, then press Run again. The rest of this page works without it.'
            : 'You are offline, and Python has to be downloaded first. Connect to the internet, then press Run again. The rest of this page works without it.',
        );
      case 'failed':
        return this.#say(
          outcome.reason === 'crash'
            ? 'Python crashed and will start again on the next run. Very large arrays or very deep recursion can cause this.'
            : `This browser could not start Python. An up-to-date version of Chrome, Edge, Firefox or Safari can. (${outcome.detail || 'No details were given.'})`,
        );
    }
  }

  #showResult({ error, limit, tests, seconds }: RunResult, check: boolean) {
    if (limit) {
      return this.#say(
        limit === 'output'
          ? 'Stopped, because it printed too much. Print less often, for example every 100 steps.'
          : 'Stopped, because it drew too many figures. Draw one every few steps instead.',
      );
    }
    if (error) {
      this.#showError(error);
      const where = error.line ? ` on line ${error.line}` : '';
      return this.#say(`Stopped${where}: ${error.type}.${check ? ' The checks run once this is fixed.' : ''}`);
    }
    if (tests) return this.#showChecks(tests);
    const silent = !this.#part('output').hasChildNodes();
    const time = seconds < 0.1 ? 'less than 0.1 seconds' : `${seconds.toFixed(1)} seconds`;
    this.#say(silent ? 'Finished. It printed nothing.' : `Finished in ${time}.`);
  }

  /* ---------- showing results ---------- */

  #say(text: string) {
    const status = this.#part('status');
    if (status.textContent !== text) status.textContent = text;
  }

  #progress(progress: Progress | null) {
    const bar = this.#part<HTMLProgressElement>('progress');
    bar.hidden = progress === null;
    this.#part('detail').textContent = progress?.detail ?? '';
    if (typeof progress?.percent === 'number') bar.value = progress.percent;
    else bar.removeAttribute('value');
  }

  #clear() {
    for (const image of this.#images) URL.revokeObjectURL(image);
    this.#images = [];
    this.#part('output').replaceChildren();
    this.#part('output').hidden = true;
    this.#part('checks').replaceChildren();
    this.#part('checks').hidden = true;
    this.#editor?.markLine(null);
  }

  #showOutput(output: RunOutput) {
    const box = this.#outputBox();
    if (output.kind === 'figure') {
      const image = el('img', '');
      image.src = URL.createObjectURL(new Blob([output.png], { type: 'image/png' }));
      this.#images.push(image.src);
      image.width = output.width;
      image.height = output.height;
      image.alt = output.alt;
      box.append(image);
      return;
    }
    let block = box.lastElementChild;
    if (!(block instanceof HTMLPreElement) || !block.classList.contains(output.kind)) {
      block = el('pre', output.kind);
      (block as HTMLElement).tabIndex = 0;
      block.setAttribute('role', 'group');
      block.setAttribute('aria-label', output.kind === 'stdout' ? 'Printed text' : 'Warnings');
      box.append(block);
    }
    block.append(output.text);
  }

  #outputBox(): HTMLElement {
    const box = this.#part('output');
    if (box.hidden) box.replaceChildren(el('p', 'caption', 'Output'));
    box.hidden = false;
    return box;
  }

  #showError(error: PythonError) {
    const box = this.#part('output');
    const { line } = error;
    let jump: HTMLButtonElement | null = null;
    if (line) {
      this.#editor?.markLine(line);
      jump = el('button', 'button quiet', `Go to line ${line}`);
      jump.type = 'button';
      jump.onclick = () => void this.#openEditor().then((editor) => editor?.goToLine(line));
    }
    // Quoted code scrolls sideways, because the ^^^^ below it must stay in place. Messages wrap.
    const lines = error.trace.split('\n').map((text) => el('span', text.startsWith(' ') ? '' : 'wraps', `${text}\n`));
    const trace = el('pre', '', ...lines);
    trace.tabIndex = 0;
    trace.setAttribute('role', 'group');
    trace.setAttribute('aria-label', 'Python error message');
    box.append(el('div', 'mistake', trace, error.note !== null && el('p', '', error.note), jump));
    box.hidden = false;
  }

  #showChecks(checks: CheckResult[]) {
    const passed = checks.filter((check) => check.passed).length;
    const box = this.#part('checks');
    const list = el('ul', '', ...checks.map(showCheck));
    list.setAttribute('role', 'list');
    box.replaceChildren(list);
    box.hidden = false;

    if (passed < checks.length) {
      const line = checks.find((check) => !check.passed)?.error?.line ?? null;
      this.#editor?.markLine(line);
      return this.#say(`${passed} of ${plural(checks.length, 'check')} passed. Start with the first one that did not.`);
    }
    const { lesson, exercise } = this.#source;
    recordExercise(lesson, exercise);
    this.#say(checks.length === 1 ? 'The check passed. Exercise solved.' : `All ${checks.length} checks passed. Exercise solved.`);
  }
}

/** Text with `backticks` as nodes, never as HTML: it can hold anything the learner typed. */
const withCode = (text: string) => inlineCode(text).map((part) => (part.code ? el('code', '', part.text) : part.text));

function showCheck({ label, passed, error, printed }: CheckResult): HTMLLIElement {
  const text = el('div', '', el('span', 'visually-hidden', passed ? 'Passed: ' : 'Did not pass: '), label);
  if (error) {
    const plain = error.type === 'AssertionError';
    const reason = plain ? error.message : `${error.type}${error.line ? ` on line ${error.line}` : ''}: ${error.message}`;
    const why = el('div', 'why', reason.includes('\n') ? block(reason) : el('p', '', ...withCode(reason)));
    if (error.note) why.append(el('p', '', error.note));
    if (printed) why.append(el('p', '', 'Printed during this check:'), block(printed.trimEnd()));
    text.append(why);
  }
  return el('li', passed ? 'passed' : 'failed', mark(passed), text);
}

function block(text: string): HTMLPreElement {
  const pre = el('pre', '', text);
  pre.tabIndex = 0;
  return pre;
}

if (!customElements.get('py-runner')) customElements.define('py-runner', PyRunner);
