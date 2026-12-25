/** Fills the progress page from the store, and handles export, import and erasing. */
import {
  badges, canSave, exportState, getState, importState, parseExport, reset, savedCodeCount, streak, subscribe, totalStars, longestStreak, xp, type State,
} from '../../lib/progress';
import { localDate, whenDue } from '../../lib/quiz/dates';
import { queueOf } from '../../lib/quiz/leitner';

const amount = (count: number, one: string, many = `${one}s`) => `${count.toLocaleString('en')} ${count === 1 ? one : many}`;
const list = new Intl.ListFormat('en-GB', { type: 'conjunction' });

/** "3 finished lessons, 2 quiz scores and 1 assignment", or an empty text when there is nothing. */
export function contents(state: State): string {
  const parts: [object, string, string?][] = [
    [state.lessons, 'finished lesson'], [state.quizzes, 'quiz score'], [state.games, 'game result'],
    [state.exercises, 'solved exercise'], [state.assignments, 'finished assignment'], [state.review, 'question in review', 'questions in review'],
  ];
  return list.format(parts.map(([part, one, many]) => [Object.keys(part).length, one, many] as const)
    .filter(([count]) => count > 0).map(([count, one, many]) => amount(count, one, many)));
}

/** The sentence under the heading. `planned` counts the whole course, `ready` the lessons that can be read now. */
export function trailText(done: number, ready: number, planned: number, next: string | undefined): string {
  if (done === 0) return 'Each dot is a lesson on the way down the loss curve. The large one is where you start.';
  if (next) return `${done} of ${planned} lessons finished. Next on the trail: ${next}.`;
  if (ready >= planned) return `All ${planned} lessons finished. You have reached the bottom of the loss curve.`;
  return `${done} of ${planned} lessons finished. ${ready === 1 ? 'It is the only one' : 'Those are all'} that ${ready === 1 ? 'is' : 'are'} ready so far, and more are being written.`;
}

export function initProgressPage(): void {
  const page = document.querySelector<HTMLElement>('[data-progress-page]');
  if (!page) return;
  const part = <T extends HTMLElement = HTMLElement>(name: string) => page.querySelector<T>(`[data-${name}]`)!;
  const all = (selector: string) => page.querySelectorAll<HTMLElement>(selector);
  const lessons = JSON.parse(page.dataset.lessons!) as { id: string; title: string; href: string }[];
  const flag = (element: HTMLElement, name: string, on: boolean) => element.toggleAttribute(`data-${name}`, on);

  function render(): void {
    const state = getState();
    const today = localDate();
    const done = lessons.filter((lesson) => state.lessons[lesson.id]);
    const next = lessons.find((lesson) => !state.lessons[lesson.id]);
    const started = contents(state) !== '' || state.days.length > 0;

    part('empty').hidden = started;
    part('figures').hidden = !started;
    part('not-saving').hidden = canSave();

    // The trail
    for (const stop of all('[data-stop]')) {
      flag(stop, 'done', Boolean(state.lessons[stop.dataset.stop!]));
      flag(stop, 'next', stop.dataset.stop === next?.id);
    }
    if (lessons.length) {
      part('lead').textContent = trailText(done.length, lessons.length, Number(page!.dataset.planned), next?.title);
      const button = part<HTMLAnchorElement>('continue');
      button.hidden = !next;
      if (next) {
        button.href = next.href;
        button.textContent = done.length ? 'Go to the next lesson' : 'Start the first lesson';
      }
    }

    // The numbers
    const run = streak(state, today);
    const longest = longestStreak(state);
    part('lessons-done').textContent = String(done.length);
    part('streak').textContent = String(run);
    part('streak-note').textContent = run && !state.days.includes(today) ? 'study today to keep it' : longest > run ? `longest ${longest}` : '';
    part('stars').textContent = String(totalStars(state));
    part('xp').textContent = xp(state).toLocaleString('en');
    const queue = queueOf(state.review, today);
    part('review-line').hidden = queue.due.length + queue.waiting.length === 0;
    part('review-text').textContent = queue.due.length
      ? `${amount(queue.due.length, 'missed question is', 'missed questions are')} ready for another try.`
      : queue.next ? `${amount(queue.waiting.length, 'missed question')} waiting. The next comes back ${whenDue(queue.next, today)}.` : '';

    // The lessons
    for (const row of all('[data-row]')) {
      const finished = Boolean(state.lessons[row.dataset.row!]);
      flag(row, 'done', finished);
      row.querySelector('.visually-hidden')!.textContent = finished ? ', finished' : '';
    }
    for (const cell of all('[data-quiz-of]')) {
      const quiz = state.quizzes[cell.dataset.quizOf!];
      flag(cell, 'have', Boolean(quiz));
      cell.textContent = quiz ? `Quiz: ${quiz.best} of ${quiz.total}` : 'Quiz: not taken';
    }
    for (const cell of all('[data-game-of]')) {
      const stars = state.games[cell.dataset.gameOf!]?.stars ?? 0;
      flag(cell, 'have', stars > 0);
      cell.textContent = stars ? `Game: ${stars} of 3 stars` : 'Game: no stars';
    }
    for (const cell of all('[data-assignment-of]')) {
      const finished = Boolean(state.assignments[cell.dataset.assignmentOf!]);
      flag(cell, 'have', finished);
      cell.textContent = finished ? 'Assignment: done' : 'Assignment: open';
    }

    // The badges
    const earned = badges(state);
    part('badge-count').textContent = `${earned.filter((badge) => badge.earned).length} of ${earned.length} earned.`;
    for (const badge of earned) {
      const item = page!.querySelector<HTMLElement>(`[data-badge="${badge.id}"]`);
      if (!item) continue;
      flag(item, 'earned', badge.earned);
      item.querySelector('[data-state]')!.textContent = badge.earned ? 'Earned' : badge.need > 1 ? `${badge.have} of ${badge.need}` : 'Not yet';
    }
  }

  const say = (text: string) => { part('message').textContent = text; };

  function download(): void {
    const link = document.createElement('a');
    const address = URL.createObjectURL(new Blob([exportState()], { type: 'application/json' }));
    link.href = address;
    link.download = `hands-on-dl-progress-${localDate()}.json`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(address), 60_000); // Safari still reads it after the click.
    say(`Saved as ${link.download} in your downloads.`);
  }

  /** Opens a dialog and waits for an answer. Escape and Cancel both mean no. */
  function confirmed(dialog: HTMLDialogElement): Promise<boolean> {
    dialog.returnValue = '';
    dialog.showModal();
    return new Promise((resolve) => {
      dialog.addEventListener('close', () => resolve(dialog.returnValue === 'yes'), { once: true });
    });
  }

  async function add(file: File): Promise<void> {
    if (file.size > 5_000_000) return say('That file is too large to be a progress file.');
    const text = await file.text().catch(() => null);
    if (text === null) return say('The browser could not read that file. Try choosing it again.');
    const result = parseExport(text);
    if (!result.ok) return say(result.error);
    const holds = contents(result.state);
    if (!holds) return say('That is a progress file, but there is nothing in it yet.');
    part('import-summary').textContent = `${file.name} holds ${holds}.`;
    if (!(await confirmed(part<HTMLDialogElement>('import-dialog')))) return say('Nothing was added.');
    importState(text);
    say(`Added ${holds}.`);
  }

  for (const button of all('[data-export]')) button.addEventListener('click', download);
  const file = part<HTMLInputElement>('file');
  part('import').addEventListener('click', () => file.click());
  file.addEventListener('change', () => {
    const chosen = file.files?.[0];
    file.value = ''; // So that choosing the same file again still counts as a change.
    if (chosen) void add(chosen);
  });
  part('reset').addEventListener('click', async () => {
    const holds = contents(getState());
    const edited = savedCodeCount();
    if (!holds && !edited) return say('There is nothing to erase.');
    part('reset-summary').textContent = [
      holds && `This browser holds ${holds}. All of it goes, with your points, badges and streak.`,
      edited && `Your own code in ${amount(edited, 'exercise')} goes ${holds ? 'too' : 'back to the start'}. A downloaded copy does not hold that code.`,
    ].filter(Boolean).join(' ');
    if (!(await confirmed(part<HTMLDialogElement>('reset-dialog')))) return say('Nothing was erased.');
    reset();
    say('Everything has been erased from this browser.');
  });

  subscribe(render);
  render();
}
