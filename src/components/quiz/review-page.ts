/** The review page: shows what is due, asks it, and moves each question to its next box. */
import { dropReviews, getState, recordReview, subscribe } from '../../lib/progress';
import { localDate, longDate, whenDue } from '../../lib/quiz/dates';
import { isDue, LEARNED, queueOf, WAITS, type Card } from '../../lib/quiz/leitner';
import { make, QuestionView } from './question';

/** Questions in one sitting. A long backlog comes in portions. */
const PORTION = 15;

const questions = (count: number) => (count === 1 ? '1 question' : `${count} questions`);

/** What happened to the question, and when it comes back. */
function moved(before: Card, after: Card, right: boolean, today: string): string {
  if (after.box === LEARNED) return 'That was the last box. You have learned this one, and it leaves your list.';
  const back = whenDue(after.due!, today);
  if (!right) return before.box === 1 ? `It stays in box 1 and comes back ${back}.` : `It goes back to box 1 and comes back ${back}.`;
  if (!isDue(before, today)) return `You practised early, so it stays in box ${after.box} and comes back ${back}.`;
  return `It moves to box ${after.box} and comes back ${back}.`;
}

export function initReview(): void {
  const page = document.querySelector<HTMLElement>('[data-review-page]');
  if (!page) return;
  const part = <T extends HTMLElement = HTMLElement>(name: string) => page.querySelector<T>(`[data-${name}]`)!;
  const titles = JSON.parse(page.dataset.titles!) as Record<string, string>;
  const lessonOf = (key: string) => key.slice(0, key.indexOf('/'));
  const lessonUrl = (lesson: string) => `${page.dataset.lessonsUrl}${lesson}/`;
  let running = false;

  /** Buttons are chosen by name; everything not named is hidden. */
  function panel(title: string, text: string, buttons: { start?: string; early?: boolean; browse?: boolean; progress?: boolean } = {}): void {
    part('title').textContent = title;
    part('body').textContent = text;
    part('start').hidden = !buttons.start;
    part('start').textContent = buttons.start ?? '';
    part('early').hidden = !buttons.early;
    part('browse').hidden = !buttons.browse;
    part('browse').classList.toggle('quiet', Boolean(buttons.start));
    part('progress-link').hidden = !buttons.progress;
    part('buttons').hidden = !Object.values(buttons).some(Boolean);
  }

  function renderBoxes(): void {
    const queue = queueOf(getState().review, localDate());
    [...queue.boxes, queue.learned].forEach((count, index) => {
      page!.querySelector(`[data-box="${index + 1}"]`)!.textContent = count ? questions(count) : index < WAITS.length ? 'Empty' : 'None yet';
    });
  }

  function overview(): void {
    const today = localDate();
    const { due, waiting, learned, next } = queueOf(getState().review, today);
    if (due.length) {
      const portion = Math.min(PORTION, due.length);
      panel(
        due.length === 1 ? 'One question is ready' : `${due.length} questions are ready`,
        due.length > PORTION
          ? `Start with ${PORTION}. The rest will wait for you.`
          : 'Try to recall each answer before you read the options. The effort is the useful part.',
        { start: `Review ${questions(portion)}` },
      );
    } else if (waiting.length) {
      panel(
        'Nothing is due today',
        `${waiting.length === 1 ? 'One question is' : `${waiting.length} questions are`} waiting. The next one comes back ${whenDue(next!, today)}, on ${longDate(next!)}.`,
        { early: true, browse: true },
      );
    } else if (learned) {
      panel('Your list is clear', `You have learned ${questions(learned)} that you once missed. New misses will show up here the day after.`, { browse: true, progress: true });
    } else {
      panel('Nothing to review yet', 'When you miss a question in a quick check or a lesson quiz, it lands here and comes back the next day. So wrong answers are useful: go and collect a few.', { browse: true });
    }
  }

  /** Reads the questions out of their lesson pages. Null when a page could not be loaded. */
  async function load(keys: string[]): Promise<Map<string, HTMLFormElement> | null> {
    const lessons = [...new Set(keys.map(lessonOf))];
    const pages = await Promise.all(lessons.map(async (lesson) => {
      if (!Object.hasOwn(titles, lesson)) return { lesson, doc: null };
      const response = await fetch(lessonUrl(lesson));
      if (!response.ok) throw new Error(`${response.status} for lesson ${lesson}`);
      const doc = new DOMParser().parseFromString(await response.text(), 'text/html');
      // A sign-in page of a hotel network also answers "200 OK". Without this, it would look as if every question had been removed.
      if (!doc.querySelector(`form[data-question][data-lesson="${lesson}"]`)) throw new Error(`no questions in lesson ${lesson}`);
      return { lesson, doc };
    })).catch((error: unknown) => {
      console.warn('Review: could not load the questions.', error);
      return null;
    });
    if (!pages) return null;
    const docs = new Map(pages.map(({ lesson, doc }) => [lesson, doc]));
    const found = new Map<string, HTMLFormElement>();
    for (const key of keys) {
      const lesson = lessonOf(key);
      const id = key.slice(lesson.length + 1);
      const form = docs.get(lesson)?.querySelector<HTMLFormElement>(`form[data-question="${CSS.escape(id)}"][data-lesson="${lesson}"]`);
      if (form) found.set(key, document.importNode(form, true));
    }
    return found;
  }

  async function start(early: boolean): Promise<void> {
    if (running) return;
    running = true;
    const queue = queueOf(getState().review, localDate());
    const keys = (early ? queue.waiting : queue.due).slice(0, PORTION);
    panel('Fetching your questions', 'One moment.');
    part('title').focus();

    const forms = await load(keys);
    if (!forms) {
      running = false;
      panel('The questions did not load', 'Check your connection and try again. Nothing on your list has changed.', { start: early ? undefined : 'Try again', early });
      part('title').focus();
      return;
    }
    // The course changes now and then. A question that no longer exists cannot be asked.
    dropReviews(keys.filter((key) => !forms.has(key)));
    if (!forms.size) {
      running = false;
      overview();
      part('title').focus();
      return;
    }
    ask([...forms]);
  }

  function ask(forms: [string, HTMLFormElement][]): void {
    let at = 0;
    let right = 0;
    const show = () => {
      const [key, form] = forms[at]!;
      const lesson = lessonOf(key);
      part('count').textContent = `Question ${at + 1} of ${forms.length}`;
      const from = part<HTMLAnchorElement>('from');
      from.textContent = titles[lesson]!;
      from.href = lessonUrl(lesson);
      const view = new QuestionView(form, {
        onAnswer(verdict) {
          const today = localDate();
          const before = getState().review[key];
          recordReview(key, verdict.right);
          const after = getState().review[key];
          if (verdict.right) right++;
          return {
            next: at + 1 < forms.length ? 'Next question' : 'Finish',
            note: before && after ? make('p', 'aside', moved(before, after, verdict.right, today)) : undefined,
          };
        },
        onNext() {
          if (++at < forms.length) return show();
          finish(right, forms.length);
        },
      });
      // Here the question is the page's main business, so its buttons take the main colour.
      for (const button of form.querySelectorAll('.actions .button')) button.classList.remove('quiet');
      part('stage').replaceChildren(form);
      view.ask(`review-${localDate()}`);
      view.focus();
    };
    part('now').hidden = true;
    part('run').hidden = false;
    show();
  }

  function finish(right: number, asked: number): void {
    running = false;
    part('run').hidden = true;
    part('stage').replaceChildren();
    part('now').hidden = false;
    const left = queueOf(getState().review, localDate()).due.length;
    const text = right === asked ? 'Every one right.' : `${asked - right === 1 ? 'The one you missed comes' : `The ${asked - right} you missed come`} back tomorrow.`;
    panel(
      `Review done: ${right} of ${asked} right`,
      left ? `${text} ${left === 1 ? 'One more is' : `${left} more are`} ready if you want to go on.` : text,
      { start: left ? `Review ${questions(Math.min(PORTION, left))}` : undefined, browse: true, progress: true },
    );
    part('title').focus();
  }

  part('start').addEventListener('click', () => void start(false));
  part('early').addEventListener('click', () => void start(true));
  subscribe(() => {
    renderBoxes();
    // Another tab may add or answer questions; the panel follows unless a review is under way or just ended.
    if (!running && !part('title').matches(':focus')) overview();
  });
  renderBoxes();
  overview();
}
