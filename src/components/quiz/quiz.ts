/** Runs the end-of-lesson quiz. The rules of a sitting are in src/lib/quiz/session.ts. */
import { getState, recordQuiz, subscribe } from '../../lib/progress';
import {
  currentQuestion, missedIn, restoreSession, retrySession, rightIn, startSession, turnOf, withAnswer, type Session,
} from '../../lib/quiz/session';
import { QuestionView } from './question';

/** An unfinished sitting survives a reload, but not the closing of the tab. */
const PREFIX = 'hodl:quiz:';

function sitting(id: string) {
  const key = PREFIX + id;
  return {
    load(): string | null {
      try { return sessionStorage.getItem(key); } catch { return null; }
    },
    save(session: Session): void {
      try { sessionStorage.setItem(key, JSON.stringify(session)); } catch { /* a reload then starts over */ }
    },
    clear(): void {
      try { sessionStorage.removeItem(key); } catch { /* nothing was kept */ }
    },
  };
}

export function initQuizzes(): void {
  for (const root of document.querySelectorAll<HTMLElement>('[data-quiz]')) initQuiz(root);
}

function initQuiz(root: HTMLElement): void {
  const lesson = root.dataset.quiz!;
  const part = (name: string) => root.querySelector<HTMLElement>(`[data-${name}]`)!;
  const store = sitting(lesson);
  const attempts = () => getState().quizzes[lesson]?.attempts ?? 0;

  const views = new Map<string, QuestionView>();
  for (const form of root.querySelectorAll<HTMLFormElement>('form[data-question]')) {
    const view = new QuestionView(form, {
      onAnswer({ right }) {
        session = withAnswer(session, view.id, right);
        if (session.round === 0) {
          if (currentQuestion(session)) store.save(session);
          else finish();
        }
        renderHead(view.id);
        return { next: currentQuestion(session) ? 'Next question' : 'See how you did' };
      },
      onNext: () => show(true),
    });
    views.set(view.id, view);
  }
  const ids = [...views.keys()];
  let session = restoreSession(store.load(), ids, attempts());

  /** Saved when the last answer is in, so that closing the page before the summary loses nothing. */
  function finish(): void {
    store.clear();
    recordQuiz(lesson, { score: rightIn(session), total: ids.length, missed: missedIn(session) });
  }

  function renderBest(): void {
    const saved = getState().quizzes[lesson];
    const best = part('best');
    best.hidden = !saved;
    if (saved) best.textContent = `Best score: ${saved.best} of ${saved.total}`;
  }

  function renderHead(shown: string): void {
    const place = session.queue.indexOf(shown) + 1;
    part('count').textContent = `${session.round ? 'Retry: question' : 'Question'} ${place} of ${session.queue.length}`;
    part('trail').replaceChildren(...session.queue.map((id) => {
      const stop = document.createElement('li');
      const right = session.results[id];
      stop.dataset.state = right === undefined ? 'ahead' : right ? 'right' : 'wrong';
      if (id === shown) stop.dataset.here = '';
      return stop;
    }));
  }

  /** Shows the question to answer now, or the summary when there is none. */
  function show(moveFocus: boolean): void {
    const id = currentQuestion(session);
    for (const view of views.values()) if (view.id !== id) view.putAway();
    part('head').hidden = id === null;
    part('questions').hidden = id === null;
    part('summary').hidden = id !== null;
    if (id === null) return showSummary(moveFocus);
    const view = views.get(id)!;
    renderHead(id);
    view.ask(turnOf(session));
    if (!moveFocus) return;
    view.focus();
    part('head').scrollIntoView({ block: 'nearest' });
  }

  function showSummary(moveFocus: boolean): void {
    const right = rightIn(session);
    const missed = missedIn(session);
    const asked = session.queue.length;
    const saved = getState().quizzes[lesson];
    const first = session.round === 0;
    const best = saved && first ? ` Your best score is ${saved.best} of ${saved.total}.` : '';

    part('headline').textContent = first ? `You got ${right} of ${asked}` : `You fixed ${right} of the ${asked} you missed`;
    part('outcome').textContent = missed.length === 0
      ? (first ? 'Every one right. You are ready for what comes next.' : 'Nothing left to fix. Take the whole quiz again if you want a better score.')
      : `${first ? `That leaves ${missed.length} to look at again.${best}` : 'A retry is practice, so it does not change your score.'}`;

    const counts = new Map<string, number>();
    for (const id of missed) {
      const objective = views.get(id)!.form.dataset.objective!;
      counts.set(objective, (counts.get(objective) ?? 0) + 1);
    }
    for (const item of root.querySelectorAll<HTMLElement>('[data-objectives] > li')) {
      const count = counts.get(item.dataset.objective!) ?? 0;
      item.hidden = count === 0;
      item.querySelector('[data-missed]')!.textContent = count > 1 ? ` (${count} questions)` : '';
    }
    part('revisit').hidden = counts.size === 0;
    part('review').hidden = missed.length === 0;
    const retry = part('retry');
    retry.hidden = missed.length === 0;
    retry.textContent = missed.length === 1 ? 'Retry the one you missed' : `Retry the ${missed.length} you missed`;
    if (moveFocus) part('headline').focus();
  }

  part('retry').addEventListener('click', () => {
    session = retrySession(session);
    show(true);
  });
  part('restart').addEventListener('click', () => {
    session = startSession(ids, attempts());
    show(true);
  });

  subscribe(renderBest);
  renderBest();
  show(false);
}
