/** Quick checks: answer, read why, and try again as often as you like. */
import { recordCheck } from '../../lib/progress';
import { make, QuestionView } from './question';

export function initQuickChecks(): void {
  for (const section of document.querySelectorAll<HTMLElement>('[data-quick-check]')) {
    const form = section.querySelector<HTMLFormElement>('form[data-question]');
    if (!form) continue;
    let turn = 0;
    const view = new QuestionView(form, {
      onAnswer({ right }) {
        recordCheck(view.lesson, view.id, right);
        if (right) return { next: 'Answer it again' };
        const link = document.createElement('a');
        link.href = section.dataset.reviewUrl!;
        link.textContent = 'review page';
        return { next: 'Try again', note: make('p', 'aside', 'This question comes back tomorrow on your ', link, '.') };
      },
      onNext() {
        view.ask(String(++turn));
        view.focus();
      },
    });
    view.ask('0');
  }
}
