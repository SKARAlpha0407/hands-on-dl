/** Shows "Done" next to the lessons or assignments that the learner has finished, on a page that lists them. */
import { getState, subscribe } from '../lib/progress';

export function initDoneList(): void {
  const list = document.querySelector<HTMLElement>('[data-done-list]');
  if (!list) return;
  const kind = list.dataset.doneList === 'assignments' ? 'assignments' : 'lessons';
  const render = () => {
    const finished = getState()[kind];
    for (const item of list.querySelectorAll<HTMLElement>('[data-item]')) {
      item.querySelector<HTMLElement>('[data-done]')!.hidden = !finished[item.dataset.item!];
    }
  };
  subscribe(render);
  render();
}
