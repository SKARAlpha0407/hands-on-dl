/** Behaviour of Finish.astro: marking a lesson or an assignment as done, and undoing it. */
import { canSave, completeAssignment, completeLesson, getState, subscribe, uncompleteAssignment, uncompleteLesson } from '../lib/progress';

const KINDS = {
  lesson: { name: 'Lesson', day: (id: string) => getState().lessons[id], complete: completeLesson, undo: uncompleteLesson },
  assignment: { name: 'Assignment', day: (id: string) => getState().assignments[id], complete: completeAssignment, undo: uncompleteAssignment },
};

export function initFinish(kind: keyof typeof KINDS, id: string): void {
  const part = (name: string) => document.querySelector<HTMLElement>(`[data-${name}]`);
  const button = part('finish');
  const title = part('finish-title');
  const text = part('finish-text');
  const status = part('finish-status');
  const badge = part('done-badge');
  if (!button || !title || !text || !status || !badge) return;
  const { name, day, complete, undo } = KINDS[kind];
  const original = { title: title.textContent, text: text.textContent };

  const doneText = (since: string) => {
    if (!canSave()) return 'This browser is not saving progress, so the mark lasts until you close the page.';
    const date = new Date(`${since}T12:00:00`);
    return `You marked it as done on ${date.toLocaleDateString('en-GB', { day: 'numeric', month: 'long' })}.`;
  };
  const render = () => {
    const since = day(id);
    badge.hidden = !since;
    title.textContent = since ? `${name} done` : original.title;
    text.textContent = since ? doneText(since) : original.text;
    button.textContent = since ? 'Mark as not done' : 'Mark as done';
    button.classList.toggle('quiet', Boolean(since));
  };
  button.addEventListener('click', () => {
    if (day(id)) undo(id);
    else complete(id);
    render();
    status.textContent = `${name} marked as ${day(id) ? 'done' : 'not done'}.`;
  });
  subscribe(render);
  render();
}
