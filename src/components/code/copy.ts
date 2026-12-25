/** Copying code, for the lesson's code tabs and for every block that has a button of its own. */

/** Copies the text of `code`. The button and the live region next to it say what happened, for a moment. */
export async function copyCode(code: HTMLElement, button: HTMLButtonElement, status: HTMLElement): Promise<void> {
  const label = (button.dataset.label ??= button.textContent!);
  try {
    await navigator.clipboard.writeText(code.textContent ?? '');
    button.textContent = 'Copied';
    status.textContent = 'Code copied';
  } catch {
    // Some browsers block the clipboard. Selecting the code leaves one key press to do.
    getSelection()?.selectAllChildren(code);
    button.textContent = 'Selected';
    status.textContent = 'Copying is blocked in this browser. The code is selected: copy it with the keyboard.';
  }
  clearTimeout(Number(button.dataset.timer));
  button.dataset.timer = String(window.setTimeout(() => {
    button.textContent = label;
    status.textContent = '';
  }, 2500));
}

/** Connects every `data-copy-block` button to the code in the `data-copyable` around it. One listener serves the whole page. */
export function initCopyButtons(): void {
  document.addEventListener('click', ({ target }) => {
    const button = target instanceof Element && target.closest<HTMLButtonElement>('[data-copy-block]');
    const block = button && button.closest('[data-copyable]');
    const code = block && block.querySelector<HTMLElement>('pre code');
    if (button && code) void copyCode(code, button, block.querySelector<HTMLElement>('[data-copied]')!);
  });
}
