/**
 * Wide formulas, tables and diagrams scroll sideways inside themselves (`data-scroll="Table"`).
 * While one really overflows it has to be reachable by keyboard, with a name; otherwise it should not
 * be an extra Tab stop.
 */
export function initScrollRegions(): void {
  const update = (element: HTMLElement) => {
    if (element.scrollWidth > element.clientWidth + 1) {
      element.tabIndex = 0;
      element.setAttribute('role', 'group');
      element.setAttribute('aria-label', `${element.dataset.scroll || 'Content'}, scrolls sideways`);
    } else {
      element.removeAttribute('tabindex');
      element.removeAttribute('role');
      element.removeAttribute('aria-label');
    }
  };
  const observer = new ResizeObserver((entries) => {
    for (const entry of entries) update(entry.target as HTMLElement);
  });
  for (const element of document.querySelectorAll<HTMLElement>('[data-scroll]')) observer.observe(element);
  // Late web fonts change widths without resizing the box.
  void document.fonts?.ready.then(() => {
    for (const element of document.querySelectorAll<HTMLElement>('[data-scroll]')) update(element);
  });
}
