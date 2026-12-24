/**
 * The learner's choice between PyTorch and TensorFlow, for the whole site.
 *
 * It lives in <html data-framework>, so plain CSS shows the right panels. FrameworkInit.astro sets
 * the attribute before the first paint. Any element with data-framework-panel="pytorch" or
 * "tensorflow" follows the choice, without a script of its own.
 */
export type Framework = 'pytorch' | 'tensorflow';

const KEY = 'hodl:framework';
const listeners = new Set<(framework: Framework) => void>();

const asFramework = (value: unknown): Framework => (value === 'tensorflow' ? 'tensorflow' : 'pytorch');

function saved(): Framework {
  try {
    return asFramework(localStorage.getItem(KEY));
  } catch {
    return getFramework();
  }
}

export function getFramework(): Framework {
  return asFramework(document.documentElement.dataset.framework);
}

function apply(framework: Framework) {
  document.documentElement.dataset.framework = framework;
  for (const listener of listeners) listener(framework);
}

export function setFramework(framework: Framework) {
  try {
    localStorage.setItem(KEY, framework);
  } catch {
    // Storage is blocked: the choice lasts until the page is closed.
  }
  apply(framework);
}

/** Calls `listener` now and after every change. Returns a function that stops it. */
export function onFramework(listener: (framework: Framework) => void): () => void {
  listeners.add(listener);
  listener(getFramework());
  return () => listeners.delete(listener);
}

// Another tab changed the choice, or the browser brought this page back from its cache.
addEventListener('storage', (event) => {
  if (event.key === KEY || event.key === null) apply(saved());
});
addEventListener('pageshow', (event) => {
  if (event.persisted) apply(saved());
});
