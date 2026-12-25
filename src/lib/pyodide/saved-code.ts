/**
 * Keeps a learner's edits to in-browser code in localStorage, one key per exercise.
 * Storage can be full, blocked or absent. Then edits simply last as long as the page does.
 */
const PREFIX = 'hodl:code:';

export interface CodeStore {
  /** Its key in localStorage, to recognise a change made in another tab. */
  readonly name: string;
  load(): string | null;
  /** Returns false when the browser refused to keep the edits. */
  save(code: string): boolean;
  clear(): void;
}

function browserStorage(): Storage | null {
  try {
    return globalThis.localStorage ?? null;
  } catch {
    return null;
  }
}

/** `key` is "<lesson>/<exercise>". Code equal to the starter is not worth keeping. */
export function codeStore(key: string, starter: string, storage = browserStorage()): CodeStore {
  const name = PREFIX + key;
  const store: CodeStore = {
    name,
    load() {
      try {
        const code = storage?.getItem(name) ?? null;
        return code === starter ? null : code;
      } catch {
        return null;
      }
    },
    save(code) {
      if (code === starter) {
        store.clear();
        return true;
      }
      try {
        if (!storage) return false;
        storage.setItem(name, code);
        return true;
      } catch {
        return false;
      }
    },
    clear() {
      try {
        storage?.removeItem(name);
      } catch {
        // Nothing was kept, so there is nothing to remove.
      }
    },
  };
  return store;
}
