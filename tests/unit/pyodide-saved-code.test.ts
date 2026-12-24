import { describe, expect, it } from 'vitest';
import { codeStore } from '../../src/lib/pyodide/saved-code';

function fakeStorage(): Storage {
  const items = new Map<string, string>();
  return {
    getItem: (key) => items.get(key) ?? null,
    setItem: (key, value) => void items.set(key, value),
    removeItem: (key) => void items.delete(key),
    clear: () => items.clear(),
    key: (index) => [...items.keys()][index] ?? null,
    get length() {
      return items.size;
    },
  };
}

describe('codeStore', () => {
  it('keeps edits per exercise', () => {
    const storage = fakeStorage();
    codeStore('04-x/loss', 'start', storage).save('mine');
    expect(codeStore('04-x/loss', 'start', storage).load()).toBe('mine');
    expect(codeStore('04-x/other', 'start', storage).load()).toBeNull();
    expect(storage.key(0)).toBe('hodl:code:04-x/loss');
  });

  it('stores nothing for unchanged code', () => {
    const storage = fakeStorage();
    const store = codeStore('04-x/loss', 'start', storage);
    store.save('mine');
    store.save('start');
    expect(storage.length).toBe(0);
    expect(store.load()).toBeNull();
  });

  it('survives storage that is full, blocked or missing', () => {
    const blocked = new Proxy({} as Storage, {
      get() {
        throw new Error('blocked');
      },
    });
    for (const storage of [blocked, null]) {
      const store = codeStore('04-x/loss', 'start', storage);
      expect(store.save('mine')).toBe(false);
      expect(store.load()).toBeNull();
      expect(() => store.clear()).not.toThrow();
    }
  });
});
