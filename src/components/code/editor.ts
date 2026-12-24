/** The CodeMirror 6 editor behind <PyRunner>. Imported on demand, so pages stay light without it. */
import { defaultKeymap, history, historyKeymap, indentWithTab } from '@codemirror/commands';
import { python } from '@codemirror/lang-python';
import { bracketMatching, HighlightStyle, indentOnInput, indentUnit, syntaxHighlighting } from '@codemirror/language';
import { EditorState, Prec, StateEffect, StateField } from '@codemirror/state';
import { Decoration, EditorView, keymap, lineNumbers, type DecorationSet } from '@codemirror/view';
import { tags } from '@lezer/highlight';

export interface CodeEditor {
  dom: HTMLElement;
  code: string;
  focus(): void;
  /** Mark a line as the place where the program stopped, or clear the mark with null. */
  markLine(line: number | null): void;
  goToLine(line: number): void;
}

export interface EditorOptions {
  code: string;
  label: string;
  /** Id of the text that says how to leave the editor. */
  describedBy: string;
  onChange(code: string): void;
  onRun(): void;
  /** True while Tab moves the focus on instead of indenting. */
  onTabLeaves(leaves: boolean): void;
}

const setMark = StateEffect.define<number | null>();
const markedLine = StateField.define<DecorationSet>({
  create: () => Decoration.none,
  update(marks, transaction) {
    // The mark is about the code that ran, so the first edit removes it.
    let next = transaction.docChanged ? Decoration.none : marks;
    for (const effect of transaction.effects) {
      if (!effect.is(setMark)) continue;
      const line = effect.value;
      next =
        line === null || line < 1 || line > transaction.state.doc.lines
          ? Decoration.none
          : Decoration.set([Decoration.line({ class: 'cm-stopped' }).range(transaction.state.doc.line(line).from)]);
    }
    return next;
  },
  provide: (field) => EditorView.decorations.from(field),
});

/** The same five colours as the highlighting done at build time. */
const colours = HighlightStyle.define([
  { tag: [tags.keyword, tags.operatorKeyword, tags.operator, tags.definitionOperator], color: 'var(--code-keyword)' },
  { tag: [tags.string, tags.special(tags.string)], color: 'var(--code-string)' },
  { tag: [tags.number, tags.bool, tags.null, tags.escape], color: 'var(--code-constant)' },
  { tag: [tags.function(tags.variableName), tags.function(tags.propertyName), tags.function(tags.definition(tags.variableName))], color: 'var(--code-function)' },
  { tag: tags.comment, color: 'var(--code-comment)' },
]);

/** Sized like the highlighted block it replaces, so the page does not move. */
const theme = EditorView.theme({
  '&': { backgroundColor: 'transparent', color: 'var(--ink)', fontSize: '0.9375rem' },
  '&.cm-focused': { outline: '3px solid var(--water)', outlineOffset: '-3px' },
  '.cm-scroller': { fontFamily: 'var(--font-code)', lineHeight: '1.6', fontVariantLigatures: 'none' },
  '.cm-content': { padding: '1rem 0', caretColor: 'var(--ink)' },
  '.cm-line': { padding: '0 1.125rem 0 0' },
  '.cm-gutters': { backgroundColor: 'var(--code-bg)', color: 'var(--ink-2)', border: '0' },
  '.cm-lineNumbers .cm-gutterElement': { minWidth: '3rem', padding: '0 0.875rem 0 0' },
  '.cm-stopped': { backgroundColor: 'var(--bad-soft)' },
  '&.cm-focused .cm-matchingBracket': { backgroundColor: 'var(--land-deep)' },
  '&.cm-focused .cm-nonmatchingBracket': { backgroundColor: 'var(--bad-soft)' },
});

export function createEditor(options: EditorOptions): CodeEditor {
  // Escape hands Tab back to the browser until the next edit, or until the focus leaves. There is
  // no time limit, unlike CodeMirror's own two seconds, which not everyone can meet.
  let leaving = false;
  const setLeaving = (view: EditorView, value: boolean) => {
    if (leaving === value) return;
    leaving = value;
    view.setTabFocusMode(value);
    options.onTabLeaves(value);
  };

  const view = new EditorView({
    state: EditorState.create({
      doc: options.code,
      extensions: [
        lineNumbers(),
        history(),
        python(),
        indentUnit.of('    '),
        EditorState.tabSize.of(4),
        indentOnInput(),
        bracketMatching(),
        syntaxHighlighting(colours),
        markedLine,
        theme,
        Prec.highest(
          keymap.of([
            { key: 'Mod-Enter', run: () => (options.onRun(), true) },
            { key: 'Escape', run: (target) => (setLeaving(target, true), true) },
          ]),
        ),
        keymap.of([indentWithTab, ...defaultKeymap, ...historyKeymap]),
        EditorView.contentAttributes.of({
          'aria-label': options.label,
          'aria-describedby': options.describedBy,
          // Focusable anyway, but accessibility checkers only look at this.
          tabindex: '0',
          spellcheck: 'false',
          autocorrect: 'off',
          autocapitalize: 'off',
        }),
        EditorView.domEventHandlers({
          blur: (_event, target) => setLeaving(target, false),
        }),
        EditorView.updateListener.of((update) => {
          if (!update.docChanged) return;
          setLeaving(update.view, false);
          options.onChange(update.state.doc.toString());
        }),
      ],
    }),
  });

  return {
    dom: view.dom,
    get code() {
      return view.state.doc.toString();
    },
    set code(text) {
      view.dispatch({ changes: { from: 0, to: view.state.doc.length, insert: text } });
    },
    focus: () => view.focus(),
    markLine: (line) => view.dispatch({ effects: setMark.of(line) }),
    goToLine(line) {
      const { doc } = view.state;
      const position = doc.line(Math.min(Math.max(line, 1), doc.lines)).from;
      view.dispatch({ selection: { anchor: position }, effects: EditorView.scrollIntoView(position, { y: 'center' }) });
      view.focus();
    },
  };
}
