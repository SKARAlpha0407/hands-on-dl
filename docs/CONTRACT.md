# Build contract

Everyone working on this site builds against this file. If something here is impossible, say so in your
report; do not quietly do something different, because other people are building against it at the same time.

## What we are making

**Hands on DL**: a multi-page, interactive course that takes one learner from "I know a little Python" to
training, debugging and shipping neural networks in **both PyTorch and TensorFlow/Keras**. Static site, no
accounts, no tracking; progress lives in the learner's browser.

The learner is a beginner to deep learning. They want practical skill, backed by real understanding.

### The rule that matters most: nothing unverified reaches the page

- Every Python snippet shown on a page is read from a file that has been executed. Never paste runnable code into MDX.
- Every number quoted from an experiment comes from `labs/outputs/**`, produced by `tools/run_labs.py`.
- Every numeric quiz answer has a `verify` expression that a tool evaluates.
- "We ran it" and "we tried it" are claims too. Say what was run, on which system, and leave out what was not.
- Every fun fact and historical claim has a source URL that you opened and that says what you claim.
- Every formula is followed by a small worked example whose arithmetic you checked by running it.

## Versions

Python 3.11 (`.venv/bin/python`), torch 2.16.0, torchvision 0.29.2, tensorflow 2.22.1, keras 3.16.0,
numpy 2.4.6, scikit-learn 1.9.1, matplotlib 3.11.2, onnx 1.24.0, onnxruntime 1.32.0, onnxscript 0.7.2, ai-edge-litert 2.5.0. Node 26, Astro 7.5, MDX, KaTeX, vitest, Playwright.
Browser Python: Pyodide 314.0.8 from `https://cdn.jsdelivr.net/pyodide/v314.0.8/full/` (Python 3.14, numpy
2.4.6, matplotlib 3.10.8, scikit-learn 1.8.0). **PyTorch and TensorFlow do not run in Pyodide**, and the site says so plainly.

Before you write framework code, read the section of `docs/API-NOTES.md` about it. Its code and outputs are run in CI by
`tools/check_api_notes.py`. Not installed, so explained at most: `torchao`, `tf2onnx`, `tensorboard`, `torchmetrics`.

## Machine limits (8 GB RAM, 8 cores, shared by several workers)

- Any process that imports torch or tensorflow, or builds the site, or launches Chromium goes through the semaphore:
  - `python3 tools/withlock.py heavy 2 -- .venv/bin/python ...` (torch / tensorflow)
  - `python3 tools/withlock.py build 1 -- npm run build`
  - `python3 tools/withlock.py chrome 2 -- node ...`
- Iterate in smoke mode (`HODL_SMOKE=1`), then do one full run.
- Run independent light checks side by side in one command. Do not run the whole suite to check one lesson.
- Never kill a process you did not start. Never delete a file you do not own.
- **One development server runs for everybody at <http://localhost:4321>.** Use it, and do not stop it or start a second one.
  `npx astro dev status` says whether it runs, `npx astro dev logs` shows its messages, and `npx astro dev --background`
  starts it if it is gone. Search works only in a build.
- A build uses `dist/`, so only one can run at a time. For a build of your own, add `--outDir` with a folder in scratch.
- Do not `git commit`, `git push`, or create remote anything.

## Layout and ownership

One lesson id, `NN-slug` (for example `04-gradient-descent`), is used for every file that belongs to that lesson.

```
src/content/lessons/<id>.mdx          lesson text
src/content/quizzes/<id>.json         quick checks and end-of-lesson quiz
src/content/assignments/<id>.mdx      assignment brief: theory questions and coding task
src/content/facts/<id>.json           sourced fun facts
src/content/glossary/<id>.json        terms this lesson introduces
src/diagrams/<id>--<name>.svg         inline diagrams, and <id>--<name>--phone.svg for narrow screens
src/games/<slug>/                     meta.json, logic.ts, logic.test.ts, view.ts, style.css
labs/pytorch/<id>.py                  runnable lab (jupytext percent format)
labs/tensorflow/<id>.py               the same lab, same region names
labs/browser/<id>/<exercise>.py       in-browser NumPy exercises and demos
labs/outputs/<framework>/<id>.json    captured by tools/run_labs.py; never written by hand
labs/outputs/<framework>/<id>/*.png   captured figures
assignments/<id>/                     starter_*.py, solution_*.py, test_assignment.py
src/data/curriculum.json              final syllabus, the source for titles, order, parts, games and scope
public/notebooks/<framework>/<id>.ipynb   built by tools/build_notebooks.py from the labs; never edited, always committed
```

Schemas for all JSON and frontmatter are in `src/lib/schemas.ts`. Read them; the build enforces them.

The syllabus and the lesson must agree. Copy `title` and `prerequisites` exactly, also when a prerequisite is not written yet: the page
then says so. `part` holds the **id** of the part, such as `first-descent`; pages
look up its title with `partTitle()` from `src/lib/curriculum.ts`. `game` holds the game's slug. In the syllabus, a number after the
word "Prototype" comes from a scratch program: never quote it on a page. `minutes` is an estimate from a formula.

## Components available in lesson and assignment MDX (no imports needed)

| Component | Props | Notes |
|---|---|---|
| `<LabCode region="model" />` | `id?` (defaults to this lesson), `only?` = `pytorch` or `tensorflow` | Shows the region from both labs in PyTorch/TensorFlow tabs. Tab choice is remembered site-wide. |
| `<LabOutput region="train" />` | same as above | Real captured stdout and figures for the region, with library version. Follows the chosen tab. |
| `<PyRunner exercise="loss" />` | `id?` | Editable NumPy code that runs in the browser. Has Run, Reset, Hint, Solution, and Check when the file has tests. |
| `<QuickCheck id="q-slope" />` | | One question from this lesson's quiz `checks`. |
| `<Game slug="downhill" />` | | The lesson's mini game, embedded. |
| `<Fact id="xor" />` | | One fun fact with its source. |
| `<Term id="gradient">gradient</Term>` | | Glossary popover plus link. Use at first mention only. |
| `<Figure name="chain-rule" alt="..." caption="..." />` | `id?` | Inlines `src/diagrams/<id>--<name>.svg`, and its `--phone.svg` where that one would not fit. |
| `<Callout type="tip" title="...">` | `tip`, `pitfall`, `math`, `history`, `debug` | At most one every few paragraphs. |
| `<KeyIdea>` | | The one sentence to remember. One or two per lesson. |
| `<Steps>` | wraps an ordered list | |
| `<Details summary="...">` | | Optional depth, such as a derivation or a worked answer. |

The lesson page itself adds the header, objectives, table of contents, notebook downloads, end-of-lesson quiz,
assignment link, glossary list, sources, mark-as-done and previous/next. Do not repeat those in MDX.
MDX starts at `##`. No heading may get an id that the page or a component uses, such as "Objectives" or "Key idea". Internal links are root-relative (`/lessons/04-gradient-descent/`), with trailing slash;
a rehype plugin adds the base path. Math is `$inline$` and `$$block$$` (parsed by Satteri, rendered by KaTeX in strict mode). In MDX text, write `&lt;` for `<` and `\{` for `{`.
Fenced blocks are allowed only for non-Python text: shell commands, shapes, pseudocode (` ```text `).

## Component and module files (exact paths, so people can import each other's work)

```
src/components/mdx.ts                 exports `components`, the map passed to <Content components={...} />
src/components/{Callout,KeyIdea,Steps,Details,Term,Figure,Fact}.astro
src/components/code/{LabCode,LabOutput,PyRunner}.astro    + src/lib/pyodide/{runner.ts,worker.ts}
src/lib/labs.ts                       getRegion(framework,id,region), getOutput(framework,id), listLabs()
src/lib/exercise.ts                   parseExercise(source): {title,prompt,hint,starter,solution,tests}
src/lib/curriculum.ts                 PARTS, partTitle(id), byPart(lessons); only for code that runs at build time
src/components/Finish.astro           "Mark as done" for a lesson or an assignment, with src/layouts/finish.ts
src/components/StarterFiles.astro     starter files and test commands, which the assignment page puts in front of "## Go further"
src/components/quiz/badge-signs.ts    one line symbol for each badge of src/lib/progress.ts
src/components/quiz/{Quiz,QuickCheck}.astro               + src/lib/quiz/*.ts (pure grading logic, unit tested)
src/lib/progress.ts                   localStorage store (below)
src/components/game/Game.astro        + src/lib/game.ts (GameApi type and harness)
src/lib/nn/                           tiny MLP engine with backprop, used by games and the playground
src/layouts/{Base,Lesson}.astro
src/pages/                            /, /lessons/, /lessons/<id>/, /assignments/, /assignments/<id>/, /games/, /games/<slug>/,
                                      /playground/, /glossary/, /search/, /progress/, /review/, /setup/, /roadmap/, 404
                                      A planned lesson that is not written has a page at its address that says so.
src/styles/{tokens,base,prose}.css
```

`src/lib/progress.ts` exports: `getState()`, `subscribe(fn)`, `completeLesson(id)`, `uncompleteLesson(id)`,
`recordQuiz(id, {score, total, missed: string[]})`, `recordGame(slug, {score, stars})`, `recordExercise(id, exercise)`,
`completeAssignment(id)`, `uncompleteAssignment(id)`, `recordCheck`, `recordReview`, `exportState()`, `importState(json)`, `reset()`,
`savedCodeCount()`, plus derived `xp(state)`, `badges(state)`, `streak(state, today)`. Dates are local calendar dates, never
`toISOString()`. It must survive corrupt JSON, blocked storage, and a schema version bump.

Storage keys: `hodl:v1` progress, `hodl:v1:backup` a copy of data it could not read, `hodl:code:<lesson>/<exercise>` edited code,
`hodl:framework` the chosen tab, `hodl:theme` the theme, and `hodl:quiz:*` in sessionStorage. `reset()` removes everything but the
theme. A new key that holds a trace of study must be added to `reset()`. The same page can be open in two tabs: write only what was
changed in this one, and listen to the `storage` event, or an old tab undoes newer work.

What pages rely on, so do not break it: `/lessons/` links every lesson inside `<main>`; an entry of the glossary has the term's id as
its element id; the review page reads its questions out of `/lessons/<id>/`, so that address and the Quiz and QuickCheck markup stay.

### Address of the site

`SITE_URL` is the origin (`https://name.github.io`), `BASE_PATH` the folder (`/hands-on-dl`), `PUBLIC_GITHUB_REPO` is `owner/name` and
turns on the links to the source and to Colab. CI works out all three. Colab opens `blob/main/public/notebooks/...`, so notebooks have
to be on `main`. In code, always go through `url()` from `src/lib/url.ts`. If anybody adds a Content Security Policy, it has to allow
`https://cdn.jsdelivr.net` for scripts and connections, `'wasm-unsafe-eval'`, `blob:` images, and inline scripts and styles.

## Lab file format

```python
# %% [markdown]
# # Title
# One short paragraph.

# %%
import os

SMOKE = os.environ.get("HODL_SMOKE") == "1"

# %%
# region data
...
# endregion
```

- Regions are top-level, do not nest or overlap, and have the **same names in both frameworks**.
- `print()` what a learner should see. Call `plt.show()` for figures; the runner captures them per region.
- Seeded. Runs on CPU. Full run at most 90 s; quick (smoke) run at most 20 s. A lab in which every
  training run backs a check may leave the quick mode out; CI then does the full run, under the full limit. Uses the idiomatic, current API of each framework.
- Ends with a `# region checks` region of `assert`s that prove the lab taught something true (for example that the loss
  fell, or that accuracy beat a stated baseline). Asserts that need full training are skipped in smoke mode, explicitly.
- Data: synthetic, or the sets bundled inside scikit-learn (`load_digits`, `load_iris`, `load_wine`, ...). **Labs, exercises
  and assignments never download anything**: no `fetch_*`, no `torchvision.datasets`, no `keras.datasets`, no pretrained
  weights. For transfer learning, pretrain a small network in the lab and transfer that. The text may explain how pretrained
  weights are loaded in real projects, and must say that the course has not run that step.
- Comments explain why, not what. Lines are at most 88 characters. Passes `ruff check` and `ruff format --check`.
- Labs cannot import each other or a shared module. What both need, such as the text generator of lesson 18, is copied into both.
- Numbers differ between frameworks and computers. Assert on a wide margin over a stated baseline, never on a value close to the
  one you saw, and read the lesson's `seedAdvice` in the syllabus first. Nobody has timed a whole lab yet: watch 13, 16, 17 and 18,
  above all in Keras. For 02 and 07, the range test in 12 and the server in 21 there is no prototype either.

### Captured output

`tools/run_labs.py <id>` runs both labs and writes `labs/outputs/<framework>/<id>.json` and the figures. `src/lib/labs.ts` reads them.

```text
{ id, framework, source, source_sha256, smoke, python, seconds, versions: { torch: "2.16.0", ... },
  regions: { <region>: { stdout, seconds, figures: [{ file, alt, sha256, text_px }] } }, output_sha256 }
```

- **Alt text** comes from the figure: its titles, axis labels and legend. Say the finding with
  `fig.set_label("The loss falls from 2.3 to 0.1")`; that sentence comes first. A figure without any words is an error.
- **Figures are read on phones.** The page never shows the smallest text of a figure under 14 px, and lets the figure scroll sideways when
  it gets too wide for that. So draw small with large text: about 4.3 by 3.6 inches at 14 points fits a phone whole. The runner measures
  the text and keeps it as `text_px`.
- **Outdated output is an error.** When the code changes after a run, `run_labs.py --check-fresh`, `npm run validate` and the build all
  refuse the old output. The development server shows the reason in its place.
- Give `--strict` to see what CI fails on: deprecation warnings, a missing `checks` region, regions that differ, too slow.
- After a full run, build the notebooks: `tools/build_notebooks.py <id>`. CI fails when they are missing or old.

## Browser exercise format (`labs/browser/<id>/<exercise>.py`)

```python
"""
title: Mean squared error
prompt: Finish `mse` so it returns the average squared difference.
hint: Subtract first, then square, then take the mean.
"""

# --- starter ---
import numpy as np


def mse(pred, target):
    return 0.0  # your code here


# --- solution ---
...


# --- tests ---
def test_perfect_prediction_is_zero():
    "A perfect prediction has zero loss"
    ...
```

Demos leave out `solution` and `tests`. For exercises, the tool proves that the solution passes every test and that the
starter runs without crashing but fails at least one. NumPy only (and matplotlib when a picture helps). Runs in under 3 s.

The site, `npm run validate` and `tools/check_browser_exercises.py` read these files by the same rules, and a test compares them. Only
the last one runs the code, so it alone finds a wrong solution, a slow exercise or a forbidden import. Read its notes: a starter should
fail with an `assert` that says what is missing, not with a `TypeError`.

NumPy in Pyodide prints no RuntimeWarning for `log(0)` or overflow, so never promise a warning there. The checker runs
Matplotlib 3.11 but the browser has 3.10.8: use only long-standing plotting calls.

## Quizzes

- Only `` `code` `` and `$math$` are markup in prompts, options and explanations. `**bold**` shows as asterisks. Write `\$` for a dollar.
- Options are shuffled, so never write "all of the above", "both A and B" or "the first option".
- The correct option must not stand out by length or tone. Wrong options are mistakes real beginners make, and each `why` says
  what that mistake is.
- Question ids are unique within a lesson across `checks` and `questions`, and are never renamed later.
- Avoid numeric answers that depend on a thousands separator.
- A numeric answer in per cent has `"unit": "%"`. Without it, a reader who types `75%` has typed 0.75, and is marked wrong.
- `verify` is the calculation, such as `3 - 0.1 * 2 * 3`. Only repeating the answer, such as `2.4`, is an error.

## Diagrams

SVG with a `viewBox` about 720 wide, labels of at least 16 units, colours only through `var(--token)`, no scripts and no
`foreignObject`. Label things in place instead of using a legend. A diagram must still make sense in greyscale.

A phone would show half of such a diagram at a time. So draw `<name>--phone.svg` as well: about 340 wide, the same content, with panels
one below the other. Do not write "on the left" in the alt text or the caption, because it is true for one version only. A diagram whose
halves make sense alone may scroll instead: put `data-phone="scroll"` in its `<svg>` tag.

## Assignments

Each brief has 3 to 5 theory questions with worked answers inside `<Details summary="Show answer">`, then one coding task with
clear acceptance criteria, then two stretch ideas under the heading `## Go further`. Code lives in `assignments/<id>/` as `starter_pytorch.py`,
`starter_tensorflow.py`, `solution_pytorch.py`, `solution_tensorflow.py` and `test_assignment.py`, which receives the
module through the `impl` fixture. Learners run `pytest assignments/<id> --framework pytorch`; CI adds `--solution`.
Starters must import cleanly and fail with a helpful message: `raise NotImplementedError("what to do")`. Each test run takes at most
30 s. Where the syllabus only says "stated" for a pass mark, measure your solution in both frameworks with several seeds, then set it.

The assignment page adds the starter downloads and the test commands in front of `## Go further`, and "mark as done" at the end. Do not
repeat those in the brief; link to `#starter-files`. Every rule in the docstring of a starter needs a test that fails when it is broken.

## Games

`meta.json` follows `gameMetaSchema`. `logic.ts` is pure and has no DOM. `view.ts` exports
`mount(root: HTMLElement, api: GameApi): () => void` and returns a cleanup function that removes every listener, timer and
animation frame. `GameApi` = `{ complete({score, maxScore, stars}), announce(text), rng: () => number, reducedMotion: boolean,
color(token: string): string, onThemeChange(fn): () => void, best: {score, stars} | null, loop(step, { realtime? }),
paused: boolean, onPauseChange(fn) }`. Animate only with `api.loop`, never with `requestAnimationFrame` or `setInterval`
directly, or the game will not pause. Read `src/lib/game.ts`, `src/components/game/canvas.ts` and `src/games/downhill` first.

The harness loads `style.css` only on pages that show the game. It turns an error into a message with "Try again" when the error comes
from `mount`, `api.loop`, an api callback, or a click, input, change, submit, keyboard or pointer event. An error in your own promise,
timer or observer only reaches the console, so catch those. Tests find forgotten listeners, observers, intervals and frames, but not a
forgotten `setTimeout`: clear it in the cleanup function. `?seed=7` in the address repeats a game.

- A game teaches the lesson's idea through its mechanics. If you can win without using the idea, redesign it.
- The game in the syllabus is a requirement, not a tested design. Prove its promise in `logic.test.ts`, for example that no plan without
  momentum wins the first round of Ravine Race.
- Playable by mouse, touch and keyboard. Works at 360 px wide. Text at least 14 px. Pauses when hidden or off-screen.
- After each round, say what happened and why, in terms of the concept.
- CSS is scoped under `.game-<slug>`; use tokens for every colour. No emoji, no external assets, no sound by default.
- The maths is real (use `src/lib/nn` or write and test it), never faked.

## Look

The identity is a **topographic map**: training is walking downhill on a loss surface. White paper, woodland-green fields,
brown contour lines, water blue for links, trail-blaze red for the one main action. Tokens are in `src/styles/tokens.css`; use
them and nothing else. Headings use National Park, body text Atkinson Hyperlegible Next, code JetBrains Mono. Both themes must
read well. Body 17 px, nothing under 14 px. No gradients on text, no glassmorphism, no emoji as icons, no uppercase tracked
labels, no accent bars on cards. Honour `prefers-reduced-motion`. Targets at least 44 px, visible focus, WCAG 2.2 AA.

## Voice

Talk to one person, plainly. Short sentences, concrete nouns, everyday comparisons that are accurate. Define a term before using
it. Say what a thing is for before how it works. Never write "simply", "just", "obviously", "easy", or hype. Say when something is a
simplification. Do not copy sentences, exercises or figures from books, courses or docs: write your own and cite what you used.

## Checks

| You wrote | Run |
|---|---|
| Anything in a lesson | `npm run validate -- <id>`: files, ids, quiz rules, diagrams, games, links, outdated output |
| A lab | `.venv/bin/python tools/run_labs.py <id> --smoke --strict --show`, then without `--smoke`, then `tools/build_notebooks.py <id>` |
| A browser exercise | `.venv/bin/python tools/check_browser_exercises.py <id>` |
| A quiz | `.venv/bin/python tools/verify_quiz_numbers.py <id> --strict` |
| An assignment | `.venv/bin/pytest assignments/<id> --framework pytorch --solution`, then `--check-starters`, then both for `tensorflow` |
| A game | `npx vitest run src/games/<slug>`, then look at `/games/<slug>/` |
| A page or a style | `python3 tools/withlock.py chrome 2 -- node tools/shot.mjs /lessons/<id>/ --width 375 --theme dark --full` |

A lesson of the syllabus that is not written yet, a link to it, and a diagram without its phone version are **warnings**. With
`--complete` or `HODL_COMPLETE=1` they are errors: set that in `ci.yml` when the last lesson is in. The ids of fun facts and glossary terms
differ across all lessons. The Python tools exit with 1 when they find nothing to check, also when one part of the labs is empty.
The browser tests skip what the build does not have, and in CI a skipped test is a failure.
