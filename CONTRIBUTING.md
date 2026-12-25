# Contributing

Thank you for helping. A typo, a clearer sentence and a whole new lesson are all welcome. For anything larger than a
small fix, open an issue first, so that we agree on the idea before you put in the work.

[docs/CONTRACT.md](docs/CONTRACT.md) is the full set of rules: file formats, components, voice and look.
[docs/API-NOTES.md](docs/API-NOTES.md) lists what is true in the framework versions we use. This page is the short way in.

## Set up

You need Node.js 22.23 or newer, Python 3.11, and macOS or Linux. On Windows, use WSL: some tools need it.

```bash
npm ci
python3.11 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
npx playwright install chromium   # only for the browser tests
```

## Change a lesson

One id, such as `04-gradient-descent`, names every file of a lesson. While you write, this tells you in about a second
what is missing or wrong, with the file and the line:

```bash
npm run validate -- 04-gradient-descent
```

A lesson that is planned but not written yet is only a warning. `npm run validate -- --complete` treats it as an error, and CI will too once the course is whole.

If you change the code of a lab, run it again. That updates the output that the page shows, and the notebook:

```bash
.venv/bin/python tools/run_labs.py 04-gradient-descent --smoke --show   # quick look, writes nothing
.venv/bin/python tools/run_labs.py 04-gradient-descent                  # full run, writes labs/outputs
.venv/bin/python tools/build_notebooks.py 04-gradient-descent
```

Never edit `labs/outputs/` or `public/notebooks/` by hand. The checks compare them with the code.

Labs, exercises and assignments never download anything: no `fetch_*`, no `torchvision.datasets` or `keras.datasets`, no
pretrained weights. Make the data in the code, or use a set that comes with scikit-learn. CI runs the labs without a way to
the internet.

## Add a lesson

1. Add it to `src/data/curriculum.json`. The lesson uses the title and the game that stand there.
2. Write both labs, with the same region names, and end them with a `checks` region that proves what the lesson claims.
3. Write the text, quiz, facts and glossary in `src/content/`, and the diagrams in `src/diagrams/`.
4. Add browser exercises, the assignment and, if the idea lends itself to it, a mini game.
5. Run the checks below. `npm run validate` knows about every one of these files and says which is missing.

## Checks

CI runs all of this on every pull request, and one job called `all-green` sums it up. To run a part of it yourself:

| What | Command |
|---|---|
| Types | `npm run check` |
| Unit tests | `npm test` |
| Lessons, quizzes, diagrams, links between pages | `npm run validate` |
| Build | `BASE_PATH=/hands-on-dl npm run build` |
| Links, anchors and ids in the build | `npm run linkcheck` |
| Browser tests against the build | `npm run test:e2e` |
| Python style | `.venv/bin/ruff check . && .venv/bin/ruff format --check .` |
| Tests of the Python tools | `.venv/bin/pytest` |
| Labs, quickly | `.venv/bin/python tools/run_labs.py --smoke --strict` |
| Is the output on the pages up to date? | `.venv/bin/python tools/run_labs.py --check-fresh` |
| Are the notebooks up to date? | `.venv/bin/python tools/build_notebooks.py --check` |
| Browser exercises | `.venv/bin/python tools/check_browser_exercises.py` |
| Numbers in the quizzes | `.venv/bin/python tools/verify_quiz_numbers.py --strict` |
| Assignments | `.venv/bin/pytest assignments --framework pytorch --solution`, then the same with `tensorflow` |
| Starter files | `.venv/bin/pytest assignments --framework pytorch --check-starters`, then the same with `tensorflow` |
| Outputs in `docs/API-NOTES.md` | `.venv/bin/python tools/check_api_notes.py pytorch`, then `tensorflow` and `both` |

Build with a base path before you run the browser tests. The published site lives in a folder, and a link that forgets
the folder only breaks there. Tests tagged `@network` download Python for the browser; leave them out with
`npm run test:e2e -- --grep-invert @network`.

Some tests skip themselves when something is missing on your computer, such as NumPy or a page that is not written yet. In CI
a skipped test counts as a failure, because it proves nothing.

On a computer with 8 GB of memory, put `python3 tools/withlock.py heavy 2 --` in front of anything that loads PyTorch or
TensorFlow, so that no more than two such programs run at a time. The labs take care of that by themselves.

## Write like this

Talk to one person, plainly. Define a word before you use it. Say what a thing is for before how it works. Leave out words
that tell the reader how hard something should feel. Write your own sentences and examples, and name your sources.

## Update PyTorch or TensorFlow

New versions print different numbers, and the pages quote those numbers. So a pull request that changes a version in
`requirements.txt` also needs a full run of the labs (`.venv/bin/python tools/run_labs.py`), fresh notebooks, and another look at
`docs/API-NOTES.md`. The *Full labs* workflow trains every lab to the end once a week, which is how we notice a result that
drifts. CI runs the code in the API notes on every pull request, and says which line is no longer true.

## License of what you add

By contributing you agree that your code is published under the MIT License, and your text and diagrams under CC BY 4.0, as
described in [LICENSE](LICENSE).
