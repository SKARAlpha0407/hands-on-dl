# Hands on DL

An interactive course that takes you from "I know a little Python" to training, debugging and shipping neural
networks, in **PyTorch and TensorFlow/Keras side by side**.

Every lesson has the theory in plain language, code in both frameworks with the output it really printed, small
exercises that run in your browser, a quiz, sourced fun facts, and an assignment. Many have a mini game that you can
only win by using the idea. Your progress stays in your own browser: there is no account and no tracking.

## Start learning

You need [Node.js](https://nodejs.org/) 22.23 or newer to run the site on your computer.

```bash
npm ci
npm run dev
```

Open <http://localhost:4321>. Search only works in the finished site: run `npm run build`, then `npm run preview`.

The exercises on the pages need nothing else, because they run NumPy inside the browser. PyTorch and TensorFlow do not run
in a browser. For the labs and assignments, install them with **Python 3.11**:

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

On Linux without an NVIDIA graphics card, use this command instead. It picks the PyTorch build without graphics card
support, which saves more than 2 GB of download:

```bash
.venv/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

Everything runs on an ordinary laptop without a graphics card. After the installation you can work offline: no lab, exercise
or assignment downloads data or pretrained weights.

### Do an assignment

Each assignment page explains the task. The code to fill in is in `assignments/<lesson>/starter_pytorch.py` and
`starter_tensorflow.py`. Pick one, then let the tests tell you how far you are:

```bash
.venv/bin/pytest assignments/04-gradient-descent --framework pytorch
```

### Run a lab yourself

```bash
.venv/bin/python labs/pytorch/04-gradient-descent.py
```

The lesson pages also offer every lab as a notebook. Change something, run it again, and see whether you guessed right.

## Put your copy online

The repository comes with GitHub Actions that test everything and publish the site to GitHub Pages.

1. Push the project to a repository on GitHub, with `main` as its main branch.
2. In the repository, open **Settings, Pages** and set the source to **GitHub Actions**.
3. Push to `main`, or run the CI workflow again. When every check has passed, the *Deploy* workflow publishes the
   same build that was tested, at `https://<your name>.github.io/<repository>/`.
4. Recommended: under **Settings, Branches**, require the check called `all-green` before anything is merged.

For a domain of your own, set the repository variable `SITE_URL` (and `BASE_PATH`, if the site is in a folder).

To build for a folder by hand:

```bash
SITE_URL=https://name.github.io BASE_PATH=/hands-on-dl npm run build
```

## What is where

| Folder | What it holds |
|---|---|
| `src/content/` | Lessons, quizzes, facts, glossary and assignment briefs |
| `src/diagrams/`, `src/games/` | The drawings and the mini games |
| `src/components/`, `src/lib/`, `src/pages/` | The site: [Astro](https://astro.build/), TypeScript, no framework in the browser |
| `labs/pytorch/`, `labs/tensorflow/` | The same lab in both frameworks, and `labs/outputs/` with what each one printed |
| `labs/browser/` | Exercises that run in the browser with [Pyodide](https://pyodide.org/) |
| `assignments/` | Starter files, solutions and tests |
| `tools/` | Runs the labs, builds the notebooks, checks the content and the links |
| `tests/` | Unit tests, tool tests and browser tests |

## Can I trust what it says?

These rules are checked by the tools, not left to good intentions:

- Code on a page is read from a file that has been run. It is never pasted in.
- Output on a page was captured from that same code. If the code changes, the build fails until it is run again.
- Every numeric quiz answer is computed again by a script, from a calculation and not from the answer itself.
- Every browser exercise is proven solvable, and every assignment is solved in both frameworks.
- Every fun fact names its source.

Found a mistake anyway? Please open an issue. [CONTRIBUTING.md](CONTRIBUTING.md) explains how to fix it yourself.

## License

The code is under the [MIT License](LICENSE). The lesson text and diagrams are under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): share and adapt them, and say where they came from.
