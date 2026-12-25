# How to write a lesson

`docs/CONTRACT.md` holds the rules. This file holds the way of working that produced `04-gradient-descent`, the lesson to copy for
quality. Open its files next to yours. `ID` below stands for your lesson id.

## The order that works

Labs, then exercises and assignment, then diagrams, then text. The text quotes real results, so writing it first means writing it twice.

1. **Read** your entry in `src/data/curriculum.json`, above all `seedAdvice`, `keyConcepts` and `glossaryTerms`, and those of the lessons
   before and after. Then read the sections of `docs/API-NOTES.md` that you need.
2. **Prototype in NumPy** in your scratch folder. Look for numbers that tell the story: one tiny example that a reader can do by hand, and
   one data set where the idea visibly matters. Lesson 04 uses two walks (12 and 24 minutes) all the way through: in the sum by hand, the
   lab, a diagram, an exercise and the formula for the limit. One example used five times teaches more than five examples.
3. **Write the PyTorch lab**, then make the TensorFlow one from it, line by line.
   ```bash
   .venv/bin/ruff format labs && .venv/bin/ruff check labs
   .venv/bin/python tools/run_labs.py ID --smoke --strict --show
   .venv/bin/python tools/run_labs.py ID --strict --show
   ```
   Open every PNG in `labs/outputs/` and look at it.
4. **Write the browser exercises**.
   ```bash
   .venv/bin/python tools/check_browser_exercises.py ID
   ```
5. **Write the assignment**: solution first, then tests, then cut the solution down to the starter.
   ```bash
   for f in pytorch tensorflow; do
     python3 tools/withlock.py heavy 2 -- .venv/bin/pytest assignments/ID --framework $f --solution -q
     python3 tools/withlock.py heavy 2 -- .venv/bin/pytest assignments/ID --framework $f --check-starters -q
   done
   ```
   Run it once without both options, and read what a learner will see.
6. **Draw the diagrams**, write glossary, facts and quiz, then the lesson and the brief.
   ```bash
   npm run validate -- ID
   .venv/bin/python tools/verify_quiz_numbers.py ID --strict
   .venv/bin/python tools/build_notebooks.py ID
   ```
7. **Look at the page**, at 1280 and 375 px, light and dark, and with the TensorFlow tab open.
   ```bash
   shot() { python3 tools/withlock.py chrome 2 -- node tools/shot.mjs /lessons/ID/ "$@"; }
   shot --width 375 --theme dark --full --out SCRATCH/phone.png
   shot --only 'figure >> nth=0' --out SCRATCH/figure.png
   shot --click '[role=tab].tensorflow >> nth=0' --wait 500 --full --out SCRATCH/tf.png
   first='py-runner >> nth=0'
   shot --click "$first >> [data-check]" --wait 15000 --only "$first" --out SCRATCH/exercise.png
   ```
   A full page is about 30,000 px high. Cut it into pieces of 2,000 px, or you will see nothing.
8. After **any** later change to a lab: full run, notebooks, validate, and read every number in your text again.

## Labs

- **Make data and random orders with one `np.random.default_rng(seed)`**, in the same order in both labs, and convert afterwards. Both tabs
  then show the same numbers, and the text can quote one value. Compare the two outputs. Only names and last digits should differ:
  ```bash
  show() { .venv/bin/python -c "
  import json, sys
  for name, region in json.load(open(sys.argv[1]))['regions'].items():
      print(name, region['stdout'], sep='\n')" "labs/outputs/$1/ID.json"; }
  diff <(show pytorch) <(show tensorflow)
  ```
  Once random weights come from the framework, this no longer holds. Then quote ranges, or say "about".
- **Keep drawing code out of the regions.** Put `draw_map(...)` and friends in a cell between regions. The page then shows one line, with
  the comment `# defined in the full file`, and the reader sees the idea and not fifteen lines of axis labels.
- Every region that a later region depends on has to be on the page, or its functions come out of nowhere.
- Print a header above a table of numbers. Keep a `print` under 88 characters, or `ruff format` breaks it over three lines.
- Draw charts for a phone: `figsize` about (4.3, 3.6), 14 points everywhere, titles broken over two lines, and the name of a line at its end or
  in a free corner. The runner stores the size of the smallest text, and the page scrolls a chart that would fall under 14 px.
- If the text quotes a fact about the data ("values up to 301"), let the lab print that too.
- Chart colours that work together on white: `#0b5f8f` blue, `#bd3216` red, `#23702f` green, always with the name written next to the line.
  Red and green are close for colour-blind readers, so the name is not optional. A title states the finding, not the topic.
- `fig.set_label("...")` is the first sentence of the alt text. Write what the picture shows.
- A lab that takes a few seconds needs no `SMOKE` switch.
- In `checks`, assert what the lesson claims: loss falls below the limit **and** grows above it.

## Exercises

- Each test message says what is wrong **and** what to do: "The weight went down, which is uphill here. Subtract the slope."
- Think of the wrong answers beginners write, and give the likeliest one its own message. In `descent-loop`, that is a slope worked out once
  before the loop.
- Give the starter a line that prints something, so that Run is worth pressing before the code is right.
- If a prompt suggests values ("try 0.24 and 0.25"), run each one. Ours first told readers that 0.24 works, and with that data it exploded.

## Assignment

- **Test your tests.** Copy the folder to scratch, break the solution in ten or more ways that learners will, and see that each one fails.
  We tried fifteen. Two passed: dividing by the wrong number of rows, and returning broken weights. Both needed a new test. A reviewer
  found three more, all in the rules for the status. So go through the docstring of the starter, break each sentence of it once, and see
  a test fail. A test that replays the rules on what the learner's code returned catches most of them, whatever the random order was.
- One of our tests could never fail, because its pattern deleted the whole file before searching it. Only a broken solution showed it.
- Measure a pass mark over seeds that are far apart (0, 1000, 2000). With `seed + epoch` inside, the seeds 0, 1 and 2 share nearly all
  their shuffles, so their results look far steadier than they are.
- Include one test with a sum in its comment that can be done by hand. It is the one a stuck learner reads.
- Do your own stretch ideas. One of ours did not show what it promised.

## Diagrams

- **Work out the points, do not place them by eye.** A short script in scratch that runs the real sums and writes the SVG gives a picture
  that is true and quick to correct.
- Labels on top of lines need a small plate: `<rect fill="var(--bg)">` behind the text.
- Fill bands for a map, from high to low: `--surface`, `--surface-2`, `--land`, `--land-deep`. Path in `--blaze`, goal in `--water`.
- The site's text is narrower than the fallback font, so judge label widths on the page.
- Let the script write both versions, 720 wide and 340 wide for `--phone.svg`, from the same sums. Panels that sit side by side in the
  first go one below the other in the second. The labels stay at 16 units, so there is room for fewer words.

## Text

- Open with something that goes wrong, with its real numbers, and return to it at the end.
- The rhythm: a question or problem, two or three short paragraphs, then a picture, code with its output, or something to do. Few stretches
  run past 200 words without one of those. After each output, say how to read it. Lesson 04 has about 2,500 words, 5 diagrams, 6 code
  regions with output, 4 exercises, 5 quick checks, 4 facts and 2 key ideas.
- A formula comes after the idea in words, and is followed by its sum with small numbers. Run that sum.
- Say what is made up, what is simplified, and what you leave open. Name the lesson that closes it.
- Run every claim about a number, also the ones in passing: "explains all of it", "larger than any number", "surely too small". A reviewer
  recomputed ours, and four were wrong. What prints `inf` first may be a sum on the way and not the result. A learning rate is large or
  small only compared with the limit of its data.
- Follow a `<Term>` with a word, not with a full stop or comma. The mark can wrap onto the next line alone.
- `<Term>` works only for ids that some glossary file already has. Define the `glossaryTerms` of your own lesson and no others.
- Tables with sums in the cells break badly on a phone. Do one sum in the text, and keep results in the table.

**Prerequisites.** List every prerequisite of the syllabus. The page links to those that are written, and says which others are still being
written. A link in your text to an unwritten lesson leads to a page that says the same.

## Quiz

- Spread the questions over all objectives. Lesson 04 has 5 checks and 13 questions. Of the 18, 9 are single, 6 numeric, 2 multi and 1 order.
- Write wrong options from real mistakes: the wrong sign, the forgotten rate, the slope that was not measured again. If you cannot say in
  `why` which mistake it is, replace the option.
- A `why` has to hold in general, not only for the lesson's example. "A rate that is too large does not flatten the ground" is false for a
  network with ReLU.
- Check the length of the options. The right one tends to grow while you make it precise.
- A `single` question about a number can have a `verify` as well: `"(1 - 0.3 * 5) * -10 == 5"`.

## Facts and sources

- Open the source and find the sentence before you write the fact. A summary in search results is not a source.
- WebFetch cannot read most PDFs, but it saves the file and prints its path. Open that with the Read tool.
- Say only what the source says. "The follow-up paper does not seem to exist" is what the author wrote. "Cauchy never finished it" is not.

## Traps in the tools

- In a full-page screenshot, the first code editor can show squashed line numbers. That is the screenshot. Check with `--scroll 'py-runner'`.
- `run_labs.py --smoke` does not write output. Only a full run does.
- The development server shows an outdated lab as a note on the page. `npm run validate` says so in words.
