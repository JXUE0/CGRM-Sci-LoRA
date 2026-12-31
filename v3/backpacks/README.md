# The backpacks: a test, and data to train with

[CGRM-Lab](https://github.com/Xue-Studios/CGRM-Lab) gives a model more tools than a calculator: it checks arguments, makes sounds, builds 3D pieces, draws and reads pictures. Each tool is a *backpack*. A small model has to choose the right one, write its command and say what came out.

@@RESULT@@

## The test

128 questions written by hand, 70 in English and 58 in Spanish, in [`test.jsonl`](test.jsonl).

| Kind | Backpack | Questions |
| :--- | :--- | ---: |
| Does it follow, who is lying, is it always true | [CGRM-Logic](https://github.com/Xue-Studios/CGRM-Logic) | 24 |
| Puzzles, facts and rules, routes and orders | CGRM-Logic | 24 |
| Axioms and small programs | CGRM-Logic | 9 |
| Melodies, chords, drums and pure tones | [CGRM-Audio](https://github.com/Xue-Studios/CGRM-Audio) | 12 |
| Volume, weight and contact of 3D pieces | [CGRM-3D](https://github.com/Xue-Studios/CGRM-3D) | 13 |
| Drawings, some with a transparent background | [CGRM-Canvas](https://github.com/Xue-Studios/CGRM-Canvas) | 8 |
| Shapes and colors of an attached picture | [CGRM-Inverse](https://github.com/Xue-Studios/CGRM-Inverse) | 4 |
| Choosing with every backpack in view, or choosing none | all | 16 |
| Correcting a command that the engine refused | all | 8 |
| Saying what came out, also when the engine didn't decide | all | 10 |

The model talks as in Lab: the same instructions, the same results and up to three rounds. An engine has to accept its command and find the right answer. A right "yes" to another question doesn't count, so the command is also compared with the question: the same argument with any names, the same notes, the same volume.

Each answer was worked out by hand and again in Python, without the engine. The grader also has to refuse 142 commands with a fault, such as a missing premise or a wrong material.

### Measure a model

You need Rust, Python with NumPy, [CGRM-Lab](https://github.com/Xue-Studios/CGRM-Lab) beside this repository, and a model behind an OpenAI-compatible server:

```bash
git clone https://github.com/Xue-Studios/CGRM-Lab ../CGRM-Lab
cargo build --release --locked --manifest-path v3/backpacks/runner/Cargo.toml
python v3/backpacks/evaluate.py --url http://localhost:1337/v1 --model NAME
```

Add `--every 8` for a quick look with 16 questions, `--no-think` for a model that reasons first, and `--again` to grade saved replies. Every reply goes to `v3/backpacks/results`.

## The data

@@TRAIN@@ examples for training and @@VALID@@ for validation, half in each language.

| Backpack | Examples |
| :--- | ---: |
@@TABLE@@

- **Answers:** the engines gave all of them, and Python solved each question again without them. It tries every case in logic, turns notes into times and pitches, and uses the formula of each solid. One difference stops the script.
- **Errors:** in @@FIXED@@ examples the first command has a mistake, the engine explains it, and the model learns only the corrected one.
- **Honest answers:** "not decided" stays "not decided", and "the facts don't say so" doesn't become "no".
- **Instructions:** those of Lab at commit `a0d74bb`, with the short cards that it writes for each question. In one example of five every backpack is in view.
- **Transparency:** only `alpha` makes a drawing transparent, as in Lab and in CGRM-Canvas.

No question of the test is in the data: none has the same text or the same wording, and none shares more than half of its groups of three words with an example. `python v3/check_overlap.py` measures it. The kinds of question do repeat, in other words.

### What Lab doesn't have yet

Lab connects CGRM-Logic, CGRM-Canvas and the calculator. The cards of CGRM-Audio, CGRM-3D and CGRM-Inverse are a proposal, in [`runner/src/packs.rs`](runner/src/packs.rs), in the form that Lab uses. If Lab writes them in another way, change them there and make the data again.

## Make them again

```bash
python v3/backpacks/make_test.py
python v3/backpacks/make_train.py
```

They write the same files each time, and GitHub repeats it on each pull request.

| File | What it has |
| :--- | :--- |
| `test_questions.py`, `make_test.py` | The questions of the test with their answers, and the check of both the answers and the grader. |
| `logic_topics.py`, `other_topics.py`, `no_topics.py`, `make_train.py` | The kinds of question, those that need no backpack, and the script that joins them. |
| `solve.py` | The same questions solved in Python. |
| `grade.py`, `evaluate.py` | How a command is graded, and the test of a model. |
| `lab.py`, `test_lab.py` | The conversation of Lab, and the check that it is still Lab's. |
| `runner/` | The six engines behind Lab's own instructions, in Rust. |
