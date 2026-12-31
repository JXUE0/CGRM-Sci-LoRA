# The backpacks: a test, and data to train with

[CGRM-Lab](https://github.com/Xue-Studios/CGRM-Lab) gives a model more tools than a calculator: it checks arguments, makes sounds, builds 3D pieces, draws and reads pictures. Each tool is a *backpack*. A small model has to choose the right one, write its command and say what came out.

@@RESULT@@

## The test

134 questions written by hand, 73 in English and 61 in Spanish, in [`test.jsonl`](test.jsonl).

| Kind | Backpack | Questions |
| :--- | :--- | ---: |
| Does it follow, who is lying, is it always true | [CGRM-Logic](https://github.com/Xue-Studios/CGRM-Logic) | 24 |
| Puzzles, facts and rules, routes and orders | CGRM-Logic | 24 |
| Axioms and small programs | CGRM-Logic | 9 |
| Melodies, chords, drums and pure tones | [CGRM-Audio](https://github.com/Xue-Studios/CGRM-Audio) | 12 |
| Volume, weight and contact of 3D pieces | [CGRM-3D](https://github.com/Xue-Studios/CGRM-3D) | 13 |
| Drawings, some with a transparent background | [CGRM-Canvas](https://github.com/Xue-Studios/CGRM-Canvas) | 8 |
| Plots of a function and of data | CGRM-Canvas | 4 |
| Shapes and colors of an attached picture | [CGRM-Inverse](https://github.com/Xue-Studios/CGRM-Inverse) | 6 |
| Choosing with every backpack in view, or choosing none | all | 16 |
| Correcting a command that the engine refused | all | 8 |
| Saying what came out, also when the engine didn't decide | all | 10 |

The turn is Lab's own: the runner compiles its code and only changes how long it waits for a slow model, so the model gets the same instructions, corrections and reminders, in up to three rounds. If Lab doesn't offer the backpack that a question needs, the test adds it. An engine has to accept its command and find the right answer. A right "yes" to another question doesn't count, so the command is also compared with the question: the same argument with any names, the same notes, the same volume.

Each answer was worked out by hand and again in Python, without the engine. The grader also has to refuse 148 commands with a fault, such as a missing premise or a wrong material.

### Measure a model

You need Rust, Python with NumPy, [CGRM-Lab](https://github.com/Xue-Studios/CGRM-Lab) beside this repository, and a model behind an OpenAI-compatible server:

```bash
git clone https://github.com/Xue-Studios/CGRM-Lab ../CGRM-Lab
git -C ../CGRM-Lab fetch -q origin e66c62c5eae113c7a5ae56bd6be138745e6393ca && git -C ../CGRM-Lab checkout -q FETCH_HEAD
cargo build --release --locked --manifest-path v3/backpacks/runner/Cargo.toml
python v3/backpacks/evaluate.py --url http://localhost:1337/v1 --model NAME
```

Add `--every 8` for a quick look with 17 questions, and `--again` to grade saved replies. Turn off the reasoning of a model in its server. Every reply goes to `v3/backpacks/results`.

## The data

@@TRAIN@@ examples for training and @@VALID@@ for validation, half in each language.

| Backpack | Examples |
| :--- | ---: |
@@TABLE@@

- **Answers:** the engines gave all of them, and Python solved each question again without them. It tries every case in logic, turns notes into times and pitches, and uses the formula of each solid. One difference stops the script.
- **Errors:** in @@FIXED@@ examples the first command has a mistake, the engine explains it, and the model learns only the corrected one.
- **Honest answers:** "not decided" stays "not decided", and "the facts don't say so" doesn't become "no".
- **The turn:** Lab holds it, at commit `e66c62c`, so every message is one that Lab sends. It also asks if something is missing when nothing is, and the model learns to say no. In one example of five every backpack is in view.
- **Transparency:** only `alpha` makes a drawing transparent, as in Lab and in CGRM-Canvas.

No question of the test is in the data: none has the same text or the same wording, and none shares more than half of its groups of three words with an example. `python v3/check_overlap.py` measures it. The kinds of question do repeat, in other words.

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
| `lab.py`, `test_lab.py` | The way to the runner, and a check with a model that is always right. |
| `runner/` | Lab's own code with the six engines, in Rust. It holds a turn with a model or with a script. |
