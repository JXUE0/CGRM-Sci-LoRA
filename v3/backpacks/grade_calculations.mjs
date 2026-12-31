/**
 * Grades answers to ../test.jsonl that a model gave through CGRM-Lab. evaluate.py calls it.
 *
 *     node v3/backpacks/grade_calculations.mjs --cgrm-repo ../CGRM < answers.jsonl
 *
 * Each line has the `answer` of the question and the `commands`, `result` and `unreadable` of the model. It writes one verdict per line.
 */
import { readFileSync } from "node:fs";
import { grade } from "../grade.mjs";

for (const line of readFileSync(0, "utf8").split("\n").filter(Boolean)) {
  const { answer, ...run } = JSON.parse(line);
  console.log(grade({ answer }, run));
}
