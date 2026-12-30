// The grader, with a stand-in for the model that writes the reference commands, or a spoiled version of them.
//
//     node --test v3/grade.test.mjs        (CGRM has to be in ../CGRM)
import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { readFileSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";

const rows = readFileSync(new URL("test.jsonl", import.meta.url), "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l));
const script = fileURLToPath(new URL("evaluate.mjs", import.meta.url));

/** Run evaluate.mjs against a model that answers with spoil(reference commands), and return the grades. */
async function gradesOf(prompt, spoil) {
  const server = createServer(async (request, response) => {
    let body = "";
    for await (const chunk of request) body += chunk;
    const { messages } = JSON.parse(body);
    const { commands } = rows.find((r) => messages.find((m) => m.role === "user").content.includes(r.question));
    const reply = spoil(commands);
    const tags = prompt === "proxy" && Array.isArray(reply) && reply.length > 0;
    let content = Array.isArray(reply) ? JSON.stringify(reply) : reply;
    if (tags) content = messages.length > 2 ? "Done." : `<cgrm>${content}</cgrm>`;
    if (prompt === "proxy" && Array.isArray(reply) && !reply.length) content = "In words.";
    response.setHeader("Content-Type", "application/json");
    response.end(JSON.stringify({ choices: [{ message: { content } }] }));
  });
  await new Promise((ready) => server.listen(0, "127.0.0.1", ready));
  const out = `${tmpdir()}/grades-${process.pid}-${prompt}.jsonl`;
  try {
    await promisify(execFile)(process.execPath, [script, "--url", `http://127.0.0.1:${server.address().port}/v1`, "--model", "x", "--prompt", prompt, "--out", out, "--parallel", "8"]);
  } finally {
    server.close();
  }
  const graded = readFileSync(out, "utf8").trim().split("\n").map((l) => JSON.parse(l));
  return Object.fromEntries(graded.map((g) => [g.id, g.verdict]));
}
const count = (grades, verdict) => Object.values(grades).filter((v) => v === verdict).length;
const without = (field) => (commands) => commands.map(({ [field]: _, ...rest }) => rest);

for (const prompt of ["web", "proxy"]) {
  test(`${prompt}: the reference commands are all right`, async () => {
    const grades = await gradesOf(prompt, (c) => c);
    assert.equal(count(grades, "right"), Object.keys(grades).length);
    assert.equal(Object.keys(grades).length, prompt === "proxy" ? rows.length : rows.filter((r) => r.group !== "plot").length);
  });

  test(`${prompt}: without uncertainties, only the questions that have them fail`, async () => {
    const grades = await gradesOf(prompt, without("err"));
    for (const { id, answer } of rows) if (grades[id]) assert.equal(grades[id], answer.err ? "error" : "right", id);
  });

  test(`${prompt}: without units, no quantity with a unit is right`, async () => {
    const grades = await gradesOf(prompt, without("unit"));
    for (const { id, answer, commands } of rows) {
      if (grades[id] && answer.unit && answer.unit !== "1" && commands.some((c) => c.unit) && !answer.also) assert.notEqual(grades[id], "right", id);
    }
  });

  test(`${prompt}: words are right only where there is nothing to calculate`, async () => {
    const grades = await gradesOf(prompt, () => "The answer is 42.");
    for (const { id, answer } of rows) if (grades[id]) assert.equal(grades[id] === "right", Boolean(answer.none), id);
  });
}

test("a calculation where there is nothing to calculate is wrong", async () => {
  const grades = await gradesOf("web", () => [{ op: "eval", code: "1+1" }]);
  for (const { id, answer } of rows) if (answer.none) assert.equal(grades[id], "extra", id);
});
