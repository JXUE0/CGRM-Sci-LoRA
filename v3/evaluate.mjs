/**
 * Ask a model the questions of test.jsonl and count how many of its commands lead CGRM to the right answer.
 *
 *     node v3/evaluate.mjs --cgrm-repo ../CGRM --url http://localhost:1337/v1 --model NAME --prompt web
 *
 * --prompt web     the website's instructions, with worked examples and one second try. Best for a model with no adapter.
 * --prompt proxy   what `cgrm proxy` sends, as the data of this folder have it.
 * --prompt v1, v2  the instructions of the older adapters, taken from their data.
 *
 * To ask them with the instructions of CGRM-Lab, as the adapter is trained: backpacks/evaluate.py --calculations.
 *
 * Other options: --every 8 asks one question of each 8, --parallel 4 asks several at a time, --no-think turns off the
 * reasoning of models that have it, --out FILE says where to save the replies, --again grades the saved ones without
 * asking. A key goes in CGRM_BENCH_KEY.
 */
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";
import { createEngine, option, proxyPrompt, proxyResults, website } from "./engine.mjs";
import { grade, VERDICTS } from "./grade.mjs";

const here = (file) => new URL(file, import.meta.url);
const read = (file) => readFileSync(here(file), "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l));

const url = option("url", "http://localhost:1337/v1").replace(/\/$/, "");
const model = option("model");
const style = option("prompt", "web");
if (!model || !["web", "proxy", "v1", "v2"].includes(style)) {
  console.error("Usage: node v3/evaluate.mjs --cgrm-repo ../CGRM --url http://localhost:1337/v1 --model NAME --prompt web|proxy|v1|v2");
  process.exit(2);
}
const out = option("out", `v3/results/${model.replace(/[^\w.-]+/g, "_")}-${style}.jsonl`);
const noThink = process.argv.includes("--no-think");
const saved = process.argv.includes("--again") && new Map(readFileSync(out, "utf8").split("\n").filter(Boolean).map((l) => [JSON.parse(l).id, JSON.parse(l)]));

async function chat(messages, max_tokens = 700) {
  const body = { model, messages, max_tokens, temperature: 0, ...(noThink ? { chat_template_kwargs: { enable_thinking: false } } : {}) };
  const key = process.env.CGRM_BENCH_KEY;
  const response = await fetch(`${url}/chat/completions`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...(key ? { Authorization: `Bearer ${key}` } : {}) },
    body: JSON.stringify(body),
  });
  if (!response.ok) throw new Error(`The server says ${response.status}: ${(await response.text()).slice(0, 300)}`);
  const text = (await response.json()).choices[0].message.content ?? "";
  return text.replace(/<think>[\s\S]*?<\/think>/g, "").trim();
}

const CALCULATES = new Set(["assert", "eval", "canvas", "figure"]);

/** The website itself, with this model in place of Cloudflare's. */
async function askWebsite(question) {
  const replies = [];
  const env = {
    AI: {
      async run(_model, { messages, max_tokens }) {
        // The website also asks the model alone, to compare. That answer is not needed here.
        if (!messages[0].content.includes("commands for CGRM")) return { response: "" };
        const response = await chat(messages, max_tokens);
        replies.push(response);
        return { response };
      },
    },
  };
  const request = new Request("http://localhost:8787/api/arena", { method: "POST", body: JSON.stringify({ prompt: question }) });
  const body = await (await website.fetch(request, env)).json();
  if (!body.ok) throw new Error(body.error);
  const { answer, commands, parse_error, first_mistake } = body.cgrm;
  return { replies, commands: commands.filter((c) => CALCULATES.has(c?.op)), result: answer, unreadable: Boolean(parse_error), second_try: Boolean(first_mistake) };
}

const figureGuide = readFileSync(here("figure_guide.md"), "utf8").trim();
/** The instructions for a question. A program that can draw adds the guide of cgrm-figure when a plot is asked for. */
function systemFor(row) {
  if (style !== "proxy") return read(style === "v1" ? "../data/train.jsonl" : "../data_v2/train.jsonl")[0].messages[0].content;
  return row.group === "plot" ? `${proxyPrompt(row.question)}\n${figureGuide}` : proxyPrompt(row.question);
}

/** The same rounds as `cgrm proxy`: the model writes commands, reads the results and may correct them. */
async function askWithTags(row) {
  const messages = [{ role: "system", content: systemFor(row) }, { role: "user", content: row.question }];
  const engine = createEngine();
  const replies = [];
  let last = { commands: [], result: null, unreadable: false };
  for (let round = 1; round <= (style === "proxy" ? 4 : 1); round++) {
    const text = await chat(messages);
    replies.push(text);
    const block = text.match(/<cgrm>([\s\S]*?)(?:<\/cgrm>|$)/)?.[1].trim().replace(/^```(?:json)?|```$/g, "").trim();
    if (!block) {
      // Commands without their tags never reach the engine.
      if (round === 1) last.unreadable = /"op"\s*:/.test(text);
      break;
    }
    let commands;
    try {
      commands = [JSON.parse(block)].flat();
    } catch {
      last = { commands: [], result: null, unreadable: true };
      messages.push({ role: "assistant", content: text }, { role: "user", content: proxyResults([{ ok: false, code: "ERR_SYNTAX", error: "ERR_SYNTAX: Invalid JSON inside <cgrm>...</cgrm>. Emit a valid JSON object or array of commands." }]) });
      continue;
    }
    const results = commands.filter((c) => c?.op !== "figure").map((c) => engine.execute(c));
    const evals = results.filter((_, k) => commands.filter((c) => c?.op !== "figure")[k]?.op === "eval");
    const final = evals.at(-1) ?? results.at(-1) ?? null;
    last = { commands, result: final?.ok ? final : results.find((r) => !r.ok) ?? final, unreadable: false };
    if (row.group === "plot") break;
    messages.push({ role: "assistant", content: text }, { role: "user", content: proxyResults(results) });
  }
  return { replies, ...last };
}

let rows = read("test.jsonl").filter((_, k) => k % Number(option("every", 1)) === 0);
// Only the instructions of the proxy can be joined with those of cgrm-figure.
if (style !== "proxy") rows = rows.filter((r) => r.group !== "plot");

if (saved) rows = rows.filter((r) => saved.has(r.id));
const graded = [];
const queue = [...rows];
async function worker() {
  for (let row; (row = queue.shift()); ) {
    let entry;
    try {
      const { id, group, lang, verdict, ...before } = saved ? saved.get(row.id) : {};
      const run = saved ? before : await (style === "web" ? askWebsite(row.question) : askWithTags(row));
      entry = { id: row.id, group: row.group, lang: row.lang, verdict: grade(row, run), ...run };
    } catch (error) {
      entry = { id: row.id, group: row.group, lang: row.lang, verdict: "failed", error: String(error.message ?? error) };
    }
    graded.push(entry);
    process.stderr.write(`\r${graded.length} of ${rows.length}`);
  }
}
await Promise.all(Array.from({ length: Number(option("parallel", 1)) }, worker));
process.stderr.write("\n");

const failed = graded.filter((g) => g.verdict === "failed");
if (failed.length === rows.length) {
  console.error(`No question could be asked. ${failed[0]?.error}`);
  process.exit(1);
}
graded.sort((a, b) => a.id.localeCompare(b.id));
mkdirSync(dirname(out), { recursive: true });
writeFileSync(out, graded.map((g) => JSON.stringify(g)).join("\n") + "\n");

const share = (list) => {
  const right = list.filter((g) => g.verdict === "right").length;
  return `${String(right).padStart(3)} of ${String(list.length).padStart(3)}  ${Math.round((100 * right) / list.length)}%`;
};
const by = (key) => Map.groupBy(graded.filter((g) => g.verdict !== "failed"), (g) => g[key]);
console.log(`${model}, prompt ${style}\n`);
for (const [name, list] of by("group")) console.log(`${name.padEnd(26)}${share(list)}`);
for (const [name, list] of by("lang")) console.log(`${{ en: "In English", es: "In Spanish" }[name].padEnd(26)}${share(list)}`);
console.log(`${"All".padEnd(26)}${share(graded.filter((g) => g.verdict !== "failed"))}\n`);
for (const [verdict, list] of by("verdict")) if (verdict !== "right") console.log(`${String(list.length).padStart(3)}  ${VERDICTS[verdict]}`);
if (failed.length) console.log(`${String(failed.length).padStart(3)}  not asked, the server failed: ${failed[0].error}`);
console.log(`\nEvery reply is in ${out}`);
