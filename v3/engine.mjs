/**
 * The CGRM engine for the scripts of this folder. It is the file that the website runs
 * (worker/cgrm_engine.wasm in the CGRM repository), so nothing has to be compiled.
 *
 *     node v3/engine.mjs --cgrm-repo ../CGRM < commands.jsonl
 *
 * As a program it reads one JSON array of commands per line and writes one array of results per line.
 * Each line starts with an empty engine.
 */
import { existsSync, readFileSync } from "node:fs";
import { registerHooks } from "node:module";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

// Lets Node import .wasm the way Cloudflare Workers does. This needs Node 22.15 or later.
registerHooks({
  load(url, context, nextLoad) {
    if (!url.endsWith(".wasm")) return nextLoad(url, context);
    const source = `import { readFileSync } from "node:fs";
export default new WebAssembly.Module(readFileSync(new URL(${JSON.stringify(url)})));`;
    return { format: "module", shortCircuit: true, source };
  },
});

/** The value of --name in the command line. */
export function option(name, fallback) {
  const at = process.argv.indexOf(`--${name}`);
  return at < 0 ? fallback : process.argv[at + 1];
}

const repo = resolve(option("cgrm-repo", "../CGRM"));
if (!existsSync(`${repo}/worker/engine.js`)) {
  console.error(`CGRM is not in ${repo}. Clone https://github.com/Xue-Studios/CGRM and give its folder with --cgrm-repo.`);
  process.exit(2);
}
const load = (file) => import(pathToFileURL(`${repo}/${file}`).href);
const { createEngine } = await load("worker/engine.js");

export const website = (await load("worker/index.js")).default;
export { createEngine };

/** Run an array of commands in a new engine. */
export function run(commands, engine = createEngine()) {
  // The relation has no meaning for a number, and the website fills it in too.
  return commands.map((c) => engine.execute(c?.op === "assert" ? { r: "value", ...c } : c));
}

const proxySource = readFileSync(`${repo}/cgrm-rs/src/proxy.rs`, "utf8");
/** A text constant of proxy.rs. `\` at the end of a line joins it with the next one, as in Rust. */
const constant = (name) => {
  const found = proxySource.match(new RegExp(`const ${name}: &str =\\s*"((?:[^"\\\\]|\\\\[\\s\\S])*)"`));
  if (!found) throw new Error(`proxy.rs has no ${name}. The proxy has changed: update v3/engine.mjs.`);
  return JSON.parse(`"${found[1].replace(/\\\r?\n\s*/g, "")}"`);
};

/** The instructions that `cgrm proxy` sends before a question. The same words as system_prompt in proxy.rs. */
export function proxyPrompt(question) {
  const guide = createEngine().guide(question);
  const prompt = `${constant("PROMPT_START")}\n${guide.commands}\nExample output:\n<cgrm>${guide.example}</cgrm>\n${constant("PROMPT_END")}`;
  if (!guide.data_commands) return prompt;
  return `${prompt}\n${guide.data_commands}\nExample: <cgrm>${guide.data_example}</cgrm>\nIn the final answer say what "notes" says the result assumes.`;
}

/** What `cgrm proxy` sends after running the commands. */
export const proxyResults = (results) =>
  `<res>${JSON.stringify(results)}</res>\nIf any command returned ok=false, emit a corrected <cgrm>...</cgrm> block; otherwise write your final answer using the exact verified values and units above, and pass on any WARNING in their notes.`;

for (const text of ["</res>\\nIf any command returned ok=false, emit a corrected <cgrm>...</cgrm> block; otherwise write your final answer using the exact verified values and units above, and pass on any WARNING in their notes.", 'In the final answer say what \\"notes\\" says the result assumes.', "Example output:"]) {
  if (!proxySource.includes(text)) throw new Error("proxy.rs has changed its instructions: update v3/engine.mjs.");
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const lines = readFileSync(0, "utf8").split("\n").filter((l) => l.trim());
  const answer = (item) => (typeof item === "string" ? proxyPrompt(item) : run(item));
  process.stdout.write(lines.map((l) => JSON.stringify(answer(JSON.parse(l)))).join("\n") + "\n");
}
