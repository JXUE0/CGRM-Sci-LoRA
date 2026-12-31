/** Whether a model's commands answer a question of test.jsonl. Only CGRM's results count, never what the model says. */
import { createEngine } from "./engine.mjs";

export const VERDICTS = {
  right: "right",
  unit: "right number without its unit",
  error: "right number, wrong or missing uncertainty",
  number: "another number",
  refused: "CGRM refused the commands",
  accepted: "gave a number where there is none",
  none: "wrote no commands",
  unread: "no commands that can be read",
  extra: "calculated where there is nothing to calculate",
  plot: "another plot, or none",
};

const TOLERANCE = 1e-4;
const close = (a, b, tolerance = TOLERANCE) =>
  typeof a === "number" && Math.abs(a - b) <= tolerance * Math.max(Math.abs(b), 1e-300);

/** The numbers of a result: its own, or those of a fit or a test, which has several. */
function numbersOf(result) {
  if (typeof result.value === "number") return [result];
  const fields = Object.values({ ...result, ...result.bound_vars });
  return fields.flatMap((f) => (typeof f === "number" ? [{ value: f }] : typeof f?.value === "number" ? [f] : []));
}

function gradeNumber(answer, result) {
  if (answer.field) return close(result[answer.field] ?? result.value, answer.value) ? "right" : "number";
  let best = "number";
  for (const want of [answer, ...(answer.also ?? [])]) {
    for (const got of numbersOf(result)) {
      if (!close(got.value, want.value, answer.tolerance)) continue;
      // CGRM said Hz until December 2026, and the saved replies have it.
      if ((got.unit ?? "1").replace("Hz", "1/s") !== want.unit) best = "unit";
      else if (answer.err && !close(got.err_rss, answer.err, 0.01)) best = "error";
      else return "right";
    }
  }
  return best;
}

/** A refusal that says something about the question, and not about how the model wrote it. */
const aboutTheQuestion = ({ error }) => !/is not defined|is read-only|Unknown SI unit symbol/.test(error);

/** Split at `separator` outside quotes and brackets. */
function split(text, separator) {
  const parts = [""];
  let depth = 0;
  let quoted = false;
  for (const c of text) {
    if (c === '"') quoted = !quoted;
    if (!quoted) depth += "([".includes(c) ? 1 : ")]".includes(c) ? -1 : 0;
    if (c === separator && depth === 0 && !quoted) parts.push("");
    else parts[parts.length - 1] += c;
  }
  return parts.map((p) => p.trim()).filter(Boolean);
}

/** Compares what a figure draws with what it should: the same points or the same curve. Its look is not graded. */
function gradePlot(want, commands) {
  const figure = commands.at(-1);
  const engine = createEngine();
  const setup = commands.slice(0, -1).map((c) => engine.execute(c));
  if (figure?.op !== "figure" || typeof figure.code !== "string" || setup.some((r) => !r.ok)) return "plot";
  const calls = Object.fromEntries(
    split(figure.code, ";").map((s) => [s.match(/^\w+/)?.[0], split(s.replace(/^\w+\s*\(|\)$/g, ""), ",")]),
  );
  const evaluate = (code) => engine.execute({ op: "eval", code: code.split(/\s+in\s+/)[0] });
  const isList = (code, values) => {
    const got = evaluate(`(${code.split(/\s+in\s+/)[0]})*1`);
    return Array.isArray(got.value) && got.value.length === values.length && got.value.every((v, k) => Math.abs(v - values[k]) <= 1e-6 * Math.abs(values[k]));
  };
  if (want.points) {
    const [formula, variable, from, to] = calls.curve ?? [];
    if (!to || !close(evaluate(to).value, want.range[1]) || Math.abs(evaluate(from).value - want.range[0]) > 1e-9) return "plot";
    const { unit } = evaluate(to);
    return want.points.every(([x, y]) => {
      const at = createEngine();
      commands.slice(0, -1).forEach((c) => at.execute(c));
      at.execute({ op: "assert", s: variable, r: "v", o: x, ...(unit && unit !== "1" ? { unit } : {}) });
      return close(at.execute({ op: "eval", code: formula }).value, y);
    }) ? "right" : "plot";
  }
  const [x, y, fit] = calls.plot ?? [];
  const good = y && isList(y, want.y) && isList(x, want.x)
    && Boolean(fit) === want.fit && (!want.residuals || Boolean(calls.residuals))
    && (want.show ?? []).every((v) => (calls.show ?? []).some((s) => close(evaluate(s).value, v)));
  return good ? "right" : "plot";
}

/** `run` has the commands of the model and the result that stands as the answer, null when it calculated nothing. */
export function grade({ answer }, { commands, result, unreadable }) {
  if (answer.none) return commands.length ? "extra" : "right";
  if (unreadable) return "unread";
  if (!commands.length) return "none";
  if (answer.plot) return gradePlot(answer.plot, commands);
  if (!result) return "unread";
  if (answer.refused) return result.ok ? "accepted" : answer.refused.includes(result.code) && aboutTheQuestion(result) ? "right" : "refused";
  if (!result.ok) return "refused";
  if ("bool" in answer) return result.value === answer.bool ? "right" : "number";
  return gradeNumber(answer, result);
}
