//! Reads one question in each line, holds the turn of CGRM-Lab for it, and writes one answer in each line, in the same order.
//!
//! A question: `{"prompt": "...", "packs": ["logic"], "picture": "file.png", "script": ["<cgrm>...</cgrm>"], "last": "..."}`.
//! - `packs`: the backpacks of the question. Without it, the ones that Lab chooses. `"all"` is Lab's mode Always.
//! - `script`: what the model wrote each time that Lab asked for commands, as a text or as `[text, tokens]`. `last`: its answer.
//! - `url` and `model`: a model to ask once the script ends. Without them, the script says that there is nothing more to write.
//!   The environment variable CGRM_BENCH_KEY has its key, if it needs one.
//!
//! The answer: `chosen` (what Lab would choose), `messages` (all that was said, as the model got it), `said` (each reply with its
//! tokens), `rounds` (commands and results), `log` (what Lab did) and `drawing`, the colors of a canvas in a grid of 65 by 37
//! points. `steady` is false when Lab took something back that the model had already read.

#![allow(dead_code)]

mod llm_client;
/// Lab keeps its files in the folder of the person. Here they are only needed for a moment.
mod storage {
    pub fn app_data_dir() -> std::path::PathBuf {
        std::env::temp_dir().join("backpack-runner")
    }
}

macro_rules! lab {
    ($($name:ident = $file:literal)*) => {$(
        mod $name {
            include!(concat!(env!("OUT_DIR"), "/", $file, ".rs"));
        }
    )*};
}
lab! {
    audio_pack = "audio_pack" backpack = "backpack" canvas_dsl = "canvas_dsl" check = "check" commands = "commands" coprocessor = "coprocessor"
    figure = "figure" lab_client = "llm_client" logic_pack = "logic_pack" media = "media" numbers = "numbers" orchestrator = "orchestrator"
    picture_pack = "picture_pack" sci_module = "sci_module" solid_pack = "solid_pack"
}

use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use serde_json::{json, Value};

use canvas_dsl::CanvasRender;
use coprocessor::{ModuleRegistry, ModuleToggles, RoutingMode};
use llm_client::{EndpointConfig, Said, Talk, TALK};
use orchestrator::run_turn_with;

const GRID: (usize, usize) = (65, 37);

fn colors(render: &CanvasRender) -> Value {
    let (w, h) = (render.width as usize, render.height as usize);
    let at = |i: usize, n: usize, size: usize| (i * (size - 1) + (n - 1) / 2) / (n - 1);
    (0..GRID.1)
        .map(|row| {
            (0..GRID.0)
                .map(|col| {
                    let k = 4 * (at(row, GRID.1, h) * w + at(col, GRID.0, w));
                    render.rgba[k..k + 4].iter().map(|c| format!("{c:02x}")).collect::<String>()
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

fn said(reply: &Value) -> Option<Said> {
    match reply {
        Value::String(text) => Some(Said { text: text.clone(), tokens: 0 }),
        Value::Array(pair) => Some(Said { text: pair.first()?.as_str()?.into(), tokens: pair.get(1)?.as_u64()? }),
        _ => None,
    }
}

fn answer(line: &str) -> Result<Value, String> {
    let request: Value = serde_json::from_str(line).map_err(|e| e.to_string())?;
    let prompt = request["prompt"].as_str().ok_or("A question needs its prompt.")?;
    let given = match request["picture"].as_str() {
        Some(path) => vec![picture_pack::store(&std::fs::read(path).map_err(|e| format!("{path}: {e}"))?)?],
        None => Vec::new(),
    };
    let registry = ModuleRegistry::default_scientific();
    let mut toggles = ModuleToggles::default();
    let chosen = registry.active_ids_for_prompt(prompt, &toggles);
    match &request["packs"] {
        Value::Null => {}
        Value::String(all) if all == "all" => toggles.mode = RoutingMode::Always,
        Value::Array(ids) => {
            let wanted = |id: &str| ids.iter().any(|v| v == id);
            toggles.mode = RoutingMode::Always;
            (toggles.sci, toggles.canvas) = (wanted("sci"), wanted("canvas"));
            toggles.packs = registry.ids().into_iter().map(|id| (id.to_string(), wanted(id))).collect();
        }
        other => return Err(format!("packs is {other}.")),
    }
    let live = request["url"].is_string();
    let cfg = EndpointConfig {
        base_url: request["url"].as_str().unwrap_or_default().into(),
        api_key: std::env::var("CGRM_BENCH_KEY").unwrap_or_default(),
        model: request["model"].as_str().unwrap_or_default().into(),
        temperature: 0.0,
    };
    let script = request["script"].as_array().into_iter().flatten().map(|r| said(r).ok_or("A reply is a text, or a text and its tokens.")).collect::<Result<_, _>>()?;
    TALK.set(Talk { script, last: said(&request["last"]), live, steady: true, ..Default::default() });
    let out = run_turn_with(&cfg, &[], prompt, &given, &toggles, &registry, &Arc::new(AtomicBool::new(false)), |_| {})?;
    let talk = TALK.take();
    let mut messages = json!(talk.messages);
    if let (Some(list), Some(last)) = (messages.as_array_mut(), talk.said.last()) {
        list.push(json!({"role": "assistant", "content": last.text}));
    }
    Ok(json!({
        "chosen": chosen,
        "messages": messages,
        "said": talk.said.iter().map(|s| json!([s.text, s.tokens])).collect::<Vec<_>>(),
        "steady": talk.steady,
        "rounds": out.trace.iter().map(|s| json!({"round": s.round, "commands": s.commands, "results": s.results})).collect::<Vec<_>>(),
        "log": out.process_log,
        "drawing": out.canvas_render.as_ref().map(colors),
    }))
}

fn main() {
    let lines: Vec<String> = io::stdin().lock().lines().map_while(Result::ok).filter(|l| !l.trim().is_empty()).collect();
    // Plain threads: the engines share the pool of rayon, and waiting for them inside it would leave them no room.
    let next = AtomicUsize::new(0);
    let answers = Mutex::new(vec![String::new(); lines.len()]);
    let threads = std::thread::available_parallelism().map_or(2, |n| n.get());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                let Some(line) = lines.get(k) else { break };
                let text = answer(line).unwrap_or_else(|e| json!({"failed": e})).to_string();
                answers.lock().unwrap()[k] = text;
            });
        }
    });
    let mut out = io::stdout().lock();
    for a in answers.into_inner().unwrap() {
        writeln!(out, "{a}").expect("stdout");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ask(request: Value) -> Value {
        answer(&request.to_string()).unwrap()
    }

    #[test]
    fn a_script_talks_as_the_model() {
        let right = r#"<cgrm>[{"op":"entails","premises":["rain -> wet","rain"],"conclusion":"wet"}]</cgrm>"#;
        let wrong = r#"<cgrm>[{"op":"entails","premises":["rain -> wet","rain"]}]</cgrm>"#;
        let r = ask(json!({"prompt": "If it rains it's wet, and it rains. Does it follow that it's wet?", "script": [wrong, right], "last": "Yes."}));
        let roles: Vec<&str> = r["messages"].as_array().unwrap().iter().map(|m| m["role"].as_str().unwrap()).collect();
        assert_eq!(roles, ["system", "user", "assistant", "user", "assistant", "user", "assistant"], "{r}");
        assert_eq!(r["messages"][6]["content"], "Yes.");
        assert_eq!((r["rounds"][0]["results"][0]["ok"].clone(), r["rounds"][1]["results"][0]["verdict"].clone()), (json!(false), json!("follows")), "{r}");
        assert_eq!(r["steady"], true);
    }

    #[test]
    fn lab_chooses_the_backpack_unless_it_is_told() {
        let r = ask(json!({"prompt": "Let me hear the sound of a tone of 300 Hz"}));
        assert!(r["chosen"].as_array().unwrap().contains(&json!("audio")), "{r}");
        let r = ask(json!({"prompt": "Why is the sky blue?"}));
        assert_eq!((r["chosen"].clone(), r["messages"].as_array().unwrap().len()), (json!([]), 2), "{r}");
        let r = ask(json!({"prompt": "Why is the sky blue?", "packs": ["logic"]}));
        let system = r["messages"][0]["content"].as_str().unwrap();
        assert!(system.contains("[CGRM-Logic]") && !system.contains("[CGRM-Sci]"), "{system}");
    }
}
