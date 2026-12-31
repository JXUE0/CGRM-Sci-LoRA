//! Reads one request in each line and writes one answer in each line, in the same order.
//!
//! A request: `{"prompt": "...", "packs": ["logic"], "picture": "file.png", "rounds": [[command, ...], ...]}`.
//! - `packs`: the backpacks of the question. Without it, the ones that Lab chooses. `"all"` is Lab's mode Always.
//! - `rounds`: the commands that the model wrote each time. Quantities stay from one round to the next.
//!
//! The answer: `chosen` (what Lab would choose), `system` (the instructions) and `results`, with those of each round. With
//! `"look": true`, also `drawing`: the colors of a canvas in a grid of 65 by 37 points.

#![allow(dead_code)]

mod packs;

macro_rules! lab {
    ($($name:ident)*) => {$(
        mod $name {
            include!(concat!(env!("OUT_DIR"), "/", stringify!($name), ".rs"));
        }
    )*};
}
lab!(backpack canvas_dsl coprocessor figure logic_pack sci_module);

use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use serde_json::{json, Value};

use backpack::PackModule;
use canvas_dsl::CanvasRender;
use coprocessor::{ModuleRegistry, ModuleToggles, RoutingMode, TurnContext};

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

fn answer(line: &str) -> Result<Value, String> {
    let request: Value = serde_json::from_str(line).map_err(|e| e.to_string())?;
    let prompt = request["prompt"].as_str().ok_or("A request needs its prompt.")?;
    let picture = match request["picture"].as_str() {
        Some(path) => Some(std::fs::read(path).map_err(|e| format!("{path}: {e}"))?),
        None => None,
    };
    let attached = picture.is_some();
    let registry = ModuleRegistry::default_scientific()
        .with(Box::new(PackModule(Arc::new(packs::AudioPack))))
        .with(Box::new(PackModule(Arc::new(packs::SolidPack))))
        .with(Box::new(PackModule(Arc::new(packs::PicturePack(Mutex::new(picture))))));
    let mut toggles = ModuleToggles::default();
    let chosen = registry.active_ids_for_prompt(prompt, &toggles);
    let active: Vec<&'static str> = match &request["packs"] {
        Value::Null => chosen.clone(),
        Value::String(all) if all == "all" => {
            toggles.mode = RoutingMode::Always;
            registry.active_ids_for_prompt(prompt, &toggles).into_iter().filter(|id| attached || *id != "picture").collect()
        }
        Value::Array(ids) => registry.ids().into_iter().filter(|id| ids.iter().any(|v| v == id)).collect(),
        other => return Err(format!("packs is {other}.")),
    };
    // Without a backpack Lab adds nothing: the model answers alone.
    let system = if active.is_empty() { String::new() } else { registry.build_system_prompt(&active, prompt) };
    let mut ctx = TurnContext::new();
    let mut results = Vec::new();
    for round in request["rounds"].as_array().into_iter().flatten() {
        ctx.start_round();
        let commands = round.as_array().ok_or("A round is a list of commands.")?;
        results.push(commands.iter().map(|c| registry.dispatch_command(&mut ctx, &active, c)).collect::<Vec<_>>());
    }
    let mut out = json!({"chosen": chosen, "active": active, "system": system, "results": results});
    if request["look"] == true {
        out["drawing"] = ctx.latest_canvas.as_ref().map_or(Value::Null, |(_, _, render)| colors(render));
    }
    Ok(out)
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
    fn the_example_of_each_card_runs() {
        let examples = [
            json!({"op":"audio","bpm":120,"tracks":[{"synth":{"engine":"karplus"},"pattern":"C4:1 F#4:0.5 ~:0.5 [C4,E4,G4]:2 440Hz:1"}]}),
            json!({"op":"audio","duration_s":2,"tracks":[{"synth":{"engine":"math"},"math_code":"s = 0.5*sin(tau*440*t); l = s; r = s"}]}),
            json!({"op":"model3d","material":"pla","root":{"op":"subtract","children":[{"op":"box","size":[40,10,20]},{"op":"cylinder","radius":3,"height":12}]}}),
        ];
        for command in examples {
            let r = ask(json!({"prompt": "x", "packs": "all", "rounds": [[command]]}));
            assert_eq!(r["results"][0][0]["ok"], true, "{r}");
            assert!(r["results"][0][0]["warnings"].is_null(), "{r}");
        }
    }

    #[test]
    fn a_wrong_command_gets_the_right_form() {
        for command in [json!({"op":"audio","notes":"C4"}), json!({"op":"model3d","root":{"op":"sphere","diameter":3}})] {
            let r = ask(json!({"prompt": "x", "packs": "all", "rounds": [[command]]}));
            assert!(r["results"][0][0]["usage"].is_string(), "{r}");
        }
    }

    #[test]
    fn lab_chooses_the_backpack() {
        for (prompt, pack) in [
            ("Play a C major chord on a guitar", "audio"),
            ("¿Cuánto pesa una arandela de acero de 20 mm?", "solid"),
            ("Ana is taller than Luis. Does it follow that Luis is shorter?", "logic"),
        ] {
            assert!(ask(json!({"prompt": prompt}))["chosen"].as_array().unwrap().contains(&json!(pack)), "{prompt}");
        }
        assert_eq!(ask(json!({"prompt": "Why is the sky blue?"}))["chosen"], json!([]));
    }
}
