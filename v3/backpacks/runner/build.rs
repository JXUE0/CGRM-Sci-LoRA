//! Takes the backpacks and the turn from a clone of CGRM-Lab, so a model is trained and tested with the words that Lab gives it.
//! Lab is a program and not a library: its files are copied, and nothing in them is written again here.

use std::path::PathBuf;
use std::{env, fs};

const FILES: &[&str] = &[
    "audio_pack", "backpack", "canvas_dsl", "check", "commands", "coprocessor", "figure", "llm_client", "logic_pack", "media", "numbers",
    "orchestrator", "picture_pack", "sci_module", "solid_pack",
];

/// A model on a computer without a graphics card can take longer than Lab waits for the first word.
const PATIENCE: (&str, &str) = (".timeout_read(Duration::from_secs(120))", ".timeout_read(Duration::from_secs(3000))");

fn main() {
    let lab = PathBuf::from(env::var("CGRM_LAB").unwrap_or_else(|_| "../../../../CGRM-Lab".into())).join("src");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    println!("cargo:rerun-if-env-changed=CGRM_LAB");
    for name in FILES {
        let path = lab.join(format!("{name}.rs"));
        println!("cargo:rerun-if-changed={}", path.display());
        let text = fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}. Set CGRM_LAB to a clone of CGRM-Lab.", path.display()));
        // `include!` doesn't take the comments of a whole file, and Lab's own tests stay in Lab.
        let text = text.replace("\r\n", "\n");
        let text = text.split("\n#[cfg(test)]\nmod ").next().unwrap_or_default();
        let mut text: String = text.lines().filter(|l| !l.starts_with("//!")).flat_map(|l| [l, "\n"]).collect();
        if *name == "llm_client" {
            assert!(text.contains(PATIENCE.0), "Lab waits another time for a model: update build.rs.");
            text = text.replace(PATIENCE.0, PATIENCE.1);
        }
        fs::write(out.join(format!("{name}.rs")), text).unwrap();
    }
}
