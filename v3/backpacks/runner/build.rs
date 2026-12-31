//! Takes the backpacks from a clone of CGRM-Lab, so a model is trained and tested with the words that Lab gives it.
//! Lab is a program and not a library: its files are copied, and nothing in them is written again here.

use std::path::PathBuf;
use std::{env, fs};

const FILES: &[&str] = &["backpack", "canvas_dsl", "coprocessor", "figure", "logic_pack", "sci_module"];

/// Lab has no way yet to add a backpack from outside.
const ADD: &str = "
impl ModuleRegistry {
    pub fn with(mut self, module: Box<dyn Coprocessor>) -> Self {
        self.modules.push(module);
        self
    }
}
";

fn main() {
    let lab = PathBuf::from(env::var("CGRM_LAB").unwrap_or_else(|_| "../../../../CGRM-Lab".into())).join("src");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    println!("cargo:rerun-if-env-changed=CGRM_LAB");
    for name in FILES {
        let path = lab.join(format!("{name}.rs"));
        println!("cargo:rerun-if-changed={}", path.display());
        let text = fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}. Set CGRM_LAB to a clone of CGRM-Lab.", path.display()));
        // `include!` doesn't take the comments of a whole file.
        let mut text: String = text.lines().filter(|l| !l.starts_with("//!")).flat_map(|l| [l, "\n"]).collect();
        if *name == "coprocessor" {
            text.push_str(ADD);
        }
        fs::write(out.join(format!("{name}.rs")), text).unwrap();
    }
}
