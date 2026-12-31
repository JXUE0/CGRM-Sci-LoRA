//! CGRM-Audio, CGRM-3D and CGRM-Inverse as backpacks of CGRM-Lab, in the same way as its `logic_pack.rs`.
//!
//! Lab connects only CGRM-Logic so far. The names of the commands (`audio`, `model3d`, `decompose`) and the fields are
//! those of its contract and of each engine. When Lab has its own, this file goes away and the runner uses Lab's.

use std::sync::Mutex;

use serde_json::{json, Map, Value};

use crate::backpack::{Answer, Backpack, Refusal, Tone, View};

/// Lab cuts nothing yet, and CGRM-Audio can repeat a long pattern back.
const MAX_ERROR: usize = 300;

struct Card {
    id: &'static str,
    name: &'static str,
    ops: &'static [&'static str],
    guide: &'static str,
    usage: &'static str,
    /// Words of a question that may need it, in English and Spanish.
    words: &'static [&'static str],
}

const AUDIO: Card = Card {
    id: "audio",
    name: "CGRM-Audio",
    ops: &["audio"],
    guide: r#"Makes a sound and measures its length and pitch.
- Notes, as NOTE:BEATS: {"op":"audio","bpm":120,"tracks":[{"synth":{"engine":"karplus"},"pattern":"C4:1 F#4:0.5 ~:0.5 [C4,E4,G4]:2 440Hz:1"}]}
  ~ is a rest, [ ] a chord. A beat lasts 60/bpm seconds. Two parts at once are two tracks.
- engine: karplus (guitar, harp), fm (piano, bells), subtractive (strings, bass, organ, with "waveform": saw, square, tri or sine), percussion (kick, snare, hihat, clap, timpani).
- A formula: {"op":"audio","duration_s":2,"tracks":[{"synth":{"engine":"math"},"math_code":"s = 0.5*sin(tau*440*t); l = s; r = s"}]}
  It gives l and r for each time t, under 1. math_code goes beside synth, never inside it, and needs duration_s."#,
    usage: r#"{"op":"audio","bpm":120,"tracks":[{"synth":{"engine":"karplus"},"pattern":"C4:1 E4:1 [C4,E4,G4]:2"}]} or {"op":"audio","duration_s":2,"tracks":[{"synth":{"engine":"math"},"math_code":"s = 0.5*sin(tau*440*t); l = s; r = s"}]}"#,
    words: &[
        "sound", "sonido", "suena", "suene", "melody", "melodía", "melodia", "chord", "acorde", "tone", "tono", "bpm", "beats per",
        "song", "canción", "cancion", "drum", "batería", "bateria", "percusión", "music", "música", "musica", "audio", "wav",
        "arpegg", "arpegi", "play ", "toca ", "notes ", "notas ", "tune", "siren", "sirena", "guitar", "piano",
    ],
};

const SOLID: Card = Card {
    id: "solid",
    name: "CGRM-3D",
    ops: &["model3d"],
    guide: r#"Builds a solid and measures its volume, mass and size. Everything in mm, y is up, and each shape is centered on its place.
- {"op":"model3d","material":"pla","root":{"op":"subtract","children":[{"op":"box","size":[40,10,20]},{"op":"cylinder","radius":3,"height":12}]}}
- Shapes: box size [x,y,z]; sphere radius; cylinder radius, height (along y); cone radius_bottom, radius_top, height; torus major_radius, minor_radius; capsule and hex_prism radius, height. Move them with translate [x,y,z], turn them with rotate_deg [x,y,z].
- union, subtract (the first minus the others) and intersect take children. polar_array (count, array_radius) and linear_array (count, step [x,y,z]) repeat one child.
- Several pieces: "parts":[{"name":"base","material":"steel_304","root":{...}}] in place of root.
- material: pla, petg, abs, aluminum_6061, steel_304, titanium_ti64, copper, brass, carbon_fiber, oak_wood, glass, silicon.
- Give radius, never diameter. A hole goes a little past the piece."#,
    usage: r#"{"op":"model3d","material":"pla","root":{"op":"subtract","children":[{"op":"box","size":[40,10,20]},{"op":"cylinder","radius":3,"height":12}]}}"#,
    words: &[
        "3d", "3-d", "print", "imprim", " mm", "solid", "sólido", "solido", " cad", ".stl", "bracket", "washer", "arandela",
        "model a ", "model of a", "modela ", "modelo de un", "flange", "brida", "gear", "engranaje", "a part ", "una pieza", "piezas",
    ],
};

const PICTURE: Card = Card {
    id: "picture",
    name: "CGRM-Inverse",
    ops: &["decompose"],
    guide: r#"A picture is attached. You can't see it: this command measures its shapes, colors and places.
- {"op":"decompose"}"#,
    usage: r#"{"op":"decompose"}"#,
    words: &[],
};

fn matches(card: &Card, prompt: &str) -> bool {
    let low = prompt.to_lowercase();
    card.words.iter().any(|w| low.contains(w))
}

/// The fields of the engine: the command without what only Lab reads.
fn request(command: &Value) -> Value {
    let mut fields = command.as_object().cloned().unwrap_or_default();
    fields.remove("op");
    Value::Object(fields)
}

fn refusal(card: &Card, error: String) -> Refusal {
    let error = if error.chars().count() > MAX_ERROR { error.chars().take(MAX_ERROR).chain("...".chars()).collect() } else { error };
    Refusal { error, usage: Some(card.usage) }
}

/// Only the window of Lab reads the view.
fn answer(card: &Card, mut result: Map<String, Value>, warnings: &[String]) -> Answer {
    let tone = if warnings.is_empty() { Tone::Holds } else { Tone::Unknown };
    if !warnings.is_empty() {
        result.insert("warnings".into(), json!(warnings));
    }
    let view = View {
        pack: card.id,
        verdict: "measured",
        says: "Measured.",
        detail: None,
        tone,
        fields: Vec::new(),
        values: Vec::new(),
        steps: Vec::new(),
        table: None,
        sha256: String::new(),
    };
    Answer { result: Value::Object(result), view }
}

fn object(value: Value) -> Map<String, Value> {
    value.as_object().cloned().unwrap_or_default()
}

fn rounded(v: f64) -> f64 {
    // Four figures: the engines are good to about 1%.
    if v == 0.0 || !v.is_finite() {
        return 0.0;
    }
    let scale = 10f64.powi(3 - v.abs().log10().floor() as i32);
    (v * scale).round() / scale
}

macro_rules! described_by {
    ($card:ident) => {
        fn id(&self) -> &'static str {
            $card.id
        }
        fn name(&self) -> &'static str {
            $card.name
        }
        fn ops(&self) -> &'static [&'static str] {
            $card.ops
        }
        fn guide(&self, _: &str) -> String {
            $card.guide.into()
        }
    };
}

pub struct AudioPack;

impl Backpack for AudioPack {
    described_by!(AUDIO);

    fn matches(&self, prompt: &str) -> bool {
        matches(&AUDIO, prompt)
    }

    fn run(&self, command: &Value) -> Result<Answer, Refusal> {
        let refuse = |e: String| refusal(&AUDIO, e);
        let spec: cgrm_audio::AudioSpec = serde_json::from_value(request(command)).map_err(|e| refuse(e.to_string()))?;
        let d = cgrm_audio::render_audio(&spec).map_err(refuse)?.diagnostics;
        let mut warnings = Vec::new();
        if d.clipped_samples > 0 {
            warnings.push("The wave was cut: the formula goes over 1. Lower its amplitude.".to_string());
        }
        if d.silence_pct > 99.0 {
            warnings.push("Nothing sounds.".to_string());
        }
        if d.dc_offset_warning {
            warnings.push("The wave isn't centered on zero.".to_string());
        }
        let result = json!({
            "ok": true,
            "kind": "audio",
            "duration": {"value": d.duration_s, "unit": "s"},
            "strongest_frequency": {"value": d.dominant_freq_hz, "unit": "Hz"},
            "strongest_frequencies_hz": d.top_peaks_hz,
            "tracks": d.tracks_rendered,
        });
        Ok(answer(&AUDIO, object(result), &warnings))
    }
}

pub struct SolidPack;

impl Backpack for SolidPack {
    described_by!(SOLID);

    fn matches(&self, prompt: &str) -> bool {
        matches(&SOLID, prompt)
    }

    fn run(&self, command: &Value) -> Result<Answer, Refusal> {
        let refuse = |e: String| refusal(&SOLID, e);
        let spec: cgrm_3d::Scene3DSpec = serde_json::from_value(request(command)).map_err(|e| refuse(e.to_string()))?;
        let d = cgrm_3d::build_scene(&spec, false).map_err(refuse)?.mesh.diagnostics;
        let mut result = object(json!({
            "ok": true,
            "kind": "model3d",
            "volume": {"value": rounded(d.volume_cm3), "unit": "cm^3"},
            "mass": {"value": rounded(d.estimated_mass_g), "unit": "g"},
            "size_mm": d.dimensions_mm.map(rounded),
            "separate_pieces": d.connected_components,
            "watertight": d.watertight,
        }));
        match &d.assembly {
            None => {
                result.insert("material".into(), json!(d.material_name));
            }
            Some(a) => {
                let mass = |p: &cgrm_3d::PartSummary| json!({"name": p.name, "material": p.material.name, "mass_g": rounded(p.mass_g)});
                result.insert("parts".into(), a.parts.iter().map(mass).collect());
                let pair = |i: &cgrm_3d::PairInteraction| {
                    json!({"between": [i.part_a, i.part_b], "status": i.status.to_lowercase(), "gap_mm": rounded(i.min_signed_gap_mm)})
                };
                result.insert("contacts".into(), a.interactions.iter().map(pair).collect());
                result.insert("stands_without_falling".into(), json!(a.tipping_stable));
            }
        }
        let mut warnings = d.warnings.clone();
        warnings.dedup();
        Ok(answer(&SOLID, result, &warnings))
    }
}

/// The picture is the request, so the backpack holds it.
pub struct PicturePack(pub Mutex<Option<Vec<u8>>>);

impl Backpack for PicturePack {
    described_by!(PICTURE);

    fn matches(&self, _: &str) -> bool {
        self.0.lock().unwrap().is_some()
    }

    fn run(&self, command: &Value) -> Result<Answer, Refusal> {
        let refuse = |e: String| refusal(&PICTURE, e);
        if let Some(field) = object(request(command)).keys().next() {
            return Err(refuse(format!("Unknown field '{field}'. The command takes none: the attached picture is the request.")));
        }
        let png = self.0.lock().unwrap().clone().ok_or_else(|| refuse("No picture is attached.".into()))?;
        let image = cgrm_inverse::image_io::load_png_bytes(&png).map_err(refuse)?;
        let r = cgrm_inverse::analyze_image(&image, "picture", 320, 48, false).map_err(refuse)?.report;
        let regions = r.semantic.regions.iter().map(|g| {
            let mut one = object(json!({
                "shape": g.shape_class, "color": g.color, "x": rounded(g.cx), "y": rounded(g.cy),
                "radius": rounded(g.major_radius), "area_pct": rounded(g.area_pct),
            }));
            if g.shape_class != "circle_disc" && g.shape_class != "ring" {
                one.insert("short_radius".into(), json!(rounded(g.minor_radius)));
                one.insert("angle_deg".into(), json!(rounded(g.angle_deg)));
            }
            if g.inner_radius > 0.0 {
                one.insert("inner_radius".into(), json!(rounded(g.inner_radius)));
            }
            Value::Object(one)
        });
        let result = json!({
            "ok": true,
            "kind": "decompose",
            "background": r.semantic.background_hex,
            "shapes": regions.collect::<Vec<_>>(),
            "relations": r.semantic.relations,
            "occlusions": r.semantic.occlusions,
            "notes": ["The center is (0,0) and 1 is half the height; x to the right, y down."],
        });
        Ok(answer(&PICTURE, object(result), &r.warnings))
    }
}
