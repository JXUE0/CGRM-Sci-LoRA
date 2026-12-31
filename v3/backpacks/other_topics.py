"""Questions for the rest of the backpacks: sound, 3D pieces, drawings and attached pictures. See logic_topics.py."""
from __future__ import annotations

import itertools
import math
import random

from logic_topics import capital, listed, pick
from solve import DENSITY, box, capsule, cone, cylinder, hexagon, notes, pitch, sphere, torus

Rng = random.Random


def number(value: float, lang: str, digits: int = 4) -> str:
    text = f"{value:.{digits}g}"
    text = f"{float(text):f}".rstrip("0").rstrip(".") if "e" in text else text
    return text if lang == "en" else text.replace(".", ",")


# --- sound -----------------------------------------------------------------------------------------------------------------------

# As Lab's guide names them. It says nothing of the waveforms of a synthesizer.
VOICES = [("karplus", ["a guitar", "a harp", "a plucked string"], ["una guitarra", "un arpa", "una cuerda pulsada"]), ("fm", ["a piano", "bells", "an electric piano"], ["un piano", "campanas", "un piano eléctrico"]),
          ("subtractive", ["strings", "a synth bass"], ["cuerdas", "un bajo de sintetizador"])]
SPANISH = {"C": "do", "D": "re", "E": "mi", "F": "fa", "G": "sol", "A": "la", "B": "si"}
SCALE = {"major": [0, 2, 4, 5, 7, 9, 11], "minor": [0, 2, 3, 5, 7, 8, 10]}
CHORDS = {"major": ([0, 4, 7], "major", "mayor"), "minor": ([0, 3, 7], "minor", "menor"), "diminished": ([0, 3, 6], "diminished", "disminuido"), "seventh": ([0, 4, 7, 10], "dominant seventh", "de séptima dominante")}
KEYS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
DRUMS = {"kick": "bombo", "snare": "caja", "hihat": "charles", "clap": "palmada", "timpani": "timbal"}
BEATS = {"en": {0.25: "a quarter of a beat", 0.5: "half a beat", 1: "one beat", 1.5: "a beat and a half", 2: "two beats", 3: "three beats", 4: "four beats"},
         "es": {0.25: "un cuarto de tiempo", 0.5: "medio tiempo", 1: "un tiempo", 1.5: "un tiempo y medio", 2: "dos tiempos", 3: "tres tiempos", 4: "cuatro tiempos"}}


def named(step: int) -> str:
    return f"{KEYS[step % 12]}{step // 12 - 1}"


def spoken(name: str, lang: str, rng: Rng) -> str:
    if lang == "en" or rng.random() < 0.5:
        return name
    sharp = " sostenido" if "#" in name else ""
    return f"{SPANISH[name[0]]}{sharp} {name[-1]}"


def beats(b: float) -> str:
    return f"{b:g}"


def heard(results: list[dict], lang: str, pitch_too: bool = False) -> str:
    r = results[-1]
    en = lang == "en"
    file, end = number(r["duration"]["value"], lang), r.get("last_note_ends")
    text = f"Done: it lasts {file} s." if en else f"Hecho: dura {file} s."
    if end and end["value"] < r["duration"]["value"]:
        until = number(end["value"], lang)
        text = f"Done: the last note ends at {until} s, and the sound fades out until {file} s." if en else f"Hecho: la última nota termina a los {until} s y el sonido se apaga hasta los {file} s."
    if pitch_too and (peak := r.get("strongest_frequency")):
        hz = number(peak["value"], lang)
        text += f" The strongest frequency measured is {hz} Hz." if en else f" La frecuencia más fuerte medida es de {hz} Hz."
    return text


def tune(rng: Rng, lang: str) -> dict:
    en = lang == "en"
    engine, names_en, names_es = rng.choice(VOICES)
    voice = rng.choice(names_en if en else names_es)
    bpm = rng.choice([60, 66, 72, 76, 84, 88, 92, 96, 104, 108, 116, 126, 132, 144])
    root, scale = rng.randint(48, 67), rng.choice(list(SCALE.values()))
    kind = rng.choice(["same", "same", "each", "chord", "progression", "rest", "two"])
    line = [named(root + scale[k % 7] + 12 * (k // 7)) for k in (rng.randint(0, 9) for _ in range(rng.randint(3, 6)))]
    tail = pick(rng, f" at {bpm} bpm", f", tempo {bpm} bpm") if en else pick(rng, f" a {bpm} bpm", f", a {bpm} pulsos por minuto")
    tracks = None
    if kind == "same":
        b = rng.choice([0.5, 1, 1.5, 2])
        pattern = " ".join(f"{n}:{beats(b)}" for n in line)
        said = listed([spoken(n, lang, rng) for n in line], lang)
        question = pick(rng, f"Write a short melody for {voice}: {said}, {BEATS[lang][b]} each{tail}.", f"With {voice}, let me hear {said}. Each note takes {BEATS[lang][b]}{tail}.", f"I want this tune on {voice}{tail}: {said}, all of {BEATS[lang][b]}.") if en else pick(rng,
                        f"Haz una melodía corta para {voice}: {said}, con {BEATS[lang][b]} por nota{tail}.", f"Con {voice}, quiero oír las notas {said}. Cada una dura {BEATS[lang][b]}{tail}.", f"Quiero esta melodía con {voice}{tail}: {said}, todas de {BEATS[lang][b]}.")
    elif kind in ("each", "rest"):
        lengths = [rng.choice([0.5, 1, 1, 2]) for _ in line]
        parts = [(n, b) for n, b in zip(line, lengths)]
        if kind == "rest":
            parts.insert(rng.randint(1, len(parts) - 1), ("~", rng.choice([0.5, 1])))
        pattern = " ".join(f"{n}:{beats(b)}" for n, b in parts)
        said = "; ".join(f"{('a rest' if en else 'silencio') if n == '~' else spoken(n, lang, rng)} {'for' if en else 'de'} {BEATS[lang][b]}" for n, b in parts)
        question = f"Make this melody with {voice}{tail}: {said}." if en else f"Crea esta melodía con {voice}{tail}: {said}."
    elif kind == "chord":
        name, (steps, w_en, w_es) = rng.choice(list(CHORDS.items()))
        b, tones = rng.choice([2, 3, 4]), [named(root + s) for s in steps]
        pattern = f"[{','.join(tones)}]:{beats(b)}"
        question = pick(rng, f"I'd like to hear a {KEYS[root % 12]} {w_en} chord ({', '.join(tones)}) on {voice}, {BEATS[lang][b]} long{tail}.", f"Give me the chord {'-'.join(tones)} with {voice}, held for {BEATS[lang][b]}{tail}.") if en else pick(rng,
                        f"Quiero escuchar el acorde de {SPANISH[KEYS[root % 12][0]]}{' sostenido' if '#' in KEYS[root % 12] else ''} {w_es} ({', '.join(tones)}) con {voice}, de {BEATS[lang][b]}{tail}.", f"Dame el acorde {'-'.join(tones)} con {voice}, mantenido {BEATS[lang][b]}{tail}.")
    elif kind == "progression":
        b = rng.choice([1, 2, 4])
        chords = [[named(root + s + t) for t in rng.choice([[0, 4, 7], [0, 3, 7]])] for s in rng.sample([0, 5, 7, 9, 2], 3)]
        pattern = " ".join(f"[{','.join(c)}]:{beats(b)}" for c in chords)
        said = "; ".join("+".join(c) for c in chords)
        question = f"Chord progression on {voice}, {BEATS[lang][b]} per chord{tail}: {said}." if en else f"Progresión de acordes con {voice}, {BEATS[lang][b]} por acorde{tail}: {said}."
    else:
        low = named(root - 12)
        b = len(line)
        pattern = " ".join(f"{n}:1" for n in line)
        tracks = [{"name": "bass" if en else "bajo", "engine": "subtractive", "pattern": f"{low}:{b}"}, {"name": "melody" if en else "melodía", "engine": engine, "pattern": pattern}]
        question = (f"Two parts at once{tail}. A synth bass holds {low} for {b} beats. Meanwhile {voice} plays {listed(line, lang)}, one beat each." if en
                    else f"Dos voces a la vez{tail}. Un bajo de sintetizador mantiene {low} durante {b} tiempos. Mientras, {voice} toca {listed(line, lang)}, un tiempo cada nota.")
    title = {"chord": ("Chord", "Acorde"), "progression": ("Chords", "Acordes"), "two": ("Two parts", "Dos voces")}.get(kind, ("Melody", "Melodía"))[not en]
    command = {"op": "audio", "title": title, "bpm": bpm, **({"tracks": tracks} if tracks else {"engine": engine, "pattern": pattern})}
    want = {"pack": "audio", "notes": notes(command), "engine": sorted({t.get("engine") for t in command.get("tracks", [command])})}
    return {"question": question, "commands": [command], "answer": want, "say": lambda r: heard(r, lang)}


def drums(rng: Rng, lang: str) -> dict:
    en = lang == "en"
    bpm, b = rng.choice([70, 85, 95, 105, 115, 125, 135, 150]), rng.choice([0.25, 0.5, 1])
    bar = [rng.choice(["kick", "snare", "hihat", "hihat", "clap", "timpani", "~"]) for _ in range(rng.choice([4, 6, 8]))]
    bar[0] = "kick"
    times = rng.choice([1, 2])
    said = ", ".join(("rest" if en else "silencio") if d == "~" else d if en else DRUMS[d] for d in bar)
    again = (" Play it twice." if en else " Repítelo dos veces.") if times == 2 else ""
    question = pick(rng, f"Program a drum loop at {bpm} bpm with {BEATS[lang][b]} per step: {said}.{again}", f"Drums, {bpm} bpm, each step {BEATS[lang][b]}: {said}.{again}") if en else pick(rng,
                    f"Programa un ritmo de batería a {bpm} bpm, con {BEATS[lang][b]} por paso: {said}.{again}", f"Batería, {bpm} bpm, cada paso {BEATS[lang][b]}: {said}.{again}")
    command = {"op": "audio", "title": "Drums" if en else "Batería", "bpm": bpm, "engine": "percussion", "pattern": " ".join(f"{d}:{beats(b)}" for d in bar * times)}
    return {"question": question, "commands": [command], "answer": {"pack": "audio", "notes": notes(command), "engine": ["percussion"]}, "say": lambda r: heard(r, lang)}


def waves(rng: Rng, lang: str) -> dict:
    en = lang == "en"
    seconds, f = rng.choice([1, 1.5, 2, 3, 4, 5]), rng.choice([rng.randint(110, 1200), rng.randint(12, 90) * 10])
    shown = number(seconds, lang)
    kind = rng.choice(["pure", "pure", "beats", "fade", "harmonics", "stereo", "tremolo"])
    long = f"{shown} seconds" if en else f"{shown} segundos"
    if seconds == 1:
        long = "1 second" if en else "1 segundo"
    peaks = [f]
    if kind == "pure":
        code = f"s = 0.5*sin(tau*{f}*t); l = s; r = s"
        question = pick(rng, f"Generate a sine tone of {f} Hz, {long} long.", f"I need a test tone: {f} Hz, pure sine, {long}.", f"What does {f} Hz sound like? Give me {long} of it.") if en else pick(rng,
                        f"Crea un tono senoidal de {f} Hz que dure {long}.", f"Necesito un tono de prueba: {f} Hz, seno puro, {long}.", f"¿Cómo suena una frecuencia de {f} Hz? Dame {long}.")
    elif kind == "beats":
        g, seconds = f + rng.choice([2, 3, 4, 5, 8]), max(seconds, 3)
        long = f"{seconds} {'seconds' if en else 'segundos'}"
        code, peaks = f"s = 0.4*(sin(tau*{f}*t) + sin(tau*{g}*t)); l = s; r = s", [f]
        question = f"Two tones at the same time, {f} Hz and {g} Hz, for {long}. I want to hear how they beat." if en else f"Dos tonos a la vez, de {f} Hz y {g} Hz, durante {long}. Quiero oír las pulsaciones del sonido."
    elif kind == "fade":
        rate = rng.choice([1, 1.5, 3, 4])
        code = f"s = 0.6*sin(tau*{f}*t)*exp(-{rate:g}*t); l = s; r = s"
        question = f"Make a {f} Hz tone that dies away as exp(-{rate:g}t), {long} in total." if en else f"Haz un tono de {f} Hz que se apague como exp(-{rate:g}t), {long} en total."
    elif kind == "harmonics":
        f = rng.randint(110, 400)
        code, peaks = f"s = 0.4*sin(tau*{f}*t) + 0.2*sin(tau*{2 * f}*t) + 0.1*sin(tau*{3 * f}*t); l = s; r = s", [f]
        question = (f"A sound with a fundamental of {f} Hz at 0.4 and its next two harmonics at 0.2 and 0.1, lasting {long}." if en else f"Un sonido con la fundamental de {f} Hz a 0,4 y los dos armónicos siguientes a 0,2 y 0,1, que dure {long}.")
    elif kind == "stereo":
        g = f + rng.choice([100, 150, 220])
        code, peaks = f"l = 0.5*sin(tau*{f}*t); r = 0.5*sin(tau*{g}*t)", [f, g]
        question = f"Stereo test tone: {f} Hz on the left and {g} Hz on the right, {long}." if en else f"Tono de prueba en estéreo: {f} Hz a la izquierda y {g} Hz a la derecha, {long}."
    else:
        rate = rng.choice([3, 4, 5, 6])
        code = f"s = 0.5*sin(tau*{f}*t)*(0.7 + 0.3*sin(tau*{rate}*t)); l = s; r = s"
        question = f"A {f} Hz tone with a tremolo of {rate} Hz (its volume goes up and down), {long} long." if en else f"Un tono de {f} Hz con un trémolo de {rate} Hz (el volumen sube y baja), de {long}."
    title = {"pure": ("Tone", "Tono"), "beats": ("Two tones", "Dos tonos"), "fade": ("Fading tone", "Tono que se apaga"), "harmonics": ("Harmonics", "Armónicos"), "stereo": ("Stereo test", "Prueba en estéreo"), "tremolo": ("Tremolo", "Trémolo")}[kind][not en]
    command = {"op": "audio", "title": title, "duration_s": seconds, "math_code": code}
    return {"question": question, "commands": [command], "answer": {"pack": "audio", "duration": seconds, "heard": peaks}, "say": lambda r: heard(r, lang, pitch_too=True)}


# --- 3D pieces -------------------------------------------------------------------------------------------------------------------------

MATERIALS = {"pla": ("PLA", "PLA"), "petg": ("PETG", "PETG"), "abs": ("ABS", "ABS"), "aluminum_6061": ("aluminum", "aluminio"), "steel_304": ("stainless steel", "acero inoxidable"), "titanium_ti64": ("titanium", "titanio"),
             "copper": ("copper", "cobre"), "brass": ("brass", "latón"), "carbon_fiber": ("carbon fiber", "fibra de carbono"), "oak_wood": ("oak", "roble"), "glass": ("glass", "vidrio"), "silicon": ("silicon", "silicio")}


def solids(rng: Rng, lang: str) -> dict:
    en = lang == "en"
    r = lambda a, b: rng.randint(a, b)

    def s(op: str, **m) -> dict:
        # Lab's guide gives the width of a ball and of a cylinder.
        if op in ("sphere", "cylinder"):
            m = {"diameter": 2 * m.pop("radius"), **m}
        return {"op": op, **m}
    cm = rng.random() < 0.2
    material = rng.choice(list(MATERIALS))
    stuff = MATERIALS[material][not en]
    size = None

    def mm(v: float) -> str:
        return f"{number(v / 10, lang)} cm" if cm else f"{number(v, lang)} mm"
    wide = rng.random() < 0.6  # the question gives the diameter

    def across(radius: float) -> str:
        if wide:
            return f"{mm(2 * radius)} in diameter" if en else f"{mm(2 * radius)} de diámetro"
        return f"{mm(radius)} in radius" if en else f"{mm(radius)} de radio"
    kind = rng.choice(["box", "ball", "rod", "tube", "cone", "frustum", "ring", "capsule", "hex", "plate", "plate4", "flange", "washer", "row", "step", "half", "cube_hole"])
    if kind == "box":
        x, y, z = r(15, 90), r(8, 60), r(15, 90)
        root, volume, size = s("box", size=[x, y, z]), box(x, y, z), [x, y, z]
        what = (f"a block of {mm(x)} by {mm(y)} by {mm(z)}", f"un bloque de {mm(x)} por {mm(y)} por {mm(z)}")
    elif kind == "ball":
        a = r(6, 40)
        root, volume, size = s("sphere", radius=a), sphere(a), [2 * a] * 3
        what = (f"a ball {across(a)}", f"una bola de {across(a)}")
    elif kind == "rod":
        a, h = r(6, 25), r(20, 90)
        root, volume, size = s("cylinder", radius=a, height=h), cylinder(a, h), [2 * a, h, 2 * a]
        what = (f"a round bar {across(a)} and {mm(h)} long", f"una barra redonda de {across(a)} y {mm(h)} de largo")
    elif kind == "tube":
        a, h = r(14, 30), r(25, 70)
        b = a - r(5, 7)
        root, volume, size = s("subtract", children=[s("cylinder", radius=a, height=h), s("cylinder", radius=b, height=h + 2)]), cylinder(a, h) - cylinder(b, h), [2 * a, h, 2 * a]
        what = (f"a tube {mm(h)} long, {mm(2 * a)} in outer diameter and {mm(2 * b)} in inner diameter", f"un tubo de {mm(h)} de largo, que mide {mm(2 * a)} por fuera y {mm(2 * b)} por dentro")
    elif kind == "cone":
        a, h = r(12, 35), r(20, 70)
        root, volume, size = s("cone", radius_bottom=a, radius_top=0, height=h), cone(a, 0, h), [2 * a, h, 2 * a]
        what = (f"a pointed cone with a base {across(a)} and {mm(h)} high", f"un cono en punta con la base de {across(a)} y {mm(h)} de alto")
    elif kind == "frustum":
        a, h = r(18, 35), r(20, 60)
        b = a - r(5, 10)
        root, volume, size = s("cone", radius_bottom=a, radius_top=b, height=h), cone(a, b, h), [2 * a, h, 2 * a]
        what = (f"a truncated cone {mm(h)} high, with a radius of {mm(a)} below and {mm(b)} above", f"un cono truncado de {mm(h)} de alto, con {mm(a)} de radio abajo y {mm(b)} arriba")
    elif kind == "ring":
        b = r(6, 10)
        a = b * 2 + r(4, 15)
        root, volume, size = s("torus", major_radius=a, minor_radius=b), torus(a, b), [2 * (a + b), 2 * b, 2 * (a + b)]
        what = (f"a torus: {mm(a)} from its center to the middle of the tube, and a tube {across(b)}", f"un toro: {mm(a)} del centro a la mitad del tubo, y un tubo de {across(b)}")
    elif kind == "capsule":
        a, h = r(6, 15), r(15, 50)
        root, volume, size = s("capsule", radius=a, height=h), capsule(a, h), [2 * a, h + 2 * a, 2 * a]
        what = (f"a capsule: a cylinder {across(a)} and {mm(h)} high, closed with a half sphere at each end", f"una cápsula: un cilindro de {across(a)} y {mm(h)} de alto, cerrado con media esfera en cada punta")
    elif kind == "hex":
        a, h = r(8, 25), r(15, 60)
        root, volume = s("hex_prism", radius=a, height=h), hexagon(a, h)
        what = (f"a hexagonal prism {mm(h)} long and {mm(2 * a)} across flats", f"un prisma hexagonal de {mm(h)} de largo y {mm(2 * a)} entre caras planas")
    elif kind == "plate":
        x, z, h, a = r(40, 90), r(40, 90), r(8, 14), r(5, 15)
        root, volume, size = s("subtract", children=[s("box", size=[x, h, z]), s("cylinder", radius=a, height=h + 2)]), box(x, h, z) - cylinder(a, h), [x, h, z]
        what = (f"a plate of {mm(x)} by {mm(z)} and {mm(h)} thick, with a hole {across(a)} through its center", f"una placa de {mm(x)} por {mm(z)} y {mm(h)} de grueso, con un agujero de {across(a)} que la atraviesa por el centro")
    elif kind == "plate4":
        x, z, h, a, edge = r(60, 90), r(60, 90), r(9, 14), r(4, 6), r(10, 14)
        holes = [s("cylinder", radius=a, height=h + 2, translate=[i * (x / 2 - edge), 0, k * (z / 2 - edge)]) for i, k in itertools.product((1, -1), repeat=2)]
        root, volume, size = s("subtract", children=[s("box", size=[x, h, z]), *holes]), box(x, h, z) - 4 * cylinder(a, h), [x, h, z]
        what = (f"a plate of {mm(x)} by {mm(z)} by {mm(h)} with four holes {across(a)}, one near each corner, their centers {mm(edge)} from the edges", f"una placa de {mm(x)} por {mm(z)} por {mm(h)} con cuatro agujeros de {across(a)}, uno cerca de cada esquina, con el centro a {mm(edge)} de los bordes")
    elif kind == "flange":
        a, h, n, b = r(35, 45), r(9, 14), rng.choice([3, 4, 5, 6, 8]), r(4, 5)
        at = a - 2 * b - 2
        root = s("subtract", children=[s("cylinder", radius=a, height=h), s("polar_array", count=n, array_radius=at, children=[s("cylinder", radius=b, height=h + 2)])])
        volume, size = cylinder(a, h) - n * cylinder(b, h), [2 * a, h, 2 * a]
        what = (f"a round flange {across(a)} and {mm(h)} thick, with {n} holes {across(b)} evenly spaced on a circle of {mm(at)} radius", f"una brida redonda de {across(a)} y {mm(h)} de grueso, con {n} agujeros de {across(b)} repartidos en un círculo de {mm(at)} de radio")
    elif kind == "washer":
        a, h = r(16, 30), r(5, 8)
        b = r(5, a - 8)
        root, volume, size = s("subtract", children=[s("cylinder", radius=a, height=h), s("cylinder", radius=b, height=h + 2)]), cylinder(a, h) - cylinder(b, h), [2 * a, h, 2 * a]
        what = (f"a washer with an outer radius of {mm(a)}, a hole {across(b)} and {mm(h)} of thickness", f"una arandela de {mm(a)} de radio exterior, con un agujero de {across(b)} y {mm(h)} de espesor")
    elif kind == "row":
        n, a, gap, h = rng.choice([3, 4, 5]), r(5, 9), r(6, 12), r(15, 40)
        step = 2 * a + gap
        base = step * (n - 1) + 2 * a + 10
        root = s("union", children=[s("box", size=[base, 8, 2 * a + 10]), s("linear_array", count=n, step=[step, 0, 0], children=[s("cylinder", radius=a, height=h, translate=[0, 4 + h / 2, 0])])])
        volume, size = box(base, 8, 2 * a + 10) + n * cylinder(a, h), [base, 8 + h, 2 * a + 10]
        what = (f"a base of {mm(base)} by {mm(8)} by {mm(2 * a + 10)} with {n} round pegs on top in a row, each {across(a)} and {mm(h)} high, {mm(step)} between centers", f"una base de {mm(base)} por {mm(8)} por {mm(2 * a + 10)} con {n} clavijas redondas encima en fila, cada una de {across(a)} y {mm(h)} de alto, a {mm(step)} entre centros")
    elif kind == "step":
        x, h1, h2 = r(40, 70), r(10, 25), r(10, 25)
        y = x - r(12, 25)
        root = s("union", children=[s("box", size=[x, h1, x]), s("box", size=[y, h2, y], translate=[0, (h1 + h2) / 2, 0])])
        volume, size = box(x, h1, x) + box(y, h2, y), [x, h1 + h2, x]
        what = (f"a stepped base: a square slab of {mm(x)} and {mm(h1)} high, and centered on it another of {mm(y)} and {mm(h2)} high", f"una base escalonada: una losa cuadrada de {mm(x)} y {mm(h1)} de alto, y centrada encima otra de {mm(y)} y {mm(h2)} de alto")
    elif kind == "half":
        a = r(12, 35)
        root, volume, size = s("intersect", children=[s("sphere", radius=a), s("box", size=[2 * a + 4, 2 * a, 2 * a + 4], translate=[0, a, 0])]), sphere(a) / 2, [2 * a, a, 2 * a]
        what = (f"a solid half sphere {across(a)}", f"una semiesfera maciza de {across(a)}")
    else:
        x = r(30, 70)
        a = r(5, x // 4)
        root, volume, size = s("subtract", children=[s("box", size=[x, x, x]), s("sphere", radius=a)]), x ** 3 - sphere(a), [x, x, x]
        what = (f"a cube with a side of {mm(x)} and a spherical hollow {across(a)} in its center", f"un cubo de {mm(x)} de lado con un hueco esférico de {across(a)} en el centro")
    what = what[not en]
    question = pick(rng, f"Model {what}, in {stuff}. How much does it weigh?", f"I'm going to make {what}. If it's {stuff}, what are its volume and its mass?", f"3D piece in {stuff}: {what}. Tell me the mass.",
                    f"Build {what} out of {stuff} and measure the solid.") if en else pick(rng, f"Modela {what}, en {stuff}. ¿Cuánto pesa?", f"Voy a hacer {what}. Si es de {stuff}, ¿qué volumen y qué masa tiene el sólido?", f"Pieza 3D de {stuff}: {what}. Dime la masa.",
                    f"Construye {what} con {stuff} y mide el sólido.")
    title = {"box": ("Block", "Bloque"), "ball": ("Ball", "Bola"), "rod": ("Bar", "Barra"), "tube": ("Tube", "Tubo"), "cone": ("Cone", "Cono"), "frustum": ("Truncated cone", "Cono truncado"), "ring": ("Torus", "Toro"),
             "capsule": ("Capsule", "Cápsula"), "hex": ("Hexagonal prism", "Prisma hexagonal"), "plate": ("Plate", "Placa"), "plate4": ("Plate", "Placa"), "flange": ("Flange", "Brida"), "washer": ("Washer", "Arandela"),
             "row": ("Base with pegs", "Base con clavijas"), "step": ("Stepped base", "Base escalonada"), "half": ("Half sphere", "Semiesfera"), "cube_hole": ("Hollow cube", "Cubo hueco")}[kind][not en]
    command = {"op": "solid", "title": title, "material": material, "root": root}
    want = {"pack": "solid", "volume_cm3": volume / 1000, "mass_g": volume / 1000 * DENSITY[material], **({"size_mm": size} if size else {})}

    def say(results: list[dict]) -> str:
        m = results[-1]
        dims = " × ".join(number(v, lang) for v in m["size_xyz"]["value"])
        v, g = number(m["volume"]["value"], lang), number(m["mass"]["value"], lang)
        text = (pick(rng, f"In {stuff} it weighs {g} g. Its volume is {v} cm³ and it measures {dims} mm.", f"{g} g of {stuff}: {v} cm³, in a piece of {dims} mm.") if en
                else pick(rng, f"En {stuff} pesa {g} g. Tiene un volumen de {v} cm³ y mide {dims} mm.", f"{g} g de {stuff}: {v} cm³, en una pieza de {dims} mm."))
        if any(w.startswith("The files ") for w in m["warnings"]):
            text += " The files to print it are a little rougher at its edges or tip; a higher resolution fixes that." if en else " Los archivos para imprimirla son algo más toscos en los bordes o en la punta; con más resolución se arregla."
        return text
    return {"question": question, "commands": [command], "answer": want, "say": say}


def pieces(rng: Rng, lang: str) -> dict:
    """Two pieces, and whether they touch."""
    en = lang == "en"
    r = rng.randint
    m1, m2 = rng.sample(list(MATERIALS), 2)
    n1, n2 = MATERIALS[m1][not en], MATERIALS[m2][not en]
    x, h, a = r(35, 70), r(10, 25), r(8, 15)
    gap = rng.choice([0, 0, 0, r(2, 9)])
    if rng.random() < 0.5:
        tall = r(15, 40)
        top, volume = {"op": "cylinder", "diameter": 2 * a, "height": tall, "translate": [0, h / 2 + gap + tall / 2, 0]}, cylinder(a, tall)
        what = (f"a {n2} cylinder of {a} mm radius and {tall} mm high", f"un cilindro de {n2} de {a} mm de radio y {tall} mm de alto")[not en]
    else:
        top, volume = {"op": "sphere", "diameter": 2 * a, "translate": [0, h / 2 + gap + a, 0]}, sphere(a)
        what = (f"a {n2} ball of {a} mm radius", f"una bola de {n2} de {a} mm de radio")[not en]
    where = (f"resting on its center" if not gap else f"held {gap} mm above its center") if en else ("apoyado encima, en el centro" if not gap else f"suspendido {gap} mm por encima del centro")
    if not en and what.startswith("una"):
        where = where.replace("apoyado", "apoyada").replace("suspendido", "suspendida")
    question = (f"Two pieces: a {n1} slab of {x} by {h} by {x} mm, {h} mm being its height, and {what} {where}. Do the pieces touch, and what do they weigh together?" if en
                else f"Dos piezas: una losa de {n1} de {x} por {h} por {x} mm, con {h} mm de alto, y {what} {where}. ¿Se tocan las piezas? ¿Cuánto pesan juntas?")
    command = {"op": "solid", "title": "Two pieces" if en else "Dos piezas", "parts": [{"name": "slab" if en else "losa", "material": m1, "root": {"op": "box", "size": [x, h, x]}}, {"name": "top" if en else "pieza", "material": m2, "root": top}]}
    mass = box(x, h, x) / 1000 * DENSITY[m1] + volume / 1000 * DENSITY[m2]
    want = {"pack": "solid", "volume_cm3": (box(x, h, x) + volume) / 1000, "mass_g": mass, "contact": "clearance" if gap else "touching", **({"gap_mm": gap} if gap else {})}

    def say(results: list[dict]) -> str:
        m = results[-1]
        g, c = number(m["mass"]["value"], lang), m["contacts"][0]
        if c["contact"] == "touching":
            return f"Yes, they touch. Together they weigh about {g} g." if en else f"Sí, se tocan. Juntas pesan unos {g} g."
        return f"No, there is a gap of {number(c['gap']['value'], lang, 3)} mm between them. Together they weigh about {g} g." if en else f"No, queda un hueco de {number(c['gap']['value'], lang, 3)} mm entre ellas. Juntas pesan unos {g} g."
    return {"question": question, "commands": [command], "answer": want, "say": say, "warns": bool(gap)}


# --- drawings --------------------------------------------------------------------------------------------------------------------------------

PAINT = {"red": ("red", "rojo", (0.9, 0.15, 0.15)), "green": ("green", "verde", (0.15, 0.75, 0.3)), "blue": ("blue", "azul", (0.15, 0.35, 0.95)), "yellow": ("yellow", "amarillo", (0.95, 0.85, 0.2)),
         "orange": ("orange", "naranja", (1.0, 0.55, 0.1)), "white": ("white", "blanco", (1.0, 1.0, 1.0))}
GROUNDS = {"dark": (("black", "a dark"), ("negro", "un fondo oscuro"), (0.0, 0.0, 0.0)), "white": (("white", "a white"), ("blanco", "un fondo blanco"), (1.0, 1.0, 1.0))}


def feminine(word: str) -> str:
    return word[:-1] + "a" if word.endswith("o") else word


def drawings(rng: Rng, lang: str) -> dict:
    en = lang == "en"
    clear = rng.random() < 0.4
    ground = rng.choice(list(GROUNDS))
    count = rng.choice([1, 1, 2, 2, 3])
    colors = rng.sample([c for c in PAINT if clear or c != "white" or ground != "white"], count)
    spots = {1: [(0.0, 0.0)], 2: [(-0.8, 0.0), (0.8, 0.0)] if rng.random() < 0.6 else [(0.0, -0.5), (0.0, 0.5)], 3: [(-1.1, 0.0), (0.0, 0.0), (1.1, 0.0)]}[count]
    stacked = count == 2 and spots[0][0] == 0
    places = {1: (["in the center"], ["en el centro"]), 2: (["above", "below"], ["arriba", "abajo"]) if stacked else (["on the left", "on the right"], ["a la izquierda", "a la derecha"]), 3: (["on the left", "in the center", "on the right"], ["a la izquierda", "en el centro", "a la derecha"])}[count]
    lines, masks, said, points = [], [], [], []
    for k, (color, (cx, cy)) in enumerate(zip(colors, spots), 1):
        a = rng.choice([0.25, 0.3, 0.35] if count > 1 else [0.35, 0.4, 0.45, 0.5, 0.65, 0.7])
        kind = rng.choice(["circle", "circle", "square", "ring", "rect", "triangle"])
        half = a if kind != "rect" else min(0.45, round(1.6 * a, 2))
        name = f"m{k}" if count > 1 else "m"
        lines.append(f"{name}=" + {"circle": f"circle(x,y,{cx:g},{cy:g},{a:g})", "square": f"rect(x,y,{cx:g},{cy:g},{a:g},{a:g})", "rect": f"rect(x,y,{cx:g},{cy:g},{half:g},{a / 2:g})", "ring": f"ring(x,y,{cx:g},{cy:g},{a:g},0.1)",
                     "triangle": f"tri(x,y,{cx - a:g},{cy + a:g},{cx + a:g},{cy + a:g},{cx:g},{cy - a:g})"}[kind])
        masks.append(name)
        w_en, w_es = PAINT[color][:2]
        shape = {"circle": (f"a {w_en} circle of radius {a:g}", f"un círculo {w_es} de radio {number(a, 'es')}"), "square": (f"a {w_en} square with a side of {2 * a:g}", f"un cuadrado {w_es} de lado {number(2 * a, 'es')}"),
                 "rect": (f"a {w_en} rectangle {2 * half:g} wide and {a:g} high", f"un rectángulo {w_es} de {number(2 * half, 'es')} de ancho y {number(a, 'es')} de alto"),
                 "ring": (f"a {w_en} ring of radius {a:g} and thickness 0.1", f"un anillo {w_es} de radio {number(a, 'es')} con un trazo de 0,1"), "triangle": (f"a {w_en} triangle pointing up, {2 * a:g} wide and {2 * a:g} high", f"un triángulo {w_es} con la punta hacia arriba, de {number(2 * a, 'es')} de ancho y {number(2 * a, 'es')} de alto")}[kind]
        said.append(f"{shape[not en]} {places[not en][k - 1]}".replace("a orange", "an orange"))
        points.append([cx, cy - a, color] if kind == "ring" else [cx, cy, color])
        if kind == "ring":
            points.append([cx, cy, "clear" if clear else ground])
    if stacked:
        points = [[x, y, c] for x, y, c in points]
    points.append([1.7, 0.95, "clear" if clear else ground])
    base = (0.0, 0.0, 0.0) if clear else GROUNDS[ground][2]
    for channel, name in enumerate("rgb"):
        if count == 1 and base[channel] == 0:
            lines.append(f"{name}={PAINT[colors[0]][2][channel]:g}*m" if PAINT[colors[0]][2][channel] != 1 else f"{name}=m")
            continue
        text = f"{base[channel]:g}"
        for m, color in zip(masks, colors):
            text = f"mix({text},{PAINT[color][2][channel]:g},{m})"
        lines.append(f"{name}={text}")
    if clear:
        both = masks[0]
        for m in masks[1:]:
            both = f"max({both},{m})"
        lines.append(f"alpha={both}")
    command = {"op": "canvas", "code": "; ".join(lines)}
    what = listed(said, lang)
    if clear:
        behind = pick(rng, "on a transparent background", "with nothing behind, so transparent around it") if en else pick(rng, "sobre un fondo transparente", "sin nada detrás, con el resto transparente")
    else:
        behind = f"on a {GROUNDS[ground][0][0]} background" if en else f"sobre un fondo {GROUNDS[ground][1][0]}"
    question = pick(rng, f"Draw {what}, {behind}.", f"I need an image with {what}, {behind}. Draw it.", f"Make a simple drawing {behind}: {what}.") if en else pick(rng, f"Dibuja {what}, {behind}.", f"Necesito una imagen con {what}, {behind}. Dibújala.", f"Haz un dibujo sencillo {behind}: {what}.")
    end = ((" The background is transparent." if en else " El fondo es transparente.") if clear else "")
    done = f"The drawing is ready: {what}.{end}" if en else f"El dibujo está listo: {what}.{end}"
    return {"question": question, "commands": [command], "answer": {"pack": "canvas", "points": points}, "say": lambda _: done}


# --- pictures ------------------------------------------------------------------------------------------------------------------------------------

TINTS = {"red": ("#d82c2c", "red", "rojo"), "green": ("#2ca85a", "green", "verde"), "blue": ("#2a62d8", "blue", "azul"), "yellow": ("#eec628", "yellow", "amarillo"), "orange": ("#ee8422", "orange", "naranja"), "purple": ("#8a3cc8", "purple", "morado"),
         "black": ("#141414", "black", "negro"), "white": ("#fafafa", "white", "blanco"), "gray": ("#8c8c8c", "gray", "gris")}
FIGURES = {"circle_disc": ("circle", "círculo"), "ring": ("ring", "anillo"), "rectangle": ("square", "cuadrado")}


def tint(color: str, en: bool) -> str:
    rgb = [int(color[k:k + 2], 16) for k in (1, 3, 5)]
    near = min(TINTS.values(), key=lambda t: sum((int(t[0][k:k + 2], 16) - v) ** 2 for k, v in zip((1, 3, 5), rgb)))
    return near[1 if en else 2]


def pictures(rng: Rng, lang: str) -> dict:
    en = lang == "en"
    ground = rng.choice(["white", "black", "blue", "gray"])
    count = rng.choice([1, 2, 2, 3])
    colors = rng.sample([c for c in TINTS if c != ground and (ground, c) not in (("blue", "purple"), ("gray", "purple"))], count)
    spots = {1: [(0.0, 0.0)], 2: [(-0.8, 0.0), (0.8, 0.0)], 3: [(-1.15, 0.0), (0.0, 0.0), (1.15, 0.0)]}[count]
    shapes, wanted = [], []
    for color, (x, y) in zip(colors, spots):
        kind = rng.choice(["circle", "box", "ring"])
        size = rng.choice([0.3, 0.35, 0.4])
        shapes.append([kind, round(x + rng.uniform(-0.1, 0.1), 2), round(y + rng.uniform(-0.2, 0.2), 2), size, TINTS[color][0]])
        wanted.append(({"circle": "circle_disc", "box": "rectangle", "ring": "ring"}[kind], TINTS[color][1]))
    question = pick(rng, "What is in the image that I'm sending you?", "Tell me the shapes and colors of the attached picture.", "I attach a drawing. What does it have, and where?", "Look at this image and describe it.", "How many shapes does my picture have?",
                    "Read the attached diagram: shapes, colors and positions.", "What color is the background of this picture?") if en else pick(rng, "¿Qué hay en la imagen que te mando?", "Dime las formas y los colores de la imagen que adjunto.", "Te adjunto un dibujo. ¿Qué tiene y dónde?",
                    "Mira esta imagen y descríbela.", "¿Cuántas figuras tiene mi imagen?", "Lee el esquema adjunto: formas, colores y posiciones.", "¿Qué color tiene el fondo de la foto que adjunto?")

    def say(results: list[dict]) -> str:
        r = results[-1]
        back = tint(r["background"], en)
        parts = []
        for f in sorted(r["shapes"], key=lambda f: f["x"]):
            side = ("on the left", "a la izquierda") if f["x"] < -0.4 else ("on the right", "a la derecha") if f["x"] > 0.4 else ("in the center", "en el centro")
            name = FIGURES[f["shape"]][not en]
            c = tint(f["color"], en)
            parts.append(f"a{'n' if c[0] in 'aeiou' else ''} {c} {name} ({f['color']}) {side[0]}" if en else f"un {name} {c} ({f['color']}) {side[1]}")
        n = len(parts)
        if en:
            return f"The background is {back} ({r['background']}), with {'one shape' if n == 1 else f'{n} shapes'}: {listed(parts, lang)}."
        return f"El fondo es {back} ({r['background']}), con {'una figura' if n == 1 else f'{n} figuras'}: {listed(parts, lang)}."
    return {"question": question, "commands": [], "answer": {"pack": "picture"}, "say": say, "picture": {"shapes": shapes, "ground": TINTS[ground][0]}, "shapes": wanted}


FAMILIES = {"tunes": (tune, 200), "drums": (drums, 50), "waves": (waves, 100), "pieces": (solids, 300), "two pieces": (pieces, 60), "drawings": (drawings, 240), "pictures": (pictures, 120)}


if __name__ == "__main__":
    r_ = random.Random(3)
    for name_, (f_, _) in FAMILIES.items():
        for lang_ in ("en", "es"):
            i_ = f_(r_, lang_)
            print(name_, "|", i_["question"], "\n    ", i_["commands"][:1], "->", {k: v for k, v in i_["answer"].items() if k != "pack"})
