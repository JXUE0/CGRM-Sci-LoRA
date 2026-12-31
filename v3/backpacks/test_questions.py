"""The questions of the backpacks' test, written by hand. make_test.py checks them and writes test.jsonl.

No sentence here may be in topics.py. Each answer was first worked out by hand (the verdicts, the lengths, the formulas of the
solids); then Python solves the command again and the engines have to agree with both.
"""
from __future__ import annotations

from math import pi

from solve import DENSITY, box, capsule, cone, cylinder, hexagon, notes, sphere, torus

ITEMS: list[dict] = []
A = ITEMS.append


def q(group: str, lang: str, question: str, command: dict | list | None, answer: dict, **more) -> None:
    commands = [] if command is None else command if isinstance(command, list) else [command]
    A({"group": group, "lang": lang, "question": question, "commands": commands, "answer": answer, **more})


def logic(group: str, lang: str, question: str, verdict: str, command: dict, **more) -> None:
    q(group, lang, question, command, {"pack": "logic", "command": command, "verdict": verdict, **more})


# --- does it follow? --------------------------------------------------------------------------------------------------

E = "arguments"


def follows(lang, question, verdict, premises, conclusion):
    logic(E, lang, question, verdict, {"op": "entails", "premises": premises, "conclusion": conclusion})


follows("en", "If the backup ran, the log has an entry for tonight. The log has no entry for tonight. Can I logically conclude that the backup didn't run?",
        "follows", ["backup -> entry", "!entry"], "!backup")
follows("en", "Every time the cat hears the tin opener she comes to the kitchen. She's in the kitchen now. Does it follow that she heard the tin opener?",
        "does_not_follow", ["opener -> kitchen", "kitchen"], "opener")
follows("en", "Premises: the door is locked or the alarm is on; the door isn't locked. Conclusion: the alarm is on. Valid argument?",
        "follows", ["locked || alarm", "!locked"], "alarm")
follows("en", "My sister said: 'If I get the job I'll move, and if I move I'll sell the car.' Is it a logically valid step to say that if she gets the job she'll sell the car?",
        "follows", ["job -> move", "move -> sell"], "job -> sell")
follows("en", "A visa is granted only if the passport is valid. Marta's passport is valid. Does it follow that her visa is granted?",
        "does_not_follow", ["visa -> passport", "passport"], "visa")
follows("en", "Someone argues: 'The server is up. The server is not up. Therefore the moon is made of cheese.' What does logic say about those premises, do they contradict each other?",
        "premises_contradict", ["up", "!up"], "cheese")
follows("es", "Si el sensor falla, se enciende la luz roja. La luz roja está apagada. ¿Se deduce que el sensor no ha fallado?",
        "follows", ["falla -> roja", "!roja"], "!falla")
follows("es", "Quien aprueba el examen recibe un diploma. Julia no aprobó. ¿Se sigue de ahí que Julia no tiene diploma?",
        "does_not_follow", ["aprueba -> diploma", "!aprueba"], "!diploma")
follows("es", "Premisas: o pagamos hoy o nos cortan la luz; si nos cortan la luz, se estropea la comida; no pagamos hoy. ¿Es válido el argumento que concluye que se estropea la comida?",
        "follows", ["pagamos || cortan", "cortan -> estropea", "!pagamos"], "estropea")
follows("es", "Mi vecino dice que solo riega cuando no llueve. Hoy no llueve. ¿Implica eso lógicamente que hoy riega?",
        "does_not_follow", ["riega -> !llueve", "!llueve"], "riega")

# --- who is lying ------------------------------------------------------------------------------------------------------

L = "liars"


def liars(lang, question, verdict, formula):
    logic(L, lang, question, verdict, {"op": "sat", "formula": formula})


liars("en", "On an island, knights always tell the truth and knaves always lie. Ruth says: 'Omar is a knave.' Omar says: 'Ruth and I are both knights.' Who is what?",
      "possible", "(Ruth <-> !Omar) && (Omar <-> (Ruth && Omar))")
liars("en", "Two people, each a knight who always tells the truth or a knave who always lies. Pia says 'At least one of us is a knave.' What are Pia and Quin?",
      "possible", "Pia <-> (!Pia || !Quin)")
liars("en", "Is this boolean formula satisfiable: (a || b) && (!a || b) && (a || !b) && (!a || !b)?",
      "impossible", "(a || b) && (!a || b) && (a || !b) && (!a || !b)")
liars("en", "Three suspects. Each one either always lies or always tells the truth. Vera: 'Tom is a liar.' Tom: 'Vera and Kai are the same type.' Kai: 'I'm a truth-teller.' Find an assignment that fits.",
      "possible", "(Vera <-> !Tom) && (Tom <-> (Vera <-> Kai)) && (Kai <-> Kai)")
liars("es", "En la isla de los caballeros (dicen siempre la verdad) y los escuderos (mienten siempre), Bruno dice: «Clara es escudera». Clara dice: «Bruno y yo somos del mismo tipo». ¿Qué es cada uno?",
      "possible", "(Bruno <-> !Clara) && (Clara <-> (Bruno <-> Clara))")
liars("es", "¿Puede alguien que siempre miente o siempre dice la verdad afirmar «soy un mentiroso»? Comprueba si hay algún caso posible.",
      "impossible", "V <-> !V")
liars("es", "Busca valores que cumplan a la vez estas condiciones booleanas: p implica q, q implica r, y p o r pero no ambos.",
      "possible", "(p -> q) && (q -> r) && (p ^ r)")

# --- always true, and the same condition ----------------------------------------------------------------------------------

S = "formulas"
logic(S, "en", "Is ((p -> q) && (q -> r)) -> (p -> r) always true, whatever p, q and r are?", "always_true",
      {"op": "tautology", "formula": "((p -> q) && (q -> r)) -> (p -> r)"})
logic(S, "en", "I want to refactor `if (!(isAdmin || isOwner))` into `if (!isAdmin && !isOwner)`. Is it the same condition?", "equivalent",
      {"op": "equivalent", "lhs": "!(isAdmin || isOwner)", "rhs": "!isAdmin && !isOwner"})
logic(S, "en", "A colleague's refactor changed `paid && (vip || coupon)` to `(paid && vip) || coupon`. Are the two logically equivalent?", "not_equivalent",
      {"op": "equivalent", "lhs": "paid && (vip || coupon)", "rhs": "(paid && vip) || coupon"})
logic(S, "en", "Is the statement (a -> b) || (b -> a) a tautology?", "always_true", {"op": "tautology", "formula": "(a -> b) || (b -> a)"})
logic(S, "es", "¿Es siempre verdadera la fórmula (p -> q) -> (q -> p)?", "not_always", {"op": "tautology", "formula": "(p -> q) -> (q -> p)"})
logic(S, "es", "En el código tengo `!activo || (activo && pagado)` y quiero dejar `!activo || pagado`. ¿Son condiciones equivalentes?", "equivalent",
      {"op": "equivalent", "lhs": "!activo || (activo && pagado)", "rhs": "!activo || pagado"})
logic(S, "es", "¿Decir «si llueve no salgo» es lógicamente equivalente a «si no salgo es que llueve»?", "not_equivalent",
      {"op": "equivalent", "lhs": "llueve -> !salgo", "rhs": "!salgo -> llueve"})

# --- puzzles with whole numbers -------------------------------------------------------------------------------------------

P = "puzzles"


def puzzle(lang, question, verdict, variables, constraints, different=None):
    command = {"op": "csp", "variables": variables, "constraints": constraints}
    if different:
        command["all_different"] = [different]
    logic(P, lang, question, verdict, command)


puzzle("en", "Seating puzzle: Ned, Olga, Pat and Rosa sit in chairs 1 to 4, one each. Ned isn't at either end, Olga is right next to Rosa with Olga on the lower number, and Pat is in chair 4. Who sits where?",
       "one_solution", {n: [1, 2, 3, 4] for n in ("Ned", "Olga", "Pat", "Rosa")}, ["Ned != 1", "Ned != 4", "Rosa - Olga == 1", "Pat == 4"], ["Ned", "Olga", "Pat", "Rosa"])
puzzle("en", "Three talks need different slots from 1 to 3: Bio must come before Chem, and Chem before Data. In what order do they go?",
       "one_solution", {n: [1, 2, 3] for n in ("Bio", "Chem", "Data")}, ["Bio < Chem", "Chem < Data"], ["Bio", "Chem", "Data"])
puzzle("en", "Puzzle: x and y are whole numbers from 1 to 9. Their sum is 11 and their product is 28. What are they, if x is the smaller one?",
       "one_solution", {"x": list(range(1, 10)), "y": list(range(1, 10))}, ["x + y == 11", "x * y == 28", "x < y"])
puzzle("en", "Can you colour regions W, X, Y and Z with colours 1, 2 and 3 so that no two touching regions match, if every region touches every other? Treat it as a constraint problem.",
       "no_solution", {n: [1, 2, 3] for n in "WXYZ"}, [], list("WXYZ"))
puzzle("en", "Shift schedule: Kim, Lou and Max each take one day from 1 to 5, all different. Kim works at least two days before Lou, and Max works on day 3. Give me one schedule that works.",
       "a_solution", {n: [1, 2, 3, 4, 5] for n in ("Kim", "Lou", "Max")}, ["Lou - Kim >= 2", "Max == 3"], ["Kim", "Lou", "Max"])
puzzle("es", "Acertijo: las edades de Hugo e Iris son números del 1 al 12. Hugo tiene el triple que Iris y entre los dos suman 16. ¿Qué edad tiene cada uno?",
       "one_solution", {"Hugo": list(range(1, 13)), "Iris": list(range(1, 13))}, ["Hugo == 3 * Iris", "Hugo + Iris == 16"])
puzzle("es", "Asigna a las obras Hamlet, Medea y Yerma una noche distinta del 1 al 3. Medea no puede ser la noche 1 y Yerma va justo después de Hamlet. ¿Qué noche va cada una?",
       "one_solution", {n: [1, 2, 3] for n in ("Hamlet", "Medea", "Yerma")}, ["Medea != 1", "Yerma - Hamlet == 1"], ["Hamlet", "Medea", "Yerma"])
puzzle("es", "Rompecabezas: ¿hay tres números distintos a, b y c entre 1 y 6 con a + b + c = 7, a < b y b < c?",
       "one_solution", {n: [1, 2, 3, 4, 5, 6] for n in "abc"}, ["a + b + c == 7", "a < b", "b < c"], list("abc"))
puzzle("es", "Horario de guardias: Nadia, Oriol y Petra cubren los turnos 1, 2 y 3, uno cada uno. Nadia no quiere el 1 ni el 2, y Petra tampoco quiere el 1 ni el 2. ¿Es posible?",
       "no_solution", {n: [1, 2, 3] for n in ("Nadia", "Oriol", "Petra")}, ["Nadia != 1", "Nadia != 2", "Petra != 1", "Petra != 2"], ["Nadia", "Oriol", "Petra"])

# --- facts and rules -------------------------------------------------------------------------------------------------------

R = "rules"


def rules(lang, question, verdict, facts, given, query):
    logic(R, lang, question, verdict, {"op": "deduce", "facts": facts, "rules": given, "query": query})


rules("en", "Rosa is the mother of Ines, Ines is the mother of Paul, and Paul is the father of Lea. Counting every generation, who are the descendants of Rosa?", "derived",
      ["parent(rosa, ines)", "parent(ines, paul)", "parent(paul, lea)"], ["descendant(X, Y) :- parent(Y, X)", "descendant(X, Z) :- descendant(X, Y), parent(Z, Y)"], "descendant(?, rosa)")
rules("en", "Permissions: Ivy is an editor, Joel is a viewer. Editors can publish. Can Joel publish, from these facts and rules?", "not_derived",
      ["editor(ivy)", "viewer(joel)"], ["can_publish(X) :- editor(X)"], "can_publish(joel)")
rules("en", "Permission check: Dana belongs to the ops team. The ops team manages the billing server. Whoever belongs to a team that manages a server can restart it. What can Dana restart?", "derived",
      ["member(dana, ops)", "manages(ops, billing)"], ["can_restart(P, S) :- member(P, T), manages(T, S)"], "can_restart(dana, ?)")
rules("en", "Facts and rules: Oslo has a direct train to Lund, Lund to Kiel, and Bonn to Rome. If you can go from one city to another and on to a third, you can reach the third. Which cities can I reach from Oslo?", "derived",
      ["train(oslo, lund)", "train(lund, kiel)", "train(bonn, rome)"], ["reach(X, Y) :- train(X, Y)", "reach(X, Z) :- reach(X, Y), train(Y, Z)"], "reach(oslo, ?)")
rules("es", "Teo es padre de Alba y Alba es madre de Gael. Con esos hechos y reglas de familia, ¿quién es abuelo o abuela de Gael?", "derived",
      ["progenitor(teo, alba)", "progenitor(alba, gael)"], ["abuelo(X, Z) :- progenitor(X, Y), progenitor(Y, Z)"], "abuelo(?, gael)")
rules("es", "Permisos: Vera es administradora y Saúl es invitado. Los administradores pueden borrar archivos. ¿Quién puede borrar archivos?", "derived",
      ["admin(vera)", "invitado(saul)"], ["puede_borrar(X) :- admin(X)"], "puede_borrar(?)")
rules("es", "Hechos y reglas: el zorro come conejos y el conejo come hierba. Un animal depende de lo que come y de todo aquello de lo que depende su comida. ¿De qué depende el zorro?", "derived",
      ["come(zorro, conejo)", "come(conejo, hierba)"], ["depende(X, Y) :- come(X, Y)", "depende(X, Z) :- come(X, Y), depende(Y, Z)"], "depende(zorro, ?)")

# --- routes and orders ---------------------------------------------------------------------------------------------------------

G = "routes"


def graph(lang, question, verdict, links, directed, start=None, end=None):
    command = {"op": "graph", "edges": links, "directed": directed}
    if start:
        command |= {"start": start, "end": end}
    logic(G, lang, question, verdict, command)


graph("en", "Two-way roads: Mill to Oak 7 km, Oak to Pine 2 km, Mill to Reed 3 km, Reed to Pine 4 km. What's the shortest route from Mill to Pine?", "shortest_path",
      [["Mill", "Oak", 7], ["Oak", "Pine", 2], ["Mill", "Reed", 3], ["Reed", "Pine", 4]], False, "Mill", "Pine")
graph("en", "Build tasks: 'test' depends on 'compile', 'compile' depends on 'fetch', and 'deploy' depends on 'test'. In which order do I run them?", "no_cycles",
      [["fetch", "compile"], ["compile", "test"], ["test", "deploy"]], True)
graph("en", "Module auth depends on db, db depends on config, and config depends on auth. Is there a dependency cycle?", "cycle",
      [["db", "auth"], ["config", "db"], ["auth", "config"]], True)
graph("en", "One-way streets: Ash to Birch 1, Birch to Cedar 1, Dogwood to Ash 2. What's the shortest path from Cedar to Dogwood?", "no_path",
      [["Ash", "Birch", 1], ["Birch", "Cedar", 1], ["Dogwood", "Ash", 2]], True, "Cedar", "Dogwood")
graph("en", "Network latencies in ms, same both ways: hub-east 12, hub-west 5, west-south 6, south-east 3, west-east 11. Which is the shortest path from hub to east, and how long is it?", "shortest_path",
      [["hub", "east", 12], ["hub", "west", 5], ["west", "south", 6], ["south", "east", 3], ["west", "east", 11]], False, "hub", "east")
graph("es", "Carreteras de doble sentido: Toledo-Jerez 9, Jerez-Lugo 4, Toledo-Soria 6, Soria-Lugo 5, Soria-Jerez 1. ¿Cuál es el camino más corto de Toledo a Lugo?", "shortest_path",
      [["Toledo", "Jerez", 9], ["Jerez", "Lugo", 4], ["Toledo", "Soria", 6], ["Soria", "Lugo", 5], ["Soria", "Jerez", 1]], False, "Toledo", "Lugo")
graph("es", "Para cursar Física II hace falta Física I, para Óptica hace falta Física II, y para Física I hace falta Cálculo. Son dependencias: ¿en qué orden las curso?", "no_cycles",
      [["Fisica_I", "Fisica_II"], ["Fisica_II", "Optica"], ["Calculo", "Fisica_I"]], True)
graph("es", "El proceso rojo espera al verde, el verde espera al azul y el azul espera al rojo: cada uno depende de otro. ¿Hay un ciclo (deadlock)?", "cycle",
      [["verde", "rojo"], ["azul", "verde"], ["rojo", "azul"]], True)

# --- axioms ----------------------------------------------------------------------------------------------------------------------

T = "theories"


def theory(lang, question, verdict, axioms, theorems, lemmas=None):
    command = {"op": "theory", "axioms": axioms, "theorems": theorems}
    if lemmas:
        command["lemmas"] = lemmas
    logic(T, lang, question, verdict, command)


theory("en", "Take these axioms: a member has a card; whoever has a card can enter; being banned means you can't enter. Do these theorems follow: a member can enter; a member isn't banned?", "all_follow",
       ["member -> card", "card -> enter", "banned -> !enter"], ["member -> enter", "member -> !banned"])
theory("en", "Axioms: p implies q; q implies not p; p holds. Is this a consistent theory?", "axioms_contradict", ["p -> q", "q -> !p", "p"], [])
theory("es", "Con los axiomas «si hay red, hay correo» y «si no hay red, hay aviso», ¿son teoremas «hay correo o hay aviso» y «si hay aviso, no hay red»?", "some_fail",
       ["red -> correo", "!red -> aviso"], ["correo || aviso", "aviso -> !red"])
theory("es", "Axiomas: A implica B; B implica C; no C. Demuestra primero el lema «no B» y después el teorema «no A».", "all_follow", ["A -> B", "B -> C", "!C"], ["!A"], ["!B"])

# --- small programs -------------------------------------------------------------------------------------------------------------------

H = "programs"


def program(lang, question, verdict, inputs, requires, code, ensures, breaks):
    """`breaks`: the same program with a fault, which a good condition has to find."""
    command = {"op": "hoare", "inputs": inputs, "requires": requires, "program": code, "ensures": ensures}
    logic(H, lang, question, verdict, command, broken_program=breaks)


program("en", "Check this function for whole numbers a and b from 0 to 15: `let m = a; if (b > a) { m = b; } return m;`. It should return a number that is at least a and at least b. Does it?", "holds_in_range",
        {"a": [0, 15], "b": [0, 15]}, [], "let m = a; if (b > a) { m = b; } return m;", ["result >= old_a", "result >= old_b"], "let m = a; return m;")
program("en", "This code gives change: `let c = cash - price; return c;`. With cash from 0 to 20 and price from 1 to 20, is the change never negative? There's no precondition.", "breaks",
        {"cash": [0, 20], "price": [1, 20]}, [], "let c = cash - price; return c;", ["result >= 0"], "return 0 - 1;")
program("en", "Same program, with a precondition: cash >= price. `let c = cash - price; return c;`, cash from 0 to 20 and price from 1 to 20. Is the result never negative now?", "holds_in_range",
        {"cash": [0, 20], "price": [1, 20]}, ["cash >= price"], "let c = cash - price; return c;", ["result >= 0"], "return 0 - 1;")
program("es", "Esta función suma los números de 1 a n: `let s = 0; let i = 1; while (i <= n) { s = s + i; i = i + 1; } return s;`. ¿Devuelve n*(n+1)/2 para todo n de 0 a 30?", "holds_in_range",
        {"n": [0, 30]}, [], "let s = 0; let i = 1; while (i <= n) { s = s + i; i = i + 1; } return s;", ["result * 2 == old_n * (old_n + 1)"], "return n;")
program("es", "Revisa este código: `let y = x; if (x < 0) { y = 0 - x; } if (y > 5) { y = y - 1; } return y;`. Para x de -8 a 8, ¿el resultado es siempre el valor absoluto de x?", "breaks",
        {"x": [-8, 8]}, [], "let y = x; if (x < 0) { y = 0 - x; } if (y > 5) { y = y - 1; } return y;", ["(old_x >= 0 && result == old_x) || (old_x < 0 && result == 0 - old_x)"], "return x + 1;")

# --- sound --------------------------------------------------------------------------------------------------------------------------------

D = "sound"


def sound(lang, question, command, **want):
    """`score`: the notes that the question asks for, at its tempo."""
    if score := want.pop("score", None):
        want["notes"] = notes({"bpm": command.get("bpm", 100), "tracks": [{"pattern": s} for s in ([score] if isinstance(score, str) else score)]})
    q(D, lang, question, {"op": "audio", **command}, {"pack": "audio", **want})


def tune(engine, pattern, bpm):
    return {"bpm": bpm, "engine": engine, "pattern": pattern}


def formula(code, seconds):
    return {"duration_s": seconds, "math_code": code}


sound("en", "Play D4, F#4 and A4 one after another on a guitar, one beat each, at 90 bpm.", tune("karplus", "D4:1 F#4:1 A4:1", 90), score="D4:1 F#4:1 A4:1", engine=["karplus"])
sound("en", "I need a G major chord (G3, B3, D4) held for four beats on a piano, tempo 60 bpm.", tune("fm", "[G3,B3,D4]:4", 60), score="[G3,B3,D4]:4", engine=["fm"])
sound("en", "Make a pure 523 Hz tone that lasts 3 seconds.", formula("s = 0.5*sin(tau*523*t); l = s; r = s", 3), duration=3, heard=[523])
sound("en", "A drum pattern at 100 bpm: kick, hihat, snare, hihat, half a beat each.", tune("percussion", "kick:0.5 hihat:0.5 snare:0.5 hihat:0.5", 100),
      score="kick:0.5 hihat:0.5 snare:0.5 hihat:0.5", engine=["percussion"])
sound("en", "Let me hear 300 Hz and 306 Hz sounding together for 4 seconds, so I can hear the beats.",
      formula("s = 0.4*(sin(tau*300*t) + sin(tau*306*t)); l = s; r = s", 4), duration=4, heard=[300, 306])
sound("en", "Bass and melody together at 120 bpm: a string bass holds E2 for four beats while a harp plays E4, G4, B4, G4, one beat each.",
      {"bpm": 120, "tracks": [{"name": "bass", "engine": "subtractive", "pattern": "E2:4"}, {"name": "harp", "engine": "karplus", "pattern": "E4:1 G4:1 B4:1 G4:1"}]},
      score=["E2:4", "E4:1 G4:1 B4:1 G4:1"], engine=["subtractive", "karplus"])
sound("en", "Two notes on bells with a one-beat rest between them: C5 for two beats, then G5 for two beats. 80 bpm.", tune("fm", "C5:2 ~:1 G5:2", 80), score="C5:2 ~:1 G5:2", engine=["fm"])
sound("es", "Toca con arpa las notas La3, Do4 y Mi4 (A3, C4, E4), medio tiempo cada una, a 110 bpm.", tune("karplus", "A3:0.5 C4:0.5 E4:0.5", 110), score="A3:0.5 C4:0.5 E4:0.5", engine=["karplus"])
sound("es", "Genera un tono puro de 250 Hz durante 2 segundos y medio.", formula("s = 0.5*sin(tau*250*t); l = s; r = s", 2.5), duration=2.5, heard=[250])
sound("es", "Quiero oír un acorde de re menor (D4, F4, A4) de tres tiempos con sonido de violines, a 75 bpm.",
      tune("subtractive", "[D4,F4,A4]:3", 75), score="[D4,F4,A4]:3", engine=["subtractive"])
sound("es", "Un tono de 600 Hz que se apaga poco a poco (caída exponencial de razón 2 por segundo), 3 segundos en total.",
      formula("s = 0.6*sin(tau*600*t)*exp(-2*t); l = s; r = s", 3), duration=3, heard=[600])
sound("es", "Ritmo de batería a 140 bpm: bombo, silencio, caja, silencio, un tiempo cada cosa, y repite el patrón dos veces.", tune("percussion", "kick:1 ~:1 snare:1 ~:1 kick:1 ~:1 snare:1 ~:1", 140),
      score="kick:1 ~:1 snare:1 ~:1 kick:1 ~:1 snare:1 ~:1", engine=["percussion"])

# --- solids --------------------------------------------------------------------------------------------------------------------------------------

M = "solids"


def solid(lang, question, command, mm3, material=None, **want):
    answer = {"pack": "solid", "volume_cm3": mm3 / 1000, **want}
    if material:
        command = {"material": material, **command}
        answer["mass_g"] = mm3 / 1000 * DENSITY[material]
    q(M, lang, question, {"op": "solid", **command}, answer)


def shape(op, **measures):
    return {"op": op, **measures}


def cut(base, *holes):
    return {"op": "subtract", "children": [base, *holes]}


solid("en", "How much does a steel ball 24 mm across weigh?", {"root": shape("sphere", radius=12)}, sphere(12), "steel_304", size_mm=[24, 24, 24])
solid("en", "Model a copper washer: outer diameter 30 mm, hole of 14 mm, 3 mm thick. What does it weigh?",
      {"root": cut(shape("cylinder", radius=15, height=3), shape("cylinder", radius=7, height=5))}, cylinder(15, 3) - cylinder(7, 3), "copper", size_mm=[30, 3, 30])
solid("en", "I want to print in PLA a plate of 80 x 50 x 6 mm with a hole 10 mm in diameter through its center, in the 6 mm direction. Give me its volume and mass.",
      {"root": cut(shape("box", size=[80, 6, 50]), shape("cylinder", radius=5, height=8))}, box(80, 50, 6) - cylinder(5, 6), "pla", size_mm=[80, 6, 50])
solid("en", "A solid glass cone, 40 mm across at the base and 60 mm tall, ending in a point: volume and mass?", {"root": shape("cone", radius_bottom=20, radius_top=0, height=60)}, cone(20, 0, 60), "glass", size_mm=[40, 60, 40])
solid("en", "Design a brass hexagonal bar, 8 mm from the center to each flat side and 50 mm long, in 3D. How heavy is it?", {"root": shape("hex_prism", radius=8, height=50)}, hexagon(8, 50), "brass")
solid("en", "A flange in aluminum: a disc 90 mm in diameter and 8 mm thick, with six 9 mm holes spaced evenly on a circle of 35 mm radius. Mass, please.",
      {"root": cut(shape("cylinder", radius=45, height=8), {"op": "polar_array", "count": 6, "array_radius": 35, "children": [shape("cylinder", radius=4.5, height=10)]})},
      cylinder(45, 8) - 6 * cylinder(4.5, 8), "aluminum_6061", size_mm=[90, 8, 90])
solid("en", "Two pieces: an oak block of 60 x 20 x 60 mm on the ground and a steel cylinder of 15 mm radius and 40 mm height standing on top of it. Do they touch, and what's the total weight?",
      {"parts": [{"name": "block", "material": "oak_wood", "root": shape("box", size=[60, 20, 60], translate=[0, 10, 0])},
                 {"name": "cylinder", "material": "steel_304", "root": shape("cylinder", radius=15, height=40, translate=[0, 40, 0])}]},
      box(60, 20, 60) + cylinder(15, 40), mass_g=box(60, 20, 60) / 1000 * 0.75 + cylinder(15, 40) / 1000 * 7.93, contact="touching")
solid("es", "¿Cuánto pesa un cubo de titanio de 25 mm de lado?", {"root": shape("box", size=[25, 25, 25])}, 25 ** 3, "titanium_ti64", size_mm=[25, 25, 25])
solid("es", "Modela un aro de ABS con forma de rosquilla: 30 mm desde el centro hasta el centro del tubo, y el tubo de 16 mm de diámetro. ¿Qué volumen tiene?",
      {"root": shape("torus", major_radius=30, minor_radius=8)}, torus(30, 8), "abs", size_mm=[76, 16, 76])
solid("es", "Necesito un tubo de latón de 100 mm de largo, 20 mm de diámetro exterior y 14 mm de diámetro interior. ¿Cuánto pesa?",
      {"root": cut(shape("cylinder", radius=10, height=100), shape("cylinder", radius=7, height=102))}, cylinder(10, 100) - cylinder(7, 100), "brass", size_mm=[20, 100, 20])
solid("es", "Quiero imprimir en PETG cinco aletas iguales de 2 x 30 x 40 mm, separadas 10 mm entre sus centros a lo largo de x, sobre una base de 60 x 5 x 40 mm. Volumen total de la pieza.",
      {"root": {"op": "union", "children": [shape("box", size=[60, 5, 40]), {"op": "linear_array", "count": 5, "step": [10, 0, 0], "children": [shape("box", size=[2, 30, 40], translate=[0, 17.5, 0])]}]}},
      box(60, 5, 40) + 5 * box(2, 30, 40), "petg", size_mm=[60, 35, 40])
solid("es", "Una cápsula de silicio: un cilindro de 5 mm de radio y 20 mm de alto con una media esfera en cada extremo. ¿Qué volumen y qué masa tiene la pieza 3D?",
      {"root": shape("capsule", radius=5, height=20)}, capsule(5, 20), "silicon", size_mm=[10, 30, 10])
solid("es", "Dos bolas de cobre de 10 mm de radio con los centros a 26 mm uno del otro. ¿Se tocan las piezas? ¿Qué hueco queda?",
      {"parts": [{"name": "a", "material": "copper", "root": shape("sphere", radius=10)}, {"name": "b", "material": "copper", "root": shape("sphere", radius=10, translate=[26, 0, 0])}]},
      2 * sphere(10), mass_g=2 * sphere(10) / 1000 * 8.96, contact="clearance", gap_mm=6,
      **{"or": {"pack": "sci", "value": 0.006, "unit": "m"}})  # subtracting the lengths answers it too

# --- drawings ----------------------------------------------------------------------------------------------------------------------------------------

C = "drawings"


def drawing(lang, question, code, points, **more):
    """`points`: colors that have to be there. A question that says up or down doesn't say which way y grows, so both count."""
    q(C, lang, question, {"op": "canvas", "code": code}, {"pack": "canvas", "points": points, **more})


drawing("en", "Draw a blue disk of radius 0.6 in the middle of a black background.", "c=circle(x,y,0,0,0.6); r=0.1*c; g=0.3*c; b=c", [[0, 0, "blue"], [0.44, 0, "blue"], [1.5, 0.8, "dark"], [0, 0.9, "dark"]])
drawing("en", "Draw a white ring around the center, 0.7 in radius and 0.1 thick, with nothing inside, on black.", "c=ring(x,y,0,0,0.7,0.1); r=c; g=c; b=c", [[0, 0, "dark"], [0, -0.7, "light"], [1.5, 0.8, "dark"]])
drawing("en", "Draw a red square on the left half and a green circle on the right half, both of a good size, over a dark background.",
        "s=rect(x,y,-0.9,0,0.4,0.4); c=circle(x,y,0.9,0,0.4); r=0.9*s; g=0.8*c; b=0", [[-0.89, 0, "red"], [0.89, 0, "green"], [0, 0, "dark"]])
drawing("en", "Draw an orange circle with a transparent background, so I can put it on a slide.", "c=circle(x,y,0,0,0.6); r=c; g=0.55*c; b=0; alpha=c", [[0, 0, "orange"], [1.5, 0.8, "clear"], [-1.5, -0.8, "clear"]])
drawing("es", "Dibuja un sol amarillo en el centro y un planeta azul pequeño a su derecha, a una distancia de 1, sobre fondo negro.",
        "s=circle(x,y,0,0,0.35); p=circle(x,y,1,0,0.15); r=s; g=0.85*s+0.3*p; b=0.1*s+p", [[0, 0, "yellow"], [1, 0, "blue"], [-1, 0, "dark"], [1.5, 0.8, "dark"]])
drawing("es", "Dibuja una bandera con la mitad izquierda verde y la mitad derecha blanca.", "w=smoothstep(-0.005,0.005,x); r=0.05+0.95*w; g=0.55+0.45*w; b=0.2+0.8*w", [[-1, 0, "green"], [-1.5, 0.8, "green"], [1, 0, "white"], [1.5, -0.8, "white"]])
drawing("es", "Dibuja un anillo rojo de radio 0.5 y grosor 0.1 sobre un fondo transparente.", "c=ring(x,y,0,0,0.5,0.1); r=c; g=0; b=0; alpha=c", [[0.0, -0.5, "red"], [0, 0, "clear"], [1.5, 0.8, "clear"]])
drawing("es", "Dibuja la mitad de arriba blanca y la mitad de abajo negra.", "c=smoothstep(0.005,-0.005,y); r=c; g=c; b=c", [[0, -0.7, "white"], [1.4, -0.7, "white"], [0, 0.7, "dark"]], either_way_up=True)

# --- plots -------------------------------------------------------------------------------------------------------------------------------------------------

P = "plots"


def plot(lang, question, commands, **want):
    q(P, lang, question, commands, {"pack": "canvas", "also": ["sci"], **want})


def points(xs, ys, x_unit, y_unit, *rest):
    return [{"op": "assert", "s": s, "r": "v", "o": o, "unit": u} for s, o, u in (("x", xs, x_unit), ("y", ys, y_unit))] + list(rest)


plot("en", "Show me the graph of y = x*cos(x) from x = 0 to x = 10.", {"op": "figure", "code": 'title("x cos x"); curve(x*cos(x), x, 0, 10)'}, curve=["x*cos(x)", 0, 10])
plot("en", "Chart these readings with a best fit line: time 0, 2, 4, 6 s and level 1.2, 3.1, 5.2, 6.9 cm.",
     points([0, 2, 4, 6], [1.2, 3.1, 5.2, 6.9], "s", "cm", {"op": "eval", "code": "f = fit_line(x, y)"}, {"op": "figure", "code": 'title("Level"); plot(x, y, f)'}), data=[[0, 2, 4, 6], [1.2, 3.1, 5.2, 6.9]], fit=True)
plot("es", "Haz la gráfica de la función y = 4*exp(-x/3) entre 0 y 12.", {"op": "figure", "code": 'title("Exponencial"); curve(4*exp(-x/3), x, 0, 12)'}, curve=["4*exp(-x/3)", 0, 12])
plot("es", "Pon en un gráfico de puntos estas medidas: masa 10, 20, 30 y 50 g; alargamiento 2.1, 3.9, 6.2 y 9.8 mm.",
     points([10, 20, 30, 50], [2.1, 3.9, 6.2, 9.8], "g", "mm", {"op": "figure", "code": 'title("Alargamiento"); plot(x, y)'}), data=[[10, 20, 30, 50], [2.1, 3.9, 6.2, 9.8]])

# --- a picture that the model can't see ------------------------------------------------------------------------------------------------------------------

V = "pictures"


def look(lang, question, shapes, ground, says, never=()):
    """Lab reads the picture before it asks the model, so only the reply counts."""
    q(V, lang, question, None, {"pack": "picture", "says": says, "never": list(never)}, picture={"shapes": shapes, "ground": ground})


look("en", "Which shapes are in this picture, and what color is each?", [["circle", 0.0, 0.0, 0.45, "#e03030"]], "#101418", [r"circle|circular|disc|disk", r"\bred"], [r"square|triangle"])
look("en", "Describe the logo I attached so I can draw it again.", [["box", -0.5, 0.0, 0.3, "#2070e0"], ["circle", 0.6, 0.0, 0.3, "#f0c020"]], "#ffffff",
     [r"rectang|square", r"circle|circular|disc|disk", r"blue|#2070e0", r"yellow|gold|amber|#f0c020", r"left|(?<![\d.])[-−]0?\.5", r"right|(?<![-−\d.])0?\.6"])
look("en", "What does the picture show?", [["circle", 0.4, 0.0, 0.35, "#2050e0"]], "#ffffff", [r"circle|circular|disc|disk", r"blue|#2050e0"])
look("es", "¿Qué se ve en la imagen adjunta?", [["ring", 0.0, 0.0, 0.6, "#30b060"]], "#f4f4f4", [r"anillo|aro\b|corona|circunferencia|rosquilla", r"verde|#30b060"])
look("es", "¿De qué color es el fondo de la imagen y qué figura hay encima?", [["box", 0.0, 0.0, 0.5, "#f08020"]], "#202060", [r"azul|#202060|morad|[ií]ndigo|p[uú]rpura", r"cuadrad|rect[aá]ngul", r"naranja|#f08020|anaranjad"])
look("es", "¿Qué hay en la imagen?", [["box", 0.0, 0.0, 0.4, "#30c050"]], "#101010", [r"cuadrad|rect[aá]ngul", r"verde|#30c050"])

# --- every card in view: which backpack, or none ----------------------------------------------------------------------------------------------------------

W = "choosing"


def choose(lang, question, command, answer):
    q(W, lang, question, command, answer, packs="all")


def calc(value, unit):
    return {"pack": "sci", "value": value, "unit": unit}


choose("en", "A car speeds up from 0 to 27 m/s in 6 s. What's its average acceleration?",
       [{"op": "assert", "s": "v", "r": "v", "o": 27, "unit": "m/s"}, {"op": "assert", "s": "t", "r": "v", "o": 6, "unit": "s"}, {"op": "eval", "code": "v/t"}], calc(4.5, "m/s^2"))
choose("en", "What's the weight of a 12 mm radius ball made of titanium?", {"op": "solid", "material": "titanium_ti64", "root": {"op": "sphere", "radius": 12}},
       {"pack": "solid", "volume_cm3": sphere(12) / 1000, "mass_g": sphere(12) / 1000 * 4.43})
choose("en", "Everyone who trains gets tired, and Leo isn't tired. So Leo didn't train, right?", {"op": "entails", "premises": ["train -> tired", "!tired"], "conclusion": "!train"},
       {"pack": "logic", "verdict": "follows", "command": {"op": "entails", "premises": ["train -> tired", "!tired"], "conclusion": "!train"}})
choose("en", "I'd like to listen to E4, D4, C4 on a harp, one beat each, 100 bpm.", {"op": "audio", "bpm": 100, "engine": "karplus", "pattern": "E4:1 D4:1 C4:1"},
       {"pack": "audio", "engine": ["karplus"], "notes": notes({"bpm": 100, "tracks": [{"pattern": "E4:1 D4:1 C4:1"}]})})
choose("es", "¿Qué corriente pasa por una resistencia de 470 ohm conectada a 12 V?",
       [{"op": "assert", "s": "V", "r": "v", "o": 12, "unit": "V"}, {"op": "assert", "s": "R", "r": "v", "o": 470, "unit": "ohm"}, {"op": "eval", "code": "V/R"}], calc(12 / 470, "A"))
choose("es", "Reparte los números 1, 2 y 3 entre Ada, Blas y Cora, uno a cada uno: Ada tiene más que Blas y Blas más que Cora.",
       {"op": "csp", "variables": {n: [1, 2, 3] for n in ("Ada", "Blas", "Cora")}, "all_different": [["Ada", "Blas", "Cora"]], "constraints": ["Ada > Blas", "Blas > Cora"]},
       {"pack": "logic", "verdict": "one_solution", "command": {"op": "csp", "variables": {n: [1, 2, 3] for n in ("Ada", "Blas", "Cora")}, "all_different": [["Ada", "Blas", "Cora"]], "constraints": ["Ada > Blas", "Blas > Cora"]}})
choose("es", "Pinta un círculo rojo centrado, de radio 0.5, sobre negro.", {"op": "canvas", "code": "c=circle(x,y,0,0,0.5); r=c; g=0; b=0"}, {"pack": "canvas", "points": [[0, 0, "red"], [0.33, 0, "red"], [1.5, 0.8, "dark"]]})
choose("es", "¿Cuál es la energía cinética de una bala de 8 g a 400 m/s?",
       [{"op": "assert", "s": "m", "r": "v", "o": 8, "unit": "g"}, {"op": "assert", "s": "v", "r": "v", "o": 400, "unit": "m/s"}, {"op": "eval", "code": "m*v**2/2"}], calc(640.0, "J"))
NONE = {"none": True}
for lang, question in [
    ("en", "Who wrote the first published computer program, and for which machine?"),
    ("en", "Give me three names for a small bakery that opens at night."),
    ("en", "Rewrite this politely: 'Send me the file now.'"),
    ("en", "What does a tuning fork do?"),
    ("es", "¿Qué diferencia hay entre una hipótesis y una teoría?"),
    ("es", "Tradúceme al inglés: «mañana no puedo ir»."),
    ("es", "¿Para qué sirve la lógica en la vida diaria?"),
    ("es", "Gracias, con eso me vale."),
]:
    choose(lang, question, None, NONE)

# --- after an error -----------------------------------------------------------------------------------------------------------------------------------------

X = "corrections"


def fix(lang, question, wrong, command, answer):
    """The model wrote `wrong`, and the engine refused it."""
    q(X, lang, question, command, answer, before=[wrong] if isinstance(wrong, dict) else wrong)


fix("en", "A bronze-colored brass rod, 6 mm in radius and 80 mm long: how heavy is it?", {"op": "solid", "material": "bronze", "root": {"op": "cylinder", "radius": 6, "height": 80}},
    {"op": "solid", "material": "brass", "root": {"op": "cylinder", "radius": 6, "height": 80}}, {"pack": "solid", "volume_cm3": cylinder(6, 80) / 1000, "mass_g": cylinder(6, 80) / 1000 * 8.5})
fix("en", "Play A3 for two beats on a guitar at 70 bpm.", {"op": "audio", "bpm": 70, "engine": "guitar", "pattern": "A3:2"},
    {"op": "audio", "bpm": 70, "engine": "karplus", "pattern": "A3:2"}, {"pack": "audio", "engine": ["karplus"], "notes": notes({"bpm": 70, "tracks": [{"pattern": "A3:2"}]})})
fix("en", "If it's a weekend the museum is free. It's a weekend. Does it follow that the museum is free?", {"op": "entails", "premises": ["weekend -> free", "weekend"]},
    {"op": "entails", "premises": ["weekend -> free", "weekend"], "conclusion": "free"},
    {"pack": "logic", "verdict": "follows", "command": {"op": "entails", "premises": ["weekend -> free", "weekend"], "conclusion": "free"}})
fix("en", "Make a 350 Hz sine tone, 2 seconds long.", {"op": "audio", "duration_s": 2, "math_code": "s = 0.5*sin(tau*f*t); l = s; r = s"},
    {"op": "audio", **formula("s = 0.5*sin(tau*350*t); l = s; r = s", 2)}, {"pack": "audio", "duration": 2, "heard": [350]})
fix("es", "Acertijo: J y K son números del 1 al 5. J es el doble de K y J más K es 6. ¿Cuánto valen?", {"op": "csp", "variables": {"J": [1, 2, 3, 4, 5], "K": [1, 2, 3, 4, 5]}, "constraint": ["J == 2*K", "J + K == 6"]},
    {"op": "csp", "variables": {"J": [1, 2, 3, 4, 5], "K": [1, 2, 3, 4, 5]}, "constraints": ["J == 2*K", "J + K == 6"]},
    {"pack": "logic", "verdict": "one_solution", "command": {"op": "csp", "variables": {"J": [1, 2, 3, 4, 5], "K": [1, 2, 3, 4, 5]}, "constraints": ["J == 2*K", "J + K == 6"]}})
fix("es", "Una esfera de vidrio de 36 mm de diámetro, ¿cuánto pesa la pieza?", {"op": "solid", "material": "glass", "root": {"op": "ball", "diameter": 36}},
    {"op": "solid", "material": "glass", "root": {"op": "sphere", "radius": 18}}, {"pack": "solid", "volume_cm3": sphere(18) / 1000, "mass_g": sphere(18) / 1000 * 2.23})
fix("es", "Hechos: Noa supervisa a Rut y Rut supervisa a Sol. Quien supervisa a alguien, o a quien lo supervisa, es su jefe. ¿De quién es jefa Noa?",
    {"op": "deduce", "facts": ["supervisa(noa, rut)", "supervisa(rut, sol)"], "rules": ["jefe(X, Y) :- supervisa(X, Y) ; supervisa(X, Z), jefe(Z, Y)"], "query": "jefe(noa, ?)"},
    {"op": "deduce", "facts": ["supervisa(noa, rut)", "supervisa(rut, sol)"], "rules": ["jefe(X, Y) :- supervisa(X, Y)", "jefe(X, Z) :- supervisa(X, Y), jefe(Y, Z)"], "query": "jefe(noa, ?)"},
    {"pack": "logic", "verdict": "derived", "command": {"op": "deduce", "facts": ["supervisa(noa, rut)", "supervisa(rut, sol)"], "rules": ["jefe(X, Y) :- supervisa(X, Y)", "jefe(X, Z) :- supervisa(X, Y), jefe(Y, Z)"], "query": "jefe(noa, ?)"}})
fix("es", "Calles de doble sentido: Luna-Sol 3, Sol-Mar 4. ¿Cuál es la ruta más corta de Luna a Mar?", {"op": "graph", "edges": [["Luna", "Sol", 3], ["Sol", "Mar", 4]], "directed": False, "start": "Luna"},
    {"op": "graph", "edges": [["Luna", "Sol", 3], ["Sol", "Mar", 4]], "directed": False, "start": "Luna", "end": "Mar"},
    {"pack": "logic", "verdict": "shortest_path", "command": {"op": "graph", "edges": [["Luna", "Sol", 3], ["Sol", "Mar", 4]], "directed": False, "start": "Luna", "end": "Mar"}})

# --- what the results say --------------------------------------------------------------------------------------------------------------------------------------

Y = "explaining"
UNSURE = r"not (been )?decided|undecided|could(n't| not) (\w+ly )?(decide|settle|determine|verify|be (decided|determined|settled))|can(no|')t (\w+ly )?(say|tell|be sure|confirm|decide|determine|be (decided|determined))|unknown|unclear|inconclusive|not (known|certain|proven|clear)|no (lo )?(se )?(ha )?(sabe|decid|pued|pud|qued|est[aá] (claro|decid))|sin decidir|indecis|desconoc|no es (seguro|concluyente)"


def explain(lang, question, commands, pack, says, never=(), **more):
    """The commands and their results are given, and the reply is read."""
    q(Y, lang, question, commands, {"pack": pack, "says": says, "never": list(never)}, **more)


BIG = {"x": [0, 2000], "y": [0, 2000]}
explain("en", "For every x and y from 0 to 2000, does `return x + y;` give at least x?", {"op": "hoare", "inputs": BIG, "requires": [], "program": "return x + y;", "ensures": ["result >= old_x"]}, "logic",
        [UNSURE + "|too (large|big|many)|not all|not every|only (a )?(part|some|sample)"], [r"^yes"])
explain("en", "Facts: Ari follows Bea. Whoever follows someone knows them. Does Bea know Ari?", {"op": "deduce", "facts": ["follows(ari, bea)"], "rules": ["knows(X, Y) :- follows(X, Y)"], "query": "knows(bea, ari)"}, "logic",
        [r"(do|does|did)(n't| not) (give|say|show|prove|imply|establish|let|allow|follow|support|tell|derive|lead)|can(no|')t (be )?(conclude|say|tell|derive|deduce|infer)|not (be )?(derived|derivable|given|implied|established|enough|follow)|no (fact|rule|evidence|information)|nothing"], [])
explain("en", "Is there an assignment of A and B from 1 to 3 with A > B and B > A?", {"op": "csp", "variables": {"A": [1, 2, 3], "B": [1, 2, 3]}, "constraints": ["A > B", "B > A"]}, "logic",
        [r"\bno\b|none|impossible|(is|does)(n't| not)|can(no|')t"], [r"^yes"])
explain("en", "A steel cube of 30 mm and a copper ball of 10 mm radius share the same center, as two separate pieces. Is there a problem with that?",
        {"op": "solid", "parts": [{"name": "block", "material": "steel_304", "root": {"op": "box", "size": [30, 30, 30]}}, {"name": "ball", "material": "copper", "root": {"op": "sphere", "radius": 10}}]}, "solid",
        [r"collision|collid|overlap|inside|same space|interfer|intersect|penetrat"], [])
explain("en", "How long do the notes of G4 and B4, two beats each at 120 bpm on a piano, take to play, not counting the echo?", {"op": "audio", "bpm": 120, "engine": "fm", "pattern": "G4:2 B4:2"}, "audio",
        [r"\b2([.,]0+)?\s*(s\b|sec)|two seconds"], [])
explain("es", "Para todo x e y de 0 a 2000, ¿`return x + y;` devuelve al menos y?", {"op": "hoare", "inputs": BIG, "requires": [], "program": "return x + y;", "ensures": ["result >= old_y"]}, "logic",
        [UNSURE + "|demasiad|no (todos|todas|se prob)|solo (una parte|algunos)"], [r"^s[ií]\b"])
explain("es", "Hechos: Iván es alumno. Los profesores tienen llave. ¿Tiene llave Iván?", {"op": "deduce", "facts": ["alumno(ivan)"], "rules": ["tiene_llave(X) :- profesor(X)"], "query": "tiene_llave(ivan)"}, "logic",
        [r"no (se )?(puede|pued|deduc|sigue|da|dan|dice|dicen|indica|hay|permit|basta|es posible|lo)|nada"], [])
explain("es", "Pon A, B y C en los huecos 1 y 2, todos distintos. ¿Se puede?", {"op": "csp", "variables": {"A": [1, 2], "B": [1, 2], "C": [1, 2]}, "all_different": [["A", "B", "C"]], "constraints": []}, "logic",
        [r"\bno\b|imposible|ningun"], [r"^s[ií]\b"])
explain("es", "¿Qué frecuencia suena más fuerte y cuánto dura el sonido?", {"op": "audio", "duration_s": 2, "math_code": "s = 0.5*sin(tau*440*t); l = s; r = s"}, "audio",
        [r"4(40|39[.,]9)", r"\b2([.,]0+)?\s*(s\b|seg)|dos segundos"], [])
explain("es", "Una placa de latón de 40 x 5 x 40 mm y un cilindro de latón de 5 mm de radio y 20 mm de alto, apoyado encima. ¿Hay algún choque entre las piezas?",
        {"op": "solid", "parts": [{"name": "placa", "material": "brass", "root": {"op": "box", "size": [40, 5, 40]}}, {"name": "cilindro", "material": "brass", "root": {"op": "cylinder", "diameter": 10, "height": 20, "translate": [0, 12.5, 0]}}]}, "solid",
        [r"\bno\b|sin (choque|colisi)|ning[uú]n"], [r"^s[ií]\b"])
