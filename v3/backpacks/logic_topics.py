"""Questions for CGRM-Logic. Each function draws one question with its command, in English or Spanish.

A question comes from the same data as its command, so both say the same. What the engine finds is turned into words by the
`say` of each question, which reads the results and not the command.
"""
from __future__ import annotations

import itertools
import random
import re

from solve import (all_of, atoms, derived, has_cycle, edges, parse, plain, shortest, solutions, solve_csp, solve_graph, solve_theory, solve_truth, table)

Rng = random.Random
PEOPLE = ["Ana", "Luis", "Eva", "Marco", "Nora", "Hugo", "Lena", "Pablo", "Sara", "Diego", "Emma", "Tomas", "Alice", "Bob", "Carla", "Dan", "Erik",
          "Fran", "Gema", "Ivan", "Julia", "Leo", "Mia", "Nico", "Olga", "Raul", "Sofia", "Victor", "Zoe", "Ben", "Clara", "Jon"]


def pick(rng: Rng, *options):
    return rng.choice(options)


def listed(items: list[str], lang: str, last: str | None = None) -> str:
    items = [str(i) for i in items]
    if len(items) < 2:
        return "".join(items)
    word = last or ("and" if lang == "en" else "y")
    if word == "y" and re.match(r"h?i(?!e)", items[-1].lower()):
        word = "e"
    return f"{', '.join(items[:-1])} {word} {items[-1]}"


def capital(text: str) -> str:
    return text[:1].upper() + text[1:]


def logic(question: str, command: dict, verdict: str, say, **more) -> dict:
    return {"question": question, "commands": [command], "answer": {"pack": "logic", "command": command, "verdict": verdict, **more}, "say": say}


# --- does it follow? ----------------------------------------------------------------------------------------------------

# Things in the order in which one can bring the next: its name in a formula, what it says and its opposite, in both languages.
THEMES = [
    [("freeze", "the pipe freezes", "the pipe doesn't freeze", "helada", "la tubería se hiela", "la tubería no se hiela"),
     ("burst", "the pipe bursts", "the pipe doesn't burst", "revienta", "la tubería revienta", "la tubería no revienta"),
     ("flood", "the cellar floods", "the cellar doesn't flood", "inunda", "el sótano se inunda", "el sótano no se inunda"),
     ("claim", "we call the insurance", "we don't call the insurance", "seguro", "llamamos al seguro", "no llamamos al seguro")],
    [("battery_low", "the battery is low", "the battery isn't low", "bateria_baja", "la batería está baja", "la batería no está baja"),
     ("saving", "the phone saves power", "the phone doesn't save power", "ahorro", "el móvil ahorra energía", "el móvil no ahorra energía"),
     ("dim", "the screen dims", "the screen doesn't dim", "atenua", "la pantalla se atenúa", "la pantalla no se atenúa"),
     ("complain", "the user complains", "the user doesn't complain", "queja", "el usuario se queja", "el usuario no se queja")],
    [("strike", "there is a strike", "there is no strike", "huelga", "hay huelga", "no hay huelga"),
     ("late", "the train is late", "the train isn't late", "retraso", "el tren se retrasa", "el tren no se retrasa"),
     ("miss", "Nora misses the meeting", "Nora doesn't miss the meeting", "falta", "Nora falta a la reunión", "Nora no falta a la reunión"),
     ("postpone", "the vote is postponed", "the vote isn't postponed", "aplaza", "la votación se aplaza", "la votación no se aplaza")],
    [("study", "Marco studies", "Marco doesn't study", "estudia", "Marco estudia", "Marco no estudia"),
     ("pass", "Marco passes the course", "Marco doesn't pass the course", "aprueba", "Marco aprueba el curso", "Marco no aprueba el curso"),
     ("grant", "Marco keeps the grant", "Marco doesn't keep the grant", "beca", "Marco conserva la beca", "Marco no conserva la beca"),
     ("stay", "Marco stays in the city", "Marco doesn't stay in the city", "queda", "Marco se queda en la ciudad", "Marco no se queda en la ciudad")],
    [("rain", "it rains", "it doesn't rain", "llueve", "llueve", "no llueve"),
     ("wet", "the pitch is wet", "the pitch isn't wet", "mojado", "el campo está mojado", "el campo no está mojado"),
     ("cancel", "the match is cancelled", "the match isn't cancelled", "suspende", "el partido se suspende", "el partido no se suspende"),
     ("refund", "the tickets are refunded", "the tickets aren't refunded", "devuelven", "se devuelven las entradas", "no se devuelven las entradas")],
    [("leak", "there is a memory leak", "there is no memory leak", "fuga", "hay una fuga de memoria", "no hay ninguna fuga de memoria"),
     ("slow", "the server slows down", "the server doesn't slow down", "lento", "el servidor va lento", "el servidor no va lento"),
     ("timeout", "the requests time out", "the requests don't time out", "caducan", "las peticiones caducan", "las peticiones no caducan"),
     ("alert", "an alert is sent", "no alert is sent", "aviso", "se envía un aviso", "no se envía ningún aviso")],
    [("drought", "there is a drought", "there is no drought", "sequia", "hay sequía", "no hay sequía"),
     ("poor_harvest", "the harvest is poor", "the harvest isn't poor", "mala_cosecha", "la cosecha es mala", "la cosecha no es mala"),
     ("price_up", "the price of bread goes up", "the price of bread doesn't go up", "sube_pan", "sube el precio del pan", "no sube el precio del pan"),
     ("import_wheat", "the country imports wheat", "the country doesn't import wheat", "importa", "el país importa trigo", "el país no importa trigo")],
    [("dust", "there is dust on the lens", "there is no dust on the lens", "polvo", "hay polvo en la lente", "no hay polvo en la lente"),
     ("spots", "the photos have spots", "the photos don't have spots", "manchas", "las fotos salen con manchas", "las fotos no salen con manchas"),
     ("repeat", "the session is repeated", "the session isn't repeated", "repite", "la sesión se repite", "la sesión no se repite"),
     ("extra_day", "we need an extra day", "we don't need an extra day", "otro_dia", "necesitamos otro día", "no necesitamos otro día")],
    [("fever", "the thermometer shows more than 38", "the thermometer doesn't show more than 38", "fiebre", "el termómetro marca más de 38", "el termómetro no marca más de 38"),
     ("call", "the school calls the parents", "the school doesn't call the parents", "llama", "el colegio llama a los padres", "el colegio no llama a los padres"),
     ("home", "the child goes home", "the child doesn't go home", "casa", "el niño se va a casa", "el niño no se va a casa"),
     ("skip_trip", "the child misses the trip", "the child doesn't miss the trip", "sin_excursion", "el niño se pierde la excursión", "el niño no se pierde la excursión")],
    [("merge", "the branch is merged", "the branch isn't merged", "fusiona", "se fusiona la rama", "no se fusiona la rama"),
     ("build", "the build starts", "the build doesn't start", "compila", "empieza la compilación", "no empieza la compilación"),
     ("release", "a release comes out", "no release comes out", "publica", "sale una versión", "no sale ninguna versión"),
     ("notes", "the notes are published", "the notes aren't published", "notas", "se publican las notas", "no se publican las notas")],
    [("moon", "the moon is full", "the moon isn't full", "llena", "hay luna llena", "no hay luna llena"),
     ("tide", "the tide is high", "the tide isn't high", "marea", "la marea está alta", "la marea no está alta"),
     ("closed", "the coast road is closed", "the coast road isn't closed", "cortada", "la carretera de la costa está cortada", "la carretera de la costa no está cortada"),
     ("detour", "the bus takes the detour", "the bus doesn't take the detour", "desvio", "el autobús toma el desvío", "el autobús no toma el desvío")],
    [("yeast", "the yeast is alive", "the yeast isn't alive", "levadura", "la levadura está viva", "la levadura no está viva"),
     ("rises", "the dough rises", "the dough doesn't rise", "sube", "la masa sube", "la masa no sube"),
     ("fluffy", "the bread is fluffy", "the bread isn't fluffy", "esponjoso", "el pan sale esponjoso", "el pan no sale esponjoso"),
     ("sells", "the bread sells out", "the bread doesn't sell out", "agota", "el pan se agota", "el pan no se agota")],
    [("signed", "the contract is signed", "the contract isn't signed", "firma", "se firma el contrato", "no se firma el contrato"),
     ("paid", "the advance is paid", "the advance isn't paid", "anticipo", "se paga el anticipo", "no se paga el anticipo"),
     ("starts", "the work starts", "the work doesn't start", "empieza", "empieza la obra", "no empieza la obra"),
     ("noise", "the neighbours complain", "the neighbours don't complain", "protestan", "los vecinos protestan", "los vecinos no protestan")],
    [("wind", "the wind is strong", "the wind isn't strong", "viento", "hace mucho viento", "no hace mucho viento"),
     ("ferry", "the ferry stays in port", "the ferry doesn't stay in port", "amarrado", "el ferri se queda en el puerto", "el ferri no se queda en el puerto"),
     ("hotel", "Eva spends the night on the island", "Eva doesn't spend the night on the island", "noche", "Eva pasa la noche en la isla", "Eva no pasa la noche en la isla"),
     ("absent", "Eva misses work", "Eva doesn't miss work", "ausente", "Eva falta al trabajo", "Eva no falta al trabajo")],
]
# Tree -> words. A tree is a name, ("!", name) or a pair of trees with "->", "||", "^" or "&&".


class Theme:
    def __init__(self, rng: Rng, lang: str) -> None:
        self.rng, self.lang, self.en = rng, lang, lang == "en"
        k = 0 if self.en else 3
        rows = rng.choice(THEMES)
        self.names = [r[k] for r in rows]
        self.yes = {r[k]: r[k + 1] for r in rows}
        self.no = {r[k]: r[k + 2] for r in rows}

    def words(self, tree) -> str:
        rng, en = self.rng, self.en
        if isinstance(tree, str):
            return self.yes[tree]
        if tree[0] == "!":
            return self.no[tree[1]]
        a, b = self.words(tree[1]), self.words(tree[2])
        if tree[0] == "->":
            return pick(rng, f"if {a}, then {b}", f"if {a}, {b}", f"whenever {a}, {b}", f"{b} if {a}") if en else pick(rng, f"si {a}, entonces {b}", f"si {a}, {b}", f"siempre que {a}, {b}", f"{b} si {a}")
        if tree[0] == "only":
            return f"{a} only if {b}" if en else f"{a} solo si {b}"
        if tree[0] == "unless":
            return f"{a} unless {b}" if en else f"{a}, salvo si {b}"
        if tree[0] == "||":
            return f"{a} or {b}, or both" if en else f"{a} o {b}, o las dos cosas"
        if tree[0] == "^":
            return f"either {a} or {b}, but not both" if en else f"o {a} o {b}, pero no las dos cosas"
        return f"{a} and {b}" if en else f"{a} y {b}"


def formula(tree, inside: bool = False) -> str:
    if isinstance(tree, str):
        return tree
    if tree[0] == "!":
        return f"!{formula(tree[1], True)}"
    op, a, b = tree
    if op == "only":
        op = "->"
    if op == "unless":
        return formula(("->", opposite(b), a), inside)
    text = f"{formula(a, True)} {op} {formula(b, True)}"
    return f"({text})" if inside else text


def opposite(tree):
    return tree[1] if tree[0] == "!" else ("!", tree)


def shown(case: dict, theme: Theme) -> str:
    """A case of the engine, in words."""
    return listed([(theme.yes if v == "true" else theme.no)[k] for k, v in case.items()], theme.lang)


def as_checked(command: dict, lang: str) -> str:
    """What was checked, since the engine can't know whether it is what the question says."""
    if command["op"] == "entails":
        text = "; ".join(f"`{p}`" for p in command["premises"]) + (" gives " if lang == "en" else " da ") + f"`{command['conclusion']}`"
    elif command["op"] == "equivalent":
        text = f"`{command['lhs']}`" + (" and " if lang == "en" else " y ") + f"`{command['rhs']}`"
    else:
        text = f"`{command['formula']}`"
    return f"I checked it written as {text}." if lang == "en" else f"Lo he comprobado escrito así: {text}."


def arguments(rng: Rng, lang: str) -> dict:
    t = Theme(rng, lang)
    k = rng.randrange(3)
    a, b = t.names[k], t.names[k + 1]
    c = rng.choice([n for n in t.names if n not in (a, b)])
    x, y, z = t.names[0], t.names[1], t.names[2]
    n = lambda v: ("!", v)
    premises, conclusion = rng.choice([
        ([("->", a, b), a], b), ([("->", a, b), n(b)], n(a)), ([("->", a, b), n(b)], n(a)), ([("->", a, b), b], a), ([("->", a, b), b], a), ([("->", a, b), n(a)], n(b)),
        ([("->", a, b), n(a)], n(b)), ([("->", x, y), ("->", y, z)], ("->", x, z)), ([("->", x, y), ("->", y, z), n(z)], n(x)), ([("->", x, y), ("->", y, z), x], z),
        ([("->", x, y), ("->", y, z), z], x), ([("->", a, b)], ("->", b, a)), ([("->", a, b)], ("->", n(b), n(a))), ([("->", a, b)], ("->", n(a), n(b))),
        ([("||", a, c), n(a)], c), ([("||", a, c), a], n(c)), ([("^", a, c), a], n(c)), ([("^", a, c), n(c)], a), ([("only", a, b), a], b), ([("only", a, b), b], a),
        ([("only", a, b), n(b)], n(a)), ([("unless", a, c), n(c)], a), ([("unless", a, c), c], n(a)), ([("||", x, y), ("->", x, z), ("->", y, z)], z),
        ([("->", ("&&", x, y), z), x, n(z)], n(y)), ([("->", ("&&", x, y), z), x], z), ([("->", x, z), ("->", y, z)], ("->", x, y)), ([("->", a, b), a, n(b)], c)])
    said = [t.words(p) for p in premises]
    order = list(range(len(said)))
    if rng.random() < 0.25:
        rng.shuffle(order)
    said, premises = [said[i] for i in order], [premises[i] for i in order]
    end = t.words(conclusion)
    if isinstance(conclusion, tuple) and conclusion[0] == "->":
        end = (f"if {t.words(conclusion[1])}, {t.words(conclusion[2])}" if lang == "en" else f"si {t.words(conclusion[1])}, {t.words(conclusion[2])}")
    facts = " ".join(capital(s) + "." for s in said)
    if lang == "en":
        question = pick(rng, f"{facts} Does it follow that {end}?", f"{facts} Can I conclude that {end}?", f"Premises: {'; '.join(said)}. Conclusion: {end}. Is the argument valid?",
                        f"Suppose that this is true. {facts} Is it then certain that {end}?", f"{facts} My colleague says that therefore {end}. Is that logically right?",
                        f"Is this reasoning sound? {facts} So {end}.")
    else:
        question = pick(rng, f"{facts} ¿Se deduce que {end}?", f"{facts} ¿Puedo concluir que {end}?", f"Premisas: {'; '.join(said)}. Conclusión: {end}. ¿Es válido el argumento?",
                        f"Supón que esto es cierto. {facts} ¿Es entonces seguro que {end}?", f"{facts} Mi compañera dice que por lo tanto {end}. ¿Es correcto por lógica?",
                        f"¿Está bien este razonamiento? {facts} Así que {end}.")
    command = {"op": "entails", "premises": [formula(p) for p in premises], "conclusion": formula(conclusion)}

    def say(results: list[dict]) -> str:
        r = results[-1]
        if r["verdict"] == "follows":
            text = pick(rng, f"Yes, it follows: whenever the premises hold, {end}.", f"Yes. The premises can't all be true without this one: {end}.") if lang == "en" else pick(rng, f"Sí, se deduce: siempre que se cumplen las premisas, {end}.", f"Sí. Las premisas no pueden ser todas ciertas sin que lo sea esto: {end}.")
        elif r["verdict"] == "premises_contradict":
            text = ("The premises contradict each other, so they can't all be true and anything would follow from them. The argument proves nothing." if lang == "en"
                    else "Las premisas se contradicen: no pueden ser todas ciertas, y de ellas saldría cualquier cosa. El argumento no demuestra nada.")
        else:
            case = shown(r["counterexample"], t)
            text = pick(rng, f"No, it doesn't follow. The premises also hold in this case: {case}.", f"No. There is a case that meets the premises and not the conclusion: {case}.") if lang == "en" else pick(rng, f"No, no se deduce. Las premisas también se cumplen en este caso: {case}.", f"No. Hay un caso que cumple las premisas y no la conclusión: {case}.")
        return f"{text} {as_checked(command, lang)}"
    return logic(question, command, solve_truth(command), say)


# --- who is lying ---------------------------------------------------------------------------------------------------------

ISLES = {"en": [("everyone is either a knight, whose words are all true, or a knave, whose words are all false", "a knight", "a knave", "Island puzzle: "), ("the blue robots always tell the truth and the red ones always lie", "blue", "red", "In a workshop "),
                ("each player is a villager, who always tells the truth, or a wolf, who always lies", "a villager", "a wolf", "In a game "), ("honest people never lie and liars never tell the truth", "honest", "a liar", "In a village ")],
         "es": [("hay caballeros, que solo dicen cosas ciertas, y bribones, que solo dicen cosas falsas", "de los caballeros", "de los bribones", "Problema de la isla: "), ("los robots azules dicen siempre la verdad y los rojos mienten siempre", "azul", "rojo", "En un taller, "),
                ("cada jugador es del pueblo, y dice siempre la verdad, o lobo, y miente siempre", "del pueblo", "lobo", "En un juego, "), ("unas personas dicen siempre la verdad y las demás mienten siempre", "de las que dicen la verdad", "de las que mienten", "En un pueblo, ")]}


def liars(rng: Rng, lang: str) -> dict:
    en = lang == "en"
    rule, good, bad, start = rng.choice(ISLES[lang])
    who = rng.sample(PEOPLE, rng.choice([2, 2, 3]))
    lines, parts = [], []
    for me in who if rng.random() < 0.8 else who[:-1]:
        other = rng.choice([p for p in who if p != me])
        third = next((p for p in who if p not in (me, other)), None)
        options = [(f"{other} is {bad}", f"{other} es {bad}", f"!{other}"), (f"{other} is {good}", f"{other} es {good}", other),
                   (f"{other} and I are of the same kind", f"{other} y yo somos del mismo tipo", f"({me} <-> {other})"),
                   (f"{other} and I are of different kinds", f"{other} y yo somos de tipos distintos", f"({me} ^ {other})"),
                   (f"at least one of us two, {other} or me, is {bad}", f"al menos uno de los dos, {other} o yo, es {bad}", f"(!{me} || !{other})"),
                   (f"{other} and I are both {bad}".replace("both a ", "both "), f"{other} y yo somos los dos {bad}", f"(!{me} && !{other})")]
        if third:
            options += [(f"{other} is {bad} and {third} is {good}", f"{other} es {bad} y {third} es {good}", f"(!{other} && {third})"),
                        (f"{other} or {third} is {good}, or both are", f"{other} o {third} es {good}, o lo son los dos", f"({other} || {third})")]
        said_en, said_es, claim_ = rng.choice(options)
        if en and "both knave" in said_en:
            said_en = said_en.replace("both knave", "both knaves")
        said_en = said_en.replace("both wolf", "both wolves").replace("both liar", "both liars")
        said_es = said_es.replace("los dos rojo", "los dos rojos").replace("los dos lobo", "los dos lobos")
        lines.append(pick(rng, f"{me} says: '{said_en}.'", f"{me}: '{capital(said_en)}.'") if en else pick(rng, f"{me} dice: «{said_es}».", f"{me}: «{capital(said_es)}»."))
        parts.append(f"({me} <-> {claim_})")
    ask = pick(rng, "What is each one?", "Who tells the truth?", f"Can you find out what {listed(who, lang)} are?") if en else pick(rng, "¿Qué es cada uno?", "¿Quién dice la verdad?", f"¿Puedes averiguar qué son {listed(who, lang)}?")
    command = {"op": "sat", "formula": " && ".join(parts)}
    question = f"{start}{rule}. {' '.join(lines)} {ask}"

    def say(results: list[dict]) -> str:
        r = results[-1]
        if r["verdict"] == "impossible":
            text = "It can't happen: no way of sharing out truth and lies fits what they say." if en else "No puede ser: ningún reparto de verdades y mentiras encaja con lo que dicen."
        else:
            each = [f"{k} is {good if v == 'true' else bad}" if en else f"{k} es {good if v == 'true' else bad}" for k, v in r["example"].items()]
            text = (f"This fits everything they say: {listed(each, lang)}. The check gives one case that works, and there could be others." if en
                    else f"Esto encaja con todo lo que dicen: {listed(each, lang)}. La comprobación da un caso que cumple, y podría haber otros.")
        return f"{text} {as_checked(command, lang)}"
    return logic(question, command, solve_truth(command), say)


# --- always true, or the same ------------------------------------------------------------------------------------------------

FLAGS = {"en": ["isOpen", "hasStock", "isMember", "expired", "ready", "loggedIn", "isWeekend", "hasKey", "blocked", "verified", "dirty", "visible", "cached", "isEmpty"],
         "es": ["abierto", "hayStock", "esSocio", "caducado", "listo", "conectado", "festivo", "tieneLlave", "bloqueado", "verificado", "sucio", "visible", "guardado", "vacio"]}
LAWS = [("!(A && B)", "!A || !B"), ("!(A || B)", "!A && !B"), ("A -> B", "!A || B"), ("A -> B", "!B -> !A"), ("A && (B || C)", "(A && B) || (A && C)"), ("A || (B && C)", "(A || B) && (A || C)"),
        ("A || (A && B)", "A"), ("!(!A && B)", "A || !B"), ("A ^ B", "(A || B) && !(A && B)"), ("A <-> B", "(A && B) || (!A && !B)"), ("(A && B) -> C", "A -> (B -> C)"),
        ("(A && B) || (A && !B)", "A"), ("A && (!A || B)", "A && B")]
NOT_LAWS = [("!(A && B)", "!A && !B"), ("!(A || B)", "!A || !B"), ("A -> B", "B -> A"), ("A -> B", "!A -> !B"), ("A && (B || C)", "(A && B) || C"), ("A || (B && C)", "(A || B) && C"),
            ("!(!A && B)", "A && !B"), ("A ^ B", "A || B"), ("(A || B) && C", "A || (B && C)"), ("!A || B", "A || !B"), ("(A && B) -> C", "(A -> C) && (B -> C)")]
ALWAYS = ["A || !A", "(A && B) -> A", "A -> (A || B)", "((A -> B) && A) -> B", "((A -> B) && !B) -> !A", "(A -> B) || A", "((A || B) && !A) -> B", "((A -> C) && (B -> C)) -> ((A || B) -> C)", "!(A && !A)"]
NOT_ALWAYS = ["A -> (A && B)", "(A || B) -> A", "((A -> B) && B) -> A", "((A -> B) && !A) -> !B", "(A || B) -> (A && B)", "(A -> C) -> ((A || B) -> C)", "A || B", "(A ^ B) -> A"]


def formulas(rng: Rng, lang: str) -> dict:
    en = lang == "en"
    code = rng.random() < 0.6
    names = rng.sample(FLAGS[lang], 3) if code else rng.choice([["p", "q", "r"], ["a", "b", "c"], ["x", "y", "z"], ["P", "Q", "R"]])
    fill = lambda text: re.sub(r"[ABC]", lambda m: names["ABC".index(m[0])], text)
    kind = rng.random()
    if kind < 0.55:
        pool = [p for p in (LAWS if rng.random() < 0.5 else NOT_LAWS) if not code or "->" not in p[0] + p[1]]
        lhs, rhs = map(fill, rng.choice(pool))
        if rng.random() < 0.3:
            lhs, rhs = rhs, lhs
        command = {"op": "equivalent", "lhs": lhs, "rhs": rhs}
        if code:
            question = pick(rng, f"Can I replace `{lhs}` with `{rhs}` in this `if` without changing what it does?", f"Someone simplified `{lhs}` to `{rhs}`. Do both conditions mean the same?",
                            f"In a code review I see `{rhs}` where there was `{lhs}`. Is it an equivalent condition?") if en else pick(rng, f"¿Puedo cambiar `{lhs}` por `{rhs}` en este `if` sin que cambie lo que hace?",
                            f"Alguien simplificó `{lhs}` a `{rhs}`. ¿Significan lo mismo las dos condiciones?", f"En una revisión de código veo `{rhs}` donde estaba `{lhs}`. ¿Es una condición equivalente?")
        else:
            question = pick(rng, f"Are {lhs} and {rhs} logically equivalent?", f"Do these two formulas always have the same truth value: {lhs} and {rhs}?") if en else pick(rng, f"¿Son lógicamente equivalentes {lhs} y {rhs}?", f"¿Tienen siempre el mismo valor de verdad estas dos fórmulas: {lhs} y {rhs}?")
    elif kind < 0.8:
        text = fill(rng.choice(ALWAYS if rng.random() < 0.5 else NOT_ALWAYS))
        command = {"op": "tautology", "formula": text}
        question = pick(rng, f"Is the formula {text} a tautology?", f"Does {text} hold for every truth value of its letters?", f"Check whether `{text}` can ever be false.") if en else pick(rng, f"¿Es una tautología la fórmula {text}?", f"¿Se cumple {text} con cualquier valor de sus letras?", f"Comprueba si `{text}` puede ser falsa alguna vez.")
    else:
        clauses = [" || ".join(rng.choice(["", "!"]) + v for v in rng.sample("ABC", rng.choice([2, 2, 3]))) for _ in range(rng.randint(3, 6))]
        text = fill(" && ".join(f"({c})" for c in dict.fromkeys(clauses)))
        command = {"op": "sat", "formula": text}
        question = pick(rng, f"Is {text} satisfiable?", f"Find values that make this true: {text}", f"Can all of this be true at once? {text}") if en else pick(rng, f"¿Es satisfacible {text}?", f"Busca valores que hagan verdadera esta fórmula: {text}", f"¿Puede cumplirse todo esto a la vez? {text}")

    def say(results: list[dict]) -> str:
        r = results[-1]
        case = listed([f"{k} = {('true' if v == 'true' else 'false') if en else ('verdadero' if v == 'true' else 'falso')}" for k, v in (r.get("counterexample") or r.get("example") or {}).items()], lang)
        return {"equivalent": ("Yes, they are equivalent: they agree in every case.", "Sí, son equivalentes: coinciden en todos los casos."),
                "not_equivalent": (f"No, they aren't equivalent. They differ with {case}.", f"No, no son equivalentes. Dan distinto con {case}."),
                "always_true": ("Yes, it is always true: no case makes it false.", "Sí, es siempre verdadera: ningún caso la hace falsa."),
                "not_always": (f"No, it isn't always true. It is false with {case}.", f"No, no es siempre verdadera. Es falsa con {case}."),
                "possible": (f"Yes. For example, it is true with {case}.", f"Sí. Por ejemplo, es verdadera con {case}."),
                "impossible": ("No. No values make it true.", "No. Ningún valor la hace verdadera.")}[r["verdict"]][not en]
    return logic(question, command, solve_truth(command), say)


# --- puzzles --------------------------------------------------------------------------------------------------------------------

PLACES = {"en": [("lockers", "locker"), ("desks", "desk"), ("shelves", "shelf"), ("parking spaces", "space"), ("cabins", "cabin"), ("floors", "floor"), ("lanes", "lane")],
          "es": [("taquillas", "la taquilla"), ("mesas", "la mesa"), ("estantes", "el estante"), ("plazas de garaje", "la plaza"), ("cabañas", "la cabaña"), ("plantas", "la planta"), ("calles de la piscina", "la calle")]}


def positions(rng: Rng, lang: str) -> dict | None:
    """People in numbered places, or in days, with true conditions until few answers are left."""
    en = lang == "en"
    n = rng.choice([3, 3, 4, 4, 5])
    who = rng.sample(PEOPLE, n)
    top = n if rng.random() < 0.8 else n + 1
    truth = dict(zip(who, rng.sample(range(1, top + 1), n)))
    plural, one = rng.choice(PLACES[lang])
    options = []
    for a, b in itertools.permutations(who, 2):
        if truth[a] < truth[b]:
            options.append((f"{a} has a lower number than {b}", f"{a} tiene un número menor que {b}", f"{a} < {b}"))
        if abs(truth[a] - truth[b]) == 1 and a < b:
            options.append((f"{a} and {b} are next to each other", f"{a} y {b} están al lado", f"abs({a} - {b}) == 1"))
        elif a < b:
            options.append((f"{a} and {b} are not next to each other", f"{a} y {b} no están al lado", f"abs({a} - {b}) != 1"))
        if truth[b] - truth[a] == 1:
            options.append((f"{b} is right after {a}", f"{b} va justo después de {a}", f"{b} == {a} + 1"))
    for a in who:
        no = rng.choice([v for v in range(1, top + 1) if v != truth[a]])
        options.append((f"{a} isn't in {one} {no}", f"{a} no está en {one} {no}", f"{a} != {no}"))
        options.append((f"{a} is in {one} {truth[a]}", f"{a} está en {one} {truth[a]}", f"{a} == {truth[a]}"))
    rng.shuffle(options)
    command = {"op": "csp", "variables": {w: list(range(1, top + 1)) for w in who}, "all_different": [who], "constraints": []}
    said, seen = [], set()
    goal = rng.choice([1, 1, 1, 2])
    for o in options:
        names = frozenset(re.findall(r"[A-Z]\w+", o[2]))
        if names in seen:
            continue
        before = len(solutions(command))
        command["constraints"].append(o[2])
        if len(solutions(command)) == before:
            command["constraints"].pop()
            continue
        seen.add(names)
        said.append(o[not en])
        if len(solutions(command)) <= goal:
            break
    if rng.random() < 0.12:
        a, b = rng.sample(who, 2)
        if truth[a] < truth[b]:
            a, b = b, a
        said.append(f"{a} has a lower number than {b}" if en else f"{a} tiene un número menor que {b}")
        command["constraints"].append(f"{a} < {b}")
    rules = listed(said, lang)
    question = pick(rng, f"Logic puzzle: {listed(who, lang)} have {plural} numbered 1 to {top}, one each. {capital(rules)}. Where is each one?",
                    f"I have {plural} from 1 to {top} for {listed(who, lang)}, one per person. Conditions: {'; '.join(said)}. Find an assignment.") if en else pick(rng,
                    f"Acertijo: {listed(who, lang)} tienen {plural} numeradas del 1 al {top}, una cada uno. {capital(rules)}. ¿Dónde está cada uno?",
                    f"Tengo {plural} del 1 al {top} para {listed(who, lang)}, una por persona. Condiciones: {'; '.join(said)}. Busca una asignación.")
    if not en and plural == "estantes":
        question = question.replace("numeradas", "numerados").replace("una cada uno", "uno cada uno").replace("una por persona", "uno por persona")
    return puzzle(rng, lang, question, command)


def puzzle(rng: Rng, lang: str, question: str, command: dict) -> dict:
    en = lang == "en"

    def say(results: list[dict]) -> str:
        r = results[-1]
        found = listed([f"{k} = {v}" for k, v in r.get("solution", {}).items()], lang)
        return {"one_solution": (f"There is only one answer: {found}.", f"Solo hay una respuesta: {found}."),
                "a_solution": (f"This works: {found}. There can be others.", f"Esto cumple: {found}. Puede haber otras."),
                "no_solution": ("It can't be done: no assignment meets every condition.", "No se puede: ninguna asignación cumple todas las condiciones.")}[r["verdict"]][not en]
    return logic(question, command, solve_csp(command), say)


def numbers(rng: Rng, lang: str) -> dict | None:
    en = lang == "en"
    kind = rng.choice(["two", "ages", "three", "coins", "colors"])
    if kind == "two":
        top = rng.choice([10, 12, 15, 20])
        x, y = sorted(rng.sample(range(1, top + 1), 2))
        first, second = rng.sample([(f"add up to {x + y}", f"suman {x + y}", f"a + b == {x + y}"), (f"multiply to {x * y}", f"multiplicados dan {x * y}", f"a * b == {x * y}"), (f"differ by {y - x}", f"se llevan {y - x}", f"b - a == {y - x}")], 2)
        command = {"op": "csp", "variables": {k: list(range(1, top + 1)) for k in "ab"}, "constraints": [first[2], second[2], "a < b"]}
        question = pick(rng, f"Number riddle: two whole numbers a and b between 1 and {top}, with a less than b, {first[0]} and {second[0]}. Which are they?") if en else pick(rng, f"Adivinanza de números: dos números enteros a y b entre 1 y {top}, con a menor que b, {first[1]} y {second[1]}. ¿Cuáles son?")
    elif kind == "ages":
        p, q = rng.sample(PEOPLE, 2)
        young, times = rng.randint(2, 9), rng.choice([2, 3, 4])
        top = 40
        command = {"op": "csp", "variables": {p: list(range(1, top + 1)), q: list(range(1, top + 1))}, "constraints": [f"{p} == {times} * {q}", f"{p} + {q} == {young * (times + 1)}"]}
        question = (f"Age puzzle: {p} is {times} times as old as {q}, and their ages add up to {young * (times + 1)}. Both are between 1 and {top}. How old are they?" if en
                    else f"Rompecabezas de edades: {p} tiene {times} veces la edad de {q} y sus edades suman {young * (times + 1)}. Los dos tienen entre 1 y {top} años. ¿Qué edad tienen?")
    elif kind == "three":
        top = rng.choice([7, 8, 9])
        x, y, z = sorted(rng.sample(range(1, top + 1), 3))
        command = {"op": "csp", "variables": {k: list(range(1, top + 1)) for k in "xyz"}, "all_different": [["x", "y", "z"]], "constraints": [f"x + y + z == {x + y + z}", f"z - x == {z - x}", "x < y", "y < z"]}
        question = (f"Find three different digits x < y < z from 1 to {top} whose sum is {x + y + z} and with z - x = {z - x}. It's a small constraint puzzle." if en
                    else f"Busca tres cifras distintas x < y < z del 1 al {top} que sumen {x + y + z} y con z - x = {z - x}. Es un rompecabezas con restricciones.")
    elif kind == "coins":
        five, two = rng.randint(1, 9), rng.randint(1, 9)
        command = {"op": "csp", "variables": {"fives": list(range(0, 21)), "twos": list(range(0, 21))} if en else {"cincos": list(range(0, 21)), "doses": list(range(0, 21))},
                   "constraints": [f"5 * {'fives' if en else 'cincos'} + 2 * {'twos' if en else 'doses'} == {5 * five + 2 * two}", f"{'fives' if en else 'cincos'} + {'twos' if en else 'doses'} == {five + two}"]}
        question = (f"Puzzle: I have {five + two} chips, some worth 5 points and the rest worth 2, and {5 * five + 2 * two} points in all. How many of each do I have, with 20 of each at most?" if en
                    else f"Acertijo: tengo {five + two} fichas, unas de 5 puntos y el resto de 2, y en total {5 * five + 2 * two} puntos. ¿Cuántas tengo de cada una, con 20 de cada como máximo?")
    else:
        areas = rng.sample(["north", "south", "east", "west", "centre"] if en else ["norte", "sur", "este", "oeste", "centro"], rng.choice([3, 4]))
        touching = [p for p in itertools.combinations(areas, 2) if rng.random() < 0.75]
        if len(touching) < 2:
            return None
        colors = rng.choice([2, 3])
        command = {"op": "csp", "variables": {a: list(range(1, colors + 1)) for a in areas}, "constraints": [f"{a} != {b}" for a, b in touching]}
        pairs = listed([f"{a}-{b}" for a, b in touching], lang)
        question = (f"Colour a map with {colors} colours (1 to {colors}) so that neighbours differ. Regions: {listed(areas, lang)}. Neighbours: {pairs}. Is there a way? Treat it as a constraint puzzle." if en
                    else f"Colorea un mapa con {colors} colores (del 1 al {colors}) de modo que los vecinos sean distintos. Regiones: {listed(areas, lang)}. Vecinas: {pairs}. ¿Se puede? Trátalo como un rompecabezas con restricciones.")
    return puzzle(rng, lang, question, command)


def days(rng: Rng, lang: str) -> dict | None:
    """Tasks in slots of a timetable."""
    en = lang == "en"
    jobs = rng.sample(["paint", "sand", "tidy", "measure", "pack", "test", "photo", "print"] if en else ["pintar", "lijar", "ordenar", "medir", "empaquetar", "probar", "fotografiar", "imprimir"], rng.choice([3, 4]))
    top = len(jobs) + rng.choice([0, 1, 2])
    truth = dict(zip(jobs, sorted(rng.sample(range(1, top + 1), len(jobs)))))
    pairs = list(zip(jobs, jobs[1:]))
    said, constraints = [], []
    for a, b in rng.sample(pairs, len(pairs)):
        gap = truth[b] - truth[a]
        if rng.random() < 0.3:
            said.append(f"{b} comes exactly {gap} {'slot' if gap == 1 else 'slots'} after {a}" if en else f"{b} va exactamente {gap} {'turno' if gap == 1 else 'turnos'} después de {a}")
            constraints.append(f"{b} - {a} == {gap}")
        else:
            said.append(f"{a} goes before {b}" if en else f"{a} va antes que {b}")
            constraints.append(f"{a} < {b}")
    fixed = rng.choice(jobs)
    said.append(f"{fixed} has to be in slot {truth[fixed]}" if en else f"{fixed} tiene que ir en el turno {truth[fixed]}")
    constraints.append(f"{fixed} == {truth[fixed]}")
    if rng.random() < 0.15:
        a, b = pairs[0]
        said.append(f"{b} goes before {a}" if en else f"{b} va antes que {a}")
        constraints.append(f"{b} < {a}")
    command = {"op": "csp", "variables": {j: list(range(1, top + 1)) for j in jobs}, "all_different": [jobs], "constraints": constraints}
    question = (f"Make a schedule with slots 1 to {top} for these jobs, never two in the same slot: {listed(jobs, lang)}. {capital('; '.join(said))}." if en
                else f"Haz un horario con los turnos del 1 al {top} para estas tareas, nunca dos en el mismo turno: {listed(jobs, lang)}. {capital('; '.join(said))}.")
    return puzzle(rng, lang, question, command)


# --- facts and rules ------------------------------------------------------------------------------------------------------------------

def rules(rng: Rng, lang: str) -> dict:
    en = lang == "en"
    who = rng.sample(PEOPLE, 6)
    low = {w: w.lower() for w in who}
    a, b, c, d, e, f = who
    kind = rng.choice(["grand", "ancestor", "role", "team", "boss", "flight", "part", "sibling"])
    if kind == "grand":
        rel = "parent" if en else "progenitor"
        facts = [(a, b), (b, c), (d, e)]
        said = [f"{x} is a parent of {y}" if en else f"{x} tiene una criatura llamada {y}" for x, y in facts]
        command = {"facts": [f"{rel}({low[x]}, {low[y]})" for x, y in facts], "rules": [f"{'grandparent' if en else 'abuelo'}(X, Z) :- {rel}(X, Y), {rel}(Y, Z)"]}
        head = "grandparent" if en else "abuelo"
        ask, query = rng.choice([(f"Who is a grandparent of {c}?" if en else f"¿Quién es abuelo o abuela de {c}?", f"{head}(?, {low[c]})"), (f"Is {a} a grandparent of {c}?" if en else f"¿Es {a} abuelo o abuela de {c}?", f"{head}({low[a]}, {low[c]})"),
                                 (f"Is {d} a grandparent of {c}, from these facts?" if en else f"Según estos hechos, ¿es {d} abuelo o abuela de {c}?", f"{head}({low[d]}, {low[c]})")])
    elif kind == "ancestor":
        rel, head = ("child", "ancestor") if en else ("hijo", "antepasado")
        facts = [(b, a), (c, b), (d, c)]
        said = [f"{x} is a child of {y}" if en else f"{y} tuvo a {x}" for x, y in facts]
        command = {"facts": [f"{rel}({low[x]}, {low[y]})" for x, y in facts], "rules": [f"{head}(X, Y) :- {rel}(Y, X)", f"{head}(X, Z) :- {head}(X, Y), {rel}(Z, Y)"]}
        ask, query = rng.choice([(f"Which ancestors of {d} do we know?" if en else f"¿Qué antepasados de {d} conocemos?", f"{head}(?, {low[d]})"), (f"Is {a} an ancestor of {d}?" if en else f"¿Es {a} un antepasado de {d}?", f"{head}({low[a]}, {low[d]})"),
                                 (f"Is {d} an ancestor of {a}?" if en else f"¿Es {d} un antepasado de {a}?", f"{head}({low[d]}, {low[a]})")])
    elif kind == "role":
        r1, r2, r3, can, act = rng.choice([("nurse", "doctor", "porter", "can_prescribe", "prescribe medicines"), ("author", "reviewer", "guest", "can_approve", "approve changes"), ("trainee", "manager", "visitor", "can_sign", "sign orders")] if en else
                                          [("enfermero", "medico", "celador", "puede_recetar", "recetar medicinas"), ("autor", "revisor", "invitado", "puede_aprobar", "aprobar cambios"), ("becario", "gerente", "visita", "puede_firmar", "firmar pedidos")])
        facts = [(r1, a), (r2, b), (r3, c), (r2, d)]
        said = [f"{x} has the role {r}" if en else f"{x} tiene el rol {r}" for r, x in facts]
        command = {"facts": [f"{r}({low[x]})" for r, x in facts], "rules": [f"{can}(X) :- {r2}(X)"]}
        said.append(f"whoever has the role {r2} can {act}" if en else f"quien tiene el rol {r2} puede {act}")
        ask, query = rng.choice([(f"Who has permission to {act}?" if en else f"¿Quién tiene permiso para {act}?", f"{can}(?)"), (f"Does {a} have permission to {act}?" if en else f"¿Tiene {a} permiso para {act}?", f"{can}({low[a]})"), (f"Does {b} have permission to {act}?" if en else f"¿Tiene {b} permiso para {act}?", f"{can}({low[b]})")])
    elif kind == "team":
        t1, t2 = rng.sample(["design", "sales", "support", "backend"] if en else ["ventas", "soporte", "calidad", "compras"], 2)
        o1, o2 = rng.sample(["wiki", "store", "calendar", "archive"] if en else ["wiki", "tienda", "agenda", "archivo"], 2)
        in_, owns, can = ("in_team", "owns", "can_edit") if en else ("en_equipo", "lleva", "puede_editar")
        command = {"facts": [f"{in_}({low[a]}, {t1})", f"{in_}({low[b]}, {t2})", f"{owns}({t1}, {o1})", f"{owns}({t2}, {o2})"], "rules": [f"{can}(P, S) :- {in_}(P, T), {owns}(T, S)"]}
        said = [f"{a} is in the {t1} team", f"{b} is in the {t2} team", f"the {t1} team owns the {o1}", f"the {t2} team owns the {o2}", "whoever is in the team that owns something can edit it"] if en else [
            f"{a} está en el equipo de {t1}", f"{b} está en el equipo de {t2}", f"el equipo de {t1} lleva: {o1}", f"el equipo de {t2} lleva: {o2}", "quien está en el equipo que lleva algo puede editarlo"]
        ask, query = rng.choice([(f"Following the permissions, what can {a} edit?" if en else f"Según los permisos, ¿qué puede editar {a}?", f"{can}({low[a]}, ?)"), (f"Is {b} allowed to edit the {o1}? Go by the permissions." if en else f"Según los permisos, ¿puede {b} editar esto: {o1}?", f"{can}({low[b]}, {o1})"),
                                 (f"By these permissions, who can edit the {o2}?" if en else f"Según estos permisos, ¿quién puede editar esto: {o2}?", f"{can}(?, {o2})")])
    elif kind == "boss":
        rel, head = ("reports_to", "above") if en else ("depende_de", "por_encima")
        facts = [(b, a), (c, b), (d, a), (e, d)]
        said = [f"{x} reports to {y}" if en else f"{x} depende de {y}" for x, y in facts] + ["someone is above you if you report to them or to someone below them" if en else "alguien está por encima de ti si dependes de esa persona o de otra que está por debajo de ella"]
        command = {"facts": [f"{rel}({low[x]}, {low[y]})" for x, y in facts], "rules": [f"{head}(X, Y) :- {rel}(Y, X)", f"{head}(X, Z) :- {rel}(Y, X), {head}(Y, Z)"]}
        ask, query = rng.choice([(f"With these facts and rules, who is above {c}?" if en else f"Con estos hechos y reglas, ¿quién está por encima de {c}?", f"{head}(?, {low[c]})"), (f"With these facts and rules, who is {a} above of?" if en else f"Con estos hechos y reglas, ¿a quién tiene {a} por debajo?", f"{head}({low[a]}, ?)"),
                                 (f"With these facts and rules, is {d} above {c}?" if en else f"Con estos hechos y reglas, ¿está {d} por encima de {c}?", f"{head}({low[d]}, {low[c]})")])
    elif kind == "flight":
        p = rng.sample(["Lima", "Quito", "Bogota", "Paris", "Roma", "Berlin", "Praga", "Dublin", "Tokio", "Seul"], 5)
        rel, head = ("flight", "reaches") if en else ("vuelo", "llega")
        facts = [(p[0], p[1]), (p[1], p[2]), (p[3], p[4])] + ([(p[2], p[3])] if rng.random() < 0.4 else [])
        said = [f"there is a flight from {x} to {y}" if en else f"hay un vuelo de {x} a {y}" for x, y in facts] + ["flights can be joined one after another" if en else "los vuelos se pueden encadenar"]
        command = {"facts": [f"{rel}({x.lower()}, {y.lower()})" for x, y in facts], "rules": [f"{head}(X, Y) :- {rel}(X, Y)", f"{head}(X, Z) :- {rel}(X, Y), {head}(Y, Z)"]}
        ask, query = rng.choice([(f"Facts and rules: which cities can be reached from {p[0]}?" if en else f"Hechos y reglas: ¿a qué ciudades se puede llegar desde {p[0]}?", f"{head}({p[0].lower()}, ?)"),
                                 (f"By these facts and rules, can I get from {p[0]} to {p[4]}?" if en else f"Con estos hechos y reglas, ¿puedo ir de {p[0]} a {p[4]}?", f"{head}({p[0].lower()}, {p[4].lower()})")])
    elif kind == "part":
        x = rng.sample(["bike", "wheel", "hub", "bearing", "ball"] if en else ["bici", "rueda", "buje", "rodamiento", "bola"], 5)
        x = ["bike", "wheel", "hub", "bearing"] if en else ["bici", "rueda", "buje", "rodamiento"]
        rel, head = ("has", "contains") if en else ("tiene", "contiene")
        facts = list(zip(x, x[1:]))[: rng.choice([2, 3])]
        said = [f"the {p} has a {q}" if en else f"pieza {p}: lleva {q}" for p, q in facts] + ["what is inside a part is inside the whole too: containing is transitive" if en else "lo que hay dentro de una pieza está también dentro del conjunto: contener es transitivo"]
        command = {"facts": [f"{rel}({p}, {q})" for p, q in facts], "rules": [f"{head}(X, Y) :- {rel}(X, Y)", f"{head}(X, Z) :- {rel}(X, Y), {head}(Y, Z)"]}
        ask, query = rng.choice([(f"What does the {x[0]} contain?" if en else f"¿Qué contiene {x[0]}?", f"{head}({x[0]}, ?)"), (f"What contains the {facts[-1][1]}?" if en else f"¿Qué contiene {facts[-1][1]}? Di todo lo que lo contiene.", f"{head}(?, {facts[-1][1]})"),
                                 (f"Does the {x[1]} contain the {x[0]}?" if en else f"¿Contiene {x[1]} a {x[0]}?", f"{head}({x[1]}, {x[0]})")])
        if not en and query.startswith(f"{head}(?"):
            ask = f"¿Qué piezas contienen {facts[-1][1]}?"
    else:
        rel, head = ("enrolled", "classmates") if en else ("matricula", "companeros")
        s1, s2 = rng.sample(["chess", "judo", "choir", "pottery"] if en else ["ajedrez", "judo", "coro", "ceramica"], 2)
        facts = [(a, s1), (b, s1), (c, s2), (d, s2), (e, s1)]
        said = [f"{x} goes to {y}" if en else f"{x} va a {y}" for x, y in facts] + ["two people who go to the same class know each other" if en else "dos personas que van a la misma clase se conocen"]
        command = {"facts": [f"{rel}({low[x]}, {y})" for x, y in facts], "rules": [f"{head}(X, Y) :- {rel}(X, C), {rel}(Y, C)"]}
        ask, query = rng.choice([(f"By these facts and rules, does {a} know {c}?" if en else f"Con estos hechos y reglas, ¿conoce {a} a {c}?", f"{head}({low[a]}, {low[c]})"), (f"By these facts and rules, does {c} know {d}?" if en else f"Con estos hechos y reglas, ¿conoce {c} a {d}?", f"{head}({low[c]}, {low[d]})")])
    command = {"op": "deduce", **command, "query": query}
    question = f"{capital('; '.join(said))}. {ask}" if rng.random() < 0.6 else f"{' '.join(capital(s) + '.' for s in said)} {ask}"
    asked = re.findall(r"[\w-]+", query)

    def say(results: list[dict]) -> str:
        r = results[-1]
        if r["verdict"] == "not_derived":
            return ("These facts and rules don't say so. That doesn't make it false: it only isn't given by what you wrote." if en
                    else "Estos hechos y reglas no lo dicen. Eso no lo hace falso: solo que no sale de lo que has escrito.")
        if "?" not in query:
            why = f" {capital(r['steps'][-1])}." if r.get("steps") else ""
            return f"{'Yes, it follows from the facts.' if en else 'Sí, sale de los hechos.'}" + (f" `{r['steps'][-1]}`." if why else "")
        names = {plain(w): w for w in who}
        found = [names.get(plain(t), t) for g in r["found"] for t in re.findall(r"[\w-]+", g.partition("(")[2]) if t not in asked]
        found = [capital(x) if kind == "flight" else x for x in dict.fromkeys(found)]
        return f"{'From the facts and rules' if en else 'Según los hechos y las reglas'}: {listed(found, lang)}."
    return logic(question, command, "derived" if derived(command) else "not_derived", say)


# --- routes and orders ---------------------------------------------------------------------------------------------------------------------

NETS = {"en": [(["Harbor", "Station", "Museum", "Park", "Market", "Tower", "Bridge"], "km", "Streets, both ways"), (["Alder", "Brook", "Crest", "Dale", "Elm", "Ford", "Glen"], "km", "Trails that go both ways"),
               (["core", "edge", "db", "cache", "auth", "web"], "ms", "Latency between servers, the same both ways"), (["A", "B", "C", "D", "E", "F"], "m", "Corridors, both ways")],
        "es": [(["Puerto", "Estacion", "Museo", "Parque", "Mercado", "Torre", "Puente"], "km", "Calles de doble sentido"), (["Alba", "Berna", "Cala", "Duero", "Ebro", "Faro", "Gata"], "km", "Caminos en los dos sentidos"),
               (["nucleo", "borde", "datos", "cache", "acceso", "web"], "ms", "Latencia entre servidores, igual en los dos sentidos"), (["A", "B", "C", "D", "E", "F"], "m", "Pasillos en los dos sentidos")]}


def routes(rng: Rng, lang: str) -> dict | None:
    en = lang == "en"
    names, unit, title = rng.choice(NETS[lang])
    n = rng.choice([4, 5, 5, 6])
    nodes = rng.sample(names, n)
    pairs = list(itertools.combinations(nodes, 2))
    links = [[a, b, rng.randint(1, 15)] for a, b in rng.sample(pairs, rng.randint(n, min(len(pairs), n + 3)))]
    directed = rng.random() < 0.3
    if directed:
        title = {"km": ("One-way streets", "Calles de un solo sentido"), "ms": ("One-way links", "Enlaces en un solo sentido"), "m": ("One-way corridors", "Pasillos de un solo sentido")}[unit][not en]
    start, end = rng.sample(nodes, 2)
    if not {start, end} <= {x for l in links for x in l[:2]}:
        return None
    command = {"op": "graph", "edges": links, "directed": directed, "start": start, "end": end}
    words = rng.choice(["to", "dash"])
    said = ", ".join((f"{a} to {b} {w}" if en else f"de {a} a {b} {w}") if words == "to" or directed else f"{a}-{b} {w}" for a, b, w in links)
    question = pick(rng, f"{title} (in {unit}): {said}. What is the shortest route from {start} to {end}?", f"I need the shortest path from {start} to {end}. {title}, in {unit}: {said}.") if en else pick(rng,
                    f"{title} (en {unit}): {said}. ¿Cuál es la ruta más corta de {start} a {end}?", f"Necesito el camino más corto de {start} a {end}. {title}, en {unit}: {said}.")

    def say(results: list[dict]) -> str:
        r = results[-1]
        if r["verdict"] == "no_path":
            return f"There is no route from {start} to {end} with those links." if en else f"No hay ninguna ruta de {start} a {end} con esos enlaces."
        return f"{' → '.join(r['path'])}, {r['length']} {unit} in all. No other route is shorter." if en else f"{' → '.join(r['path'])}, {r['length']} {unit} en total. Ninguna otra ruta es más corta."
    out = logic(question, command, solve_graph(command), say)
    out["length"] = shortest(command)
    return out


JOBS = {"en": [["dig", "pour", "wall", "roof", "paint", "wire"], ["plan", "write", "edit", "layout", "print", "ship"], ["soak", "chop", "fry", "simmer", "season", "serve"], ["login", "schema", "api", "client", "tests", "docs"]],
        "es": [["cavar", "cimientos", "muros", "tejado", "pintar", "cables"], ["plan", "texto", "revision", "maqueta", "imprenta", "envio"], ["remojo", "cortar", "sofrito", "guiso", "sazonar", "servir"], ["acceso", "esquema", "api", "cliente", "pruebas", "manual"]]}


def orders(rng: Rng, lang: str) -> dict:
    en = lang == "en"
    jobs = rng.sample(rng.choice(JOBS[lang]), rng.choice([4, 5]))
    links = [[a, b] for a, b in zip(jobs, jobs[1:]) if rng.random() < 0.8] + [[a, b] for a, b in itertools.combinations(jobs, 2) if rng.random() < 0.15]
    links = [list(x) for x in dict.fromkeys(map(tuple, links))] or [[jobs[0], jobs[1]], [jobs[1], jobs[2]]]
    if rng.random() < 0.4:
        a, b = links[0][0], links[-1][1]
        if a != b and [b, a] not in links:
            links.append([b, a])
    rng.shuffle(links)
    said = [pick(rng, f"{b} depends on {a}", f"{b} needs {a} first") if en else pick(rng, f"{b} depende de {a}", f"{b} necesita antes {a}") for a, b in links]
    if not any("depend" in s for s in said):
        said[0] = f"{links[0][1]} depends on {links[0][0]}" if en else f"{links[0][1]} depende de {links[0][0]}"
    question = f"{capital('; '.join(said))}. " + (pick(rng, "Give me an order that works.", "In what order should I do it?", "Is there a circular dependency?", "Can it be done, and in which order?") if en else pick(rng, "Dame un orden que funcione.", "¿En qué orden lo hago?", "¿Hay una dependencia circular?", "¿Se puede hacer? ¿En qué orden?"))
    command = {"op": "graph", "edges": links, "directed": True}

    def say(results: list[dict]) -> str:
        r = results[-1]
        if r["verdict"] == "cycle":
            return f"It can't be put in order: there is a circle, {' → '.join(r['cycle'])}. One of those links has to go." if en else f"No se puede ordenar: hay un círculo, {' → '.join(r['cycle'])}. Hay que quitar uno de esos enlaces."
        return f"There is no circle, and this order works: {', '.join(r['order'])}." if en else f"No hay ningún círculo, y este orden funciona: {', '.join(r['order'])}."
    return logic(question, command, solve_graph(command), say)


# --- axioms --------------------------------------------------------------------------------------------------------------------------------------

def theories(rng: Rng, lang: str) -> dict:
    en = lang == "en"
    t = Theme(rng, lang)
    a, b, c, d = t.names
    n = lambda v: ("!", v)
    axioms = [("->", a, b), ("->", b, c)] + ([("->", c, d)] if rng.random() < 0.5 else [])
    good = [("->", a, c), ("->", n(c), n(a)), ("->", n(b), n(a)), ("->", n(c), n(b))] + ([("->", a, d), ("->", n(d), n(b))] if len(axioms) == 3 else [])
    wrong = [("->", c, a), ("->", b, a), ("->", n(a), n(c)), c]
    kind = rng.random()
    goals = rng.sample(good, 2) if kind < 0.45 else [rng.choice(good), rng.choice(wrong)] if kind < 0.8 else []
    rng.shuffle(goals)
    if not goals:
        axioms += [a, n(c)] if rng.random() < 0.5 else [n(b)]
    lemma = goals[:1] if goals and rng.random() < 0.35 else []
    command = {"op": "theory", "axioms": [formula(x) for x in axioms], **({"lemmas": [formula(x) for x in lemma]} if lemma else {}), "theorems": [formula(x) for x in goals[len(lemma):]]}
    told = "; ".join(t.words(x) for x in axioms)
    if not goals:
        question = f"Axioms: {told}. Do these axioms contradict each other?" if en else f"Axiomas: {told}. ¿Se contradicen estos axiomas?"
    elif lemma:
        question = (f"Axioms: {told}. First prove the lemma \"{t.words(goals[0])}\" and then the theorem \"{t.words(goals[1])}\"." if en
                    else f"Axiomas: {told}. Demuestra primero el lema «{t.words(goals[0])}» y luego el teorema «{t.words(goals[1])}».")
    else:
        question = (f"Take these as axioms: {told}. Are these theorems? 1) {t.words(goals[0])}. 2) {t.words(goals[1])}." if en
                    else f"Toma esto como axiomas: {told}. ¿Son teoremas estas frases? 1) {t.words(goals[0])}. 2) {t.words(goals[1])}.")

    def say(results: list[dict]) -> str:
        r = results[-1]
        if r["verdict"] == "all_follow":
            return "Yes, both follow from the axioms, and the axioms don't contradict each other." if en else "Sí, las dos salen de los axiomas, y los axiomas no se contradicen."
        if r["verdict"] == "axioms_agree":
            return "No, the axioms don't contradict each other: there is a case where all of them hold." if en else "No, los axiomas no se contradicen: hay un caso en que se cumplen todos."
        if r["verdict"] == "axioms_contradict":
            return "Yes, the axioms contradict each other. No case meets all of them, so nothing useful can be proved from them." if en else "Sí, los axiomas se contradicen. Ningún caso los cumple todos, así que no se puede demostrar nada útil con ellos."
        text = r["fails_first"].partition(": ")[2]
        case = shown(r["counterexample"], t)
        return f"Not both. `{text}` doesn't follow from the axioms: they also hold in this case: {case}." if en else f"No las dos. `{text}` no sale de los axiomas: también se cumplen en este caso: {case}."
    return logic(question, command, solve_theory(command), say)


# --- small programs --------------------------------------------------------------------------------------------------------------------------------

def programs(rng: Rng, lang: str, wide: bool = False) -> dict:
    """Programs with the same function in Python, which tries the whole range too."""
    en = lang == "en"
    k, m = rng.randint(2, 9), rng.randint(2, 6)
    lo, hi = -rng.randint(5, 20), rng.randint(8, 40)
    P = [  # inputs, requires, program, the same in Python, ensures, the same in Python, what it promises in both languages, a program with a fault
        ({"x": [lo, hi]}, [], f"let y = x; if (x > {k}) {{ y = {k}; }} return y;", lambda x: min(x, k), [f"result <= {k}"], lambda r, x: r <= k, f"the result is never over {k}", f"el resultado nunca pasa de {k}", f"return x + {k};"),
        ({"x": [lo, hi]}, [], f"let y = x; if (x < 0) {{ y = 0; }} return y;", lambda x: max(x, 0), ["result >= 0"], lambda r, x: r >= 0, "the result is never negative", "el resultado nunca es negativo", "return 0 - 1;"),
        ({"x": [lo, hi]}, [], f"let y = x; if (x > 0) {{ y = 0 - x; }} return y;", lambda x: -abs(x), ["result >= 0"], lambda r, x: r >= 0, "the result is never negative", "el resultado nunca es negativo", "return 0 - 1;"),
        ({"n": [0, hi]}, [], "return n + n + 1;", lambda n: 2 * n + 1, ["result % 2 == 1"], lambda r, n: r % 2 == 1, "the result is always odd", "el resultado es siempre impar", "return 2;"),
        ({"n": [0, hi]}, [], f"return n * {m};", lambda n: n * m, ["result % 2 == 0"], lambda r, n: r % 2 == 0, "the result is always even", "el resultado es siempre par", "return 1;"),
        ({"a": [0, hi], "b": [0, hi]}, [], "let m = a; if (b < a) { m = b; } return m;", lambda a, b: min(a, b), ["result <= old_a", "result <= old_b"], lambda r, a, b: r <= a and r <= b, "the result is at most a and at most b", "el resultado es como mucho a y como mucho b", "return a + b + 1;"),
        ({"a": [0, hi], "b": [0, hi]}, [], "let m = a; if (b < a) { m = a; } return m;", lambda a, b: a, ["result <= old_a", "result <= old_b"], lambda r, a, b: r <= a and r <= b, "the result is at most a and at most b", "el resultado es como mucho a y como mucho b", "return a + b + 1;"),
        ({"stock": [0, hi], "order": [0, hi]} if en else {"stock": [0, hi], "pedido": [0, hi]}, ["order <= stock" if en else "pedido <= stock"], f"return stock - {'order' if en else 'pedido'};", lambda s, o: s - o, ["result >= 0"], lambda r, s, o: r >= 0, "the result is never negative", "el resultado nunca es negativo", "return 0 - 1;"),
        ({"stock": [0, hi], "order": [0, hi]} if en else {"stock": [0, hi], "pedido": [0, hi]}, [], f"return stock - {'order' if en else 'pedido'};", lambda s, o: s - o, ["result >= 0"], lambda r, s, o: r >= 0, "the result is never negative", "el resultado nunca es negativo", "return 0 - 1;"),
        ({"n": [0, hi]}, [], f"let r = n; while (r >= {m}) {{ r = r - {m}; }} return r;", lambda n: n % m, [f"result == old_n % {m}"], lambda r, n: r == n % m, f"the result is the remainder of n divided by {m}", f"el resultado es el resto de dividir n entre {m}", "return n + 1;"),
        ({"n": [0, hi]}, [], f"let r = n; while (r > {m}) {{ r = r - {m}; }} return r;", lambda n: n if n <= m else (n % m or m), [f"result == old_n % {m}"], lambda r, n: r == n % m, f"the result is the remainder of n divided by {m}", f"el resultado es el resto de dividir n entre {m}", "return n + 1;"),
        ({"n": [0, 20]}, [], "let s = 0; let i = 0; while (i < n) { s = s + 2 * i + 1; i = i + 1; } return s;", lambda n: n * n, ["result == old_n * old_n"], lambda r, n: r == n * n, "the result is n squared", "el resultado es n al cuadrado", "return n + 1;"),
        ({"n": [0, 20]}, [], "let s = 0; let i = 0; while (i <= n) { s = s + 2 * i + 1; i = i + 1; } return s;", lambda n: (n + 1) ** 2, ["result == old_n * old_n"], lambda r, n: r == n * n, "the result is n squared", "el resultado es n al cuadrado", "return n + 1;"),
        ({"x": [0, hi]}, [f"x >= {k}"], f"let y = x - {k}; return y;", lambda x: x - k, ["result >= 0", "result <= old_x"], lambda r, x: 0 <= r <= x, "the result is from 0 to x", "el resultado va de 0 a x", "return 0 - 1;"),
        ({"x": [0, hi]}, [], f"let y = x - {k}; return y;", lambda x: x - k, ["result >= 0", "result <= old_x"], lambda r, x: 0 <= r <= x, "the result is from 0 to x", "el resultado va de 0 a x", "return 0 - 1;"),
        ({"h": [0, 23], "d": [0, 48]}, [], "return (h + d) % 24;", lambda h, d: (h + d) % 24, ["result >= 0", "result <= 23"], lambda r, h, d: 0 <= r <= 23, "the result is an hour from 0 to 23", "el resultado es una hora de 0 a 23", "return 24;"),
        ({"h": [0, 23], "d": [0, 48]}, [], "let r = h + d; if (r > 23) { r = r - 24; } return r;", lambda h, d: h + d - 24 * (h + d > 23), ["result >= 0", "result <= 23"], lambda r, h, d: 0 <= r <= 23, "the result is an hour from 0 to 23", "el resultado es una hora de 0 a 23", "return 24;"),
    ]
    if wide:
        P = [p for p in P if len(p[0]) == 2 and "h" not in p[0] and "holds" == ("holds" if all(p[5](p[3](a, b), a, b) for a in range(30) for b in range(30) if not p[1] or b <= a) else "")]
    inputs, requires, program, run, ensures, promise, said_en, said_es, broken = rng.choice(P)
    if wide:
        top = rng.choice([800, 1000, 1500, 2000])
        inputs = {v: [0, top] for v in inputs}
        verdict = "unknown"
    else:
        cases = [c for c in itertools.product(*(range(v[0], v[1] + 1) for v in inputs.values())) if all(eval(r, {}, dict(zip(inputs, c))) for r in requires)]
        verdict = "holds_in_range" if all(promise(run(*c), *c) for c in cases) else "breaks"
    ranges = listed([f"{v} from {a} to {b}" if en else f"{v} de {a} a {b}" for v, (a, b) in inputs.items()], lang)
    condition = f" with the precondition {requires[0]}" if requires and en else f" con la precondición {requires[0]}" if requires else ""
    question = pick(rng, f"Look at this function: `{program}` Is it true that {said_en}, for {ranges}{condition}?", f"Check this code for {ranges}{condition}: `{program}` It should be that {said_en}.",
                    f"Can this code fail? `{program}` I expect that {said_en}. Inputs: {ranges}{condition}.") if en else pick(rng, f"Mira esta función: `{program}` ¿Es cierto que {said_es}, para {ranges}{condition}?",
                    f"Comprueba este código para {ranges}{condition}: `{program}` Debería cumplirse esto: {said_es}.", f"¿Puede fallar este código? `{program}` Quiero que se cumpla esto: {said_es}. Entradas: {ranges}{condition}.")
    command = {"op": "hoare", "inputs": inputs, "requires": requires, "program": program, "ensures": ensures}

    def say(results: list[dict]) -> str:
        r = results[-1]
        if r["verdict"] == "holds_in_range":
            return f"Yes: {said_en} for every input in that range. Outside the range it wasn't checked." if en else f"Sí: {said_es} con todas las entradas de ese rango. Fuera del rango no se ha comprobado."
        if r["verdict"] == "unknown":
            done, all_ = r["tried"].split(" / ")
            return (f"Not decided. The range has {all_} cases and only {done} were tried, without finding a fault. A smaller range can be checked whole." if en
                    else f"Sin decidir. El rango tiene {all_} casos y solo se probaron {done}, sin encontrar ningún fallo. Un rango más pequeño se puede comprobar entero.")
        case = listed([f"{a} = {b}" for a, b in r["inputs"].items()], lang)
        out = r.get("returns", {}).get("result")
        return f"No. With {case} it returns {out}, and that breaks `{r['broken']}`." if en else f"No. Con {case} devuelve {out}, y eso incumple `{r['broken']}`."
    return logic(question, command, verdict, say, broken_program=broken)


def undecided(rng: Rng, lang: str) -> dict:
    return programs(rng, lang, wide=True)


def narrowed(rng: Rng, lang: str) -> dict:
    """The range is more than the engine takes. It says so, and the model asks for the part that fits."""
    en = lang == "en"
    item = programs(rng, lang)
    while len(item["commands"][0]["inputs"]) != 1 or "while" in item["commands"][0]["program"]:
        item = programs(rng, lang)
    command = item["commands"][0]
    name, (low, high) = next(iter(command["inputs"].items()))
    top = rng.choice([5000, 10000, 50000, 100000])
    first = {**command, "inputs": {name: [0, top]}}
    second = {**command, "inputs": {name: [0, 2000]}}
    question = item["question"].replace(f"{name} from {low} to {high}", f"{name} from 0 to {top}").replace(f"{name} de {low} a {high}", f"{name} de 0 a {top}")
    verdict = "breaks" if item["answer"]["verdict"] == "breaks" else "holds_in_range"
    inner = item["say"]

    def say(results: list[dict]) -> str:
        if results[-1]["verdict"] == "breaks":
            return inner(results)
        return (f"It holds for {name} from 0 to 2000. The engine takes no more than that at a time, so from 2001 to {top} it isn't checked." if en
                else f"Se cumple para {name} de 0 a 2000. El motor no admite más de una vez, así que de 2001 a {top} no está comprobado.")
    return {**item, "question": question, "tries": [[first]], "commands": [second], "answer": {**item["answer"], "command": second, "verdict": verdict}, "say": say}


FAMILIES = {"arguments": (arguments, 330), "liars": (liars, 170), "formulas": (formulas, 180), "puzzles": (positions, 130), "puzzles, numbers": (numbers, 100), "puzzles, timetables": (days, 60),
            "rules": (rules, 190), "routes": (routes, 150), "orders": (orders, 100), "theories": (theories, 100), "programs": (programs, 170), "undecided": (undecided, 40), "narrowed": (narrowed, 40)}


if __name__ == "__main__":
    r = random.Random(4)
    for name, (f, _) in FAMILIES.items():
        for lang in ("en", "es"):
            i = next(filter(None, (f(r, lang) for _ in range(9))))
            print(name, "|", i["question"], "\n    ", i["commands"][0], "->", i["answer"]["verdict"])
