"""What the version 3 training data ask about: each topic has its quantities, its formula, a check and its wordings.

T(group, quantities, code, check, en, es, say)

- quantities: see quantities.draw(). `code`: the eval that answers. `check`: the same answer in Python, from SI values.
- en, es: how people ask. {L} is the quantity L with its unit and its uncertainty, if it has one.
- say: the final sentence in each language. {} is the result.
"""
from __future__ import annotations

import math
from math import acos, asin, atan2, cos, erf, exp, gamma, log, log10, pi, radians, sin, sinh, sqrt, tan, tanh  # noqa: F401
from typing import Any, Callable

import numpy as np
from scipy import constants as si, integrate, optimize, stats

G0, R, C0, H, HBAR, KB, NA, QE, ME, MP = si.g, si.R, si.c, si.h, si.hbar, si.k, si.N_A, si.e, si.m_e, si.m_p
KC = 1 / (4 * pi * si.epsilon_0)
W = {"H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999, "Na": 22.98976928, "Mg": 24.305, "Al": 26.9815385, "S": 32.06, "Cl": 35.45,
     "K": 39.0983, "Ca": 40.078, "Fe": 55.845, "Cu": 63.546, "Zn": 65.38, "Ag": 107.8682, "He": 4.002602, "P": 30.973761998, "Pb": 207.2}
MOLAR = {  # g/mol, added up here
    "H2O": 2 * W["H"] + W["O"], "CO2": W["C"] + 2 * W["O"], "CH4": W["C"] + 4 * W["H"], "NH3": W["N"] + 3 * W["H"], "KCl": W["K"] + W["Cl"],
    "NaOH": W["Na"] + W["O"] + W["H"], "CaCl2": W["Ca"] + 2 * W["Cl"], "H2SO4": 2 * W["H"] + W["S"] + 4 * W["O"], "MgO": W["Mg"] + W["O"],
    "AgNO3": W["Ag"] + W["N"] + 3 * W["O"], "CuSO4": W["Cu"] + W["S"] + 4 * W["O"], "ZnCl2": W["Zn"] + 2 * W["Cl"], "C3H8": 3 * W["C"] + 8 * W["H"],
    "C12H22O11": 12 * W["C"] + 22 * W["H"] + 11 * W["O"], "N2": 2 * W["N"], "He": W["He"], "SO2": W["S"] + 2 * W["O"], "K2CO3": 2 * W["K"] + W["C"] + 3 * W["O"],
    "PbS": W["Pb"] + W["S"], "HNO3": W["H"] + W["N"] + 3 * W["O"], "Na2CO3": 2 * W["Na"] + W["C"] + 3 * W["O"], "CH3COOH": 2 * W["C"] + 4 * W["H"] + 2 * W["O"]}
MOLAR_QUOTED = {"Ca(OH)2": W["Ca"] + 2 * (W["O"] + W["H"]), "Mg(NO3)2": W["Mg"] + 2 * (W["N"] + 3 * W["O"]), "Ca3(PO4)2": 3 * W["Ca"] + 2 * (W["P"] + 4 * W["O"]),
                "Cu(NO3)2": W["Cu"] + 2 * (W["N"] + 3 * W["O"]), "Fe(OH)3": W["Fe"] + 3 * (W["O"] + W["H"]), "(NH4)2SO4": 2 * (W["N"] + 4 * W["H"]) + W["S"] + 4 * W["O"],
                "Zn(OH)2": W["Zn"] + 2 * (W["O"] + W["H"]), "Al(NO3)3": W["Al"] + 3 * (W["N"] + 3 * W["O"])}

TOPICS: list[dict[str, Any]] = []


def T(group: str, spec: str, code: str, check: Callable[..., Any], en: list[str], es: list[str], say: tuple[str, str], **more: Any) -> None:
    TOPICS.append({"group": group, "spec": spec, "code": code, "check": check, "en": en, "es": es, "say": say, **more})


# === Motion, forces and energy =======================================================================================
g = "motion and energy"
T(g, "v:20..130 km/h; t:5..90 min", "v*t", lambda v, t: v * t,
  ["Driving at {v} for {t}, what distance do I cover?", "Speed: {v}. Time: {t}. Distance?", "If a bus keeps going at {v}, how long is the stretch it does in {t}?"],
  ["Conduciendo a {v} durante {t}, ¿qué distancia hago?", "Velocidad: {v}. Tiempo: {t}. ¿Distancia?", "Si un autobús mantiene {v}, ¿qué tramo cubre en {t}?"],
  ("The distance is {}.", "La distancia es {}."))
T(g, "d:2..480 km; v:15..120 km/h", "d/v", lambda d, v: d / v,
  ["How long is a trip of {d} at {v}?", "I have {d} left and I'm averaging {v}. When do I arrive, counting from now?", "Time to cover {d} at a constant {v}?"],
  ["¿Cuánto dura un viaje de {d} a {v}?", "Me quedan {d} y llevo una media de {v}. ¿Cuánto tardo en llegar?", "Tiempo para hacer {d} a {v} constantes."],
  ("It takes {}.", "Se tarda {}."))
T(g, "m:0.2..1800:1 kg; v:2..60:1 m/s", "m*v**2/2", lambda m, v: m * v * v / 2,
  ["Kinetic energy of a {m} object moving at {v}.", "What energy does a body of mass {m} carry because of its speed, {v}?", "Compute 1/2 m v^2 for m = {m} and v = {v}."],
  ["Energía cinética de un objeto de {m} que se mueve a {v}.", "¿Qué energía lleva un cuerpo de masa {m} por ir a {v}?", "Calcula 1/2 m v² con m = {m} y v = {v}."],
  ("The kinetic energy is {}.", "La energía cinética es {}."))
T(g, "m:0.5..95:1 kg; h:1..60:1 m", "m*g_0*h", lambda m, h: m * G0 * h,
  ["By how much does the potential energy of {m} change if it goes up {h}? Standard gravity.", "Raising {m} by {h} against standard gravity: energy?", "Using g_0, find m g h for {m} and {h}."],
  ["¿Cuánto cambia la energía potencial de {m} si sube {h}? Gravedad estándar.", "Elevar {m} una altura de {h} con la gravedad estándar: ¿qué energía pide?", "Con g_0, halla m g h para {m} y {h}."],
  ("The energy is {}.", "La energía es {}."))
T(g, "h:1..120:1 m", "sqrt(2*h/g_0)", lambda h: sqrt(2 * h / G0),
  ["How long does something take to fall {h} from rest, with no air and standard gravity?", "Fall time from a height of {h} (standard gravity, ignore drag).", "An object is released {h} above the floor. After what time does it land? Use g_0."],
  ["¿Cuánto tarda en caer algo desde {h}, partiendo del reposo, sin aire y con la gravedad estándar?", "Tiempo de caída desde {h} de altura (gravedad estándar, sin rozamiento).", "Se suelta un objeto a {h} del suelo. ¿Al cabo de cuánto llega? Usa g_0."],
  ("It lands after {}.", "Llega al suelo en {}."))
T(g, "h:2..300 m; g:9.8..9.82:2 m/s^2", "sqrt(2*g*h)", lambda h, g: sqrt(2 * g * h),
  ["At what speed does a stone hit the floor after falling {h}? Take g = {g}.", "Impact speed for a drop of {h} with g = {g}, no drag.", "With g = {g}, how fast is a body moving once it has fallen {h}?"],
  ["¿A qué velocidad llega al suelo una piedra que cae {h}? Toma g = {g}.", "Velocidad de impacto en una caída de {h} con g = {g}, sin rozamiento.", "Con g = {g}, ¿qué velocidad lleva un cuerpo que ya ha caído {h}?"],
  ("The speed is {}.", "La velocidad es {}."))
T(g, "m:1..2500 kg; a:0.2..9:1 m/s^2", "m*a", lambda m, a: m * a,
  ["Net force that gives {m} an acceleration of {a}?", "Newton's second law: m = {m}, a = {a}. F?", "How hard must I push {m} so that it speeds up at {a}? No friction."],
  ["¿Qué fuerza neta da a {m} una aceleración de {a}?", "Segunda ley de Newton: m = {m}, a = {a}. ¿F?", "¿Con qué fuerza empujo {m} para que acelere a {a}? Sin rozamiento."],
  ("The force is {}.", "La fuerza es {}."))
T(g, "m:0.05..900:2 kg; v:1..40:1 m/s; t:2..400 ms", "m*v/t", lambda m, v, t: m * v / t,
  ["A {m} body moving at {v} is stopped in {t}. Mean force on it?", "Average force to bring {m} from {v} to rest within {t}.", "Impulse problem: mass {m}, speed {v}, contact time {t}. What's the average force?"],
  ["Un cuerpo de {m} que va a {v} se detiene en {t}. ¿Qué fuerza media recibe?", "Fuerza media para parar {m} desde {v} en {t}.", "Problema de impulso: masa {m}, velocidad {v}, tiempo de contacto {t}. ¿Cuál es la fuerza media?"],
  ("The mean force is {}.", "La fuerza media es {}."))
T(g, "F:5..900 N; d:0.5..80:1 m; a:10..70 deg", "F*d*cos(a)", lambda F, d, a: F * d * cos(a),
  ["I pull a sledge over {d} with a rope at {a} to the ground and a force of {F}. Work done?", "Work by a force of {F} acting at {a} to a displacement of {d}.", "F = {F}, displacement {d}, angle between them {a}: how many joules?"],
  ["Tiro de un trineo a lo largo de {d} con una cuerda a {a} del suelo y una fuerza de {F}. ¿Trabajo?", "Trabajo de una fuerza de {F} que forma {a} con un desplazamiento de {d}.", "F = {F}, desplazamiento {d}, ángulo entre ambos {a}: ¿cuántos julios?"],
  ("The work is {}.", "El trabajo es {}."))
T(g, "v:3..45:1 m/s; a:15..80 deg", "(v*sin(a))**2/(2*g_0)", lambda v, a: (v * sin(a)) ** 2 / (2 * G0),
  ["Maximum height of a projectile launched at {v} and {a} above the horizontal (g_0, no air).", "I kick a ball at {v}, {a} up from the ground. How high does it get? Standard gravity.", "Peak altitude for a launch speed of {v} at an elevation of {a}?"],
  ["Altura máxima de un proyectil lanzado a {v} y {a} sobre la horizontal (g_0, sin aire).", "Chuto un balón a {v} y {a} respecto al suelo. ¿Hasta qué altura sube? Gravedad estándar.", "¿Qué cota alcanza algo lanzado a {v} con una elevación de {a}?"],
  ("It rises {}.", "Sube {}."))
T(g, "v:5..40:1 m/s; r:8..400 m", "v**2/r", lambda v, r: v * v / r,
  ["Centripetal acceleration in a bend of radius {r} taken at {v}?", "A motorbike rounds a curve ({r} radius) at {v}. Sideways acceleration?", "v = {v}, r = {r}: find v^2/r."],
  ["¿Aceleración centrípeta en una curva de radio {r} tomada a {v}?", "Una moto traza una curva de {r} de radio a {v}. ¿Qué aceleración lateral tiene?", "v = {v}, r = {r}: halla v²/r."],
  ("The acceleration is {}.", "La aceleración es {}."))
T(g, "k:20..4000 N/m; x:5..300 mm", "k*x**2/2", lambda k, x: k * x * x / 2,
  ["Elastic energy in a spring of constant {k} compressed by {x}.", "A spring ({k}) is pushed in {x}. How much energy does it hold?", "What energy can I recover from a {k} spring stretched {x}?"],
  ["Energía elástica de un muelle de constante {k} comprimido {x}.", "Un muelle ({k}) se aprieta {x}. ¿Cuánta energía guarda?", "¿Qué energía puedo recuperar de un muelle de {k} estirado {x}?"],
  ("The stored energy is {}.", "La energía guardada es {}."))
T(g, "m:0.05..9:2 kg; k:15..900 N/m", "2*pi*sqrt(m/k)", lambda m, k: 2 * pi * sqrt(m / k),
  ["Oscillation period of {m} on a spring with k = {k}.", "I hang {m} from a {k} spring and let it bounce. How long is each bounce?", "Mass-spring system, {m} and {k}: period?"],
  ["Período de oscilación de {m} en un muelle con k = {k}.", "Cuelgo {m} de un muelle de {k} y lo dejo oscilar. ¿Cuánto dura cada vaivén?", "Sistema masa-muelle, {m} y {k}: ¿período?"],
  ("The period is {}.", "El período es {}."))
T(g, "m1:1e3..1e24 kg; m2:1e2..1e22 kg; r:1e2..1e8 m", "G_grav*m1*m2/r**2", lambda m1, m2, r: si.G * m1 * m2 / r**2,
  ["Gravitational attraction between {m1} and {m2} with their centres {r} apart.", "Two bodies, {m1} and {m2}, are {r} from each other. How strongly do they attract?", "Newton's law of gravitation with masses {m1}, {m2} and distance {r}: force?"],
  ["Atracción gravitatoria entre {m1} y {m2} con los centros a {r}.", "Dos cuerpos, de {m1} y {m2}, están a {r} uno del otro. ¿Con qué fuerza se atraen?", "Ley de la gravitación con masas {m1} y {m2} y distancia {r}: ¿fuerza?"],
  ("The force is {}.", "La fuerza es {}."))
T(g, "L:15..400 cm", "2*pi*sqrt(L/g_0)", lambda L: 2 * pi * sqrt(L / G0),
  ["Period of a simple pendulum of length {L} under standard gravity?", "A lamp hangs from a {L} cable. How long is one small swing, there and back? Standard gravity.", "How many seconds per oscillation for a {L} pendulum, using g_0?"],
  ["¿Período de un péndulo simple de longitud {L} con la gravedad estándar?", "Una lámpara cuelga de un cable de {L}. ¿Cuánto dura un vaivén pequeño completo? Gravedad estándar.", "¿Cuántos segundos por oscilación tiene un péndulo de {L}, con g_0?"],
  ("The period is {}.", "El período es {}."))
T(g, "T:0.6..5:2 s", "g_0*(T/(2*pi))**2", lambda T: G0 * (T / (2 * pi)) ** 2,
  ["What length must a pendulum have to beat with a period of {T}? Standard gravity.", "I want a clock pendulum with T = {T}. How long should I make it (g_0)?", "Find L if the period of a simple pendulum is {T} under g_0."],
  ["¿Qué longitud debe tener un péndulo para que su período sea {T}? Gravedad estándar.", "Quiero un péndulo de reloj con T = {T}. ¿Cómo de largo lo hago (g_0)?", "Halla L si el período de un péndulo simple es {T} con g_0."],
  ("The length is {}.", "La longitud es {}."))
T(g, "m:2..400 kg; mu:0.05..0.9:2; g:9.8..9.82:2 m/s^2", "mu*m*g", lambda m, mu, g: mu * m * g,
  ["Friction force on {m} sliding over a flat floor with coefficient {mu}, g = {g}.", "Coefficient of friction {mu}, mass {m}, level ground, g = {g}. What friction is there?", "How much force do I need to drag {m} at constant speed if mu = {mu} and g = {g}?"],
  ["Fuerza de rozamiento sobre {m} que desliza en un suelo plano con coeficiente {mu}, g = {g}.", "Coeficiente de rozamiento {mu}, masa {m}, suelo horizontal, g = {g}. ¿Cuánto rozamiento hay?", "¿Qué fuerza necesito para arrastrar {m} a velocidad constante si mu = {mu} y g = {g}?"],
  ("The friction is {}.", "El rozamiento es {}."))
T(g, "m:3..900 g; V:2..400 cm^3", "m/V", lambda m, V: m / V,
  ["Density of a piece that has a mass of {m} and a volume of {V}.", "A lump weighs {m} and displaces {V} of water. How dense is it?", "{m} fill {V}. Density in kg/m^3?"],
  ["Densidad de una pieza que tiene una masa de {m} y un volumen de {V}.", "Un trozo pesa {m} y desplaza {V} de agua. ¿Qué densidad tiene?", "{m} ocupan {V}. ¿Densidad en kg/m³?"],
  ("The density is {}.", "La densidad es {}."))
T(g, "F:20..9000 N; A:2..900 cm^2", "F/A", lambda F, A: F / A,
  ["Pressure made by {F} spread over {A}.", "A press pushes with {F} on a plate of {A}. What pressure is that?", "Force {F}, area {A}. Pressure?"],
  ["Presión que hace una fuerza de {F} repartida en {A}.", "Una prensa empuja con {F} sobre una placa de {A}. ¿Qué presión es?", "Fuerza {F}, superficie {A}. ¿Presión?"],
  ("The pressure is {}.", "La presión es {}."))
T(g, "W:200..90000 J; t:2..600 s", "W/t", lambda W, t: W / t,
  ["A motor does {W} of work in {t}. Power?", "Average power when {W} are delivered over {t}.", "I burned {W} in {t} on the rowing machine. How powerful was I?"],
  ["Un motor hace un trabajo de {W} en {t}. ¿Potencia?", "Potencia media cuando se entregan {W} en {t}.", "He gastado {W} en {t} en la máquina de remo. ¿Qué potencia he dado?"],
  ("The power is {}.", "La potencia es {}."))
T(g, "d1:3..90 km; t1:10..80 min; d2:3..90 km; t2:10..80 min", "(d1+d2)/(t1+t2)", lambda d1, t1, d2, t2: (d1 + d2) / (t1 + t2),
  ["I rode {d1} in {t1} and then {d2} in {t2}. Overall average speed?", "First leg: {d1}, {t1}. Second leg: {d2}, {t2}. Mean speed of the whole journey?", "What's the average speed of a trip made of {d1} in {t1} plus {d2} in {t2}?"],
  ["Hice {d1} en {t1} y luego {d2} en {t2}. ¿Velocidad media total?", "Primer tramo: {d1}, {t1}. Segundo tramo: {d2}, {t2}. ¿Velocidad media de todo el recorrido?", "¿Cuál es la velocidad media de un viaje de {d1} en {t1} más {d2} en {t2}?"],
  ("The average speed is {}.", "La velocidad media es {}."))
T(g, "M:1e22..1e30 kg; a:1e7..1e12 m", "2*pi*sqrt(a**3/(G_grav*M))", lambda M, a: 2 * pi * sqrt(a**3 / (si.G * M)),
  ["Orbital period around a mass of {M} at a distance of {a}.", "How long is one lap of a circular orbit of radius {a} around a body of {M}?", "Kepler's third law: central mass {M}, semi-major axis {a}. Period?"],
  ["Período orbital alrededor de una masa de {M} a una distancia de {a}.", "¿Cuánto dura una vuelta en una órbita circular de radio {a} en torno a un cuerpo de {M}?", "Tercera ley de Kepler: masa central {M}, semieje mayor {a}. ¿Período?"],
  ("The period is {}.", "El período es {}."))

# === Uncertainty =====================================================================================================
g = "uncertainty"
T(g, "m:10..900:1 g ±0.5; V:5..200:1 cm^3 ±1", "m/V", lambda m, V: m / V,
  ["Mass {m}, volume {V}. Density and its uncertainty?", "I weighed a sample at {m} and got a volume of {V}. Find the density with error bars.", "Propagate the errors of m = {m} and V = {V} to rho = m/V."],
  ["Masa {m}, volumen {V}. ¿Densidad y su incertidumbre?", "Pesé una muestra, {m}, y su volumen es {V}. Halla la densidad con su error.", "Propaga los errores de m = {m} y V = {V} a rho = m/V."],
  ("The density is {}.", "La densidad es {}."))
T(g, "a:3..90:1 cm ±0.6; b:3..90:1 cm ±0.6", "a*b", lambda a, b: a * b,
  ["A sheet measures {a} by {b}. Area, with the uncertainty.", "Sides of a rectangle: {a} and {b}. How big is it and how well do I know it?", "Compute A = a*b and its error for a = {a}, b = {b}."],
  ["Una lámina mide {a} por {b}. Área con su incertidumbre.", "Lados de un rectángulo: {a} y {b}. ¿Qué superficie tiene y con cuánto error?", "Calcula A = a*b y su error con a = {a}, b = {b}."],
  ("The area is {}.", "El área es {}."))
T(g, "L:30..250:1 cm ±0.4", "2*pi*sqrt(L/g_0)", lambda L: 2 * pi * sqrt(L / G0),
  ["Pendulum length {L}. Period under g_0 and its error?", "With standard gravity, what period (and uncertainty) follows from a pendulum of {L}?", "The string is {L} long. How long does a swing last, with the uncertainty that comes from the length? Use g_0."],
  ["Longitud del péndulo {L}. ¿Período con g_0 y su error?", "Con la gravedad estándar, ¿qué período e incertidumbre salen de un péndulo de {L}?", "El hilo mide {L}. ¿Cuánto dura una oscilación, con la incertidumbre que viene de la longitud? Usa g_0."],
  ("The period is {}.", "El período es {}."))
T(g, "L:0.4..2.5:3 m ±0.3; T:1.3..3.2:3 s ±0.5", "4*pi**2*L/T**2", lambda L, T: 4 * pi**2 * L / T**2,
  ["From a pendulum of {L} with period {T}, get g and its uncertainty.", "L = {L} and T = {T}. What value of gravity does that give, error included?", "Lab class: we timed a {L} pendulum at {T} per swing. What's our g, with error?"],
  ["Con un péndulo de {L} y período {T}, saca g y su incertidumbre.", "L = {L} y T = {T}. ¿Qué valor de la gravedad da, con su error?", "Práctica de laboratorio: un péndulo de {L} tarda {T} por oscilación. ¿Cuál es nuestra g, con error?"],
  ("Gravity comes out as {}.", "La gravedad sale {}."))
T(g, "V:1..24:2 V ±0.8; I:5..900:1 mA ±0.8", "V/I", lambda V, I: V / I,
  ["Voltage {V}, current {I}. Resistance with its uncertainty?", "My multimeter says {V} and {I}. What resistance is that, give or take?", "R = V/I with V = {V} and I = {I}, including the propagated error."],
  ["Tensión {V}, corriente {I}. ¿Resistencia con su incertidumbre?", "El polímetro marca {V} y {I}. ¿Qué resistencia es, y con qué margen?", "R = V/I con V = {V} e I = {I}, con el error propagado."],
  ("The resistance is {}.", "La resistencia es {}."))
T(g, "a:5..80:2 m ±0.3; b:5..80:2 m ±0.3; c:5..80:2 m ±0.3", "a+b+c", lambda a, b, c: a + b + c,
  ["Add {a}, {b} and {c}, and combine their uncertainties.", "Three stretches of fence: {a}, {b}, {c}. Total length and error?", "Total of {a} + {b} + {c}, with RSS error."],
  ["Suma {a}, {b} y {c}, y combina sus incertidumbres.", "Tres tramos de valla: {a}, {b}, {c}. ¿Longitud total y error?", "Total de {a} + {b} + {c}, con el error cuadrático."],
  ("The total is {}.", "El total es {}."))
T(g, "d:4..60:2 mm ±0.4; h:10..200:1 mm ±0.4", "pi*(d/2)**2*h", lambda d, h: pi * d * d / 4 * h,
  ["A cylinder has a diameter of {d} and a height of {h}. Volume with its error?", "Caliper readings on a rod: {d} across, {h} long. Work out the volume and its uncertainty.", "Find V = pi*(d/2)^2*h and its error, d = {d}, h = {h}."],
  ["Un cilindro tiene {d} de diámetro y {h} de altura. ¿Volumen con su error?", "Medidas de una varilla con el calibre: {d} de grosor y {h} de largo. Saca el volumen y su incertidumbre.", "Halla V = pi*(d/2)²*h y su error, d = {d}, h = {h}."],
  ("The volume is {}.", "El volumen es {}."))
T(g, "A:50..900:1 ±1; k:0.01..0.9:3 ±2; t:0.5..9:2 ±1", "A*exp(-k*t)", lambda A, k, t: A * exp(-k * t),
  ["Evaluate y = A*exp(-k*t) and its uncertainty for A = {A}, k = {k}, t = {t}.", "A = {A}, k = {k}, t = {t}. Error propagation in A e^(-k t), please.", "What are y and its error if y = A exp(-kt), with A = {A}, k = {k} and t = {t}?"],
  ["Evalúa y = A*exp(-k*t) y su incertidumbre con A = {A}, k = {k}, t = {t}.", "A = {A}, k = {k}, t = {t}. Propaga el error en A e^(-k t), por favor.", "¿Cuánto valen y y su error si y = A exp(-kt), con A = {A}, k = {k} y t = {t}?"],
  ("The result is {}.", "El resultado es {}."))
T(g, "p:2..90:1 ±1; q:2..90:1 ±1; r:2..90:1 ±1", "p*q/r", lambda p, q, r: p * q / r,
  ["p = {p}, q = {q}, r = {r}. Find p*q/r with its RSS uncertainty.", "Combine {p} times {q}, divided by {r}, and tell me the error.", "I need w = p q / r and its uncertainty. Data: p = {p}; q = {q}; r = {r}."],
  ["p = {p}, q = {q}, r = {r}. Halla p*q/r con su incertidumbre.", "Combina {p} por {q}, dividido entre {r}, y dime el error.", "Necesito w = p q / r y su incertidumbre. Datos: p = {p}; q = {q}; r = {r}."],
  ("The result is {}.", "El resultado es {}."))
T(g, "x:2..90:2 ±1", "log(x)", lambda x: log(x),
  ["ln(x) for x = {x}: value and uncertainty.", "If x = {x}, how uncertain is its natural logarithm?", "Take the natural log of {x} and carry the error along."],
  ["ln(x) con x = {x}: valor e incertidumbre.", "Si x = {x}, ¿qué incertidumbre tiene su logaritmo natural?", "Haz el logaritmo natural de {x} y arrastra el error."],
  ("The logarithm is {}.", "El logaritmo es {}."))
T(g, "m:0.1..5:3 kg ±0.5; v:1..30:2 m/s ±1", "m*v**2/2", lambda m, v: m * v * v / 2,
  ["Kinetic energy and its error for a mass of {m} at {v}.", "We measured m = {m} and v = {v}. How well do we know the kinetic energy?", "A cart ({m}) passes the gate at {v}. Kinetic energy with uncertainty?"],
  ["Energía cinética y su error para una masa de {m} a {v}.", "Medimos m = {m} y v = {v}. ¿Con qué precisión conocemos la energía cinética?", "Un carrito ({m}) pasa por la barrera a {v}. ¿Energía cinética con incertidumbre?"],
  ("The kinetic energy is {}.", "La energía cinética es {}."))
T(g, "a:200..900:1 ±0.5; b:20..190:1 ±1", "a-b", lambda a, b: a - b,
  ["{a} minus {b}: what is left and what is its uncertainty?", "Subtract {b} from {a} and combine the errors.", "Before: {a}. After: {b}. Drop, with error?"],
  ["{a} menos {b}: ¿qué queda y con qué incertidumbre?", "Resta {b} de {a} y combina los errores.", "Antes: {a}. Después: {b}. ¿Bajada, con error?"],
  ("The difference is {}.", "La diferencia es {}."))

# === Chemistry =======================================================================================================
g = "chemistry"
F = {"formulas": MOLAR}  # {X} becomes a formula and Mm its molar mass in kg/mol
T(g, "m:0.5..500:1 g", "m/molar_mass(X)", lambda m, Mm: m / Mm,
  ["Moles in {m} of {X}?", "I have {m} of {X}. What amount of substance is that?", "Convert {m} of {X} to moles."],
  ["¿Moles en {m} de {X}?", "Tengo {m} de {X}. ¿Qué cantidad de sustancia es?", "Pasa {m} de {X} a moles."],
  ("There are {}.", "Hay {}."), **F)
T(g, "n:0.05..12:2 mol", "n*molar_mass(X)", lambda n, Mm: n * Mm,
  ["Mass of {n} of {X}.", "How heavy are {n} of {X}?", "A recipe asks for {n} of {X}. How much do I put on the scale?"],
  ["Masa de {n} de {X}.", "¿Cuánto pesan {n} de {X}?", "Una receta pide {n} de {X}. ¿Cuánto pongo en la balanza?"],
  ("The mass is {}.", "La masa es {}."), **F)
T(g, "", "molar_mass(X)", lambda Mm: Mm,
  ["{X}: what is its molar mass?", "How much does one mole of {X} weigh?", "Give me the molecular weight of {X}."],
  ["¿Masa molar de {X}?", "¿Cuánto pesa un mol de {X}?", "Dame el peso molecular de {X}."],
  ("The molar mass is {}.", "La masa molar es {}."), **F)
T(g, "", 'molar_mass("X")', lambda Mm: Mm,
  ["What is the molar mass of {X}?", "Add up the atomic weights in {X}.", "Weight of a mole of {X}, please."],
  ["¿Cuál es la masa molar de {X}?", "Suma los pesos atómicos de {X}.", "Peso de un mol de {X}, por favor."],
  ("The molar mass is {}.", "La masa molar es {}."), formulas=MOLAR_QUOTED)
T(g, "m:1..200:1 g; V:0.1..5:2 L", "m/molar_mass(X)/V", lambda m, V, Mm: m / Mm / V,
  ["{m} of {X} dissolved to make {V}. Molar concentration?", "What molarity do I get with {m} of {X} in {V} of solution?", "Concentration of a solution with {m} of {X} per {V}."],
  ["{m} de {X} disueltos hasta {V}. ¿Concentración molar?", "¿Qué molaridad sale con {m} de {X} en {V} de disolución?", "Preparo {V} con {m} de {X}. ¿Molaridad?"],
  ("The concentration is {}.", "La concentración es {}."), **F)
T(g, "c1:1..12:1 mol/L; c2:0.05..0.9:2 mol/L; V2:100..2000 mL", "c2*V2/c1", lambda c1, c2, V2: c2 * V2 / c1,
  ["What volume of a {c1} stock do I need to prepare {V2} at {c2}?", "Dilution: from {c1} to {c2}, final volume {V2}. How much stock?", "I have acid at {c1} and want {V2} of it at {c2}. How much do I pipette?"],
  ["¿Qué volumen de una disolución madre de {c1} necesito para preparar {V2} a {c2}?", "Dilución: de {c1} a {c2}, volumen final {V2}. ¿Cuánta disolución madre?", "Tengo ácido a {c1} y quiero {V2} a {c2}. ¿Cuánto pipeteo?"],
  ("Take {}.", "Toma {}."))
T(g, "m:0.1..90:1 g", "m/molar_mass(X)*N_A", lambda m, Mm: m / Mm * NA,
  ["Number of molecules (or formula units) in {m} of {X}.", "How many units of {X} are there in {m} of it?", "Count the molecules in a {m} sample of {X}."],
  ["Número de moléculas (o unidades fórmula) en {m} de {X}.", "¿Cuántas unidades de {X} hay en {m}?", "Cuenta las moléculas de una muestra de {m} de {X}."],
  ("There are {}.", "Hay {}."), **F)
T(g, "h:1e-12..1e-2", "-log10(h)", lambda h: -log10(h),
  ["The hydrogen ion concentration is {h} mol/L. pH?", "What pH corresponds to {h} mol/L of H+?", "Turn [H+] = {h} M into pH."],
  ["La concentración de iones hidrógeno es {h} mol/L. ¿pH?", "¿Qué pH corresponde a {h} mol/L de H+?", "Pasa [H+] = {h} M a pH."],
  ("The pH is {}.", "El pH es {}."), alone=True)
T(g, "p:1..13:2", "10**(-p)", lambda p: 10 ** (-p),
  ["Which H+ concentration, in mol/L, gives a pH of {p}?", "pH = {p}. What's [H+] in mol/L?", "Go back from pH {p} to the concentration of protons (mol/L)."],
  ["¿Qué concentración de H+, en mol/L, da un pH de {p}?", "pH = {p}. ¿Cuánto vale [H+] en mol/L?", "Vuelve del pH {p} a la concentración de protones (mol/L)."],
  ("It is {} mol/L.", "Es {} mol/L."))
T(g, "P:0.5..9:1 atm; T:-10..150 degC", "P*molar_mass(X)/(R_gas*T)", lambda P, T, Mm: P * Mm / (R * T),
  ["Density of {X} gas at {P} and {T}, taken as ideal.", "How dense is gaseous {X} at {T} under {P}? Ideal gas.", "Ideal gas law for density: gas {X}, {P}, {T}."],
  ["Densidad del gas {X} a {P} y {T}, como gas ideal.", "¿Qué densidad tiene {X} gaseoso a {T} y {P}? Gas ideal.", "Ley de los gases para la densidad: gas {X}, {P}, {T}."],
  ("The density is {}.", "La densidad es {}."), formulas={k: MOLAR[k] for k in ("CO2", "CH4", "N2", "He", "NH3", "SO2", "C3H8")})
T(g, "m:5..900:1 g", "4*m/molar_mass(Fe)*molar_mass(X)/3", lambda m, Mm: 4 * m / (3 * W["Fe"] / 1000) * W["Al"] / 1000,
  ["In 4 Al + 3 X -> products, 3 mol of iron need 4 mol of aluminium. How much Al goes with {m} of Fe?", "Mole ratio Al:Fe is 4:3. What mass of aluminium matches {m} of iron?"],
  ["La proporción molar Al:Fe es 4:3. ¿Qué masa de aluminio corresponde a {m} de hierro?", "Por cada 3 mol de hierro hacen falta 4 mol de aluminio. ¿Cuánto Al va con {m} de Fe?"],
  ("The mass is {}.", "La masa es {}."), formulas={"Al": W["Al"]})
T(g, "m:5..900:1 g", "2*m/(2*molar_mass(H2))*molar_mass(H2O)", lambda m: m / (2 * W["H"]) * (2 * W["H"] + W["O"]),
  ["2 H2 + O2 -> 2 H2O. How much water comes from burning {m} of hydrogen?", "Burn {m} of H2 completely. Mass of the water produced?", "Water yield when {m} of hydrogen gas react with plenty of oxygen."],
  ["2 H2 + O2 -> 2 H2O. ¿Cuánta agua sale de quemar {m} de hidrógeno?", "Se queman del todo {m} de H2. ¿Masa del agua producida?", "Agua que se obtiene cuando {m} de hidrógeno reaccionan con oxígeno de sobra."],
  ("It makes {} of water.", "Se forman {} de agua."))
T(g, "Ea:30..120 kJ/mol; T1:10..40 degC; T2:45..90 degC", "exp(Ea/R_gas*(1/T1-1/T2))", lambda Ea, T1, T2: exp(Ea / R * (1 / T1 - 1 / T2)),
  ["By what factor does a reaction with an activation energy of {Ea} speed up between {T1} and {T2}?", "Ratio k2/k1 from Arrhenius: Ea = {Ea}, T1 = {T1}, T2 = {T2}.", "Ea is {Ea}. If I heat from {T1} to {T2}, how many times faster does it go?"],
  ["¿Por cuánto se multiplica la velocidad de una reacción con energía de activación {Ea} entre {T1} y {T2}?", "Cociente k2/k1 de Arrhenius: Ea = {Ea}, T1 = {T1}, T2 = {T2}.", "Ea es {Ea}. Si caliento de {T1} a {T2}, ¿cuántas veces más rápido va?"],
  ("The factor is {}.", "El factor es {}."))
T(g, "E0:-0.8..1.9:2 V; n:1..3; Q:1e-5..1e3; T:15..40 degC", "E0-R_gas*T/(n*N_A*e_charge)*log(Q)", lambda E0, n, Q, T: E0 - R * T / (n * NA * QE) * log(Q),
  ["Nernst equation: standard potential {E0}, {n} electrons transferred, Q = {Q}, {T}. Cell potential?", "What voltage does the cell give at {T} if E0 = {E0}, n = {n} and the reaction quotient is {Q}?", "E = E0 - RT/(nF) ln Q with E0 = {E0}, n = {n}, Q = {Q}, T = {T}."],
  ["Ecuación de Nernst: potencial estándar {E0}, {n} electrones, Q = {Q}, {T}. ¿Potencial de la pila?", "¿Qué tensión da la pila a {T} si E0 = {E0}, n = {n} y el cociente de reacción es {Q}?", "E = E0 - RT/(nF) ln Q con E0 = {E0}, n = {n}, Q = {Q}, T = {T}."],
  ("The potential is {}.", "El potencial es {}."), near=False)
T(g, "c:0.01..1.5:2 mol/L; T:4..45 degC", "c*R_gas*T", lambda c, T: c * R * T,
  ["Osmotic pressure of a {c} sugar solution at {T}.", "At {T}, how much pressure stops osmosis into a solution of {c} (no dissociation)?", "Van 't Hoff: c = {c}, T = {T}. Pi?"],
  ["Presión osmótica de una disolución de azúcar de {c} a {T}.", "A {T}, ¿qué presión frena la ósmosis hacia una disolución de {c} (sin disociación)?", "Van 't Hoff: c = {c}, T = {T}. ¿Pi?"],
  ("The osmotic pressure is {}.", "La presión osmótica es {}."))

# === Electricity and magnetism =======================================================================================
g = "electricity"
T(g, "V:1.5..48:1 V; R:10..9000 ohm", "V/R", lambda V, R: V / R,
  ["Current through {R} with {V} across it.", "I connect {V} to a {R} load. How many amps?", "Ohm's law: V = {V}, R = {R}, I = ?"],
  ["Corriente que pasa por {R} con {V} en sus extremos.", "Conecto {V} a una carga de {R}. ¿Cuántos amperios?", "Ley de Ohm: V = {V}, R = {R}, ¿I?"],
  ("The current is {}.", "La corriente es {}."))
T(g, "R1:10..900 ohm; R2:1..90 kohm; R3:100..5000 ohm", "R1+R2+R3", lambda R1, R2, R3: R1 + R2 + R3,
  ["Series resistance of {R1}, {R2} and {R3}.", "{R1}, {R2} and {R3} one after another: total resistance?", "What single resistor replaces {R1} + {R2} + {R3} in series?"],
  ["Resistencia en serie de {R1}, {R2} y {R3}.", "{R1}, {R2} y {R3}, una detrás de otra: ¿resistencia total?", "¿Qué resistencia única sustituye a {R1} + {R2} + {R3} en serie?"],
  ("The total is {}.", "El total es {}."))
T(g, "R1:10..900 ohm; R2:10..900 ohm", "R1*R2/(R1+R2)", lambda R1, R2: R1 * R2 / (R1 + R2),
  ["Two resistors side by side, {R1} and {R2}. What do they amount to?", "Replace {R1} in parallel with {R2} by one resistor.", "{R1} parallel to {R2}?"],
  ["Dos resistencias en paralelo, {R1} y {R2}. ¿A cuánto equivalen?", "Sustituye {R1} en paralelo con {R2} por una sola resistencia.", "¿{R1} en paralelo con {R2}?"],
  ("They are equivalent to {}.", "Equivalen a {}."))
T(g, "I:5..950 mA; R:1..2000 ohm", "I**2*R", lambda I, R: I * I * R,
  ["Heat dissipated per second by {R} carrying {I}.", "Power lost in a {R} resistor with {I} through it?", "I = {I}, R = {R}: how many watts turn into heat?"],
  ["Calor por segundo que disipa una resistencia de {R} con {I}.", "¿Potencia perdida en una resistencia de {R} por la que pasan {I}?", "I = {I}, R = {R}: ¿cuántos vatios se van en calor?"],
  ("The power is {}.", "La potencia es {}."))
T(g, "V:3..24:1 V; R1:1..90 kohm; R2:1..90 kohm", "V*R2/(R1+R2)", lambda V, R1, R2: V * R2 / (R1 + R2),
  ["Voltage divider: {V} in, {R1} on top, {R2} to ground. Output?", "I feed {V} into a divider made of {R1} (upper) and {R2} (lower). What voltage is in the middle?", "Vout of a divider with Vin = {V}, R1 = {R1}, R2 = {R2} (output across R2)."],
  ["Divisor de tensión: entrada {V}, {R1} arriba, {R2} a masa. ¿Salida?", "Alimento con {V} un divisor de {R1} (arriba) y {R2} (abajo). ¿Qué tensión hay en el medio?", "Vout de un divisor con Vin = {V}, R1 = {R1}, R2 = {R2} (salida en R2)."],
  ("The output is {}.", "La salida es {}."))
T(g, "R:1..900 kohm; C:0.1..90:1 uF", "R*C", lambda R, C: R * C,
  ["Time constant of {R} with {C}.", "How slow is an RC filter with R = {R} and C = {C}? I mean tau.", "{R} charging {C}: tau?"],
  ["Constante de tiempo de {R} con {C}.", "¿Cómo de lento es un filtro RC con R = {R} y C = {C}? Me refiero a tau.", "{R} cargando {C}: ¿tau?"],
  ("The time constant is {}.", "La constante de tiempo es {}."))
T(g, "V:3..60 V; R:1..90 kohm; C:1..90 uF; t:5..900 ms", "V*exp(-t/(R*C))", lambda V, R, C, t: V * exp(-t / (R * C)),
  ["A capacitor of {C} at {V} discharges through {R}. Voltage after {t}?", "Discharge: V0 = {V}, R = {R}, C = {C}. What's left at t = {t}?", "How many volts remain on {C} after {t} if it started at {V} and bleeds through {R}?"],
  ["Un condensador de {C} a {V} se descarga por {R}. ¿Tensión a los {t}?", "Descarga: V0 = {V}, R = {R}, C = {C}. ¿Qué queda en t = {t}?", "¿Cuántos voltios quedan en {C} tras {t} si empezó a {V} y se descarga por {R}?"],
  ("The voltage is {}.", "La tensión es {}."))
T(g, "f:20..20000 Hz; C:1..900 nF", "1/(2*pi*f*C)", lambda f, C: 1 / (2 * pi * f * C),
  ["Reactance of {C} at {f}.", "How much does a {C} capacitor oppose a {f} signal?", "Xc for C = {C} and f = {f}?"],
  ["Reactancia de {C} a {f}.", "¿Cuánto se opone un condensador de {C} a una señal de {f}?", "¿Xc para C = {C} y f = {f}?"],
  ("The reactance is {}.", "La reactancia es {}."))
T(g, "f:50..50000 Hz; L:1..900 mH", "2*pi*f*L", lambda f, L: 2 * pi * f * L,
  ["Reactance of a {L} coil at {f}.", "Inductor {L}, frequency {f}. XL?", "At {f}, how many ohms does {L} look like?"],
  ["Reactancia de una bobina de {L} a {f}.", "Bobina {L}, frecuencia {f}. ¿XL?", "A {f}, ¿cuántos ohmios parece tener {L}?"],
  ("The reactance is {}.", "La reactancia es {}."))
T(g, "q:1..90 nC; r:2..90 cm", "q/(4*pi*eps_0*r**2)", lambda q, r: KC * q / r**2,
  ["Electric field {r} away from a point charge of {q}.", "How strong is the field of {q} at a distance of {r} in vacuum?", "E of a point charge: q = {q}, r = {r}."],
  ["Campo eléctrico a {r} de una carga puntual de {q}.", "¿Qué intensidad tiene el campo de {q} a una distancia de {r} en el vacío?", "E de una carga puntual: q = {q}, r = {r}."],
  ("The field is {}.", "El campo es {}."))
T(g, "N:100..5000; L:5..60 cm; I:0.1..9:1 A", "mu_0*N*I/L", lambda N, L, I: si.mu_0 * N * I / L,
  ["Field inside a solenoid of {N} turns, {L} long, carrying {I}.", "A coil with {N} turns over {L} takes {I}. Magnetic field in its centre?", "B = mu_0 N I / L with N = {N}, I = {I}, L = {L}."],
  ["Campo dentro de un solenoide de {N} espiras y {L} de largo con {I}.", "Una bobina de {N} vueltas en {L} lleva {I}. ¿Campo magnético en el centro?", "B = mu_0 N I / L con N = {N}, I = {I}, L = {L}."],
  ("The field is {}.", "El campo es {}."))
T(g, "L:1..900 mH; I:0.1..12:1 A", "L*I**2/2", lambda L, I: L * I * I / 2,
  ["Magnetic energy stored by {L} at {I}.", "What energy is in the field of a {L} inductor with {I} flowing?", "A coil of {L} carries {I}. How many joules does it hold?"],
  ["Energía magnética que guarda {L} con {I}.", "¿Qué energía hay en el campo de una bobina de {L} por la que pasan {I}?", "Una bobina de {L} lleva {I}. ¿Cuántos julios almacena?"],
  ("The energy is {}.", "La energía es {}."))
T(g, "I:0.1..30:1 A; t:1..12 h", "I*t", lambda I, t: I * t,
  ["Charge that passes in {t} with {I}.", "A battery supplies {I} for {t}. How many coulombs is that?", "Total charge for {I} during {t}?"],
  ["Carga que pasa en {t} con {I}.", "Una batería da {I} durante {t}. ¿Cuántos culombios son?", "¿Carga total con {I} durante {t}?"],
  ("The charge is {}.", "La carga es {}."))
T(g, "v:1e5..1e7 m/s; B:2..900 mT", "m_e*v/(e_charge*B)", lambda v, B: ME * v / (QE * B),
  ["Radius of the circle that an electron at {v} makes in a field of {B} (non-relativistic).", "Cyclotron radius of an electron: v = {v}, B = {B}.", "An electron enters {B} at right angles, moving at {v}. How wide does it turn (radius)?"],
  ["Radio del círculo que describe un electrón a {v} en un campo de {B} (no relativista).", "Radio de ciclotrón de un electrón: v = {v}, B = {B}.", "Un electrón entra perpendicular a un campo de {B} a {v}. ¿Con qué radio gira?"],
  ("The radius is {}.", "El radio es {}."))
T(g, "P:5..3000 W; t:1..24 h", "P*t", lambda P, t: P * t,
  ["Energy used by a {P} device in {t}.", "I leave something of {P} on for {t}. How much energy does it take?", "Consumption: {P} during {t}. Joules?"],
  ["Energía que gasta un aparato de {P} en {t}.", "Dejo encendido algo de {P} durante {t}. ¿Cuánta energía consume?", "Consumo: {P} durante {t}. ¿Julios?"],
  ("The energy is {}.", "La energía es {}."))
T(g, "E:3..90:1 kW*h; P:0.5..11:1 kW", "E/P", lambda E, P: E / P,
  ["How long does a {P} charger need for {E}?", "Battery of {E}, load of {P}: how long does it last?", "Time to deliver {E} at {P}."],
  ["¿Cuánto necesita un cargador de {P} para dar {E}?", "Batería de {E}, consumo de {P}: ¿cuánto dura?", "Tiempo para entregar {E} a {P}."],
  ("It takes {}.", "Se necesitan {}."))

# === Waves, light and quanta =========================================================================================
g = "waves and quanta"
T(g, "l:350..1600 nm", "c_0/l", lambda l: C0 / l,
  ["Frequency of light with a wavelength of {l} in vacuum.", "Which frequency belongs to {l} light?", "f = c/lambda for lambda = {l}?"],
  ["Frecuencia de la luz de longitud de onda {l} en el vacío.", "¿Qué frecuencia corresponde a una luz de {l}?", "¿f = c/lambda para lambda = {l}?"],
  ("The frequency is {}.", "La frecuencia es {}."))
T(g, "l:200..1600 nm", "h_planck*c_0/l", lambda l: H * C0 / l,
  ["Energy of one photon at {l}.", "What energy does each photon of a {l} laser carry?", "Photon, wavelength {l}: energy in joules?"],
  ["Energía de un fotón de {l}.", "¿Qué energía lleva cada fotón de un láser de {l}?", "Fotón de longitud de onda {l}: ¿energía en julios?"],
  ("Each photon has {}.", "Cada fotón tiene {}."))
T(g, "f:1e6..1e19 Hz", "h_planck*f", lambda f: H * f,
  ["Quantum of energy at {f}.", "E = h f with f = {f}.", "How much energy is in a photon whose frequency is {f}?"],
  ["Cuanto de energía a {f}.", "E = h f con f = {f}.", "¿Cuánta energía hay en un fotón de frecuencia {f}?"],
  ("The energy is {}.", "La energía es {}."))
T(g, "P:0.5..90:1 mW; l:400..1100 nm", "P*l/(h_planck*c_0)", lambda P, l: P * l / (H * C0),
  ["Photons per second from a {P} beam at {l}.", "A laser pointer gives {P} at {l}. How many photons leave it each second?", "Photon rate for power {P}, wavelength {l}?"],
  ["Fotones por segundo de un haz de {P} a {l}.", "Un puntero láser da {P} a {l}. ¿Cuántos fotones salen cada segundo?", "¿Ritmo de fotones para una potencia de {P} y longitud de onda {l}?"],
  ("It emits {} photons per second.", "Emite {} fotones por segundo."), rate=True)
T(g, "f:100..3000 Hz; v:5..45 m/s; c:330..350 m/s", "f*c/(c-v)", lambda f, v, c: f * c / (c - v),
  ["A siren of {f} comes towards me at {v}. What pitch do I hear if sound travels at {c}?", "Doppler: source at {f} approaching at {v}, speed of sound {c}. Observed frequency?", "Speed of sound {c}. An ambulance ({f}) approaches at {v}. Frequency heard by someone standing still?"],
  ["Una sirena de {f} se me acerca a {v}. ¿Qué tono oigo si el sonido va a {c}?", "Doppler: fuente de {f} que se acerca a {v}, velocidad del sonido {c}. ¿Frecuencia observada?", "Velocidad del sonido {c}. Una ambulancia ({f}) se acerca a {v}. ¿Qué frecuencia oye alguien quieto?"],
  ("The observed frequency is {}.", "La frecuencia observada es {}."))
T(g, "n2:3..7", "h_planck*c_0*Ry*(1/4-1/n2**2)", lambda n2: H * C0 * 10973731.568157 * (0.25 - 1 / n2**2),
  ["Balmer series: energy factor for a jump from n = {n2} to n = 2 in hydrogen, as h*c*R*(1/4 - 1/n^2) with R = 10973731.568157 1/m."],
  ["Serie de Balmer: energía del salto de n = {n2} a n = 2 en el hidrógeno, como h*c*R*(1/4 - 1/n²) con R = 10973731.568157 1/m."],
  ("The energy is {}.", "La energía es {}."), code_pre="Ry=10973731.568157 1/m")
T(g, "m:1e-27..1e-25 kg; v:1e3..1e6 m/s", "h_planck/(m*v)", lambda m, v: H / (m * v),
  ["Matter wavelength of a particle of {m} at {v}.", "What is lambda = h/(m v) for m = {m} and v = {v}?", "How long is the quantum wave of something of {m} moving at {v}?"],
  ["Longitud de onda de materia de una partícula de {m} a {v}.", "¿Cuánto vale lambda = h/(m v) con m = {m} y v = {v}?", "¿Qué longitud tiene la onda cuántica de algo de {m} que va a {v}?"],
  ("The wavelength is {}.", "La longitud de onda es {}."))
T(g, "F:20..400 N; mu:0.3..9:1 g/m", "sqrt(F/mu)", lambda F, mu: sqrt(F / mu),
  ["Wave speed on a string with tension {F} and {mu} of linear density.", "A string weighs {mu} and is pulled with {F}. How fast do pulses run along it?", "v = sqrt(F/mu): F = {F}, mu = {mu}."],
  ["Velocidad de las ondas en una cuerda con tensión {F} y densidad lineal {mu}.", "Una cuerda pesa {mu} y se tensa con {F}. ¿A qué velocidad corre un pulso?", "v = sqrt(F/mu): F = {F}, mu = {mu}."],
  ("The speed is {}.", "La velocidad es {}."))
T(g, "L:20..300 cm; c:331..349 m/s", "c/(4*L)", lambda L, c: c / (4 * L),
  ["Lowest note of a pipe {L} long closed at one end, speed of sound {c}.", "A tube open at one end only is {L} long. Fundamental frequency if sound goes at {c}?", "Closed pipe, {L}, c = {c}: first harmonic?"],
  ["Nota más grave de un tubo de {L} cerrado por un extremo, velocidad del sonido {c}.", "Un tubo abierto solo por un lado mide {L}. ¿Frecuencia fundamental si el sonido va a {c}?", "Tubo cerrado, {L}, c = {c}: ¿primer armónico?"],
  ("The fundamental is {}.", "La fundamental es {}."))
T(g, "d:0.15..0.6:3 nm; l:0.05..0.25:3 nm", "asin(l/(2*d))", lambda d, l: asin(l / (2 * d)),
  ["Bragg angle (first order, in radians) for planes {d} apart and X-rays of {l}.", "X-rays of {l} on a crystal with spacing {d}. At which angle is the first reflection? Radians.", "Solve n lambda = 2 d sin(theta) for theta: n = 1, lambda = {l}, d = {d}."],
  ["Ángulo de Bragg (primer orden, en radianes) para planos separados {d} y rayos X de {l}.", "Rayos X de {l} sobre un cristal con separación {d}. ¿En qué ángulo está la primera reflexión? Radianes.", "Despeja theta en n lambda = 2 d sin(theta): n = 1, lambda = {l}, d = {d}."],
  ("The angle is {}.", "El ángulo es {}."), near=False)
T(g, "P:5..900 W; r:1..60 m", "P/(4*pi*r**2)", lambda P, r: P / (4 * pi * r * r),
  ["Intensity {r} from a lamp that sends {P} equally in all directions.", "A speaker radiates {P} as a sphere. Intensity at {r}?", "Inverse square law: {P} at a distance of {r}. W/m^2?"],
  ["Intensidad a {r} de una lámpara que emite {P} por igual en todas direcciones.", "Un altavoz radia {P} en esfera. ¿Intensidad a {r}?", "Ley del inverso del cuadrado: {P} a una distancia de {r}. ¿W/m²?"],
  ("The intensity is {}.", "La intensidad es {}."))
T(g, "d:0.05..900:2 nm", "hbar/(2*d)", lambda d: HBAR / (2 * d),
  ["Minimum momentum uncertainty of a particle confined to {d}.", "Heisenberg: position known within {d}. Smallest spread in momentum?", "Delta x = {d}. What is hbar/(2 Delta x)?"],
  ["Incertidumbre mínima del momento de una partícula confinada en {d}.", "Heisenberg: posición conocida con un margen de {d}. ¿Menor dispersión del momento?", "Delta x = {d}. ¿Cuánto es hbar/(2 Delta x)?"],
  ("It is {}.", "Es {}."))

# === Heat and fluids =================================================================================================
g = "heat and fluids"
T(g, "n:0.1..9:2 mol; T:-30..200 degC; V:0.5..60:1 L", "n*R_gas*T/V", lambda n, T, V: n * R * T / V,
  ["Pressure of {n} of ideal gas in {V} at {T}.", "{n} of gas, {V}, {T}. Ideal gas pressure?", "I seal {n} of an ideal gas in a {V} bottle at {T}. What pressure builds up?"],
  ["Presión de {n} de gas ideal en {V} a {T}.", "{n} de gas, {V}, {T}. ¿Presión del gas ideal?", "Encierro {n} de un gas ideal en una botella de {V} a {T}. ¿Qué presión hay?"],
  ("The pressure is {}.", "La presión es {}."))
T(g, "P:80..900 kPa; V:0.5..60:1 L; T:-30..200 degC", "P*V/(R_gas*T)", lambda P, V, T: P * V / (R * T),
  ["Amount of ideal gas in {V} at {P} and {T}.", "A tank of {V} is at {P} and {T}. How many moles are inside?", "n = PV/(RT): P = {P}, V = {V}, T = {T}."],
  ["Cantidad de gas ideal en {V} a {P} y {T}.", "Un depósito de {V} está a {P} y {T}. ¿Cuántos moles hay dentro?", "n = PV/(RT): P = {P}, V = {V}, T = {T}."],
  ("There are {}.", "Hay {}."))
T(g, "T:-80..900 degC", "sqrt(3*R_gas*T/molar_mass(X))", lambda T, Mm: sqrt(3 * R * T / Mm),
  ["RMS speed of {X} molecules at {T}.", "How fast, root mean square, do {X} molecules move at {T}?", "v_rms of {X} gas, temperature {T}?"],
  ["Velocidad cuadrática media de las moléculas de {X} a {T}.", "¿A qué velocidad (cuadrática media) se mueven las moléculas de {X} a {T}?", "¿v_rms del gas {X} a {T}?"],
  ("The RMS speed is {}.", "La velocidad cuadrática media es {}."), formulas={k: MOLAR[k] for k in ("CO2", "CH4", "N2", "He", "NH3", "SO2", "H2O")})
T(g, "m:0.2..9:1 kg; dT:5..80 delta_degC; P:0.8..3:1 kW", "m*c*dT/P", lambda m, dT, P: m * 4186 * dT / P,
  ["How long does {P} take to warm {m} of water by {dT}? c = 4186 J/(kg*K), no losses.", "Water: {m}. Temperature rise: {dT}. Heater: {P}. Specific heat: 4186 J/(kg*K). Time?", "I heat {m} of water by {dT} with {P}. If c is 4186 J/(kg*K), when is it done?"],
  ["¿Cuánto tardan {P} en calentar {m} de agua {dT}? c = 4186 J/(kg*K), sin pérdidas.", "Agua: {m}. Subida: {dT}. Resistencia: {P}. Calor específico: 4186 J/(kg*K). ¿Tiempo?", "Caliento {m} de agua {dT} con {P}. Si c es 4186 J/(kg*K), ¿cuánto tarda?"],
  ("It takes {}.", "Tarda {}."), code_pre="c=4186 J/(kg*K)")
T(g, "m1:0.1..5:1 kg; T1:60..95 degC; m2:0.1..5:1 kg; T2:5..30 degC", "(m1*T1+m2*T2)/(m1+m2)", lambda m1, T1, m2, T2: (m1 * T1 + m2 * T2) / (m1 + m2),
  ["I mix {m1} of water at {T1} with {m2} at {T2}. Final temperature, no losses?", "Hot water ({m1}, {T1}) meets cold water ({m2}, {T2}). Where does the temperature settle?", "Equilibrium temperature of {m1} at {T1} plus {m2} at {T2}, both water."],
  ["Mezclo {m1} de agua a {T1} con {m2} a {T2}. ¿Temperatura final, sin pérdidas?", "Agua caliente ({m1}, {T1}) con agua fría ({m2}, {T2}). ¿En qué temperatura se quedan?", "Temperatura de equilibrio de {m1} a {T1} más {m2} a {T2}, las dos de agua."],
  ("The final temperature is {}.", "La temperatura final es {}."))
T(g, "m:0.05..20:2 kg; Lf:200..2300 kJ/kg", "m*Lf", lambda m, Lf: m * Lf,
  ["Heat to change the phase of {m} with a latent heat of {Lf}.", "Latent heat {Lf}, mass {m}. Energy?", "What energy does it take to melt or boil {m} if it needs {Lf}?"],
  ["Calor para cambiar de fase {m} con un calor latente de {Lf}.", "Calor latente {Lf}, masa {m}. ¿Energía?", "¿Qué energía hace falta para fundir o hervir {m} si necesita {Lf}?"],
  ("It takes {}.", "Hacen falta {}."))
T(g, "P1:90..400 kPa; V1:0.5..40:1 L; V2:0.5..40:1 L", "P1*V1/V2", lambda P1, V1, V2: P1 * V1 / V2,
  ["Gas at {P1} goes from {V1} to {V2} at constant temperature. New pressure?", "Boyle: {V1} at {P1} become {V2}. P2?", "A piston takes a gas from {V1} to {V2} slowly, with no change in temperature. It began at {P1}. Where does it end?"],
  ["Un gas a {P1} pasa de {V1} a {V2} a temperatura constante. ¿Nueva presión?", "Boyle: {V1} a {P1} pasan a {V2}. ¿P2?", "Un pistón lleva un gas de {V1} a {V2} despacio, sin cambiar la temperatura. Empezó a {P1}. ¿Dónde acaba?"],
  ("The new pressure is {}.", "La nueva presión es {}."))
T(g, "h:0.5..90:1 m; rho:700..1300 kg/m^3", "rho*g_0*h", lambda h, rho: rho * G0 * h,
  ["Gauge pressure under {h} of a liquid of {rho}, standard gravity.", "How much pressure does a {h} column of liquid ({rho}) add? Use g_0.", "rho g h with rho = {rho} and h = {h}, standard gravity."],
  ["Presión manométrica bajo {h} de un líquido de {rho}, gravedad estándar.", "¿Cuánta presión añade una columna de {h} de un líquido de {rho}? Usa g_0.", "rho g h con rho = {rho} y h = {h}, gravedad estándar."],
  ("The pressure is {}.", "La presión es {}."))
T(g, "h:0.2..15:1 m", "sqrt(2*g_0*h)", lambda h: sqrt(2 * G0 * h),
  ["A tank leaks through a hole {h} below the surface. Exit speed of the water (Torricelli, g_0)?", "How fast does water jet out of an opening under {h} of water? Standard gravity.", "Torricelli's law with a depth of {h} and g_0."],
  ["Un depósito pierde por un agujero {h} por debajo de la superficie. ¿Velocidad de salida del agua (Torricelli, g_0)?", "¿A qué velocidad sale el agua por una abertura con {h} de agua encima? Gravedad estándar.", "Ley de Torricelli con una profundidad de {h} y g_0."],
  ("It leaves at {}.", "Sale a {}."))
T(g, "v1:0.2..5:1 m/s; A1:5..90 cm^2; A2:1..60 cm^2", "v1*A1/A2", lambda v1, A1, A2: v1 * A1 / A2,
  ["Water moves at {v1} where the pipe has {A1} of section. How fast where it has {A2}?", "Continuity: v1 = {v1}, A1 = {A1}, A2 = {A2}. v2?", "A hose goes from {A1} to {A2}. The water enters at {v1}. Exit speed?"],
  ["El agua va a {v1} donde la tubería tiene {A1} de sección. ¿A cuánto va donde tiene {A2}?", "Continuidad: v1 = {v1}, A1 = {A1}, A2 = {A2}. ¿v2?", "Una manguera pasa de {A1} a {A2}. El agua entra a {v1}. ¿Velocidad de salida?"],
  ("The speed is {}.", "La velocidad es {}."))
T(g, "Q:200..90000 J; m:0.1..5:2 kg; dT:3..60:1 delta_degC", "Q/(m*dT)", lambda Q, m, dT: Q / (m * dT),
  ["{m} of metal warms by {dT} after taking {Q}. Specific heat?", "Which specific heat explains {Q} heating {m} by {dT}?", "c = Q/(m dT): Q = {Q}, m = {m}, dT = {dT}."],
  ["{m} de metal se calientan {dT} tras recibir {Q}. ¿Calor específico?", "¿Qué calor específico explica que {Q} calienten {m} en {dT}?", "c = Q/(m dT): Q = {Q}, m = {m}, dT = {dT}."],
  ("The specific heat is {}.", "El calor específico es {}."))
T(g, "T:200..6000 K", "sigma_sb*T**4", lambda T: si.sigma * T**4,
  ["Radiated power per square metre of an ideal black surface at {T}.", "Stefan-Boltzmann flux at {T}?", "How much does each square metre of a black body give off at {T}?"],
  ["Potencia radiada por metro cuadrado de una superficie negra ideal a {T}.", "¿Flujo de Stefan-Boltzmann a {T}?", "¿Cuánto emite cada metro cuadrado de un cuerpo negro a {T}?"],
  ("It radiates {}.", "Radia {}."))
T(g, "T:-100..2000 degC", "3/2*k_B*T", lambda T: 1.5 * KB * T,
  ["Mean kinetic energy of a monatomic gas particle at {T}.", "Average translational energy per molecule at {T}?", "(3/2) k T at {T}?"],
  ["Energía cinética media de una partícula de gas monoatómico a {T}.", "¿Energía media de traslación por molécula a {T}?", "¿(3/2) k T a {T}?"],
  ("It is {}.", "Es {}."))

# === Functions and plain numbers =====================================================================================
g = "plain math"
T(g, "p:15..950:2$; r:5..70", "p*(1-r/100)", lambda p, r: p * (1 - r / 100),
  ["Something costs {p} and has {r}% off. What do I pay?", "Take {r}% away from {p}.", "Sale price: {p} less {r}%."],
  ["Algo cuesta {p} y tiene un {r} % de descuento. ¿Cuánto pago?", "Quita un {r} % a {p}.", "Precio rebajado: {p} menos el {r} %."],
  ("The result is {}.", "El resultado es {}."), inline=True)
T(g, "a:40..9000#; b:40..9000#", "(b-a)/a*100", lambda a, b: (b - a) / a * 100,
  ["Percentage change from {a} to {b}?", "It went from {a} to {b}. By what percent did it move?", "Visits last month: {a}. This month: {b}. Change in %?"],
  ["¿Cambio porcentual de {a} a {b}?", "Ha pasado de {a} a {b}. ¿Qué porcentaje ha variado?", "Visitas del mes pasado: {a}. De este mes: {b}. ¿Variación en %?"],
  ("The change is {} %.", "La variación es del {} %."), inline=True)
T(g, "a:11..999; b:11..999; c:11..99999; d:3..99", "(a*b-c)/d", lambda a, b, c, d: (a * b - c) / d,
  ["({a} * {b} - {c}) / {d}", "Multiply {a} by {b}, subtract {c} and divide by {d}.", "What do I get from ({a} x {b} - {c}) / {d}?"],
  ["({a} · {b} - {c}) / {d}", "Multiplica {a} por {b}, resta {c} y divide entre {d}.", "¿Qué sale de ({a} x {b} - {c}) / {d}?"],
  ("The result is {}.", "El resultado es {}."), inline=True)
T(g, "a:2..90:1; b:2..9; c:2..999", "a**b+sqrt(c)", lambda a, b, c: a**b + sqrt(c),
  ["{a}^{b} + sqrt({c}) = ?", "Raise {a} to the power {b} and add the square root of {c}.", "Sum of {a} to the {b} and root {c}."],
  ["{a}^{b} + sqrt({c}) = ?", "Eleva {a} a {b} y suma la raíz cuadrada de {c}.", "Suma de {a} elevado a {b} y la raíz de {c}."],
  ("The result is {}.", "El resultado es {}."), inline=True)
T(g, "a:5..90:1 cm; c:95..190:1 cm", "sqrt(c**2-a**2)", lambda a, c: sqrt(c * c - a * a),
  ["Right triangle with hypotenuse {c} and one leg {a}. The other leg?", "A {c} ladder stands {a} from the wall. How high does it reach?", "Pythagoras: c = {c}, a = {a}, b = ?"],
  ["Triángulo rectángulo con hipotenusa {c} y un cateto {a}. ¿El otro cateto?", "Una escalera de {c} está a {a} de la pared. ¿A qué altura llega?", "Pitágoras: c = {c}, a = {a}, ¿b?"],
  ("It measures {}.", "Mide {}."))
T(g, "r:1..90:1 cm", "pi*r**2", lambda r: pi * r * r,
  ["Area of a disc of radius {r}.", "How much surface does a circle with a {r} radius have?", "A pizza has a radius of {r}. Area?"],
  ["Área de un disco de radio {r}.", "¿Qué superficie tiene un círculo de {r} de radio?", "Una pizza tiene {r} de radio. ¿Área?"],
  ("The area is {}.", "El área es {}."))
T(g, "r:1..60:1 cm; h:2..90:1 cm", "pi*r**2*h/3", lambda r, h: pi * r * r * h / 3,
  ["Capacity of a cone, base radius {r}, height {h}.", "How much sand is in a conical heap {h} high and {r} in radius?", "Volume of a cone: r = {r}, h = {h}."],
  ["Capacidad de un cono de radio {r} y altura {h}.", "¿Cuánta arena hay en un montón cónico de {h} de alto y {r} de radio?", "Volumen de un cono: r = {r}, h = {h}."],
  ("The volume is {}.", "El volumen es {}."))
T(g, "a:3..87 deg", "sin(a)", lambda a: sin(a),
  ["Sine of {a}?", "sin of {a}, please.", "How much is the sine of an angle of {a}?"],
  ["¿Seno de {a}?", "El seno de {a}, por favor.", "¿Cuánto vale el seno de un ángulo de {a}?"],
  ("The sine is {}.", "El seno es {}."))
T(g, "h:2..60:1 m; a:10..75 deg", "h/tan(a)", lambda h, a: h / tan(a),
  ["The sun is {a} above the horizon. How long is the shadow of a {h} pole?", "Shadow of something {h} tall with the sun at {a} of elevation?", "From the top of a {h} tower I look down at {a} below the horizontal. How far from the base is the spot I see?"],
  ["El sol está a {a} sobre el horizonte. ¿Qué sombra da un poste de {h}?", "¿Sombra de algo de {h} de alto con el sol a {a} de elevación?", "Desde lo alto de una torre de {h} miro {a} por debajo de la horizontal. ¿A qué distancia de la base está lo que veo?"],
  ("The distance is {}.", "La distancia es {}."))
T(g, "a:2..99999:1", "log10(a)", lambda a: log10(a),
  ["log10({a})?", "Common logarithm of {a}.", "To what power do I raise 10 to get {a}?"],
  ["¿log10({a})?", "Logaritmo decimal de {a}.", "¿A qué potencia elevo 10 para obtener {a}?"],
  ("It is {}.", "Es {}."), inline=True)
T(g, "n:3..20", "gamma(n+1)", lambda n: float(math.factorial(round(n))),
  ["{n} factorial?", "In how many orders can I line up {n} different books?", "{n}! = ?"],
  ["¿Factorial de {n}?", "¿De cuántas maneras puedo ordenar {n} libros distintos?", "{n}! = ?"],
  ("It is {}.", "Son {}."), inline=True)
T(g, "n:6..20; k:2..5", "gamma(n+1)/(gamma(k+1)*gamma(n-k+1))", lambda n, k: float(math.comb(round(n), round(k))),
  ["Ways to choose {k} out of {n}?", "How many different groups of {k} can a class of {n} form?", "{n} choose {k}."],
  ["¿Maneras de elegir {k} entre {n}?", "¿Cuántos grupos distintos de {k} se pueden formar en una clase de {n}?", "Combinaciones de {n} tomados de {k} en {k}."],
  ("There are {}.", "Hay {}."), inline=True)
T(g, "x1:-40..40:1; y1:-40..40:1; x2:-40..40:1; y2:-40..40:1", "sqrt((x2-x1)**2+(y2-y1)**2)", lambda x1, y1, x2, y2: math.hypot(x2 - x1, y2 - y1),
  ["Distance between the points ({x1}; {y1}) and ({x2}; {y2}).", "How far is ({x2}; {y2}) from ({x1}; {y1})?", "Length of the segment from ({x1}; {y1}) to ({x2}; {y2})?"],
  ["Distancia entre los puntos ({x1}; {y1}) y ({x2}; {y2}).", "¿A qué distancia está ({x2}; {y2}) de ({x1}; {y1})?", "¿Longitud del segmento de ({x1}; {y1}) a ({x2}; {y2})?"],
  ("The distance is {}.", "La distancia es {}."))
T(g, "x:0.1..3:2", "0.5*(1+erf(x/sqrt(2)))", lambda x: 0.5 * (1 + erf(x / sqrt(2))),
  ["Probability that a standard normal variable is below {x}?", "Normal cumulative distribution at z = {x}.", "What share of a bell curve lies to the left of z = {x}?"],
  ["¿Probabilidad de que una normal estándar quede por debajo de {x}?", "Distribución normal acumulada en z = {x}.", "¿Qué parte de una campana de Gauss queda a la izquierda de z = {x}?"],
  ("The probability is {}.", "La probabilidad es {}."), inline=True)
T(g, "x:0.1..3:2", "tanh(x)", lambda x: tanh(x),
  ["Hyperbolic tangent of {x}.", "tanh({x})?", "What does tanh give at {x}?"],
  ["Tangente hiperbólica de {x}.", "¿tanh({x})?", "¿Qué da tanh en {x}?"],
  ("It is {}.", "Es {}."), inline=True)
T(g, "a:1..9; b:-30..-7; c:1..9", "(-b+sqrt(b**2-4*a*c))/(2*a)", lambda a, b, c: (-b + sqrt(b * b - 4 * a * c)) / (2 * a),
  ["Larger root of a x^2 + b x + c = 0 with a = {a}, b = {b}, c = {c}.", "Quadratic with coefficients {a}, {b} and {c}: give me the bigger solution.", "a = {a}, b = {b}, c = {c}. Highest zero of the parabola?"],
  ["Raíz mayor de a x² + b x + c = 0 con a = {a}, b = {b}, c = {c}.", "Ecuación de segundo grado con coeficientes {a}, {b} y {c}: dame la solución más grande.", "a = {a}, b = {b}, c = {c}. ¿Cero más alto de la parábola?"],
  ("The larger root is {}.", "La raíz mayor es {}."), skip=lambda a, b, c: b * b - 4 * a * c <= 0)
T(g, "q:3..40; p:2..90:2$; n:5..90", "p/q*n", lambda q, p, n: p / q * n,
  ["{q} units cost {p}. What do {n} cost?", "If {q} pieces are {p}, how much are {n} at the same rate?", "Rule of three: {q} is to {p} as {n} is to...?"],
  ["{q} unidades cuestan {p}. ¿Cuánto cuestan {n}?", "Si {q} piezas valen {p}, ¿cuánto valen {n} al mismo precio?", "Regla de tres: {q} es a {p} como {n} es a...?"],
  ("The result is {}.", "El resultado es {}."), inline=True)
T(g, "n:10..200", "s = s + (i+1)**2", lambda n: float(sum(k * k for k in range(1, round(n) + 1))),
  ["Add the squares of the whole numbers from 1 to {n}.", "1^2 + 2^2 + ... + {n}^2 = ?", "Sum of k^2 for k from 1 up to {n}."],
  ["Suma los cuadrados de los números enteros del 1 al {n}.", "1² + 2² + ... + {n}² = ?", "Suma de k² con k desde 1 hasta {n}."],
  ("The sum is {}.", "La suma es {}."), repeat="n", code_pre="s=0")

g = "bits and hex"
HEX = {"hex": True}
T(g, "a:0..4294967295; b:0..4294967295", "a ^ b", lambda a, b: a ^ b,
  ["{a} xor {b}?", "Bitwise exclusive or of {a} and {b}.", "XOR these two words: {a}, {b}."],
  ["¿{a} xor {b}?", "O exclusivo bit a bit de {a} y {b}.", "Haz el XOR de estas dos palabras: {a}, {b}."],
  ("The result is {}.", "El resultado es {}."), **HEX)
T(g, "a:0..4294967295; b:0..4294967295", "a & b", lambda a, b: a & b,
  ["{a} and {b}, bit by bit?", "Bitwise AND: {a} with {b}.", "Which bits do {a} and {b} share? Give the number."],
  ["¿{a} and {b}, bit a bit?", "AND bit a bit: {a} con {b}.", "¿Qué bits comparten {a} y {b}? Dame el número."],
  ("The result is {}.", "El resultado es {}."), **HEX)
T(g, "a:0..4294967295; n:1..31", "rotr32(a,n)", lambda a, n: ((a >> n) | (a << (32 - n))) & 0xFFFFFFFF,
  ["Rotate {a} right by {n} places (32-bit word).", "ROTR{n}({a}) as in SHA-256?", "A 32-bit register holds {a}. What does it hold after a right rotation of {n}?"],
  ["Gira {a} a la derecha {n} posiciones (palabra de 32 bits).", "¿ROTR{n}({a}), como en SHA-256?", "Un registro de 32 bits tiene {a}. ¿Qué tiene tras girar {n} a la derecha?"],
  ("The result is {}.", "El resultado es {}."), **HEX)
T(g, "a:0..4294967295; b:0..4294967295", "add_mod32(a,b)", lambda a, b: (a + b) % 2**32,
  ["{a} + {b} modulo 2^32?", "Sum of {a} and {b} with 32-bit overflow.", "uint32 addition: {a} plus {b}."],
  ["¿{a} + {b} módulo 2^32?", "Suma de {a} y {b} con desbordamiento de 32 bits.", "Suma uint32: {a} más {b}."],
  ("The result is {}.", "El resultado es {}."), **HEX)
T(g, "a:0..4294967295", "a", lambda a: a,
  ["{a} in decimal?", "Write the hexadecimal number {a} in base ten.", "What number is {a}?"],
  ["¿{a} en decimal?", "Escribe el número hexadecimal {a} en base diez.", "¿Qué número es {a}?"],
  ("It is {}.", "Es {}."), decimal=True, **HEX)

# === Growth and decay ================================================================================================
g = "growth and decay"
T(g, "N0:200..90000#; T:2..90:1 min; t:5..400 min", "N0*2**(-t/T)", lambda N0, T, t: N0 * 2 ** (-t / T),
  ["{N0} nuclei, half-life {T}. How many survive {t}?", "Start with {N0} atoms of something that halves every {T}. Number after {t}?", "Radioactive sample: N0 = {N0}, T1/2 = {T}, t = {t}. N?"],
  ["{N0} núcleos, semivida {T}. ¿Cuántos sobreviven a {t}?", "Parto de {N0} átomos de algo que se reduce a la mitad cada {T}. ¿Número tras {t}?", "Muestra radiactiva: N0 = {N0}, T1/2 = {T}, t = {t}. ¿N?"],
  ("There are {} left.", "Quedan {}."))
T(g, "A:300..9000 ; B:20..280 ; t:5..90 h", "t*log(2)/log(A/B)", lambda A, B, t: t * log(2) / log(A / B),
  ["A count rate falls from {A} to {B} in {t}. Half-life?", "Which half-life takes {A} down to {B} over {t}?", "Activity {A} at the start and {B} after {t}. T1/2?"],
  ["Un contador baja de {A} a {B} en {t}. ¿Semivida?", "¿Qué semivida lleva {A} a {B} en {t}?", "Actividad {A} al principio y {B} a las {t}. ¿T1/2?"],
  ("The half-life is {}.", "La semivida es {}."), near=False)
T(g, "P:500..90000#$; r:0.5..12:1; n:2..30", "P*(1+r/100)**n", lambda P, r, n: P * (1 + r / 100) ** n,
  ["{P} invested at {r}% a year, compounded yearly, for {n} years. Final amount?", "What does {P} become after {n} years if it grows {r}% each year?", "Compound interest: principal {P}, rate {r}% per year, {n} years."],
  ["{P} invertidos al {r} % anual, con interés compuesto anual, {n} años. ¿Cantidad final?", "¿En cuánto se convierten {P} tras {n} años si crecen un {r} % cada año?", "Interés compuesto: capital {P}, tipo {r} % anual, {n} años."],
  ("It becomes {}.", "Se convierte en {}."), inline=True)
T(g, "N0:50..9000#; T:10..90 min; t:2..12 h", "N0*2**(t/T)", lambda N0, T, t: N0 * 2 ** (t / T),
  ["{N0} yeast cells that double every {T}: how many after {t}?", "A culture starts at {N0} cells. Doubling time {T}. Population at {t}?", "Exponential growth: {N0} at first, times two each {T}. Total after {t}?"],
  ["{N0} levaduras que se duplican cada {T}: ¿cuántas hay tras {t}?", "Un cultivo empieza con {N0} células. Tiempo de duplicación {T}. ¿Población a las {t}?", "Crecimiento exponencial: {N0} al principio, el doble cada {T}. ¿Total tras {t}?"],
  ("There are {}.", "Hay {}."))
T(g, "r:0.5..15:1", "log(2)/log(1+r/100)", lambda r: log(2) / log(1 + r / 100),
  ["At {r}% a year, how many years until my money doubles?", "Years needed to double with yearly growth of {r}%.", "Something grows {r}% every year. When is it twice as big, in years?"],
  ["Al {r} % anual, ¿cuántos años tarda mi dinero en doblarse?", "Años para duplicarse con un crecimiento anual del {r} %.", "Algo crece un {r} % cada año. ¿En cuántos años es el doble?"],
  ("It takes {} years.", "Tarda {} años."), inline=True)
T(g, "A:5..900:1; k:0.01..0.6:3 1/h; t:1..24:1 h", "A*exp(-k*t)", lambda A, k, t: A * exp(-k * t),
  ["First-order decay: start {A}, rate constant {k}, time {t}. What remains?", "A drug clears with k = {k}. From {A} units, how many are left after {t}?", "A e^(-kt) with A = {A}, k = {k} and t = {t}."],
  ["Decaimiento de primer orden: inicio {A}, constante {k}, tiempo {t}. ¿Qué queda?", "Un fármaco se elimina con k = {k}. De {A} unidades, ¿cuántas quedan tras {t}?", "A e^(-kt) con A = {A}, k = {k} y t = {t}."],
  ("There is {} left.", "Queda {}."))
T(g, "V:900..60000#$; r:5..30; n:2..12", "V*(1-r/100)**n", lambda V, r, n: V * (1 - r / 100) ** n,
  ["A car worth {V} loses {r}% of its value every year. Value after {n} years?", "Depreciation: {V}, minus {r}% a year, {n} years.", "I bought it for {V}. If each year takes off {r}%, what is it worth in {n} years?"],
  ["Un coche de {V} pierde un {r} % de su valor cada año. ¿Valor a los {n} años?", "Depreciación: {V}, menos un {r} % anual, {n} años.", "Lo compré por {V}. Si cada año baja un {r} %, ¿cuánto vale en {n} años?"],
  ("It is worth {}.", "Vale {}."), inline=True)

T(g, "N:800..900000#; r:0.3..4:1; n:3..25", "N*(1+r/100)**n", lambda N, r, n: N * (1 + r / 100) ** n,
  ["A city of {N} people grows by {r}% every year. How many will live there in {n} years?", "Population {N}, yearly growth {r}%. Head count after {n} years?", "If {N} subscribers increase {r}% per year, how many are there {n} years from now?"],
  ["Una ciudad de {N} personas crece un {r} % cada año. ¿Cuántas vivirán allí en {n} años?", "Población {N}, crecimiento anual {r} %. ¿Cuánta gente hay a los {n} años?", "Si {N} suscriptores aumentan un {r} % al año, ¿cuántos hay de aquí a {n} años?"],
  ("There will be {}.", "Habrá {}."), inline=True)

# === Equations and integrals =========================================================================================
g = "equations and integrals"
root = lambda f, a, b: optimize.brentq(f, a, b, xtol=1e-14)  # noqa: E731
T(g, "a:1..9; b:5..90", "solve(x**3+a*x-b,x,2)", lambda a, b: root(lambda x: x**3 + a * x - b, 0, 10),
  ["Solve x^3 + {a}x = {b} for the real x.", "Real root of x^3 + {a}x - {b}?", "What x satisfies x cubed plus {a} times x equals {b}?"],
  ["Resuelve x³ + {a}x = {b} para x real.", "¿Raíz real de x³ + {a}x - {b}?", "¿Qué x cumple que x al cubo más {a} veces x es {b}?"],
  ("x is {}.", "x es {}."), inline=True)
T(g, "a:2..9; b:5..60", "solve(exp(x)+a*x-b,x,1)", lambda a, b: root(lambda x: exp(x) + a * x - b, -20, 5),
  ["Find x if e^x + {a}x = {b}.", "exp(x) + {a}*x equals {b}. What is x?", "Numerical solution of e^x = {b} - {a}x?"],
  ["Halla x si e^x + {a}x = {b}.", "exp(x) + {a}*x vale {b}. ¿Cuánto es x?", "¿Solución numérica de e^x = {b} - {a}x?"],
  ("x is {}.", "x es {}."), inline=True)
T(g, "e:0.05..0.7:2; M:0.3..2.8:2", "solve(E-e*sin(E)-M,E,M)", lambda e, M: root(lambda x: x - e * sin(x) - M, 0, 5),
  ["Orbit with eccentricity {e} and mean anomaly {M} rad: solve E - e sin(E) = M for E.", "Get E from E - {e}*sin(E) = {M}.", "A comet has e = {e}. When M = {M} rad, what is E?"],
  ["Órbita de excentricidad {e} y anomalía media {M} rad: despeja E en E - e sin(E) = M.", "Saca E de E - {e}*sin(E) = {M}.", "Un cometa tiene e = {e}. Cuando M = {M} rad, ¿cuánto es E?"],
  ("E is {}.", "E es {}."), inline=True)
T(g, "a:2..9; b:0.2..1.5:1", "solve(a*exp(-b*x)-x,x,1)", lambda a, b: root(lambda x: a * exp(-b * x) - x, 0, 10),
  ["At which x do y = x and y = {a}*exp(-{b}*x) cross?", "Intersection of the line y = x with {a}e^(-{b}x).", "x = {a}*exp(-{b}x). Solve it."],
  ["¿En qué x se cortan y = x e y = {a}*exp(-{b}*x)?", "Corte de la recta y = x con {a}e^(-{b}x).", "x = {a}*exp(-{b}x). Resuélvelo."],
  ("They cross at x = {}.", "Se cortan en x = {}."), inline=True)
T(g, "a:1..9; b:1..9; c:2..6", "integrate(a*x**2+b*x,x,0,c)", lambda a, b, c: a * c**3 / 3 + b * c * c / 2,
  ["Integral of {a}x^2 + {b}x from 0 to {c}.", "Definite integral, 0 to {c}, of ({a}x² + {b}x) dx?", "What area is under {a}x^2 + {b}x up to x = {c}, starting at 0?"],
  ["Integral de {a}x² + {b}x de 0 a {c}.", "¿Integral definida, de 0 a {c}, de ({a}x² + {b}x) dx?", "¿Qué área hay bajo {a}x² + {b}x hasta x = {c}, desde 0?"],
  ("The integral is {}.", "La integral vale {}."), inline=True)
T(g, "a:0.2..3:1; b:1..4", "integrate(exp(-a*x**2),x,0,b)", lambda a, b: integrate.quad(lambda x: exp(-a * x * x), 0, b, epsabs=1e-14)[0],
  ["Integrate exp(-{a}x^2) between 0 and {b}.", "Gaussian integral: e^(-{a}x²), limits 0 and {b}.", "Numerical value of the integral of exp(-{a}*x**2) for x in [0, {b}]."],
  ["Integra exp(-{a}x²) entre 0 y {b}.", "Integral gaussiana: e^(-{a}x²), límites 0 y {b}.", "Valor numérico de la integral de exp(-{a}*x**2) con x en [0, {b}]."],
  ("The integral is {}.", "La integral vale {}."), inline=True)
T(g, "a:1..6; b:1..3", "integrate(x*sin(a*x),x,0,b)", lambda a, b: integrate.quad(lambda x: x * sin(a * x), 0, b, epsabs=1e-14)[0],
  ["x times sin({a}x), integrated from 0 to {b}?", "Integral from 0 to {b} of x sin({a}x) dx.", "Compute the area of x*sin({a}*x) with x going from 0 to {b}."],
  ["¿x por sin({a}x), integrado de 0 a {b}?", "Integral de 0 a {b} de x sin({a}x) dx.", "Calcula el área de x*sin({a}*x) con x de 0 a {b}."],
  ("The integral is {}.", "La integral vale {}."), inline=True)
T(g, "n:0.2..5:1 mol; T:0..90 degC; V1:1..9:1 L; V2:10..60:1 L", "n*R_gas*T*log(V2/V1)", lambda n, T, V1, V2: n * R * T * log(V2 / V1),
  ["Work done by {n} of ideal gas that expands from {V1} to {V2} at a constant {T}, reversibly.", "Isothermal expansion: {n}, {T}, {V1} to {V2}. W?", "How much work can I get from {n} of gas growing from {V1} to {V2} at {T}? Reversible and isothermal."],
  ["Trabajo de {n} de gas ideal que se expande de {V1} a {V2} a {T} constantes, de forma reversible.", "Expansión isoterma: {n}, {T}, de {V1} a {V2}. ¿W?", "¿Cuánto trabajo puedo sacar de {n} de gas que pasa de {V1} a {V2} a {T}? Reversible e isotermo."],
  ("The work is {}.", "El trabajo es {}."))
T(g, "a:1..9; b:2..6", "integrate(a/(1+x**2),x,0,b)", lambda a, b: a * math.atan(b),
  ["Integrate {a}/(1+x^2) from zero to {b}.", "What's the integral of {a} over one plus x squared, x from 0 to {b}?", "Area below {a}/(1 + x**2), 0 <= x <= {b}."],
  ["Integra {a}/(1+x²) de cero a {b}.", "¿Cuál es la integral de {a} entre uno más x al cuadrado, con x de 0 a {b}?", "Área por debajo de {a}/(1 + x**2), 0 <= x <= {b}."],
  ("The integral is {}.", "La integral vale {}."), inline=True)

# === Lists of data ===================================================================================================
g = "summaries of data"
T(g, "x:4..95:1x6 g", "mean(x)", lambda x: np.mean(x),
  ["Average of {x}.", "I weighed the same part several times: {x}. Average weight?", "Mean of this set, please: {x}."],
  ["Promedio de {x}.", "He pesado la misma pieza varias veces: {x}. ¿Peso promedio?", "La media de este conjunto, por favor: {x}."],
  ("The mean is {}.", "La media es {}."))
T(g, "x:9..12:2x5 s", "stdev(x)", lambda x: np.std(x, ddof=1),
  ["Sample standard deviation of {x}.", "Lap times: {x}. Spread, as a sample standard deviation?", "s (n - 1) for the data {x}?"],
  ["Desviación típica muestral de {x}.", "Tiempos por vuelta: {x}. ¿Dispersión, como desviación típica muestral?", "¿s (n - 1) de los datos {x}?"],
  ("The sample standard deviation is {}.", "La desviación típica muestral es {}."))
T(g, "x:20..90x7", "median(x)", lambda x: np.median(x),
  ["Median of {x}?", "Put {x} in order and give me the one in the middle.", "Scores: {x}. What is the middle value?"],
  ["¿Mediana de {x}?", "Ordena {x} y dame el del medio.", "Puntuaciones: {x}. ¿Cuál es el valor central?"],
  ("The median is {}.", "La mediana es {}."))
T(g, "x:4..6:2x8 mm", "sem(x)", lambda x: stats.sem(x),
  ["Standard error of the mean for {x}.", "Thickness readings: {x}. How uncertain is their average, as a standard error?", "SEM of {x}?"],
  ["Error estándar de la media de {x}.", "Lecturas de grosor: {x}. ¿Qué incertidumbre tiene su promedio, como error estándar?", "¿SEM de {x}?"],
  ("The standard error is {}.", "El error estándar es {}."))
T(g, "x:3..60x6", "pstdev(x)", lambda x: np.std(x),
  ["Population standard deviation of {x}.", "These are all the values there are: {x}. Their standard deviation (divide by n)?", "Sigma, dividing by n, for {x}."],
  ["Desviación típica poblacional de {x}.", "Estos son todos los valores que hay: {x}. ¿Su desviación típica (dividiendo entre n)?", "Sigma, dividiendo entre n, de {x}."],
  ("The population standard deviation is {}.", "La desviación típica poblacional es {}."))
T(g, "x:2..90:2x6", "sum(x)", lambda x: np.sum(x),
  ["Total of {x}.", "Receipts: {x}. How much altogether?", "Add up {x}."],
  ["Total de {x}.", "Tiques: {x}. ¿Cuánto es en total?", "Suma {x}."],
  ("The total is {}.", "El total es {}."))
T(g, "x:2..90:1x6 cm", "max(x)-min(x)", lambda x: max(x) - min(x),
  ["Range (largest minus smallest) of {x}.", "How far apart are the extremes of {x}?", "Highest minus lowest in {x}?"],
  ["Rango (mayor menos menor) de {x}.", "¿Cuánto separa los extremos de {x}?", "¿El más alto menos el más bajo de {x}?"],
  ("The range is {}.", "El rango es {}."))
T(g, "x:5..15x4; p:1..20:2x4", "sum(x*p)", lambda x, p: float(np.dot(x, p)),
  ["Quantities {x} at unit prices {p}. Total bill?", "I buy {x} items at {p} each, in that order. What do I pay?", "Multiply {x} by {p} pair by pair and add everything."],
  ["Cantidades {x} a precios unitarios {p}. ¿Total de la factura?", "Compro {x} artículos a {p} cada uno, en ese orden. ¿Cuánto pago?", "Multiplica {x} por {p} par a par y súmalo todo."],
  ("The total is {}.", "El total es {}."))
T(g, "x:15..30:1x5 degC", "mean(x)", lambda x: np.mean(x),
  ["Average temperature of {x}.", "The thermometer read {x} during the day. Mean?", "Mean of the readings {x}, as an absolute temperature."],
  ["Temperatura promedio de {x}.", "El termómetro marcó {x} a lo largo del día. ¿Media?", "Media de las lecturas {x}, como temperatura absoluta."],
  ("The mean is {}.", "La media es {}."))
T(g, "x:4..9:2x5 V ±2", "mean(x)", lambda x: np.mean(x),
  ["Mean of {x} (that error applies to each value), with its uncertainty.", "Five readings, {x} each. Combined average and error?"],
  ["Media de {x} (ese error es de cada valor), con su incertidumbre.", "Cinco lecturas, con error en cada una: {x}. ¿Promedio y error combinados?"],
  ("The mean is {}.", "La media es {}."))

T(g, "x:55..98x6", "mean(x)", lambda x: np.mean(x),
  ["My pulse this week: {x} beats per minute. Average?", "Mean heart rate if I counted {x} bpm?"],
  ["Mi pulso de esta semana: {x} pulsaciones por minuto. ¿Promedio?", "¿Frecuencia cardíaca media si conté {x} ppm?"],
  ("The mean is {}.", "La media es {}."))
T(g, "x:20..400x6", "stdev(x)", lambda x: np.std(x, ddof=1),
  ["Daily visitors: {x} people. How much do they vary (sample standard deviation)?", "Tickets sold per show: {x}. Sample standard deviation?"],
  ["Visitantes por día: {x} personas. ¿Cuánto varían (desviación típica muestral)?", "Entradas vendidas en cada función: {x}. ¿Desviación típica muestral?"],
  ("The sample standard deviation is {}.", "La desviación típica muestral es {}."))

# Lists that depend on each other come from a function: (x, y) for a line, a curve or two groups.
g = "fits"
LINE = {"make": "line"}
T(g, "", "f=fit_line(x,y) => f_slope", lambda x, y: np.polyfit(x, y, 1)[0],
  ["Slope of the best straight line through x: {x}; y: {y}.", "Linear regression of y on x. x = {x}. y = {y}. Slope?", "How fast does y rise with x, by least squares? x is {x} and y is {y}."],
  ["Pendiente de la mejor recta por x: {x}; y: {y}.", "Regresión lineal de y sobre x. x = {x}. y = {y}. ¿Pendiente?", "¿A qué ritmo sube y con x, por mínimos cuadrados? x es {x} e y es {y}."],
  ("The slope is {}.", "La pendiente es {}."), **LINE)
T(g, "", "f=fit_line(x,y) => f_slope", lambda x, y: np.polyfit(x, y, 1)[0],
  ["In weeks {x} an app had {y} thousand downloads. Trend per week, with a straight line?", "Months {x}: {y} points. How many points a month does the regression line gain?"],
  ["En las semanas {x} una app tuvo {y} miles de descargas. ¿Tendencia por semana, con una recta?", "Meses {x}: {y} puntos. ¿Cuántos puntos al mes gana la recta de regresión?"],
  ("The trend is {}.", "La tendencia es {}."), **LINE)
T(g, "", "f=fit_line(x,y) => f_intercept", lambda x, y: np.polyfit(x, y, 1)[1],
  ["Fit y = a + b x to x = {x}, y = {y}. What is a?", "Where does the regression line of {y} on {x} cut the y axis?", "Intercept of the least-squares line for x: {x} and y: {y}."],
  ["Ajusta y = a + b x a x = {x}, y = {y}. ¿Cuánto es a?", "¿Dónde corta el eje y la recta de regresión de {y} sobre {x}?", "Ordenada en el origen de la recta de mínimos cuadrados con x: {x} e y: {y}."],
  ("The intercept is {}.", "La ordenada en el origen es {}."), **LINE)
T(g, "q:12..40", "f=fit_line(x,y) => f_intercept+f_slope*q", lambda x, y, q: np.polyval(np.polyfit(x, y, 1), q),
  ["Using a linear fit of x = {x} and y = {y}, estimate y at x = {q}.", "Data: x {x}; y {y}. Follow the trend line to x = {q}.", "Extrapolate with a regression line: x = {x}, y = {y}, new x = {q}."],
  ["Con un ajuste lineal de x = {x} e y = {y}, estima y en x = {q}.", "Datos: x {x}; y {y}. Sigue la recta de tendencia hasta x = {q}.", "Extrapola con la recta de regresión: x = {x}, y = {y}, nuevo x = {q}."],
  ("The line gives {}.", "La recta da {}."), **LINE)
T(g, "", "f=fit_line(x,y) => f_r", lambda x, y: stats.pearsonr(x, y)[0],
  ["Correlation coefficient between {x} and {y}.", "Pearson's r for x = {x} and y = {y}?", "How strongly are {x} and {y} related, as r?"],
  ["Coeficiente de correlación entre {x} y {y}.", "¿r de Pearson para x = {x} e y = {y}?", "¿Qué relación hay entre {x} y {y}, como r?"],
  ("r is {}.", "r es {}."), **LINE)
T(g, "", "f=fit_line(t,d) => f_slope", lambda t, d: np.polyfit(t, d, 1)[0],
  ["Positions {d} at times {t}. Velocity from a straight-line fit?", "A cart is at {d} when the clock shows {t}. Fit a line and give its speed.", "Times: {t}. Distances: {d}. What constant speed fits best?"],
  ["Posiciones {d} en los tiempos {t}. ¿Velocidad con un ajuste a una recta?", "Un carrito está en {d} cuando el reloj marca {t}. Ajusta una recta y da su velocidad.", "Tiempos: {t}. Distancias: {d}. ¿Qué velocidad constante encaja mejor?"],
  ("The speed is {}.", "La velocidad es {}."), make="motion")
T(g, "", "f=fit_line(t,d) => f_slope", None,
  ["Positions {d} (the error is for each point) at times {t}. Weighted fit: velocity and its uncertainty?", "Fit distance against time with the errors of each point: {t}; {d}. Slope?"],
  ["Posiciones {d} (el error es de cada punto) en los tiempos {t}. Ajuste ponderado: ¿velocidad y su incertidumbre?", "Ajusta la distancia frente al tiempo con el error de cada punto: {t}; {d}. ¿Pendiente?"],
  ("The speed is {}.", "La velocidad es {}."), make="motion_err")
T(g, "", "f=fit_poly(x,y,2) => f_c2", lambda x, y: np.polyfit(x, y, 2)[0],
  ["Quadratic fit to x = {x}, y = {y}. Leading coefficient?", "Fit y = c0 + c1 x + c2 x^2: x {x}, y {y}. c2?", "Which second-degree polynomial passes closest to x = {x}, y = {y}? Tell me the x² term."],
  ["Ajuste cuadrático de x = {x}, y = {y}. ¿Coeficiente principal?", "Ajusta y = c0 + c1 x + c2 x²: x {x}, y {y}. ¿c2?", "¿Qué polinomio de segundo grado se acerca más a x = {x}, y = {y}? Dime el término de x²."],
  ("The coefficient is {}.", "El coeficiente es {}."), make="parabola")
T(g, "", "f=fit_curve(y,A*exp(-k*x),A=max(y),k=1/max(x)) => f_k", "decay",
  ["Exponential decay A*exp(-k*x) through x = {x}, y = {y}. Best k?", "The signal {y} fades at x = {x}. Fit A e^(-k x) and give the rate k.", "Find k by fitting y = A exp(-k x) to x: {x} and y: {y}."],
  ["Decaimiento exponencial A*exp(-k*x) por x = {x}, y = {y}. ¿Mejor k?", "La señal {y} se apaga en x = {x}. Ajusta A e^(-k x) y da la constante k.", "Halla k ajustando y = A exp(-k x) a x: {x} e y: {y}."],
  ("k is {}.", "k es {}."), make="decay")
T(g, "", "f=fit_curve(y,Vm*x/(Km+x),Vm=max(y),Km=mean(x)) => f_Km", "michaelis",
  ["Michaelis-Menten fit, substrate {x}, rate {y}. Km?", "Enzyme data: concentrations {x}, speeds {y}. Fit Vmax*S/(Km+S) and report Km."],
  ["Ajuste de Michaelis-Menten, sustrato {x}, velocidad {y}. ¿Km?", "Datos de una enzima: concentraciones {x}, velocidades {y}. Ajusta Vmax*S/(Km+S) y da Km."],
  ("Km is {}.", "Km es {}."), make="michaelis")

g = "statistical tests"
P = {"field": "p", "say_p": True}
SAY_P = ("p = {}.", "p = {}.")
T(g, "", "t_test(a,b)", lambda a, b: stats.ttest_ind(a, b, equal_var=False).pvalue,
  ["Group 1: {a}. Group 2: {b}. Do their means differ? p-value, please.", "Two-sample t-test: {a} against {b}. p?", "Are {a} and {b} different on average, statistically speaking?"],
  ["Grupo 1: {a}. Grupo 2: {b}. ¿Son distintas sus medias? Valor p, por favor.", "Prueba t de dos muestras: {a} contra {b}. ¿p?", "¿Son distintos en promedio {a} y {b}, estadísticamente hablando?"],
  SAY_P, make="groups", **P)
T(g, "m:48..52", "t_test(a,m)", lambda a, m: stats.ttest_1samp(a, m).pvalue,
  ["Does the mean of {a} differ from {m}? t-test p-value.", "Target {m}, measured {a}. Is the machine off target? Give p.", "One-sample t-test of {a} with a reference of {m}."],
  ["¿La media de {a} es distinta de {m}? Valor p de la prueba t.", "Objetivo {m}, medido {a}. ¿Está descentrada la máquina? Da p.", "Prueba t de una muestra de {a} con referencia {m}."],
  SAY_P, make="one", **P)
T(g, "", "t_test_paired(a,b)", lambda a, b: stats.ttest_rel(a, b).pvalue,
  ["Same subjects, before {a}, after {b}. Paired t-test: p?", "Each patient was measured twice: {a} and then {b}. Did anything change? p-value.", "Paired comparison of {a} with {b}."],
  ["Mismos sujetos, antes {a}, después {b}. Prueba t para datos pareados: ¿p?", "Cada paciente se midió dos veces: {a} y luego {b}. ¿Cambió algo? Valor p.", "Comparación pareada de {a} con {b}."],
  SAY_P, make="pairs", **P)
T(g, "", "chi2_test(o,e)", lambda o, e: stats.chisquare(o, e).pvalue,
  ["Observed counts {o}, expected {e}. Chi-square test: p?", "Do the frequencies {o} match the theory, {e}? Goodness of fit, p-value.", "Chi-squared of {o} versus {e}."],
  ["Recuentos observados {o}, esperados {e}. Prueba chi-cuadrado: ¿p?", "¿Las frecuencias {o} encajan con la teoría, {e}? Bondad de ajuste, valor p.", "Chi-cuadrado de {o} frente a {e}."],
  SAY_P, make="counts", **P)
T(g, "", "anova(a,b,c)", lambda a, b, c: stats.f_oneway(a, b, c).pvalue,
  ["Three groups: {a} | {b} | {c}. One-way ANOVA, p-value?", "Compare the means of {a}, of {b} and of {c} all at once.", "ANOVA with samples {a} / {b} / {c}."],
  ["Tres grupos: {a} | {b} | {c}. ANOVA de un factor, ¿valor p?", "Compara a la vez las medias de {a}, de {b} y de {c}.", "ANOVA con las muestras {a} / {b} / {c}."],
  SAY_P, make="three", **P)

# === Yes or no =======================================================================================================
g = "yes or no"
T(g, "a:12..99; b:12..99; c:200..9000", "a*b > c", lambda a, b, c: a * b > c,
  ["Is {a} times {b} more than {c}?", "{a} * {b} > {c}?", "I need {c} chairs. Are {a} rows of {b} enough to have more than that?"],
  ["¿{a} por {b} es más que {c}?", "¿{a} * {b} > {c}?", "Necesito {c} sillas. ¿Con {a} filas de {b} tengo más que eso?"],
  ("Yes.|No.", "Sí.|No."), inline=True)
T(g, "a:12..999; b:12..999", "a*b == c", None,
  ["Someone wrote {a} * {b} = {c}. Is that right?", "Check this product: {a} x {b} = {c}.", "Does {a} times {b} make {c}?"],
  ["Alguien ha escrito {a} * {b} = {c}. ¿Está bien?", "Comprueba este producto: {a} x {b} = {c}.", "¿{a} por {b} da {c}?"],
  ("Yes.|No.", "Sí.|No."), inline=True, make="claim")
T(g, "a:20..130 km/h; b:5..36 m/s", "a > b", lambda a, b: a > b,
  ["Is {a} faster than {b}?", "One runs at {a}, the other at {b}. Does the first one win?", "{a} against {b}: is the first speed greater?"],
  ["¿{a} es más que {b}?", "Uno va a {a} y otro a {b}. ¿Gana el primero?", "{a} contra {b}: ¿es mayor la primera velocidad?"],
  ("Yes.|No.", "Sí.|No."))
T(g, "m:200..900 g; n:3..40; M:1..20:1 kg", "n*m < M", lambda m, n, M: n * m < M,
  ["A box takes less than {M}. Can I put {n} jars of {m} each in it?", "Do {n} bags of {m} stay below {M}?"],
  ["Una caja aguanta menos de {M}. ¿Puedo meter {n} botes de {m} cada uno?", "¿{n} bolsas de {m} se quedan por debajo de {M}?"],
  ("Yes.|No.", "Sí.|No."))

# === Refusals: the calculation is written as asked, and CGRM says why it can't be ====================================
g = "refusal"
UNITS, BOUND, DOMAIN = "ERR_DIMENSION_MISMATCH", "ERR_PHYSICAL_BOUND", "ERR_DOMAIN"
WHY_ADD = ("That can't be calculated: the two quantities have different kinds of units, so they can't be added or subtracted.",
           "Eso no se puede calcular: las dos magnitudes tienen unidades de tipos distintos, así que no se pueden sumar ni restar.")
for pair in ("a:2..90 kg; b:2..90 m", "a:2..90 s; b:2..90 J", "a:1..40 V; b:1..40 N", "a:5..90 m/s; b:5..90 m", "a:1..9 L; b:1..9 h"):
    T(g, pair, "a+b", None,
      ["{a} + {b}?", "Sum of {a} and {b}.", "Put {a} and {b} together. Total?", "If I add {b} to {a}, what do I have?"],
      ["¿{a} + {b}?", "Suma de {a} y {b}.", "Junta {a} y {b}. ¿Total?", "Si a {a} le sumo {b}, ¿qué tengo?"], WHY_ADD, refused=UNITS)
for pair in ("a:20..90 W; b:2..19 s", "a:20..90 Pa; b:2..19 kg", "a:20..90 A; b:2..19 mol"):
    T(g, pair, "a-b", None,
      ["{a} - {b}?", "Take {b} away from {a}.", "Difference between {a} and {b}?"],
      ["¿{a} - {b}?", "Quita {b} a {a}.", "¿Diferencia entre {a} y {b}?"], WHY_ADD, refused=UNITS)
T(g, "a:2..90 m; b:2..90 s", "a > b", None,
  ["Is {a} more than {b}?", "What's bigger, {a} or {b}?"], ["¿Es más {a} que {b}?", "¿Qué es mayor, {a} o {b}?"],
  ("They can't be compared: one is a length and the other is a time.", "No se pueden comparar: una es una longitud y la otra un tiempo."), refused=UNITS, near=False)
T(g, "n:0.5..9:1 mol; T:-400..-274 degC; V:1..50 L", "n*R_gas*T/V", None,
  ["A closed box of {V} at {T} has {n} of ideal gas inside. Pressure?", "A {V} flask holds {n} of gas at {T}. What does the gauge say (ideal gas)?"],
  ["Una caja cerrada de {V} a {T} tiene dentro {n} de gas ideal. ¿Presión?", "Un matraz de {V} contiene {n} de gas a {T}. ¿Qué marca el manómetro (gas ideal)?"],
  ("That temperature is below absolute zero (-273.15 °C), so there is no such gas and no result.", "Esa temperatura está por debajo del cero absoluto (-273,15 °C), así que no puede existir y no hay resultado."), refused=BOUND)
T(g, "T:-90..-1 K", "sigma_sb*T**4", None,
  ["How much does a black surface at {T} radiate per square metre?", "Black body flux at a temperature of {T}."],
  ["¿Cuánto radia por metro cuadrado una superficie negra a {T}?", "Flujo de cuerpo negro a una temperatura de {T}."],
  ("A temperature in kelvin can't be negative, so there is no result.", "Una temperatura en kelvin no puede ser negativa, así que no hay resultado."), refused=BOUND)
T(g, "d:2..90 km; t:0..0 s", "d/t", None,
  ["Speed of something that covers {d} in {t}.", "{d} in {t}: how fast is that?"], ["Velocidad de algo que recorre {d} en {t}.", "{d} en {t}: ¿qué velocidad es?"],
  ("The time is zero, and a division by zero has no result.", "El tiempo es cero, y una división entre cero no tiene resultado."), refused=DOMAIN, near=False)
T(g, "a:5..900:1", "a/0", None,
  ["{a} divided by 0?", "Split {a} among zero people. How much each?"], ["¿{a} entre 0?", "Reparte {a} entre cero personas. ¿A cuánto tocan?"],
  ("There is no result: nothing can be divided by zero.", "No hay resultado: no se puede dividir entre cero."), refused=DOMAIN, inline=True)
T(g, "a:-90..-1", "sqrt(a)", None,
  ["Square root of {a} (real numbers)?", "sqrt({a}) = ?", "Which real number squared gives {a}?"], ["¿Raíz cuadrada de {a} (en los reales)?", "sqrt({a}) = ?", "¿Qué número real al cuadrado da {a}?"],
  ("A negative number has no real square root.", "Un número negativo no tiene raíz cuadrada real."), refused=DOMAIN, inline=True)
T(g, "a:-90..0", "log10(a)", None,
  ["log10 of {a}?", "Base-ten logarithm of {a}, please."], ["¿log10 de {a}?", "Logaritmo en base diez de {a}, por favor."],
  ("The logarithm only exists for numbers greater than zero.", "El logaritmo solo existe para números mayores que cero."), refused=DOMAIN, inline=True)
T(g, "a:1.1..9:1", "acos(a)", None,
  ["Which angle has a cosine of {a}?", "arccos({a})?"], ["¿Qué ángulo tiene un coseno de {a}?", "¿arccos({a})?"],
  ("No angle has it: a cosine is always between -1 and 1.", "Ninguno: un coseno siempre está entre -1 y 1."), refused=DOMAIN, inline=True)
T(g, "x:2..90 s", "log(x)", None,
  ["ln of {x}?", "Natural logarithm of a duration of {x}."], ["¿ln de {x}?", "Logaritmo natural de una duración de {x}."],
  ("A logarithm needs a number without a unit. Divide first by a reference time.", "Un logaritmo necesita un número sin unidad. Divide antes entre un tiempo de referencia."), refused=UNITS)
T(g, "m:1..90 g", "m/molar_mass(X)", None,
  ["Moles in {m} of {X}?", "Amount of substance in {m} of {X}."], ["¿Moles en {m} de {X}?", "Cantidad de sustancia en {m} de {X}."],
  ("There is no such formula: it has a symbol that isn't an element.", "Esa fórmula no existe: tiene un símbolo que no es de ningún elemento."), refused=DOMAIN, formulas={"Xy2O": 0, "JqCl2": 0, "NaQz": 0, "Wx3N": 0, "Qe2O3": 0, "KJz4": 0})
T(g, "b:1..9", "integrate(1/x**2,x,0,b)", None,
  ["Integral of 1/x^2 from 0 to {b}?", "Area under 1/x² between zero and {b}."], ["¿Integral de 1/x² de 0 a {b}?", "Área bajo 1/x² entre cero y {b}."],
  ("The integral diverges at x = 0, so it has no finite value.", "La integral diverge en x = 0, así que no tiene un valor finito."), refused=DOMAIN, inline=True)
T(g, "a:1..90", "solve(x**2+a,x,1)", None,
  ["Real solution of x^2 + {a} = 0?", "For which real x is x² equal to -{a}?"], ["¿Solución real de x² + {a} = 0?", "¿Para qué x real vale x² igual a -{a}?"],
  ("There is no real solution: a square is never negative.", "No hay solución real: un cuadrado nunca es negativo."), refused=DOMAIN, inline=True)
T(g, "x:1..30x5; y:1..30x4", "f=fit_line(x,y)", None,
  ["Regression line for x = {x} and y = {y}?", "Fit a line: x {x}; y {y}."], ["¿Recta de regresión para x = {x} e y = {y}?", "Ajusta una recta: x {x}; y {y}."],
  ("The lists have different lengths, so some points lack a value. Check the data.", "Las listas tienen longitudes distintas, así que a algún punto le falta un valor. Revisa los datos."), refused=DOMAIN)
T(g, "a:5..30x4 kg; b:5..30x4 s", "t_test(a,b)", None,
  ["t-test between {a} and {b}?", "Do {a} and {b} have the same mean?"], ["¿Prueba t entre {a} y {b}?", "¿Tienen la misma media {a} y {b}?"],
  ("Those lists can't be compared: one has masses and the other has times.", "Esas listas no se pueden comparar: una tiene masas y la otra tiempos."), refused=UNITS, near=False)

# === Plots of data, with the figure command of cgrm-figure ===========================================================
g = "plot"
T(g, "", 'f=fit_line(t,d) =>fig title("Distance and time"); plot(t,d,f)', "plot",
  ["Plot distance {d} against time {t} and add the best line.", "Graph with a trend line: time {t}, distance {d}."],
  ["Representa la distancia {d} frente al tiempo {t} y añade la mejor recta.", "Gráfica con recta de tendencia: tiempo {t}, distancia {d}."], ("", ""), make="motion", title=("Distance and time", "Distancia y tiempo"))
T(g, "", 'f=fit_line(x,y) =>fig title("Data and line"); plot(x,y,f); residuals(f); show(f_slope,f_intercept)', "plot",
  ["Draw x = {x}, y = {y} with a linear fit, its residuals, the slope and the intercept.", "I want to see a regression of y ({y}) on x ({x}), residuals included, with slope and intercept written down."],
  ["Dibuja x = {x}, y = {y} con un ajuste lineal, sus residuos, la pendiente y la ordenada en el origen.", "Quiero ver la regresión de y ({y}) sobre x ({x}), con los residuos, la pendiente y la ordenada escritas."], ("", ""), make="line", title=("Data and line", "Datos y recta"))
T(g, "", '=>fig title("Measured points"); plot(x,y)', "plot",
  ["Scatter plot of x = {x} and y = {y}.", "Only the dots, no line: x {x}; y {y}.", "Show me y = {y} versus x = {x} on a chart."],
  ["Diagrama de dispersión de x = {x} e y = {y}.", "Solo los puntos, sin recta: x {x}; y {y}.", "Enséñame y = {y} frente a x = {x} en un gráfico."], ("", ""), make="line", title=("Measured points", "Puntos medidos"))
T(g, "", 'f=fit_curve(y,A*exp(-k*x),A=max(y),k=1/max(x)) =>fig title("Decay"); plot(x,y,f); show(f_A,f_k)', "plot",
  ["Fit A*exp(-k*x) to x = {x}, y = {y}, and draw points and curve with A and k.", "Chart of a decaying signal, x {x}, y {y}, with its exponential fit and both parameters."],
  ["Ajusta A*exp(-k*x) a x = {x}, y = {y}, y dibuja los puntos y la curva con A y k.", "Gráfico de una señal que decae, x {x}, y {y}, con su ajuste exponencial y los dos parámetros."], ("", ""), make="decay", title=("Decay", "Decaimiento"))
T(g, "A:1..20 V; T:2..90 ms", '=>fig title("A sine wave"); curve(A*sin(2*pi*t/T),t,0,2*T)', "plot",
  ["Sketch two periods of a sine wave with amplitude {A} and period {T}.", "Draw A*sin(2*pi*t/T) for A = {A} and T = {T}, from 0 to 2T."],
  ["Traza dos períodos de una onda senoidal de amplitud {A} y período {T}.", "Dibuja A*sin(2*pi*t/T) con A = {A} y T = {T}, de 0 a 2T."], ("", ""), title=("A sine wave", "Una onda senoidal"))
T(g, "R:1..90 kohm; C:1..90 uF", 'tau=R*C =>fig title("Charge of a capacitor"); curve(1-exp(-t/tau),t,0,5*tau,V/V_0); mark(tau); show(tau)', "plot",
  ["Show how a capacitor of {C} charges through {R}, over five time constants, and mark tau.", "Charging curve for R = {R} and C = {C} with the time constant on it."],
  ["Enseña cómo se carga un condensador de {C} a través de {R}, en cinco constantes de tiempo, y marca tau.", "Curva de carga para R = {R} y C = {C} con la constante de tiempo señalada."], ("", ""), title=("Charge of a capacitor", "Carga de un condensador"))
T(g, "a:1..9; b:-9..9; c:2..9", '=>fig title("A parabola"); curve(a*x**2+b*x,x,-c,c)', "plot",
  ["Graph y = {a}x^2 + ({b})x between -{c} and {c}.", "Draw the parabola {a}*x**2 + ({b})*x for x from -{c} to {c}."],
  ["Representa y = {a}x² + ({b})x entre -{c} y {c}.", "Dibuja la parábola {a}*x**2 + ({b})*x con x de -{c} a {c}."], ("", ""), title=("A parabola", "Una parábola"), inline=True)

# === Rough measurements, where the formula bends within the error =====================================================
g = "uncertainty"
T(g, "d:3..60:1 cm ±18", "pi*d**3/6", lambda d: pi * d**3 / 6,
  ["I can only estimate the width of a balloon: {d}. What volume could it have, with its uncertainty?", "A rough guess puts a boulder's diameter at {d}. If it is a sphere, how large is it, error included?", "Sphere with a badly known diameter, {d}: volume and uncertainty."],
  ["Solo puedo estimar el ancho de un globo: {d}. ¿Qué volumen puede tener, con su incertidumbre?", "A ojo, una roca tiene {d} de diámetro. Si es una esfera, ¿qué tamaño tiene, con su error?", "Esfera de diámetro mal conocido, {d}: volumen e incertidumbre."],
  ("The volume is {}.", "El volumen es {}."))
T(g, "k:0.05..0.9:2 1/h ±15; t:2..9:1 h ±10", "exp(-k*t)", lambda k, t: exp(-k * t),
  ["What fraction of a drug is left after {t} if the elimination constant is {k}? Give the uncertainty.", "exp(-k t) with a poorly known k = {k} and t = {t}: result and error."],
  ["¿Qué fracción de un fármaco queda tras {t} si la constante de eliminación es {k}? Da la incertidumbre.", "exp(-k t) con una k poco conocida, {k}, y t = {t}: resultado y error."],
  ("The fraction that is left is {}.", "La fracción que queda es {}."))
T(g, "D:20..400 m; t:4..30:1 s ±17", "D/t", lambda D, t: D / t,
  ["Someone covered {D} in {t}, timed by counting out loud. Speed, with its uncertainty?", "Distance {D}, time {t} (a rough count). How fast was it, and how sure can I be?"],
  ["Alguien recorrió {D} en {t}, contando los segundos en voz alta. ¿Velocidad con su incertidumbre?", "Distancia {D}, tiempo {t} (contado a ojo). ¿Qué velocidad era y con cuánta seguridad?"],
  ("The speed is {}.", "La velocidad es {}."))
