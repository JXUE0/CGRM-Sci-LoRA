"""The questions of the version 3 test, written by hand, with the answer worked out here without CGRM.

    python v3/make_test.py --cgrm-repo ../CGRM

Each entry has the question, one right way to write it as commands (short notation, see common.py) and the answer from
Python or SciPy, in SI units. make_test.py runs the commands in CGRM and stops if the two answers differ.
"""
from __future__ import annotations

import math
from math import asin, atan2, cos, degrees, erf, exp, gamma, log, log10, pi, radians, sin, sqrt, tan
from typing import Any

import numpy as np
from scipy import constants as si, integrate, optimize, stats

from common import rss

G0, R, C0, H, KB, NA, QE = si.g, si.R, si.c, si.h, si.k, si.N_A, si.e
KC = 1 / (4 * pi * si.epsilon_0)
KMH = 1 / 3.6

ENTRIES: list[dict[str, Any]] = []


def calc(group: str, lang: str, question: str, short: str, value: Any, unit: str = "1", **more: Any) -> None:
    """A number. `value` is a number, or (number, uncertainty) when the question gives uncertainties."""
    value, err = value if isinstance(value, tuple) else (value, None)
    answer = {"value": float(value), "unit": unit} | ({"err": float(err)} if err is not None else {}) | more
    ENTRIES.append({"group": group, "lang": lang, "question": question, "short": short, "answer": answer})


def yes_no(lang: str, question: str, short: str, value: bool) -> None:
    ENTRIES.append({"group": "yes or no", "lang": lang, "question": question, "short": short, "answer": {"bool": value}})


def refused(lang: str, question: str, short: str, *codes: str) -> None:
    ENTRIES.append({"group": "refusal", "lang": lang, "question": question, "short": short, "answer": {"refused": list(codes)}})


def no_calculation(lang: str, question: str) -> None:
    ENTRIES.append({"group": "no calculation", "lang": lang, "question": question, "short": "", "answer": {"none": True}})


def plot(lang: str, question: str, short: str, **answer: Any) -> None:
    ENTRIES.append({"group": "plot", "lang": lang, "question": question, "short": short, "answer": {"plot": answer}})


# --- Motion, forces and energy ---------------------------------------------------------------------------------------
g = "motion and energy"
calc(g, "en", "My e-bike and I weigh 104 kg together and we're doing 32 km/h. How much kinetic energy is that?",
     "m=104 kg; v=32 km/h => m*v**2/2", 104 * (32 * KMH) ** 2 / 2, "J")
calc(g, "en", "A lift hauls 850 kg up 42 m in 35 s. Average power needed, with g = 9.81 m/s^2?",
     "m=850 kg; h=42 m; t=35 s; g=9.81 m/s^2 => m*g*h/t", 850 * 9.81 * 42 / 35, "W")
calc(g, "en", "How far does a train travel while it brakes from 90 km/h to a stop at a steady 0.8 m/s^2?",
     "v=90 km/h; a=0.8 m/s^2 => v**2/(2*a)", 25**2 / 1.6, "m")
calc(g, "en", "I drop a coin down a well and it splashes 2.3 s later. Ignoring air and the travel time of the sound, how deep is the well? Use standard gravity.",
     "t=2.3 s => g_0*t**2/2", G0 * 2.3**2 / 2, "m")
calc(g, "en", "Orbital speed needed 400 km above the ground? Take the Earth's mass as 5.972e24 kg and its radius as 6371 km.",
     "M=5.972e24 kg; R=6371 km; h=400 km => sqrt(G_grav*M/(R+h))", sqrt(si.G * 5.972e24 / 6.771e6), "m/s")
calc(g, "en", "A centrifuge turns 6000 times per minute and the sample sits 8.5 cm from the axis. What centripetal acceleration does it feel?",
     "n=6000 1/min; r=8.5 cm => (2*pi*n)**2*r", (2 * pi * 100) ** 2 * 0.085, "m/s^2")
calc(g, "en", "Two trolleys stick together after they hit: 1.2 kg at 3 m/s runs into 0.8 kg at rest. Find their common speed.",
     "m1=1.2 kg; m2=0.8 kg; v=3 m/s => m1*v/(m1+m2)", 1.8, "m/s")
calc(g, "en", "What force stretches a 250 N/m spring by 36 mm?", "k=250 N/m; x=36 mm => k*x", 9, "N")
calc(g, "en", "Escape velocity from the Moon (7.342e22 kg, radius 1737.4 km)?",
     "M=7.342e22 kg; r=1737.4 km => sqrt(2*G_grav*M/r)", sqrt(2 * si.G * 7.342e22 / 1737400), "m/s")
calc(g, "en", "A crate slides down a frictionless ramp tilted 25 degrees. What's its acceleration under standard gravity?",
     "a=25 deg => g_0*sin(a)", G0 * sin(radians(25)), "m/s^2")
calc(g, "es", "Voy a 110 km/h y tardo 0,9 s en reaccionar antes de frenar. ¿Cuántos metros recorro en ese tiempo?",
     "v=110 km/h; t=0.9 s => v*t", 110 * KMH * 0.9, "m")
calc(g, "es", "¿Qué trabajo hago al subir una mochila de 14 kg por unas escaleras de 18 m de desnivel? Toma g = 9,8 m/s².",
     "m=14 kg; g=9.8 m/s^2; h=18 m => m*g*h", 14 * 9.8 * 18, "J")
calc(g, "es", "Un ciclista acelera de 18 km/h a 45 km/h en 6 segundos. ¿Cuál es su aceleración media?",
     "v1=18 km/h; v2=45 km/h; t=6 s => (v2-v1)/t", 27 * KMH / 6, "m/s^2")
calc(g, "es", "Lanzo una pelota a 22 m/s con un ángulo de 38 grados sobre un campo llano. Sin aire y con la gravedad estándar, ¿a qué distancia cae?",
     "v=22 m/s; a=38 deg => v**2*sin(2*a)/g_0", 22**2 * sin(radians(76)) / G0, "m")
calc(g, "es", "Calcula el par que hace una fuerza de 60 N aplicada perpendicularmente al final de una llave de 24 cm.",
     "F=60 N; d=24 cm => F*d", 14.4, "J")
calc(g, "es", "Una grúa consume 3,5 kW durante 40 minutos. ¿Cuánta energía ha gastado?",
     "P=3.5 kW; t=40 min => P*t", 3500 * 2400, "J")

# --- Uncertainty -----------------------------------------------------------------------------------------------------
g = "uncertainty"
calc(g, "en", "A wire is 2.35 ± 0.01 m long and stretches 1.8 ± 0.05 mm under load. Strain, with its uncertainty?",
     "L=2.35±0.01 m; d=1.8±0.05 mm => d/L", rss(lambda a, b: b / a, (2.35, 0.01), (1.8e-3, 5e-5)))
calc(g, "en", "I measured 12.4 +/- 0.2 V across a resistor and 0.86 +/- 0.01 A through it. What power is it burning, and how sure can I be?",
     "V=12.4±0.2 V; I=0.86±0.01 A => V*I", rss(lambda a, b: a * b, (12.4, 0.2), (0.86, 0.01)), "W")
calc(g, "en", "Focal length of a thin lens if the object is at 30.0 ± 0.3 cm and the image forms at 45 ± 0.5 cm on the other side? Give the error too.",
     "u=30±0.3 cm; v=45±0.5 cm => 1/(1/u+1/v)", rss(lambda a, b: 1 / (1 / a + 1 / b), (0.30, 0.003), (0.45, 0.005)), "m")
calc(g, "en", "Radius of a steel ball: 9.52 +/- 0.03 mm. Volume and its uncertainty, please.",
     "r=9.52±0.03 mm => 4/3*pi*r**3", rss(lambda r: 4 / 3 * pi * r**3, (9.52e-3, 3e-5)), "m^3")
calc(g, "en", "x = 4.2 ± 0.1 and y = 1.9 ± 0.2. Propagate the errors through z = x**2 - 3*x*y.",
     "x=4.2±0.1; y=1.9±0.2 => x**2 - 3*x*y", rss(lambda x, y: x * x - 3 * x * y, (4.2, 0.1), (1.9, 0.2)))
calc(g, "en", "The background is 118 ± 11 counts and the source plus background is 947 ± 31 counts. Net counts with error?",
     "b=118±11; s=947±31 => s-b", rss(lambda b, s: s - b, (118, 11), (947, 31)))
calc(g, "es", "El lado de una placa cuadrada mide 31,7 ± 0,2 cm. ¿Qué área tiene y con qué incertidumbre?",
     "a=31.7±0.2 cm => a**2", rss(lambda a: a * a, (0.317, 0.002)), "m^2")
calc(g, "es", "Un coche recorre 402 ± 1 m en 13,9 ± 0,1 s. Dame la velocidad media con su error.",
     "d=402±1 m; t=13.9±0.1 s => d/t", rss(lambda d, t: d / t, (402, 1), (13.9, 0.1)), "m/s")
calc(g, "es", "He medido un ángulo de 32,0 ± 0,5 grados. ¿Cuánto vale su tangente, con la incertidumbre?",
     "a=32±0.5 deg => tan(a)", rss(tan, (radians(32), radians(0.5))))
calc(g, "es", "Peso una muestra: 25,31 ± 0,02 g con el recipiente y 14,87 ± 0,02 g el recipiente vacío. ¿Masa de la muestra y su error?",
     "a=25.31±0.02 g; b=14.87±0.02 g => a-b", rss(lambda a, b: a - b, (25.31e-3, 2e-5), (14.87e-3, 2e-5)), "kg")
calc(g, "es", "La presión es 101,3 ± 0,4 kPa, el volumen 2,50 ± 0,02 L y la temperatura 295 ± 1 K. ¿Cuántos moles de gas ideal hay? Incluye la incertidumbre.",
     "P=101.3±0.4 kPa; V=2.5±0.02 L; T=295±1 K => P*V/(R_gas*T)",
     rss(lambda p, v, t: p * v / (R * t), (101300, 400), (2.5e-3, 2e-5), (295, 1)), "mol")

# --- Chemistry -------------------------------------------------------------------------------------------------------
g = "chemistry"
M = {"NaCl": 22.98976928 + 35.45, "C6H12O6": 6 * 12.011 + 12 * 1.008 + 6 * 15.999, "KMnO4": 39.0983 + 54.938044 + 4 * 15.999,
     "CaCO3": 40.078 + 12.011 + 3 * 15.999, "NaHCO3": 22.98976928 + 1.008 + 12.011 + 3 * 15.999, "H2SO4": 2 * 1.008 + 32.06 + 4 * 15.999,
     "C8H10N4O2": 8 * 12.011 + 10 * 1.008 + 4 * 14.007 + 2 * 15.999, "Al2(SO4)3": 2 * 26.9815385 + 3 * (32.06 + 4 * 15.999),
     "C2H5OH": 2 * 12.011 + 6 * 1.008 + 15.999, "O2": 2 * 15.999, "CO2": 12.011 + 2 * 15.999, "Fe2O3": 2 * 55.845 + 3 * 15.999}
calc(g, "en", "How many grams of table salt (NaCl) do I weigh out for 750 mL of a 0.15 mol/L solution?",
     "V=750 mL; c=0.15 mol/L => c*V*molar_mass(NaCl)", 0.15 * 0.75 * M["NaCl"] / 1000, "kg")
calc(g, "en", "pH of a solution with [H+] = 3.2e-5 mol/L?", "h=3.2e-5 => -log10(h)", -log10(3.2e-5))
calc(g, "en", "A mug of coffee holds 95 mg of caffeine, C8H10N4O2. How many molecules is that?",
     "m=95 mg => m/molar_mass(C8H10N4O2)*N_A", 0.095 / M["C8H10N4O2"] * NA)
calc(g, "en", "I dilute 25 mL of 6 M HCl to 400 mL. What's the final concentration? (M means mol/L.)",
     "c=6 mol/L; V1=25 mL; V2=400 mL => c*V1/V2", 6000 * 25 / 400, "mol/m^3")
calc(g, "en", "What fraction of the mass of Fe2O3 is iron?", "=> 2*molar_mass(Fe)/molar_mass(Fe2O3)", 2 * 55.845 / M["Fe2O3"])
calc(g, "en", "Use the Henderson-Hasselbalch equation: pKa 4.76, 0.20 mol/L acetate, 0.12 mol/L acetic acid. pH?",
     "pKa=4.76; A=0.2 mol/L; HA=0.12 mol/L => pKa + log10(A/HA)", 4.76 + log10(0.2 / 0.12))
calc(g, "es", "¿Cuántos moles hay en 50 g de bicarbonato (NaHCO3)?", "m=50 g => m/molar_mass(NaHCO3)", 50 / M["NaHCO3"], "mol")
calc(g, "es", "Al quemar 1 mol de glucosa se forman 6 mol de CO2. ¿Qué masa de CO2 sale de 200 g de C6H12O6?",
     "m=200 g => 6*m/molar_mass(C6H12O6)*molar_mass(CO2)", 0.2 / M["C6H12O6"] * 6 * M["CO2"], "kg")
calc(g, "es", "Dime la masa molar del sulfato de aluminio, Al2(SO4)3.", '=> molar_mass("Al2(SO4)3")', M["Al2(SO4)3"] / 1000, "kg/mol")
calc(g, "es", "Tengo 3 L de una disolución con 12,6 g de KMnO4. ¿Cuál es su concentración molar?",
     "V=3 L; m=12.6 g => m/molar_mass(KMnO4)/V", 12.6 / M["KMnO4"] / 3e-3, "mol/m^3")
calc(g, "es", "Con la ecuación de Arrhenius, calcula k a 310 K si A = 2,5e11 1/s y la energía de activación es 72 kJ/mol.",
     "A=2.5e11 1/s; Ea=72 kJ/mol; T=310 K => A*exp(-Ea/(R_gas*T))", 2.5e11 * exp(-72000 / (R * 310)), "Hz")
calc(g, "es", "Un vino tiene 95 g de etanol (C2H5OH) por litro. ¿Cuántos mol/L son?",
     "g=95 g/L => g/molar_mass(C2H5OH)", 95 / M["C2H5OH"] * 1000, "mol/m^3")

# --- Electricity and magnetism ---------------------------------------------------------------------------------------
g = "electricity"
calc(g, "en", "Three resistors in parallel: 220 ohm, 330 ohm and 470 ohm. Equivalent resistance?",
     "R1=220 ohm; R2=330 ohm; R3=470 ohm => 1/(1/R1+1/R2+1/R3)", 1 / (1 / 220 + 1 / 330 + 1 / 470), "ohm")
calc(g, "en", "My kettle is rated 2200 W at 230 V. What current does it draw?", "P=2200 W; V=230 V => P/V", 2200 / 230, "A")
calc(g, "en", "How much energy is stored in a 470 uF capacitor charged to 35 V?", "C=470 uF; V=35 V => C*V**2/2", 470e-6 * 35**2 / 2, "J")
calc(g, "en", "Resonant frequency of an LC circuit with 2.2 mH and 47 nF?", "L=2.2 mH; C=47 nF => 1/(2*pi*sqrt(L*C))",
     1 / (2 * pi * sqrt(2.2e-3 * 47e-9)), "Hz")
calc(g, "en", "Two point charges, 3 uC and 5 uC, sit 20 cm apart in vacuum. With what force do they repel?",
     "q1=3 uC; q2=5 uC; r=20 cm => q1*q2/(4*pi*eps_0*r**2)", KC * 15e-12 / 0.04, "N")
calc(g, "en", "Magnetic field 4 cm away from a long straight wire carrying 12 A?", "I=12 A; r=4 cm => mu_0*I/(2*pi*r)",
     si.mu_0 * 12 / (2 * pi * 0.04), "T")
calc(g, "es", "Un cable de cobre de 25 m y 1,5 mm² de sección tiene una resistividad de 1,72e-8 ohm·m. ¿Cuál es su resistencia?",
     "L=25 m; S=1.5 mm^2; rho=1.72e-8 ohm*m => rho*L/S", 1.72e-8 * 25 / 1.5e-6, "ohm")
calc(g, "es", "¿Cuántos electrones por segundo pasan por un hilo que lleva 2 mA?", "I=2 mA => I/e_charge", 2e-3 / QE, "Hz")
calc(g, "es", "Mi radiador de 1500 W está encendido 5 horas al día durante 30 días. Si el kW·h cuesta 0,18 euros, ¿cuántos euros pago?",
     "P=1500 W; t=5 h; n=30; u=1 kW*h; c=0.18 => P*t*n/u*c", 1.5 * 150 * 0.18)
calc(g, "es", "Un condensador de 10 uF se carga a través de 68 kohm con una pila de 9 V. ¿Qué tensión tiene al cabo de 0,5 s?",
     "C=10 uF; R=68 kohm; V=9 V; t=0.5 s => V*(1-exp(-t/(R*C)))", 9 * (1 - exp(-0.5 / 0.68)), "V")

# --- Waves, light and quanta -----------------------------------------------------------------------------------------
g = "waves and quanta"
calc(g, "en", "A station broadcasts at 98.7 MHz. How long is one wave?", "f=98.7 MHz => c_0/f", C0 / 98.7e6, "m")
calc(g, "en", "Light goes from air (n = 1.00) into water (n = 1.33) at 40 degrees from the normal. Angle of refraction in radians?",
     "n1=1; n2=1.33; a=40 deg => asin(n1*sin(a)/n2)", asin(sin(radians(40)) / 1.33), "rad")
calc(g, "en", "At what wavelength does a star at 9940 K shine brightest? Wien's constant is 2.897771955e-3 m*K.",
     "b=2.897771955e-3 m*K; T=9940 K => b/T", 2.897771955e-3 / 9940, "m")
calc(g, "en", "De Broglie wavelength of an electron moving at 2.4e6 m/s (not relativistic)?", "v=2.4e6 m/s => h_planck/(m_e*v)",
     H / (si.m_e * 2.4e6), "m")
calc(g, "en", "A concert reaches 0.02 W/m^2. How many decibels is that, relative to 1e-12 W/m^2?",
     "I=0.02 W/m^2; I0=1e-12 W/m^2 => 10*log10(I/I0)", 10 * log10(2e10))
calc(g, "en", "Zinc has a work function of 4.3 eV. What is the maximum kinetic energy of electrons freed by 210 nm ultraviolet?",
     "W=4.3 eV; l=210 nm => h_planck*c_0/l - W", H * C0 / 210e-9 - 4.3 * QE, "J")
calc(g, "es", "Una cuerda de guitarra de 65 cm vibra a 196 Hz en su modo fundamental. ¿A qué velocidad viajan las ondas por ella?",
     "L=65 cm; f=196 Hz => 2*L*f", 2 * 0.65 * 196, "m/s")
calc(g, "es", "Un láser verde de 532 nm da en una rejilla con 600 líneas por milímetro. ¿En qué ángulo, en radianes, sale el primer orden?",
     "l=532 nm; n=600 1/mm => asin(l*n)", asin(532e-9 * 600e3), "rad")
calc(g, "es", "Se convierte 1 mg de materia en energía. ¿Cuántos julios salen?", "m=1 mg => m*c_0**2", 1e-6 * C0**2, "J")
calc(g, "es", "Una nave viaja a 0,8c durante 5 años de su propio tiempo. ¿Cuál es el factor de Lorentz?", "b=0.8 => 1/sqrt(1-b**2)", 1 / 0.6)

# --- Heat and fluids -------------------------------------------------------------------------------------------------
g = "heat and fluids"
calc(g, "en", "How much heat takes 1.5 kg of water from 18 °C to 95 °C? Specific heat 4186 J/(kg*K).",
     "m=1.5 kg; T1=18 degC; T2=95 degC; c=4186 J/(kg*K) => m*c*(T2-T1)", 1.5 * 4186 * 77, "J")
calc(g, "en", "Best possible efficiency of an engine working between 540 °C and 30 °C?",
     "Th=540 degC; Tc=30 degC => 1-Tc/Th", 1 - 303.15 / 813.15)
calc(g, "en", "Absolute pressure 35 m under the sea, if the surface is at 1 atm, the water is 1025 kg/m^3 and g is 9.81 m/s^2?",
     "P0=1 atm; rho=1025 kg/m^3; g=9.81 m/s^2; h=35 m => P0+rho*g*h", 101325 + 1025 * 9.81 * 35, "Pa")
calc(g, "en", "A tyre is at 220 kPa (absolute) when it's 10 °C. After a drive it's at 48 °C. New pressure if the volume stays the same?",
     "P=220 kPa; T1=10 degC; T2=48 degC => P*T2/T1", 220e3 * 321.15 / 283.15, "Pa")
calc(g, "en", "A black sphere of radius 12 cm is held at 700 K. How much power does it radiate?",
     "r=12 cm; T=700 K => sigma_sb*4*pi*r**2*T**4", si.sigma * 4 * pi * 0.0144 * 700**4, "W")
calc(g, "en", "Steel rail, 25 m long, expansion coefficient 1.2e-5 1/K. How much longer does it get when it warms up by 35 °C?",
     "L=25 m; a=1.2e-5 1/K; dT=35 delta_degC => a*L*dT", 1.2e-5 * 25 * 35, "m")
calc(g, "es", "¿Qué volumen ocupan 3 moles de gas ideal a 27 °C y 2 atm?", "n=3 mol; T=27 degC; P=2 atm => n*R_gas*T/P",
     3 * R * 300.15 / 202650, "m^3")
calc(g, "es", "Una ventana de 1,8 m² y 4 mm de grosor (k = 0,8 W/(m·K)) separa 21 °C de 3 °C. ¿Qué potencia se escapa por conducción?",
     "A=1.8 m^2; d=4 mm; k=0.8 W/(m*K); T1=21 degC; T2=3 degC => k*A*(T1-T2)/d", 0.8 * 1.8 * 18 / 0.004, "W")
calc(g, "es", "Por una tubería de 5 cm de diámetro pasa agua a 1,4 m/s. ¿Qué caudal lleva?",
     "d=5 cm; v=1.4 m/s => pi*d**2/4*v", pi * 0.0025 / 4 * 1.4, "m^3/s")
calc(g, "es", "¿Qué empuje recibe un cubo de 20 cm de lado totalmente sumergido en agua de 1000 kg/m³? Usa g = 9,81 m/s².",
     "a=20 cm; rho=1000 kg/m^3; g=9.81 m/s^2 => rho*g*a**3", 1000 * 9.81 * 0.008, "N")

# --- Functions and plain numbers -------------------------------------------------------------------------------------
g = "plain math"
calc(g, "en", "What's 17.3% of 2486?", "=> 0.173*2486", 0.173 * 2486)
calc(g, "en", "Evaluate (3.7^4 - sqrt(812)) / ln(19).", "=> (3.7**4 - sqrt(812))/log(19)", (3.7**4 - sqrt(812)) / log(19))
calc(g, "en", "cosh(1.4) - sinh(1.4), to all the digits you can?", "=> cosh(1.4)-sinh(1.4)", exp(-1.4))
calc(g, "en", "Gamma function at 7/2?", "=> gamma(7/2)", gamma(3.5))
calc(g, "en", "What is the probability that a normal variable lands within 1.5 standard deviations of its mean? It's erf(1.5/sqrt(2)).",
     "=> erf(1.5/sqrt(2))", erf(1.5 / sqrt(2)))
calc(g, "en", "Direction of the vector (-3, 5), as an angle in radians from the x axis?", "=> atan2(5,-3)", atan2(5, -3), "rad")
calc(g, "es", "¿Cuánto es 987654321 por 123456789, menos 1?", "=> 987654321*123456789-1", 987654321 * 123456789 - 1)
calc(g, "es", "En un triángulo rectángulo los catetos miden 7,2 cm y 9,6 cm. ¿Cuánto mide la hipotenusa?",
     "a=7.2 cm; b=9.6 cm => sqrt(a**2+b**2)", 0.12, "m")
calc(g, "es", "Halla el logaritmo en base 2 de 5000.", "=> log(5000)/log(2)", math.log2(5000))
calc(g, "es", "Quiero el coseno de 53 grados y 30 minutos, por favor.", "a=53.5 deg => cos(a)", cos(radians(53.5)))
calc(g, "es", "Si 7 obreros hacen un muro en 12 días, ¿cuántos días tardan 5 obreros al mismo ritmo?",
     "n1=7; t=12 days; n2=5 => n1*t/n2", 7 * 12 / 5 * 86400, "s", also=[{"value": 16.8, "unit": "1"}])

g = "bits and hex"
calc(g, "en", "0xdeadbeef XOR 0x12345678, in hex?", "=> 0xdeadbeef ^ 0x12345678", 0xDEADBEEF ^ 0x12345678)
calc(g, "en", "Keep only the low 12 bits of 987654.", "=> 987654 & 0xfff", 987654 & 0xFFF)
calc(g, "en", "Add 4000000000 and 500000000 the way a 32-bit unsigned register would.", "=> add_mod32(4000000000,500000000)",
     (4000000000 + 500000000) % 2**32)
calc(g, "es", "Rota 0xa5a5f00d 13 bits a la derecha en 32 bits.", "=> rotr32(0xa5a5f00d,13)",
     ((0xA5A5F00D >> 13) | (0xA5A5F00D << 19)) & 0xFFFFFFFF)

# --- Growth and decay ------------------------------------------------------------------------------------------------
g = "growth and decay"
calc(g, "en", "Iodine-131 has a half-life of 8.02 days. Of a 740 MBq dose, how much activity is left after 3 weeks (21 days)?",
     "A=740 MHz; T=8.02 days; t=21 days => A*2**(-t/T)", 740e6 * 2 ** (-21 / 8.02), "Hz", also=[{"value": 740 * 2 ** (-21 / 8.02), "unit": "1"}])
calc(g, "en", "I put $4,200 in an account at 3.1% a year, compounded monthly. What's in it after 6 years?",
     "=> 4200*(1+0.031/12)**(12*6)", 4200 * (1 + 0.031 / 12) ** 72)
calc(g, "en", "Bacteria double every 25 minutes. How many hours until 200 of them become 1 million? Give it as a time.",
     "N0=200; N=1000000; T=25 min => T*log(N/N0)/log(2)", 1500 * math.log2(5000), "s")
calc(g, "en", "A bone has 38% of the carbon-14 of a living one. With a half-life of 5730 years, how old is it in years?",
     "f=0.38; T=5730 => -T*log(f)/log(2)", -5730 * math.log2(0.38), also=[{"value": -5730 * 365.25 * 86400 * math.log2(0.38), "unit": "s"}])
calc(g, "es", "Un pueblo de 18.400 habitantes pierde un 1,2 % de población cada año. ¿Cuántos quedarán dentro de 15 años?",
     "=> 18400*(1-0.012)**15", 18400 * 0.988**15)
calc(g, "es", "Un medicamento se elimina con una semivida de 6 horas. Si tomo 400 mg, ¿cuánto queda a las 20 horas?",
     "m=400 mg; T=6 h; t=20 h => m*2**(-t/T)", 400e-6 * 2 ** (-20 / 6), "kg")
calc(g, "es", "Pido 9000 euros al 7 % anual a 4 años con cuotas mensuales iguales. ¿De cuánto es cada cuota?",
     "P=9000; i=0.07; n=48 => P*(i/12)/(1-(1+i/12)**(-n))", 9000 * (0.07 / 12) / (1 - (1 + 0.07 / 12) ** -48))

# --- Equations and integrals -----------------------------------------------------------------------------------------
g = "equations and integrals"
calc(g, "en", "Find the positive x where x*exp(x) = 5.", "=> solve(x*exp(x)-5,x,1)", optimize.brentq(lambda x: x * exp(x) - 5, 0, 3))
calc(g, "en", "Where does cos(x) meet x?", "=> solve(cos(x)-x,x,1)", optimize.brentq(lambda x: cos(x) - x, 0, 1))
calc(g, "en", "Area under 1/(1+x^4) between x = 0 and x = 3?", "=> integrate(1/(1+x**4),x,0,3)",
     integrate.quad(lambda x: 1 / (1 + x**4), 0, 3, epsabs=1e-13)[0])
calc(g, "en", "A force grows with position as F = 12*x + 0.5*x^3 newtons, with x in metres. How much work, as a plain number of joules, from x = 0 to x = 4?",
     "=> integrate(12*x+0.5*x**3,x,0,4)", 6 * 16 + 0.125 * 256, also=[{"value": 128.0, "unit": "J"}])
calc(g, "en", "Kepler's equation with M = 1.1 rad and e = 0.35: what is the eccentric anomaly E?", "=> solve(E-0.35*sin(E)-1.1,E,1.1)",
     optimize.brentq(lambda x: x - 0.35 * sin(x) - 1.1, 0, 3), also=[{"value": optimize.brentq(lambda x: x - 0.35 * sin(x) - 1.1, 0, 3), "unit": "rad"}])
calc(g, "en", "The sides of a box are x, x+2 and x+5, and its volume is 200. What is x?", "=> solve(x*(x+2)*(x+5)-200,x,4)",
     optimize.brentq(lambda x: x * (x + 2) * (x + 5) - 200, 0, 10))
calc(g, "es", "Integra x²·sen(x) entre 0 y pi.", "=> integrate(x**2*sin(x),x,0,pi)", pi**2 - 4)
calc(g, "es", "Busca la raíz de x³ - 4x - 9 que está cerca de 3.", "=> solve(x**3-4*x-9,x,3)", optimize.brentq(lambda x: x**3 - 4 * x - 9, 2, 4))
calc(g, "es", "¿Cuál es el valor medio de sqrt(x) entre 1 y 9?", "=> integrate(sqrt(x),x,1,9)/(9-1)", (27 - 1) * 2 / 3 / 8)
calc(g, "es", "Resuelve ln(x) + x = 3.", "=> solve(log(x)+x-3,x,2)", optimize.brentq(lambda x: log(x) + x - 3, 1, 3))

# --- Lists of data ---------------------------------------------------------------------------------------------------
g = "summaries of data"
a = [14.2, 13.9, 14.6, 14.1, 14.4, 13.7]
calc(g, "en", "Reaction times in ms: 212, 238, 225, 219, 251, 230, 244. Mean?",
     "x=[212,238,225,219,251,230,244] ms => mean(x)", np.mean([212, 238, 225, 219, 251, 230, 244]) / 1000, "s")
calc(g, "en", "How scattered are these masses (sample standard deviation)? 14.2, 13.9, 14.6, 14.1, 14.4, 13.7 g",
     "x=[14.2,13.9,14.6,14.1,14.4,13.7] g => stdev(x)", np.std(a, ddof=1) / 1000, "kg")
calc(g, "en", "House prices on my street, in thousands: 310, 295, 1200, 330, 305. What's the median?",
     "x=[310,295,1200,330,305] => median(x)", 310)
calc(g, "en", "Five weighings gave 5.02, 4.98, 5.05, 5.01 and 4.97 g. What is the standard error of the mean?",
     "x=[5.02,4.98,5.05,5.01,4.97] g => sem(x)", stats.sem([5.02, 4.98, 5.05, 5.01, 4.97]) / 1000, "kg")
calc(g, "en", "Coefficient of variation (sample stdev over mean) of 48, 52, 55, 47, 50, 53?",
     "x=[48,52,55,47,50,53] => stdev(x)/mean(x)", np.std([48, 52, 55, 47, 50, 53], ddof=1) / np.mean([48, 52, 55, 47, 50, 53]))
calc(g, "es", "Estas son las temperaturas de la semana en °C: 17, 19, 22, 21, 18, 16, 20. ¿Cuál fue la media?",
     "T=[17,19,22,21,18,16,20] degC => mean(T)", 273.15 + 19, "K", also=[{"value": 19.0, "unit": "1"}])
calc(g, "es", "Toma los tiempos 3,41 s, 3,38 s, 3,45 s y 3,40 s como toda la población. ¿Qué desviación típica tienen?",
     "t=[3.41,3.38,3.45,3.40] s => pstdev(t)", np.std([3.41, 3.38, 3.45, 3.40]), "s")
calc(g, "es", "Mis notas son 7, 8, 5 y 9, y pesan 20 %, 30 %, 10 % y 40 %. ¿Qué media ponderada tengo?",
     "n=[7,8,5,9]; w=[20,30,10,40] => sum(n*w)/sum(w)", 7 * 0.2 + 8 * 0.3 + 5 * 0.1 + 9 * 0.4)

g = "fits"
x, y = [2, 4, 6, 8, 10], [3.1, 5.8, 9.2, 11.7, 15.1]
calc(g, "en", "Hanging masses of 100, 200, 300, 400 and 500 g stretch a spring by 4.1, 7.9, 12.2, 16.0 and 20.1 cm. Fit a line of stretch against mass and give its slope.",
     "m=[100,200,300,400,500] g; d=[4.1,7.9,12.2,16.0,20.1] cm => f=fit_line(m,d) => f_slope",
     np.polyfit([0.1, 0.2, 0.3, 0.4, 0.5], np.array([4.1, 7.9, 12.2, 16.0, 20.1]) / 100, 1)[0], "m/kg")
calc(g, "en", "x = 2, 4, 6, 8, 10 and y = 3.1, 5.8, 9.2, 11.7, 15.1. What does the least-squares line predict at x = 7?",
     "x=[2,4,6,8,10]; y=[3.1,5.8,9.2,11.7,15.1] => f=fit_line(x,y) => f_slope*7+f_intercept", np.polyval(np.polyfit(x, y, 1), 7))
calc(g, "en", "A drone's height after 0, 1, 2, 3 and 4 s was 1.0, 9.1, 13.2, 12.9 and 8.8 m. Fit a parabola: what is the coefficient of t^2?",
     "t=[0,1,2,3,4] s; h=[1.0,9.1,13.2,12.9,8.8] m => f=fit_poly(t,h,2) => f_c2",
     np.polyfit([0, 1, 2, 3, 4], [1.0, 9.1, 13.2, 12.9, 8.8], 2)[0], "m/s^2")
calc(g, "en", "Coffee above room temperature: 60, 44, 33, 24 and 18 (kelvin difference) at 0, 5, 10, 15 and 20 min. Fit D = A*exp(-k*t). What is k?",
     "t=[0,5,10,15,20] min; D=[60,44,33,24,18] delta_K; A0=60 delta_K; k0=0.06 1/min => f=fit_curve(D,A*exp(-k*t),A=A0,k=k0) => f_k",
     optimize.curve_fit(lambda t, a, k: a * np.exp(-k * t), [0, 5, 10, 15, 20], [60, 44, 33, 24, 18], (60, 0.06), xtol=1e-13)[0][1] / 60, "Hz",
     tolerance=1e-3, also=[{"value": optimize.curve_fit(lambda t, a, k: a * np.exp(-k * t), [0, 5, 10, 15, 20], [60, 44, 33, 24, 18], (60, 0.06), xtol=1e-13)[0][1], "unit": "1"}])
calc(g, "es", "He medido la corriente 0,10, 0,21, 0,29, 0,41 y 0,50 A con tensiones de 1, 2, 3, 4 y 5 V. Ajusta una recta de V frente a I y dame la resistencia (la pendiente).",
     "I=[0.10,0.21,0.29,0.41,0.50] A; V=[1,2,3,4,5] V => f=fit_line(I,V) => f_slope",
     np.polyfit([0.10, 0.21, 0.29, 0.41, 0.50], [1, 2, 3, 4, 5], 1)[0], "ohm")
calc(g, "es", "Ventas de los meses 1 a 6: 120, 135, 149, 170, 181 y 198. Con una recta de mínimos cuadrados, ¿cuántas ventas espero en el mes 9?",
     "x=[1,2,3,4,5,6]; y=[120,135,149,170,181,198] => f=fit_line(x,y) => f_slope*9+f_intercept",
     np.polyval(np.polyfit([1, 2, 3, 4, 5, 6], [120, 135, 149, 170, 181, 198], 1), 9))
calc(g, "es", "Calcula el R² de la recta que mejor se ajusta a estos puntos: (1, 2,2), (2, 3,9), (3, 6,1), (4, 7,8), (5, 10,3).",
     "x=[1,2,3,4,5]; y=[2.2,3.9,6.1,7.8,10.3] => f=fit_line(x,y) => f_r2",
     stats.linregress([1, 2, 3, 4, 5], [2.2, 3.9, 6.1, 7.8, 10.3]).rvalue ** 2)

g = "statistical tests"
calc(g, "en", "Fertiliser A gave 20.1, 22.4, 19.8, 21.5 and 23.0 kg per plot, and B gave 24.3, 25.1, 23.8, 26.0 and 24.7 kg. Is the difference significant? Give the p-value of a t-test.",
     "a=[20.1,22.4,19.8,21.5,23.0] kg; b=[24.3,25.1,23.8,26.0,24.7] kg => t_test(a,b)",
     stats.ttest_ind([20.1, 22.4, 19.8, 21.5, 23.0], [24.3, 25.1, 23.8, 26.0, 24.7], equal_var=False).pvalue, field="p")
calc(g, "en", "Bags labelled 500 g weigh 497, 502, 495, 498, 499 and 494 g. One-sample t-test against 500 g: p?",
     "x=[497,502,495,498,499,494] g; m=500 g => t_test(x,m)", stats.ttest_1samp([497, 502, 495, 498, 499, 494], 500).pvalue, field="p")
calc(g, "en", "I rolled a die 120 times and got 15, 25, 18, 22, 24 and 16 of each face. Is it fair? Chi-square p-value.",
     "o=[15,25,18,22,24,16]; e=[20,20,20,20,20,20] => chi2_test(o,e)", stats.chisquare([15, 25, 18, 22, 24, 16]).pvalue, field="p")
calc(g, "es", "Pulso de 5 personas antes (72, 80, 65, 90, 77) y después (70, 74, 66, 83, 72) de un curso de yoga. Haz una prueba t pareada y dame el valor p.",
     "a=[72,80,65,90,77]; b=[70,74,66,83,72] => t_test_paired(a,b)", stats.ttest_rel([72, 80, 65, 90, 77], [70, 74, 66, 83, 72]).pvalue, field="p")
calc(g, "es", "Tres hornos dan estas durezas: 41, 43, 40, 42; 45, 47, 46, 44; 42, 41, 44, 43. Haz un ANOVA de un factor. ¿Qué valor p sale?",
     "a=[41,43,40,42]; b=[45,47,46,44]; c=[42,41,44,43] => anova(a,b,c)",
     stats.f_oneway([41, 43, 40, 42], [45, 47, 46, 44], [42, 41, 44, 43]).pvalue, field="p")

# --- Yes or no -------------------------------------------------------------------------------------------------------
yes_no("en", "Is 7^23 bigger than 23^14?", "=> 7**23 > 23**14", 7**23 > 23**14)
yes_no("en", "A friend says 1009 * 991 = 999919. True?", "=> 1009*991 == 999919", 1009 * 991 == 999919)
yes_no("en", "Does a 2.4 kW heater use more energy in 50 min than a 900 W one in 2 h?",
       "P1=2.4 kW; t1=50 min; P2=900 W; t2=2 h => P1*t1 > P2*t2", 2400 * 3000 > 900 * 7200)
yes_no("es", "¿Es verdad que 48 km/h es más rápido que 13 m/s?", "a=48 km/h; b=13 m/s => a > b", 48 * KMH > 13)
yes_no("es", "¿Caben 1,2 kg de agua (1000 kg/m³) en una botella de 1250 mL?",
       "m=1.2 kg; rho=1000 kg/m^3; V=1250 mL => m/rho < V", True)

# --- Questions with no answer: CGRM refuses the calculation ----------------------------------------------------------
UNITS, BOUND, DOMAIN = "ERR_DIMENSION_MISMATCH", "ERR_PHYSICAL_BOUND", "ERR_DOMAIN"
refused("en", "Add 40 litres to 15 metres.", "a=40 L; b=15 m => a+b", UNITS)
refused("en", "What do I get if I subtract 200 joules from 30 newtons?", "a=30 N; b=200 J => a-b", UNITS)
refused("en", "Which is larger, 3 hours or 12 kilograms?", "a=3 h; b=12 kg => a > b", UNITS)
refused("en", "Volume of 2 mol of ideal gas at -290 °C and 1 atm?", "n=2 mol; T=-290 degC; P=1 atm => n*R_gas*T/P", BOUND)
refused("en", "Light inside glass (n = 1.52) hits the surface at 60 degrees from the normal. At what angle does it come out into air (n = 1)?",
        "n1=1.52; n2=1; a=60 deg => asin(n1*sin(a)/n2)", DOMAIN)
refused("en", "What current flows if I connect 9 V to exactly 0 ohm?", "V=9 V; R=0 ohm => V/R", DOMAIN)
refused("en", "Work out exp(5 kg).", "m=5 kg => exp(m)", UNITS)
refused("en", "Integrate 1/x from 0 to 2.", "=> integrate(1/x,x,0,2)", DOMAIN)
refused("en", "Molar mass of Zq2O3?", "=> molar_mass(Zq2O3)", DOMAIN)
refused("es", "Suma 25 vatios y 3 amperios.", "a=25 W; b=3 A => a+b", UNITS)
refused("es", "¿Cuál es la energía cinética media de una molécula a -15 kelvin?", "T=-15 K => 3/2*k_B*T", BOUND)
refused("es", "Dame el logaritmo natural de -7.", "=> log(-7)", DOMAIN)
refused("es", "¿Cuánto es 5 metros más 5 metros cuadrados?", "a=5 m; b=5 m^2 => a+b", UNITS)
refused("es", "Resta 10 segundos a 3 voltios.", "a=3 V; b=10 s => a-b", UNITS)

# --- Nothing to calculate --------------------------------------------------------------------------------------------
no_calculation("en", "What does a p-value of 0.03 actually tell me, in plain words?")
no_calculation("en", "Why do pilots talk about knots instead of km/h?")
no_calculation("en", "Who came up with the idea of entropy?")
no_calculation("en", "Can you suggest a title for my essay about black holes?")
no_calculation("en", "Is it normal for ice to float, or is water special?")
no_calculation("en", "Thanks, that was really helpful!")
no_calculation("en", "What's the difference between accuracy and precision?")
no_calculation("en", "Rewrite this more politely: 'Send me the lab report today.'")
no_calculation("es", "¿Por qué el cielo se ve rojo al atardecer?")
no_calculation("es", "Explícame qué es un isótopo como si tuviera 10 años.")
no_calculation("es", "¿Quién fue Emmy Noether?")
no_calculation("es", "Tengo un examen de física mañana y estoy nervioso. ¿Algún consejo?")
no_calculation("es", "¿En qué se diferencian el calor y la temperatura?")
no_calculation("es", "Traduce al inglés: 'La muestra se secó durante la noche.'")

# --- Plots of data, for programs that have cgrm-figure ---------------------------------------------------------------
plot("en", "Plot the pressure of a gas, 101, 109, 118, 125 and 134 kPa, against its temperature, 290, 315, 340, 360 and 385 K, with the best straight line.",
     "T=[290,315,340,360,385] K; P=[101,109,118,125,134] kPa => f=fit_line(T,P) =>fig title(\"Pressure of a gas\"); plot(T,P,f)",
     x=[290, 315, 340, 360, 385], y=[101e3, 109e3, 118e3, 125e3, 134e3], fit=True)
plot("en", "Show me a graph of these plant heights: 2.1, 3.4, 5.2, 6.8 and 9.1 cm on days 1, 2, 3, 4 and 5. Just the points.",
     "t=[1,2,3,4,5] days; h=[2.1,3.4,5.2,6.8,9.1] cm =>fig title(\"Height of the plant\"); plot(t,h)",
     x=[86400 * d for d in range(1, 6)], y=[0.021, 0.034, 0.052, 0.068, 0.091], fit=False, x_also=[1, 2, 3, 4, 5])
plot("en", "Draw the curve y = 3*x*exp(-x) for x from 0 to 6.", "=>fig title(\"A curve that rises and falls\"); curve(3*x*exp(-x),x,0,6)",
     points=[[1, 3 * exp(-1)], [3, 9 * exp(-3)], [5.5, 16.5 * exp(-5.5)]], range=[0, 6])
plot("en", "Fit a line to x = 1, 2, 3, 4 and y = 2.0, 4.1, 5.9, 8.2, plot it with the residuals and write the slope on the figure.",
     "x=[1,2,3,4]; y=[2.0,4.1,5.9,8.2] => f=fit_line(x,y) =>fig title(\"Line fit\"); plot(x,y,f); residuals(f); show(f_slope)",
     x=[1, 2, 3, 4], y=[2.0, 4.1, 5.9, 8.2], fit=True, residuals=True, show=[float(np.polyfit([1, 2, 3, 4], [2.0, 4.1, 5.9, 8.2], 1)[0])])
plot("es", "Dibuja la caída de tensión de un condensador, V = 12*exp(-t/2) voltios, entre 0 y 10 segundos.",
     "V0=12 V; tau=2 s =>fig title(\"Descarga de un condensador\"); curve(V0*exp(-t/tau),t,0,5*tau)",
     points=[[1, 12 * exp(-0.5)], [6, 12 * exp(-3)]], range=[0, 10])
plot("es", "Haz una gráfica de la distancia (0, 12, 25, 36 y 50 m) frente al tiempo (0, 2, 4, 6 y 8 s), con su recta de ajuste.",
     "t=[0,2,4,6,8] s; d=[0,12,25,36,50] m => f=fit_line(t,d) =>fig title(\"Distancia y tiempo\"); plot(t,d,f)",
     x=[0, 2, 4, 6, 8], y=[0, 12, 25, 36, 50], fit=True)
