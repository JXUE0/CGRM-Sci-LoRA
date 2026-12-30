"""Random quantities and how people write them, in English and Spanish."""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

# Size of each unit in SI, typed here and not taken from CGRM, so that the answers can be checked without it.
SI = {
    "": 1, "m": 1, "km": 1e3, "cm": 1e-2, "mm": 1e-3, "um": 1e-6, "nm": 1e-9, "Angstrom": 1e-10,
    "kg": 1, "g": 1e-3, "mg": 1e-6, "ug": 1e-9, "Mg": 1e3, "s": 1, "ms": 1e-3, "us": 1e-6, "ns": 1e-9, "min": 60, "h": 3600, "days": 86400,
    "K": 1, "delta_K": 1, "delta_degC": 1, "mol": 1, "mmol": 1e-3, "N": 1, "kN": 1e3, "mN": 1e-3, "J": 1, "kJ": 1e3, "MJ": 1e6, "mJ": 1e-3, "eV": 1.602176634e-19,
    "keV": 1.602176634e-16, "kW*h": 3.6e6, "W": 1, "kW": 1e3, "MW": 1e6, "mW": 1e-3, "V": 1, "mV": 1e-3, "kV": 1e3, "A": 1, "mA": 1e-3, "uA": 1e-6,
    "ohm": 1, "kohm": 1e3, "Mohm": 1e6, "F": 1, "uF": 1e-6, "nF": 1e-9, "pF": 1e-12, "H": 1, "mH": 1e-3, "uH": 1e-6, "C": 1, "uC": 1e-6, "nC": 1e-9, "T": 1, "mT": 1e-3,
    "Hz": 1, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9, "THz": 1e12, "Pa": 1, "kPa": 1e3, "MPa": 1e6, "bar": 1e5, "atm": 101325, "L": 1e-3, "mL": 1e-6,
    "m/s": 1, "km/h": 1 / 3.6, "cm/s": 1e-2, "km/s": 1e3, "m/s^2": 1, "cm^2": 1e-4, "mm^2": 1e-6, "m^2": 1, "cm^3": 1e-6, "m^3": 1, "g/cm^3": 1e3, "kg/m^3": 1,
    "N/m": 1, "J/(kg*K)": 1, "kJ/kg": 1e3, "J/kg": 1, "g/mol": 1e-3, "mol/L": 1e3, "mmol/L": 1, "kJ/mol": 1e3, "J/mol": 1, "1/s": 1, "1/min": 1 / 60, "1/h": 1 / 3600, "1/K": 1,
    "g/L": 1, "mg/L": 1e-3, "W/m^2": 1, "W/(m*K)": 1, "L/min": 1e-3 / 60, "1/m": 1, "g/m": 1e-3, "deg": 3.141592653589793 / 180, "m^3/s": 1, "V/m": 1, "Pa*s": 1,
}

SYMBOL = {
    "degC": ["°C", "°C", "degC", "ºC"], "delta_degC": ["°C"], "delta_K": ["K"], "ohm": ["ohm", "Ω", "ohm"], "kohm": ["kohm", "kΩ"], "Mohm": ["MΩ"],
    "uF": ["uF", "μF"], "um": ["um", "μm"], "uC": ["uC", "μC"], "uA": ["μA"], "uH": ["μH"], "us": ["μs"], "ug": ["μg"], "Angstrom": ["Å", "angstrom"], "kW*h": ["kWh", "kW·h"],
    "m/s^2": ["m/s²", "m/s^2"], "cm^2": ["cm²", "cm^2"], "mm^2": ["mm²", "mm^2"], "m^2": ["m²", "m^2"], "cm^3": ["cm³", "cm^3"], "m^3": ["m³", "m^3"],
    "g/cm^3": ["g/cm³", "g/cm^3"], "kg/m^3": ["kg/m³", "kg/m^3"], "J/(kg*K)": ["J/(kg·K)", "J/(kg*K)"], "W/(m*K)": ["W/(m·K)"], "W/m^2": ["W/m²", "W/m^2"],
    "Mg": ["t"], "days": ["d"], "deg": ["°"], "Pa*s": ["Pa·s"], "m^3/s": ["m³/s"], "1/s": ["1/s", "s^-1", "s⁻¹"], "1/K": ["1/K", "K⁻¹"], "1/min": ["1/min"], "mol/L": ["mol/L", "mol/L", "M"], "mmol/L": ["mmol/L", "mM"],
}

WORDS = {
    "en": {"m": "metres", "km": "kilometres", "cm": "centimetres", "mm": "millimetres", "nm": "nanometres", "kg": "kilograms", "g": "grams", "mg": "milligrams", "Mg": "tonnes",
           "s": "seconds", "ms": "milliseconds", "min": "minutes", "h": "hours", "days": "days", "K": "kelvin", "degC": "degrees Celsius", "delta_degC": "degrees", "mol": "moles",
           "N": "newtons", "J": "joules", "kJ": "kilojoules", "W": "watts", "kW": "kilowatts", "V": "volts", "A": "amps", "mA": "milliamps", "ohm": "ohms", "Hz": "hertz",
           "MHz": "megahertz", "Pa": "pascals", "L": "litres", "mL": "millilitres", "deg": "degrees", "km/h": "kilometres per hour", "m/s": "metres per second", "atm": "atmospheres",
           "eV": "electronvolts", "uF": "microfarads", "kW*h": "kilowatt-hours"},
    "es": {"m": "metros", "km": "kilómetros", "cm": "centímetros", "mm": "milímetros", "nm": "nanómetros", "kg": "kilos", "g": "gramos", "mg": "miligramos", "Mg": "toneladas",
           "s": "segundos", "ms": "milisegundos", "min": "minutos", "h": "horas", "days": "días", "K": "kelvin", "degC": "grados Celsius", "delta_degC": "grados", "mol": "moles",
           "N": "newtons", "J": "julios", "kJ": "kilojulios", "W": "vatios", "kW": "kilovatios", "V": "voltios", "A": "amperios", "mA": "miliamperios", "ohm": "ohmios", "Hz": "hercios",
           "MHz": "megahercios", "Pa": "pascales", "L": "litros", "mL": "mililitros", "deg": "grados", "km/h": "kilómetros por hora", "m/s": "metros por segundo", "atm": "atmósferas",
           "eV": "electronvoltios", "uF": "microfaradios", "kW*h": "kilovatios hora"},
}

# The same quantity in a neighbouring unit: (unit, powers of ten to multiply by)
NEAR = {"cm": [("mm", 1), ("m", -2)], "g": [("kg", -3)], "kg": [("g", 3)], "mg": [("g", -3)], "mL": [("L", -3)], "L": [("mL", 3)], "mA": [("A", -3)], "A": [("mA", 3)],
        "kohm": [("ohm", 3)], "kPa": [("Pa", 3), ("bar", -2)], "W": [("kW", -3)], "kW": [("W", 3)], "J": [("kJ", -3)], "nm": [("um", -3)], "km": [("m", 3)], "mm": [("cm", -1)],
        "uF": [("nF", 3)], "MHz": [("kHz", 3)], "V": [("mV", 3)], "s": [("ms", 3)]}


def plain(x: Decimal) -> str:
    """The number without an exponent, except where nobody writes it whole."""
    if x and not Decimal("1e-4") <= abs(x) < Decimal("1e9"):
        text = f"{x.normalize():e}".replace("e+", "e")
        return re.sub(r"\.?0*e", "e", text) if "." in text else text
    text = f"{x:f}"
    return text


@dataclass
class Quantity:
    value: Any  # a Decimal, or a list of them
    unit: str = ""
    err: Decimal | None = None
    count: bool = False  # may be written with a thousands separator
    money: bool = False  # written with a currency, which CGRM does not take as a unit

    def short(self) -> str:
        """For common.commands()."""
        one = f"[{','.join(plain(v) for v in self.value)}]" if isinstance(self.value, list) else plain(self.value)
        return one + (f"±{plain(self.err)}" if self.err else "") + (f" {self.unit}" if self.unit else "")

    def si(self) -> Any:
        def one(v: Decimal) -> float:
            return float(v) + 273.15 if self.unit == "degC" else float(v) * SI[self.unit]
        return [one(v) for v in self.value] if isinstance(self.value, list) else one(self.value)

    def si_err(self) -> float:
        return float(self.err or 0) * SI.get(self.unit, 1)

    def number(self, v: Decimal, lang: str, comma: bool, grouped: bool) -> str:
        text = plain(v)
        if grouped and re.fullmatch(r"\d{5,}", text):
            return f"{int(text):,}".replace(",", "." if lang == "es" and comma else ",")
        return text.replace(".", ",") if comma else text

    def text(self, lang: str, rng: random.Random, comma: bool) -> str:
        grouped = self.count and rng.random() < 0.6 and (lang == "en" or comma)
        if isinstance(self.value, list):
            items = [self.number(v, lang, comma, False) for v in self.value]
            sep = "; " if comma and any("," in i for i in items) and rng.random() < 0.6 else ", "
            last = f" {'y' if lang == 'es' else 'and'} " if rng.random() < 0.5 else sep
            body = sep.join(items[:-1]) + last + items[-1]
        else:
            body = self.number(self.value, lang, comma, grouped)
        if self.err:
            body += rng.choice([" ± ", " +/- ", "±"]) + self.number(self.err, lang, comma, False)
        if self.money:
            return rng.choice([f"${body}", f"{body} dollars", f"€{body}"] if lang == "en" else [f"{body} euros", f"{body} €", f"{body} pesos"])
        if not self.unit:
            return body
        if self.unit in WORDS[lang] and rng.random() < 0.3:
            return f"{body} {WORDS[lang][self.unit]}"
        symbol = rng.choice(SYMBOL.get(self.unit, [self.unit]))
        return body + ("" if symbol == "°" else " ") + symbol


def _shift(q: Quantity, unit: str, power: int) -> Quantity:
    factor = Decimal(10) ** power
    move = lambda v: (v * factor).normalize() + 0  # noqa: E731
    return Quantity([move(v) for v in q.value] if isinstance(q.value, list) else move(q.value), unit, move(q.err) if q.err else None, q.count)


_SPEC = re.compile(r"(\w+):(-?[\d.]+(?:e-?\d+)?)\.\.(-?[\d.]+(?:e-?\d+)?)(?::(\d))?(#)?(\$)?(?:x(\d+))?(?:\s+([^\s±]+))?(?:\s*(±)([\d.]+))?$")


def draw(spec: str, rng: random.Random, near: bool = True) -> dict[str, Quantity]:
    """Quantities from 'L:20..180:1 cm ±1; n:3..9', as name:low..high:decimals unit ±percent.

    '#' marks a count, which may be written with a thousands separator, '$' an amount of money, and 'x6' asks for a list of six values.
    """
    out: dict[str, Quantity] = {}
    for part in filter(None, (p.strip() for p in spec.split(";"))):
        found = _SPEC.match(part)
        if not found:
            raise ValueError(f"Not a specification: {part!r}")
        name, low, high, decimals, count, money, size, unit, pm, percent = found.groups()
        step = Decimal(1).scaleb(-int(decimals or 0))
        if "e" in low or "e" in high:  # a wide range: two or three significant digits at any size
            size10 = rng.randint(int(low.split("e")[1]), int(high.split("e")[1]))
            value: Any = Decimal(rng.randint(11, 99)).scaleb(size10 - 1)
            step = Decimal(1).scaleb(size10 - 1)
        else:
            pick = lambda: Decimal(rng.randint(int(Decimal(low) / step), int(Decimal(high) / step))) * step  # noqa: E731
            value = [pick() for _ in range(int(size))] if size else pick()
        q = Quantity(value, unit or "", None, bool(count), bool(money))
        if pm:
            scale = abs(sum(value) / len(value)) if isinstance(value, list) else abs(value)
            q.err = max(step, (scale * Decimal(percent) / 100).quantize(step))
        if near and unit in NEAR and rng.random() < 0.25:
            q = _shift(q, *rng.choice(NEAR[unit]))
        out[name] = q
    return out
