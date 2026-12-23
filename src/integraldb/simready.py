"""Turn a datasheet part into a simulation joint (MuJoCo MJCF) in which every number has a printed source.

A value that isn't printed is left out and listed as missing. The file never contains a silent default
for something the datasheet should have said.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

from .pdf import read_pages
from .physical import Fact, Problem, assemble, extract, to_dict

NEEDED = {"mass": "body mass", "diameter": "body size", "length": "body size", "inertia": "motor armature",
          "peak_torque": "torque limit", "friction_torque": "friction loss"}


@dataclass
class SimPart:
    name: str
    mjcf: str
    facts: dict[str, Fact]
    source: str
    derived: list[str] = field(default_factory=list)  # how each simulator value was calculated
    missing: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def provenance(self) -> dict:
        return {"part": self.name, "document": self.source, "values": to_dict(self.facts), "derived": self.derived,
                "missing": self.missing, "warnings": self.notes}


def read_datasheets(path: str | Path) -> dict[str, tuple[list[Fact], list[Problem]]]:
    path = Path(path)
    files = sorted(path.rglob("*.pdf")) if path.is_dir() else [path]
    if not files or not files[0].exists():
        raise FileNotFoundError(f"no PDF at {path}")
    return {f.name: extract(read_pages(f)) for f in files}


def parts_in(facts: list[Fact]) -> list[str]:
    return list(dict.fromkeys(f.part for f in facts if f.part))


def build(facts: list[Fact], part: str, source: str, inertia_side: str = "input") -> SimPart:
    """``inertia_side``: whether the printed inertia is felt at the gearbox input (usual) or at the output."""
    g, notes = assemble(facts, part)
    if not g:
        raise ValueError(f"no physical values for {part!r} in {source}")
    d: list[str] = []
    cite = lambda k: f"{g[k].printed}, p.{g[k].page}"  # noqa: E731
    joint, act, geom, body = "", "", "", ""
    if "inertia" in g:
        n = g["gear_ratio"].value if "gear_ratio" in g and inertia_side == "input" else 1.0
        arm = g["inertia"].value * n * n
        joint += f' armature="{arm:.6g}"'
        d.append(f"armature {arm:.6g} kg·m² = inertia ({cite('inertia')})"
                 + (f" x gear ratio² ({cite('gear_ratio')}), taking the inertia as seen at the input" if n != 1 else ""))
    if "friction_torque" in g:
        joint += f' frictionloss="{g["friction_torque"].value:.6g}"'
        d.append(f"frictionloss = friction torque ({cite('friction_torque')})")
    limit = "peak_torque" if "peak_torque" in g else "rated_torque" if "rated_torque" in g else None
    if limit:
        t = g[limit].value
        act = f'\n  <actuator>\n    <motor name="drive" joint="output" gear="1" ctrllimited="true" ctrlrange="{-t:.6g} {t:.6g}"/>\n  </actuator>'
        d.append(f"torque limit = {limit.replace('_', ' ')} ({cite(limit)})")
    if {"mass", "diameter", "length"} <= g.keys():
        r, h, m = g["diameter"].value / 2, g["length"].value, g["mass"].value
        iz, ix = m * r * r / 2, m * (3 * r * r + h * h) / 12
        body = f'\n      <inertial pos="0 0 0" mass="{m:.6g}" diaginertia="{ix:.6g} {ix:.6g} {iz:.6g}"/>'
        geom = f'\n      <geom type="cylinder" size="{r:.6g} {h / 2:.6g}" mass="0"/>'
        d.append(f"body = solid cylinder, mass ({cite('mass')}), diameter ({cite('diameter')}), length ({cite('length')})")
    else:
        notes.append("the body has a 1 g placeholder: mass, diameter and length are not all printed")
        body = '\n      <inertial pos="0 0 0" mass="0.001" diaginertia="1e-7 1e-7 1e-7"/>'
    missing = [f"{k} ({why})" for k, why in NEEDED.items()
               if k not in g and not (k == "peak_torque" and limit)]
    comment = "\n".join("    " + escape(x).replace("--", "- -") for x in [f"{part}, from {source}", *d, *(f"NOT PRINTED: {m}" for m in missing)])
    mjcf = (f"<mujoco model={quoteattr(part)}>\n  <!--\n{comment}\n  -->\n  <option gravity=\"0 0 -9.80665\"/>\n  <worldbody>\n"
            f"    <body name=\"rotor\">\n      <joint name=\"output\" type=\"hinge\" axis=\"0 0 1\"{joint}/>{body}{geom}\n    </body>\n"
            f"  </worldbody>{act}\n</mujoco>\n")
    return SimPart(part, mjcf, g, source, d, missing, notes)


def write(p: SimPart, out: str | Path) -> tuple[Path, Path]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^\w.-]+", "_", p.name).strip("._") or "part"
    x, j = out / f"{stem}.xml", out / f"{stem}.sources.json"
    x.write_text(p.mjcf, encoding="utf-8")
    j.write_text(json.dumps(p.provenance(), indent=2, ensure_ascii=False), encoding="utf-8")
    return x, j


def spin_up_seconds(p: SimPart, speed: float) -> float:
    """Closed-form time to reach ``speed`` at the torque limit, to check the simulator against."""
    v = {k: f.value for k, f in p.facts.items()}
    n = v.get("gear_ratio", 1.0)
    inertia = v.get("inertia", 0.0) * n * n + (v["mass"] * (v["diameter"] / 2) ** 2 / 2 if {"mass", "diameter", "length"} <= v.keys() else 5e-8)
    net = v.get("peak_torque", v.get("rated_torque", math.nan)) - v.get("friction_torque", 0.0)
    return inertia * speed / net
