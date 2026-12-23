import math

import pytest

from integraldb.physical import assemble, extract

TABLE = """Precision gear units
Model            GX-14     GX-17     GX-20
Gear ratio       50        100       1:120
Rated torque [Nm]    5.4   16    40
Peak torque [N·m]    18    54    82
Moment of inertia (×10⁻⁴ kg·m²)   0.033   0.079   0.193
Backlash  arcmin   1   1   0.5
Weight  kg   0.09   0.15   0.28
"""


def one(line: str):
    facts, problems = extract([line])
    return facts, problems


def test_table_gives_each_part_its_own_column():
    facts, problems = extract(["cover page", TABLE])
    assert not problems
    got, notes = assemble(facts, "gx-17")
    assert not notes
    assert got["rated_torque"].value == 16 and got["gear_ratio"].value == 100
    assert got["inertia"].value == pytest.approx(0.079e-4)
    assert got["backlash"].value == pytest.approx(math.radians(1 / 60))
    assert got["mass"].page == 2 and "0.15" in got["mass"].line
    assert assemble(facts, "GX-20")[0]["gear_ratio"].value == 120


@pytest.mark.parametrize("line,key,si", [
    ("Rated torque: 1.27 Nm", "rated_torque", 1.27),
    ("Rated torque: 180 oz-in", "rated_torque", 1.27110),
    ("Rated torque: 10 lb-in", "rated_torque", 1.12985),
    ("Rotor inertia: 0.26 kg·cm²", "inertia", 0.26e-4),
    ("Rotor inertia: 2.6 x 10^-5 kgm^2", "inertia", 2.6e-5),
    ("Rated speed: 3,000 rpm", "rated_speed", 314.159),
    ("Weight: 850 g", "mass", 0.85),
    ("Torsional stiffness: 2 Nm/arcmin", "torsional_stiffness", 6875.49),
    ("Outer diameter: 60 mm", "diameter", 0.06),
])
def test_units_are_converted(line, key, si):
    facts, problems = one(line)
    assert not problems, problems
    assert (facts[0].key, facts[0].value) == (key, pytest.approx(si, rel=1e-4))


@pytest.mark.parametrize("line,why", [
    ("Rated torque: 12", "no unit"),
    ("Rated torque: 12 kg", "does not fit"),
    ("Weight: 1,25 kg", "unclear"),
    ("Backlash: 1-3 arcmin", "range"),
    ("Weight: 900000 kg", "plausible"),
    ("Rated torque: 12 nm", "no unit"),
])
def test_unclear_values_are_reported_not_guessed(line, why):
    facts, problems = one(line)
    assert not facts and why in problems[0].reason


def test_column_count_must_match():
    facts, problems = extract(["Model   A1   A2   A3\nWeight kg   1.0   2.0"])
    assert not facts and "2 values for 3" in problems[0].reason


def test_conflicting_pages_drop_the_value():
    facts, _ = extract(["Model: K1\nWeight: 2.0 kg", "Model: K1\nWeight: 2.5 kg"])
    got, notes = assemble(facts, "K1")
    assert "mass" not in got and "disagree" in notes[0]


def test_physics_catches_a_wrong_unit():
    good = "Model: M1\nRated torque: 1.27 Nm\nRated speed: 3000 rpm\nRated power: 400 W"
    assert assemble(extract([good])[0], "M1")[1] == []
    bad = good.replace("1.27 Nm", "1.27 kgf.m")
    assert "check the units" in assemble(extract([bad])[0], "M1")[1][0]


def test_prose_is_ignored():
    assert one("The weight of evidence from 3 kg samples")[0] == []


@pytest.mark.parametrize("row", ["Weight kg   1,25", "Weight kg   1,25   2,50", "Weight kg   1.2.3   4"])
def test_decimal_commas_never_become_two_columns(row):
    facts, problems = extract([f"Model   A1   A2\n{row}"])
    assert not facts and problems


def test_ratios_side_by_side_are_not_merged():
    facts, _ = extract(["Model   A1   A2   A3\nGear ratio   50   100   120"])
    assert [f.value for f in facts] == [50, 100, 120]
