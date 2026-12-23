import json

import pytest
from fpdf import FPDF

from integraldb.simready import build, parts_in, read_datasheets, spin_up_seconds, write

ROWS = ["Supplier: Invented Gears", "Model  |  GX-14  |  GX-17", "Gear ratio  |  50  |  100", "Rated torque [Nm]  |  5.4  |  16",
        "Peak torque [Nm]  |  18  |  54", "Moment of inertia [kg.cm^2]  |  0.033  |  0.079", "Starting torque [Nm]  |  0.4  |  0.9",
        "Weight [kg]  |  0.51  |  0.72", "Outer diameter [mm]  |  73  |  79", "Overall length [mm]  |  52  |  56"]


@pytest.fixture
def sheet(tmp_path):
    pdf = FPDF()
    pdf.set_font("Helvetica", size=10)
    pdf.add_page()
    pdf.cell(0, 6, "Cover page of an invented catalogue", new_x="LMARGIN", new_y="NEXT")
    pdf.add_page()
    for r in ROWS:
        pdf.cell(0, 6, r, new_x="LMARGIN", new_y="NEXT")
    path = tmp_path / "gears.pdf"
    pdf.output(str(path))
    return path


def test_every_number_points_to_its_page(sheet, tmp_path):
    (facts, problems), = read_datasheets(sheet).values()
    assert not problems and parts_in(facts) == ["GX-14", "GX-17"]
    p = build(facts, "GX-17", "gears.pdf")
    assert not p.missing and not p.notes
    x, j = write(p, tmp_path / "out")
    src = json.loads(j.read_text(encoding="utf-8"))
    assert {v["page"] for v in src["values"].values()} == {2}
    assert "0.72" in src["values"]["mass"]["line"]
    assert "0.079" in x.read_text(encoding="utf-8")


def test_simulated_spin_up_matches_the_datasheet_physics(sheet):
    mujoco = pytest.importorskip("mujoco")
    (facts, _), = read_datasheets(sheet).values()
    p = build(facts, "GX-17", "gears.pdf")
    m = mujoco.MjModel.from_xml_string(p.mjcf)
    m.opt.timestep = 1e-5
    d = mujoco.MjData(m)
    d.ctrl[0] = 54
    while d.qvel[0] < 5.0:
        mujoco.mj_step(m, d)
    assert d.time == pytest.approx(spin_up_seconds(p, 5.0), rel=0.02)


def test_missing_values_are_listed_not_invented():
    from integraldb.physical import extract
    p = build(extract(["Model: Z1\nRated torque: 2 Nm"])[0], "Z1", "z.pdf")
    assert any(s.startswith("inertia") for s in p.missing) and "armature=" not in p.mjcf
    assert "NOT PRINTED" in p.mjcf and any("placeholder" in n for n in p.notes)


def test_unknown_part_is_an_error(sheet):
    (facts, _), = read_datasheets(sheet).values()
    with pytest.raises(ValueError, match="no physical values"):
        build(facts, "NOPE", "gears.pdf")


def test_command_line(sheet, tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from integraldb.cli import app
    run = CliRunner()
    r = run.invoke(app, ["simready", str(sheet)])
    assert r.exit_code == 0 and "GX-14" in r.output and "GX-17" in r.output
    r = run.invoke(app, ["simready", str(sheet), "--part", "gx-14", "--out", str(tmp_path / "o")])
    assert r.exit_code == 0 and (tmp_path / "o" / "GX-14.xml").exists()
    assert run.invoke(app, ["simready", str(sheet), "--part", "nope"]).exit_code == 1
