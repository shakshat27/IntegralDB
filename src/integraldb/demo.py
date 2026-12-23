"""Synthetic supplier documents for the demo, tests and eval. All companies, parts and prices are invented.

They cover the cases that matter: a multi-page price list, the same supplier under two spellings,
the same part from two suppliers at different prices, spec sheets, and an image-only (scanned) PDF.
"""

from __future__ import annotations

import random
from pathlib import Path

from fpdf import FPDF
from PIL import Image, ImageDraw

ACME = "Acme Fasteners Pvt. Ltd."
ACME_ALT = "ACME FASTENERS PRIVATE LIMITED"
BOLT = "Bolt Brothers Ltd"
NORDIC = "Nordic Motion GmbH"
RHEIN = "Rhein Schrauben GmbH"


def _pdf() -> FPDF:
    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_font("Helvetica", size=10)
    return pdf


def _lines(pdf: FPDF, lines: list[str]) -> None:
    for ln in lines:
        pdf.cell(0, 6, ln, new_x="LMARGIN", new_y="NEXT")


def _price_list(path: Path, supplier: str, title: str, rows: list[tuple], per_page: int = 18) -> None:
    pdf = _pdf()
    for start in range(0, len(rows), per_page):
        pdf.add_page()
        _lines(pdf, [f"Supplier: {supplier}", title, "Prices exclude GST. Valid until 31 March 2027.", "",
                     "SKU | Description | Unit price | Currency | Unit | MOQ"])
        _lines(pdf, [f"{sku} | {desc} | {price:.2f} | {cur} | {unit} | {moq}"
                     for sku, desc, price, cur, unit, moq in rows[start:start + per_page]])
    pdf.output(str(path))


def _spec_sheet(path: Path, supplier: str, product: str, intro: str, specs: list[tuple[str, str]], notes: list[str]) -> None:
    pdf = _pdf()
    pdf.add_page()
    _lines(pdf, [f"Supplier: {supplier}", f"Product: {product}", "", intro, ""])
    _lines(pdf, [f"{k}: {v}" for k, v in specs])
    _lines(pdf, ["", *notes])
    pdf.output(str(path))


def _scanned(path: Path, tmp: Path) -> None:
    img = Image.new("RGB", (1240, 1754), "white")
    d = ImageDraw.Draw(img)
    for i, t in enumerate(["Supplier: Old Scan Industries", "Product: Legacy relay LR-9",
                           "Coil voltage: 24 V DC", "(this page is an image: no text layer)"]):
        d.text((100, 100 + 40 * i), t, fill="black")
    img.save(tmp)
    pdf = FPDF(format="A4")
    pdf.add_page()
    pdf.image(str(tmp), x=0, y=0, w=210)
    pdf.output(str(path))
    tmp.unlink(missing_ok=True)


def make_demo_docs(root: str | Path, seed: int = 7) -> Path:
    root = Path(root)
    (root / "pricing").mkdir(parents=True, exist_ok=True)
    (root / "specs").mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    acme = [
        ("AF-HB-0830", "Hex bolt M8 x 30 mm, zinc plated, grade 8.8", 12.50, "INR", "piece", 100),
        ("AF-HB-0630", "Hex bolt M6 x 30 mm, zinc plated, grade 8.8", 7.80, "INR", "piece", 100),
        ("AF-HB-1040", "Hex bolt M10 x 40 mm, zinc plated, grade 8.8", 19.90, "INR", "piece", 100),
        ("AF-NN-08", "Nyloc nut M8, stainless steel A2", 4.20, "INR", "piece", 200),
        ("AF-WS-08", "Flat washer M8, stainless steel A2", 1.10, "INR", "piece", 500),
    ]
    sizes = [3, 4, 5, 6, 8, 10, 12]
    for i in range(36):     # filler rows so the price list spans several pages
        m = rng.choice(sizes)
        acme.append((f"AF-SC-{m:02d}{i:02d}", f"Socket cap screw M{m} x {rng.choice([10, 16, 20, 25])} mm, black oxide",
                     round(rng.uniform(3, 25), 2), "INR", "piece", rng.choice([100, 200, 500])))
    _price_list(root / "pricing" / "acme_fasteners_pricelist_2026.pdf", ACME, "Price list 2026", acme)

    _price_list(root / "pricing" / "acme_bearings_addendum.pdf", ACME_ALT, "Bearings addendum, Q1 2027", [
        ("KX-220", "Deep groove ball bearing KX-220, 20 x 47 x 14 mm", 245.00, "INR", "piece", 50),
        ("KX-230", "Deep groove ball bearing KX-230, 30 x 62 x 16 mm", 318.00, "INR", "piece", 50),
    ])

    _price_list(root / "pricing" / "bolt_brothers_quote_q4.pdf", BOLT, "Quotation Q4", [
        ("BB-830-Z", "Hex bolt M8 x 30 mm, zinc plated, grade 8.8", 11.20, "INR", "piece", 250),
        ("BB-1040-Z", "Hex bolt M10 x 40 mm, zinc plated, grade 8.8", 21.50, "INR", "piece", 250),
        ("BB-NN-8", "Nyloc nut M8, stainless steel A2", 3.95, "INR", "piece", 500),
    ])

    _price_list(root / "pricing" / "rhein_schrauben_angebot.pdf", RHEIN, "Angebot / quotation (EUR)", [
        ("RS-8x30-8.8", "Hex bolt M8 x 30 mm, zinc plated, grade 8.8", 0.14, "EUR", "piece", 1000),
    ])

    _spec_sheet(root / "specs" / "nordic_sd200_servo_drive.pdf", NORDIC, "SD200 servo drive",
                "Compact single-axis servo drive for 400 V three-phase supply.",
                [("Rated output power", "2.0 kW"), ("Rated torque", "6.4 Nm"), ("Peak torque", "19.2 Nm"),
                 ("Supply voltage", "380-480 V AC, 3-phase"), ("Fieldbus", "EtherCAT, PROFINET"),
                 ("Protection class", "IP20"), ("Safety", "STO SIL 3 / PL e")],
                ["Requires an external braking resistor above 1.5 kW continuous regeneration."])
    _spec_sheet(root / "specs" / "nordic_gx40_gripper.pdf", NORDIC, "GX40 parallel gripper",
                "Pneumatic two-finger parallel gripper for parts up to 2 kg.",
                [("Gripping force", "400 N at 6 bar"), ("Stroke per jaw", "20 mm"), ("Weight", "0.85 kg"),
                 ("Repeatability", "0.02 mm"), ("Operating pressure", "3-8 bar")],
                ["Fingers are not included."])
    _scanned(root / "specs" / "old_relay_scan.pdf", root / "specs" / "_scan.png")
    return root


def make_demo_datasheet(folder: str | Path) -> Path:
    """An invented gear unit catalogue page for `integraldb simready`. Kept apart from the eval documents."""
    path = Path(folder) / "nordic_gx_gear_units.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    _spec_sheet(path, NORDIC, "GX series",
                "Precision gear units. Invented values for the demo.",
                [],
                ["Model  |  GX-14  |  GX-17", "Gear ratio  |  50  |  100", "Rated torque [Nm]  |  5.4  |  16",
                 "Peak torque [Nm]  |  18  |  54", "Moment of inertia [kg.cm^2]  |  0.033  |  0.079",
                 "Starting torque [Nm]  |  0.4  |  0.9", "Weight [kg]  |  0.51  |  0.72",
                 "Outer diameter [mm]  |  73  |  79", "Overall length [mm]  |  52  |  56"])
    return path
