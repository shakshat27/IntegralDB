# Changelog

## Unreleased: datasheet to simulation (24 December 2026)

**Look at this first** (no AI model needed):

```powershell
.venv\Scripts\integraldb demo
.venv\Scripts\integraldb simready data\demo-datasheet\nordic_gx_gear_units.pdf --part GX-17
```

Or run `integraldb ui` and choose **Datasheet to simulation**.

The command writes `data\simready\GX-17.xml`, a joint you can load in MuJoCo, and `GX-17.sources.json`, which gives the page and printed line behind every number.

**New**
- `integraldb simready`: reads 15 kinds of physical value (mass, torque, inertia, gear ratio, backlash, friction and others) from a PDF or a folder and converts the units to SI.
- The same in the web app, with a download button.
- Nothing is guessed. A value with no unit, the wrong kind of unit, a range, a decimal comma or a column that doesn't line up is listed with the reason and not used.
- Values are checked against each other: torque x speed against power, inertia against mass and size, and different numbers for the same part on two pages.
- What the datasheet doesn't print is listed as missing in the simulation file.
- README reorganised so that starting the app comes first; design notes moved to `docs/details.md`.

**How it was tested**
- 153 tests pass and the question-answering eval is still 10/10.
- The exported joint was run in MuJoCo: its spin-up time is within 2% of the value calculated by hand from the datasheet numbers.

**Not proven yet**
- Only tried on invented datasheets. Real catalogues have messier tables, so expect more "not used" lines.
- It reads English quantity names, and tables with one part per column.
- The printed inertia is taken as seen at the gearbox input. Use `--inertia-side output` if the datasheet says otherwise.
- The body is a solid cylinder, not the real shape.
- Backlash and stiffness are read and kept in the sources file, but not simulated.
