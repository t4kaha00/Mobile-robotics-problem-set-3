# AGENTS.md

## Repo purpose
Assignment 3 (PS3) for Introduction to Mobile Robotics: a single student Jupyter notebook (`PS3_Planning_Navigation_IRSIM_Student.ipynb`) plus supplied support code, world maps, and the assignment PDF. All work goes in the notebook.

## Key files
- `PS3_Planning_Navigation_IRSIM_Student.ipynb` — the deliverable. Fill every `TODO: STUDENT IMPLEMENTATION` block and every `> **Your answer:**` cell.
- `ps3_irsim_support.py` — supplied, not assessed. Provides map, conversions, collision checks, plotting, and `run_closed_loop` (IR-SIM adapter with a kinematic fallback). Do not edit.
- `ps3_world.yaml` / `ps3_world_unmapped.yaml` — IR-SIM worlds. Must stay axis-aligned rectangles; `KNOWN_RECTANGLES` in the support module is parsed from `ps3_world.yaml` and must match it. Do not change obstacle geometry, robot limits, or `step_time: 0.1` (mirrored in `sup.DT`, `ROBOT_RADIUS`, `V_MAX`, etc.).
- `PS3_Planning_Navigation_IRSIM_Student.pdf` — written questions / specification.

## Environment
- Need Python >= 3.10 with `numpy`, `matplotlib`, `pyyaml`, and `irsim==2.11.0` (exact version is asserted if importable).
- The default `python` on this machine currently lacks `irsim`/`jupyter`; the notebook still runs with the support module's fallback simulator, but results differ slightly from IR-SIM. Install the real packages before trusting closed-loop numbers.
- On Windows console here, printing notebook text can hit cp1252 encoding errors; use `python -X utf8`.

## Working rules
- No test framework: verification is the inline self-check cells (e.g., `TEST_GRID` unit tests, `assert`s in each section). After edits, restart kernel and run all cells top-to-bottom; submission requires all plots/tables visible.
- Supplied checks expect exact constants/behaviour from docstrings: `R_INFL = 0.35`, 8-connected grid with corner-cut rule (both side cells free), `inflate_obstacles` probe disc = 37 cells, Lecture 8 example `(2, 4, 8, 1)`, etc.
- Reproducibility matters: `rrt`/`rrt_star` must call `rng.random()` then `rng.uniform(low, high, size=2)` in that exact order; fixed `SEED = 7` and seeds 0–9 are used.
- Closed-loop sections must not depend on 1B/2B-I results: 3B and 2B-II use supplied `REFERENCE_PATH`.
- Expected reference numbers to sanity-check against: grid A* optimum ~20.73 m, `REFERENCE_PATH` length ~22.19 m. Planners may use only `heapq`/`math`/numpy; do not use external graph or IR-SIM planning libraries.
