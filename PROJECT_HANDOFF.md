# hipoa_web — Project Handoff

Consolidated handoff doc for resuming this project (via Claude or Codex) after a
break. This supersedes `Web_Handoff.md` as the up-to-date reference — that file
is kept as-is below it in the repo because it captures useful raw context from
an earlier session, but where the two disagree, **this document reflects the
corrected/current understanding** (confirmed with Warren on 2026-07-15).

---

## 1. What this project is

A Streamlit web app that lets kinesiology students at Laurentian University run
a guided, four-stage gait-analysis exercise on real hip osteoarthritis (Hip OA)
motion-capture data — without needing to install Python, libraries, or touch a
terminal. It's a browser-based redesign of a professor-provided PyQt5 desktop
tool that was hard to use for the assignment as originally structured.

**Target user:** kinesiology undergrads with little to no technical background.
**Deployer:** the professor, who hosts one instance and gives students a URL.

**Framing this correctly (important):** this is not meant as a drop-in,
one-to-one replacement for the professor's existing tool. It's a **conceptual
successor** Warren intends to eventually share with him — something the
professor can adopt, adapt, or build further on for future course iterations,
not a mandate to replace what he already has.

### Pedagogical design philosophy — read this before touching any stage's UX

This is the single most important design intent behind the whole app, and it
should shape every UI/UX decision made in it, not just a nice-to-have:

The goal is explicitly **not** "press some buttons and paste the output into
your writeup." Warren's own experience in many of his classes is that the real
challenge of an assignment like this ends up being *figuring out the
software*, with almost no time left over for the actual biomechanics
reasoning the assignment was supposed to teach. This app is built to invert
that — minimize the software-literacy tax, maximize the time and cognitive
effort spent actually reasoning about the data.

Concretely, that means every step should be:
- **Intuitive to operate** — a student with minimal computer experience should
  never be blocked by *how* to interact with a control.
- **But not automated past the point of learning** — the student must still be
  the one making the actual judgment call and reaching the conclusion. The app
  should guide interaction, not perform the analysis for them.
- **Structured to avoid wasted, uninformed trial-and-error.** If a student
  doesn't yet understand a concept, the interface shouldn't let them flail
  through many wrong attempts before failing and having to restart — that
  wastes time on frustration, not learning.

The canonical example Warren gave for Stage 3 (trial exploration / gait-cycle
window selection): don't just show a raw waveform and a bare slider with no
framing. Instead, prompt the student directly, e.g. *"Take a look at these
waveforms and drag this slider to what you think a full gait cycle is. Pull
the slider until the shaded region covers a full gait cycle to continue."*
That framing does two things at once — it tells the student exactly how to
operate the control (drag the slider, watch the shaded region), while still
requiring them to actually understand and identify what a full gait cycle
looks like on a waveform themselves, rather than the app just picking one for
them.

**When reviewing or extending any stage**, ask: does this UI teach the
student *what to look for and why*, while still leaving *the actual decision*
to them? If a step could be completed correctly without the student
understanding the underlying biomechanics concept, or if a student could get
badly, silently lost trying to figure out the mechanics of the control itself,
that's a design smell worth revisiting — not just a UI polish issue.

---

## 2. Origin story

- Course: Clinical Biomechanics, Laurentian University.
- Assignment: analyze gait data for a patient with unilateral right hip OA who
  underwent Total Hip Arthroplasty (THA), comparing pre-op (M0) vs. 6-months
  post-op (M6) vs. an age-matched healthy control cohort (HEA).
- Warren did the assignment, got 20/20, and the professor's feedback ("way
  above and beyond... I'd love to hear more about how you did this... I would
  include it in future iterations") is what kicked off this whole project.
- The professor's own tool (`Project_Files/Hip_OA_Code.py`) is a PyQt5 app
  using `kineticstoolkit` + matplotlib. It only compares two C3D files at a
  time, doesn't normalize to gait-cycle percentage, and hardcodes body mass at
  70 kg. With 30-45 files per student and no averaging/normalization, students
  were spending most of their time file-wrangling instead of analyzing.
- Warren built a batch pipeline (`gait_analysis_pipeline.py`) directly on top
  of `kineticstoolkit` to extract right-foot gait cycles, time-normalize each
  to 101 points (0-100% of cycle), and average across all trials per session —
  producing overlaid mean ± SD waveforms for M0 vs M6 vs HEA instead of
  one-off snapshots.
- That became the analysis backbone for the graded report, then evolved into:
  a desktop GUI redesign concept (3-stage guided workflow, PyQt5) → and
  finally **this Streamlit web app**, so the professor can hand it to an
  entire class with zero setup.

Reference material for the original assignment now lives in
`hipoa_web/Project_Files/`: `Hip_OA_Assignment_Instructions.pdf`,
`RUBRIC_HIP_OA.pdf`, `Patient_Metadata.xlsx` / `Patient_Metadata_PDF.pdf`,
the professor's `Hip_OA_Code.py`, three reference papers, and raw Vicon
model/marker files (`HOA015.mp`, `HOA015.vsk`, `PlugInGait.mkr`).

---

## 3. Stack decision (resolved)

`Web_Handoff.md` (an earlier session's notes) recommended a **FastAPI + HTML/JS**
architecture. **That was deliberately superseded — the project moved to
Streamlit instead**, and the approved design spec
(`docs/superpowers/specs/2026-05-29-hipoa-web-app-design.md`) reflects this
final direction, not the FastAPI plan. Treat every FastAPI/HTML-JS-specific
detail in `Web_Handoff.md` §7/§10/§11 as historical context only, not a live
plan.

---

## 4. Current architecture

```
hipoa_web/
├── app.py                  # Main Streamlit app — all 4 stages, ~610 lines
├── drive_client.py         # Production Google Drive data source (not yet configured/usable — see §7)
├── local_client.py         # Dev-mode: reads real C3D files from a local folder
├── mock_drive.py           # Synthetic data generator (HOA01–HOA05) for dev without any C3D files
├── patient_index.py        # Patient ID validation (HOA##/HOA### regex) + control lookup
├── stage2_validation.py    # Pure-function gait-cycle window validation logic
├── figures.py               # Plotly figure builders (kinematics, kinetics, GRF, CoM)
├── metrics.py               # Discrete metrics table builder
├── gait_analysis_pipeline.py  # Core C3D processing engine (shared with the original assignment work)
├── tests/                   # pytest suite — one test file per module above
├── .streamlit/config.toml   # Dark theme, wide layout, upload size cap
├── requirements.txt
└── Project_Files/            # Original assignment materials (see §2)
```

**Tech stack:** Python 3 (developed on 3.14 locally; design spec targets 3.11
for Streamlit Cloud compatibility), Streamlit, Plotly + kaleido, numpy/scipy,
`kineticstoolkit` + `ezc3d` for C3D reading, pandas, openpyxl.

**Three data-source modes**, toggled at the top of `app.py`:
```python
USE_MOCK  = False   # synthetic HOA01–HOA05 data via mock_drive.py
USE_LOCAL = True     # real C3D files via local_client.py  ← currently active
LOCAL_SPECS_DIR = '/Users/warren/Desktop/Laurentian/docs/superpowers/specs'
# both False        → production Google Drive via drive_client.py (not yet usable)
```

**The 4-stage student flow:**
1. **Load Data** — enter a patient ID (`HOA##`/`HOA###`), app looks up the
   paired control and OA side, loads M0/M6/HEA sessions.
2. **Identify the Affected Side** — student views L/R hip sagittal waveforms
   and must correctly guess which hip was operated on (pedagogical checkpoint,
   `app.py:220-309`).
3. **Explore Trials** — student picks a trial/variable and positions a
   sliding window over one gait cycle; validated against real heel-strike
   events via `stage2_validation.validate_window()`.
4. **Full Analysis** — runs the full pipeline, renders 4 Plotly figures (Hip
   Kinematics, Hip Kinetics, GRF Comparison, CoM Trajectory), a downloadable
   metrics table, a reflection exercise, and a report-writing prompt.

---

## 5. The HOA015 vs HOA055 discrepancy (resolved)

`Web_Handoff.md` references the real graded-assignment patient as **HOA015**
(control **HEA164**). The Streamlit dev code (`local_client.py`) is hardcoded
to **HOA055** (control **HEA130**). These are two different things:

- **HOA015** = the original patient from Warren's actual graded assignment.
  Its `.mp`/`.vsk`/`.mkr` files are the ones preserved in `Project_Files/`.
- **HOA055** = a *different* single-patient folder Warren downloaded from the
  professor's private (auth-gated) shared Drive, renamed to follow the
  expected naming/folder convention, and hardcoded into `local_client.py`
  purely as **one test subject** to develop and exercise the Streamlit app
  against real (not synthetic) data. It may or may not be the same person as
  HOA015 — Warren isn't certain, and it doesn't matter functionally; it's a
  placeholder.
- **Planned fix (not yet built):** replace the hardcoded `HOA055` in
  `local_client.py`/`LOCAL_INDEX` with a dropdown UI so a student can select
  their actual assigned `HOA###` ID and have that populate the pipeline
  dynamically, once multi-patient data (or live Drive access) is available.

---

## 6. Current status: tested 2026-07-15, core flow confirmed working

Warren was explicitly unsure whether the app was bug-free before this handoff
doc was written. It's since been smoke-tested end-to-end (pytest + live
browser walkthrough via Playwright, local dev mode, `HOA055`/`HEA130` data).
Findings below — still not a full QA pass, but no longer an unknown.

**What was verified and works:**
- `pytest hipoa_web/tests/` — **37/37 tests pass**, no failures.
- App boots clean under `streamlit run app.py` — **zero browser console
  errors or warnings** throughout the whole session.
- **Stage 1 (Load Data):** entering `HOA055` correctly loads and validates
  all three sessions (M0 ✓, M6 ✓, HEA ✓), correctly resolves the paired
  control (`HEA130`) and displays patient metadata (sex, age, BMI, K-L grade)
  pulled from `Patient_Metadata.xlsx`.
- **Stage 1.5 (Identify Side):** displays L/R hip sagittal waveforms, requires
  an explicit selection, shows a confirmation step ("Your selection: Right
  Side") before a separate "Lock in my answer" commits it, then gives correct
  affirming feedback ("✓ Correct — the R side is the affected hip...") and
  correctly propagates the "Affected (R)" / "Unaffected (L)" labeling into
  later stages. This stage already reflects the intended pedagogical framing
  well (see the philosophy section above) — it's a good model for how the
  other stages should feel.
- **Stage 2 (Explore Trials):** loads per-trial waveforms with real heel-strike
  events overlaid as dashed markers, and the window-validation logic
  (`stage2_validation.validate_window`) gives genuinely graduated feedback
  rather than a flat right/wrong — confirmed both tiers live: a "not even
  close" hint ("look for where the waveform pattern starts to repeat") and a
  "close but not quite" hint ("try aligning the left edge... with one of the
  heel strike markers") once the slider was moved near a real strike event.
  This matches the "don't let students flail blindly" philosophy directly.

**What wasn't reached this session:** Stage 3/full analysis (the batch
pipeline, four Plotly figures, metrics table) was not exercised end-to-end.
Precisely landing the Stage 2 window slider on a valid heel-strike-aligned
position via scripted keyboard input (rather than a real mouse drag) proved
slow/imprecise enough that the session ran out of budget before advancing
past Stage 2. This is very likely a testing-tool limitation rather than a
real student UX issue — a human dragging with a mouse can eyeball the shaded
region against the waveform directly — but it's still untested, and **worth a
human doing one real click-through of Stage 3/4 before considering the app
production-ready.**

**One UX thing worth a second look regardless:** the Stage 2 slider currently
moves in fairly coarse steps via keyboard (~0.1s per arrow-key press on a
~7.9s-long trial). If any students navigate via keyboard rather than mouse
drag (accessibility, trackpad quirks, etc.), fine alignment against a heel
strike could be genuinely fiddly — worth keeping an eye on, though not
confirmed as an actual problem, just a possibility raised by how tedious it
was to test.

Before doing new feature work, a resuming session should still:
1. Do one live mouse-driven click-through of Stage 3/4 specifically, since
   that's the one part not covered by this pass.
2. Re-run `pytest hipoa_web/tests/` after any change — the current 37/37
   passing baseline is confirmed as of 2026-07-15.
3. Keep in mind the target user is a non-technical kinesiology student — UX
   robustness (clear errors, no silent failures, no assumed technical
   literacy) matters as much as correctness.

---

## 7. Known gaps before this can go to real students

- **No git repository exists anywhere in the `Laurentian` folder.** Nothing
  is version-controlled yet. This is the first blocker for migration.
- **Google Drive production mode is unconfigured.** `drive_client.py` expects
  `GDRIVE_ROOT_FOLDER_ID`/`GDRIVE_API_KEY` env vars that don't exist anywhere
  yet. The real production data source (professor's shared Drive folder tree)
  requires auth Warren already has access to, but it's not wired into the app.
- **No real `patient_index.csv`.** Only a single hardcoded entry
  (`HOA055` → `HEA130`) exists in `local_client.py`. A real multi-student
  deployment needs either this CSV populated from `Patient_Metadata.xlsx`, or
  the planned dropdown-driven ID selection (see §5) built out.
- **`Hip_OA_Code.py`, methodology docs, and `_v2`/`_v3` pipeline files:**
  `Web_Handoff.md` referenced `gait_methodology_v3.md`, `gait_methodology.docx`,
  `gait_analysis_pipeline_v2.py`, and `hip_oa_report_v3.md`/`.docx` as existing
  deliverables. Only `Hip_OA_Code.py` and the metadata files were found (now in
  `Project_Files/`). **The methodology docs, the report, and the v2 pipeline
  script were not found anywhere in the Laurentian folder** — they may exist
  in the professor email thread, iCloud, or another drive, or may simply not
  have been saved as standalone files. Worth tracking down if you want the
  full methodology writeup preserved, but not a blocker for the web app itself.
- **`build.yml`** (top-level `Laurentian/` folder, also duplicated in
  `Project_Files/`) is a PyInstaller CI workflow for the **old PyQt5 desktop
  app** (`New_GUI_Version.py`/`Grenier_App.py`), not for `hipoa_web`. Don't
  confuse it with a deployment pipeline for the Streamlit app.
- **Real patient motion-capture data currently lives under a `docs/` folder**
  (`docs/superpowers/specs/`) and is read directly by `local_client.py` via a
  hardcoded absolute path. This needs to be excluded from any public repo
  before migration (see §8).

---

## 8. Migration plan considerations

Goal (per Warren, 2026-07-15): get this into a real repo — most likely
**GitHub** — so it can be worked on with the **Codex app** as well as CLI
agents, since this is a UI-heavy project that benefits from that tool's
interface beyond a terminal-only workflow. Not fully decided yet whether
GitHub or another option, but GitHub is the leading choice and also matches
the approved design spec's deployment plan (Streamlit Community Cloud, which
requires a GitHub-hosted repo anyway).

Things to decide/do before or during migration:
- **Public vs. private repo.** Streamlit Community Cloud's free tier expects
  a public GitHub repo. This project currently reads **real patient
  motion-capture data** (`docs/superpowers/specs/`, `Project_Files/HOA015.*`)
  — this should either be `.gitignore`d entirely, moved to a private
  data source, or the repo should be private if any real patient data is
  ever committed.
- **Clean up before first commit:** `venv/`, `__pycache__/`, `.pytest_cache/`,
  `.DS_Store` should all be gitignored, not committed.
- **`git init` + first commit** hasn't happened yet — this is step zero.
- Decide whether the mock data path (`USE_MOCK=True`, `mock_drive.py`,
  synthetic HOA01–HOA05) becomes the default for anyone without Drive
  credentials, so the repo is usable/demoable without real patient data at all.

---

## 9. Suggested next steps (in order)

1. Manually re-test all 4 stages locally and log actual bugs found (§6).
2. `git init` in `hipoa_web/` (or a clean copy of it), add a `.gitignore`
   (venv, pycache, pytest cache, .DS_Store, any real patient data paths).
3. Decide public/private repo and where real patient data will live going
   forward (out of the repo entirely, most likely).
4. Push to GitHub, connect Codex/Claude to the repo for continued work.
5. Circle back to Google Drive production wiring + the patient-ID dropdown
   (§5, §7) once the core app is verified stable.
6. Optionally track down the missing methodology/report docs (§7) if you want
   them preserved alongside the code.

---

## Appendix: technical gotchas worth preserving (from earlier session notes)

These are specific, easy-to-relose details confirmed against real files —
kept here so they don't get rediscovered the hard way:

- **`.mp` files are plain text, NOT XML**, format `$ParameterName = value`,
  CRLF line endings. An XML parser won't error on them, it'll just silently
  return nothing and the app falls back to a wrong default body mass with no
  warning. Use a regex parser with `[$]` (not `\$` — the escaped form fails
  silently on these files):
  ```python
  pattern = re.compile(r'^[$](\w+)\s*=\s*(.+)')
  ```
  Try `Bodymass`/`BodyMass`/`bodymass` capitalizations — Vicon isn't
  consistent across versions.
- **`.vsk`/`.mkr` files** don't need parsing — accept them silently in any
  upload/folder handling, don't error on non-C3D files.
- C3D reading: `ktk.read_c3d(filepath, convert_point_unit=False)` —
  the `convert_point_unit=False` flag matters, omitting it rescales the data.
- Gait events (`points.events`) have `.name`/`.time` but no side designation —
  side is determined by comparing left/right heel marker vertical position at
  each event time.
- Units: joint angles in degrees (ready to use), joint moments in **N.mm/kg**
  (divide by 1000 for N.m/kg), joint powers in W/kg, GRF as %BW, CoM in mm
  (zero-center per session for oscillation plots).
- The affected side in all real patient data so far is the **right** hip.

---

## 10. Cloud beta update (2026-07-20; supersedes §§7–9 where inconsistent)

- The project is now a GitHub repository at `Munchma/hipoa_web`.
- GitHub Pages was unpublished and its publishing source was set to `None`;
  this Python application will instead use Streamlit Community Cloud.
- The completed teaching flow has been manually exercised through the analysis
  package, metric guide, PNG downloads, DOCX export, and CSV export.
- The automated baseline is now **52 passing tests**.
- The representative public research dataset for HOA015 and matched control
  HEA164 is bundled under `data/Patient+Healthy Files` (about 68.44 MB total),
  with `Patient_Metadata.xlsx` retained under `data/`.
- The app defaults to the bundled cross-platform data path. Local developers
  can override it with `HIPOA_LOCAL_DATA_DIR` without editing source code.
- A repository-path processing check produced 30 HOA015 M0 cycles, 34 HOA015
  M6 cycles, and 42 HEA164 cycles without accessing the original OneDrive
  folder.
- Streamlit is pinned to `1.59.2`; select **Python 3.12** in Community Cloud.
- Kaleido is pinned to `0.2.1` for self-contained PNG rendering in the beta.
  Plotly reports deprecation warnings for this legacy renderer, so moving to a
  current Kaleido plus an explicit cloud Chromium dependency is a future
  maintenance item, not a beta blocker.
- Before expanding beyond the current professor-facing beta, add the precise
  originating dataset citation and redistribution statement to
  `data/README.md`.
- Publishing is locally prepared but requires GitHub CLI (`gh`) to complete the
  controlled branch/commit/push workflow from this machine.

---

## 11. Expanded beta catalogue (2026-07-20)

- Stage 1 now uses independent **Hip OA patient** and **Healthy control**
  dropdowns rather than a hardwired patient-to-control pairing.
- Bundled selections are HOA015, HOA046, HEA123, and HEA164. All four possible
  HOA/HEA folder combinations were verified.
- `Metadata_NEW.xlsx` supersedes the earlier partial metadata workbook and is
  bundled as `data/Patient_Metadata.xlsx`.
- HOA046 metadata: operated side R, female, age 60, body mass 56 kg, height
  1600 mm at M0, BMI 21.9, KL grade 3.
- HEA123 metadata: male, age 60, body mass 91 kg, height 1740 mm, BMI 30.1.
- Dataset processing verified 45 HOA046 M0 cycles, 80 HOA046 M6 cycles, and 56
  HEA123 cycles. Stage 1.5 also produced both side waveforms from HOA046.
- Stage 1.5 selects the first available M0 C3D instead of assuming `gait01.c3d`;
  HOA046 begins at `gait03.c3d`.
- Automated baseline: **54 passing tests**.
