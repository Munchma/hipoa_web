# Web_Handoff

Project handoff document for Claude Code — gait analysis web application.
This document captures the full context of a project that started as a university
assignment and evolved into a software redesign proposal. Read it before writing
any code. Everything here was worked out in a prior conversation and Claude Code
needs this context to continue without losing what was already established.

---

## 1. Course context and the original assignment

This project comes from a Clinical Biomechanics course at Laurentian University.
The assignment asked students to analyze gait data from a patient with unilateral
right hip osteoarthritis (OA) who underwent Total Hip Arthroplasty (THA). The
patient was assessed at two time points: M0 (one month before surgery) and M6
(six months post-surgery). An age-matched healthy control cohort (HEA) served
as the normative reference throughout.

The three clinical questions the assignment was built around:

1. To what extent did THA mechanically restore normal gait dynamics at 6 months?
2. Are there persistent compensatory biomechanical strategies that require targeted
   physical therapy?
3. Are kinesiologists authorized to provide the required post-surgical interventions,
   and does this case involve any restricted Controlled Acts under Ontario legislation?

The deliverable was a 3-5 page clinical report (not counting figures) with four
sections: hypothesis and methodology, results with time-normalized overlay figures,
clinical discussion addressing the three questions above, and a rehabilitation
recommendation grounded in the M6 kinematic and kinetic deficits.

The rubric had four criteria: hypothesis and methodology rationale (20%), data
curation and presentation (16%), clinical discussion and deductive analysis (32%),
and rehabilitation recommendations and professional scope (26%). The paper received
a perfect score of 20/20, with the professor noting the work went "way above and
beyond" what the assignment required.

---

## 2. The data provided

The professor distributed data through a shared Google Drive folder. The full
dataset included:

- C3D motion capture files for the patient across two sessions (M0 and M6)
  and for the healthy control cohort (HEA)
- Vicon model parameter files (.mp) for each session containing subject
  anthropometrics
- Vicon skeleton files (.vsk) and marker set files (.mkr) used during original
  data capture
- A Patient_Metadata.xlsx spreadsheet with clinical and demographic information
  across the full patient pool

The actual file counts used in this analysis:
- M0 session: 14 trials (gait01 through gait15, gait05 absent as a rejected trial)
- M6 session: 13 trials (gait01 through gait14, gait05 excluded)
- HEA session: 16 trials (gait03 through gait18)

Patient body mass was 73.5 kg for both M0 and M6, confirmed from the .mp file.
HEA subject mass was 72 kg. Both subjects were 167 cm tall.

The C3D files were produced by Vicon Nexus using the Plug-in-Gait full-body
marker set. By the time the files were exported, all inverse dynamics calculations
had already been run. The files contain fully processed outputs: joint angles in
degrees, joint moments in N.mm/kg (requiring division by 1000 to convert to
N.m/kg), joint powers in W/kg, normalized GRF as a percentage of body weight,
and Centre of Mass position in mm. No raw marker processing is needed.

---

## 3. The professor's software and its limitations

The professor provided a PyQt5 desktop application called Hip_OA_Code.py. It
uses kineticstoolkit to read C3D files and matplotlib with a Qt5Agg backend for
plotting. The app accepts two C3D files at a time (labeled Pre / Group A and
Post / Group B) and generates side-by-side comparison plots across joint angles,
moments, forces, powers, COP trajectory, and CoM traces.

The application has a single GaitDashboard class as its main widget. It does
not normalize to gait cycle percentage. It plots data in absolute seconds from
the first detected heel strike. Body mass for GRF normalization is hardcoded at
70 kg and cannot be changed by the user without editing the source code.

The core limitation is the one-to-one file structure. Students were given
somewhere between 30 and 45 C3D files across three session types and had no
clear way to compare them systematically. With the professor's app, comparing
M0 against M6 against HEA required loading one M0 file, one M6 file, looking
at the output, then swapping in a different pair and repeating. With no
normalization for gait cycle percentage and no averaging across trials, students
were essentially looking at individual snapshots of a person walking and trying
to draw population-level conclusions from them.

The practical result was that students got overwhelmed and either picked files
arbitrarily or spent most of their time managing files rather than doing analysis.
The pedagogical intent of the tool, which was to let students visually explore
the gait data, was reasonable. The implementation made it difficult to actually
use for the assignment as stated.

---

## 4. What was built as a workaround

Rather than using the professor's GUI for the main analysis, the kineticstoolkit
library that powers his app was used directly to build a batch processing pipeline.
The pipeline reads every C3D file in a session folder, extracts individual
right-foot gait cycles from each one, time-normalizes every cycle to 101 data
points representing 0-100% of the gait cycle, and averages across all cycles
within a session. Running that process for M0, M6, and HEA separately produces
three mean waveforms with standard deviation bands that can be overlaid directly.

Right-foot gait cycles are identified by comparing the vertical (Z-axis) position
of the left and right heel markers at the moment of each foot strike event.
Whichever heel is lower is the one making contact. Consecutive right-foot strikes
define the boundaries of each gait cycle.

The pipeline extracted and processed:
- RHipAngles, LHipAngles (joint angles in degrees, three planes each)
- RKneeAngles, LKneeAngles
- RAnkleAngles, LAnkleAngles
- RHipMoment, LHipMoment (moments in N.mm/kg, converted to N.m/kg by dividing by 1000)
- RKneeMoment, LKneeMoment
- RHipPower, LHipPower (W/kg)
- RNormalisedGRF, LNormalisedGRF (% body weight)
- CentreOfMass (mm, three components)

The pipeline produced four figures for the report:
- Figure 1: Right hip kinematics across sagittal, frontal, and transverse planes
- Figure 2: Right hip kinetics (sagittal and frontal moments plus hip power)
- Figure 3: Bilateral normalised GRF comparing right (affected) and left (unaffected) limbs
- Figure 4: Centre of Mass vertical oscillation (zero-centred per session)

The professor's GUI was used separately to generate single-trial comparisons that
went into an appendix, demonstrating that the individual trial trends matched the
averaged figures. The appendix included eight plots covering M0-vs-M6 and M0-vs-HEA
comparisons for kinematics, kinetics, GRF, and CoM.

Key clinical findings from the analysis:
- Right hip extension deficit: healthy controls reach -23.5 degrees, patient only reached
  -5.9 degrees at M0 and -9.3 degrees at M6 (14.1-degree gap remaining)
- Compensatory swing-phase hyperflex: peak flexion increased from 24.6 to 28.7 degrees
  post-surgery, moving further from the healthy value of 19.2 degrees
- Hip abduction moment: dropped from 0.449 N.m/kg at M0 to 0.312 N.m/kg at M6,
  while healthy controls produce 1.043 N.m/kg. The deficit worsened post-surgery.
- Vertical GRF symmetry improved (12.5% symmetry index at M0 to 2.2% at M6)
- CoM vertical oscillation recovered from 27.5 mm to 30.5 mm, nearly matching
  the healthy 31.6 mm

---

## 5. The professor's response and what he asked for

After receiving a perfect score, the professor sent the following feedback:

"Warren - Wow!! you went way above and beyond. Fantastic! This is exactly where
the assignment needs to go. I'd love to hear more about how you did this. If you
are willing to share your code (if you used any) I would include it in future
iterations. I'll most likely do something similar next year anyway but since
you've already done it.... Exceptional work."

This prompted a second phase of work: building a methodology handoff package to
send back to the professor explaining the approach and providing the pipeline code
in a form he could distribute to future students.

Two versions of the methodology document and pipeline script were produced. The
simpler version (V1/original pipeline) was chosen for the immediate handoff to
the professor, keeping body mass hardcoded for clarity. The more capable version
(V2/V3 pipeline) auto-detects body mass from .mp files and reads metadata from
.xlsx files, and is being held for future development.

The methodology document exists at gait_methodology_v3.md. The pipeline script
for sharing with the professor is gait_analysis_pipeline.py (the simpler version).
The updated pipeline with auto-detection is gait_analysis_pipeline_v2.py.

---

## 6. The desktop GUI redesign concept

While preparing the professor handoff, a redesigned version of the GUI was
sketched out. The core idea was to take the professor's one-to-one file viewer
and replace it with a three-stage guided workflow that would actually match what
the assignment asks students to do.

The architecture was designed as a QMainWindow with a QStackedWidget holding
three stage pages, a header bar showing which stage the student is on, and a
footer with Back / Continue navigation. A single SessionModel object is
instantiated at startup and passed by reference into all three page widgets.
Nothing lives in the widgets themselves except display state.

Stage 1 (IntakeWidget): folder intake for all three sessions simultaneously.
Three drop zones accept session folders. Each zone validates C3D files, reads
the .mp file for body mass, and shows file counts. The Continue button is
disabled until all three sessions pass validation.

Stage 2 (ExplorationWidget): single-trial browsing with gait cycle selection.
Students can pick a session, pick a trial, pick a variable, and view the raw
time-series plot. A SpanSelector widget lets them highlight a region, which
snaps to the nearest heel-strike events to define a clean gait cycle. The
confirmed cycle is stored in the model and shown as a dotted overlay in Stage 3.

Stage 3 (BatchWidget): full batch processing across all sessions. Runs the
same time-normalization and averaging logic as the pipeline, shows a progress
bar and live log during processing, then displays the four averaged overlay
figures in a QTabWidget alongside a colour-coded metrics table.

All processing runs in QThread workers. No direct widget manipulation from
worker threads. Signals carry results back to the main thread.

This desktop version was substantially built in a separate Claude Code session.
The design decisions made there should be carried forward into the web version
rather than relitigated. Specifically: the SessionModel data structure, the
three-stage flow, the SpanSelector cycle selection approach, and the snap-to-event
logic are all settled decisions.

---

## 7. Why a web app makes more sense

The desktop application requires each student to install Python, install five
libraries via pip, download the project folder, and run a script from a terminal.
That is a manageable setup for technically comfortable students but creates
real friction for a class full of kinesiology undergraduates who have never
opened a terminal.

A web application removes every one of those steps. The professor hosts it once,
gives students a URL, and every student in every future iteration of the course
gets the same experience without any setup. Updates to the app, bug fixes, and
new features deploy instantly without requiring students to re-download anything.

The file upload approach in a web context does introduce new considerations.
C3D files can be 2-5 MB each, and a full session folder of 16 trials is
potentially 50-80 MB. That is manageable with a reasonable upload limit, but
the architecture needs to account for it. Sessions should be processed server-side
and results returned as downloadable files rather than trying to render everything
in-browser.

The recommended stack is a Python backend using FastAPI (cleaner than Flask for
async file handling) with a simple HTML/JS frontend. The processing logic in
gait_analysis_pipeline.py can be imported directly as a module with no changes.
The backend handles file reception, processing, and figure generation. The
frontend handles the three-stage UI flow.

The three-stage structure carries over exactly from the desktop design. Stage 1
is file upload and validation. Stage 2 is single-trial exploration (which in a
web context means server-side rendering of an interactive matplotlib figure via
a canvas element or a lightweight library like Plotly). Stage 3 is batch
processing triggered by a button, with server-sent events or polling used to
show progress, and downloadable results at the end.

---

## 8. Critical technical details for implementation

### .mp file format

The .mp files are plain text, one parameter per line, in the format:
`$ParameterName = value`
They use Windows-style CRLF line endings. They are NOT XML.

An architecture document produced during the desktop build incorrectly stated
that these files are XML and suggested using xml.etree.ElementTree to parse them.
Do not do this. An XML parser on these files does not throw an exception, it
simply returns nothing, and the app would silently fall back to a default body
mass on every file with no indication anything went wrong.

The correct parser, confirmed working against both HOA015.mp and HEA164.mp:

```python
import re

def parse_mp_file(filepath):
    params = {}
    pattern = re.compile(r'^[$](\w+)\s*=\s*(.+)')
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            m = pattern.match(line.strip())
            if m:
                key = m.group(1)
                try:
                    params[key] = float(m.group(2).strip())
                except ValueError:
                    pass
    return params

def get_body_mass(params):
    return params.get('Bodymass') or params.get('BodyMass') or params.get('bodymass')
```

Note the character class `[$]` instead of `\$`. The escaped version `r'^\$...'`
fails silently on these files due to how Python's regex engine handles `\$`
in certain contexts. This was verified against actual files. HOA015.mp contains
112 parameters. HEA164.mp contains 112 parameters. Both parse correctly with
the pattern above.

The key lookup tries three capitalizations because Vicon is not always consistent
between software versions.

The full params dict contains much more than just body mass: bilateral leg lengths,
knee and ankle widths, tibial torsion, ASIS-to-trochanter distances, and all
computed joint centre offsets. Store the complete dict in the session model.
Stage 1 displays only body mass, but the full set is available for a subject
anthropometrics display in Stage 2 without any additional file I/O.

### .vsk and .mkr files

These are Vicon pipeline files used during original data capture to build the
subject body model. They do not need to be read or parsed by the application.
Students may upload them as part of their session folder and the app should
accept them silently and ignore them. Do not error on non-C3D files in an
uploaded session folder.

### C3D file structure

C3D files are read with kineticstoolkit:

```python
data = ktk.read_c3d(filepath, convert_point_unit=False)
points = data['Points']
```

The `convert_point_unit=False` flag is important. Without it, kineticstoolkit
applies a unit conversion that changes the scale of the data.

Gait events are stored in `points.events` as objects with `.name` and `.time`
attributes. Event names are `'Foot Strike'` and `'Foot Off'` with no side
designation. Side is determined by comparing heel marker vertical positions
at each event time (see pipeline code for implementation).

The affected side is the right hip throughout all patient data. The right hip
is the side that underwent THA.

### Unit conventions in C3D files

- Joint angles: degrees, ready to use
- Joint moments: N.mm/kg, divide by 1000 to get N.m/kg before display
- Joint powers: W/kg, ready to use
- NormalisedGRF: percent body weight (%BW), ready to use
- CentreOfMass: mm, zero-centre per session for oscillation plots

### Session identification

M0 = pre-operative (patient, 1 month before THA)
M6 = post-operative (patient, 6 months after THA)
HEA = healthy asymptomatic control cohort

The patient ID is HOA015. The healthy control ID is HEA164. Each session folder
contains a .mp file named after the subject ID.

---

## 9. Files produced during this project

All of these exist and should be referenced or imported rather than rewritten:

`gait_analysis_pipeline.py` — the core batch processing pipeline. Contains
`process_file()`, `process_dataset()`, `time_normalize()`, `identify_foot()`,
`generate_figures()`, and `print_discrete_metrics()`. Import this as a module
into the web backend rather than duplicating the logic.

`gait_analysis_pipeline_v2.py` — updated version with automatic .mp parsing
for body mass and metadata .xlsx reading. Use this for the web app backend
since it handles multi-patient deployments correctly.

`gait_methodology_v3.md` — the plain-English methodology explanation written
for the professor, explaining what the pipeline does and why.

`gait_methodology.docx` — formal version of the same document.

`hip_oa_report_v3.docx` and `hip_oa_report_v3.md` — the final submitted
report that received the perfect score. The writing style guidelines
(human-writing-style SKILL.md) apply to all written work in this project.

---

## 10. What the web app needs to do

This is not a from-scratch redesign. The desktop GUI built in Claude Code
establishes all the design decisions. The web app is a port of that concept
to a browser-based delivery mechanism.

The three-stage flow carries over exactly:

Stage 1: Students upload three folders (or zip files, one per session).
The server validates each folder for C3D files, extracts body mass from any
.mp file found, and returns a validation summary. The student sees file counts
and extracted body mass for each session before proceeding.

Stage 2: Single-trial exploration. Students pick a session, pick a trial from
that session's file list, pick a variable, and get a plot rendered server-side.
The cycle selection feature (SpanSelector + snap-to-nearest-strike) is
the most technically involved part of this stage. In a web context this
probably means an interactive Plotly figure with a selection callback rather
than matplotlib's SpanSelector, since SpanSelector requires a live matplotlib
canvas. The snap logic itself is unchanged.

Stage 3: Batch processing. The server runs process_dataset() on all three
sessions, generates the four figures, computes the discrete metrics table,
and makes everything available for download. A progress indicator using
server-sent events shows processing status while the server works.

The professor is the one deploying this. Students are the ones using it.
Design for the student experience — minimum steps between "I have my files"
and "I have my figures and metrics table."

---

## 11. What is left to build

The desktop GUI was built in a separate Claude Code session. Check its current
state before starting on the web version, because some of the processing logic
there may be directly reusable.

For the web app specifically:

1. FastAPI backend with endpoints for file upload, validation, single-trial
   rendering, and batch processing
2. File session management: uploaded files need to persist on the server
   long enough to be processed, with cleanup after the session ends
3. Stage 1 UI: three upload zones with validation feedback
4. Stage 2 UI: Plotly-based interactive single-trial viewer with cycle
   selection, rendered server-side or client-side depending on file sizes
5. Stage 3 UI: batch trigger button, progress indicator, results display
   with four figure tabs and a metrics table, export/download buttons
6. .mp parser integration: use the verified parser from section 8 above,
   not any XML-based alternative
7. Error handling throughout: bad files, missing .mp files, files with no
   gait events, sessions with zero extractable cycles

The processing logic in gait_analysis_pipeline_v2.py does not need to change.
Import it. Do not rewrite it.
