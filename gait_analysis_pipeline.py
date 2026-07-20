"""
gait_analysis_pipeline.py
─────────────────────────────────────────────────────────────────────────────
Batch gait analysis pipeline for Vicon Plug-in-Gait C3D data.

Reads all C3D files from three session folders (M0, M6, HEA), extracts
individual right-foot gait cycles from each file, time-normalizes every
cycle to 0-100% of the gait cycle, averages across all cycles per session,
and generates four publication-style overlay figures plus a discrete
metrics summary.

Requirements:
    pip install kineticstoolkit ezc3d numpy scipy matplotlib

Folder structure (place this script at the top level):

    hip_oa_project/
    ├── gait_analysis_pipeline.py    ← this file
    ├── data/
    │   ├── M0/                      ← pre-operative C3D files
    │   ├── M6/                      ← 6-month post-operative C3D files
    │   └── HEA/                     ← healthy control C3D files
    └── outputs/                     ← figures saved here automatically

Usage:
    python gait_analysis_pipeline.py
─────────────────────────────────────────────────────────────────────────────
"""

import os
import glob
import numpy as np
import matplotlib
matplotlib.use('Agg')   # non-interactive backend — works without a display
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import kineticstoolkit.lab as ktk
from scipy.interpolate import interp1d


# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# Edit these values to match your specific patient and healthy control cohort.
# Body mass is used to verify GRF normalization (Vicon already normalizes to BW,
# but having the value here makes the pipeline easy to audit).
# ─────────────────────────────────────────────────────────────────────────────

DATA_DIR    = 'data'
OUTPUT_DIR  = 'outputs'

# Body mass in kg — adjust per patient
MASS_PATIENT = 73.5   # used for M0 and M6 sessions
MASS_HEA     = 72.0   # healthy control subject

# Number of points per normalized gait cycle (101 = 0% to 100% inclusive)
N_POINTS = 101


# ─────────────────────────────────────────────────────────────────────────────
# VARIABLES TO EXTRACT
# These are the channel names as stored in the C3D files by Vicon Plug-in-Gait.
# Each contains X, Y, Z components representing the three anatomical planes.
# ─────────────────────────────────────────────────────────────────────────────

VARIABLES = [
    'RHipAngles',     # right hip joint angles (degrees)
    'LHipAngles',     # left hip joint angles
    'RKneeAngles',
    'LKneeAngles',
    'RAnkleAngles',
    'LAnkleAngles',
    'RHipMoment',     # right hip joint moments (stored in N.mm/kg — converted below)
    'LHipMoment',
    'RKneeMoment',
    'LKneeMoment',
    'RHipPower',      # right hip power (W/kg)
    'LHipPower',
    'RNormalisedGRF', # ground reaction force normalized to body weight (%BW)
    'LNormalisedGRF',
    'CentreOfMass',   # whole-body centre of mass position (mm)
]

# Moment channels are stored in N.mm/kg by Vicon — divide by 1000 to get N.m/kg
MOMENT_CHANNELS = {'RHipMoment', 'LHipMoment', 'RKneeMoment', 'LKneeMoment'}


def nanmean_std_without_empty_warnings(stacked):
    """Return NaN-aware mean/SD while preserving genuinely empty cells.

    GRF channels are expected to be entirely missing during some non-contact
    portions of the gait cycle. NumPy's nanmean/nanstd correctly return NaN for
    those cells but also emit warnings that look like processing failures.
    """
    stacked = np.asarray(stacked, dtype=float)
    counts = np.sum(~np.isnan(stacked), axis=0)
    mean = np.full(stacked.shape[1:], np.nan, dtype=float)
    np.divide(np.nansum(stacked, axis=0), counts, out=mean, where=counts > 0)

    squared_deviation = (stacked - mean) ** 2
    variance = np.full(stacked.shape[1:], np.nan, dtype=float)
    np.divide(np.nansum(squared_deviation, axis=0), counts,
              out=variance, where=counts > 0)
    return mean, np.sqrt(variance)

# Colour scheme for figures: green = healthy, red = pre-op, blue = post-op
COLOURS = {
    'HEA': '#2ca02c',
    'M0':  '#d62728',
    'M6':  '#1f77b4',
}


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: FOOT IDENTIFICATION
#
# Vicon labels all gait events as generic "Foot Strike" and "Foot Off" without
# specifying which foot. To extract right-foot cycles, we compare the vertical
# (Z-axis) position of the left and right heel markers at the moment of each
# event. Whichever heel is lower is the one making contact.
# ─────────────────────────────────────────────────────────────────────────────

def identify_foot(points, event_time):
    """
    Return 'R' or 'L' based on which heel marker is closest to the ground
    at the given event time.

    Parameters
    ----------
    points : kineticstoolkit TimeSeries
        Point data from a C3D file (contains RHEE and LHEE marker positions).
    event_time : float
        Time in seconds of the gait event to classify.

    Returns
    -------
    str
        'R' if the right heel is lower (or left heel data is unavailable),
        'L' otherwise.
    """
    idx = np.argmin(np.abs(points.time - event_time))

    r_z = points.data['RHEE'][idx, 2] if 'RHEE' in points.data else np.inf
    l_z = points.data['LHEE'][idx, 2] if 'LHEE' in points.data else np.inf

    return 'R' if r_z < l_z else 'L'


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: TIME NORMALIZATION
#
# Each gait cycle has a different duration depending on walking speed and stride
# length. Before averaging across cycles, every cycle is resampled to exactly
# N_POINTS (101) values using linear interpolation. This maps the start of each
# cycle to 0% and the end to 100%, making all cycles directly comparable.
# ─────────────────────────────────────────────────────────────────────────────

def time_normalize(segment, n=N_POINTS):
    """
    Resample a data segment to n evenly-spaced points using linear interpolation.

    Parameters
    ----------
    segment : np.ndarray, shape (T, cols)
        Raw data segment (T time samples, cols channels/planes).
    n : int
        Number of output points (default 101, representing 0-100%).

    Returns
    -------
    np.ndarray, shape (n, cols)
        Time-normalized data.
    """
    original_x = np.linspace(0.0, 1.0, len(segment))
    new_x      = np.linspace(0.0, 1.0, n)

    output = np.zeros((n, segment.shape[1]))
    for col in range(segment.shape[1]):
        output[:, col] = interp1d(
            original_x, segment[:, col], kind='linear'
        )(new_x)

    return output


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: SINGLE FILE PROCESSING
#
# For each C3D file, identify all right-foot gait cycles, extract the data
# segment between consecutive right-foot heel strikes, apply unit conversions,
# and time-normalize each cycle.
# ─────────────────────────────────────────────────────────────────────────────

def process_file(filepath):
    """
    Extract all right-foot gait cycles from a single C3D file.

    Parameters
    ----------
    filepath : str
        Full path to the C3D file.

    Returns
    -------
    dict
        Keys are variable names from VARIABLES. Values are lists of
        time-normalized arrays, one per extracted gait cycle.
        Returns an empty dict if the file cannot be read.
    """
    try:
        data   = ktk.read_c3d(filepath, convert_point_unit=False)
        points = data['Points']
    except Exception as e:
        print(f'    Could not read {os.path.basename(filepath)}: {e}')
        return {}

    # Sort all Foot Strike events chronologically and label each as R or L
    strikes = []
    for event in sorted(points.events, key=lambda ev: ev.time):
        if 'Strike' in event.name:
            foot = identify_foot(points, event.time)
            strikes.append((event.time, foot))

    # Keep only right-foot strike times
    right_strikes = [t for t, f in strikes if f == 'R']

    cycles = {var: [] for var in VARIABLES}

    # Each pair of consecutive right-foot strikes defines one gait cycle
    for i in range(len(right_strikes) - 1):
        t_start = right_strikes[i]
        t_end   = right_strikes[i + 1]

        mask = (points.time >= t_start) & (points.time <= t_end)
        if mask.sum() < 10:
            # Skip segments that are too short to be a real gait cycle
            continue

        for var in VARIABLES:
            if var not in points.data:
                continue

            segment = points.data[var][mask, :3].copy()   # X, Y, Z only

            # Convert moments from N.mm/kg to N.m/kg
            if var in MOMENT_CHANNELS:
                segment = segment / 1000.0

            cycles[var].append(time_normalize(segment))

    return cycles


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4: DATASET PROCESSING
#
# Loop through all C3D files in a session folder, collect all extracted gait
# cycles, and compute the mean and standard deviation across all cycles.
# ─────────────────────────────────────────────────────────────────────────────

def process_dataset(session_folder, label):
    """
    Process all C3D files in a folder and return pooled mean waveforms.

    Parameters
    ----------
    session_folder : str
        Path to the folder containing C3D files for this session.
    label : str
        Session label for display ('M0', 'M6', or 'HEA').

    Returns
    -------
    dict
        Keys are variable names. Values are dicts with keys:
        'mean'     : np.ndarray, shape (101, 3)   — mean waveform
        'sd'       : np.ndarray, shape (101, 3)   — standard deviation
        'n_cycles' : int                           — number of cycles pooled
    """
    print(f'\nProcessing {label}...')

    c3d_files = sorted(glob.glob(os.path.join(session_folder, '*.c3d')))
    if not c3d_files:
        print(f'  No C3D files found in {session_folder}')
        return {}

    all_cycles = {var: [] for var in VARIABLES}

    for filepath in c3d_files:
        fname  = os.path.basename(filepath)
        cycles = process_file(filepath)
        if not cycles:
            continue

        n_added = 0
        for var in VARIABLES:
            all_cycles[var].extend(cycles.get(var, []))
            n_added = max(n_added, len(cycles.get(var, [])))

        print(f'  {fname}: {n_added} right-foot cycles extracted')

    results = {}
    for var in VARIABLES:
        cycle_list = all_cycles[var]
        if not cycle_list:
            continue

        stacked = np.array(cycle_list)    # shape: (n_cycles, 101, 3)
        mean, sd = nanmean_std_without_empty_warnings(stacked)
        results[var] = {
            'mean':     mean,
            'sd':       sd,
            'n_cycles': len(cycle_list),
        }

    n_total = results.get('RHipAngles', {}).get('n_cycles', 0)
    print(f'  Total right-foot cycles pooled: {n_total}')

    return results


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5: FIGURE GENERATION
#
# Four overlay figures, each showing M0, M6, and HEA as mean waveforms with
# ±1 SD shaded bands across the 0-100% gait cycle.
# ─────────────────────────────────────────────────────────────────────────────

GC = np.linspace(0, 100, N_POINTS)   # gait cycle percentage axis


def plot_waveform(ax, dataset, var, col, session_label, alpha_band=0.20):
    """
    Plot a mean waveform with ±1 SD shaded band on a given axes object.

    Parameters
    ----------
    ax : matplotlib Axes
    dataset : dict
        Processed session results from process_dataset().
    var : str
        Variable name to plot (must be a key in dataset).
    col : int
        Column index: 0 = sagittal/X, 1 = frontal/Y, 2 = vertical/Z.
    session_label : str
        One of 'M0', 'M6', 'HEA' — controls line colour.
    alpha_band : float
        Transparency of the SD band (0 = invisible, 1 = opaque).
    """
    if var not in dataset:
        return

    mean = dataset[var]['mean'][:, col]
    sd   = dataset[var]['sd'][:, col]
    col_hex = COLOURS[session_label]

    ax.plot(GC, mean, color=col_hex, linewidth=2.0, label=session_label)
    ax.fill_between(GC, mean - sd, mean + sd, color=col_hex, alpha=alpha_band)


def style_axes(ax, ylabel, title, toe_off_pct=60):
    """Apply consistent styling to a figure axes object."""
    ax.axhline(0, color='black', linewidth=0.6, linestyle='--', alpha=0.4)
    ax.axvline(toe_off_pct, color='gray', linewidth=0.8,
               linestyle=':', alpha=0.6, label='~Toe-off')
    ax.set_xlim(0, 100)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=10, fontweight='bold')
    ax.grid(True, alpha=0.25)


def make_legend(ax):
    """Add a session legend to an axes object."""
    handles = [
        mpatches.Patch(color=COLOURS['HEA'], label='Healthy (HEA)'),
        mpatches.Patch(color=COLOURS['M0'],  label='Pre-op (M0)'),
        mpatches.Patch(color=COLOURS['M6'],  label='Post-op M6'),
    ]
    ax.legend(handles=handles, fontsize=8, loc='upper right', framealpha=0.85)


def generate_figures(m0, m6, hea, output_dir):
    """
    Generate and save all four analysis figures.

    Parameters
    ----------
    m0, m6, hea : dict
        Processed session results from process_dataset().
    output_dir : str
        Folder where PNG files will be saved.
    """
    sessions = [('HEA', hea), ('M0', m0), ('M6', m6)]

    # ── Figure 1: Right hip kinematics ───────────────────────────────────────
    fig, axes = plt.subplots(3, 1, figsize=(8, 10), sharex=True)
    fig.suptitle('Figure 1 — Right Hip Kinematics\n(Mean ± 1 SD, 0-100% Gait Cycle)',
                 fontsize=12, fontweight='bold', y=0.98)

    planes = [
        ('Sagittal (Flex+/Ext-)', 'Angle (°)', 0),
        ('Frontal (Abd+/Add-)',   'Angle (°)', 1),
        ('Transverse (IR+/ER-)',  'Angle (°)', 2),
    ]
    for i, (title, ylabel, col) in enumerate(planes):
        for label, ds in sessions:
            plot_waveform(axes[i], ds, 'RHipAngles', col, label)
        style_axes(axes[i], ylabel, title)
        if i == 0:
            make_legend(axes[i])

    axes[-1].set_xlabel('Gait Cycle (%)', fontsize=10)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(output_dir, 'Fig1_RHip_Kinematics.png'),
                dpi=180, bbox_inches='tight')
    plt.close(fig)
    print('Saved: Fig1_RHip_Kinematics.png')

    # ── Figure 2: Right hip kinetics ─────────────────────────────────────────
    fig, axes = plt.subplots(3, 1, figsize=(8, 10), sharex=True)
    fig.suptitle('Figure 2 — Right Hip Kinetics\n(Mean ± 1 SD, 0-100% Gait Cycle)',
                 fontsize=12, fontweight='bold', y=0.98)

    kinetics = [
        ('RHipMoment', 0, 'Sagittal moment (Ext+/Flex-)', 'N.m/kg'),
        ('RHipMoment', 1, 'Frontal moment (Abd+/Add-)',   'N.m/kg'),
        ('RHipPower',  0, 'Hip power',                    'W/kg'),
    ]
    for i, (var, col, title, ylabel) in enumerate(kinetics):
        for label, ds in sessions:
            plot_waveform(axes[i], ds, var, col, label)
        style_axes(axes[i], ylabel, title)
        if i == 0:
            make_legend(axes[i])

    axes[-1].set_xlabel('Gait Cycle (%)', fontsize=10)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(output_dir, 'Fig2_RHip_Kinetics.png'),
                dpi=180, bbox_inches='tight')
    plt.close(fig)
    print('Saved: Fig2_RHip_Kinetics.png')

    # ── Figure 3: Bilateral GRF ───────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    fig.suptitle(
        'Figure 3 — Normalised GRF (% Body Weight)\nRight (Affected) vs Left (Unaffected)',
        fontsize=12, fontweight='bold', y=1.01)

    grf_panels = [
        ('Right (affected)',   'RNormalisedGRF', 2, 'Vertical (Z)',         '% BW'),
        ('Right (affected)',   'RNormalisedGRF', 1, 'Antero-posterior (Y)', '% BW'),
        ('Left (unaffected)',  'LNormalisedGRF', 2, 'Vertical (Z)',         '% BW'),
        ('Left (unaffected)',  'LNormalisedGRF', 1, 'Antero-posterior (Y)', '% BW'),
    ]
    ax_positions = [(0, 0), (1, 0), (0, 1), (1, 1)]

    for (row, col_ax), (side, var, col, comp, ylabel) in zip(ax_positions, grf_panels):
        ax = axes[row, col_ax]
        for label, ds in sessions:
            plot_waveform(ax, ds, var, col, label)
        style_axes(ax, ylabel, f'{side} — {comp}')
        ax.set_xlabel('Gait Cycle (%)', fontsize=9)
        if row == 0 and col_ax == 0:
            make_legend(ax)

    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, 'Fig3_GRF_Comparison.png'),
                dpi=180, bbox_inches='tight')
    plt.close(fig)
    print('Saved: Fig3_GRF_Comparison.png')

    # ── Figure 4: Centre of mass vertical oscillation ────────────────────────
    # The CoM mean waveform is zero-centred before plotting so that oscillation
    # amplitude is visible regardless of each subject's absolute lab position.
    fig, ax = plt.subplots(1, 1, figsize=(8, 4))
    fig.suptitle('Figure 4 — Centre of Mass Vertical Oscillation\n'
                 '(Zero-centred, Mean ± 1 SD, 0-100% Gait Cycle)',
                 fontsize=12, fontweight='bold')

    for label, ds in sessions:
        if 'CentreOfMass' not in ds:
            continue
        mean = ds['CentreOfMass']['mean'][:, 2]   # vertical (Z) component
        sd   = ds['CentreOfMass']['sd'][:, 2]
        mean_centred = mean - np.nanmean(mean)
        ax.plot(GC, mean_centred, color=COLOURS[label], linewidth=2.0, label=label)
        ax.fill_between(GC, mean_centred - sd, mean_centred + sd,
                        color=COLOURS[label], alpha=0.20)

    style_axes(ax, 'Vertical position (mm)', 'Vertical oscillation')
    make_legend(ax)
    ax.set_xlabel('Gait Cycle (%)', fontsize=10)
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, 'Fig4_CoM_Vertical.png'),
                dpi=180, bbox_inches='tight')
    plt.close(fig)
    print('Saved: Fig4_CoM_Vertical.png')


# ─────────────────────────────────────────────────────────────────────────────
# STEP 6: DISCRETE METRICS
#
# Extract single-number summaries from the processed mean waveforms for use
# in written analysis. All values are printed to the terminal.
# ─────────────────────────────────────────────────────────────────────────────

def peak_in_window(waveform, gc_start, gc_end, mode='max'):
    """Return the peak value of a waveform within a gait cycle percentage window."""
    segment = waveform[int(gc_start):int(gc_end) + 1]
    if mode == 'max':
        return float(np.nanmax(segment))
    elif mode == 'min':
        return float(np.nanmin(segment))
    return float(np.nanmean(segment))


def symmetry_index(r_val, l_val):
    """
    Calculate the loading symmetry index between two limbs.
    0% = perfect symmetry. Higher values = greater asymmetry.
    """
    return abs(r_val - l_val) / ((r_val + l_val) / 2) * 100


def print_discrete_metrics(m0, m6, hea):
    """Print a formatted table of key discrete metrics to the terminal."""

    w = 38
    print('\n' + '=' * 75)
    print('  DISCRETE METRICS SUMMARY')
    print('=' * 75)
    print(f'  {"Metric":<{w}} {"HEA":>8} {"M0":>8} {"M6":>8}')
    print(f'  {"-" * w} {"-" * 8} {"-" * 8} {"-" * 8}')

    datasets = {'HEA': hea, 'M0': m0, 'M6': m6}

    def row(label, values):
        print(f'  {label:<{w}} {values["HEA"]:>8} {values["M0"]:>8} {values["M6"]:>8}')

    # Hip sagittal kinematics
    print(f'\n  Right hip sagittal kinematics')
    peak_flex = {k: round(peak_in_window(d['RHipAngles']['mean'][:, 0], 0, 100, 'max'), 1)
                 for k, d in datasets.items() if 'RHipAngles' in d}
    peak_ext  = {k: round(peak_in_window(d['RHipAngles']['mean'][:, 0], 0, 100, 'min'), 1)
                 for k, d in datasets.items() if 'RHipAngles' in d}
    sag_rom   = {k: round(peak_flex[k] - peak_ext[k], 1) for k in peak_flex}

    row('  Peak flexion (°)', peak_flex)
    row('  Peak extension (°)', peak_ext)
    row('  Sagittal ROM (°)', sag_rom)

    # Hip frontal kinematics
    print(f'\n  Right hip frontal kinematics')
    fr_mean = {k: round(peak_in_window(d['RHipAngles']['mean'][:, 1], 0, 60, 'mean'), 1)
               for k, d in datasets.items() if 'RHipAngles' in d}
    fr_rom  = {k: round(float(np.nanmax(d['RHipAngles']['mean'][:, 1]) -
                               np.nanmin(d['RHipAngles']['mean'][:, 1])), 1)
               for k, d in datasets.items() if 'RHipAngles' in d}
    row('  Mean stance frontal angle (°)', fr_mean)
    row('  Frontal ROM (°)', fr_rom)

    # GRF
    print(f'\n  Vertical GRF')
    r_peak = {k: round(peak_in_window(d['RNormalisedGRF']['mean'][:, 2], 30, 55, 'max'), 1)
              for k, d in datasets.items() if 'RNormalisedGRF' in d}
    l_peak = {k: round(peak_in_window(d['LNormalisedGRF']['mean'][:, 2], 0, 55, 'max'), 1)
              for k, d in datasets.items() if 'LNormalisedGRF' in d}
    sym    = {k: round(symmetry_index(r_peak[k], l_peak[k]), 1)
              for k in r_peak if k in l_peak}
    row('  Right 2nd peak %BW', r_peak)
    row('  Left peak %BW', l_peak)
    row('  Symmetry index (%)', sym)

    # Moments
    print(f'\n  Hip moments')
    abd_mom = {k: round(peak_in_window(d['RHipMoment']['mean'][:, 1], 0, 60, 'max'), 3)
               for k, d in datasets.items() if 'RHipMoment' in d}
    row('  Peak frontal abduction moment (N.m/kg)', abd_mom)

    # Power
    print(f'\n  Hip power')
    pwr = {k: round(peak_in_window(d['RHipPower']['mean'][:, 0], 45, 75, 'max'), 3)
           for k, d in datasets.items() if 'RHipPower' in d}
    row('  Peak positive power (W/kg)', pwr)

    # CoM
    print(f'\n  Centre of mass')
    vert_osc = {k: round(float(np.nanmax(d['CentreOfMass']['mean'][:, 2]) -
                                np.nanmin(d['CentreOfMass']['mean'][:, 2])), 1)
                for k, d in datasets.items() if 'CentreOfMass' in d}
    row('  Vertical oscillation peak-to-peak (mm)', vert_osc)

    print('\n' + '=' * 75)
    print(f'  Patient body mass: {MASS_PATIENT} kg  |  HEA body mass: {MASS_HEA} kg')
    print('=' * 75 + '\n')


# ─────────────────────────────────────────────────────────────────────────────
# MAIN EXECUTION
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Process each session
    m0  = process_dataset(os.path.join(DATA_DIR, 'M0'),  'M0')
    m6  = process_dataset(os.path.join(DATA_DIR, 'M6'),  'M6')
    hea = process_dataset(os.path.join(DATA_DIR, 'HEA'), 'HEA')

    if not any([m0, m6, hea]):
        print('\nNo data was processed. Check that your data folders contain C3D files.')
    else:
        print('\nGenerating figures...')
        generate_figures(m0, m6, hea, OUTPUT_DIR)

        print('\nCalculating discrete metrics...')
        print_discrete_metrics(m0, m6, hea)

        print(f'\nDone. Figures saved to: {os.path.abspath(OUTPUT_DIR)}')
