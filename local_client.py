"""
Local file client — reads real C3D files from a local specs directory.
Used when USE_LOCAL = True in app.py for development/trial runs.

Expected directory layout:
    specs_dir/
        Patient/
            M0/gait/*.c3d
            M6/gait/*.c3d
        Healthy/
            gait/*.c3d
        metadata/Metadata.xlsx
"""
import os
import glob
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from gait_analysis_pipeline import process_dataset, VARIABLES

# Patient to HEA mapping for local trial run.
# HOA055 is the patient whose C3D files live in the specs directory.
LOCAL_INDEX = {
    'HOA055': {
        'hea_id':   'HEA130',
        'oa_side':  'R',
        'sex':      'Female',
        'age':      51,
        'bmi':      40.3,
        'kl_grade': '2',
    },
}


def _find_c3d_files(folder: str) -> list:
    return sorted(glob.glob(os.path.join(folder, '*.c3d')))


def load_local_patient(patient_id: str, specs_dir: str) -> dict:
    """
    Process C3D files from specs_dir for patient_id.
    Returns the same dict structure as mock_drive.load_mock_patient().
    """
    if patient_id not in LOCAL_INDEX:
        raise KeyError(f"Patient '{patient_id}' not in LOCAL_INDEX")

    m0_folder  = os.path.join(specs_dir, 'Patient', 'M0', 'gait')
    m6_folder  = os.path.join(specs_dir, 'Patient', 'M6', 'gait')
    hea_folder = os.path.join(specs_dir, 'Healthy', 'gait')

    print(f'Processing {patient_id} M0...')
    m0_data  = process_dataset(m0_folder,  'M0')
    print(f'Processing {patient_id} M6...')
    m6_data  = process_dataset(m6_folder,  'M6')
    print(f'Processing HEA...')
    hea_data = process_dataset(hea_folder, 'HEA')

    # Build synthetic heel-strike arrays from the processed cycle counts
    # (real HS times are extracted per-trial in _get_trial_data below)
    hs = {
        'M0':  _synthetic_hs(m0_data),
        'M6':  _synthetic_hs(m6_data),
        'HEA': _synthetic_hs(hea_data),
    }

    return {
        'M0':           m0_data,
        'M6':           m6_data,
        'HEA':          hea_data,
        'heel_strikes': hs,
        'body_mass':    LOCAL_INDEX[patient_id].get('bmi', 70.0),
    }


def _synthetic_hs(session_data: dict, n_cycles: int = 5, cycle_duration: float = 1.1) -> np.ndarray:
    """Fall back to synthetic HS times when we only have pooled means."""
    return np.array([i * cycle_duration for i in range(n_cycles)])


def get_trial_waveform(c3d_path: str, var_name: str, col_idx: int):
    """
    Read a single C3D file and return (time, signal, hs_times) for Stage 2.
    Returns raw un-normalised signal for the interactive slider.
    """
    try:
        import kineticstoolkit as ktk
        data   = ktk.read_c3d(c3d_path, convert_point_unit=False)
        points = data['Points']
    except Exception as e:
        print(f'Could not read {c3d_path}: {e}')
        return None, None, None

    if var_name not in points.data:
        return None, None, None

    signal = points.data[var_name][:, col_idx]
    time   = points.time

    from gait_analysis_pipeline import identify_foot
    hs_times = []
    for event in sorted(points.events, key=lambda ev: ev.time):
        if 'Strike' in event.name:
            foot = identify_foot(points, event.time)
            if foot == 'R':
                hs_times.append(event.time)

    return time, signal, np.array(hs_times)


def list_trials(session_folder: str) -> list:
    """Return sorted list of C3D filenames (basename only) in a gait folder."""
    files = _find_c3d_files(session_folder)
    return [os.path.basename(f) for f in files]


def get_stage1_5_data(m0_c3d_path: str) -> dict:
    """
    Extract left and right hip sagittal angles each normalized to THEIR OWN
    side's heel strikes, so both plots start at heel contact and span one
    complete gait cycle.

    Returns {'L': {'mean': ndarray(101,), 'sd': ndarray(101,)},
             'R': {'mean': ndarray(101,), 'sd': ndarray(101,)}}
    Values are None for a side if fewer than 2 heel strikes were found.
    """
    try:
        import kineticstoolkit as ktk
        from gait_analysis_pipeline import identify_foot, time_normalize
        data   = ktk.read_c3d(m0_c3d_path, convert_point_unit=False)
        points = data['Points']
    except Exception as e:
        print(f'get_stage1_5_data: could not read {m0_c3d_path}: {e}')
        return {'L': None, 'R': None}

    # Classify every foot-strike event by side
    all_strikes = []
    for event in sorted(points.events, key=lambda ev: ev.time):
        if 'Strike' in event.name:
            foot = identify_foot(points, event.time)
            all_strikes.append((event.time, foot))

    result = {}
    for side in ('R', 'L'):
        var = f'{side}HipAngles'
        if var not in points.data:
            result[side] = None
            continue

        side_strikes = sorted(t for t, f in all_strikes if f == side)
        if len(side_strikes) < 2:
            result[side] = None
            continue

        cycles = []
        for i in range(len(side_strikes) - 1):
            t_start = side_strikes[i]
            t_end   = side_strikes[i + 1]
            mask    = (points.time >= t_start) & (points.time <= t_end)
            if mask.sum() < 10:
                continue
            segment = points.data[var][mask, :3].copy()
            norm    = time_normalize(segment)
            cycles.append(norm[:, 0])   # sagittal plane only

        if not cycles:
            result[side] = None
            continue

        arr = np.array(cycles)
        result[side] = {
            'mean': np.nanmean(arr, axis=0),
            'sd':   np.nanstd(arr,  axis=0),
        }

    return result
