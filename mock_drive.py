import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))
from gait_analysis_pipeline import VARIABLES, N_POINTS

GC = np.linspace(0, 100, N_POINTS)

MOCK_INDEX = {
    'HOA01': {'hea_id': 'HEA121', 'oa_side': 'R', 'sex': 'Female', 'age': 64, 'bmi': 28.1, 'kl_grade': 'III'},
    'HOA02': {'hea_id': 'HEA122', 'oa_side': 'L', 'sex': 'Male',   'age': 71, 'bmi': 30.2, 'kl_grade': 'II'},
    'HOA03': {'hea_id': 'HEA123', 'oa_side': 'R', 'sex': 'Female', 'age': 58, 'bmi': 25.4, 'kl_grade': 'III'},
    'HOA04': {'hea_id': 'HEA124', 'oa_side': 'L', 'sex': 'Male',   'age': 67, 'bmi': 27.8, 'kl_grade': 'IV'},
    'HOA05': {'hea_id': 'HEA125', 'oa_side': 'R', 'sex': 'Female', 'age': 55, 'bmi': 23.1, 'kl_grade': 'II'},
}


def _gait_waveform(amplitude, offset, noise, rng):
    sagittal   = amplitude * np.sin(np.radians(GC * 3.6)) + offset
    frontal    =  5.0 * np.sin(np.radians(GC * 3.6 + 30)) + 2.0
    transverse =  3.0 * np.cos(np.radians(GC * 3.6)) + 1.0
    mean = np.column_stack([sagittal, frontal, transverse])
    sd   = np.abs(rng.standard_normal((N_POINTS, 3))) * noise + 0.5
    return mean, sd


def _grf_waveform(scale, rng):
    t     = np.linspace(0, 1, N_POINTS)
    bump1 = 110 * np.exp(-((t - 0.15) / 0.08) ** 2)
    bump2 = 115 * np.exp(-((t - 0.45) / 0.08) ** 2)
    vert  = bump1 + bump2
    ap    = 20 * np.sin(np.radians(GC * 3.6))
    mean  = np.column_stack([np.zeros(N_POINTS), ap, vert]) * scale
    sd    = np.abs(rng.standard_normal((N_POINTS, 3))) * 3.0 + 1.0
    return mean, sd


def _build_session(scale, seed):
    rng = np.random.default_rng(seed)
    ds  = {}
    for var in ['RHipAngles', 'LHipAngles', 'RKneeAngles', 'LKneeAngles', 'RAnkleAngles', 'LAnkleAngles']:
        m, s = _gait_waveform(20 * scale, 5 * scale, 1.0, rng)
        ds[var] = {'mean': m, 'sd': s, 'n_cycles': 8}
    for var in ['RHipMoment', 'LHipMoment', 'RKneeMoment', 'LKneeMoment']:
        m, s = _gait_waveform(0.8 * scale, 0.1, 0.05, rng)
        ds[var] = {'mean': m, 'sd': s, 'n_cycles': 8}
    for var in ['RHipPower', 'LHipPower']:
        m, s = _gait_waveform(1.5 * scale, 0.2, 0.1, rng)
        ds[var] = {'mean': m, 'sd': s, 'n_cycles': 8}
    for var in ['RNormalisedGRF', 'LNormalisedGRF']:
        m, s = _grf_waveform(scale, rng)
        ds[var] = {'mean': m, 'sd': s, 'n_cycles': 8}
    com_m = np.column_stack([
        np.zeros(N_POINTS),
        np.zeros(N_POINTS),
        50 * np.sin(np.radians(GC * 7.2)) + 900.0,
    ])
    ds['CentreOfMass'] = {'mean': com_m, 'sd': np.ones((N_POINTS, 3)) * 5.0, 'n_cycles': 8}
    return ds


def _build_heel_strikes(n_cycles=5, cycle_duration=1.1, sample_rate=100):
    hs_times = np.array([i * cycle_duration for i in range(n_cycles)])
    return hs_times


def synthesize_raw_waveform(mean_col, n_cycles=5, cycle_duration=1.1, sample_rate=100, noise_std=0.8):
    """Repeat the 101-point normalised mean to create a fake raw time-series."""
    rng = np.random.default_rng(42)
    segments = []
    n_pts_per_cycle = int(cycle_duration * sample_rate)
    interp_x   = np.linspace(0, 1, N_POINTS)
    resample_x = np.linspace(0, 1, n_pts_per_cycle)
    for _ in range(n_cycles):
        seg = np.interp(resample_x, interp_x, mean_col)
        seg = seg + rng.standard_normal(n_pts_per_cycle) * noise_std
        segments.append(seg)
    signal = np.concatenate(segments)
    time   = np.linspace(0, n_cycles * cycle_duration, len(signal))
    hs_times = np.array([i * cycle_duration for i in range(n_cycles)])
    return time, signal, hs_times


SEEDS  = {'HOA01': 0, 'HOA02': 1, 'HOA03': 2, 'HOA04': 3, 'HOA05': 4}
SCALES = {'M0': 0.75, 'M6': 0.90, 'HEA': 1.0}


def get_mock_stage1_5_data(patient_id: str) -> dict:
    """
    Return per-side mean hip sagittal waveforms for Stage 1.5, each
    normalized to that side's own heel strike (0 % = heel contact).

    The affected side has clearly reduced peak flexion and ROM compared
    to the unaffected side, making side identification possible.
    Returns {'L': {'mean': ndarray(101,), 'sd': ndarray(101,)},
             'R': {'mean': ndarray(101,), 'sd': ndarray(101,)}}
    """
    if patient_id not in MOCK_INDEX:
        raise KeyError(patient_id)

    oa_side   = MOCK_INDEX[patient_id]['oa_side']
    base_seed = SEEDS[patient_id]
    rng       = np.random.default_rng(base_seed * 10)

    result = {}
    for side in ('L', 'R'):
        is_affected = (side == oa_side)
        # Affected hip at M0: reduced peak flexion (~16°) and smaller ROM
        # Unaffected / HEA:   normal peak flexion (~28°)
        amplitude = 16.0 if is_affected else 28.0
        offset    =  8.0 if is_affected else 12.0
        mean = amplitude * np.sin(np.radians(GC * 3.6)) + offset
        sd   = np.abs(rng.standard_normal(N_POINTS)) * (1.2 if is_affected else 1.8) + 0.6
        result[side] = {'mean': mean, 'sd': sd}

    return result


def load_mock_patient(patient_id: str) -> dict:
    if patient_id not in MOCK_INDEX:
        raise KeyError(f'Unknown mock patient: {patient_id}')
    base_seed = SEEDS[patient_id]
    data = {}
    hs   = {}
    for i, session in enumerate(('M0', 'M6', 'HEA')):
        data[session] = _build_session(SCALES[session], base_seed * 10 + i)
        hs[session]   = _build_heel_strikes()
    data['heel_strikes'] = hs
    data['body_mass']    = 65.0 + base_seed * 8.0
    return data
