import sys
import os
from pathlib import Path
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import numpy as np

# ── Mode toggle ────────────────────────────────────────────────────────────────
# USE_MOCK  = True  → synthetic data (HOA01–HOA05)
# USE_LOCAL = True  → real C3D files from LOCAL_SPECS_DIR
# Both False        → real Google Drive (production)
USE_MOCK        = False
USE_LOCAL       = True
BUNDLED_DATA_DIR = Path(__file__).resolve().parent / 'data' / 'Patient+Healthy Files'
LOCAL_SPECS_DIR = os.environ.get(
    'HIPOA_LOCAL_DATA_DIR',
    str(BUNDLED_DATA_DIR),
)
# ──────────────────────────────────────────────────────────────────────────────

from patient_index import PatientIndex
from stage2_validation import (validate_window, compute_window_width,
                               match_heel_strike_marks)
from figures import (get_side_vars, fig_hip_kinematics, fig_hip_kinetics,
                     fig_sagittal_hip_lesson, fig_loading_literacy,
                     fig_grf, fig_com,
                     figure_to_png_bytes)
from metrics import (build_metrics_table, build_sagittal_lesson_metrics,
                     classify_extension_recovery, metrics_to_csv,
                     metrics_to_html, metric_guide)
from report_exports import metrics_to_docx_bytes

if USE_MOCK:
    from mock_drive import load_mock_patient, MOCK_INDEX, synthesize_raw_waveform
    _INDEX = PatientIndex.from_dict(MOCK_INDEX)
    _CONTROL_IDS = sorted({row['hea_id'] for row in MOCK_INDEX.values()})
elif USE_LOCAL:
    from local_client import (load_local_patient, LOCAL_INDEX, get_trial_waveform,
                               list_trials, get_stage1_5_data,
                               get_local_session_folders,
                               list_local_control_ids)
    from mock_drive import synthesize_raw_waveform
    _INDEX = PatientIndex.from_dict(LOCAL_INDEX)
    _CONTROL_IDS = list_local_control_ids()
else:
    from drive_client import download_patient_files, load_patient_index_from_drive
    _INDEX = None
    _CONTROL_IDS = []


st.set_page_config(
    page_title='Hip OA Gait Analysis',
    layout='wide',
    initial_sidebar_state='expanded',
)

DEFAULTS = {
    'stage':               1,
    'patient_id':          None,
    'hea_id':              None,
    'oa_side':             None,
    'side_identified':     False,
    'side_guess':          None,
    'side_feedback_shown': False,
    'patient_data':        None,
    'stage1_5_data':       None,   # {L: {mean, sd}, R: {mean, sd}} per-side normalized
    'stage2_session':      'M0',
    'stage2_confirmed':    {'M0': False, 'M6': False, 'HEA': False},
    'stage2_hs_identified': {'M0': False, 'M6': False, 'HEA': False},
    'stage2_heel_cycle_confirmed': {'M0': False, 'M6': False, 'HEA': False},
    'stage2_heel_cycle_hint_visible': {'M0': False, 'M6': False, 'HEA': False},
    'stage2_heel_cycle_feedback': {'M0': None, 'M6': None, 'HEA': None},
    'stage2_transfer_acknowledged': {'M0': False, 'M6': False, 'HEA': False},
    'stage2_hs_marks':     {'M0': [], 'M6': [], 'HEA': []},
    'stage2_hs_correct':   {'M0': [], 'M6': [], 'HEA': []},
    'stage2_hs_feedback':  {'M0': None, 'M6': None, 'HEA': None},
    'stage2_hs_hints':     {'M0': [], 'M6': [], 'HEA': []},
    'stage2_hs_chart_rev': {'M0': 0, 'M6': 0, 'HEA': 0},
    'stage2_last_point':   {'M0': None, 'M6': None, 'HEA': None},
    'reference_cycles':    {},
    'analysis_results':    None,
    'metric_selections':   [],
    'metric_guide_visible': False,
    'stage3a_prediction_submitted': False,
    'stage3a_metrics_revealed': False,
    'stage3a_conclusion_checked': False,
    'stage3a_conclusion_correct': False,
    'stage3a_complete': False,
    'stage3b_checked': False,
    'stage3b_complete': False,
    'analysis_package_generated': False,
    'analysis_figures_reviewed': [],
    'metadata':            {},
    'confirm_change_patient': False,
}


def init_state():
    for key, val in DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _inject_app_styles():
    """Make essential interactive controls visually unmistakable."""
    st.markdown(
        """
        <style>
        [data-testid="stSidebarUserContent"] {
            padding-top: 0.55rem;
        }
        [data-testid="stSidebarUserContent"] h2 {
            margin-top: 0;
            padding-top: 0;
        }
        [data-testid="stSlider"] {
            padding: 0.8rem 1rem 1rem;
            margin: 0.35rem 0 0.8rem;
            border: 2px solid #f97316;
            border-radius: 0.8rem;
            background: #fff7ed;
        }
        [data-testid="stSlider"] label p {
            color: #9a3412;
            font-size: 1.02rem;
            font-weight: 800;
        }
        [data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] {
            width: 1.75rem !important;
            height: 1.75rem !important;
            background: #f97316 !important;
            border: 4px solid #ffffff !important;
            box-shadow: 0 0 0 3px #9a3412, 0 3px 8px rgba(0,0,0,0.35) !important;
            position: relative;
        }
        [data-testid="stSlider"] [data-baseweb="slider"] [role="slider"]::after {
            content: "↔";
            position: absolute;
            left: 50%;
            top: 50%;
            transform: translate(-50%, -50%);
            display: flex;
            align-items: center;
            justify-content: center;
            width: 1.75rem;
            height: 1.75rem;
            color: #ffffff;
            font-size: 0.9rem;
            font-weight: 900;
            background: #f97316;
            border: 3px solid #ffffff;
            border-radius: 50%;
            box-shadow: 0 0 0 3px #9a3412, 0 3px 8px rgba(0,0,0,0.35);
            pointer-events: none;
        }
        [data-testid="stSlider"] [data-baseweb="slider"] > div {
            min-height: 0.65rem;
        }
        [data-testid="stSlider"] input[type="range"] {
            accent-color: #f97316 !important;
            height: 1.75rem;
        }
        [data-testid="stSlider"] input[type="range"]::-webkit-slider-thumb {
            -webkit-appearance: none;
            appearance: none;
            width: 1.75rem;
            height: 1.75rem;
            background: #f97316;
            border: 4px solid #ffffff;
            border-radius: 50%;
            box-shadow: 0 0 0 3px #9a3412, 0 3px 8px rgba(0,0,0,0.35);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _go_back():
    previous_stage = {1.5: 1, 2: 1.5, 3: 2}
    current = st.session_state.stage
    if current in previous_stage:
        st.session_state.stage = previous_stage[current]


def _start_over():
    """Clear the entire student session after explicit confirmation."""
    st.session_state.clear()


def _reset_side_identification():
    st.session_state.side_guess = None
    st.session_state.side_feedback_shown = False
    st.session_state.side_identified = False


def _reset_stage2_from(session: str):
    """Reset one Stage 2 session and every session unlocked after it."""
    sessions = ['M0', 'M6', 'HEA']
    reset_sessions = sessions[sessions.index(session):]
    dict_defaults = {
        'stage2_confirmed': False,
        'stage2_hs_identified': False,
        'stage2_heel_cycle_confirmed': False,
        'stage2_heel_cycle_hint_visible': False,
        'stage2_heel_cycle_feedback': None,
        'stage2_transfer_acknowledged': False,
        'stage2_hs_marks': [],
        'stage2_hs_correct': [],
        'stage2_hs_feedback': None,
        'stage2_hs_hints': [],
        'stage2_last_point': None,
    }
    for state_key, default_value in dict_defaults.items():
        updated = dict(st.session_state[state_key])
        for reset_session in reset_sessions:
            updated[reset_session] = (list(default_value)
                                      if isinstance(default_value, list)
                                      else default_value)
        st.session_state[state_key] = updated

    revisions = dict(st.session_state.stage2_hs_chart_rev)
    for reset_session in reset_sessions:
        revisions[reset_session] += 1
    st.session_state.stage2_hs_chart_rev = revisions

    reference_cycles = dict(st.session_state.reference_cycles)
    for reset_session in reset_sessions:
        reference_cycles.pop(reset_session, None)
    st.session_state.reference_cycles = reference_cycles
    st.session_state.analysis_results = None
    st.session_state.metric_selections = []
    st.session_state.metric_guide_visible = False

    removable_prefixes = tuple(
        prefix
        for reset_session in reset_sessions
        for prefix in (
            f'stage2_heel_slider_{reset_session}',
            f'stage2_slider_{reset_session}_',
            f'check_{reset_session}',
            f'check_heel_cycle_{reset_session}',
        )
    )
    for key in list(st.session_state.keys()):
        if key.startswith(removable_prefixes):
            del st.session_state[key]


def _reset_full_analysis():
    st.session_state.analysis_results = None
    st.session_state.metric_selections = []
    st.session_state.stage3a_prediction_submitted = False
    st.session_state.stage3a_metrics_revealed = False
    st.session_state.stage3a_conclusion_checked = False
    st.session_state.stage3a_conclusion_correct = False
    st.session_state.stage3a_complete = False
    st.session_state.stage3b_checked = False
    st.session_state.stage3b_complete = False
    st.session_state.analysis_package_generated = False
    st.session_state.analysis_figures_reviewed = []
    for key in (
            'stage3a_prediction', 'stage3a_conclusion',
            'stage3b_force_meaning', 'stage3b_symmetry',
            'analysis_figure_tabs'):
        st.session_state.pop(key, None)


def _record_analysis_figure_tab_visit():
    """Record the graph selected in the keyed analysis-package tabs."""
    selected = st.session_state.get('analysis_figure_tabs')
    reviewed = list(st.session_state.analysis_figures_reviewed)
    if selected and selected not in reviewed:
        st.session_state.analysis_figures_reviewed = reviewed + [selected]


def _reset_analysis_from_sidebar():
    """Reset the active learning stage without changing the selected patient."""
    stage = st.session_state.stage
    if stage == 2:
        _reset_stage2_from('M0')
        message = 'Stage 2 reset. Patient data were kept.'
    elif stage == 1.5:
        _reset_side_identification()
        message = 'Side-identification work reset. Patient data were kept.'
    else:
        _reset_full_analysis()
        message = 'Analysis reset. Patient and gait-cycle work were kept.'
    st.session_state.analysis_reset_notice = message


def _queue_download_notice(label: str):
    st.session_state.download_notice = f'{label} download started.'


def _acknowledge_transfer(session: str):
    acknowledged = dict(st.session_state.stage2_transfer_acknowledged)
    acknowledged[session] = True
    st.session_state.stage2_transfer_acknowledged = acknowledged


def _transfer_signal_context(variable_label: str) -> str:
    """Return a short, movement-first explanation for Checkpoint C."""
    if 'Hip Angle — Sagittal' in variable_label:
        return (
            '**How to picture it:** sagittal hip angle describes where the '
            'thigh is relative to the pelvis when viewed from the side. Positive '
            'values here indicate hip flexion—the thigh is farther in front of '
            'the body—while negative values indicate extension—the thigh has '
            'moved behind it. The hip is usually flexed when the foot first '
            'contacts the ground, extends as the body travels over the planted '
            'foot, then flexes again to bring the leg forward during swing.'
        )
    if 'Hip Angle — Frontal' in variable_label:
        return (
            '**How to picture it:** frontal hip angle describes the thigh moving '
            'toward or away from the body’s midline when viewed from the front. '
            'Watch how the angle changes while the planted leg supports the '
            'pelvis, then compare that pattern with the swing phase.'
        )
    if 'GRF — Vertical' in variable_label:
        return (
            '**How to picture it:** vertical ground-reaction force is the '
            'upward force exchanged between the foot and the ground. It rises '
            'only while the foot is supporting the body and returns toward zero '
            'during swing, when that foot is no longer on the ground.'
        )
    if 'GRF — Ant-Post' in variable_label:
        return (
            '**How to picture it:** anterior–posterior ground-reaction force '
            'shows the foot first braking the body after contact and later '
            'helping propel it forward before toe-off. The change in direction '
            'is part of one stance phase, not a new gait cycle.'
        )
    return (
        '**How to picture it:** this signal measures a different physical '
        'quantity, so connect its rises and falls to what the body is doing '
        'rather than expecting heel strike to remain at a valley.'
    )


@st.dialog('Pause: the graph is about to change', width='large')
def _render_transfer_gate(session: str, variable_label: str):
    """Block Checkpoint C until the learner acknowledges the new context."""
    st.error(
        '**Same gait cycle. Different measurement.**\n\n'
        'You just found heel strikes and a complete gait cycle using **right '
        'heel height**. Its contacts were visually intuitive: the heel returned '
        'to a low valley.\n\n'
        f'Behind this message is **{variable_label}**.\n\n'
        f'{_transfer_signal_context(variable_label)}\n\n'
        'Do not expect its peaks '
        'and valleys to mean the same thing. The heel strikes occur at the same '
        'moments in time, but their position on this new waveform may look very '
        'different because the graph measures something different.\n\n'
        '**Your next job:** use the known heel-strike timing as landmarks and '
        'place one complete gait-cycle window on the new signal.'
    )
    if st.button(
            'I understand — let me try',
            key=f'acknowledge_transfer_{session}',
            type='primary',
            width='stretch'):
        _acknowledge_transfer(session)
        st.rerun()


def render_sidebar():
    with st.sidebar:
        st.markdown('## Hip OA Gait Analysis')
        st.button(
            '↻ Reset current stage',
            key='sidebar_reset_analysis',
            width='stretch',
            help=(
                'Clears work in the current learning stage while keeping the '
                'selected patient. In Stage 3, completed gait cycles are kept.'
            ),
            on_click=_reset_analysis_from_sidebar,
        )
        st.divider()

        pid = st.session_state.patient_id
        if pid:
            st.markdown(f'**Patient:** `{pid}`')
            if st.session_state.hea_id:
                st.markdown(f'**Control:** `{st.session_state.hea_id}`')

            meta = st.session_state.metadata
            if meta:
                sex = meta.get('sex', '—')
                age = meta.get('age', '—')
                bmi = meta.get('bmi', '—')
                klg = meta.get('kl_grade', '—')
                st.markdown(f'Sex: {sex} · Age: {age}')
                st.markdown(f'BMI: {bmi} · K-L Grade: {klg}')

            if st.session_state.side_identified and st.session_state.oa_side:
                st.markdown(f'**Affected side:** {st.session_state.oa_side}')

            st.divider()
            data = st.session_state.patient_data
            if data:
                st.markdown('**Session data**')
                for session in ('M0', 'M6', 'HEA'):
                    n = len([k for k in data.get(session, {}).keys()
                             if not k.startswith('_')])
                    st.markdown(f'- {session}: {"✓" if n > 0 else "pending"}')

        st.divider()
        stage = st.session_state.stage

        def _indicator(num, label):
            done   = stage > num
            active = stage == num
            if done:
                st.success(f'✓  Stage {num} — {label}')
            elif active:
                st.info(f'→  Stage {num} — {label}')
            else:
                st.caption(f'○  Stage {num} — {label} (locked)')

        _indicator(1,   'Load Data')
        _indicator(1.5, 'Identify Side')
        _indicator(2,   'Explore Trials')
        _indicator(3,   'Guided Analysis')

        if st.session_state.patient_id:
            st.divider()
            st.markdown('**Navigation**')
            back_disabled = st.session_state.stage == 1
            st.button(
                '← Back to previous stage',
                width='stretch',
                disabled=back_disabled,
                on_click=_go_back,
            )

            if not st.session_state.confirm_change_patient:
                if st.button('Change patient / start over', width='stretch'):
                    st.session_state.confirm_change_patient = True
                    st.rerun()
            else:
                st.warning(
                    'This clears the selected patient, answers, marks and '
                    'analysis results from this session.'
                )
                confirm_col, cancel_col = st.columns(2)
                with confirm_col:
                    if st.button('Start over', type='primary',
                                 width='stretch'):
                        _start_over()
                        st.rerun()
                with cancel_col:
                    if st.button('Cancel', width='stretch'):
                        st.session_state.confirm_change_patient = False
                        st.rerun()

        st.divider()
        st.caption('Laurentian University · Biomechanics Lab')


def main():
    init_state()
    _inject_app_styles()
    notice = st.session_state.pop('download_notice', None)
    if notice:
        st.toast(f'✓ {notice}', icon='📥')
    reset_notice = st.session_state.pop('analysis_reset_notice', None)
    if reset_notice:
        st.toast(reset_notice, icon='↻')
    render_sidebar()
    stage = st.session_state.stage
    if stage == 1:
        render_stage1()
    elif stage == 1.5:
        render_stage1_5()
    elif stage == 2:
        render_stage2()
    elif stage == 3:
        render_stage3()


# ── Stage 1: Load Data ─────────────────────────────────────────────────────────

def render_stage1():
    st.title('Stage 1 — Load Patient Data')
    st.markdown(
        'Select a Hip OA patient and a healthy comparison participant below. '
        'Only participants with an available, indexed dataset are listed. '
        'The app will load your pre-operative (M0), post-operative (M6), '
        'and selected healthy control (HEA) data sets.'
    )

    col1, col2, col3 = st.columns([2, 2, 1], vertical_alignment='bottom')
    with col1:
        pid_input = st.selectbox(
            'Hip OA patient',
            options=_INDEX.list_patient_ids(),
            index=None,
            placeholder='Choose your assigned patient…',
            key='pid_input',
        )
    with col2:
        hea_input = st.selectbox(
            'Healthy control',
            options=_CONTROL_IDS,
            index=None,
            placeholder='Choose a comparison control…',
            key='hea_input',
        )
    with col3:
        load_clicked = st.button(
            'Load Data', width='stretch',
            disabled=pid_input is None or hea_input is None)

    if load_clicked:
        try:
            oa_side  = _INDEX.get_oa_side(pid_input)
            metadata = _INDEX.get_metadata(pid_input)
        except KeyError:
            st.error(f'Patient **{pid_input}** not found. Check your assignment sheet.')
            return

        with st.spinner('Loading patient data…'):
            if USE_MOCK:
                data = load_mock_patient(pid_input)
            elif USE_LOCAL:
                data = load_local_patient(
                    pid_input, LOCAL_SPECS_DIR, hea_id=hea_input)
            else:
                import tempfile
                tmpdir = tempfile.mkdtemp()
                data   = download_patient_files(pid_input, hea_input, tmpdir,
                                                progress_cb=st.progress)

        st.session_state.patient_id   = pid_input
        st.session_state.hea_id       = hea_input
        st.session_state.oa_side      = oa_side
        st.session_state.metadata     = metadata
        st.session_state.patient_data = data

        # Per-side normalized curves for Stage 1.5 (each side's own HS as 0%)
        if USE_MOCK:
            from mock_drive import get_mock_stage1_5_data
            st.session_state.stage1_5_data = get_mock_stage1_5_data(pid_input)
        elif USE_LOCAL:
            folders = get_local_session_folders(
                pid_input, LOCAL_SPECS_DIR, hea_input)
            m0_trials = list_trials(folders['M0'])
            st.session_state.stage1_5_data = (
                get_stage1_5_data(os.path.join(folders['M0'], m0_trials[0]))
                if m0_trials else {'L': None, 'R': None}
            )
        else:
            st.session_state.stage1_5_data = None

    # Status cards and Proceed button persist across reruns once data is loaded
    data = st.session_state.patient_data
    if data is not None:
        pid    = st.session_state.patient_id
        hea_id = st.session_state.hea_id
        c1, c2, c3 = st.columns(3)
        all_ok = True
        for col, session in [(c1, 'M0'), (c2, 'M6'), (c3, 'HEA')]:
            with col:
                n = sum(1 for k in data.get(session, {}) if not k.startswith('_'))
                if n > 0:
                    st.success(f'**{session}** — loaded ✓')
                else:
                    st.error(f'**{session}** — no data')
                    all_ok = False

        if all_ok:
            st.success(f'All sessions loaded for **{pid}** (control: {hea_id})')
            if st.button('Proceed to Side Identification →', type='primary'):
                st.session_state.stage = 1.5
                st.rerun()


# ── Stage 1.5: Affected Side Identification ────────────────────────────────────

def render_stage1_5():
    st.title('Stage 1.5 — Identify the Affected Side')
    st.markdown(
        '*"Before diving into the analysis, let\'s establish which side this patient\'s '
        'hip replacement was performed on. The two graphs below show data from each hip '
        'during their pre-operative walking assessment. Based on the waveform patterns — '
        'think about reduced range of motion, asymmetry, and how the shapes differ — '
        'which side do you think is the affected (operated) side?"*'
    )

    import plotly.graph_objects as go
    gc           = np.linspace(0, 100, 101)
    side_data    = st.session_state.stage1_5_data  # {L: {mean, sd}, R: {mean, sd}}

    st.info(
        '**What you are looking at:** each curve is the mean sagittal-plane hip '
        'angle across complete gait cycles from the pre-operative session. '
        'The horizontal axis runs from one heel strike (0%) to the next heel '
        'strike of the same foot (100%). Positive values indicate hip flexion; '
        'negative values indicate hip extension. The shaded band shows '
        'between-cycle variability (±1 SD).'
    )
    st.markdown(
        '**Your task:** compare the *shape*, *range of motion*, and deepest/peak '
        'parts of the two curves. Decide which pattern suggests a hip moving '
        'less freely. The graphs use the same vertical scale so their depths '
        'and ranges can be compared directly.'
    )

    visible_entries = [entry for entry in (side_data or {}).values()
                       if entry is not None]
    if visible_entries:
        y_low = min(float(np.nanmin(entry['mean'] - entry['sd']))
                    for entry in visible_entries)
        y_high = max(float(np.nanmax(entry['mean'] + entry['sd']))
                     for entry in visible_entries)
        y_pad = max(2.0, (y_high - y_low) * 0.08)
        shared_y_range = [y_low - y_pad, y_high + y_pad]
    else:
        shared_y_range = None

    col_l, col_r = st.columns(2)
    for col, side, label in [
        (col_l, 'L', '**LEFT SIDE**'),
        (col_r, 'R', '**RIGHT SIDE**'),
    ]:
        with col:
            st.markdown(label)
            entry = (side_data or {}).get(side)
            if entry is None:
                st.caption('No data available for this side.')
                continue
            mean_col = entry['mean']
            sd_col   = entry['sd']
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=np.concatenate([gc, gc[::-1]]),
                y=np.concatenate([mean_col + sd_col, (mean_col - sd_col)[::-1]]),
                fill='toself', fillcolor='rgba(31,119,180,0.15)',
                line=dict(width=0), showlegend=False, hoverinfo='skip',
            ))
            fig.add_trace(go.Scatter(
                x=gc, y=mean_col,
                mode='lines', line=dict(color='#1f77b4', width=2.5),
                name=f'{"Left" if side == "L" else "Right"} hip angle',
                hovertemplate='%{x:.0f}% GC<br>%{y:.1f}°<extra></extra>',
            ))
            fig.add_hline(y=0, line_color='#666666', line_width=1,
                          line_dash='dot', opacity=0.7)
            fig.update_layout(
                title=dict(
                    text=f'{"Left" if side == "L" else "Right"} hip — sagittal angle',
                    x=0.5, xanchor='center', font=dict(size=15),
                ),
                height=330, margin=dict(l=65, r=25, t=55, b=60),
                plot_bgcolor='white', paper_bgcolor='white',
                xaxis_title='Gait cycle (%: heel strike → next same-foot heel strike)',
                yaxis_title='Hip angle (°)<br>Flexion (+) / Extension (−)',
                showlegend=False,
            )
            fig.update_xaxes(showgrid=True, gridcolor='#e5e7eb',
                             tickmode='array', tickvals=[0, 20, 40, 60, 80, 100])
            fig.update_yaxes(showgrid=True, gridcolor='#e5e7eb',
                             range=shared_y_range, zeroline=False)
            st.plotly_chart(fig, width='stretch')

    st.divider()

    if st.session_state.side_guess is not None:
        if st.button('Reset my side-identification answer'):
            _reset_side_identification()
            st.rerun()

    btn_col1, btn_col2, _ = st.columns([1, 1, 2])
    with btn_col1:
        if st.button('Left Side', width='stretch'):
            st.session_state.side_guess           = 'L'
            st.session_state.side_feedback_shown  = False
    with btn_col2:
        if st.button('Right Side', width='stretch'):
            st.session_state.side_guess           = 'R'
            st.session_state.side_feedback_shown  = False

    if st.session_state.side_guess is not None:
        st.markdown(f'*Your selection: **{"Left" if st.session_state.side_guess == "L" else "Right"} Side***')
        if st.button('Lock in my answer', type='primary'):
            st.session_state.side_feedback_shown = True

    if st.session_state.side_feedback_shown:
        guess   = st.session_state.side_guess
        correct = st.session_state.oa_side
        opp     = 'L' if correct == 'R' else 'R'
        if guess == correct:
            st.success(
                f'✓ Correct — the **{correct} side** is the affected hip. '
                f'All subsequent graphs and metrics will be labelled '
                f'"Affected ({correct})" and "Unaffected ({opp})".'
            )
            st.session_state.side_identified = True
            if st.button('Continue to Stage 2 →', type='primary'):
                st.session_state.stage = 2
                st.rerun()
        else:
            st.warning(
                'Not quite — look for reduced range of motion and a flattened '
                'waveform shape. The affected hip typically moves less freely '
                'and shows a smaller peak-to-peak range. Try again.'
            )
            st.session_state.side_guess          = None
            st.session_state.side_feedback_shown = False


# ── Stage 2: Explore Trials ────────────────────────────────────────────────────

def render_stage2():
    st.title('Stage 2 — Explore Trials')
    st.markdown(
        'Work through each session below. First identify heel strikes from the '
        'vertical motion of the heel marker. Then explore another biomechanical '
        'variable and select one complete gait cycle from heel strike to heel strike.'
    )

    data      = st.session_state.patient_data
    oa_side   = st.session_state.oa_side
    sessions  = ['M0', 'M6', 'HEA']
    confirmed = st.session_state.stage2_confirmed

    unlocked = [s for i, s in enumerate(sessions)
                if i == 0 or confirmed[sessions[i - 1]]]

    next_session = next((s for s in unlocked if not confirmed[s]), None)
    if next_session and any(confirmed.values()):
        st.warning(
            f'### NEXT: OPEN THE **{next_session}** TAB BELOW\n'
            'Your previous session is saved. The next dataset is in a separate '
            'tab so the sessions stay visually distinct.'
        )
    tab_labels = [
        f'{"✓ " if confirmed[s] else "➡ NEXT: " if s == next_session and any(confirmed.values()) else ""}{s}'
        for s in unlocked
    ]
    if next_session and any(confirmed.values()):
        next_tab_number = unlocked.index(next_session) + 1
        st.markdown(
            f'''<style>
            [role="tablist"] [data-testid="stTab"][data-key="{next_tab_number - 1}"],
            [role="tablist"] [data-testid="stTab"][data-key="{next_tab_number - 1}"] p {{
                color:#fff200 !important;
                font-weight:900 !important;
                text-shadow:0 1px 2px #000, 0 0 4px rgba(0,0,0,.75);
            }}
            </style>''',
            unsafe_allow_html=True,
        )
    tabs = st.tabs(tab_labels)

    for tab, session in zip(tabs, unlocked):
        with tab:
            if confirmed[session]:
                following = next((s for s in unlocked if not confirmed[s]), None)
                st.success(f'Session {session} confirmed — your reference cycle is stored.')
                if following:
                    st.markdown(
                        f'### ➡ Continue by clicking the **{following}** tab above.'
                    )
                st.info(
                    'To reset completed work, use **↻ Reset current stage** at the '
                    'top of the left sidebar.'
                )
                continue
            reset_note = (
                'Reset this session and any later session work'
                if session != 'HEA' else 'Reset this session work')
            if st.button(reset_note, key=f'reset_stage2_{session}'):
                _reset_stage2_from(session)
                st.rerun()
            _render_stage2_session(session, data, oa_side)

    if all(confirmed.values()):
        st.success('All three sessions confirmed. Stage 3 is now unlocked.')
        if st.button('Proceed to Full Analysis →', type='primary'):
            st.session_state.stage = 3
            st.rerun()


def _render_stage2_session(session: str, data: dict, oa_side: str):
    import plotly.graph_objects as go

    side_vars = get_side_vars(oa_side)
    VAR_OPTIONS = {
        f'Affected ({oa_side}) Hip Angle — Sagittal': (
            side_vars['hip_angles'], 0,
            'Sagittal hip angle (°; + flexion / − extension)'),
        f'Affected ({oa_side}) Hip Angle — Frontal': (
            side_vars['hip_angles'], 1, 'Frontal hip angle (°)'),
        f'Unaffected Hip Angle — Sagittal': (
            side_vars['opp_hip_angles'], 0,
            'Sagittal hip angle (°; + flexion / − extension)'),
        f'Affected ({oa_side}) GRF — Vertical': (
            side_vars['grf'], 2, 'Vertical force (% body weight)'),
        f'Affected ({oa_side}) GRF — Ant-Post': (
            side_vars['grf'], 1, 'Anterior–posterior force (% body weight)'),
    }

    s_data = data.get(session, {})

    # Establish the trial and heel-height baseline before introducing any
    # abstract biomechanical variable.
    if USE_LOCAL:
        folder_map = get_local_session_folders(
            st.session_state.patient_id, LOCAL_SPECS_DIR,
            st.session_state.hea_id)
        trial_names = list_trials(folder_map[session])
    else:
        trial_names = ['Synthetic trial 01', 'Synthetic trial 02']
    trial_key = f'stage2_trial_{session}'
    trial_name = st.selectbox(
        'Trial', trial_names, key=trial_key,
        on_change=_reset_stage2_from, args=(session,),
        help='Changing the trial clears marks and gait windows for this and later sessions.',
    )

    if USE_LOCAL:
        c3d_path = os.path.join(folder_map[session], trial_name)
        heel_time, heel_signal, heel_hs_times = get_trial_waveform(
            c3d_path, 'RHEE', 2)
    else:
        heel_time, heel_signal, heel_hs_times = None, None, None

    if heel_time is None:
        heel_time, _, heel_hs_times = synthesize_raw_waveform(np.zeros(101))
        heel_signal = _synthesize_heel_height(heel_time, heel_hs_times)

    if not _render_heel_strike_checkpoint(
            session, trial_name, heel_time, heel_signal, heel_hs_times):
        return

    if not _render_heel_cycle_checkpoint(
            session, heel_time, heel_signal, heel_hs_times):
        return

    st.markdown('#### Checkpoint C — Transfer the gait cycle')
    if st.session_state.stage2_transfer_acknowledged[session]:
        st.success('Transfer challenge unlocked — same gait events, new signal.')
    st.markdown(
        'Choose a variable, notice how its repeating shape differs from heel '
        'height, and place the shaded window between two consecutive same-foot '
        'heel strikes.'
    )

    var_key = f'stage2_var_{session}'
    var_label = st.selectbox(
        'Variable to explore', list(VAR_OPTIONS.keys()), key=var_key)
    var_name, col_idx, ylabel = VAR_OPTIONS[var_label]

    if st.session_state.stage2_transfer_acknowledged[session]:
        st.info(
            f'**From heel height to {var_label}**\n\n'
            f'{_transfer_signal_context(var_label)}\n\n'
            'The heel strikes have not moved in time—only the measurement and '
            'the resulting waveform shape have changed.'
        )

    if USE_LOCAL:
        time, signal, hs_times = get_trial_waveform(
            c3d_path, var_name, col_idx)
    else:
        time, signal, hs_times = None, None, None
    if time is None:
        mean_col = s_data.get(var_name, {}).get(
            'mean', np.zeros((101, 3)))[:, col_idx]
        time, signal, hs_times = synthesize_raw_waveform(mean_col)

    sample_rate  = 100 if USE_MOCK else _infer_sample_rate(time)
    hs_frames    = (hs_times * sample_rate).astype(int)
    total_frames = len(signal)
    win_width_f  = compute_window_width(hs_frames) if len(hs_frames) >= 2 else int(total_frames // (len(hs_times) + 1))
    win_width_t  = win_width_f / sample_rate

    slider_key = f'stage2_slider_{session}_{var_label}'
    slider_t   = st.slider(
        '↔ DRAG ME — move the gait-cycle window',
        min_value=float(time[0]),
        max_value=max(0.01, float(time[-1] - win_width_t)),
        value=float(time[0]),
        step=0.01,
        format='%.2fs',
        key=slider_key,
    )
    slider_f = int(slider_t * sample_rate)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=time, y=signal, mode='lines',
        line=dict(color='#1f77b4', width=1.8),
        hovertemplate='t=%{x:.2f}s<br>%{y:.2f}<extra></extra>',
        name='Signal',
    ))
    for hs in hs_times:
        fig.add_vline(x=float(hs), line_dash='dash',
                      line_color='#d62728', line_width=1.2, opacity=0.7)
    fig.add_vrect(
        x0=slider_t, x1=slider_t + win_width_t,
        fillcolor='rgba(31,119,180,0.15)',
        line=dict(color='#1f77b4', width=2),
        annotation_text='Your window', annotation_position='top left',
        annotation_font_size=11,
    )
    fig.update_layout(
        height=310, margin=dict(l=75, r=25, t=35, b=65),
        plot_bgcolor='white', paper_bgcolor='white',
        xaxis_title='Time (s)', yaxis_title=ylabel,
        showlegend=False,
        font=dict(color='#111827', size=14),
    )
    fig.update_xaxes(
        showgrid=True, gridcolor='#d1d5db', gridwidth=1,
        tickfont=dict(color='#111827', size=13),
        title_font=dict(color='#111827', size=15),
        linecolor='#374151', linewidth=1.5, ticks='outside', tickcolor='#374151',
    )
    fig.update_yaxes(
        showgrid=True, gridcolor='#d1d5db', gridwidth=1,
        tickfont=dict(color='#111827', size=13),
        title_font=dict(color='#111827', size=15),
        linecolor='#374151', linewidth=1.5, ticks='outside', tickcolor='#374151',
        zeroline=True, zerolinecolor='#6b7280', zerolinewidth=1.5,
    )
    st.plotly_chart(fig, width='stretch')
    st.caption(
        'Dashed lines = the heel strikes you identified. The shaded region '
        'should begin at one line and end at the next same-foot heel strike.'
    )

    if not st.session_state.stage2_transfer_acknowledged[session]:
        _render_transfer_gate(session, var_label)
        return

    check_key = f'check_{session}'
    if st.button('Check if my selected region is correct', key=check_key):
        valid, hint = validate_window(slider_f, win_width_f, hs_frames, total_frames)
        if valid:
            ref_cycles = {}
            for vn in [side_vars['hip_angles'], side_vars['hip_moment'],
                       side_vars['hip_power'], side_vars['grf'],
                       side_vars['opp_grf'], 'CentreOfMass']:
                raw_mean = s_data.get(vn, {}).get('mean')
                if raw_mean is not None:
                    ref_cycles[vn] = raw_mean
            prev = dict(st.session_state.reference_cycles)
            prev[session] = ref_cycles
            st.session_state.reference_cycles          = prev
            st.session_state.stage2_confirmed[session] = True
            st.success('✓ Correct — window captures one complete gait cycle. Moving to next session.')
            st.rerun()
        else:
            st.warning(f'Not quite — {hint}')


def _render_heel_cycle_checkpoint(
    session: str,
    time: np.ndarray,
    signal: np.ndarray,
    hs_times: np.ndarray,
) -> bool:
    """Have students define a gait cycle using the learned heel signal."""
    import plotly.graph_objects as go

    if st.session_state.stage2_heel_cycle_confirmed[session]:
        st.success(
            'Heel-height gait cycle confirmed: one right heel strike to the '
            'next right heel strike.'
        )
        return True

    st.markdown('#### Checkpoint B — Highlight one full gait cycle')
    st.markdown(
        'Stay with the same heel-height graph. Move the shaded window so it '
        'starts at one heel-strike valley and ends at the next heel-strike '
        'valley. That interval is one complete gait cycle for the right foot.'
    )

    sample_rate = _infer_sample_rate(time)
    hs_frames = (np.asarray(hs_times) * sample_rate).astype(int)
    total_frames = len(signal)
    win_width_f = compute_window_width(hs_frames)
    win_width_t = win_width_f / sample_rate
    min_time = float(time[0])
    max_time = float(time[-1] - win_width_t)

    slider_t = st.slider(
        '↔ DRAG ME — move the gait-cycle window',
        min_value=min_time,
        max_value=max_time,
        value=min_time,
        step=0.01,
        format='%.2fs',
        key=f'stage2_heel_slider_{session}',
    )
    slider_f = int(slider_t * sample_rate)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=time, y=signal, mode='lines',
        line=dict(color='#1f4e79', width=2),
        name='Right heel height',
        hovertemplate='Time: %{x:.2f}s<br>Heel height: %{y:.1f} mm<extra></extra>',
    ))
    correct_marks = st.session_state.stage2_hs_correct[session]
    for mark in correct_marks:
        idx = int(np.argmin(np.abs(time - mark)))
        fig.add_trace(go.Scatter(
            x=[float(time[idx])], y=[float(signal[idx])], mode='markers',
            marker=dict(
                size=15, color='#15803d', symbol='x',
                line=dict(width=3, color='#15803d'),
            ),
            name='Your confirmed heel strike', showlegend=False,
            hovertemplate='Your confirmed heel strike: %{x:.2f}s<extra></extra>',
        ))
    if st.session_state.stage2_heel_cycle_hint_visible[session]:
        for hs in hs_times:
            fig.add_vline(
                x=float(hs), line_dash='dash', line_color='#15803d',
                line_width=1.5, opacity=0.75,
            )
    fig.add_vrect(
        x0=slider_t, x1=slider_t + win_width_t,
        fillcolor='rgba(37,99,235,0.16)',
        line=dict(color='#2563eb', width=2),
        annotation_text='Your gait-cycle window',
        annotation_position='top left', annotation_font_size=11,
    )
    fig.update_layout(
        height=340, margin=dict(l=75, r=25, t=30, b=65),
        plot_bgcolor='white', paper_bgcolor='white',
        xaxis_title='Time (s)', yaxis_title='Right heel height (mm)',
        showlegend=False, font=dict(color='#111827', size=14),
    )
    fig.update_xaxes(
        showgrid=True, gridcolor='#d1d5db',
        tickfont=dict(color='#111827', size=13),
        title_font=dict(color='#111827', size=15),
        linecolor='#374151', linewidth=1.5, ticks='outside',
    )
    fig.update_yaxes(
        showgrid=True, gridcolor='#d1d5db',
        tickfont=dict(color='#111827', size=13),
        title_font=dict(color='#111827', size=15),
        linecolor='#374151', linewidth=1.5, ticks='outside',
    )
    st.plotly_chart(fig, width='stretch')
    if st.session_state.stage2_heel_cycle_hint_visible[session]:
        st.caption(
            'Green X marks are the heel strikes you identified. Because your '
            'first window was not correct, dashed guides are now shown as a hint.'
        )
    else:
        st.caption(
            'Green X marks are the heel strikes you identified. Use their '
            'repeating positions to place one complete valley-to-valley window.'
        )

    cycle_feedback = st.session_state.stage2_heel_cycle_feedback[session]
    if cycle_feedback:
        st.warning(f'Not quite — {cycle_feedback}')

    if st.button('Check my heel-height gait cycle',
                 key=f'check_heel_cycle_{session}', type='primary'):
        valid, hint = validate_window(
            slider_f, win_width_f, hs_frames, total_frames)
        if valid:
            confirmed = dict(st.session_state.stage2_heel_cycle_confirmed)
            confirmed[session] = True
            st.session_state.stage2_heel_cycle_confirmed = confirmed
            st.success(
                'Correct — the window begins at one right heel strike and ends '
                'at the next. You have identified one complete gait cycle.'
            )
            st.rerun()
        else:
            hint_visible = dict(
                st.session_state.stage2_heel_cycle_hint_visible)
            hint_visible[session] = True
            st.session_state.stage2_heel_cycle_hint_visible = hint_visible
            feedback = dict(st.session_state.stage2_heel_cycle_feedback)
            feedback[session] = hint
            st.session_state.stage2_heel_cycle_feedback = feedback
            st.rerun()

    return False


def _render_heel_strike_checkpoint(
    session: str,
    trial_name: str,
    time: np.ndarray,
    signal: np.ndarray,
    hs_times: np.ndarray,
) -> bool:
    """Teach heel-strike recognition before revealing event markers."""
    import plotly.graph_objects as go

    if st.session_state.stage2_hs_identified[session]:
        st.success(
            'Heel strikes identified. Now use those events to select one '
            'complete same-foot gait cycle.'
        )
        return True

    available_hs = np.unique(np.asarray(hs_times, dtype=float))
    target_count = min(3, len(available_hs))
    if target_count < 2:
        st.warning(
            'This trial does not contain enough heel-strike events for the '
            'recognition exercise. Choose another trial above.'
        )
        return False

    st.markdown('#### Checkpoint A — Find the heel strikes')
    st.markdown(
        f'This graph shows the **vertical height of the right heel marker**. '
        f'Click **{target_count} valleys** where you think the heel reaches the '
        'floor to begin a new step. During swing the heel rises; around contact '
        'it descends to a low point. Each click leaves a red mark, and you can '
        'undo before submitting.'
    )
    st.caption(
        f'Variable: Right heel-marker vertical position (RHEE-Z) · '
        f'Trial: {trial_name} · Horizontal axis: time (s) · '
        'Vertical axis: heel height above the lab origin (mm)'
    )

    marks = list(st.session_state.stage2_hs_marks[session])
    confirmed_correct = list(st.session_state.stage2_hs_correct[session])
    hint_lines = list(st.session_state.stage2_hs_hints[session])

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=time, y=signal, mode='lines+markers',
        line=dict(color='#1f4e79', width=2),
        marker=dict(size=7, color='rgba(31,78,121,0.01)'),
        name='Right heel height',
        hovertemplate='Time: %{x:.2f}s<br>Heel height: %{y:.1f} mm<extra></extra>',
    ))
    for mark in marks:
        idx = int(np.argmin(np.abs(time - mark)))
        is_confirmed = any(abs(mark - known) < 1e-6
                           for known in confirmed_correct)
        fig.add_trace(go.Scatter(
            x=[float(time[idx])], y=[float(signal[idx])], mode='markers',
            marker=dict(
                size=13,
                color='#15803d' if is_confirmed else '#dc2626',
                symbol='x' if is_confirmed else 'circle',
                line=dict(width=2, color='white'),
            ),
            name='Confirmed heel strike' if is_confirmed else 'Your mark',
            showlegend=False,
            hovertemplate='Your mark: %{x:.2f}s<extra></extra>',
        ))
    for hint_time in hint_lines:
        fig.add_vline(
            x=float(hint_time), line_dash='dash', line_color='#dc2626',
            line_width=1.5, opacity=0.8,
            annotation_text='Example heel strike',
            annotation_position='top left',
        )
    fig.update_layout(
        height=340, margin=dict(l=60, r=25, t=25, b=60),
        plot_bgcolor='white', paper_bgcolor='white',
        xaxis_title='Time (s)', yaxis_title='Right heel height (mm)',
        showlegend=False, clickmode='event+select',
    )
    fig.update_xaxes(showgrid=True, gridcolor='#e5e7eb')
    fig.update_yaxes(showgrid=True, gridcolor='#e5e7eb')

    chart_rev = st.session_state.stage2_hs_chart_rev[session]
    event = st.plotly_chart(
        fig, width='stretch',
        key=f'hs_checkpoint_{session}_{trial_name}_{chart_rev}',
        on_select='rerun', selection_mode='points',
    )
    try:
        selected_points = event.selection.points
    except (AttributeError, KeyError, TypeError):
        selected_points = []

    if selected_points:
        selected_x = float(selected_points[-1]['x'])
        last_x = st.session_state.stage2_last_point[session]
        if (last_x is None or abs(selected_x - last_x) > 1e-9) and len(marks) < target_count:
            marks.append(selected_x)
            updated_marks = dict(st.session_state.stage2_hs_marks)
            updated_marks[session] = marks
            st.session_state.stage2_hs_marks = updated_marks
            updated_last = dict(st.session_state.stage2_last_point)
            updated_last[session] = selected_x
            st.session_state.stage2_last_point = updated_last
            st.rerun()

    feedback = st.session_state.stage2_hs_feedback[session]
    if feedback:
        level, message = feedback
        if level == 'warning':
            st.warning(message)
        else:
            st.info(message)

    st.caption(f'{len(marks)} of {target_count} marks placed')
    undo_col, submit_col = st.columns([1, 2])
    with undo_col:
        if st.button('Undo last mark', key=f'undo_hs_{session}',
                     disabled=not marks, width='stretch'):
            marks.pop()
            updated_marks = dict(st.session_state.stage2_hs_marks)
            updated_marks[session] = marks
            st.session_state.stage2_hs_marks = updated_marks
            _reset_hs_chart_selection(session)
            st.rerun()
    with submit_col:
        if st.button(
            'Submit heel-strike marks', key=f'submit_hs_{session}',
            type='primary', disabled=len(marks) != target_count,
            width='stretch',
        ):
            correct, incorrect = match_heel_strike_marks(
                marks, available_hs, tolerance_seconds=0.12)
            if len(correct) == target_count:
                updated_identified = dict(st.session_state.stage2_hs_identified)
                updated_identified[session] = True
                st.session_state.stage2_hs_identified = updated_identified
                updated_correct = dict(st.session_state.stage2_hs_correct)
                updated_correct[session] = correct
                st.session_state.stage2_hs_correct = updated_correct
                st.success(
                    f'All {target_count} correct — those repeating events are '
                    'right heel strikes. Next, use two consecutive strikes to '
                    'define one complete gait cycle.'
                )
                st.rerun()

            updated_marks = dict(st.session_state.stage2_hs_marks)
            updated_marks[session] = correct
            st.session_state.stage2_hs_marks = updated_marks
            updated_correct = dict(st.session_state.stage2_hs_correct)
            updated_correct[session] = correct
            st.session_state.stage2_hs_correct = updated_correct
            updated_feedback = dict(st.session_state.stage2_hs_feedback)
            if correct:
                updated_feedback[session] = (
                    'warning',
                    f'{len(correct)}/{target_count} correct. Correct marks are '
                    'now green and will stay in place. Add the remaining '
                    'mark(s) at a similar repeating position in the waveform.',
                )
            else:
                updated_feedback[session] = (
                    'info',
                    'None of those marks aligned with a heel strike. One '
                    'example is now shown. Follow the waveform forward and '
                    'look for where that pattern repeats.',
                )
                updated_hints = dict(st.session_state.stage2_hs_hints)
                updated_hints[session] = [float(available_hs[0])]
                st.session_state.stage2_hs_hints = updated_hints
            st.session_state.stage2_hs_feedback = updated_feedback
            _reset_hs_chart_selection(session)
            st.rerun()

    return False


def _synthesize_heel_height(time: np.ndarray, hs_times: np.ndarray) -> np.ndarray:
    """Create a valley-at-contact heel trajectory for mock/fallback mode."""
    time = np.asarray(time, dtype=float)
    hs_times = np.sort(np.asarray(hs_times, dtype=float))
    if len(hs_times) >= 2:
        period = float(np.median(np.diff(hs_times)))
        origin = float(hs_times[0])
    else:
        period = max(float(time[-1] - time[0]) / 3.0, 0.5)
        origin = float(time[0])
    phase = (time - origin) / period
    return 42.0 + 105.0 * np.sin(np.pi * phase) ** 2


def _reset_hs_chart_selection(session: str):
    revisions = dict(st.session_state.stage2_hs_chart_rev)
    revisions[session] += 1
    st.session_state.stage2_hs_chart_rev = revisions
    last_points = dict(st.session_state.stage2_last_point)
    last_points[session] = None
    st.session_state.stage2_last_point = last_points


def _infer_sample_rate(time):
    if len(time) < 2:
        return 100
    avg_dt = np.mean(np.diff(time[:min(100, len(time))]))
    return int(round(1.0 / avg_dt)) if avg_dt > 0 else 100


# ── Stage 3: Full Analysis ─────────────────────────────────────────────────────

def _render_plane_orientation_visual():
    """Give sagittal-plane context without adding another learning step."""
    st.markdown(
        """
        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));
                    gap:14px;margin:4px 0 16px;padding:14px;border-radius:14px;
                    background:#f8fafc;border:2px solid #7dd3fc;color:#0f172a">
          <div style="position:relative;min-height:205px;border-radius:12px;
                      background:#e0f2fe;overflow:hidden">
            <svg viewBox="0 0 320 205" role="img"
                 aria-label="Side view of a person with the sagittal plane highlighted"
                 style="display:block;width:100%;height:205px">
              <rect x="67" y="13" width="186" height="178" rx="12"
                    fill="#38bdf8" fill-opacity="0.25" stroke="#0284c7"
                    stroke-width="2" stroke-dasharray="7 5"/>
              <text x="160" y="34" text-anchor="middle" fill="#075985"
                    font-size="13" font-weight="800">SAGITTAL PLANE</text>
              <circle cx="160" cy="62" r="19" fill="#f8fafc" stroke="#0f172a" stroke-width="4"/>
              <path d="M177 59 L187 64 L177 68" fill="none" stroke="#0f172a" stroke-width="3"/>
              <path d="M158 82 L153 128 M153 94 L130 117 M153 95 L178 113"
                    fill="none" stroke="#0f172a" stroke-width="6" stroke-linecap="round"/>
              <circle cx="153" cy="128" r="6" fill="#0f172a"/>
              <path d="M153 129 L126 166 L112 184 M154 129 L178 164 L190 183"
                    fill="none" stroke="#0f172a" stroke-width="7" stroke-linecap="round"/>
              <path d="M143 135 Q112 132 94 150" fill="none" stroke="#9a3412" stroke-width="3"/>
              <path d="M94 150 L99 140 M94 150 L105 150" fill="none" stroke="#9a3412" stroke-width="3"/>
              <text x="79" y="169" text-anchor="middle" fill="#7c2d12"
                    font-size="11" font-weight="800">EXTENSION</text>
              <path d="M163 134 Q197 130 219 147" fill="none" stroke="#166534" stroke-width="3"/>
              <path d="M219 147 L208 147 M219 147 L214 137" fill="none" stroke="#166534" stroke-width="3"/>
              <text x="236" y="166" text-anchor="middle" fill="#14532d"
                    font-size="11" font-weight="800">FLEXION</text>
            </svg>
          </div>
          <div style="display:flex;flex-direction:column;justify-content:center;padding:4px 6px">
            <div style="font-size:0.78rem;font-weight:900;letter-spacing:0.08em;
                        color:#0369a1;margin-bottom:5px">HOW ARE WE VIEWING THE BODY?</div>
            <div style="font-size:1.2rem;font-weight:850;margin-bottom:8px">
              Sagittal plane = side view
            </div>
            <div style="line-height:1.5;margin-bottom:10px">
              Imagine watching someone walk from the side. The sagittal plane
              divides the body into left and right portions, so it lets us see
              the thigh move <strong>forward and backward</strong> at the hip.
            </div>
            <div style="padding:9px 11px;border-radius:9px;background:#ffffff;
                        border-left:5px solid #0284c7;line-height:1.45">
              <strong>On the graph:</strong> positive values indicate flexion
              (thigh forward); negative values indicate extension (thigh behind).
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sagittal_movement_visual():
    st.markdown(
        """
        <div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));
                    gap:12px;margin:8px 0 18px">
          <div style="padding:14px;border-radius:12px;background:#ffedd5;
                      border:2px solid #fdba74;color:#431407">
            <div style="font-size:1.7rem">🧍 ←</div>
            <strong>1. Stance (0–60%)</strong><br>
            <span>Heel strike begins stance. The body moves over the planted foot and the thigh travels behind.</span>
          </div>
          <div style="padding:14px;border-radius:12px;background:#fef3c7;
                      border:2px solid #f59e0b;color:#451a03">
            <div style="font-size:1.7rem">🦶 ↗</div>
            <strong>2. Toe-off (~60%)</strong><br>
            <span>The dotted line marks the transition from stance to swing—not a heel strike.</span>
          </div>
          <div style="padding:14px;border-radius:12px;background:#dcfce7;
                      border:2px solid #86efac;color:#052e16">
            <div style="font-size:1.7rem">→ 🦵</div>
            <strong>3. Swing (60–100%)</strong><br>
            <span>The leg comes forward again, returning the hip to flexion before the next heel strike.</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _fmt_degree(value):
    return '—' if value is None else f'{value:.1f}°'


def _signed_degree(value):
    return '—' if value is None else f'{value:+.1f}°'


def _render_stage3a_kinematics_lesson(processed: dict, oa_side: str) -> bool:
    """Guide observation and interpretation before exposing the dashboard."""
    st.header('Stage 3A — Read the movement before the numbers')
    st.markdown(
        'Let’s begin with one question that matters clinically: **does the '
        'affected hip move behind the body normally during stance?** We will '
        'look at the waveform first, make a prediction, and only then reveal '
        'the calculated values.'
    )

    with st.expander('Quick movement picture — what does this angle represent?',
                     expanded=True):
        _render_plane_orientation_visual()
        _render_sagittal_movement_visual()
        st.info(
            '**How this connects to the graph below:** The card colours match '
            'the shaded phases on the graph. The three cards show the '
            'movement sequence represented along the graph’s horizontal axis. '
            'Follow each curve from heel strike, through stance, and into swing. '
            '**Values above zero show the thigh moving in front of the pelvis '
            '(flexion); values below zero show it moving behind the pelvis '
            '(extension).** The cards explain the movement pattern; the curves '
            'below contain this patient’s measured data.'
        )

    st.plotly_chart(
        fig_sagittal_hip_lesson(processed, oa_side),
        width='stretch', key='stage3a_sagittal_figure',
    )
    st.info(
        '**How to read it:** Start with the green HEA curve as the healthy '
        'reference. Then compare red M0 with blue M6. Look especially at the '
        'lowest part of each curve during stance—that is where the hip reaches '
        'its greatest extension.'
    )

    prediction_options = [
        'M6 appears to move closer to the healthy extension pattern',
        'M6 appears to show little meaningful change from M0',
        'M6 appears to move farther away from the healthy extension pattern',
    ]
    prediction = st.radio(
        'Before seeing any calculated values, what does the graph suggest?',
        prediction_options,
        key='stage3a_prediction', index=None,
        disabled=st.session_state.stage3a_prediction_submitted,
    )
    if st.button(
            'Lock in my visual prediction', type='primary',
            disabled=prediction is None or
            st.session_state.stage3a_prediction_submitted):
        st.session_state.stage3a_prediction_submitted = True
        st.rerun()

    if not st.session_state.stage3a_prediction_submitted:
        st.caption('No numbers yet—the point is to practise reading the waveform.')
        return False

    st.success(
        f'Prediction recorded: **{st.session_state.stage3a_prediction}**. '
        'Now let’s test that visual impression against this patient’s values.'
    )
    if not st.session_state.stage3a_metrics_revealed:
        if st.button('Reveal the patient-specific metrics →', type='primary'):
            st.session_state.stage3a_metrics_revealed = True
            st.rerun()
        return False

    metrics = build_sagittal_lesson_metrics(processed, oa_side)
    m0, m6, hea = metrics['M0'], metrics['M6'], metrics['HEA']
    rows = [
        {
            'Metric': 'Peak hip flexion',
            'M0': _fmt_degree(m0['peak_flexion']),
            'M6': _fmt_degree(m6['peak_flexion']),
            'HEA': _fmt_degree(hea['peak_flexion']),
            'M0 → M6': _signed_degree(
                m6['peak_flexion'] - m0['peak_flexion']
                if None not in (m0['peak_flexion'], m6['peak_flexion']) else None),
            'Remaining gap to HEA': _fmt_degree(
                abs(m6['peak_flexion'] - hea['peak_flexion'])
                if None not in (m6['peak_flexion'], hea['peak_flexion']) else None),
        },
        {
            'Metric': 'Peak hip extension',
            'M0': _fmt_degree(m0['peak_extension']),
            'M6': _fmt_degree(m6['peak_extension']),
            'HEA': _fmt_degree(hea['peak_extension']),
            'M0 → M6': _signed_degree(
                m6['peak_extension'] - m0['peak_extension']
                if None not in (m0['peak_extension'], m6['peak_extension']) else None),
            'Remaining gap to HEA': _fmt_degree(m6['extension_deficit']),
        },
        {
            'Metric': 'Total sagittal range of motion',
            'M0': _fmt_degree(m0['sagittal_rom']),
            'M6': _fmt_degree(m6['sagittal_rom']),
            'HEA': _fmt_degree(hea['sagittal_rom']),
            'M0 → M6': _signed_degree(
                m6['sagittal_rom'] - m0['sagittal_rom']
                if None not in (m0['sagittal_rom'], m6['sagittal_rom']) else None),
            'Remaining gap to HEA': _fmt_degree(
                abs(m6['sagittal_rom'] - hea['sagittal_rom'])
                if None not in (m6['sagittal_rom'], hea['sagittal_rom']) else None),
        },
        {
            'Metric': 'Extension deficit vs. HEA',
            'M0': _fmt_degree(m0['extension_deficit']),
            'M6': _fmt_degree(m6['extension_deficit']),
            'HEA': '0.0° (reference)',
            'M0 → M6': _signed_degree(
                m6['extension_deficit'] - m0['extension_deficit']
                if None not in (m0['extension_deficit'], m6['extension_deficit']) else None),
            'Remaining gap to HEA': _fmt_degree(m6['extension_deficit']),
        },
    ]

    st.subheader('Patient-specific sagittal metrics')
    st.dataframe(rows, width='stretch', hide_index=True)
    st.caption(
        'A negative peak-extension value means the thigh travelled behind the '
        'pelvis. For the extension-deficit row, smaller is closer to the healthy '
        'reference.'
    )

    recovery = classify_extension_recovery(metrics)
    conclusions = {
        'recovered': 'Extension recovered to approximately the healthy value',
        'improved_incomplete': 'Extension improved, but there is still room for improvement',
        'little_change': 'Extension changed very little relative to M0',
        'worsened': 'Extension moved farther away from the healthy value',
        'unavailable': 'There is not enough valid data to classify recovery',
    }
    conclusion = st.radio(
        'Which conclusion is best supported by the extension values?',
        [conclusions[k] for k in (
            'recovered', 'improved_incomplete', 'little_change', 'worsened')],
        key='stage3a_conclusion', index=None,
    )
    if st.button('Check my interpretation', disabled=conclusion is None):
        expected = conclusions[recovery]
        st.session_state.stage3a_conclusion_checked = True
        st.session_state.stage3a_conclusion_correct = conclusion == expected
        st.rerun()

    if st.session_state.stage3a_conclusion_checked:
        if st.session_state.stage3a_conclusion_correct:
            st.success(
                f'Yes — **{conclusions[recovery].lower()}**. This is the key '
                'distinction: improvement does not automatically mean '
                'normalization.'
            )
        else:
            st.warning(
                'Recheck the extension-deficit row. Compare the size of the M0 '
                'gap with the M6 gap, and then ask whether the M6 gap is close '
                'to zero.'
            )

    if st.session_state.stage3a_conclusion_correct:
        if st.button('Complete Stage 3A and continue →', type='primary'):
            st.session_state.stage3a_complete = True
            st.rerun()

    return st.session_state.stage3a_complete


def _render_stage3b_loading_literacy(processed: dict, oa_side: str) -> bool:
    """Briefly confirm loading literacy before unlocking report outputs."""
    st.header('Stage 3B — Read the loading graph')
    st.markdown(
        'One final check before generating the report package: this graph shows '
        'how strongly each foot pushes against the ground during the gait cycle.'
    )
    st.plotly_chart(
        fig_loading_literacy(processed, oa_side),
        width='stretch', key='stage3b_loading_figure',
    )
    st.info(
        '**Keep it simple:** `% body weight` scales force to the person’s size. '
        'A value near 100% means the vertical force is approximately equal to '
        'that person’s body weight at that instant.'
    )

    force_answer = st.radio(
        'What does 100% body weight mean on this graph?',
        [
            'The vertical ground force equals approximately one body weight',
            'The patient has completed 100% of the gait cycle',
            'The foot is carrying all available force-plate capacity',
        ],
        key='stage3b_force_meaning', index=None,
    )
    symmetry_answer = st.radio(
        'If M6 becomes more symmetrical between limbs, does that alone prove loading is normal?',
        [
            'No — both limbs could be similar while still differing from HEA',
            'Yes — symmetry automatically means healthy loading',
        ],
        key='stage3b_symmetry', index=None,
    )
    if st.button(
            'Check my loading interpretation', type='primary',
            disabled=force_answer is None or symmetry_answer is None):
        st.session_state.stage3b_checked = True
        st.session_state.stage3b_complete = (
            force_answer ==
            'The vertical ground force equals approximately one body weight'
            and symmetry_answer ==
            'No — both limbs could be similar while still differing from HEA'
        )
        st.rerun()

    if st.session_state.stage3b_checked:
        if st.session_state.stage3b_complete:
            st.success(
                'Exactly. Symmetry is useful, but it must be interpreted '
                'alongside the healthy comparator and the waveform itself.'
            )
        else:
            st.warning(
                'Take another look at the 100% reference and the HEA curves. '
                'Two limbs can match one another without matching healthy loading.'
            )
    return st.session_state.stage3b_complete


def render_stage3():
    st.title('Stage 3 — Guided Analysis')
    st.markdown(
        'Now we will turn the gait cycles you found into biomechanical '
        'evidence—one movement question at a time.'
    )

    if st.session_state.analysis_results is not None:
        st.info(
            'Need to restart this analysis? The **↻ Reset current stage** button is '
            'always available near the top of the left sidebar. It keeps your '
            'patient and completed gait-cycle selections.'
        )

    data    = st.session_state.patient_data
    oa_side = st.session_state.oa_side
    ref_cyc = st.session_state.reference_cycles

    if st.session_state.analysis_results is None:
        if st.button('Run Full Analysis', type='primary'):
            processed  = {}
            log_lines  = []
            progress   = st.progress(0)
            sessions   = [('M0', data['M0']), ('M6', data['M6']), ('HEA', data['HEA'])]
            for i, (session, session_data) in enumerate(sessions):
                n = session_data.get(f'{oa_side}HipAngles', {}).get('n_cycles', '?')
                log_lines.append(f'▶  {session}: {n} cycles processed')
                processed[session] = session_data
                progress.progress((i + 1) / 3)
            st.session_state.analysis_results = processed

            with st.expander('Processing log', expanded=False):
                st.code('\n'.join(log_lines))
            st.rerun()
        return

    processed = st.session_state.analysis_results

    if not _render_stage3a_kinematics_lesson(processed, oa_side):
        return

    st.divider()
    if not _render_stage3b_loading_literacy(processed, oa_side):
        return

    st.divider()
    if not st.session_state.analysis_package_generated:
        st.header('Your analysis checks are complete')
        st.markdown(
            'You have demonstrated that you can read joint-motion and loading '
            'graphs. The app can now assemble the four assignment-aligned '
            'figures and the discrete metrics table.'
        )
        if st.button('Generate Analysis Package', type='primary'):
            st.session_state.analysis_package_generated = True
            st.rerun()
        return

    st.header('Analysis Package')
    st.caption(
        'These figures and values are evidence for your report. Deciding what '
        'they mean—and constructing the argument—remains your responsibility.'
    )

    shot_mac, shot_windows = st.columns(2)
    with shot_mac:
        st.info(
            '### MAC SCREENSHOT\n'
            'Press **⌘ Cmd + Shift + 4**, then drag over the graph.'
        )
    with shot_windows:
        st.info(
            '### WINDOWS SCREENSHOT\n'
            'Press **Win + Shift + S**, then drag over the graph.'
        )
    st.info(
        '### DIRECT PNG DOWNLOAD\n'
        'Use the **camera icon in the top-right corner of any chart**, or use '
        'the download button beneath it.'
    )

    FIGS = [
        ('Affected Hip Kinematics', fig_hip_kinematics(processed, oa_side, ref_cyc)),
        ('Affected Hip Kinetics',   fig_hip_kinetics(processed, oa_side, ref_cyc)),
        ('GRF Comparison',          fig_grf(processed, oa_side, ref_cyc)),
        ('CoM Trajectory',          fig_com(processed, ref_cyc)),
    ]

    reviewed = list(st.session_state.analysis_figures_reviewed)
    first_figure_title = FIGS[0][0]
    if first_figure_title not in reviewed:
        # The first tab is already visible when the package renders.
        reviewed.append(first_figure_title)
        st.session_state.analysis_figures_reviewed = reviewed
    st.warning(
        f'### REVIEW ALL FOUR GRAPH TABS — {len(reviewed)}/4 COMPLETE\n'
        'Open each tab below, inspect its graph, and screenshot or download it '
        'if needed for your report. Each graph is checked automatically when '
        'you open its tab. The metrics section will appear after all four tabs '
        'have been viewed.'
    )

    tabs = st.tabs(
        [title for title, _ in FIGS],
        key='analysis_figure_tabs',
        on_change=_record_analysis_figure_tab_visit,
    )
    for tab, (fig_title, fig) in zip(tabs, FIGS):
        with tab:
            st.plotly_chart(fig, width='stretch')
            with st.expander('What this figure contains'):
                st.markdown({
                    'Affected Hip Kinematics': (
                        'Joint angles in the sagittal, frontal, and transverse '
                        'planes across one normalized gait cycle.'),
                    'Affected Hip Kinetics': (
                        'Hip moments and power, which describe rotational demand '
                        'and mechanical energy generation or absorption.'),
                    'GRF Comparison': (
                        'External loading under the affected and unaffected limbs, '
                        'normalized to body weight.'),
                    'CoM Trajectory': (
                        'Whole-body medio-lateral excursion and vertical '
                        'oscillation across the gait cycle.'),
                }[fig_title])
        try:
            png_bytes = figure_to_png_bytes(fig)
            with tab:
                st.download_button(
                    label=f'Download "{fig_title}" as PNG',
                    data=png_bytes,
                    file_name=f'{fig_title.replace(" ", "_")}.png',
                    mime='image/png', key=f'dl_{fig_title}',
                    on_click=_queue_download_notice,
                    args=(f'{fig_title} PNG',),
                )
        except Exception:
            with tab:
                st.caption('PNG export requires kaleido — run `pip install kaleido` if unavailable.')

    if len(st.session_state.analysis_figures_reviewed) < len(FIGS):
        st.info(
            'The metrics section is waiting below. Make sure you take a look '
            'at each graph tab before moving ahead.'
        )
        return

    st.success('All four graph tabs reviewed — the metrics section is unlocked.')
    _render_metrics_section(processed, oa_side)
    _render_metric_selection()
    _render_reflection_prompt()


def _render_metrics_section(processed: dict, oa_side: str):
    st.subheader('Discrete Gait Metrics')
    st.markdown(
        '<div style="padding:14px 16px;margin:8px 0 14px;border-radius:10px;'
        'background:#fff3cd;border:2px solid #ffbf00;color:#5c3b00;'
        'font-size:1.05rem"><strong>HOVER OVER TABLE FOR INFO:</strong> '
        'Hover over a metric or value for quick context. On touchscreens '
        '(or for a fuller explanation), open the Metric Guide.</div>',
        unsafe_allow_html=True,
    )
    rows = build_metrics_table(processed, oa_side)
    guide_label = ('Hide Metric Guide' if st.session_state.metric_guide_visible
                   else 'ⓘ Click Here to Show the Metric Guide')
    if st.button(guide_label, key='toggle_metric_guide', width='stretch'):
        st.session_state.metric_guide_visible = not st.session_state.metric_guide_visible
        st.rerun()

    if st.session_state.metric_guide_visible:
        st.caption(
            'Tap any cell below for its explanation. Hide the guide to return '
            'to the compact hover table.'
        )
        header = st.columns([3.5, 1, 1, 1])
        for col, text in zip(header, ('Metric', 'M0 — Pre-op', 'M6 — Post-op', 'HEA — Control')):
            col.markdown(f'**{text}**')
        for row_number, (label, values) in enumerate(rows):
            cols = st.columns([3.5, 1, 1, 1])
            guide = metric_guide(label)
            with cols[0].popover(f'{label}  ⓘ', width='stretch'):
                st.markdown(f'**What it measures:** {guide["definition"]}')
                st.markdown(f'**How to read it:** {guide["reading_tip"]}')
            for col, session in zip(cols[1:], ('M0', 'M6', 'HEA')):
                value = values.get(session, '—')
                with col.popover(f'{value}  ⓘ', width='stretch'):
                    if session == 'M0':
                        st.markdown('**Pre-operative baseline for this patient.**')
                    elif session == 'HEA':
                        st.markdown('**Matched healthy-control reference—not a population range.**')
                    else:
                        st.markdown('**Six-month post-operative value.** Compare it with both M0 and HEA.')
                    st.caption(f'{label}: {value}')
    else:
        st.markdown(metrics_to_html(rows), unsafe_allow_html=True)
    st.caption(
        'HEA is the matched healthy control for this patient—not a population '
        'reference range. Numerical proximity does not by itself establish '
        'clinical recovery.'
    )

    patient_id = st.session_state.patient_id or 'Patient'
    docx_bytes = metrics_to_docx_bytes(rows, patient_id)
    report_col, raw_col = st.columns(2)
    with report_col:
        st.download_button(
            label='Insert into my report (.docx)',
            data=docx_bytes,
            file_name=f'{patient_id}_Discrete_Gait_Metrics.docx',
            mime='application/vnd.openxmlformats-officedocument.wordprocessingml.document',
            key='dl_metrics_docx', width='stretch',
            on_click=_queue_download_notice,
            args=('Report-ready Word table',),
        )
    with raw_col:
        st.download_button(
            label='Download raw data (.csv)',
            data=metrics_to_csv(rows),
            file_name=f'{patient_id}_Discrete_Gait_Metrics.csv',
            mime='text/csv',
            key='dl_metrics_csv', width='stretch',
            on_click=_queue_download_notice,
            args=('Raw metrics CSV',),
        )


@st.fragment
def _render_metric_selection():
    st.subheader('Reflection — Metric Selection')
    st.markdown(
        '*"You\'ve just reviewed the discrete values extracted from your patient\'s data. '
        'Click the 3 metrics below that you feel best capture the patient\'s deficits at M0 '
        'compared to the healthy control, and that also show meaningful improvement by M6."*'
    )
    st.warning(
        '**SELECT ONE AT A TIME.** Wait for each choice to turn green before '
        'making your next selection.'
    )
    st.markdown(
        '<style>'
        '[class*="st-key-selected_metric_"] button {'
        'background:#16803a !important;color:white !important;'
        'border:2px solid #22c55e !important;font-weight:700 !important;}'
        '</style>', unsafe_allow_html=True,
    )

    METRIC_OPTIONS = [
        'Hip Sagittal ROM',
        'Hip Frontal ROM',
        'Abduction Moment',
        'Hip Power',
        'GRF Loading Symmetry',
        'CoM Vertical Oscillation',
    ]

    selections = list(st.session_state.metric_selections)
    cols = st.columns(3)
    for i, metric in enumerate(METRIC_OPTIONS):
        with cols[i % 3]:
            selected = metric in selections
            label = f'{"✓ SELECTED — " if selected else ""}{metric}'
            container_key = f'selected_metric_{i}' if selected else f'metric_option_{i}'
            with st.container(key=container_key):
                clicked = st.button(label, key=f'metric_btn_{i}', width='stretch')
            if clicked:
                if metric in selections:
                    selections.remove(metric)
                else:
                    if len(selections) < 3:
                        selections.append(metric)
                    else:
                        st.toast('You can only select 3 metrics — deselect one first.')
                st.session_state.metric_selections = selections
                st.rerun(scope='fragment')

    clear_col, status_col = st.columns([1, 2])
    with clear_col:
        if st.button('Clear selections', disabled=not selections,
                     key='clear_metric_selections', width='stretch'):
            st.session_state.metric_selections = []
            st.rerun(scope='fragment')
    with status_col:
        st.markdown(f'**{len(selections)} of 3 selected**')

    if len(selections) == 3:
        if st.button('Submit my selections', type='primary', key='submit_metrics'):
            st.success(
                f'Selections noted: **{", ".join(selections)}**. '
                'Include your reasoning in your report.'
            )


def _render_reflection_prompt():
    st.divider()
    st.subheader('Report Prompt')
    st.markdown(
        '> *"Review the four visualizations you\'ve generated for your patient. '
        'Select the three graphs that you feel most clearly demonstrate a biomechanical '
        'deficit, asymmetry, or change in function. For each graph you choose: identify '
        'the variable being displayed and why it is clinically relevant to hip '
        'osteoarthritis; describe what you observe — compare the M0 (pre-operative), '
        'M6 (post-operative), and healthy control (HEA) curves and note any differences '
        'in magnitude, timing, or waveform shape; and explain what those observations '
        'suggest about your patient\'s movement function before and after surgery. '
        'Use specific values from the graphs to support your interpretation."*'
    )


if __name__ == '__main__':
    main()
