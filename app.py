import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import numpy as np

# ── Mode toggle ────────────────────────────────────────────────────────────────
# USE_MOCK  = True  → synthetic data (HOA01–HOA05)
# USE_LOCAL = True  → real C3D files from LOCAL_SPECS_DIR (HOA055)
# Both False        → real Google Drive (production)
USE_MOCK        = False
USE_LOCAL       = True
LOCAL_SPECS_DIR = '/Users/warren/Desktop/Laurentian/docs/superpowers/specs'
# ──────────────────────────────────────────────────────────────────────────────

from patient_index import PatientIndex, validate_patient_id
from stage2_validation import validate_window, compute_window_width
from figures import (get_side_vars, fig_hip_kinematics, fig_hip_kinetics,
                     fig_grf, fig_com, figure_to_png_bytes)
from metrics import build_metrics_table, metrics_to_csv, metrics_to_html

if USE_MOCK:
    from mock_drive import load_mock_patient, MOCK_INDEX, synthesize_raw_waveform
    _INDEX = PatientIndex.from_dict(MOCK_INDEX)
elif USE_LOCAL:
    from local_client import (load_local_patient, LOCAL_INDEX, get_trial_waveform,
                               list_trials, get_stage1_5_data)
    from mock_drive import synthesize_raw_waveform
    _INDEX = PatientIndex.from_dict(LOCAL_INDEX)
else:
    from drive_client import download_patient_files, load_patient_index_from_drive
    _INDEX = None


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
    'reference_cycles':    {},
    'analysis_results':    None,
    'metric_selections':   [],
    'metadata':            {},
}


def init_state():
    for key, val in DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = val


def render_sidebar():
    with st.sidebar:
        st.markdown('## Hip OA Gait Analysis')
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
        _indicator(3,   'Full Analysis')

        st.divider()
        st.caption('Laurentian University · Biomechanics Lab')


def main():
    init_state()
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
        'Enter your assigned patient number below. '
        'The app will load your pre-operative (M0), post-operative (M6), '
        'and healthy control (HEA) data sets.'
    )

    col1, col2 = st.columns([2, 1], vertical_alignment='bottom')
    with col1:
        pid_input = st.text_input(
            'Patient number',
            placeholder='e.g. HOA47',
            key='pid_input',
        ).strip().upper()
    with col2:
        load_clicked = st.button('Load Data', use_container_width=True)

    if load_clicked:
        if not validate_patient_id(pid_input):
            st.error('Invalid format. Patient numbers look like **HOA47** or **HOA112**.')
            return

        try:
            hea_id   = _INDEX.get_hea_id(pid_input)
            oa_side  = _INDEX.get_oa_side(pid_input)
            metadata = _INDEX.get_metadata(pid_input)
        except KeyError:
            st.error(f'Patient **{pid_input}** not found. Check your assignment sheet.')
            return

        with st.spinner('Loading patient data…'):
            if USE_MOCK:
                data = load_mock_patient(pid_input)
            elif USE_LOCAL:
                data = load_local_patient(pid_input, LOCAL_SPECS_DIR)
            else:
                import tempfile
                tmpdir = tempfile.mkdtemp()
                data   = download_patient_files(pid_input, hea_id, tmpdir,
                                                progress_cb=st.progress)

        st.session_state.patient_id   = pid_input
        st.session_state.hea_id       = hea_id
        st.session_state.oa_side      = oa_side
        st.session_state.metadata     = metadata
        st.session_state.patient_data = data

        # Per-side normalized curves for Stage 1.5 (each side's own HS as 0%)
        if USE_MOCK:
            from mock_drive import get_mock_stage1_5_data
            st.session_state.stage1_5_data = get_mock_stage1_5_data(pid_input)
        elif USE_LOCAL:
            m0_c3d = os.path.join(LOCAL_SPECS_DIR, 'Patient', 'M0', 'gait', 'gait01.c3d')
            st.session_state.stage1_5_data = get_stage1_5_data(m0_c3d)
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
                name='Hip angle (sagittal)',
                hovertemplate='%{x:.0f}% GC<br>%{y:.1f}°<extra></extra>',
            ))
            fig.update_layout(
                height=280, margin=dict(l=50, r=20, t=20, b=50),
                plot_bgcolor='white', paper_bgcolor='white',
                xaxis_title='Gait Cycle (%, from heel strike)', yaxis_title='Angle (°)',
                showlegend=False,
            )
            fig.update_xaxes(showgrid=True, gridcolor='#f0f0f0')
            fig.update_yaxes(showgrid=True, gridcolor='#f0f0f0')
            st.plotly_chart(fig, use_container_width=True)

    st.divider()

    btn_col1, btn_col2, _ = st.columns([1, 1, 2])
    with btn_col1:
        if st.button('Left Side', use_container_width=True):
            st.session_state.side_guess           = 'L'
            st.session_state.side_feedback_shown  = False
    with btn_col2:
        if st.button('Right Side', use_container_width=True):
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
        'Work through each session below. Select a variable to display, '
        'then slide the window to capture one complete gait cycle from heel strike to heel strike.'
    )

    data      = st.session_state.patient_data
    oa_side   = st.session_state.oa_side
    sessions  = ['M0', 'M6', 'HEA']
    confirmed = st.session_state.stage2_confirmed

    unlocked = [s for i, s in enumerate(sessions)
                if i == 0 or confirmed[sessions[i - 1]]]

    tab_labels = [f'{"✓ " if confirmed[s] else ""}{s}' for s in unlocked]
    tabs = st.tabs(tab_labels)

    for tab, session in zip(tabs, unlocked):
        with tab:
            if confirmed[session]:
                st.success(f'Session {session} confirmed — your reference cycle is stored.')
                continue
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
        f'Affected ({oa_side}) Hip Angle — Sagittal': (side_vars['hip_angles'],     0, 'Angle (°)'),
        f'Affected ({oa_side}) Hip Angle — Frontal':  (side_vars['hip_angles'],     1, 'Angle (°)'),
        f'Unaffected Hip Angle — Sagittal':           (side_vars['opp_hip_angles'], 0, 'Angle (°)'),
        f'Affected ({oa_side}) GRF — Vertical':       (side_vars['grf'],            2, '% BW'),
        f'Affected ({oa_side}) GRF — Ant-Post':       (side_vars['grf'],            1, '% BW'),
    }

    s_data   = data.get(session, {})
    var_key  = f'stage2_var_{session}'

    col1, col2 = st.columns(2)
    with col1:
        # Determine available trials
        if USE_LOCAL:
            session_path_map = {
                'M0':  os.path.join(LOCAL_SPECS_DIR, 'Patient', 'M0', 'gait'),
                'M6':  os.path.join(LOCAL_SPECS_DIR, 'Patient', 'M6', 'gait'),
                'HEA': os.path.join(LOCAL_SPECS_DIR, 'Healthy', 'gait'),
            }
            trial_names = list_trials(session_path_map[session])
        else:
            trial_names = ['Synthetic trial 01', 'Synthetic trial 02']
        trial_key  = f'stage2_trial_{session}'
        trial_name = st.selectbox('Trial', trial_names, key=trial_key)
    with col2:
        var_label = st.selectbox('Variable', list(VAR_OPTIONS.keys()), key=var_key)

    var_name, col_idx, ylabel = VAR_OPTIONS[var_label]

    # Get raw waveform for the slider
    if USE_LOCAL:
        folder_map = {
            'M0':  os.path.join(LOCAL_SPECS_DIR, 'Patient', 'M0', 'gait'),
            'M6':  os.path.join(LOCAL_SPECS_DIR, 'Patient', 'M6', 'gait'),
            'HEA': os.path.join(LOCAL_SPECS_DIR, 'Healthy', 'gait'),
        }
        c3d_path = os.path.join(folder_map[session], trial_name)
        time, signal, hs_times = get_trial_waveform(c3d_path, var_name, col_idx)
        if time is None:
            st.warning(f'Could not read waveform from {trial_name}. Falling back to synthetic data.')
            time, signal, hs_times = None, None, None
    else:
        time, signal, hs_times = None, None, None

    if time is None:
        mean_col = s_data.get(var_name, {}).get('mean', np.zeros((101, 3)))[:, col_idx]
        time, signal, hs_times = synthesize_raw_waveform(mean_col)

    sample_rate  = 100 if USE_MOCK else _infer_sample_rate(time)
    hs_frames    = (hs_times * sample_rate).astype(int)
    total_frames = len(signal)
    win_width_f  = compute_window_width(hs_frames) if len(hs_frames) >= 2 else int(total_frames // (len(hs_times) + 1))
    win_width_t  = win_width_f / sample_rate

    slider_key = f'stage2_slider_{session}_{var_label}'
    slider_t   = st.slider(
        'Slide to position the window (no feedback until you click the button below)',
        min_value=0.0,
        max_value=max(0.01, float(time[-1] - win_width_t)),
        value=0.0,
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
        height=280, margin=dict(l=50, r=20, t=30, b=50),
        plot_bgcolor='white', paper_bgcolor='white',
        xaxis_title='Time (s)', yaxis_title=ylabel,
        showlegend=False,
    )
    fig.update_xaxes(showgrid=True, gridcolor='#f0f0f0')
    fig.update_yaxes(showgrid=True, gridcolor='#f0f0f0')
    st.plotly_chart(fig, use_container_width=True)
    st.caption('🔴 Red dashed lines = heel strike events  |  Hover over the chart to see exact coordinates')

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


def _infer_sample_rate(time):
    if len(time) < 2:
        return 100
    avg_dt = np.mean(np.diff(time[:min(100, len(time))]))
    return int(round(1.0 / avg_dt)) if avg_dt > 0 else 100


# ── Stage 3: Full Analysis ─────────────────────────────────────────────────────

def render_stage3():
    st.title('Stage 3 — Full Analysis')
    st.markdown('Click the button below to process all sessions and generate your figures.')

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

    st.info(
        '**Tip — saving graphs:**  '
        'Mac: `⌘ Cmd + Shift + 4` then drag to capture.  '
        'Windows: `Win + Shift + S` then drag.  '
        'Each chart also has a **camera icon** (top-right corner) to download directly as PNG.'
    )

    FIGS = [
        ('Affected Hip Kinematics', fig_hip_kinematics(processed, oa_side, ref_cyc)),
        ('Affected Hip Kinetics',   fig_hip_kinetics(processed, oa_side, ref_cyc)),
        ('GRF Comparison',          fig_grf(processed, oa_side, ref_cyc)),
        ('CoM Trajectory',          fig_com(processed, ref_cyc)),
    ]

    for fig_title, fig in FIGS:
        st.subheader(fig_title)
        st.plotly_chart(fig, use_container_width=True)
        try:
            png_bytes = figure_to_png_bytes(fig)
            st.download_button(
                label=f'Download "{fig_title}" as PNG',
                data=png_bytes,
                file_name=f'{fig_title.replace(" ", "_")}.png',
                mime='image/png',
                key=f'dl_{fig_title}',
            )
        except Exception:
            st.caption('PNG export requires kaleido — run `pip install kaleido` if unavailable.')
        st.divider()

    _render_metrics_section(processed, oa_side)
    _render_metric_selection()
    _render_reflection_prompt()


def _render_metrics_section(processed: dict, oa_side: str):
    with st.expander('📊 View key stats from the data', expanded=False):
        rows = build_metrics_table(processed, oa_side)
        st.markdown(metrics_to_html(rows), unsafe_allow_html=True)
        st.download_button(
            label='Download metrics as CSV',
            data=metrics_to_csv(rows),
            file_name='hipoa_discrete_metrics.csv',
            mime='text/csv',
            key='dl_metrics_csv',
        )


def _render_metric_selection():
    st.subheader('Reflection — Metric Selection')
    st.markdown(
        '*"You\'ve just reviewed the discrete values extracted from your patient\'s data. '
        'Click the 3 metrics below that you feel best capture the patient\'s deficits at M0 '
        'compared to the healthy control, and that also show meaningful improvement by M6."*'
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
            label    = f'{"✓ " if selected else ""}{metric}'
            if st.button(label, key=f'metric_btn_{i}', use_container_width=True):
                if metric in selections:
                    selections.remove(metric)
                else:
                    if len(selections) < 3:
                        selections.append(metric)
                    else:
                        st.toast('You can only select 3 metrics — deselect one first.')
                st.session_state.metric_selections = selections
                st.rerun()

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
