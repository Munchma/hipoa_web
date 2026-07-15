import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

GC = np.linspace(0, 100, 101)

COLOURS = {
    'M0':  '#d62728',
    'M6':  '#1f77b4',
    'HEA': '#2ca02c',
}
LABELS = {
    'M0':  'M0 — Pre-op',
    'M6':  'M6 — Post-op',
    'HEA': 'HEA — Control',
}


def get_side_vars(oa_side: str) -> dict:
    s  = oa_side
    op = 'L' if s == 'R' else 'R'
    return {
        'hip_angles':     f'{s}HipAngles',
        'hip_moment':     f'{s}HipMoment',
        'hip_power':      f'{s}HipPower',
        'knee_angles':    f'{s}KneeAngles',
        'grf':            f'{s}NormalisedGRF',
        'opp_grf':        f'{op}NormalisedGRF',
        'opp_hip_angles': f'{op}HipAngles',
        'opp_label':      'Unaffected',
        'side':           s,
        'opp':            op,
    }


def _hex_to_rgba(hex_color: str, alpha: float = 0.15) -> str:
    h = hex_color.lstrip('#')
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f'rgba({r},{g},{b},{alpha})'


def _add_mean_sd(fig, gc, mean, sd, color, name, row, col=1, showlegend=True):
    fig.add_trace(go.Scatter(
        x=np.concatenate([gc, gc[::-1]]),
        y=np.concatenate([mean + sd, (mean - sd)[::-1]]),
        fill='toself',
        fillcolor=_hex_to_rgba(color, 0.15),
        line=dict(width=0),
        showlegend=False,
        hoverinfo='skip',
    ), row=row, col=col)
    fig.add_trace(go.Scatter(
        x=gc, y=mean,
        mode='lines',
        line=dict(color=color, width=2.5),
        name=name,
        showlegend=showlegend,
        legendgroup=name,
        hovertemplate='%{x:.0f}% GC<br>%{y:.2f}<extra>' + name + '</extra>',
    ), row=row, col=col)


def _add_reference(fig, ref_cycles, var, col_idx, color, row, col=1):
    if ref_cycles is None:
        return
    norm = ref_cycles.get(var)
    if norm is None:
        return
    if isinstance(norm, dict):
        norm = norm.get('mean')
    if norm is None or norm.ndim < 2 or col_idx >= norm.shape[1]:
        return
    fig.add_trace(go.Scatter(
        x=GC, y=norm[:, col_idx],
        mode='lines',
        line=dict(color=color, width=1.2, dash='dot'),
        showlegend=False,
        hoverinfo='skip',
    ), row=row, col=col)


def _layout_defaults(fig, title):
    fig.update_layout(
        title_text=title,
        title_font_size=13,
        plot_bgcolor='white',
        paper_bgcolor='white',
        font=dict(color='#333', size=11),
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
        margin=dict(l=60, r=20, t=60, b=50),
    )
    fig.update_xaxes(showgrid=True, gridcolor='#f0f0f0', title_text='Gait Cycle (%)')
    fig.update_yaxes(showgrid=True, gridcolor='#f0f0f0')
    return fig


def fig_hip_kinematics(processed: dict, oa_side: str, reference_cycles) -> go.Figure:
    v   = get_side_vars(oa_side)
    var = v['hip_angles']
    planes = [
        ('Sagittal (Flex+/Ext−)', '°', 0),
        ('Frontal (Abd+/Add−)',   '°', 1),
        ('Transverse (IR+/ER−)', '°', 2),
    ]
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True,
                        subplot_titles=[p[0] for p in planes])
    for row_i, (title, unit, col_i) in enumerate(planes, start=1):
        for session in ('HEA', 'M0', 'M6'):
            ds = processed.get(session, {})
            if var not in ds:
                continue
            _add_mean_sd(fig, GC,
                         ds[var]['mean'][:, col_i],
                         ds[var]['sd'][:, col_i],
                         COLOURS[session], LABELS[session],
                         row=row_i, showlegend=(row_i == 1))
            if reference_cycles:
                ref = reference_cycles.get(session, {})
                _add_reference(fig, ref, var, col_i, COLOURS[session], row=row_i)
        fig.update_yaxes(title_text=unit, row=row_i, col=1)
    fig.update_layout(height=650)
    return _layout_defaults(fig, f'Affected Hip Kinematics — {v["side"]} Side (Mean ± 1 SD)')


def fig_hip_kinetics(processed: dict, oa_side: str, reference_cycles) -> go.Figure:
    v        = get_side_vars(oa_side)
    rows_cfg = [
        (v['hip_moment'], 0, 'Sagittal moment (Ext+/Flex−)', 'N·m/kg'),
        (v['hip_moment'], 1, 'Frontal moment (Abd+/Add−)',   'N·m/kg'),
        (v['hip_power'],  0, 'Hip power',                    'W/kg'),
    ]
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True,
                        subplot_titles=[r[2] for r in rows_cfg])
    for row_i, (var, col_i, title, unit) in enumerate(rows_cfg, start=1):
        for session in ('HEA', 'M0', 'M6'):
            ds = processed.get(session, {})
            if var not in ds:
                continue
            _add_mean_sd(fig, GC,
                         ds[var]['mean'][:, col_i],
                         ds[var]['sd'][:, col_i],
                         COLOURS[session], LABELS[session],
                         row=row_i, showlegend=(row_i == 1))
        fig.update_yaxes(title_text=unit, row=row_i, col=1)
    fig.update_layout(height=650)
    return _layout_defaults(fig, f'Affected Hip Kinetics — {v["side"]} Side (Mean ± 1 SD)')


def fig_grf(processed: dict, oa_side: str, reference_cycles) -> go.Figure:
    v = get_side_vars(oa_side)
    panels = [
        (1, 1, v['grf'],     2, f'Affected ({v["side"]}) — Vertical',          '% BW'),
        (2, 1, v['grf'],     1, f'Affected ({v["side"]}) — Antero-posterior',  '% BW'),
        (1, 2, v['opp_grf'], 2, f'Unaffected ({v["opp"]}) — Vertical',         '% BW'),
        (2, 2, v['opp_grf'], 1, f'Unaffected ({v["opp"]}) — Antero-posterior', '% BW'),
    ]
    fig = make_subplots(rows=2, cols=2,
                        subplot_titles=[p[4] for p in panels])
    for row_i, col_i, var, data_col, title, unit in panels:
        for session in ('HEA', 'M0', 'M6'):
            ds = processed.get(session, {})
            if var not in ds:
                continue
            _add_mean_sd(fig, GC,
                         ds[var]['mean'][:, data_col],
                         ds[var]['sd'][:, data_col],
                         COLOURS[session], LABELS[session],
                         row=row_i, col=col_i,
                         showlegend=(row_i == 1 and col_i == 1))
        fig.update_yaxes(title_text=unit, row=row_i, col=col_i)
        fig.update_xaxes(title_text='Gait Cycle (%)', row=row_i, col=col_i)
    fig.update_layout(height=550)
    return _layout_defaults(fig, 'GRF Comparison — Affected vs Unaffected Side (Mean ± 1 SD)')


def fig_com(processed: dict, reference_cycles) -> go.Figure:
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=['Medio-lateral Excursion', 'Vertical Oscillation'])
    for session in ('HEA', 'M0', 'M6'):
        ds = processed.get(session, {})
        if 'CentreOfMass' not in ds:
            continue
        m = ds['CentreOfMass']['mean']
        s = ds['CentreOfMass']['sd']
        ml = m[:, 0] - np.nanmean(m[:, 0])
        _add_mean_sd(fig, GC, ml, s[:, 0], COLOURS[session], LABELS[session],
                     row=1, col=1, showlegend=True)
        vt = m[:, 2] - np.nanmean(m[:, 2])
        _add_mean_sd(fig, GC, vt, s[:, 2], COLOURS[session], LABELS[session],
                     row=1, col=2, showlegend=False)
    fig.update_yaxes(title_text='Position (mm)', row=1, col=1)
    fig.update_yaxes(title_text='Position (mm)', row=1, col=2)
    fig.update_layout(height=380)
    return _layout_defaults(fig, 'Centre of Mass Trajectory (Zero-centred, Mean ± 1 SD)')


def figure_to_png_bytes(fig: go.Figure, scale: float = 2.0) -> bytes:
    return fig.to_image(format='png', scale=scale)
