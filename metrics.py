import numpy as np
import io


def _peak(waveform_col, start_pct, end_pct, mode='max'):
    seg = waveform_col[int(start_pct): int(end_pct) + 1]
    return float(np.nanmax(seg) if mode == 'max' else np.nanmin(seg))


def _safe(ds, var, fn):
    if var not in ds:
        return '—'
    try:
        return str(round(fn(ds[var]['mean']), 2))
    except Exception:
        return '—'


def _symmetry_index(r, l):
    try:
        r, l = float(r), float(l)
        if (r + l) == 0:
            return '—'
        return f'{abs(r - l) / ((r + l) / 2) * 100:.1f}%'
    except Exception:
        return '—'


def build_metrics_table(processed: dict, oa_side: str) -> list:
    """Returns list of (label, {M0: str, M6: str, HEA: str}) tuples."""
    s  = oa_side
    op = 'L' if s == 'R' else 'R'

    rows = []

    rows.append((f'Peak {s} hip flexion (°)', {
        k: _safe(processed.get(k, {}), f'{s}HipAngles',
                 lambda m: _peak(m[:, 0], 0, 100, 'max'))
        for k in ('M0', 'M6', 'HEA')}))

    rows.append((f'Peak {s} hip extension (°)', {
        k: _safe(processed.get(k, {}), f'{s}HipAngles',
                 lambda m: _peak(m[:, 0], 0, 100, 'min'))
        for k in ('M0', 'M6', 'HEA')}))

    rows.append((f'{s} hip sagittal ROM (°)', {
        k: _safe(processed.get(k, {}), f'{s}HipAngles',
                 lambda m: _peak(m[:, 0], 0, 100, 'max') - _peak(m[:, 0], 0, 100, 'min'))
        for k in ('M0', 'M6', 'HEA')}))

    rows.append((f'{s} hip frontal ROM (°)', {
        k: _safe(processed.get(k, {}), f'{s}HipAngles',
                 lambda m: float(np.nanmax(m[:, 1]) - np.nanmin(m[:, 1])))
        for k in ('M0', 'M6', 'HEA')}))

    rows.append(('Peak frontal abduction moment (N·m/kg)', {
        k: _safe(processed.get(k, {}), f'{s}HipMoment',
                 lambda m: _peak(m[:, 1], 0, 60, 'max'))
        for k in ('M0', 'M6', 'HEA')}))

    rows.append(('Peak positive hip power (W/kg)', {
        k: _safe(processed.get(k, {}), f'{s}HipPower',
                 lambda m: _peak(m[:, 0], 45, 75, 'max'))
        for k in ('M0', 'M6', 'HEA')}))

    rows.append((f'{s} 2nd GRF peak (% BW)', {
        k: _safe(processed.get(k, {}), f'{s}NormalisedGRF',
                 lambda m: _peak(m[:, 2], 30, 55, 'max'))
        for k in ('M0', 'M6', 'HEA')}))

    rows.append((f'{op} GRF peak (% BW)', {
        k: _safe(processed.get(k, {}), f'{op}NormalisedGRF',
                 lambda m: _peak(m[:, 2], 0, 55, 'max'))
        for k in ('M0', 'M6', 'HEA')}))

    def _aff_peak(k):
        ds = processed.get(k, {})
        var = f'{s}NormalisedGRF'
        if var not in ds:
            return None
        try:
            return _peak(ds[var]['mean'][:, 2], 30, 55, 'max')
        except Exception:
            return None

    def _unaff_peak(k):
        ds = processed.get(k, {})
        var = f'{op}NormalisedGRF'
        if var not in ds:
            return None
        try:
            return _peak(ds[var]['mean'][:, 2], 0, 55, 'max')
        except Exception:
            return None

    rows.append(('GRF loading symmetry index (%)', {
        k: _symmetry_index(_aff_peak(k), _unaff_peak(k))
        for k in ('M0', 'M6', 'HEA')}))

    rows.append(('CoM vertical oscillation peak-to-peak (mm)', {
        k: _safe(processed.get(k, {}), 'CentreOfMass',
                 lambda m: float(np.nanmax(m[:, 2]) - np.nanmin(m[:, 2])))
        for k in ('M0', 'M6', 'HEA')}))

    rows.append(('Cycles processed (n)', {
        k: str(processed.get(k, {}).get(f'{s}HipAngles', {}).get('n_cycles', '—'))
        for k in ('M0', 'M6', 'HEA')}))

    return rows


def metrics_to_csv(rows: list) -> str:
    buf = io.StringIO()
    buf.write('Metric,M0,M6,HEA\n')
    for label, values in rows:
        m0  = str(values.get('M0',  '—')).replace(',', ';')
        m6  = str(values.get('M6',  '—')).replace(',', ';')
        hea = str(values.get('HEA', '—')).replace(',', ';')
        buf.write(f'{label},{m0},{m6},{hea}\n')
    return buf.getvalue()


def metrics_to_html(rows: list) -> str:
    css = """
<style>
.hoa-table{border-collapse:collapse;width:100%;font-family:sans-serif;font-size:13px}
.hoa-table th{background:#1a1f2e;color:#e0e0e0;padding:10px 14px;text-align:left}
.hoa-table th.m0{color:#d62728}.hoa-table th.m6{color:#1f77b4}.hoa-table th.hea{color:#2ca02c}
.hoa-table td{padding:8px 14px;border-bottom:1px solid #2e3650;color:#ccc}
.hoa-table tr:hover td{background:#1a2236}
.hoa-table td:first-child{color:#e0e0e0;font-weight:500}
</style>"""
    header = ('<tr><th>Metric</th>'
              '<th class="m0">M0 — Pre-op</th>'
              '<th class="m6">M6 — Post-op</th>'
              '<th class="hea">HEA — Control</th></tr>')
    body = ''
    for label, values in rows:
        body += (f'<tr><td>{label}</td>'
                 f'<td>{values.get("M0", "—")}</td>'
                 f'<td>{values.get("M6", "—")}</td>'
                 f'<td>{values.get("HEA", "—")}</td></tr>')
    return f'{css}<table class="hoa-table"><thead>{header}</thead><tbody>{body}</tbody></table>'
