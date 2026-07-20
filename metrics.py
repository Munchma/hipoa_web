import numpy as np
import io
from html import escape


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


def _numeric(ds, var, fn):
    """Return a numeric metric or None when the required signal is absent."""
    if var not in ds:
        return None
    try:
        value = float(fn(ds[var]['mean']))
        return value if np.isfinite(value) else None
    except Exception:
        return None


def build_sagittal_lesson_metrics(processed: dict, oa_side: str) -> dict:
    """Patient-specific values used by the guided Stage 3A lesson."""
    var = f'{oa_side}HipAngles'
    result = {}
    for session in ('M0', 'M6', 'HEA'):
        ds = processed.get(session, {})
        flexion = _numeric(ds, var, lambda m: np.nanmax(m[:, 0]))
        extension = _numeric(ds, var, lambda m: np.nanmin(m[:, 0]))
        result[session] = {
            'peak_flexion': flexion,
            'peak_extension': extension,
            'sagittal_rom': (
                flexion - extension
                if flexion is not None and extension is not None else None
            ),
        }

    hea_extension = result.get('HEA', {}).get('peak_extension')
    for session in ('M0', 'M6'):
        extension = result[session]['peak_extension']
        result[session]['extension_deficit'] = (
            abs(extension - hea_extension)
            if extension is not None and hea_extension is not None else None
        )
    result['HEA']['extension_deficit'] = 0.0 if hea_extension is not None else None
    return result


def classify_extension_recovery(metrics: dict, tolerance_degrees: float = 2.0) -> str:
    """Classify M0-to-M6 extension change relative to the healthy reference."""
    m0 = metrics.get('M0', {}).get('extension_deficit')
    m6 = metrics.get('M6', {}).get('extension_deficit')
    if m0 is None or m6 is None:
        return 'unavailable'
    if m6 <= tolerance_degrees:
        return 'recovered'
    if m6 < m0 - tolerance_degrees:
        return 'improved_incomplete'
    if m6 > m0 + tolerance_degrees:
        return 'worsened'
    return 'little_change'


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

    extension_values = {
        k: _numeric(processed.get(k, {}), f'{s}HipAngles',
                    lambda m: np.nanmin(m[:, 0]))
        for k in ('M0', 'M6', 'HEA')
    }
    hea_extension = extension_values['HEA']
    rows.append(('Extension deficit vs. HEA (°)', {
        k: (
            '0.0' if k == 'HEA' and hea_extension is not None
            else str(round(abs(extension_values[k] - hea_extension), 2))
            if extension_values[k] is not None and hea_extension is not None
            else '—'
        )
        for k in ('M0', 'M6', 'HEA')
    }))

    rows.append((f'Mean stance frontal angle, {s} (°)', {
        k: _safe(processed.get(k, {}), f'{s}HipAngles',
                 lambda m: float(np.nanmean(m[:61, 1])))
        for k in ('M0', 'M6', 'HEA')}))

    rows.append((f'{s} hip frontal ROM (°)', {
        k: _safe(processed.get(k, {}), f'{s}HipAngles',
                 lambda m: float(np.nanmax(m[:, 1]) - np.nanmin(m[:, 1])))
        for k in ('M0', 'M6', 'HEA')}))

    rows.append((f'{s} 1st GRF peak (% BW)', {
        k: _safe(processed.get(k, {}), f'{s}NormalisedGRF',
                 lambda m: _peak(m[:, 2], 0, 30, 'max'))
        for k in ('M0', 'M6', 'HEA')}))

    rows.append(('Peak sagittal extension moment (N·m/kg)', {
        k: _safe(processed.get(k, {}), f'{s}HipMoment',
                 lambda m: abs(_peak(m[:, 0], 5, 60, 'min')))
        for k in ('M0', 'M6', 'HEA')}))

    rows.append(('Peak frontal abduction moment (N·m/kg)', {
        k: _safe(processed.get(k, {}), f'{s}HipMoment',
                 lambda m: _peak(m[:, 1], 0, 60, 'max'))
        for k in ('M0', 'M6', 'HEA')}))

    abduction_values = {
        k: _numeric(processed.get(k, {}), f'{s}HipMoment',
                    lambda m: _peak(m[:, 1], 0, 60, 'max'))
        for k in ('M0', 'M6', 'HEA')
    }
    hea_abduction = abduction_values['HEA']
    rows.append(('Abduction moment deficit vs. HEA (N·m/kg)', {
        k: (
            '0.0' if k == 'HEA' and hea_abduction is not None
            else str(round(abs(hea_abduction - abduction_values[k]), 3))
            if abduction_values[k] is not None and hea_abduction is not None
            else '—'
        )
        for k in ('M0', 'M6', 'HEA')
    }))

    rows.append(('Peak positive hip power (W/kg)', {
        k: _safe(processed.get(k, {}), f'{s}HipPower',
                 lambda m: _peak(m[:, 0], 45, 75, 'max'))
        for k in ('M0', 'M6', 'HEA')}))

    rows.append(('Peak negative hip power magnitude (W/kg)', {
        k: _safe(processed.get(k, {}), f'{s}HipPower',
                 lambda m: abs(_peak(m[:, 0], 0, 65, 'min')))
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


def metric_guide(label: str) -> dict:
    """Plain-language, non-diagnostic guidance for a discrete metric."""
    rules = [
        ('Peak R hip flexion', 'The greatest forward-thigh position of the affected hip.', 'Usually occurs near heel strike or during swing. Positive values indicate flexion.'),
        ('Peak L hip flexion', 'The greatest forward-thigh position of the affected hip.', 'Usually occurs near heel strike or during swing. Positive values indicate flexion.'),
        ('Peak R hip extension', 'The greatest backward-thigh position of the affected hip.', 'More negative values indicate more extension in this dataset.'),
        ('Peak L hip extension', 'The greatest backward-thigh position of the affected hip.', 'More negative values indicate more extension in this dataset.'),
        ('hip sagittal ROM', 'The total flexion-to-extension movement available in the sagittal plane.', 'Calculated as peak flexion minus peak extension.'),
        ('Extension deficit', 'How far the patient’s peak extension is from the matched healthy control.', 'Smaller values mean the patient is numerically closer to HEA.'),
        ('Mean stance frontal angle', 'The average side-to-side hip position while the foot is on the ground.', 'Use the sign convention together with the waveform; zero represents neutral.'),
        ('hip frontal ROM', 'The total side-to-side hip movement across the gait cycle.', 'This describes excursion, not whether the hip sits in a neutral position.'),
        ('1st GRF peak', 'The first vertical loading peak after the foot contacts the ground.', 'Reported as a percentage of body weight so people of different sizes can be compared.'),
        ('2nd GRF peak', 'The later vertical loading peak associated with push-off.', 'Compare magnitude, timing, and the affected-versus-unaffected pattern.'),
        ('GRF peak', 'The largest vertical ground-reaction force under the opposite limb.', 'Use it alongside the affected-limb peaks when considering loading symmetry.'),
        ('sagittal extension moment', 'The peak sagittal-plane rotational demand at the hip during stance.', 'Reported relative to body mass in N·m/kg.'),
        ('frontal abduction moment', 'The peak frontal-plane demand associated with supporting and stabilizing the pelvis.', 'Magnitude should be interpreted with the frontal-angle waveform and HEA comparator.'),
        ('Abduction moment deficit', 'The numerical gap between the patient and HEA abduction-moment peaks.', 'Smaller values are closer to the matched healthy comparator.'),
        ('positive hip power', 'The largest rate of mechanical energy generation at the hip.', 'Positive power indicates energy generation; timing matters as well as magnitude.'),
        ('negative hip power', 'The largest magnitude of mechanical energy absorption at the hip.', 'This row reports the magnitude, so the displayed number is positive.'),
        ('loading symmetry index', 'The percentage difference between affected- and unaffected-limb loading.', 'A smaller index is more symmetrical, but symmetry alone does not prove healthy loading.'),
        ('CoM vertical oscillation', 'The peak-to-peak rise and fall of the body’s centre of mass.', 'This is a whole-body movement measure and should not replace joint-level interpretation.'),
        ('Cycles processed', 'The number of valid gait cycles included in each session mean.', 'More cycles can improve stability, but data quality still matters.'),
    ]
    lowered = label.lower()
    for pattern, definition, reading_tip in rules:
        if pattern.lower() in lowered:
            return {'definition': definition, 'reading_tip': reading_tip}
    return {
        'definition': 'A discrete value extracted from the session mean waveform.',
        'reading_tip': 'Compare M0, M6, and HEA while keeping the unit and waveform shape in view.',
    }


def _numeric_cell(value):
    try:
        return float(str(value).replace('%', ''))
    except (TypeError, ValueError):
        return None


def _cell_context(session: str, value, values: dict) -> str:
    if session == 'M0':
        return 'Pre-operative baseline for this patient.'
    if session == 'HEA':
        return 'Matched healthy-control reference; this is not a population range.'
    m6 = _numeric_cell(value)
    m0 = _numeric_cell(values.get('M0'))
    hea = _numeric_cell(values.get('HEA'))
    parts = ['Six-month post-operative value.']
    if m6 is not None and m0 is not None:
        parts.append(f'Change from M0: {m6 - m0:+.2f}.')
    if m6 is not None and hea is not None:
        parts.append(f'Absolute difference from HEA: {abs(m6 - hea):.2f}.')
    return ' '.join(parts)


def metrics_to_html(rows: list) -> str:
    css = """
<style>
.hoa-table{border-collapse:collapse;width:100%;font-family:sans-serif;font-size:13px}
.hoa-table th{background:#1a1f2e;color:#e0e0e0;padding:10px 14px;text-align:left}
.hoa-table th.m0{color:#d62728}.hoa-table th.m6{color:#1f77b4}.hoa-table th.hea{color:#2ca02c}
.hoa-table td{padding:8px 14px;border-bottom:1px solid #2e3650;color:#ccc}
.hoa-table tr:hover td{background:#1a2236}
.hoa-table td:first-child{color:#e0e0e0;font-weight:500;text-decoration:underline dotted;text-underline-offset:3px;cursor:help}
.hoa-table td[title]{cursor:help}
</style>"""
    header = ('<tr><th>Metric</th>'
              '<th class="m0">M0 — Pre-op</th>'
              '<th class="m6">M6 — Post-op</th>'
              '<th class="hea">HEA — Control</th></tr>')
    body = ''
    for label, values in rows:
        guide = metric_guide(label)
        metric_tip = escape(
            f'{guide["definition"]} {guide["reading_tip"]}', quote=True)
        body += f'<tr><td title="{metric_tip}">{escape(label)}</td>'
        for session in ('M0', 'M6', 'HEA'):
            value = values.get(session, '—')
            tip = escape(_cell_context(session, value, values), quote=True)
            body += f'<td title="{tip}">{escape(str(value))}</td>'
        body += '</tr>'
    return f'{css}<table class="hoa-table"><thead>{header}</thead><tbody>{body}</tbody></table>'
