import numpy as np
import pytest
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from mock_drive import load_mock_patient
from metrics import (
    build_metrics_table, build_sagittal_lesson_metrics,
    classify_extension_recovery, metrics_to_csv, metrics_to_html,
)


@pytest.fixture
def processed():
    d = load_mock_patient('HOA01')
    return {'M0': d['M0'], 'M6': d['M6'], 'HEA': d['HEA']}


def test_row_count(processed):
    rows = build_metrics_table(processed, oa_side='R')
    assert len(rows) == 17


def test_row_structure(processed):
    rows = build_metrics_table(processed, oa_side='R')
    for label, values in rows:
        assert isinstance(label, str)
        assert isinstance(values, dict)
        assert set(values.keys()) == {'M0', 'M6', 'HEA'}


def test_no_missing_values(processed):
    rows = build_metrics_table(processed, oa_side='R')
    for label, values in rows:
        for session, val in values.items():
            assert val != '', f'Empty value for {label} / {session}'


def test_left_side_runs_without_error(processed):
    rows_r = build_metrics_table(processed, oa_side='R')
    rows_l = build_metrics_table(processed, oa_side='L')
    assert rows_r[0][1]['M0'] is not None
    assert rows_l[0][1]['M0'] is not None


def test_csv_has_header(processed):
    rows = build_metrics_table(processed, oa_side='R')
    csv  = metrics_to_csv(rows)
    assert csv.startswith('Metric,M0,M6,HEA')


def test_csv_row_count(processed):
    rows  = build_metrics_table(processed, oa_side='R')
    csv   = metrics_to_csv(rows)
    lines = [l for l in csv.strip().split('\n') if l]
    assert len(lines) == 18


def test_sagittal_lesson_metrics_are_patient_specific(processed):
    metrics = build_sagittal_lesson_metrics(processed, oa_side='R')
    assert set(metrics) == {'M0', 'M6', 'HEA'}
    for session in metrics.values():
        assert set(session) == {
            'peak_flexion', 'peak_extension', 'sagittal_rom',
            'extension_deficit',
        }
        assert session['sagittal_rom'] >= 0


@pytest.mark.parametrize(
    ('m0_gap', 'm6_gap', 'expected'),
    [
        (12.0, 1.0, 'recovered'),
        (12.0, 7.0, 'improved_incomplete'),
        (12.0, 11.0, 'little_change'),
        (8.0, 12.0, 'worsened'),
    ],
)
def test_extension_recovery_classification(m0_gap, m6_gap, expected):
    metrics = {
        'M0': {'extension_deficit': m0_gap},
        'M6': {'extension_deficit': m6_gap},
    }
    assert classify_extension_recovery(metrics) == expected


def test_html_contains_table_tag(processed):
    rows = build_metrics_table(processed, oa_side='R')
    html = metrics_to_html(rows)
    assert '<table' in html
    assert 'M0' in html
    assert 'HEA' in html
