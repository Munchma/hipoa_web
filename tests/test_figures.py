import numpy as np
import pytest
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import plotly.graph_objects as go
from mock_drive import load_mock_patient
from figures import (
    get_side_vars, fig_hip_kinematics, fig_sagittal_hip_lesson,
    fig_loading_literacy, fig_hip_kinetics,
    fig_grf, fig_com, figure_to_png_bytes,
)


@pytest.fixture
def processed():
    d = load_mock_patient('HOA01')
    return {'M0': d['M0'], 'M6': d['M6'], 'HEA': d['HEA']}


def test_get_side_vars_right():
    v = get_side_vars('R')
    assert v['hip_angles']     == 'RHipAngles'
    assert v['hip_moment']     == 'RHipMoment'
    assert v['hip_power']      == 'RHipPower'
    assert v['grf']            == 'RNormalisedGRF'
    assert v['opp_grf']        == 'LNormalisedGRF'
    assert v['opp_hip_angles'] == 'LHipAngles'


def test_get_side_vars_left():
    v = get_side_vars('L')
    assert v['hip_angles'] == 'LHipAngles'
    assert v['opp_grf']    == 'RNormalisedGRF'


def test_fig_hip_kinematics_returns_figure(processed):
    fig = fig_hip_kinematics(processed, oa_side='R', reference_cycles=None)
    assert isinstance(fig, go.Figure)


def test_sagittal_lesson_figure_has_phase_guides(processed):
    fig = fig_sagittal_hip_lesson(processed, oa_side='R')
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 6
    assert len(fig.layout.shapes) >= 4
    phase_regions = [shape for shape in fig.layout.shapes
                     if shape.type == 'rect']
    assert phase_regions
    assert all(shape.layer == 'below' for shape in phase_regions)
    assert fig.layout.legend.font.color == '#111827'


def test_loading_literacy_figure_has_bilateral_panels(processed):
    fig = fig_loading_literacy(processed, oa_side='R')
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 12


def test_fig_hip_kinetics_returns_figure(processed):
    fig = fig_hip_kinetics(processed, oa_side='R', reference_cycles=None)
    assert isinstance(fig, go.Figure)


def test_fig_grf_returns_figure(processed):
    fig = fig_grf(processed, oa_side='R', reference_cycles=None)
    assert isinstance(fig, go.Figure)


def test_fig_com_returns_figure(processed):
    fig = fig_com(processed, reference_cycles=None)
    assert isinstance(fig, go.Figure)


def test_figure_to_png_bytes(processed):
    fig  = fig_hip_kinematics(processed, oa_side='R', reference_cycles=None)
    data = figure_to_png_bytes(fig)
    assert isinstance(data, bytes)
    assert len(data) > 1000
    assert data[:4] == b'\x89PNG'
