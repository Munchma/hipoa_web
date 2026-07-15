import numpy as np
import pytest
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from mock_drive import load_mock_patient, MOCK_INDEX, VARIABLES


def test_known_ids_load():
    for pid in ['HOA01', 'HOA02', 'HOA03', 'HOA04', 'HOA05']:
        data = load_mock_patient(pid)
        assert data is not None


def test_unknown_id_raises():
    with pytest.raises(KeyError):
        load_mock_patient('HOA99')


def test_sessions_present():
    data = load_mock_patient('HOA01')
    assert set(data.keys()) >= {'M0', 'M6', 'HEA', 'heel_strikes', 'body_mass'}


def test_all_variables_in_each_session():
    data = load_mock_patient('HOA01')
    for session in ('M0', 'M6', 'HEA'):
        for var in VARIABLES:
            assert var in data[session], f'{var} missing from {session}'


def test_mean_shape():
    data = load_mock_patient('HOA01')
    assert data['M0']['RHipAngles']['mean'].shape == (101, 3)
    assert data['M0']['RHipAngles']['sd'].shape == (101, 3)


def test_heel_strikes_structure():
    data = load_mock_patient('HOA01')
    hs   = data['heel_strikes']
    assert set(hs.keys()) == {'M0', 'M6', 'HEA'}
    for session in ('M0', 'M6', 'HEA'):
        assert len(hs[session]) >= 3


def test_deterministic():
    d1 = load_mock_patient('HOA02')
    d2 = load_mock_patient('HOA02')
    np.testing.assert_array_equal(
        d1['M0']['RHipAngles']['mean'],
        d2['M0']['RHipAngles']['mean'],
    )


def test_mock_index_has_oa_side():
    for pid, meta in MOCK_INDEX.items():
        assert 'oa_side' in meta
        assert meta['oa_side'] in ('L', 'R')


def test_body_mass_reasonable():
    data = load_mock_patient('HOA01')
    assert 40 < data['body_mass'] < 200
