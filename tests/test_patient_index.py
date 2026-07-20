import pytest
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from patient_index import PatientIndex, validate_patient_id
from mock_drive import MOCK_INDEX
from local_client import (LOCAL_INDEX, LOCAL_CONTROLS,
                          get_local_session_folders,
                          list_local_control_ids)


@pytest.fixture
def idx():
    return PatientIndex.from_dict(MOCK_INDEX)


def test_get_hea_id(idx):
    assert idx.get_hea_id('HOA01') == 'HEA121'
    assert idx.get_hea_id('HOA02') == 'HEA122'


def test_get_oa_side(idx):
    assert idx.get_oa_side('HOA01') == 'R'
    assert idx.get_oa_side('HOA02') == 'L'


def test_get_metadata_keys(idx):
    meta = idx.get_metadata('HOA01')
    assert 'sex' in meta
    assert 'age' in meta
    assert 'bmi' in meta
    assert 'kl_grade' in meta


def test_unknown_patient_raises(idx):
    with pytest.raises(KeyError):
        idx.get_hea_id('HOA99')


def test_list_patient_ids_comes_from_catalog(idx):
    assert idx.list_patient_ids() == [
        'HOA01', 'HOA02', 'HOA03', 'HOA04', 'HOA05']


def test_validate_format():
    assert validate_patient_id('HOA01')   is True
    assert validate_patient_id('HOA112')  is True
    assert validate_patient_id('hoa01')   is False
    assert validate_patient_id('HOA')     is False
    assert validate_patient_id('HOA1234') is False
    assert validate_patient_id('')        is False


def test_from_csv(tmp_path):
    csv = tmp_path / 'index.csv'
    csv.write_text('patient_id,hea_id,oa_side,sex,age,bmi,kl_grade\n'
                   'HOA10,HEA200,R,Male,60,27.0,III\n')
    idx = PatientIndex.from_csv(str(csv))
    assert idx.get_hea_id('HOA10') == 'HEA200'
    assert idx.get_oa_side('HOA10') == 'R'


def test_expanded_local_catalog_metadata():
    assert LOCAL_INDEX['HOA046']['oa_side'] == 'R'
    assert LOCAL_INDEX['HOA046']['sex'] == 'Female'
    assert LOCAL_INDEX['HOA046']['age'] == 60
    assert LOCAL_CONTROLS['HEA123']['age'] == 60
    assert list_local_control_ids() == ['HEA123', 'HEA164']


def test_local_folder_selection_uses_independent_control(tmp_path):
    folders = get_local_session_folders('HOA046', str(tmp_path), 'HEA164')
    assert folders['M0'].endswith(os.path.join('HOA046', 'HOA046', 'M0', 'gait'))
    assert folders['M6'].endswith(os.path.join('HOA046', 'HOA046', 'M6', 'gait'))
    assert folders['HEA'].endswith(os.path.join('HEA164', 'HEA164', 'gait'))
