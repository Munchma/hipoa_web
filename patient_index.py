import re
import pandas as pd

_PATIENT_ID_RE = re.compile(r'^HOA\d{2,3}$')


def validate_patient_id(pid: str) -> bool:
    return bool(_PATIENT_ID_RE.match(pid))


class PatientIndex:
    def __init__(self, df: pd.DataFrame):
        self._df = df.set_index('patient_id')

    @classmethod
    def from_dict(cls, d: dict) -> 'PatientIndex':
        rows = [{'patient_id': pid, **meta} for pid, meta in d.items()]
        return cls(pd.DataFrame(rows))

    @classmethod
    def from_csv(cls, path_or_url: str) -> 'PatientIndex':
        return cls(pd.read_csv(path_or_url))

    def _row(self, patient_id: str) -> pd.Series:
        if patient_id not in self._df.index:
            raise KeyError(f"Patient '{patient_id}' not found in index")
        return self._df.loc[patient_id]

    def get_hea_id(self, patient_id: str) -> str:
        return str(self._row(patient_id)['hea_id'])

    def get_oa_side(self, patient_id: str) -> str:
        return str(self._row(patient_id)['oa_side'])

    def get_metadata(self, patient_id: str) -> dict:
        row  = self._row(patient_id)
        skip = {'hea_id', 'oa_side'}
        return {k: v for k, v in row.items() if k not in skip}

    def list_patient_ids(self) -> list[str]:
        """Return the patient IDs actually available in this catalog."""
        return sorted(str(patient_id) for patient_id in self._df.index)
