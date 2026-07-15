"""
Real Google Drive client for production use.
Requires the folder to be shared as "Anyone with the link can view".
Set GDRIVE_ROOT_FOLDER_ID and GDRIVE_API_KEY via Streamlit secrets or env vars.
"""
import os
import io
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

GDRIVE_ROOT_FOLDER_ID = os.environ.get('GDRIVE_ROOT_FOLDER_ID', '')
GDRIVE_API_KEY        = os.environ.get('GDRIVE_API_KEY', '')


def _service():
    return build('drive', 'v3', developerKey=GDRIVE_API_KEY)


def _list_folder(service, folder_id: str) -> list:
    results    = []
    page_token = None
    while True:
        resp = service.files().list(
            q=f"'{folder_id}' in parents and trashed=false",
            fields='nextPageToken, files(id, name, mimeType)',
            pageToken=page_token,
        ).execute()
        results.extend(resp.get('files', []))
        page_token = resp.get('nextPageToken')
        if not page_token:
            break
    return results


def _find_folder(service, parent_id: str, name: str):
    items = _list_folder(service, parent_id)
    for item in items:
        if item['name'] == name and item['mimeType'] == 'application/vnd.google-apps.folder':
            return item['id']
    return None


def _download_file(service, file_id: str, dest_path: str):
    req = service.files().get_media(fileId=file_id)
    with open(dest_path, 'wb') as fh:
        dl   = MediaIoBaseDownload(fh, req, chunksize=4 * 1024 * 1024)
        done = False
        while not done:
            _, done = dl.next_chunk()


def _download_gait_folder(service, folder_id: str, dest_dir: str) -> list:
    """Download .c3d and .mp files from the gait/ subfolder only."""
    items      = _list_folder(service, folder_id)
    downloaded = []
    for item in items:
        if item['mimeType'] == 'application/vnd.google-apps.folder' and item['name'] == 'gait':
            for gi in _list_folder(service, item['id']):
                ext = os.path.splitext(gi['name'])[1].lower()
                if ext in ('.c3d', '.mp'):
                    dest = os.path.join(dest_dir, gi['name'])
                    _download_file(service, gi['id'], dest)
                    downloaded.append(dest)
    return downloaded


def load_patient_index_from_drive() -> str:
    """Download patient_index.csv from Drive root, return as CSV string."""
    svc   = _service()
    items = _list_folder(svc, GDRIVE_ROOT_FOLDER_ID)
    for item in items:
        if item['name'] == 'patient_index.csv':
            buf = io.BytesIO()
            req = svc.files().get_media(fileId=item['id'])
            dl  = MediaIoBaseDownload(buf, req)
            done = False
            while not done:
                _, done = dl.next_chunk()
            return buf.getvalue().decode('utf-8')
    raise FileNotFoundError('patient_index.csv not found in Drive root')


def download_patient_files(patient_id: str, hea_id: str, dest_dir: str, progress_cb=None) -> dict:
    """
    Download all gait C3D + MP files for a patient into dest_dir.
    Returns {session: list_of_local_paths}.
    """
    svc = _service()

    patients_folder = _find_folder(svc, GDRIVE_ROOT_FOLDER_ID, 'patients')
    healthy_folder  = _find_folder(svc, GDRIVE_ROOT_FOLDER_ID, 'healthy')

    patient_folder = _find_folder(svc, patients_folder, patient_id)
    hea_folder     = _find_folder(svc, healthy_folder,  hea_id)

    result   = {}
    sessions = [('M0', patient_folder), ('M6', patient_folder), ('HEA', hea_folder)]
    for i, (session, parent) in enumerate(sessions):
        session_dir = os.path.join(dest_dir, session)
        os.makedirs(session_dir, exist_ok=True)
        if session in ('M0', 'M6'):
            session_folder = _find_folder(svc, parent, session)
            files = _download_gait_folder(svc, session_folder, session_dir)
        else:
            files = _download_gait_folder(svc, parent, session_dir)
        result[session] = files
        if progress_cb:
            progress_cb((i + 1) / 3)

    return result
