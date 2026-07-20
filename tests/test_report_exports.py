from io import BytesIO
import os
import sys

from docx import Document

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from metrics import metric_guide, metrics_to_html
from report_exports import metrics_to_docx_bytes


ROWS = [
    ('Peak R hip flexion (°)', {'M0': '24.6', 'M6': '28.6', 'HEA': '19.2'}),
    ('Extension deficit vs. HEA (°)', {'M0': '17.5', 'M6': '14.1', 'HEA': '0.0'}),
]


def test_metric_guide_has_plain_language_content():
    guide = metric_guide('Extension deficit vs. HEA (°)')
    assert 'healthy control' in guide['definition']
    assert 'Smaller' in guide['reading_tip']


def test_interactive_html_contains_hover_context():
    html = metrics_to_html(ROWS)
    assert 'title=' in html
    assert 'Pre-operative baseline' in html
    assert 'Six-month post-operative value' in html


def test_docx_export_contains_clean_report_table():
    data = metrics_to_docx_bytes(ROWS, 'HOA015')
    assert data[:2] == b'PK'
    doc = Document(BytesIO(data))
    assert 'Table 1 - Discrete Gait Metrics' in doc.paragraphs[0].text
    assert len(doc.tables) == 1
    table = doc.tables[0]
    assert [cell.text for cell in table.rows[0].cells] == [
        'Metric', 'HEA', 'M0', 'M6'
    ]
    grid_widths = [int(col.get('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}w'))
                   for col in table._tbl.tblGrid.gridCol_lst]
    assert grid_widths == [5040, 1440, 1440, 1440]
    assert 'pre-operative assessment' in doc.paragraphs[-1].text
