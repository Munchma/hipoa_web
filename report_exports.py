"""Report-ready export helpers for the analysis package."""

from io import BytesIO

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


def _shade(cell, fill: str):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn('w:shd'))
    if shd is None:
        shd = OxmlElement('w:shd')
        tc_pr.append(shd)
    shd.set(qn('w:fill'), fill)


def _cell_margins(cell, top=80, start=120, bottom=80, end=120):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in('w:tcMar')
    if tc_mar is None:
        tc_mar = OxmlElement('w:tcMar')
        tc_pr.append(tc_mar)
    for margin, value in (
            ('top', top), ('start', start), ('bottom', bottom), ('end', end)):
        node = tc_mar.find(qn(f'w:{margin}'))
        if node is None:
            node = OxmlElement(f'w:{margin}')
            tc_mar.append(node)
        node.set(qn('w:w'), str(value))
        node.set(qn('w:type'), 'dxa')


def _set_repeat_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement('w:tblHeader')
    tbl_header.set(qn('w:val'), 'true')
    tr_pr.append(tbl_header)


def metrics_to_docx_bytes(rows: list, patient_id: str) -> bytes:
    """Create a clean Word table for insertion into a student report."""
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(1)
    section.right_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)

    normal = doc.styles['Normal']
    normal.font.name = 'Calibri'
    normal.font.size = Pt(10)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.1

    title = doc.add_paragraph()
    title.paragraph_format.space_after = Pt(8)
    run = title.add_run('Table 1 - Discrete Gait Metrics')
    run.bold = True
    run.font.name = 'Calibri'
    run.font.size = Pt(16)
    run.font.color.rgb = RGBColor(46, 116, 181)

    subtitle = doc.add_paragraph()
    subtitle.paragraph_format.space_after = Pt(10)
    sub_run = subtitle.add_run(
        f'Patient {patient_id}: M0, M6, and matched healthy control (HEA)'
    )
    sub_run.font.name = 'Calibri'
    sub_run.font.size = Pt(10)
    sub_run.font.color.rgb = RGBColor(75, 85, 99)

    table = doc.add_table(rows=1, cols=4)
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    table.autofit = False
    table.style = 'Table Grid'
    widths = [Inches(3.5), Inches(1.0), Inches(1.0), Inches(1.0)]
    for column, width in zip(table.columns, widths):
        column.width = width
    for grid_col, width in zip(table._tbl.tblGrid.gridCol_lst, widths):
        grid_col.set(qn('w:w'), str(int(width.twips)))
    headers = ['Metric', 'HEA', 'M0', 'M6']
    header = table.rows[0]
    _set_repeat_header(header)
    for i, (cell, text, width) in enumerate(zip(header.cells, headers, widths)):
        cell.width = width
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _cell_margins(cell)
        _shade(cell, 'F2F4F7')
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(text)
        r.bold = True
        r.font.name = 'Calibri'
        r.font.size = Pt(9)

    for label, values in rows:
        cells = table.add_row().cells
        content = [
            label,
            str(values.get('HEA', '-')),
            str(values.get('M0', '-')),
            str(values.get('M6', '-')),
        ]
        for i, (cell, text, width) in enumerate(zip(cells, content, widths)):
            cell.width = width
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _cell_margins(cell)
            p = cell.paragraphs[0]
            p.alignment = (
                WD_ALIGN_PARAGRAPH.LEFT if i == 0
                else WD_ALIGN_PARAGRAPH.CENTER
            )
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(text)
            r.font.name = 'Calibri'
            r.font.size = Pt(8.5)

    note = doc.add_paragraph()
    note.paragraph_format.space_before = Pt(8)
    note.paragraph_format.space_after = Pt(0)
    note_run = note.add_run(
        'Note. M0 = pre-operative assessment; M6 = six-month '
        'post-operative assessment; HEA = matched healthy control. '
        'Values are calculated from time-normalized mean gait-cycle waveforms.'
    )
    note_run.italic = True
    note_run.font.name = 'Calibri'
    note_run.font.size = Pt(9)
    note_run.font.color.rgb = RGBColor(75, 85, 99)

    output = BytesIO()
    doc.save(output)
    return output.getvalue()
