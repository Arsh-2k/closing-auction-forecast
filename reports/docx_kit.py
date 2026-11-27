import re

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

FONT = 'Times New Roman'


def _set_font(style, size, bold=False, italic=False):
    style.font.name = FONT
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.italic = italic
    style.font.color.rgb = RGBColor(0, 0, 0)
    rpr = style.element.get_or_add_rPr()
    fonts = rpr.find(qn('w:rFonts'))
    if fonts is None:
        fonts = OxmlElement('w:rFonts')
        rpr.append(fonts)
    for attr in ('w:ascii', 'w:hAnsi', 'w:eastAsia', 'w:cs'):
        fonts.set(qn(attr), FONT)
    for attr in ('w:asciiTheme', 'w:hAnsiTheme', 'w:eastAsiaTheme', 'w:cstheme'):
        if fonts.get(qn(attr)) is not None:
            del fonts.attrib[qn(attr)]


def _shade(cell, hex_color):
    pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), hex_color)
    pr.append(shd)


def _field(run, instruction):
    for kind, text in (('begin', None), (None, instruction), ('end', None)):
        if kind:
            el = OxmlElement('w:fldChar')
            el.set(qn('w:fldCharType'), kind)
        else:
            el = OxmlElement('w:instrText')
            el.set(qn('xml:space'), 'preserve')
            el.text = text
        run._r.append(el)


class Doc:
    def __init__(self, footer_text=''):
        self.d = Document()
        self.figures = 0
        self.tables = 0
        self.cite_map = None
        self.cite_raw = False
        section = self.d.sections[0]
        section.page_height, section.page_width = Cm(29.7), Cm(21.0)
        section.orientation = WD_ORIENT.PORTRAIT
        for side in ('left_margin', 'right_margin', 'top_margin', 'bottom_margin'):
            setattr(section, side, Cm(2.54))
        normal = self.d.styles['Normal']
        _set_font(normal, 12)
        normal.paragraph_format.line_spacing = 1.5
        normal.paragraph_format.space_after = Pt(6)
        normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        for level, size in ((1, 14), (2, 12), (3, 12)):
            style = self.d.styles[f'Heading {level}']
            _set_font(style, size, bold=True, italic=level == 3)
            style.paragraph_format.space_before = Pt(12 if level == 1 else 8)
            style.paragraph_format.space_after = Pt(6)
            style.paragraph_format.keep_with_next = True
            style.paragraph_format.line_spacing = 1.15
        for name in ('List Bullet', 'List Number', 'Caption'):
            _set_font(self.d.styles[name], 12)
        self._footer(footer_text)

    def _footer(self, text):
        p = self.d.sections[0].footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if text:
            r = p.add_run(text + '    |    Page ')
            r.font.size = Pt(10)
        r = p.add_run()
        r.font.size = Pt(10)
        _field(r, 'PAGE')

    def _cite(self, text):
        if not self.cite_map or self.cite_raw:
            return text
        text = re.sub(r'\[(\d{1,2})\]', lambda m: f'[{self.cite_map.get(int(m.group(1)), int(m.group(1)))}]', text)
        return re.sub(r'\[\d+\](?:,\s*\[\d+\])+',
                      lambda m: ', '.join(f'[{n}]' for n in sorted(map(int, re.findall(r'\d+', m.group(0))))), text)

    def _runs(self, p, text, size=None):
        text = self._cite(text)
        for part in re.split(r'(\*\*[^*]+\*\*|\*[^*]+\*)', text):
            if not part:
                continue
            if part.startswith('**'):
                run = p.add_run(part[2:-2])
                run.bold = True
            elif part.startswith('*'):
                run = p.add_run(part[1:-1])
                run.italic = True
            else:
                run = p.add_run(part)
            if size:
                run.font.size = Pt(size)
        return p

    def h1(self, text):
        return self.d.add_heading(text, level=1)

    def h2(self, text):
        return self.d.add_heading(text, level=2)

    def h3(self, text):
        return self.d.add_heading(text, level=3)

    def p(self, text, align=None, size=None, space_after=None):
        para = self._runs(self.d.add_paragraph(), text, size)
        if align == 'center':
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif align == 'left':
            para.alignment = WD_ALIGN_PARAGRAPH.LEFT
        if space_after is not None:
            para.paragraph_format.space_after = Pt(space_after)
        return para

    def bullets(self, items, style='List Bullet'):
        for item in items:
            para = self._runs(self.d.add_paragraph(style=style), item)
            para.paragraph_format.space_after = Pt(2)
            para.alignment = WD_ALIGN_PARAGRAPH.LEFT

    def numbered(self, items):
        """Typed numbers, so every list starts at 1 instead of continuing an earlier list."""
        for i, item in enumerate(items, start=1):
            para = self._runs(self.d.add_paragraph(), f'{i}.\t' + item)
            fmt = para.paragraph_format
            fmt.left_indent, fmt.first_line_indent = Cm(0.9), Cm(-0.6)
            fmt.tab_stops.add_tab_stop(Cm(0.9))
            fmt.space_after = Pt(2)
            para.alignment = WD_ALIGN_PARAGRAPH.LEFT

    def caption(self, text):
        para = self.d.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.keep_with_next = False
        run = para.add_run(text)
        run.bold = True
        run.font.size = Pt(11)
        return para

    def table(self, header, rows, caption=None, widths=None, size=10.5, align_numbers=True):
        if caption:
            self.tables += 1
            cap = self.caption(f'Table {self.tables}: {caption}')
            cap.paragraph_format.keep_with_next = True
        t = self.d.add_table(rows=1, cols=len(header))
        t.style = 'Table Grid'
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, h in enumerate(header):
            cell = t.rows[0].cells[i]
            cell.text = ''
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.LEFT
            run = cell.paragraphs[0].add_run(str(h))
            run.bold = True
            run.font.size = Pt(size)
            _shade(cell, 'D9E2F3')
        for row in rows:
            cells = t.add_row().cells
            for i, value in enumerate(row):
                cells[i].text = ''
                para = cells[i].paragraphs[0]
                self._runs(para, str(value), size)
                numeric = re.fullmatch(r'[+\-]?[\d,.]+%?( bps)?', str(value).strip()) is not None
                para.alignment = WD_ALIGN_PARAGRAPH.RIGHT if (numeric and align_numbers and i > 0) else WD_ALIGN_PARAGRAPH.LEFT
        for r, row in enumerate(t.rows):
            tr_pr = row._tr.get_or_add_trPr()
            cant_split = OxmlElement('w:cantSplit')
            tr_pr.append(cant_split)
            for cell in row.cells:
                for para in cell.paragraphs:
                    para.paragraph_format.line_spacing = 1.0
                    para.paragraph_format.space_after = Pt(0)
                    para.paragraph_format.keep_with_next = len(t.rows) <= 18 and r < len(t.rows) - 1
        if widths:
            t.autofit = False
            grid = t._tbl.tblGrid
            for i, w in enumerate(widths):
                grid.gridCol_lst[i].w = Cm(w)
                t.columns[i].width = Cm(w)
            for row in t.rows:
                for i, w in enumerate(widths):
                    row.cells[i].width = Cm(w)
        self.d.add_paragraph().paragraph_format.space_after = Pt(2)
        return t

    def figure(self, path, caption, width_cm=15.5):
        if not path.exists():
            return None
        para = self.d.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.keep_with_next = True
        para.add_run().add_picture(str(path), width=Cm(width_cm))
        self.figures += 1
        return self.caption(f'Figure {self.figures}: {caption}')

    def link(self, url, text=None, align=None):
        para = self.d.add_paragraph()
        if align == 'center':
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        part = OxmlElement('w:hyperlink')
        part.set(qn('r:id'), self.d.part.relate_to(url, 'http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink', is_external=True))
        run = OxmlElement('w:r')
        rpr = OxmlElement('w:rPr')
        for tag, val in (('w:color', '1F4E9A'), ('w:u', 'single')):
            el = OxmlElement(tag)
            el.set(qn('w:val'), val)
            rpr.append(el)
        run.append(rpr)
        t = OxmlElement('w:t')
        t.text = text or url
        run.append(t)
        part.append(run)
        para._p.append(part)
        return para

    def page_break(self):
        self.d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    def save(self, path):
        self.d.save(str(path))
        return path
