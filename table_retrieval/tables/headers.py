"""Recover each column's full header from the paper's HTML page, such as "nuScenes > 25%".

The corpus stores a table as plain rows, which loses merged header cells: "nuScenes" spanning
"1% | 10% | 25%" ends up over only one column. When the paper's HTML is available,
column_headers() matches the table to exactly one HTML table and reads the full header of every
column. The router adds these headers to each table it returns, so the judge and the generator
see which header each number belongs to. Without the HTML, tables are used as they are.
"""

from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import re


def text(value):
    return "" if value is None else str(value).strip()


def numeric(value):
    """True if a cell value looks like a number."""
    return bool(re.match(r"^\$?[-+]?\d", text(value)))


def normalize(value):
    """Collapse whitespace only, so different numbers or math labels never compare equal."""
    return " ".join(text(value).split())


# ---------------------------------------------------------------- reading the paper HTML


def cell_text(element):
    """Text of an HTML table cell, keeping math as $...$ and footnote marks as [^n]."""
    from bs4 import NavigableString

    if isinstance(element, NavigableString):
        return str(element)
    if element.name == "math":
        alt = element.get("alttext", "")
        return f"${alt}$" if alt else element.get_text()
    if element.name == "table":
        return " ".join(
            " ".join(cell.get_text().split())
            for cell in element.find_all(["td", "th"])
            if cell.get_text().strip()
        )
    classes = element.get("class", [])
    if "ltx_note" in classes and "ltx_role_footnote" in classes:
        marker = element.find("sup", class_="ltx_note_mark")
        return "[^" + (marker.get_text(strip=True) if marker else "?") + "]"
    return "".join(cell_text(child) for child in element.children)


def extract_grid(table):
    """The cells of an HTML table with their row, column and spans, and the number of rows."""
    rows = []
    for child in table.find_all(["thead", "tbody", "tfoot", "tr"], recursive=False):
        rows.extend(
            [child] if child.name == "tr" else child.find_all("tr", recursive=False)
        )
    cells, occupied, row_index = [], set(), 0
    for row in rows:
        tags = row.find_all(["th", "td"], recursive=False)
        column = 0
        for tag in tags:
            while (row_index, column) in occupied:
                column += 1
            colspan = int(tag.get("colspan", 1) or 1)
            rowspan = int(tag.get("rowspan", 1) or 1)
            cell = dict(
                row=row_index,
                col=column,
                text=" ".join(cell_text(tag).split()),
                is_header=tag.name == "th",
            )
            if colspan > 1:
                cell["colspan"] = colspan
            if rowspan > 1:
                cell["rowspan"] = rowspan
            cells.append(cell)
            occupied.update(
                (r, c)
                for r in range(row_index, row_index + rowspan)
                for c in range(column, column + colspan)
            )
            column += colspan
        if tags:
            row_index += 1
    return cells, row_index


def source_tables(path):
    """Every top-level table of an HTML file, as cell grids."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(Path(path).read_text(encoding="utf-8"), "html.parser")
    sources = []
    for index, table in enumerate(soup.find_all("table")):
        if table.find_parent("table") is not None:
            continue
        cells, n_rows = extract_grid(table)
        if cells:
            sources.append(
                dict(index=index, html_id=table.get("id"), cells=cells, n_rows=n_rows)
            )
    return sources


@lru_cache(maxsize=32)
def _cached_sources(path, modified, size):
    # The file's change time and size are part of the key, so an edited file is read again.
    return source_tables(path)


def load_table_sources(table_id, directory=None):
    """The HTML tables of a table's paper, and the file path; ((), None) when there is no HTML."""
    if directory is None:
        return (), None
    paper = table_id.split("::", 1)[0].split("_", 1)[0]
    if not re.fullmatch(r"\d{4}\.\d{4,5}(?:v\d+)?", paper):
        return (), None
    path = Path(directory) / f"{paper}.html"
    if not path.is_file():
        return (), None
    stat = path.stat()
    return _cached_sources(path.resolve(), stat.st_mtime_ns, stat.st_size), path


# ---------------------------------------------------------------- finding the header rows


def header_layout(table):
    """Where the body starts, for a simple table: one text header row over numeric columns."""
    rows = table["rows"]
    if len(rows) < 3:
        return None
    width = max(map(len, rows))
    for header_row in range(min(3, len(rows) - 2)):
        header = rows[header_row]
        body = rows[header_row + 1 :]
        if not body or any(len(r) != width for r in body):
            continue
        if len(header) == width:
            if (
                all(text(v) and not numeric(v) for v in header)
                and sum(any(numeric(r[c]) for r in body) for c in range(width))
                >= width / 2
            ):
                return dict(
                    header_row=header_row,
                    offset=0,
                    body_start=header_row + 1,
                    indicator_count=0,
                )
        elif header_row == 1 and 0 < width - len(header) < width:
            offset = width - len(header)
            indicators = {"", "$\\checkmark$", "✓", "✔", "\\checkmark"}
            if (
                len(rows[0]) >= offset
                and all(text(v) for v in rows[0][:offset])
                and all(text(v) and not numeric(v) for v in header)
                and all(text(r[c]) in indicators for r in body for c in range(offset))
                and all(numeric(r[c]) for r in body for c in range(offset, width))
            ):
                return dict(
                    header_row=header_row,
                    offset=offset,
                    body_start=header_row + 1,
                    indicator_count=offset,
                )
    return None


def scraper_header_kind(table):
    """How the scraper's data shows the header: from its own cell spans, from the first row,
    as a two-level header over one missing stub column, or not at all (None)."""
    cells, width = table.get("cells"), table.get("n_cols")
    if (
        isinstance(cells, list)
        and type(width) is int
        and width >= 1
        and all(isinstance(cell, dict) for cell in cells)
    ):
        body_rows = [
            cell.get("row") for cell in cells if cell.get("is_header") is False
        ]
        if body_rows and all(type(row) is int for row in body_rows):
            body = min(body_rows)
            headers = [
                cell
                for cell in cells
                if cell.get("is_header") is True
                and type(cell.get("row")) is int
                and cell["row"] < body
            ]
            if headers and all(
                type(cell.get("col")) is int
                and type(cell.get("colspan", 1)) is int
                and cell.get("colspan", 1) >= 1
                for cell in headers
            ):
                return "source_structure"
    rows = table["rows"]
    width = max(map(len, rows))
    if width < 1:
        return None
    if len({len(row) for row in rows}) == 1 or (
        len(rows[0]) == width and all(text(v) for v in rows[0])
    ):
        return "flat_first_row"
    body = next((index for index, row in enumerate(rows) if len(row) == width), None)
    if body is None or body < 2 or any(len(row) != width for row in rows[body:]):
        return None
    if {len(row) for row in rows[1:body]} != {width - 1} or width < 2:
        return None
    top_stub = text(rows[0][0]) if rows[0] else ""
    if not top_stub or len([v for v in rows[0][1:] if text(v)]) != 1:
        return None
    return "inferred_hierarchy"


def body_start(table, alignment):
    """The first body row of the table (after its header rows), or None if it is unclear."""
    rows = table["rows"]
    inferred = header_layout(table)
    if inferred:
        return inferred["body_start"]
    # The HTML spans plus text header rows over mostly numeric body rows fix the boundary
    # even when the corpus rows lost merged cells.
    if alignment:
        for first in range(1, min(4, len(rows) - 1)):
            headers, body = rows[:first], rows[first:]
            if any(numeric(value) for row in headers for value in row if text(value)):
                continue
            if all(
                sum(numeric(value) for value in row) >= max(1, len(row) // 3)
                for row in body
            ):
                return first
    if not any(text(value) for row in rows for value in row):
        raise ValueError("Table has no nonempty cells.")
    kind = scraper_header_kind(table)
    if kind == "inferred_hierarchy":
        width = max(map(len, rows))
        return next(index for index, row in enumerate(rows) if len(row) == width)
    if kind in ("flat_first_row", "source_structure"):
        return 1
    return None


# ---------------------------------------------------------------- full column headers


def find_alignment(rows, sources):
    """Match the corpus rows, blanks included, to exactly one block of rows in one HTML table."""
    wanted = [[normalize(value) for value in row] for row in rows]
    matches = []
    for source in sources:
        by_row = defaultdict(list)
        for cell in source["cells"]:
            by_row[cell["row"]].append(cell)
        source_rows = [
            sorted(by_row[row], key=lambda cell: cell["col"])
            for row in range(source["n_rows"])
        ]
        values = [[normalize(cell["text"]) for cell in row] for row in source_rows]
        for start in range(len(values) - len(wanted) + 1):
            if values[start : start + len(wanted)] == wanted:
                matches.append(source_rows[start : start + len(wanted)])
    return {"rows": matches[0]} if len(matches) == 1 else None


def headers_for_column(header_rows, column):
    """Every header label above a column, top to bottom."""
    labels = []
    for row in header_rows:
        for cell in row:
            value = text(cell["text"])
            if (
                cell["col"] <= column < cell["col"] + cell.get("colspan", 1)
                and value
                and value not in labels
            ):
                labels.append(value)
    return labels


def column_headers(table, sources):
    """Full header of each column ("nuScenes > 25%") and the number of header rows.

    Uses the paper HTML to undo merged header cells. Returns None unless the table matches
    exactly one HTML table and every body row has one cell per column (rows holding only a
    section label are allowed).
    """
    alignment = find_alignment(table["rows"], sources)
    if alignment is None:
        return None
    width = max(
        cell["col"] + cell.get("colspan", 1)
        for row in alignment["rows"]
        for cell in row
    )
    first_body = body_start(table, alignment)

    # A header cell spanning some (not all) columns is split by the row below it,
    # so that row is a header too ("nuScenes" over "LP | 1% | ... | 25%").
    # A row whose only text is one cell spanning several columns is a section label ("HCN"),
    # never a header row. One plain cell ("1K tokens/sec" under a column) can be a header.
    def labelled(row):
        filled = [cell for cell in row if text(cell["text"])]
        return not (len(filled) == 1 and filled[0].get("colspan", 1) > 1)

    rows = alignment["rows"]
    for index, row in enumerate(rows[:4]):
        if index >= (first_body or 1) + 1 and not any(
            cell.get("colspan", 1) > 1 for cell in rows[index - 1]
        ):
            break
        if not labelled(row):
            continue
        if any(
            1 < cell.get("colspan", 1) < width and text(cell["text"]) for cell in row
        ):
            split = index + 1 < len(rows) and labelled(rows[index + 1])
            first_body = max(first_body or 0, index + 2 if split else index + 1)
    if not first_body or first_body >= len(alignment["rows"]):
        return None
    header_rows = alignment["rows"][:first_body]
    for row in alignment["rows"][first_body:]:
        columns = [cell["col"] for cell in row]
        if columns == list(range(width)) and not any(
            cell.get("colspan", 1) > 1 for cell in row
        ):
            continue
        if sum(bool(text(cell["text"])) for cell in row) > 1:
            return None
    columns = [
        " > ".join(headers_for_column(header_rows, column)) for column in range(width)
    ]
    if not any(columns):
        return None
    return {"columns": columns, "header_rows": first_body}
