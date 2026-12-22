"""Stage 2 cell text: recover each cell's column headers and row context, then write the
text the cell model scores ("row label | header > subheader | value | Row context: ... | Table: caption").

When the paper HTML (cells/html.py) or the scraper's cell spans match the table exactly, headers
come from there; otherwise only safe guesses from the corpus rows are used.
Cell ids and row/column numbers always stay the corpus ones.
"""
import re
from collections import defaultdict
from table_retrieval.data import digest
from .cells import make_cells, text_value as text

# Checks whether a cell value looks numeric.
def numeric(value):
    value = text(value)
    return bool(re.match(r'^\$?[-+]?\d', value))

# Tries to identify the header rows and where the table body begins.
def header_layout(table):
    rows = table['rows']
    if len(rows) < 3:
        return None
    width = max(map(len, rows))
    for header_row in range(min(3, len(rows) - 2)):
        header = rows[header_row]
        body = rows[header_row + 1:]
        if not body or any(len(r) != width for r in body):
            continue
        if len(header) == width:
            if (all(text(v) and not numeric(v) for v in header)
                    and sum(any(numeric(r[c]) for r in body) for c in range(width)) >= width / 2):
                return dict(header_row=header_row, offset=0, body_start=header_row + 1, indicator_count=0)
        elif header_row == 1 and 0 < width - len(header) < width:
            offset = width - len(header)
            indicators = {'', '$\\checkmark$', '✓', '✔', '\\checkmark'}
            if (len(rows[0]) >= offset and all(text(v) for v in rows[0][:offset])
                    and all(text(v) and not numeric(v) for v in header)
                    and all(text(r[c]) in indicators for r in body for c in range(offset))
                    and all(numeric(r[c]) for r in body for c in range(offset, width))):
                return dict(header_row=header_row, offset=offset, body_start=header_row + 1, indicator_count=offset)
    return None

# Normalizes whitespace so cell text can be compared reliably.
def normalize(value):
    # Only normalize whitespace: do not equate different numbers or math labels.
    return " ".join(text(value).split())

# Matches corpus table rows to the same rows in the optional source HTML.
# It tries to answer: Does this corpus table exactly correspond to one table section in the original HTML?
def find_alignment(rows, sources):
    """Match all original cells, including blanks, to one contiguous HTML block."""
    wanted = [[normalize(value) for value in row] for row in rows]
    matches = []
    for source in sources:
        by_row = defaultdict(list)
        for cell in source["cells"]:
            by_row[cell["row"]].append(cell)
        source_rows = [sorted(by_row[row], key=lambda cell: cell["col"])
                       for row in range(source["n_rows"])]
        values = [[normalize(cell["text"]) for cell in row] for row in source_rows]
        for start in range(len(values) - len(wanted) + 1):
            if values[start:start + len(wanted)] == wanted:
                matches.append((source, start, source_rows[start:start + len(wanted)]))
    if len(matches) != 1:
        return None, "ambiguous_alignment" if matches else "no_exact_alignment"
    source, start, aligned_rows = matches[0]
    return {
        "source": source, "start": start, "rows": aligned_rows,
        "coordinates": {(row, column): cell for row, cells in enumerate(aligned_rows)
                        for column, cell in enumerate(cells)},
    }, "exact_html_row_alignment"

# Determines where header rows end and the table body begins.
def body_start(table, alignment):
    rows = table["rows"]
    inferred = header_layout(table)
    if inferred:
        return inferred["body_start"], "conservative_numeric_layout"
    # Source spans plus textual header rows and consistently numerical body rows
    # establish an alignment even when the legacy corpus compressed merged cells.
    if alignment:
        for first in range(1, min(4, len(rows) - 1)):
            headers, body = rows[:first], rows[first:]
            if any(numeric(value) for row in headers for value in row if text(value)):
                continue
            if all(sum(numeric(value) for value in row) >= max(1, len(row) // 3)
                   for row in body):
                return first, "html_spans_with_numeric_body_boundary"
    cells = make_cells("table", table)
    if cells[0]["header_source"] == "inferred_hierarchy":
        width = max(map(len, rows))
        return next(index for index, row in enumerate(rows) if len(row) == width), "existing_inferred_hierarchy"
    if cells[0]["header_source"] in ("flat_first_row", "source_structure"):
        return 1, "existing_header_convention"
    return None, "unknown_header_boundary"

# Collects all header labels that apply to a column.
def headers_for_column(header_rows, column):
    labels = []
    for row in header_rows:
        for cell in row:
            value = text(cell['text'])
            if cell['col'] <= column < cell['col'] + cell.get('colspan', 1) and value and value not in labels:
                labels.append(value)
    return labels

def column_headers(table, sources):
    """Full header of each column ("nuScenes > 25%") and the number of header rows.

    Uses the paper HTML to undo merged header cells. Returns None unless the table matches
    exactly one HTML table and every body row has one cell per column (rows holding only a
    section label are allowed).
    """
    alignment, _ = find_alignment(table["rows"], sources)
    if alignment is None:
        return None
    width = max(cell["col"] + cell.get("colspan", 1) for row in alignment["rows"] for cell in row)
    first_body, _ = body_start(table, alignment)
    # A header cell spanning some (not all) columns is split by the row below it,
    # so that row is a header too ("nuScenes" over "LP | 1% | ... | 25%").
    # A row whose only text is one cell spanning several columns is a section label ("HCN"),
    # never a header row. One plain cell ("1K tokens/sec" under a column) can be a header.
    def labelled(row):
        filled = [cell for cell in row if text(cell["text"])]
        return not (len(filled) == 1 and filled[0].get("colspan", 1) > 1)
    rows = alignment["rows"]
    for index, row in enumerate(rows[:4]):
        if index >= (first_body or 1) + 1 and not any(cell.get("colspan", 1) > 1 for cell in rows[index - 1]):
            break
        if not labelled(row):
            continue
        if any(1 < cell.get("colspan", 1) < width and text(cell["text"]) for cell in row):
            split = index + 1 < len(rows) and labelled(rows[index + 1])
            first_body = max(first_body or 0, index + 2 if split else index + 1)
    if not first_body or first_body >= len(alignment["rows"]):
        return None
    header_rows = alignment["rows"][:first_body]
    for row in alignment["rows"][first_body:]:
        columns = [cell["col"] for cell in row]
        if columns == list(range(width)) and not any(cell.get("colspan", 1) > 1 for cell in row):
            continue
        if sum(bool(text(cell["text"])) for cell in row) > 1:
            return None
    columns = [" > ".join(headers_for_column(header_rows, column)) for column in range(width)]
    if not any(columns):
        return None
    return {"columns": columns, "header_rows": first_body}

# Extracts non-numeric row conditions from aligned source structure.
def aligned_row_context(alignment, row, first_body, target):
    """Only named categorical prefixes, never neighboring numeric results."""
    # Include categorical cells inherited from earlier rows through a rowspan.
    active = [cell for source_row in alignment['rows'][first_body:row + 1]
              for cell in source_row
              if cell['row'] <= target['row'] < cell['row'] + cell.get('rowspan', 1)]
    prefix = []
    for cell in sorted(active, key=lambda item: item['col']):
        if numeric(cell['text']):
            break
        prefix.append(cell['col'])
    labels = []
    for column in prefix[:5]:
        names = headers_for_column(alignment['rows'][:first_body], column)
        if not names:
            continue
        origins = [cell for source_row in alignment['rows'][first_body:row + 1]
                   for cell in source_row if cell['col'] == column and
                   cell['row'] <= target['row'] < cell['row'] + cell.get('rowspan', 1)]
        if len(origins) == 1:
            labels.append(' > '.join(names) + '=' + (text(origins[0]['text']) or '<empty>'))
    return labels

# Recovers header and row context using only the corpus table structure.
def corpus_cell_context(table, row, column, first_body, headers):
    inferred = header_layout(table)
    labels, recovery = [], 'original'
    if inferred and row >= first_body:
        index = column - inferred['offset']
        header = table['rows'][inferred['header_row']]
        if 0 <= index < len(header):
            headers = [text(header[index])]
            recovery = 'conservative_corpus_leaf_header'
        if inferred['indicator_count']:
            labels = [f'{text(table["rows"][0][index])}='
                      f'{text(table["rows"][row][index]) or "<empty>"}'
                      for index in range(inferred['indicator_count'])]
    return headers, labels, recovery

def repeated_group_layout(rows):
    """Infer one omitted leading group cell only from repeated typed row blocks.

    Require two or more named groups, identical numeric condition sequences,
    and numeric/missing measurements. Other shortened rows remain ambiguous.
    This is corpus inference, never a claim of source-verified HTML structure.
    """
    width = max(map(len, rows))
    if width < 3 or len(rows[0]) != width:
        return None
    header = rows[0]
    if any(not text(value) or numeric(value) for value in header):
        return None
    missing = {'', '✗', '×', '✕', '-', '—', '–', 'N/A', 'n/a', 'NA', 'None'}

    def measurements(values):
        return (any(numeric(value) for value in values)
                and all(numeric(value) or text(value) in missing for value in values))

    groups, mapping = [], {}
    current = None
    for index, row in enumerate(rows[1:], 1):
        if (len(row) == width and text(row[0]) and not numeric(row[0])
                and numeric(row[1]) and measurements(row[2:])):
            current = {'name': text(row[0]), 'conditions': []}
            groups.append(current)
        elif not (current is not None and len(row) == width - 1
                  and numeric(row[0]) and measurements(row[1:])):
            return None
        offset = width - len(row)
        condition = text(row[1 - offset])
        current['conditions'].append(normalize(condition))
        mapping[index] = {'offset': offset, 'name': current['name'], 'condition': condition}
    if (len(groups) < 2 or len({group['name'] for group in groups}) != len(groups)
            or len(groups[0]['conditions']) < 2
            or any(group['conditions'] != groups[0]['conditions'] for group in groups[1:])):
        return None
    return mapping


# Builds reliable header and row context for every cell while preserving its original coordinates.
def recover_table(table_id, table, sources=(), html_path=None):
    """Build source-backed context while retaining the original cell IDs."""
    if not sources and isinstance(table.get("cells"), list) and table["cells"]:
        cells = table["cells"]
        if all(isinstance(cell, dict) and type(cell.get("row")) is int and cell['row'] >= 0 and
               type(cell.get("col")) is int and cell['col'] >= 0 and 'text' in cell and
               all(type(cell.get(key, 1)) is int and cell.get(key, 1) >= 1
                   for key in ('rowspan', 'colspan')) for cell in cells):
            sources = [{"index": 0, "cells": cells,
                        "n_rows": max(cell["row"] for cell in cells) + 1}]
    alignment, status = find_alignment(table["rows"], sources) if sources else (None, "html_unavailable")
    first_body, boundary = body_start(table, alignment)
    original = make_cells(table_id, table)
    grouped = repeated_group_layout(table['rows'])
    if grouped and alignment is None:
        first_body, boundary = 1, 'repeated_group_layout'
    contexts = {}
    for cell in original:
        # Source-facing cell coordinates are one-based; list/span indices are not.
        row, column = cell["row"] - 1, cell["column"] - 1
        headers = list(cell["header_path"])
        row_labels = []
        row_label = cell['row_label']
        recovery = "original"
        header_known = None
        if alignment and first_body is not None:
            target = alignment["coordinates"][(row, column)]
            labels = headers_for_column(alignment['rows'][:first_body], target['col'])
            if labels:
                headers = labels
                recovery = "aligned_html_spans"
            if row >= first_body:
                row_labels = aligned_row_context(alignment, row, first_body, target)
                inherited = [label for label in row_labels
                             if label.split('=', 1)[-1] != row_label]
                if inherited and target['col'] != column:
                    row_label = '; '.join(inherited + [row_label])
                # A source-verified group span plus the repeated condition pattern
                # identifies the numeric row condition without adding nearby results.
                if grouped and row in grouped:
                    group = grouped[row]
                    header = table['rows'][0]
                    group_label = f'{text(header[0])}={group["name"]}'
                    condition_headers = headers_for_column(alignment['rows'][:first_body], 1)
                    if (target['col'] == column + group['offset']
                            and group_label in row_labels
                            and condition_headers == [text(header[1])]):
                        row_labels.append(f'{text(header[1])}={group["condition"]}')
                        row_label = group['name'] + ' > ' + group['condition']
        elif grouped and row in grouped:
            group = grouped[row]
            header = table['rows'][0]
            headers = [text(header[column + group['offset']])]
            row_labels = [f'{text(header[0])}={group["name"]}',
                          f'{text(header[1])}={group["condition"]}']
            row_label = group['name'] + ' > ' + group['condition']
            recovery = 'inferred_leading_rowspan'
        elif first_body is not None:
            headers, row_labels, recovery = corpus_cell_context(table, row, column, first_body, headers)
            # Raw positions cannot establish headings on a compressed body row.
            # Exact source alignment or the repeated-group rule above is required.
            width = max(map(len, table['rows']))
            if (row >= first_body and len(table['rows'][0]) == width
                    and len(table['rows'][row]) != width):
                headers, row_labels = [f'Column {column}'], []
                recovery, header_known = 'ambiguous_ragged_row', False
        contexts[cell["cell_id"]] = {
            "header_path": headers, "row_context": row_labels, "row_label": row_label,
            "cell_kind": "unknown" if first_body is None else "header" if row < first_body else "body",
            "header_recovery": recovery,
            "header_known": (bool(headers) and not all(re.fullmatch(r"Column \d+", value) for value in headers)
                             if header_known is None else header_known),
        }
    audit = {
        "table_id": table_id, "alignment": status, "header_boundary": boundary,
        "body_start": first_body + 1 if first_body is not None else None,
        "html_path": str(html_path) if html_path else None,
        "html_sha256": digest(html_path) if html_path and html_path.is_file() else None,
        "source_table_index": alignment["source"]["index"] if alignment else None,
        "source_row_offset": alignment["start"] if alignment else None,
        "cells": len(original),
        "recovered_header_cells": sum(context["header_recovery"] != "original" for context in contexts.values()),
    }
    return contexts, audit


# ---------------------------------------------------------------- the text the cell model reads

# Identifies the current structural cell representation format.
REPRESENTATION_VERSION = 'structural_v2'

# Builds the BGE text for one cell using its row, header, value, and table context.
def structural_bge_text(cell, table, context):
    """Place local row/header/value semantics before optional table metadata."""
    parts = [f'{cell["row_label"]} | {" > ".join(context["header_path"])} | {text(cell["value"])}']
    if context['row_context']:
        parts.append('Row context: ' + '; '.join(context['row_context']))
    for key, label in (('caption', 'Table'), ('sub_caption', 'Subtable'), ('paper_title', 'Paper')):
        if text(table.get(key)):
            parts.append(f'{label}: {text(table[key])}')
    return ' | '.join(parts)

# Creates cells, recovers their table structure, and replaces each cell's text with the structural BGE representation.
def build_structural_cells(table_id, table, sources=(), html_path=None):
    """Use the same recovered semantics for ranking and returned evidence.

    Source identities, raw corpus coordinates and values are never changed.
    """
    cells = make_cells(table_id, table)
    contexts, audit = recover_table(table_id, table, sources, html_path)
    for cell in cells:
        context = contexts[cell['cell_id']]
        cell.update({key: context[key] for key in (
            'header_path', 'row_label', 'row_context', 'header_recovery', 'header_known', 'cell_kind')})
        if context['header_recovery'] != 'original':
            cell['header_source'] = context['header_recovery']
        cell['text'] = structural_bge_text(cell, table, context)
    return cells, audit
