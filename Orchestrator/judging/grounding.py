"""Check claimed matches against explicit question terms and source labels.

These are ordinary Python checks, not model calls. Local row and column labels
take precedence over broad table context when they identify a different item.
"""
import re
import unicodedata

# Function words may separate explicit terms. Negations, comparison operators,
# numeric values and complete identifiers are intentionally not discarded.
CONNECTORS = {'a', 'an', 'the', 'for', 'of', 'on', 'in', 'at', 'to', 'from',
              'with', 'using', 'and', 'or', 'both', 'between', 'its', 'their'}
METHOD_KEYS = {'method', 'model', 'system', 'approach', 'algorithm', 'architecture'}
CONDITION_KEYS = {'condition', 'grid', 'grid type', 'split', 'dataset split',
                  'feature', 'task', 'setting', 'language', 'temperature',
                  'noise', 'resolution'}
IDENTITY_HEADERS = METHOD_KEYS | {'dataset', 'dimension', 'id', 'index', 'name',
                                 'grid type', 'condition', 'feature', 'task', 'split', 'item'}


def normalized(value):
    value = unicodedata.normalize('NFKC', value).casefold()
    value = value.replace('$', '').replace('{', '').replace('}', '')
    value = value.replace('\\times', 'x').replace('×', 'x').replace('’', "'").replace('−', '-')
    value = re.sub(r'(?<=\d)\s*x\s*(?=\d)', 'x', value)
    value = re.sub(r'\[\s*\d+(?:\s*,\s*\d+)*\s*\]', '', value)
    return re.sub(r'\s+', ' ', value).strip()


def strings(value):
    if isinstance(value, dict):
        return [item for child in value.values() for item in strings(child)]
    if isinstance(value, list):
        return [item for child in value for item in strings(child)]
    return [str(value)] if value is not None else []


def method_identity(value):
    """An English possessive in a question does not rename the method."""
    return normalized(value).removesuffix("'s")


def method_names(source):
    content = source['content']
    values = []
    for label in strings(content.get('row_context', [])):
        key, sep, value = label.partition('=')
        if sep and normalized(key) in METHOD_KEYS:
            values.append(value.strip())
    if values:
        return values
    label = str(content.get('row_label') or '').split(' > ', 1)[0]
    key, sep, value = label.partition('=')
    if sep and normalized(key) in METHOD_KEYS:
        values.append(value.split(';', 1)[0].strip())
    if any(normalized(header) in {'method', 'model'} for header in content.get('header_path', [])):
        values.extend(strings(content.get('value')))
    return values


def dataset_names(source):
    """Prefer explicit local dataset identities over mentions in shared prose."""
    content = source['content']
    values = []
    for label in strings(content.get('row_context', [])):
        key, sep, value = label.partition('=')
        if sep and normalized(key) in {'dataset', 'data set', 'corpus', 'benchmark'}:
            values.append(value.strip())
    if any(normalized(header) in {'dataset', 'data set', 'corpus', 'benchmark'}
           for header in content.get('header_path', [])):
        values.extend(strings(content.get('value')))
    return values


def terms(value):
    tokens = re.findall(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:e[-+]?\d+)?(?:x\d+(?:\.\d+)?)?"
                        r"|[\w]+(?:[.'-][\w]+)*|[%°<>≤≥=]", normalized(value))
    return [token for token in tokens if token not in CONNECTORS]


def ordered_terms(requested, observed):
    """Allow separating words, never fuzzy identifiers, numbers or synonyms."""
    wanted, available = terms(requested), iter(terms(observed))
    return bool(wanted) and all(any(candidate == token for candidate in available) for token in wanted)


def contains_phrase(phrase, content):
    phrase = normalized(phrase)
    return bool(phrase) and any(re.search(r'(?<![\w-])' + re.escape(phrase) + r'(?![\w-])',
                                        normalized(part)) for part in strings(content))


def question_grounded(field, requested, question):
    if field in {'method', 'dataset', 'unit'}:
        return contains_phrase(requested, question)
    return ordered_terms(requested, question)


def local_conditions(source):
    values = []
    for label in strings(source['content'].get('row_context', [])):
        key, sep, value = label.partition('=')
        if sep and normalized(key) in CONDITION_KEYS:
            values.append(value.strip())
    return values


def condition_matches(requested, observed, source):
    """A typed condition key can supply a grammatical type word for its value."""
    qualifiers = set()
    for label in strings(source['content'].get('row_context', [])):
        key, sep, _ = label.partition('=')
        if sep and normalized(key) in CONDITION_KEYS:
            qualifiers.update(terms(key))
    wanted = [token for token in terms(requested) if token not in qualifiers]
    available = iter(token for token in terms(observed) if token not in qualifiers)
    return bool(wanted) and all(any(candidate == token for candidate in available) for token in wanted)


def metric_terms(value):
    """Recognize ordinary noun plurals in metric labels, keeping identifiers exact."""
    result = []
    for token in terms(value):
        if re.fullmatch(r'[a-z]{5,}', token):
            if token.endswith('ies'):
                token = token[:-3] + 'y'
            elif token.endswith(('sses', 'xes', 'ches', 'shes')):
                token = token[:-2]
            elif token.endswith('s') and not token.endswith(('ss', 'us', 'is')):
                token = token[:-1]
        result.append(token)
    return result


def table_caption(source, items, field):
    """A caption can define a whole table, but cannot resolve mixed local rows."""
    if source['modality'] != 'table':
        return ''
    caption = source.get('context', {}).get('caption') or ''
    if not isinstance(caption, str) or re.search(
            r'\b(and|or|versus|vs|between|comparison|compared|comparing|not|no|without|excluding|except|neither)\b|[,;/]',
            normalized(caption)):
        return ''
    peers = [item for item in items.values()
             if item['modality'] == 'table'
             and item['content'].get('table_id') == source['content'].get('table_id')]
    if field == 'method' and any(method_names(item) for item in peers):
        return ''
    if field == 'condition':
        values = {normalized(value) for item in peers for value in local_conditions(item)}
        if len(values) > 1:
            return ''
    return caption


def source_check(check, source, items):
    """Ground a model check without editing source records or trusting captions over rows."""
    field, requested = check['field'], check['requested']
    content = source['content']
    observed = check['observed']
    local = {key: content.get(key) for key in ('row_label', 'row_context', 'header_path', 'value')}
    caption = table_caption(source, items, field)
    scope = 'cell'
    if field == 'method':
        names = method_names(source)
        if len(names) == 1 and method_identity(requested) != method_identity(names[0]):
            check.update(observed=names[0], status='mismatch', grounding_scope='cell')
            return
        if names:
            if (len(names) == 1 and not observed and check['status'] == 'unknown'
                    and method_identity(requested) == method_identity(names[0])):
                observed = names[0]
                check.update(observed=observed, status='match')
            quoted = normalized(observed) in {normalized(name) for name in names}
        else:
            headers = content.get('header_path', [])
            quoted = contains_phrase(observed, headers)
            if not quoted:
                quoted = contains_phrase(observed, caption)
                scope = 'table_caption'
            direct = headers if contains_phrase(requested, headers) else caption
            if not observed and check['status'] == 'unknown' and contains_phrase(requested, direct):
                observed = requested
                check.update(observed=observed, status='match')
                quoted = True
                scope = 'cell' if direct == headers else 'table_caption'
        if quoted and check['status'] == 'match' and method_identity(requested) != method_identity(observed):
            check['status'] = 'mismatch'
    elif field == 'dataset':
        names = dataset_names(source)
        if len(names) == 1 and normalized(requested) != normalized(names[0]):
            check.update(observed=names[0], status='mismatch', grounding_scope='cell')
            return
        quoted = (normalized(observed) in {normalized(name) for name in names}
                  if names else contains_phrase(observed, source))
        if quoted and check['status'] == 'match' and normalized(requested) != normalized(observed):
            check['status'] = 'mismatch'
    elif field == 'condition':
        conditions = local_conditions(source)
        if len(conditions) == 1 and not ordered_terms(conditions[0], requested):
            check.update(observed=conditions[0], status='mismatch', grounding_scope='cell')
            return
        if (len(conditions) == 1 and not observed and check['status'] == 'unknown'
                and condition_matches(requested, conditions[0], source)):
            observed = conditions[0]
            check.update(observed=observed, status='match')
        operators = {'not', 'no', 'without', 'excluding', 'less', 'greater', 'before', 'after'}
        enclosing = [value for value in conditions if contains_phrase(observed, value)]
        if (len(enclosing) == 1 and
                set(terms(requested)) & operators != set(terms(enclosing[0])) & operators):
            check.update(observed=enclosing[0], status='mismatch', grounding_scope='cell')
            return
        quoted = contains_phrase(observed, local)
        if not quoted and contains_phrase(observed, caption):
            quoted, scope = True, 'table_caption'
        if not observed and check['status'] == 'unknown' and ordered_terms(requested, caption):
            observed = caption
            check.update(observed=observed, status='match')
            quoted, scope = True, 'table_caption'
        if quoted and check['status'] == 'match':
            if (not condition_matches(requested, observed, source)
                    or set(terms(requested)) & operators != set(terms(observed)) & operators):
                check['status'] = 'mismatch'
    elif field == 'metric' and source['modality'] == 'table':
        # The caption gives table context, not the meaning of a different column.
        headers = content.get('header_path', [])
        quoted = contains_phrase(observed, headers)
        matches = [header for header in headers if metric_terms(header) == metric_terms(requested)]
        if not quoted and check['status'] in {'match', 'unknown'} and len(matches) == 1:
            observed = matches[0]
            check.update(observed=observed, status='match')
            quoted = True
    else:
        quoted = contains_phrase(observed, source)
    if check['status'] != 'unknown' and not quoted:
        check['status'] = 'unknown'
    check['grounding_scope'] = scope if quoted else 'unresolved'


def label_cell(source):
    if source['modality'] != 'table':
        return False
    content = source['content']
    headers = content.get('header_path') or []
    return (content.get('cell_kind') == 'header'
            or bool(headers) and normalized(headers[-1]) in IDENTITY_HEADERS)


def entity_value(source, field, items):
    """Read a typed row identity, never a score or a caption's incidental number."""
    content = source['content']
    peers = [item['content'] for item in items.values()
             if item['modality'] == source['modality'] == 'table'
             and item['content'].get('table_id') == content.get('table_id')]
    keys = [label.partition('=')[0] for label in strings(content.get('row_context', [])) if '=' in label]
    keys.extend(peer['header_path'][-1] for peer in peers if peer.get('header_path'))
    candidates = {normalized(key) for key in keys if ordered_terms(key, field)}
    if len(candidates) != 1:
        return None
    field = next(iter(candidates))
    values = []
    for label in strings(content.get('row_context', [])):
        key, sep, value = label.partition('=')
        if sep and normalized(key) == normalized(field):
            values.append(value)
    if values:
        return entity_identity(values)
    matched = [peer for peer in peers if peer.get('header_path')
               and normalized(peer['header_path'][-1]) == normalized(field)]
    values = [peer['value'] for peer in matched
              if peer.get('row') == content.get('row') and peer.get('cell_kind') != 'header']
    if values:
        return entity_identity(values)
    if (any(peer.get('column') == 1 and peer.get('cell_kind') == 'header' for peer in matched)
            and content.get('row_label') and ' > ' not in content['row_label']
            and normalized(content['row_label']) != normalized(field)):
        return entity_identity([content['row_label']])
    return None


def entity_identity(values):
    """Keep complete entity keys, including brackets; empty keys prove nothing."""
    identities = [re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', str(value)).casefold()).strip()
                  if value is not None else '' for value in values]
    return identities[0] if identities and all(identities) and len(set(identities)) == 1 else None
