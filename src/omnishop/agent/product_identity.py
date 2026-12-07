"""Find contradictory claims about the offered item's own identifier."""

from collections import defaultdict
import re

from omnishop.agent.evidence import field_page


TOKEN = r'[a-z0-9]+(?:[-_][a-z0-9]+)*'
IDENTIFIER = re.compile(rf'(?<![\w-]){TOKEN}(?![\w-])', re.I | re.ASCII)
LABEL = r'(?:item\s+)?(?P<kind>part|model)\s+(?:number|no\.?|code)'
LABELED_VALUE = re.compile(
    rf'(?:^|(?<=[.!?;\n]))\s*{LABEL}\s*(?:[:#=]\s*|\s+)(?P<value>{TOKEN})(?=\s*(?:[.!?;](?:\s|$)|$))',
    re.I | re.ASCII,
)
IDENTITY_FIELDS = {'part_number': 'part', 'item_model_number': 'model', 'model_number': 'model'}
QUESTION_LABEL = re.compile(rf'\b{LABEL}\b', re.I | re.ASCII)


def is_code(value):
    if not 2 <= len(value) <= 48 or not value.isascii():
        return False
    if value.isdecimal():
        return len(value) >= 4
    return any(char.isalpha() for char in value) and any(char.isdigit() for char in value)


def formatting_signature(value):
    compact = value.replace('-', '').replace('_', '')
    # Ignore formatting-only differences for contradiction detection. This
    # signature is never used to infer that a required code matches a listing.
    if compact.isdecimal() and len(compact) >= 8:
        return compact.lstrip('0') or '0'
    return compact


def conflicting_claims(product):
    """Collect contradictory offered-item claims, retaining their locations.

    Compatibility lists and unlabeled codes in a title do not assert the identity
    of the offered part. Distinct model and part numbers can coexist legitimately.
    """
    claims = defaultdict(dict)
    for index, attribute in enumerate(product.get('attributes', [])):
        name, value = attribute['canonical_name'], attribute.get('value_text') or ''
        if name in IDENTITY_FIELDS and IDENTIFIER.fullmatch(value.strip()) and is_code(value.strip()):
            start = len(name) + 2 + len(value) - len(value.lstrip())
            claims[IDENTITY_FIELDS[name]].setdefault(value.strip().lower(), (f'attributes.{index}', start))
    for field, text in [('title', product.get('title') or '')] + [
            (f'{name}.{index}', value) for name in ('features', 'description')
            for index, value in enumerate(product.get(name, []))]:
        for match in LABELED_VALUE.finditer(text):
            value = match['value']
            if is_code(value):
                claims[match['kind'].lower()].setdefault(value.lower(), (field, match.start('value')))
    return {label: values for label, values in claims.items()
            if len({formatting_signature(value) for value in values}) > 1}


def identity_conflicts(product, requested, *, include_label_question=False):
    """Return at least two located source values for each relevant contradiction."""
    codes = {match[0].lower() for match in IDENTIFIER.finditer(requested) if is_code(match[0])}
    labels = {match['kind'].lower() for match in QUESTION_LABEL.finditer(requested)} if include_label_question else set()
    if not codes and not labels:
        return []

    pages = []
    for label, values in conflicting_claims(product).items():
        relevant = set(values).intersection(codes)
        if not (relevant or label in labels):
            continue
        first = next((value for value in values if value in relevant), next(iter(values)))
        other = next(value for value in values if formatting_signature(value) != formatting_signature(first))
        for value in (first, other):
            field, offset = values[value]
            page = field_page(product, field, start=max(0, offset - 350), max_chars=1000)
            page.update(identity_field=label + '_number', matched_start=offset, matched_end=offset + len(value))
            if page not in pages:
                pages.append(page)
    return pages
