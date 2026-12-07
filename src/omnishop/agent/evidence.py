"""Resolve vector chunk spans against the current catalog source, without invented text."""

from hashlib import sha256
import re


class EvidenceMismatch(OSError):
    """The indexed evidence no longer matches the catalog snapshot."""


class FieldVersionMismatch(EvidenceMismatch):
    """A continuation belongs to a different source-field revision."""

    def __init__(self, actual_source_sha256):
        super().__init__('Source field changed between page reads')
        self.actual_source_sha256 = actual_source_sha256


def source_fields(product):
    fields = {'title': product.get('title') or '',
              'category_path': ' > '.join(product.get('category_path', []))}
    for name in ('features', 'description'):
        fields.update({f'{name}.{i}': value for i, value in enumerate(product.get(name, []))})
    fields.update({f'attributes.{i}': f"{item['canonical_name']}: {item['value_text']}"
                   for i, item in enumerate(product.get('attributes', [])) if item.get('value_text')})
    return fields


def field_page(product, field, *, start=0, max_chars=6000, expected_source_sha256=None):
    """Explicit, addressable pages; the caller can read every source character."""
    fields = source_fields(product)
    if field not in fields:
        raise ValueError('Unknown source field')
    text = fields[field]
    source_hash = sha256(text.encode('utf-8')).hexdigest()
    if expected_source_sha256 is not None:
        if not isinstance(expected_source_sha256, str) or not re.fullmatch(r'[0-9a-f]{64}', expected_source_sha256):
            raise ValueError('Invalid source field hash')
        if source_hash != expected_source_sha256:
            raise FieldVersionMismatch(source_hash)
    if type(start) is not int or not 0 <= start <= len(text):
        raise ValueError('Invalid source offset')
    if type(max_chars) is not int or not 1 <= max_chars <= 12000:
        raise ValueError('max_chars must be between 1 and 12000')
    end = min(len(text), start + max_chars)
    return {'product_id': product['parent_asin'], 'field': field, 'quote': text[start:end],
            'source_sha256': source_hash, 'source_hash_basis': 'complete UTF-8 source field',
            'source_start': start, 'source_end': end, 'source_length': len(text),
            'truncated': start > 0 or end < len(text),
            'previous_start': max(0, start - max_chars) if start else None,
            'next_start': end if end < len(text) else None}


def chunk_evidence(product, chunk, score, *, context_chars=6000):
    """Expand each matched span to its field, or to an explicit bounded source page."""
    if chunk.get('parent_asin') != product['parent_asin'] or chunk.get('source_domain') != product['source_domain']:
        raise EvidenceMismatch('Indexed chunk belongs to a different product or source domain')
    if not chunk.get('source_spans') or not chunk.get('document_id'):
        raise EvidenceMismatch('Indexed chunk is missing source locations')
    fields = source_fields(product)
    result = []
    for span in chunk['source_spans']:
        field, start, end = span.get('field'), span.get('start'), span.get('end')
        text = fields.get(field)
        if (text is None or type(start) is not int or type(end) is not int
                or not 0 <= start < end <= len(text)
                or text[start:end] not in chunk.get('text', '')):
            raise EvidenceMismatch('Indexed span does not match the current source field')
        # Return full short fields; long fields retain leading/trailing context
        # around the hit rather than a generic first-N-character excerpt.
        left = max(0, min(start - 400, len(text) - context_chars))
        page = field_page(product, field, start=left, max_chars=context_chars)
        page.update(document_id=chunk['document_id'], retrieval_method='dense_chunk_parent_field',
                    score=float(score), matched_start=start, matched_end=end)
        if page['source_end'] < end:
            raise EvidenceMismatch('Matched span exceeds the configured context page')
        result.append(page)
    return result
