"""Select addressable listing excerpts for a model-facing product card."""

from collections import Counter
from dataclasses import dataclass
from math import log1p
import re
from unicodedata import normalize

from omnishop.agent.evidence import EvidenceMismatch, field_page, source_fields


_WORD = re.compile(r'\d+(?:\.\d+)?|[^\W\d_]+', re.UNICODE)
_STOP = frozenset('a an and about are as at be can does for from how i in is it like of on or the this to what when which with yes'.split())
_SENTENCE_END = re.compile(r'(?<=[.!?])\s+|\n+')
_QUALIFIER = re.compile(
    r'\b(?:separately|not|never|cannot|without|incompatible|except|excluding|optional|only|but|requires?)\b',
    re.I,
)
_PACKAGE = re.compile(r'\b(?:package contents|included|includes|\d+\s*[x×]\s+)', re.I)
_CLIP_CHARS = 520
_PARENTHETICAL = re.compile(r'\([^()\n]{0,518}\)|\[[^\[\]\n]{0,518}\]')
_SPACE = re.compile(r'[\W_]+')
_LABEL_ALIASES = {'weight': ('weigh', 'weighs', 'weighing', 'how heavy', 'product weight')}
_MAX_ATTRIBUTE_VALUES = 4


def words(text):
    terms = {match.group().casefold() for match in _WORD.finditer(text)} - _STOP
    return {term.removesuffix('s') if len(term) > 3 and term.endswith('s') and not term.endswith('ss')
            else term for term in terms}


def label(text):
    return _SPACE.sub(' ', normalize('NFKC', text).casefold()).strip()


def requested_attributes(product, question, topics):
    groups, aliases = {}, {}
    for index, attr in enumerate(product.get('attributes', ())):
        name = attr['canonical_name']
        if not (attr.get('value_text') or '').strip():
            continue
        groups.setdefault(name, []).append((f'attributes.{index}', attr))
        for source_name in (name, attr.get('original_name') or name, *_LABEL_ALIASES.get(name, ())):
            key = label(source_name)
            if key:
                aliases.setdefault(key, set()).add(name)
    if topics:
        return {topic: groups[next(iter(aliases[label(topic)]))] for topic in topics
                if len(aliases.get(label(topic), ())) == 1}

    # Prefer the complete name where two labels overlap, as in "package
    # weight" and "weight". Ignore an alias that names several fields.
    normalized = label(question)
    matches = [(match.start(), match.end(), key) for key, names in aliases.items() if len(names) == 1
               for match in re.finditer(rf'(?<!\w){re.escape(key)}(?!\w)', normalized)]
    requests = {}
    seen_names = set()
    for start, end, key in sorted(matches, key=lambda match: (match[0], -match[1])):
        if any(left <= start and end <= right and (left, right) != (start, end) for left, right, _ in matches):
            continue
        name = next(iter(aliases[key]))
        if name not in seen_names:
            requests[key] = groups[name]
            seen_names.add(name)
        if len(requests) == 4:
            break
    return requests


@dataclass(frozen=True)
class Passage:
    field: str
    start: int
    end: int
    text: str
    terms: set[str]
    seed_start: int | None

    @property
    def seeded(self):
        return self.seed_start is not None


def passages(fields, hits):
    by_field = {}
    for hit in hits:
        if 'matched_start' in hit:
            by_field.setdefault(hit['field'], []).append((hit['matched_start'], hit['matched_end']))
    for field, text in fields.items():
        # The card already exposes title and category independently.
        if field in {'title', 'category_path'} or not text.strip():
            continue
        seeds = by_field.get(field, ())
        keep_field = field.startswith(('features.', 'attributes.')) or _QUALIFIER.search(text)
        if keep_field and len(text) <= _CLIP_CHARS:
            yield Passage(field, 0, len(text), text, words(text), seeds[0][0] if seeds else None)
            continue
        ranges = []
        start = 0
        parenthetical = [match.span() for match in _PARENTHETICAL.finditer(text)]
        for separator in _SENTENCE_END.finditer(text):
            if any(left < separator.start() < right for left, right in parenthetical):
                continue
            ranges.append((start, separator.start()))
            start = separator.end()
        ranges.append((start, len(text)))
        for index, (start, end) in enumerate(ranges):
            if start == end:
                continue
            seed_start = next((max(start, left) for left, right in seeds if left < end and start < right), None)
            sentence = text[start:end]
            if index + 1 < len(ranges):
                next_start, next_end = ranges[index + 1]
                if next_end - start <= _CLIP_CHARS and _QUALIFIER.search(text[next_start:next_end]):
                    end = next_end
            yield Passage(field, start, end, text[start:end], words(sentence), seed_start)


def excerpt(product, passage, terms):
    start, end = passage.start, passage.end
    if end - start > _CLIP_CHARS:
        # An unpunctuated listing can span several thousand characters. Use
        # the strongest available local term window and mark its scope.
        anchors = [match.start() for match in _WORD.finditer(passage.text) if words(match.group()) & terms]
        seed = 0 if passage.seed_start is None else passage.seed_start - start
        starts = {min(max(0, anchor - 120), end - start - _CLIP_CHARS) for anchor in [*anchors, seed]}
        offset = max(sorted(starts), key=lambda left: (
            len(words(passage.text[left:left + _CLIP_CHARS]) & terms), -abs(left - max(0, seed - 120))))
        start += offset
        end = start + _CLIP_CHARS
    page = field_page(product, passage.field, start=start, max_chars=end - start)
    return {key: page[key] for key in ('field', 'quote', 'source_sha256', 'source_start', 'source_end', 'truncated')} | {
        'scope': 'partial_sentence' if end - start < passage.end - passage.start else 'source_passage',
    }


def select_evidence(product, hits, question, *, required=(), topics=()):
    """Reuse ranked hits, then search this item's fields once for missing topics.

    A topic match is a candidate excerpt. It does not establish support for a claim.
    """
    fields = source_fields(product)
    required = tuple(required)
    candidates = list(passages(fields, hits))
    query_terms = words(question)
    frequencies = Counter(term for candidate in candidates for term in candidate.terms)
    selected = []
    seen = {}

    def add(passage, terms, label=None, *, mandatory=False):
        page = excerpt(product, passage, terms)
        if label is not None and not mandatory and not terms <= words(page['quote']):
            return None
        key = ' '.join(page['quote'].casefold().split())
        item = seen.get(key)
        if item is None:
            item = page
            selected.append(item)
            seen[key] = item
        if label is not None and label not in item.setdefault('topics', []):
            item['topics'].append(label)
        if mandatory:
            item['mandatory'] = True
        return item

    def rank(candidate, terms):
        return (len(candidate.terms & terms), candidate.seeded,
                weight(candidate.terms & query_terms), -len(candidate.text))

    def weight(terms):
        return sum(log1p(len(candidates) / frequencies[term]) for term in sorted(terms))

    for label, original in required:
        field = original['field']
        source = fields[field]
        start = source.find(original['quote'])
        if start < 0:
            raise EvidenceMismatch('Mandatory quote cannot be located in the original field')
        end = start + len(original['quote'])
        nearby = next((item for item in candidates if item.field == field and item.start <= start
                       and item.end >= end), Passage(field, start, end, original['quote'], words(original['quote']), start))
        add(nearby, words(label), label, mandatory=True)

    structured = requested_attributes(product, question, topics)
    distinct_values = {}
    for topic, attributes in structured.items():
        unique = {}
        for field, attr in attributes:
            normalized_value = ' '.join(normalize('NFKC', attr['value_text']).casefold().split())
            unique.setdefault(normalized_value, (field, attr))
        name = attributes[0][1]['canonical_name']
        if len(unique) > 1:
            distinct_values[name] = len(unique)
        for field, attr in list(unique.values())[:_MAX_ATTRIBUTE_VALUES]:
            text = fields[field]
            item = add(Passage(field, 0, len(text), text, words(text), None), words(attr['canonical_name']))
            item['structured_attribute'] = name
            item['original_attribute_label'] = attr.get('original_name') or name
            if len(unique) > 1:
                item['attribute_group'] = name
            if topic not in item.setdefault('topics', []):
                item['topics'].append(topic)

    missing = []
    for topic in dict.fromkeys(topics):
        if topic in structured:
            continue
        terms = words(topic)
        matches = [candidate for candidate in candidates if terms and terms <= candidate.terms]
        if not matches:
            missing.append(topic)
            continue
        if not any(add(item, terms, topic) for item in sorted(matches, key=lambda item: rank(item, terms), reverse=True)):
            missing.append(topic)

    mandatory = {label for label, _ in required}
    for topic in dict.fromkeys([*(label for label, _ in required), *topics]):
        if topic in structured and topic not in mandatory:
            continue
        terms = words(topic)
        matches = [item for item in candidates if terms and terms <= item.terms]
        caveats = [item for item in matches if _QUALIFIER.search(item.text)]
        caveat_fields = set()
        for item in sorted(caveats, key=lambda item: rank(item, terms), reverse=True):
            if item.field not in caveat_fields and add(item, terms, topic, mandatory=topic in mandatory):
                caveat_fields.add(item.field)
            if len(caveat_fields) == 2:
                break
        package = [item for item in matches if _PACKAGE.search(item.text) and not _QUALIFIER.search(item.text)]
        if package:
            add(max(package, key=lambda item: rank(item, terms)), terms, topic, mandatory=topic in mandatory)

    if not topics:
        # Spread the excerpts across distinct query terms. Use a semantic seed
        # when the catalog wording and the query have no lexical overlap.
        known = words(' '.join(item['quote'] for item in selected))
        structured_fields = {item['field'] for item in selected if 'structured_attribute' in item}
        remaining = [item for item in candidates if item.terms & query_terms and item.field not in structured_fields]
        for _ in range(3):
            if not remaining:
                break
            best = max(remaining, key=lambda item: (weight(item.terms & (query_terms - known)),
                       weight(item.terms & query_terms), item.seeded))
            add(best, query_terms)
            known |= best.terms
            remaining.remove(best)
        features = [item for item in remaining if item.field.startswith('features.')]
        if features:
            add(max(features, key=lambda item: weight(item.terms & query_terms)), query_terms)
        elif not selected:
            semantic = next((item for item in candidates if item.seeded), None)
            if semantic:
                add(semantic, query_terms)
            elif fields['title'] and any(item['field'] == 'title' for item in hits):
                title = fields['title']
                add(Passage('title', 0, len(title), title, words(title), 0), query_terms)

    selection = {'mode': 'focused_source_excerpts', 'topics_without_excerpt': missing}
    if distinct_values:
        selection['distinct_structured_values'] = distinct_values
    return selected, selection


def focused_card(product, card, question, *, topics=(), mandatory_topics=()):
    raw = card['evidence']
    count = len(mandatory_topics)
    evidence, selection = select_evidence(product, raw[count:], question, topics=topics,
                                          required=zip(mandatory_topics, raw[:count], strict=True))
    return card | {'evidence': evidence, 'evidence_selection': selection}
