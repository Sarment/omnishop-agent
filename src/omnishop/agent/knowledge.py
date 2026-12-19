"""Retrieve versioned, source-backed buying knowledge separately from listings."""

from collections import Counter
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import re

from omnishop.retrieval.bilingual import expand_bilingual_query, has_cjk
from omnishop.retrieval.bm25 import BM25Index, tokenize


GUIDES_RELATIVE_PATH = Path('data/knowledge/buying_guides_v2.json')
_SOURCE_GUIDES = Path(__file__).resolve().parents[3] / GUIDES_RELATIVE_PATH
# Source checkouts keep using their own snapshot. An installed wheel expects
# the external project data at the working directory or an explicit path.
DEFAULT_GUIDES = _SOURCE_GUIDES if _SOURCE_GUIDES.is_file() else GUIDES_RELATIVE_PATH
_QUERY_BOILERPLATE = frozenset("""
a an and are as at be by can could did do does for from had has have how i i'm if in
is it it's may me might my of on or our please should that the them then their
these they this those to use want was were what when where which who why will with
would you your
""".split())
QUERY_METADATA_FIELDS = ('query_anchors', 'query_focus', 'search_aliases')
OPEN_QUERY_WORD_FILTER = 'two_words_or_unique_title'


class KnowledgeUnavailable(OSError):
    pass


def validate_open_query_policy(policy):
    if policy not in (None, OPEN_QUERY_WORD_FILTER):
        raise ValueError('Unknown knowledge open-query policy')
    return policy


def _filter_open_query_matches(matches, signal, active_notes):
    words = {term for term in signal if any(character.isalpha() for character in term)}
    if not words:
        return []
    if len(signal) == 1:
        return matches
    # Count titles across the active snapshot, before applying query-specific scope.
    titles = {note['id']: words.intersection(tokenize(note['title'])) for note in active_notes}
    title_counts = Counter(term for terms in titles.values() for term in terms)
    unique = {term for term, count in title_counts.items() if count == 1}
    retained = []
    for document, score in matches:
        matched = words.intersection(tokenize(document['text']))
        if len(matched) >= 2 or matched & unique & titles[document['parent_note_id']]:
            retained.append((document, score))
    return retained


def query_metadata(row):
    """Normalize optional subject, purpose and alias phrases for matching."""
    groups = []
    for field in QUERY_METADATA_FIELDS:
        if field not in row:
            groups.append(())
            continue
        phrases = row[field]
        if (not isinstance(phrases, list) or not phrases
                or not all(isinstance(phrase, str) and tokenize(phrase) for phrase in phrases)):
            raise ValueError(f"Invalid knowledge {field.replace('_', ' ')}")
        groups.append(tuple(' ' + ' '.join(tokenize(phrase)) + ' ' for phrase in phrases))
    return tuple(groups)


def reviewed_on(row, day, *, include_legacy=False):
    return (row['review_status'] == 'source_checked'
            and row.get('dataset_role') == 'source_checked_development'
            and (include_legacy or row.get('source_capture_report'))
            and date.fromisoformat(row['verified_at']) <= day <= date.fromisoformat(row['review_due']))


def knowledge_inventory(path=DEFAULT_GUIDES, *, today=None):
    """Advertise topics available on the same review date used for retrieval."""
    today = today or date.today()
    try:
        rows = json.loads(path.read_text())
        current = [row for row in rows if reviewed_on(row, today)]
        for row in current:
            query_metadata(row)
            source_evidence(row, path)
        quarantined = [row for row in rows if row.get('dataset_role') == 'source_checked_development'
                       and not row.get('source_capture_report')]
        return {'status': 'development_source_checked', 'topics': sorted({row['topic'] for row in current}),
                'note_count': len(current), 'quarantined_note_count': len(quarantined),
                'quarantined_note_ids': sorted(row['id'] for row in quarantined),
                'independent_review': 'pending'}
    except (OSError, ValueError, KeyError, TypeError):
        return {'status': 'unavailable', 'topics': [], 'note_count': 0}


def source_evidence(row, path):
    try:
        reference = row['source_evidence']
        target = (path.parent / reference['file']).resolve()
        if not target.is_relative_to(path.parent.resolve()):
            raise ValueError('Evidence path leaves the knowledge snapshot')
        raw = target.read_bytes()
        if sha256(raw).hexdigest() != reference['sha256']:
            raise ValueError('Knowledge evidence hash mismatch')
        evidence = json.loads(raw)
        if evidence['source_url'] != row['source_url'] or evidence['publisher'] != row['publisher']:
            raise ValueError('Knowledge source identity mismatch')
        if not evidence['excerpts'] or not evidence['locator']:
            raise ValueError('Missing source excerpt or locator')
        for excerpt in evidence['excerpts']:
            if excerpt['end'] - excerpt['start'] != len(excerpt['quote']) or excerpt['start'] < 0:
                raise ValueError('Invalid excerpt offsets')
        if row.get('source_capture_report'):
            report_path = (path.parent / row['source_capture_report']).resolve()
            if not report_path.is_relative_to(path.parent.resolve()):
                raise ValueError('Capture report path leaves the knowledge snapshot')
            report = json.loads(report_path.read_text())
            records = [record for record in report.get('records', [])
                       if record.get('evidence_file') and
                       (report_path.parent / record['evidence_file']).resolve() == target]
            if (len(records) != 1 or records[0].get('status') != 'captured'
                    or records[0].get('url') != row['source_url']):
                raise ValueError('Capture report does not confirm this source evidence')
        return evidence
    except (KeyError, TypeError, OSError, ValueError) as error:
        raise KnowledgeUnavailable('Knowledge source evidence is missing or inconsistent') from error


def search_buying_knowledge(query, topic=None, limit=3, *, path=DEFAULT_GUIDES, today=None,
                            include_legacy=False, open_query_policy=None,
                            semantic_reranker=None, semantic_min_score=0.0):
    validate_open_query_policy(open_query_policy)
    today = today or date.today()
    try:
        rows = json.loads(path.read_text())
        reviewed_all = [row for row in rows if reviewed_on(row, today, include_legacy=include_legacy)
                        and (topic is None or row['topic'] == topic)]
    except (KeyError, TypeError, OSError, ValueError) as error:
        raise KnowledgeUnavailable('Knowledge snapshot unavailable') from error
    # A model-specific manual must not become evidence for a different or
    # unspecified product just because both queries mention "waterproof".
    try:
        effective_query = expand_bilingual_query(query)
        terms = tokenize(effective_query)
        anchor_query = ' ' + ' '.join(terms) + ' '
        active_notes = reviewed_all
        for row in reviewed_all:
            if not all(isinstance(row[key], str) and row[key].strip() for key in ('id', 'title', 'topic', 'text', 'scope')):
                raise ValueError('Knowledge note is incomplete')
            kind, entities = row['applicability']['kind'], row['applicability']['entities']
            if kind not in {'exact_model', 'manufacturer_guidance', 'general_principle'} or not isinstance(entities, list):
                raise ValueError('Invalid applicability boundary')
            if kind == 'exact_model' and (not entities or not all(isinstance(entity, str) and entity.strip() for entity in entities)):
                raise ValueError('Exact-model knowledge needs explicit entities')
        scoped, documents = [], []
        for row in reviewed_all:
            anchors, focus, aliases = query_metadata(row)
            if any(group and not any(phrase in anchor_query for phrase in group) for group in (anchors, focus)):
                continue
            if row['applicability']['kind'] == 'exact_model' and not any(
                    re.search(r'(?<!\w)' + re.escape(entity) + r'(?!\w)', effective_query, re.I)
                    for entity in row['applicability']['entities']):
                continue
            scoped.append(row)
            matched_aliases = (alias.strip() for alias in aliases if alias in anchor_query)
            documents.append({'id': row['id'], 'parent_note_id': row['id'],
                              'text': '\n'.join([row['title'], row['topic'], row['text'], *matched_aliases])})
        reviewed = scoped
        body_sources, body_owner, owner_by_hash = {}, {}, {}
        for row in reviewed:
            if not row.get('body_documents'):
                continue
            reference = row['body_documents']
            target = (path.parent / reference['file']).resolve()
            if not target.is_relative_to(path.parent.resolve()):
                raise ValueError('Body path leaves knowledge snapshot')
            raw = target.read_bytes()
            if sha256(raw).hexdigest() != reference['sha256']:
                raise ValueError('Knowledge body hash mismatch')
            body = json.loads(raw)
            if body['source']['url'] != row['source_url']:
                raise ValueError('Knowledge body source mismatch')
            body_sources[row['id']] = body['documents']
            body_owner[row['id']] = owner_by_hash.setdefault(reference['sha256'], row['id'])
            if body_owner[row['id']] != row['id']:
                continue  # Index each shared article once, not once per authored note.
            for section in body['documents']:
                documents.append({'id': section['document_id'], 'parent_note_id': row['id'],
                                  'body_section': section, 'text': '\n'.join([row['title'], *section['heading_path'], section['text']])})
    except (KeyError, TypeError, ValueError, OSError) as error:
        raise KnowledgeUnavailable('Knowledge note has an invalid scope or schema') from error
    # An entry is one complete fact plus applicability boundary. Do not separate
    # a standard's capability from the condition limiting its use for a product.
    ranked_query = ' '.join(term for term in terms if term not in _QUERY_BOILERPLATE)
    matches = BM25Index(documents).search(ranked_query, limit=len(documents) or limit)
    signal = set(ranked_query.split())
    if topic is None and open_query_policy == OPEN_QUERY_WORD_FILTER:
        matches = _filter_open_query_matches(matches, signal, active_notes)
    if topic is None and len(signal) > 1:
        # A lone match in a long source section can be a contact detail or
        # other incidental wording. Keep authored notes and stronger section hits.
        matches = [(document, score) for document, score in matches if 'body_section' not in document
                   or len(signal.intersection(tokenize(document['text']))) >= 2]
    by_id = {row["id"]: row for row in reviewed}

    has_ascii_alpha = any(t.isascii() and any(ch.isalpha() for ch in t) for t in terms)
    rerank_query = ' '.join(t for t in terms if t.isascii()) if has_cjk(query) else effective_query
    if semantic_reranker is not None and ranked_query and has_ascii_alpha:
        bm25_note_ids = list(dict.fromkeys(doc['parent_note_id'] for doc, _ in matches))
        if len(bm25_note_ids) < limit:
            fallback_docs = []
            eligible_fallback = {}
            for row in reviewed_all:
                if row['id'] in by_id:
                    continue
                _, focus, aliases = query_metadata(row)
                if focus and not any(phrase in anchor_query for phrase in focus):
                    continue
                if row['applicability']['kind'] == 'exact_model' and not any(
                        re.search(r'(?<!\w)' + re.escape(entity) + r'(?!\w)', effective_query, re.I)
                        for entity in row['applicability']['entities']):
                    continue
                eligible_fallback[row['id']] = row
                alias_hint = ' '.join(a.strip() for a in aliases[:4]) if aliases else ''
                doc_text = f"{row['title']}. {row['text']}" + (f" ({alias_hint})" if alias_hint else "")
                fallback_docs.append((row['id'], doc_text))
            if fallback_docs:
                for note_id, score in semantic_reranker.rerank(rerank_query, fallback_docs, top_k=limit):
                    if score < semantic_min_score:
                        continue
                    row = eligible_fallback[note_id]
                    by_id[note_id] = row
                    matches.append(({'id': note_id, 'parent_note_id': note_id, 'text': f"{row['title']}\n{row['text']}"}, score))

        # Rerank multi-note candidates so the strongest semantic match appears first.
        candidate_note_ids = list(dict.fromkeys(doc['parent_note_id'] for doc, _ in matches))
        if len(candidate_note_ids) > 1:
            note_docs = [(nid, f"{by_id[nid]['title']}. {by_id[nid]['text']}") for nid in candidate_note_ids]
            reranked_order = {nid: idx for idx, (nid, _) in enumerate(semantic_reranker.rerank(rerank_query, note_docs))}
            matches.sort(key=lambda item: reranked_order.get(item[0]['parent_note_id'], len(candidate_note_ids)))

    result, selected, returned_sections = [], set(), {}
    for row, _ in matches:
        note_id = row['parent_note_id']
        if note_id in selected:
            continue
        selected.add(note_id)
        note = by_id[note_id]
        evidence = source_evidence(note, path)
        matched = [document['body_section'] for document, _ in matches
                   if document['parent_note_id'] == body_owner.get(note_id, note_id) and 'body_section' in document]
        headings = list(dict.fromkeys(tuple(section['heading_path']) for section in matched))[:3]
        # Retrieve with short paragraphs but answer with their complete heading
        # section, keeping formulas, tables and limiting clauses together.
        sections = [section for section in body_sources.get(note_id, []) if tuple(section['heading_path']) in headings]
        reference = f"knowledge:{note_id}:v{note['version']}"
        shared, unique = set(), []
        for section in sections:
            key = note['body_documents']['sha256'], section['document_id']
            if key in returned_sections:
                shared.add(returned_sections[key])
            else:
                returned_sections[key] = reference
                unique.append(section)
        source_note = {key: value for key, value in note.items() if key not in QUERY_METADATA_FIELDS}
        result.append(source_note | {'evidence_ref': reference,
                              'capture_lineage_status': 'capture_confirmed' if note.get('source_capture_report') else 'legacy_unconfirmed',
                              'source_excerpts': evidence['excerpts'], 'source_locator': evidence['locator'],
                              'source_response_sha256': evidence['response_sha256'],
                              'storage_scope': evidence['storage_scope'], 'reuse_status': evidence['reuse_status'],
                              'retrieved_sections': unique, 'retrieved_sections_shared_with': sorted(shared),
                              'body_context_policy': 'whole_matching_heading_sections'})
        if len(result) == limit:
            break
    return result
