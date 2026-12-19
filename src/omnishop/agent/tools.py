"""Catalog and order adapters for the local development agent."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from functools import lru_cache
import inspect
import json
import math
import os
from pathlib import Path
import re
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from omnishop.pricing import catalog_price_minor
from omnishop.agent.evidence import chunk_evidence, field_page
from omnishop.agent.evidence_selection import focused_card
from omnishop.agent.product_identity import identity_conflicts
from omnishop.retrieval.bilingual import expand_bilingual_query, has_cjk
from omnishop.retrieval.bm25 import TOKEN_RE, iter_jsonl, tokenize
from omnishop.retrieval.hybrid import reciprocal_rank_fusion
from omnishop.retrieval.source_catalog import search_source_catalog
from omnishop.retrieval.exact_terms import search_exact_terms
from omnishop.retrieval.qwen_query import EmbeddingQuotaExceeded, EmbeddingUnavailable


@dataclass(frozen=True)
class AccessContext:
    user_id: str | None
    reference_at: datetime
    timezone: ZoneInfo
    allow_order_reads: bool = False
    allow_follow_reads: bool = False

    def require_order_reads(self):
        if not isinstance(self.user_id, str) or not self.user_id.strip() or self.allow_order_reads is not True:
            raise PermissionError('Sign in and explicitly grant access to your orders.')

    def require_follow_reads(self):
        if not isinstance(self.user_id, str) or not self.user_id.strip() or self.allow_follow_reads is not True:
            raise PermissionError('Sign in and explicitly grant access to your followed stores.')

    def __post_init__(self):
        if self.reference_at.utcoffset() is None:
            raise ValueError("reference_at must be timezone aware")


def evidence_fields(product):
    if product.get("title"):
        yield "title", product["title"]
    for field in ("features", "description"):
        yield from ((f"{field}.{i}", text) for i, text in enumerate(product.get(field, [])))
    for i, attribute in enumerate(product.get("attributes", [])):
        if attribute.get("value_text"):
            yield f"attributes.{i}", f"{attribute['canonical_name']}: {attribute['value_text']}"


def quote(product_id, field, text, anchor=""):
    position = text.lower().find(anchor.lower()) if anchor else 0
    start = max(0, position - 400) if len(text) > 1000 else 0
    return {"product_id": product_id, "field": field, "quote": text[start:start + 1000],
            "truncated": len(text) > 1000}


def excerpts(text):
    return re.split(r"(?<=[.!?])\s+", text)


def product_id(reference):
    if re.fullmatch(r"[A-Z0-9]{10}", reference, re.I):
        return reference.upper()
    parsed = urlsplit(reference)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in {"amazon.com", "www.amazon.com"}:
        raise ValueError("Unsupported product reference")
    path = re.search(r"/(?:dp|gp/product)/([a-z0-9]{10})(?=/|$)", parsed.path, re.I)
    if not path:
        raise ValueError("Missing product ID")
    return path[1].upper()


@lru_cache(maxsize=256)
def _phrase_pattern(phrase):
    pattern = r"(?<!\w)" + r"\s+".join(re.escape(part) for part in phrase.split()) + r"(?!\w)"
    return re.compile(pattern, re.I)


def phrase_in(phrase, text):
    return _phrase_pattern(phrase).search(text) is not None


def condition_mentions(fields, requested):
    """Keep the full sentence for checks before formatting bounded evidence quotes."""
    search = _phrase_pattern(requested).search
    # Sentence separators are whitespace. A phrase that matches within a
    # sentence must also match the containing field, with the same boundaries.
    return [(field, sentence) for field, text in fields if search(text)
            for sentence in excerpts(text) if search(sentence)]


def condition_ambiguous(mentions):
    # This is a conservative listing-level gate, not a semantic negation model.
    return any(re.search(r"\b(?:not|without|incompatible|except|excluding|doesn['’]t|optional|separately|choose|select|available)\b",
                         sentence, re.I) for _, sentence in mentions)


_OFFER_SUBJECT_END = re.compile(r'[,;|]|\s+[-–—]\s+|\s+(?:compatible with|designed for|fits?|with|for)\b', re.I)
_PACKAGE_CONTENTS = re.compile(r'^(?:package|box)(?:\s+contents?)?\s*(?:[:：]|includes?\b|contains?\b)\s*'
                               r'|^in the box\s*[:：]\s*', re.I)
_PACKAGE_ITEMS = re.compile(r'[,;|]|\s+and\s+', re.I)


def _offer_subject(text):
    return _OFFER_SUBJECT_END.split(text, maxsplit=1)[0].rstrip(' .:').strip()


def offered_item_evidence(product, phrases):
    """Find a literal item name in the title subject or explicit package contents."""
    fields = list(evidence_fields(product))
    if not phrases or not fields:
        return None

    def candidate(text):
        head = _offer_subject(text)
        return next((phrase for phrase in phrases
                     if any(match.end() == len(head) for match in _phrase_pattern(phrase).finditer(head))), None)

    def confirmed(phrase):
        role = _phrase_pattern(phrase).pattern
        exclusion = re.compile(r"\b(?:does not include|doesn['’]t include|not including|(?:ships?|sold|comes?) without)\s+"
                               rf"(?:(?:a|an|the)\s+)?{role}|{role}\s+(?:(?:is|are)\s+)?"
                               rf"(?:not included|sold separately|optional)\b|\bno\s+{role}\s+included\b", re.I)
        return not any(exclusion.search(value) for _, value in fields)

    asin = product['parent_asin']
    title = _offer_subject(product.get('title') or '')
    if ((phrase := candidate(title)) and not condition_ambiguous([('title', title)]) and confirmed(phrase)):
        return phrase, quote(asin, 'title', title, phrase)
    for field, text in fields:
        if not field.startswith(('features.', 'description.')):
            continue
        for statement in excerpts(text):
            package = _PACKAGE_CONTENTS.match(statement.strip())
            if package is None or condition_ambiguous([(field, statement)]):
                continue
            for part in _PACKAGE_ITEMS.split(statement.strip()[package.end():]):
                if (phrase := candidate(part)) and confirmed(phrase):
                    return phrase, quote(asin, field, statement, phrase)
    return None


_DEVICE_FEATURE = re.compile(
    r"\b(?:tablet|phone|laptop|device) itself\s+(?:does(?:\s+not|n['’]t)|has no|lacks)\s+"
    r"(?:have\s+|support\s+)?(?:[\w/-]+\s+){1,8}(?:features?|capabilit\w*)\b", re.I,
)
_FIT_LANGUAGE = re.compile(r"\b(?:compatib\w*|incompatib\w*|fits?|designed for)\b|compatible_devices:", re.I)
_MODEL_SIZE_UNIT = r"""(?:(?:\s*[-–]\s*|\s*)inch(?:es)?\b|\s*(?:"|”|″|''))"""
_MODEL_QUALIFIERS = rf'(?:\s+\d{{1,2}}(?:\.\d+)?{_MODEL_SIZE_UNIT})?(?:\s+20\d{{2}}\b)?'
_MODEL_END = r'(?:[,;:()/]|\.(?!\d)|$|\bonly\b)'
_OTHER_MODELS_ONLY = re.compile(
    r"[,;]\s*(?:but\s+)?(?:will\s+)?not\s+(?:fit|work for|work with)\s+(?:any\s+)?other\s+"
    r"(?:(?:tablet|phone|device|model)s?\s*){1,2}[.!?]?\s*$", re.I,
)
_NAMED_OTHER_MODEL = re.compile(
    r'[,;]\s*(?:but\s+)?(?:will\s+)?not\s+(?:fit|work for|work with)\s+(?P<model>[^,;.!?]+?)'
    r'\s+or any other (?:devices?|models?|tablets?|phones?)[.!?]?\s*$', re.I,
)


def _model_name_expression(requested):
    model = r"(?<!\w)" + r"\s+".join(re.escape(part) for part in requested.split())
    return model + _MODEL_QUALIFIERS + r"(?:\s+(?:model|release)\b)?"


def _named_model_is_distinct(requested, other):
    family, _, model = ' '.join(requested.casefold().split()).rpartition(' ')
    if not family or not re.fullmatch(r'[a-z]{1,4}\d{1,3}', model):
        return False
    alternate = re.fullmatch(rf'{re.escape(family)}\s+([a-z]{{1,4}}\d{{1,3}})(?:\s+(?:tablet|phone|device))?',
                             ' '.join(other.casefold().split()))
    return bool(alternate and alternate[1] != model)


def compatibility_evidence(product, requested, fields):
    model = _model_name_expression(requested) + rf"(?=\s*{_MODEL_END})"
    compatible = None
    for field, sentence in condition_mentions(fields, requested):
        candidate = sentence
        named = _NAMED_OTHER_MODEL.search(sentence)
        other = _OTHER_MODELS_ONLY.search(sentence)
        if other is None and named and _named_model_is_distinct(requested, named['model']):
            other = named
        if other:
            positive = sentence[:other.start()]
            if _FIT_LANGUAGE.search(positive) and re.search(model, positive, re.I):
                candidate = positive
        # A device's own missing capability does not negate a case's fit.
        # Keep the exception limited to a described device feature, with no fit or variant statement.
        device_feature = _DEVICE_FEATURE.search(candidate)
        feature_only = (device_feature and not _FIT_LANGUAGE.search(candidate)
                        and not condition_ambiguous([(field, candidate[:device_feature.start()])])
                        and not re.search(r'\b(?:exclud\w*|except|select|choose|variant|optional|separately)\b', candidate, re.I))
        if not feature_only and condition_ambiguous([(field, candidate)]):
            return None
        if re.search(model, candidate, re.I) and _FIT_LANGUAGE.search(candidate):
            compatible = quote(product['parent_asin'], field, sentence, requested)
    return compatible


_ADDITIVE_NOT_ONLY = re.compile(r'\bnot\s+only\b(?=.*\bbut\s+also\b)', re.I)


def _required_phrase_ambiguous(field, sentence, requested):
    return condition_ambiguous([(field, _ADDITIVE_NOT_ONLY.sub('', sentence))])


def constraint_evidence(product, compatible_with, required_phrases, *, _identity_checked=False):
    if not compatible_with and not required_phrases:
        return []
    if not _identity_checked and any(identity_conflicts(product, phrase) for phrase in required_phrases):
        return None
    fields = list(evidence_fields(product))
    evidence = []
    if compatible_with:
        compatible = compatibility_evidence(product, compatible_with, fields)
        if not compatible:
            return None
        evidence.append(compatible)
    for phrase in required_phrases:
        mentions = condition_mentions(fields, phrase)
        if not mentions or any(_required_phrase_ambiguous(field, sentence, phrase) for field, sentence in mentions):
            return None
        field, sentence = mentions[0]
        evidence.append(quote(product['parent_asin'], field, sentence, phrase))
    return evidence


def validate_budget(budget_minor, budget_inclusive):
    if budget_minor is not None and (type(budget_minor) is not int or budget_minor < 0):
        raise ValueError('budget_minor must be a nonnegative integer number of USD cents')
    if type(budget_inclusive) is not bool:
        raise ValueError('budget_inclusive must be a boolean')


def exact_category_suffix(path, suffix):
    """Match the ordered catalog labels ending at the leaf."""
    if not suffix:
        return True
    return len(path) >= len(suffix) and all(
        left.casefold() == right.casefold() for left, right in zip(path[-len(suffix):], suffix, strict=True))


def catalog_constraint_evidence(row, domain, exclusions, *, category=None, category_path=None, compatible_with=None,
                                required_phrases=(), offered_item_phrases=(),
                                budget_minor=None, budget_inclusive=False):
    """Return evidence for an eligible product, or None if a hard filter fails."""
    validate_budget(budget_minor, budget_inclusive)
    eligibility = row.get('eligibility')
    if not isinstance(eligibility, dict) or eligibility.get('retrieval_qa') is not True:
        return None
    minor = catalog_price_minor(row.get('price'))
    if row.get('price') is not None and minor is None:
        return None
    if (row["source_domain"] != domain or row.get("catalog_scope", "primary_catalog") != "primary_catalog"
            or exclusions.get(row["parent_asin"]) == domain):
        return None
    if category and not any(phrase_in(category, label) for label in row["category_path"]):
        return None
    if category_path and not exact_category_suffix(row["category_path"], category_path):
        return None
    if budget_minor is not None:
        if eligibility.get('budget_recommendation') is not True:
            return None
        if minor is None or row.get("currency") != "USD":
            return None
        if minor > budget_minor or (minor == budget_minor and not budget_inclusive):
            return None
    evidence = constraint_evidence(row, compatible_with, required_phrases)
    if evidence is None:
        return None
    if offered_item_phrases:
        offer = offered_item_evidence(row, offered_item_phrases)
        if offer is None:
            return None
        evidence.append(offer[1])
    return evidence


def verify_product_requirements(product, *, compatible_with=None, required_phrases=(), offered_item_phrases=(),
                                budget_minor=None, budget_inclusive=False):
    """Return independently supported checks for one observed catalog listing."""
    checks, evidence = [], []
    validate_budget(budget_minor, budget_inclusive)
    asin = product["parent_asin"]
    if budget_minor is not None:
        amount = catalog_price_minor(product.get('price'))
        status = "unverified"
        if amount is not None and product.get("currency") == "USD":
            fits = amount <= budget_minor if budget_inclusive else amount < budget_minor
            status = "supported" if fits else "mismatch"
        checks.append({"condition": "budget_minor", "requested": budget_minor, "status": status,
                       "evidence_refs": [f"silver:{asin}:price"] if status != "unverified" else []})
    conditions = []
    if compatible_with:
        conditions.append(("compatible_with", compatible_with))
    conditions.extend(("required_phrase", phrase) for phrase in required_phrases)
    fields = list(evidence_fields(product))
    for kind, requested in conditions:
        conflict = identity_conflicts(product, requested) if kind == 'required_phrase' else []
        if conflict:
            evidence.extend(item for item in conflict if item not in evidence)
            checks.append({'condition': kind, 'requested': requested, 'status': 'unverified',
                           'reason': 'conflicting_listing_identifiers',
                           'evidence_refs': list(dict.fromkeys(f"silver:{asin}:{item['field']}" for item in conflict)),
                           'scope': 'listing contains conflicting identifiers for the offered item'})
            continue
        matches = [quote(asin, field, sentence, requested)
                   for field, sentence in condition_mentions(fields, requested)]
        # Negation and optionality are evidence to read, not a generic classifier.
        # Missing positive evidence never proves incompatibility or absence.
        support = constraint_evidence(product, requested if kind == "compatible_with" else None,
                                      [requested] if kind == "required_phrase" else [], _identity_checked=True)
        selected = support or matches[:3]
        evidence.extend(selected)
        checks.append({"condition": kind, "requested": requested,
                       "status": "supported" if support else "unverified",
                       "evidence_refs": [f"silver:{asin}:{item['field']}" for item in selected],
                       "scope": "listing-level text; selected variant is not independently established"})
    if offered_item_phrases:
        offer = offered_item_evidence(product, offered_item_phrases)
        refs = []
        if offer:
            matched, item = offer
            evidence.append(item)
            refs = [f"silver:{asin}:{item['field']}"]
        checks.append({'condition': 'offered_item', 'requested': list(offered_item_phrases),
                       'status': 'supported' if offer else 'unverified',
                       **({'matched_phrase': matched} if offer else {}), 'evidence_refs': refs,
                       'scope': 'listed item or explicit package contents'})
    if not checks:
        raise ValueError("At least one requirement is needed")
    statuses = {check["status"] for check in checks}
    status = "mismatch" if "mismatch" in statuses else ("unverified" if "unverified" in statuses else "supported")
    return product_card(product, evidence) | {"verification": {"status": status, "checks": checks}}


def _supports_allowed_ids(index):
    fn = getattr(index, 'search_product_ids', None)
    if not callable(fn):
        return False
    params = inspect.signature(fn).parameters
    return 'allowed_product_ids' in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


class Catalog:
    def __init__(self, paths, exclusions, *, vector_index=None, query_encoder=None,
                 bm25_index=None, bm25_weight=1.0, rrf_rank_constant=60, asin_index=None,
                 metadata_index=None):
        if not math.isfinite(bm25_weight) or bm25_weight <= 0:
            raise ValueError("BM25 weight must be positive and finite")
        if not math.isfinite(rrf_rank_constant) or rrf_rank_constant < 0:
            raise ValueError("RRF rank constant must be nonnegative and finite")
        self.bm25_weight = bm25_weight
        self.rrf_rank_constant = rrf_rank_constant
        self.paths = {path.stem.removeprefix("products_"): path for path in paths}
        self.exclusions = exclusions
        self.vector_index = vector_index
        self.query_encoder = query_encoder
        self.bm25_index = bm25_index
        self.asin_index = asin_index
        self.metadata_index = metadata_index
        self.search_observer = None

    def get_products(self, product_ids, domains=()):
        pending = set(product_ids)
        found = {}
        if not pending:
            return found
        paths = {domain: self.paths[domain] for domain in domains if domain in self.paths} if domains else self.paths
        if self.asin_index is not None:
            return self.asin_index.get(pending, paths)
        for path in paths.values():
            for row in iter_jsonl(path):
                asin = row["parent_asin"]
                if asin in pending:
                    found[asin] = row
                    pending.remove(asin)
                    if not pending:
                        return found
        return found

    def _rank_indexed_pool(self, domain, query, lexical_query, candidate_limit, *, exact_terms=(),
                           allowed_ids=None, query_vector=None, encode_dense=True, retrieval_details=None):
        dense_unavailable = False
        if self.bm25_index is None:
            source = (self.get_products(allowed_ids, (domain,)).values()
                      if allowed_ids is not None else iter_jsonl(self.paths[domain]))
            lexical = [item["product_id"] for item in search_source_catalog(
                source, domain, self.exclusions, lexical_query, candidate_limit,
            )]
        else:
            kwargs = {'domain': domain, 'limit': candidate_limit}
            if allowed_ids is not None and _supports_allowed_ids(self.bm25_index):
                kwargs['allowed_product_ids'] = allowed_ids
            lexical = self.bm25_index.search_product_ids(lexical_query, **kwargs)
        dense = []
        exact = search_exact_terms(iter_jsonl(self.paths[domain]), exact_terms, candidate_limit) if exact_terms else []
        if self.vector_index is not None and self.query_encoder is not None:
            if query_vector is None and encode_dense:
                query_vector = self._encode_or_degrade(query, retrieval_details)
            dense_unavailable = query_vector is None
            if not dense_unavailable:
                vkwargs = {'limit': candidate_limit, 'source_domain': domain}
                if allowed_ids is not None and _supports_allowed_ids(self.vector_index):
                    vkwargs['allowed_product_ids'] = allowed_ids
                dense = self.vector_index.search_product_ids(query_vector, **vkwargs)
            channels = [lexical, dense]
            weights = [self.bm25_weight, 1.0]
            if exact_terms:
                channels.append([item["product_id"] for item in exact])
                weights.append(1.0)
            ranking = [asin for asin, _ in reciprocal_rank_fusion(
                *channels, weights=weights, rank_constant=self.rrf_rank_constant,
            )]
        else:
            ranking = lexical
        return ranking, lexical, dense, exact, query_vector, dense_unavailable

    def _build_card(self, row, evidence, query, lexical_query, *, compatible_with, required_phrases,
                    offered_item_phrases, evidence_topics, query_vector, dense_unavailable):
        retrieved = self.get_product_evidence(row, query, limit=2, query_vector=query_vector,
                                              use_dense=not dense_unavailable)
        combined = list(evidence)
        combined.extend(item for item in retrieved if item not in combined)
        card = product_card(row, combined)
        if evidence_topics is not None:
            labels = ([compatible_with] if compatible_with else []) + list(required_phrases)
            if offered_item_phrases:
                labels.append('offered item')
            card = focused_card(row, card, f'{query} {lexical_query}', topics=evidence_topics, mandatory_topics=labels)
        return card

    def search_catalog(self, query, domain, *, lexical_query=None, category=None, category_path=None, compatible_with=None,
                       required_phrases=(), offered_item_phrases=(), exact_terms=(), budget_minor=None,
                       budget_inclusive=False, limit=3,
                       evidence_topics=None, retrieval_details=None):
        validate_budget(budget_minor, budget_inclusive)
        if domain not in self.paths:
            raise ValueError("Unknown catalog source domain")
        if limit < 1:
            raise ValueError("limit must be positive")
        lexical_query = query if lexical_query is None else lexical_query
        candidates = {}
        ranking = None
        query_vector = None
        dense_unavailable = False
        candidate_limit = max(limit * 20, 50)
        lexical, dense, exact, fallback = [], [], [], []
        allowed_ids = None
        if self.metadata_index is not None and (category or category_path or budget_minor is not None):
            allowed_ids = self.metadata_index.allowed_product_ids(
                domain, self.exclusions, category=category, category_path=category_path,
                budget_minor=budget_minor, budget_inclusive=budget_inclusive,
            )
            if not allowed_ids:
                if retrieval_details is not None:
                    retrieval_details['no_eligible_product_in_domain'] = True
                if self.search_observer is not None:
                    self.search_observer({
                        'domain': domain, 'query': query, 'lexical_query': lexical_query,
                        'candidate_limit': candidate_limit, 'lexical': [], 'dense': [], 'exact': [],
                        'ranked': [], 'eligible_ranked': [], 'fallback': [], 'returned': [],
                        'dense_unavailable': False,
                    })
                return []
        if self.bm25_index is not None or self.vector_index is not None:
            ranking, lexical, dense, exact, query_vector, dense_unavailable = self._rank_indexed_pool(
                domain, query, lexical_query, candidate_limit, exact_terms=exact_terms,
                allowed_ids=allowed_ids, encode_dense=True, retrieval_details=retrieval_details,
            )
            source_rows = self.get_products(ranking, (domain,)).values()
        else:
            exact = search_exact_terms(iter_jsonl(self.paths[domain]), exact_terms, candidate_limit) if exact_terms else []
            source_rows = (self.get_products(allowed_ids, (domain,)).values()
                           if allowed_ids is not None else iter_jsonl(self.paths[domain]))
        for row in source_rows:
            evidence = catalog_constraint_evidence(
                row, domain, self.exclusions, category=category, category_path=category_path, compatible_with=compatible_with,
                required_phrases=required_phrases, offered_item_phrases=offered_item_phrases,
                budget_minor=budget_minor, budget_inclusive=budget_inclusive,
            )
            if evidence is not None:
                candidates[row["parent_asin"]] = (row, evidence)
        if ranking is None:
            if not candidates and retrieval_details is not None:
                retrieval_details['no_eligible_product_in_domain'] = True
            ranking = [item["product_id"] for item in search_source_catalog(
                (row for row, _ in candidates.values()), domain, self.exclusions, lexical_query, limit,
            )]
        result = []
        for asin in ranking:
            if asin not in candidates:
                continue
            row, evidence = candidates[asin]
            result.append(self._build_card(
                row, evidence, query, lexical_query, compatible_with=compatible_with,
                required_phrases=required_phrases, offered_item_phrases=offered_item_phrases,
                evidence_topics=evidence_topics, query_vector=query_vector, dense_unavailable=dense_unavailable,
            ))
            if len(result) == limit:
                break
        # Bounded index widening when an explicit constraint is rarer than the initial top-k pool.
        if (len(result) < limit and (self.bm25_index is not None or self.vector_index is not None)
                and (category or category_path or compatible_with or required_phrases
                     or offered_item_phrases or budget_minor is not None)):
            widened_limit = min(500, max(candidate_limit * 5, 250))
            widened_ranking, _, _, _, _, _ = self._rank_indexed_pool(
                domain, query, lexical_query, widened_limit, exact_terms=exact_terms,
                allowed_ids=allowed_ids, query_vector=query_vector, encode_dense=False,
            )
            seen_ranked = set(ranking)
            extra_ids = [asin for asin in widened_ranking if asin not in seen_ranked]
            if extra_ids:
                extra_rows = self.get_products(extra_ids, (domain,))
                seen_result = {item["product_id"] for item in result}
                for asin in extra_ids:
                    row = extra_rows.get(asin)
                    if row is None or asin in seen_result:
                        continue
                    evidence = catalog_constraint_evidence(
                        row, domain, self.exclusions, category=category, category_path=category_path,
                        compatible_with=compatible_with, required_phrases=required_phrases,
                        offered_item_phrases=offered_item_phrases,
                        budget_minor=budget_minor, budget_inclusive=budget_inclusive,
                    )
                    if evidence is None:
                        continue
                    candidates[asin] = (row, evidence)
                    card = self._build_card(
                        row, evidence, query, lexical_query, compatible_with=compatible_with,
                        required_phrases=required_phrases, offered_item_phrases=offered_item_phrases,
                        evidence_topics=evidence_topics, query_vector=query_vector,
                        dense_unavailable=dense_unavailable,
                    )
                    result.append(card)
                    fallback.append(asin)
                    seen_result.add(asin)
                    if len(result) == limit:
                        break
        if self.search_observer is not None:
            self.search_observer({
                'domain': domain, 'query': query, 'lexical_query': lexical_query, 'candidate_limit': candidate_limit,
                'lexical': lexical, 'dense': dense, 'exact': [item['product_id'] for item in exact],
                'ranked': ranking, 'eligible_ranked': [asin for asin in ranking if asin in candidates],
                'fallback': fallback, 'returned': [item['product_id'] for item in result],
                'dense_unavailable': dense_unavailable,
            })
        return result

    def _encode_or_degrade(self, query, details):
        try:
            return self.query_encoder.encode(query)
        except EmbeddingQuotaExceeded:
            raise
        except (EmbeddingUnavailable, ConnectionError, TimeoutError):
            if details is not None:
                details['retrieval'] = {'mode': 'lexical_only', 'reason': 'query_encoder_unavailable'}
            return None

    def get_product_evidence(self, product, question, limit=3, *, query_vector=None,
                             use_dense=True, retrieval_details=None):
        effective_question = expand_bilingual_query(question)
        vector = None
        if (use_dense and self.vector_index is not None and self.query_encoder is not None
                and hasattr(self.vector_index, 'search_product_chunks')):
            vector = self._encode_or_degrade(effective_question, retrieval_details) if query_vector is None else query_vector
        if vector is not None:
            hits = self.vector_index.search_product_chunks(
                vector, product['parent_asin'], limit=limit, source_domain=product['source_domain'])
            if hits:
                evidence, seen = [], set()
                for chunk, score in hits:
                    for item in chunk_evidence(product, chunk, score):
                        key = (item['field'], item['source_start'], item['source_end'])
                        if key not in seen:
                            evidence.append(item)
                            seen.add(key)
                return evidence
            # Unindexed products retain a clearly identified lexical fallback.
        terms = set(tokenize(effective_question)) - {"what", "which", "does", "this", "the", "is", "a", "it", "of"}
        ranked = []
        for field, text in evidence_fields(product):
            cursor = 0
            for sentence in excerpts(text):
                sentence_start = text.find(sentence, cursor)
                cursor = sentence_start + len(sentence)
                anchors = {}
                for match in re.finditer(TOKEN_RE.pattern, sentence, re.I):
                    term = match.group().lower()
                    if term in terms:
                        anchors.setdefault(term, (sentence_start + match.start(), sentence_start + match.end()))
                # One candidate per distinct query term, rather than per occurrence,
                # bounds repeated-word work and keeps late hits in long sentences.
                for matched_start, matched_end in anchors.values():
                    start = max(0, min(matched_start - 400, len(text) - 6000))
                    page = field_page(product, field, start=start)
                    page['retrieval_method'] = 'lexical_parent_field_fallback'
                    page.update(matched_start=matched_start, matched_end=matched_end)
                    matches = terms.intersection(tokenize(page['quote']))
                    ranked.append((len(matches), page))
        ranked.sort(key=lambda row: -row[0])
        result, seen = [], set()
        for _, item in ranked:
            key = (item['field'], item['source_start'], item['source_end'])
            if key not in seen:
                result.append(item)
                seen.add(key)
            if len(result) == limit:
                break
        if not result and has_cjk(question):
            def _field_priority(pair):
                fld = pair[0]
                if fld.startswith('features.'):
                    return 0
                if fld.startswith('description.'):
                    return 1
                if fld.startswith('attributes.'):
                    return 2
                return 3

            for field, _ in sorted(evidence_fields(product), key=_field_priority):
                page = field_page(product, field, start=0)
                page['retrieval_method'] = 'bilingual_feature_fallback'
                key = (page['field'], page['source_start'], page['source_end'])
                if key not in seen:
                    result.append(page)
                    seen.add(key)
                if len(result) >= limit:
                    break
        return result


def product_card(product, evidence):
    price = product.get('price')
    usable_price = catalog_price_minor(price) is not None
    price_status = 'observed_numeric' if usable_price else 'missing' if price is None else 'invalid'
    price_field = 'price' if usable_price else f'price_status:{price_status}'
    rating, count = product.get('average_rating'), product.get('rating_number')
    valid_rating = type(rating) in (int, float) and 0 <= rating <= 5 and math.isfinite(rating)
    valid_count = type(count) is int and count >= 0
    card = {"product_id": product["parent_asin"], "title": product.get("title"), "price": price if usable_price else None,
            'price_status': price_status,
            'price_evidence_ref': f"silver:{product['parent_asin']}:{price_field}",
            "currency": product.get("currency"), "price_basis": "catalog_snapshot",
            'rating_summary': {'average_rating': rating if valid_rating else None,
                               'rating_number': count if valid_count else None,
                               'basis': 'catalog_snapshot_rating_count_not_sales',
                               'evidence_refs': ([f"silver:{product['parent_asin']}:average_rating"] if valid_rating else [])
                                                + ([f"silver:{product['parent_asin']}:rating_number"] if valid_count else [])},
            "category_path": product["category_path"], "evidence": evidence}
    return card


ORDER_PERIODS = frozenset({"previous_calendar_year", "previous_calendar_month"})
ORDER_MONTH_PARTS = {"early": 1, "mid": 11, "late": 21}
ORDER_SEARCH_DATE_BASES = frozenset({'ordered_at', 'delivered_at'})


def valid_named_order_month(period):
    return (isinstance(period, dict) and 'month' in period and period.keys() <= {'month', 'part'}
            and type(period['month']) is int and 1 <= period['month'] <= 12
            and ('part' not in period or isinstance(period['part'], str) and period['part'] in ORDER_MONTH_PARTS))


class OrderDataUnavailable(Exception):
    """Order data cannot support a reliable requested calculation."""


def order_report_context(context, *, start=None, end=None):
    local = context.reference_at.astimezone(context.timezone)
    return {'timezone': str(context.timezone), 'snapshot_local': local.isoformat(),
            'snapshot_month': local.strftime('%Y-%m'),
            'requested_start': start, 'requested_end_exclusive': end,
            'requested_end_after_snapshot': date.fromisoformat(end) > local.date() if end else None,
            'scope_notice': 'History is observed only through snapshot_local; its calendar month is month-to-date, not a full-month forecast.'}


def order_timestamp(value):
    """Parse source events without borrowing the execution machine's timezone."""
    try:
        timestamp = datetime.fromisoformat(value)
    except (TypeError, ValueError) as error:
        raise OrderDataUnavailable('Invalid order event timestamp') from error
    if timestamp.utcoffset() is None:
        raise OrderDataUnavailable('Order event timestamp must include a timezone')
    return timestamp


def local_order_dates(order, context):
    result = dict(order)
    result['ordered_local_date'] = order_timestamp(order['ordered_at']).astimezone(context.timezone).date().isoformat()
    delivered = order.get('delivered_at')
    result['delivered_local_date'] = (order_timestamp(delivered).astimezone(context.timezone).date().isoformat()
                                      if delivered and order_timestamp(delivered) <= context.reference_at else None)
    return result


def observed_refund(line, context):
    amount = line.get('refund_amount_minor', line.get('refund_minor', 0))
    when = line.get('refunded_at')
    if not when and amount:
        raise OrderDataUnavailable('Refund timestamp required to evaluate the snapshot')
    if when and order_timestamp(when) > context.reference_at:
        return 0, None
    return amount, when


def extrema_order_evidence(order, context, *, show_payments, show_refunds):
    localized = local_order_dates(order, context)
    result = {key: localized.get(key) for key in ('order_id', 'status', 'ordered_at', 'ordered_local_date',
                                                   'delivered_local_date', 'currency')}
    result['delivered_at'] = order.get('delivered_at') if result['delivered_local_date'] else None
    if result['status'] == 'delivered' and order.get('delivered_at') and result['delivered_at'] is None:
        result['status'] = None  # Earlier fulfillment state is unknown at this snapshot.
    lines = []
    for line in order.get('lines', []):
        evidence = {key: line[key] for key in ('line_no', 'product_id', 'source_domain', 'quantity') if key in line}
        if show_payments:
            evidence['paid_amount_minor'] = line['paid_amount_minor']
        if show_refunds:
            evidence['refund_amount_minor'], evidence['refunded_at'] = observed_refund(line, context)
        lines.append(evidence)
    return result | {'lines': lines}


def resolve_order_period(context: AccessContext, period: str | dict) -> dict[str, str]:
    """Resolve local date bounds against the order-data snapshot."""
    local_day = context.reference_at.astimezone(context.timezone).date()
    if period == "previous_calendar_year":
        start, end = date(local_day.year - 1, 1, 1), date(local_day.year, 1, 1)
    elif period == "previous_calendar_month":
        end = local_day.replace(day=1)
        start = (end - timedelta(days=1)).replace(day=1)
    elif valid_named_order_month(period):
        month = period['month']
        part = period.get('part')
        day = ORDER_MONTH_PARTS.get(part, 1)
        year = local_day.year - ((month, day) > (local_day.month, local_day.day))
        start = date(year, month, day)
        if part in ('early', 'mid'):
            end = start + timedelta(days=10)
        else:
            end = (start.replace(day=28) + timedelta(days=4)).replace(day=1)
    else:
        raise ValueError("Unknown order period")
    return {"start": start.isoformat(), "end": end.isoformat()}


class Orders:
    def __init__(self, path: Path, *, index=None):
        self.path = Path(path)
        self.index = index
        self._memory_index = None

    def _ensure_memory_index(self):
        stat = self.path.stat()
        signature = (stat.st_mtime_ns, stat.st_size)
        if self._memory_index is not None and self._memory_index[0] == signature:
            return self._memory_index
        by_user = defaultdict(list)
        by_user_order = {}
        with self.path.open('rb') as stream:
            offset = 0
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    entry = (offset, len(line), row.get('status'))
                    by_user[row['user_id']].append(entry)
                    by_user_order[(row['user_id'], row['order_id'])] = (offset, len(line))
                offset += len(line)
        self._memory_index = (signature, dict(by_user), by_user_order)
        return self._memory_index

    def _read_offset(self, offset, size):
        with self.path.open('rb') as stream:
            stream.seek(offset)
            return json.loads(stream.read(size))

    def _user_orders(self, user_id, *, statuses=()):
        if self.index is not None:
            return self.index.list_user_orders(self.path, user_id, statuses=statuses)
        _, by_user, _ = self._ensure_memory_index()
        locations = [(offset, size) for offset, size, status in by_user.get(user_id, ())
                     if not statuses or status in statuses]
        if not locations:
            return []
        rows = []
        with self.path.open('rb') as stream:
            for offset, size in locations:
                stream.seek(offset)
                rows.append(json.loads(stream.read(size)))
        return rows

    def get_order(self, context: AccessContext, order_id: str) -> dict | None:
        context.require_order_reads()
        if self.index is not None:
            order = self.index.get_order(self.path, context.user_id, order_id)
        else:
            _, _, by_user_order = self._ensure_memory_index()
            location = by_user_order.get((context.user_id, order_id))
            order = self._read_offset(*location) if location is not None else None
        if order is None or order_timestamp(order["ordered_at"]) > context.reference_at:
            return None
        return order

    def search_orders(self, context: AccessContext, *, start=None, end=None, statuses=(), oldest_first=False,
                      date_basis='ordered_at'):
        context.require_order_reads()
        if date_basis not in ORDER_SEARCH_DATE_BASES:
            raise ValueError('Unknown order search date basis')
        start = date.fromisoformat(start) if start else None
        end = date.fromisoformat(end) if end else None
        if start and end and start >= end:
            raise ValueError("Invalid date range")
        owned = []
        for order in self._user_orders(context.user_id, statuses=statuses):
            if order["user_id"] != context.user_id or statuses and order["status"] not in statuses:
                continue
            ordered_at = order_timestamp(order["ordered_at"])
            if ordered_at > context.reference_at:
                continue
            effective_at = ordered_at
            if date_basis == 'delivered_at':
                delivered_at = order.get('delivered_at')
                if not delivered_at:
                    continue
                effective_at = order_timestamp(delivered_at)
                if effective_at > context.reference_at:
                    continue
            local_date = effective_at.astimezone(context.timezone).date()
            if (start and local_date < start) or (end and local_date >= end):
                continue
            owned.append((effective_at, order["order_id"], order))
        owned.sort(key=lambda match: match[:2], reverse=not oldest_first)
        return [order for _, _, order in owned]

    def details(self, context: AccessContext, order_id):
        """Read one owned order's line amounts, never a different user's order."""
        order = self.get_order(context, order_id)
        if order is None:
            return None
        lines = []
        for line in order.get('lines', []):
            paid = line.get('paid_amount_minor')
            refund = line.get('refund_amount_minor', line.get('refund_minor', 0))
            if paid is not None and (type(paid) is not int or paid < 0):
                raise OrderDataUnavailable('Invalid line payment amount')
            if type(refund) is not int or refund < 0 or paid is not None and refund > paid:
                raise OrderDataUnavailable('Invalid line refund amount')
            refund, refunded_at = observed_refund(line, context)
            offer = {key: line[key] for key in ('seller_id', 'variant_id')
                     if isinstance(line.get(key), str) and line[key].strip()}
            lines.append({key: line.get(key) for key in ('line_no', 'product_id', 'source_domain', 'quantity')} | offer | {
                'paid_amount_minor': paid, 'refund_amount_minor': refund,
                'net_amount_minor': paid - refund if paid is not None else None,
                'refunded_at': refunded_at, 'evidence_ref': f"order:{order_id}:{line['line_no']}"})
        delivered_at = order.get('delivered_at')
        if delivered_at and order_timestamp(delivered_at) > context.reference_at:
            delivered_at = None
        return {'order_id': order_id, 'ordered_at': order['ordered_at'],
                'recorded_status': order['status'], 'delivered_at': delivered_at,
                'currency': order.get('currency'), 'amount_basis': 'order_line_total_minor_not_unit_price',
                'as_of': context.reference_at.isoformat(), 'lines': lines,
                'ordered_local_date': local_order_dates(order, context)['ordered_local_date'],
                'delivered_local_date': local_order_dates(order, context)['delivered_local_date'],
                'evidence_refs': [line['evidence_ref'] for line in lines]}

    def analyze(self, context: AccessContext, *, analysis, start=None, end=None, criterion=None, population=None):
        analyses = {"spend_by_month", "cash_flow_by_month", "category_spend", "average_order", "purchase_summary", "order_extrema"}
        criteria = {"highest_checkout", "lowest_checkout", "highest_net", "lowest_net", "earliest_order", "latest_order", "earliest_delivery", "latest_delivery"}
        if analysis not in analyses or (analysis == "order_extrema" and criterion not in criteria) or (analysis != "order_extrema" and criterion is not None):
            raise ValueError("Invalid analysis or criterion")
        if population is not None and (analysis != 'order_extrema' or population not in {'completed', 'non_cancelled'}):
            raise ValueError('Invalid order population')
        if population == 'non_cancelled' and criterion in {'earliest_delivery', 'latest_delivery'}:
            raise ValueError('Delivery extrema require the completed population')
        # Validate even with no orders. Cash-flow event selection must not
        # bypass request validation just because it scans older purchases.
        first = date.fromisoformat(start) if start else None
        last = date.fromisoformat(end) if end else None
        if first and last and first >= last:
            raise ValueError("Invalid date range")
        # Cash flow selects events by date, including refunds on older purchases.
        orders = self.search_orders(context, oldest_first=True) if analysis == "cash_flow_by_month" else self.search_orders(context, start=start, end=end, oldest_first=True)
        amount_criteria = {'highest_checkout', 'lowest_checkout', 'highest_net', 'lowest_net'}
        needs_amounts = analysis != 'order_extrema' or criterion in amount_criteria
        for order in orders:
            if not needs_amounts:
                continue  # Placement/delivery dates do not require a payment record.
            if order.get("currency") not in {None, "USD"}:
                raise OrderDataUnavailable("Only USD order analysis is supported")
            for line in order.get("lines", []):
                paid = line.get("paid_amount_minor")
                refund = line.get("refund_amount_minor", line.get("refund_minor", 0))
                if type(paid) is not int or type(refund) is not int or not 0 <= refund <= paid:
                    raise OrderDataUnavailable("Missing or invalid line payment/refund amount")
        refs = [f"order:{order['order_id']}:summary" for order in orders]
        if not orders and analysis != "spend_by_month":
            return {"analysis": analysis, "rows": {}, "completed_orders": 0, "paid_minor": 0,
                    "refund_minor": 0, "repeat_products": [], "evidence_refs": ["orders:empty"]}
        def refund_for_line(line):
            return observed_refund(line, context)[0]
        if analysis == "spend_by_month":
            rows = {}
            if start and end:
                month = date.fromisoformat(start).replace(day=1)
                while month < date.fromisoformat(end) and month <= context.reference_at.astimezone(context.timezone).date():
                    rows[month.strftime("%Y-%m")] = {"paid_minor": 0, "refund_minor": 0, "net_minor": 0}
                    month = (month.replace(day=28) + timedelta(days=4)).replace(day=1)
            for order in orders:
                month = order_timestamp(order["ordered_at"]).astimezone(context.timezone).strftime("%Y-%m")
                paid = sum(line.get("paid_amount_minor", 0) for line in order.get("lines", []))
                refund = sum(refund_for_line(line) for line in order.get("lines", []))
                bucket = rows.setdefault(month, {"paid_minor": 0, "refund_minor": 0, "net_minor": 0})
                bucket["paid_minor"] += paid
                bucket["refund_minor"] += refund
                bucket["net_minor"] += paid - refund
            return {"analysis": analysis, "rows": rows, "refund_attribution": "order_placement_month", "evidence_refs": refs}
        if analysis == "cash_flow_by_month":
            first = date.fromisoformat(start) if start else None
            last = date.fromisoformat(end) if end else None
            if first and last and first >= last:
                raise ValueError("Invalid date range")
            def in_window(timestamp):
                local = order_timestamp(timestamp).astimezone(context.timezone).date()
                return (first is None or local >= first) and (last is None or local < last)
            rows = {}
            for order in orders:
                order_month = order_timestamp(order["ordered_at"]).astimezone(context.timezone).strftime("%Y-%m")
                bucket = rows.setdefault(order_month, {"paid_minor": 0, "refund_minor": 0, "net_minor": 0})
                paid = sum(line.get("paid_amount_minor", 0) for line in order.get("lines", []))
                if in_window(order["ordered_at"]):
                    bucket["paid_minor"] += paid
                for line in order.get("lines", []):
                    refund = refund_for_line(line)
                    if refund and not line.get("refunded_at"):
                        raise ValueError("Refund timestamp required for cash flow")
                    if refund and in_window(line["refunded_at"]):
                        refund_month = order_timestamp(line["refunded_at"]).astimezone(context.timezone).strftime("%Y-%m")
                        refund_bucket = rows.setdefault(refund_month, {"paid_minor": 0, "refund_minor": 0, "net_minor": 0})
                        refund_bucket["refund_minor"] += refund
                bucket["net_minor"] = bucket["paid_minor"] - bucket["refund_minor"]
            for bucket in rows.values():
                bucket["net_minor"] = bucket["paid_minor"] - bucket["refund_minor"]
            first = date.fromisoformat(start) if start else None
            last = date.fromisoformat(end) if end else None
            rows = {month: value for month, value in rows.items()
                    if (first is None or month >= first.strftime("%Y-%m"))
                    and (last is None or month <= (last - timedelta(days=1)).strftime("%Y-%m"))}
            return {"analysis": analysis, "rows": rows, "refund_attribution": "refund_event_month", "evidence_refs": refs}
        if analysis == "category_spend":
            rows = {}
            for order in orders:
                for line in order.get("lines", []):
                    domain = line.get("source_domain", "unknown")
                    bucket = rows.setdefault(domain, {"paid_minor": 0, "refund_minor": 0, "net_minor": 0})
                    paid, refund = line.get("paid_amount_minor", 0), refund_for_line(line)
                    bucket["paid_minor"] += paid
                    bucket["refund_minor"] += refund
                    bucket["net_minor"] += paid - refund
            return {"analysis": analysis, "rows": rows, "evidence_refs": refs}
        completed = [order for order in orders if order.get("status") == "delivered"
                     and (not order.get("delivered_at") or order_timestamp(order["delivered_at"]) <= context.reference_at)]
        if analysis == "average_order":
            total = sum(sum(line.get("paid_amount_minor", 0) for line in o.get("lines", [])) for o in completed)
            return {"analysis": analysis, "completed_orders": len(completed), "paid_minor": total,
                    "average_paid_minor": total // len(completed) if completed else None, "evidence_refs": refs}
        if analysis == "purchase_summary":
            counts = {}
            for order in completed:
                for line in {line["product_id"]: line for line in order.get("lines", [])}.values():
                    counts[line["product_id"]] = counts.get(line["product_id"], 0) + 1
            paid = sum(sum(line.get("paid_amount_minor", 0) for line in o.get("lines", [])) for o in completed)
            refunds = sum(sum(refund_for_line(line) for line in o.get("lines", [])) for o in completed)
            return {"analysis": analysis, "completed_orders": len(completed), "order_count": len(orders),
                    "paid_minor": paid, "refund_minor": refunds, "net_minor": paid - refunds,
                    "spend_population": "completed_as_of_snapshot",
                    "repeat_products": sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:10],
                    "repeat_count_basis": "distinct_completed_orders_containing_product",
                    "evidence_refs": refs}
        if analysis == "order_extrema":
            population = population or 'completed'
            selected = ([o for o in orders if o.get('status') in {'placed', 'shipped', 'delivered'}]
                        if population == 'non_cancelled' else completed)
            eligible = [o for o in selected if criterion not in {"earliest_delivery", "latest_delivery"} or o.get("delivered_at")]
            if not eligible:
                return {"analysis": analysis, "order": None, 'population': population, "evidence_refs": refs}
            is_amount = criterion in amount_criteria
            is_net = is_amount and 'net' in criterion
            metric = {}
            if is_amount:
                def amount(order):
                    return sum(line['paid_amount_minor'] - (refund_for_line(line) if is_net else 0)
                               for line in order.get('lines', []))
                ranked = [(amount(order), order) for order in eligible]
                target = (max if criterion.startswith('highest_') else min)(value for value, _ in ranked)
                matches = [order for value, order in ranked if value == target]
                metric = {'amount_minor': target,
                          'amount_basis': 'payments_less_observed_refunds' if is_net else 'checkout_payments'}
            else:
                field = "delivered_at" if criterion in {"earliest_delivery", "latest_delivery"} else "ordered_at"
                chosen = (min if criterion in {"earliest_order", "earliest_delivery"} else max)(eligible, key=lambda o: order_timestamp(o[field]))
                matches = [chosen]
            evidence = [extrema_order_evidence(order, context, show_payments=is_amount, show_refunds=is_net)
                        for order in matches]
            return {"analysis": analysis, "criterion": criterion, "order": evidence[0], 'population': population,
                    "orders": evidence, "evidence_refs": refs} | metric
        raise ValueError("Unknown order analysis")
