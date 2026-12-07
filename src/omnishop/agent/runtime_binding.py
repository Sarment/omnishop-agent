"""Observe explicit host runtime settings without invoking models or tools."""

from dataclasses import asdict
from datetime import date
from hashlib import sha256
import json
from pathlib import Path

from omnishop.agent.knowledge import DEFAULT_GUIDES, validate_open_query_policy
from omnishop.agent.preferences import PREFERENCE_SCHEMA, validate_domain
from omnishop.runtime.artifacts import ArtifactMismatch, digest, validate
from omnishop.runtime.step_store import canonical


def fingerprint(value):
    return sha256(canonical(value).encode()).hexdigest()


def runtime_binding(*, root, model, catalog, orders, after_sales, access, limits, policy, preference_domain=None,
                    knowledge_path=None, knowledge_review_date=None, knowledge_open_query_policy=None,
                    allow_writes=True, price_history=None,
                    store_arrivals=None):
    root = Path(root).resolve()
    def relative(path):
        if path is None:
            return None
        try:
            return str(Path(path).resolve().relative_to(root))
        except ValueError as error:
            raise ArtifactMismatch('Loaded runtime file leaves the artifact root') from error
    provider = getattr(model, 'delegate', model)
    public = getattr(provider, 'public_configuration', None)
    if not callable(public):
        raise ArtifactMismatch('Checkpoint model must expose public_configuration')
    configuration = public()
    if not isinstance(configuration, dict) or not configuration:
        raise ArtifactMismatch('Missing public model configuration')
    encoder = getattr(catalog, 'query_encoder', None)
    knowledge = {'active_guides': relative(DEFAULT_GUIDES if knowledge_path is None else knowledge_path)}
    if knowledge_review_date is not None:
        if type(knowledge_review_date) is not date:
            raise ValueError('The knowledge review date must be a calendar date')
        knowledge['review_date'] = knowledge_review_date.isoformat()
    if validate_open_query_policy(knowledge_open_query_policy) is not None:
        knowledge['open_query_policy'] = knowledge_open_query_policy
    if preference_domain is not None:
        if validate_domain(preference_domain) not in catalog.paths:
            raise ValueError('Preference scope must be a loaded catalog domain')
        knowledge['shopping_preferences'] = {'schema': PREFERENCE_SCHEMA, 'domain': preference_domain}
    protection_quotes = getattr(after_sales, 'price_history', None)
    asin_index = getattr(catalog, 'asin_index', None)
    return {
        'prompt': {'text_sha256': fingerprint(policy)},
        'model': {'decision': configuration,
                  'query_encoder': None if encoder is None else {
                      'model': encoder.model, 'endpoint_sha256': fingerprint(encoder.url), 'timeout': encoder.timeout}},
        'budget': asdict(limits),
        'retrieval': {'catalog_files': sorted(relative(path) for path in catalog.paths.values()),
                      **({'asin_index': relative(asin_index.path)} if asin_index is not None else {}),
                      'exclusions_sha256': fingerprint(getattr(catalog, 'exclusions', {})),
                      'bm25_weight': getattr(catalog, 'bm25_weight', None),
                      'rrf_rank_constant': getattr(catalog, 'rrf_rank_constant', None),
                      'vector_manifest_sha256': fingerprint(getattr(getattr(catalog, 'vector_index', None), 'manifest', None)),
                      'bm25_manifest_sha256': fingerprint(getattr(getattr(catalog, 'bm25_index', None), 'manifest', None))},
        'knowledge': knowledge,
        'policy': {'orders_file': relative(getattr(orders, 'path', None)),
                   'after_sales_enabled': after_sales is not None,
                   'after_sales_policy_sha256': fingerprint(after_sales.policy) if after_sales is not None else None,
                   **({'price_history_sha256': price_history.source_sha256} if price_history is not None else {}),
                   **({'store_activity_sha256': store_arrivals.source_sha256} if store_arrivals is not None else {}),
                   **({'price_protection_quotes_sha256': protection_quotes.source_sha256}
                      if protection_quotes is not None else {}),
                   **({'allow_writes': False} if not allow_writes else {}),
                   'reference_at': access.reference_at.isoformat(), 'timezone': str(access.timezone)},
    }


def verify_runtime(artifact, binding):
    # check() has already verified the manifest identity and declared files.
    components = verified_components(artifact)
    for component, observed in binding.items():
        expected = components[component]['config'].get('runtime_binding')
        if expected is None or canonical(expected) != canonical(observed):
            raise ArtifactMismatch('Loaded runtime configuration differs: ' + component)


def verified_components(artifact):
    document = validate(json.loads(artifact.path.read_text()))
    if document['artifact_id'] != artifact.artifact_id:
        raise ArtifactMismatch('Runtime artifact identity changed')
    return document['payload']['components']


def bound_file(root, component, relative):
    if not any(row['path'] == relative for row in component['files']):
        raise ArtifactMismatch(f'Runtime input is missing from Artifact: {relative}')
    return root / relative


def verify_loaded_source(component):
    package = Path(__file__).resolve().parents[1]
    expected = {row['path']: row['sha256'] for row in component['files'] if row['path'].endswith('.py')}
    actual = {str(Path('src/omnishop') / path.relative_to(package)): digest(path)
              for path in package.rglob('*.py')}
    if not actual or actual != expected:
        raise ArtifactMismatch('Running Python package differs from the artifact source')


def load_hybrid_catalog(root, components, query_encoder):
    from omnishop.agent.tools import Catalog
    from omnishop.data.catalog_review_overrides import load_domain_exclusions
    from omnishop.retrieval.index_assets import QUERY_RUNTIME_CONFIG, hybrid_layout, inventory
    from omnishop.retrieval.catalog_asin_index import CatalogAsinIndex
    from omnishop.retrieval.catalog_metadata_index import (
        CATALOG_METADATA_INDEX, CatalogMetadataIndex, CatalogMetadataIndexMismatch,
    )
    from omnishop.retrieval.mmap_vector_index import MMapVectorIndex
    from omnishop.retrieval.persistent_bm25 import PersistentBM25
    from omnishop.retrieval.query_runtime import inspect

    retrieval = components['retrieval']
    config = bound_file(root, components['model'], str(QUERY_RUNTIME_CONFIG))
    layout = hybrid_layout(root)
    for file in layout.values():
        bound_file(root, retrieval, str(file.relative_to(root)))
    contract = json.loads(config.read_text())
    for key in ('job', 'embedding_manifest', 'mmap_manifest'):
        bound_file(root, retrieval, contract[key])
    local = inspect(root, config=config)
    setting = retrieval['config']
    index_inventory = inventory(root)
    if index_inventory != setting.get('index_inventory'):
        raise ArtifactMismatch('Hybrid index assets differ from the selected Artifact')
    embedding_root = layout['embedding_manifest'].parent
    overrides = bound_file(root, retrieval, 'configs/catalog_review_overrides_v2.json')
    # The v2 override loader may reference a base override in the same directory.
    if base := json.loads(overrides.read_text()).get('base'):
        bound_file(root, retrieval, str(overrides.with_name(base).relative_to(root)))
    catalog_paths = [bound_file(root, retrieval, path) for path in setting['runtime_binding']['catalog_files']]
    asin_index = None
    metadata_index = None
    hashes = {row['path']: row['sha256'] for row in retrieval['files']}
    domain_hashes = {path.stem.removeprefix('products_'): hashes[str(path.relative_to(root))] for path in catalog_paths}
    if asin_path := setting['runtime_binding'].get('asin_index'):
        asin_index = CatalogAsinIndex(bound_file(root, retrieval, asin_path), domain_hashes)
    metadata_path = root / CATALOG_METADATA_INDEX
    if metadata_path.is_file():
        try:
            metadata_index = CatalogMetadataIndex(metadata_path, domain_hashes)
        except CatalogMetadataIndexMismatch:
            metadata_index = None
    catalog = Catalog(catalog_paths, load_domain_exclusions(overrides),
                      vector_index=MMapVectorIndex(layout['mmap_manifest'], root=embedding_root),
                      bm25_index=PersistentBM25(layout['bm25_manifest'], root=embedding_root),
                      query_encoder=query_encoder, bm25_weight=setting['bm25_weight'],
                      rrf_rank_constant=setting['rrf_rank_constant'], asin_index=asin_index,
                      metadata_index=metadata_index)
    return catalog, local, index_inventory
