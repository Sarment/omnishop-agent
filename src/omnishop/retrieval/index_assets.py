"""Resolve and hash the frozen hybrid index under a selected project root."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from omnishop.runtime.artifacts import digest
from omnishop.runtime.step_store import canonical


QUERY_RUNTIME_CONFIG = Path('configs/query_runtime_v1.json')
BM25_MANIFEST = Path('work/indexes/catalog_bm25_v1/manifest.json')


def _inside(directory, relative):
    path = Path(relative)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError(f'Index asset must use a relative path: {relative}')
    selected = (directory / path).resolve()
    if not selected.is_relative_to(directory):
        raise ValueError(f'Index asset leaves the selected directory: {relative}')
    return selected


def hybrid_embedding_root(project_root, embedding_root, *manifests):
    """Map legacy absolute roots by project-relative identity, never by existence."""
    project_root, embedding_root = Path(project_root).resolve(), Path(embedding_root).resolve()
    if not embedding_root.is_relative_to(project_root) or embedding_root == project_root:
        raise ValueError('Embedding shards must stay under the selected project root')
    relative = embedding_root.relative_to(project_root)
    for manifest in manifests:
        declared = Path(manifest['root'])
        # Original mmap format writes an absolute producer path. Compare only
        # its logical project suffix and then read from the receiver's root.
        matches = (declared.parts[-len(relative.parts):] == relative.parts if declared.is_absolute()
                   else (project_root / declared).resolve() == embedding_root)
        if '..' in declared.parts or not matches:
            raise ValueError('Index metadata names a different embedding build directory')
    return embedding_root


def hybrid_layout(project_root, config=QUERY_RUNTIME_CONFIG):
    root = Path(project_root).resolve()
    spec = json.loads(_inside(root, config).read_bytes())
    return {key: _inside(root, spec[key]) for key in ('embedding_manifest', 'mmap_manifest')} | {
        'bm25_manifest': _inside(root, BM25_MANIFEST),
    }


def hybrid_inputs(root, vector_path, bm25_path, embedding_root):
    root = Path(root).resolve()
    vector_path, bm25_path = vector_path.resolve(), bm25_path.resolve()
    if any(not path.is_relative_to(root) for path in (vector_path, bm25_path)):
        raise ValueError('Index manifest leaves the selected project root')
    vector, bm25 = (json.loads(path.read_bytes()) for path in (vector_path, bm25_path))
    embedding_root = hybrid_embedding_root(root, embedding_root, vector, bm25)
    if (vector['model_sha256'] != bm25['model_sha256'] or vector['dimensions'] != bm25['dimensions']
            or vector['rows'] != bm25['documents']):
        raise ValueError('Hybrid index manifests disagree')
    vector_files = [_inside(vector_path.parent, vector[key]) for key in ('vectors', 'parents')]
    bm25_files = [_inside(bm25_path.parent, entry['path']) for entry in bm25['domains'].values()]
    shards = [_inside(embedding_root, entry['path']) for entry in vector['shards']]
    files = vector_files + bm25_files + shards
    if len(set(files)) != len(files):
        raise ValueError('Hybrid index declares the same asset more than once')
    return {str(path.relative_to(root)): digest(path) for path in sorted(files)}


def inventory(root, config=QUERY_RUNTIME_CONFIG):
    paths = hybrid_layout(root, config)
    embedding = json.loads(paths['embedding_manifest'].read_bytes())
    mmap = json.loads(paths['mmap_manifest'].read_bytes())
    root = Path(root).resolve()
    embedding_root = hybrid_embedding_root(root, paths['embedding_manifest'].parent, embedding, mmap)
    if any(embedding[key] != mmap[key] for key in ('model', 'model_sha256', 'dimensions', 'rows')):
        raise ValueError('Embedding and mmap manifests disagree')
    if [row['path'] for row in embedding['shards']] != [row['path'] for row in mmap['shards']]:
        raise ValueError('Embedding and mmap shard order differs')
    source_shards = {row['path']: row['rows'] for row in embedding['shards']}
    offset = 0
    domains = Counter()
    for shard in mmap['shards']:
        count = shard['end'] - shard['start']
        if shard['start'] != offset or count < 1 or source_shards.pop(shard['path'], None) != count:
            raise ValueError('Embedding and mmap shard order, ranges, or identities disagree')
        offset = shard['end']
        domains[Path(shard['path']).parent.name] += count
    bm25 = json.loads(paths['bm25_manifest'].read_bytes())
    if (source_shards or offset != mmap['rows']
            or dict(domains) != {name: entry['documents'] for name, entry in bm25['domains'].items()}):
        raise ValueError('Hybrid index shard coverage or domain counts disagree')
    files = hybrid_inputs(root, paths['mmap_manifest'], paths['bm25_manifest'], embedding_root)
    return {'file_count': len(files), 'files_sha256': sha256(canonical(files).encode()).hexdigest()}
