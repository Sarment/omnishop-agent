"""Content-addressed runtime input manifests; no model or service activation."""

from copy import deepcopy
from hashlib import file_digest, sha256
import json
from pathlib import Path

from omnishop.runtime.step_store import canonical


COMPONENTS = frozenset({'source', 'prompt', 'tools', 'model', 'retrieval', 'knowledge', 'policy', 'budget', 'evaluation'})


class ArtifactMismatch(ValueError):
    pass


def digest(path):
    with Path(path).open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def _input(root, relative):
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute() or '..' in Path(relative).parts:
        raise ValueError('Artifact inputs must be relative files within the project root')
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError('Artifact input is missing or leaves project root')
    if any(part == '.env' or part.startswith('.env.') for part in Path(relative).parts):
        raise ValueError('Credential files must not be artifact inputs')
    return path


def build(root, components):
    root = Path(root).resolve()
    if not isinstance(components, dict) or set(components) != COMPONENTS:
        raise ValueError('Artifact must explicitly bind all runtime component groups')
    bound = {}
    for name, spec in components.items():
        if not isinstance(spec, dict) or set(spec) != {'files', 'config'} or not isinstance(spec['files'], list) or not isinstance(spec['config'], dict):
            raise ValueError('Each component requires files and config')
        if not spec['files'] and not spec['config']:
            raise ValueError('Empty runtime component binding')
        rows, seen = [], set()
        for relative in spec['files']:
            path = _input(root, relative)
            normalized = str(path.relative_to(root))
            if normalized in seen:
                raise ValueError('Duplicate artifact component input')
            seen.add(normalized)
            rows.append({'path': normalized, 'bytes': path.stat().st_size, 'sha256': digest(path)})
        bound[name] = {'files': sorted(rows, key=lambda row: row['path']), 'config': deepcopy(spec['config'])}
    payload = {'schema': 'omnishop-agent-artifact-v1', 'components': bound,
               'verification_scope': 'Hashes only explicitly listed files; referenced assets inside manifests are not recursively verified.',
               'release_status': 'development_snapshot_not_independently_accepted'}
    artifact_id = sha256(canonical(payload).encode()).hexdigest()
    # JSON round-trip detaches mutable references and normalizes tuples.
    return json.loads(canonical({'artifact_id': artifact_id, 'payload': payload}))


def validate(document):
    if not isinstance(document, dict) or set(document) != {'artifact_id', 'payload'}:
        raise ArtifactMismatch('Malformed runtime artifact')
    payload = document['payload']
    if (not isinstance(payload, dict) or payload.get('schema') != 'omnishop-agent-artifact-v1'
            or not isinstance(payload.get('components'), dict) or set(payload['components']) != COMPONENTS
            or sha256(canonical(payload).encode()).hexdigest() != document['artifact_id']):
        raise ArtifactMismatch('Runtime artifact content identity mismatch')
    return document


def save(document, path):
    validate(document)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as handle:
        handle.write(canonical(document) + '\n')


class VerifiedArtifact:
    """Recheck declared inputs before using an artifact for a resumed tool step."""

    def __init__(self, path, *, root):
        self.path, self.root = Path(path).resolve(), Path(root).resolve()
        self.artifact_id = validate(json.loads(self.path.read_text()))['artifact_id']

    def check(self, registry):
        document = validate(json.loads(self.path.read_text()))
        if document['artifact_id'] != self.artifact_id:
            raise ArtifactMismatch('Artifact file was replaced with another version')
        components = document['payload']['components']
        for spec in components.values():
            for row in spec['files']:
                try:
                    path = _input(self.root, row['path'])
                    if path.stat().st_size != row['bytes'] or digest(path) != row['sha256']:
                        raise ArtifactMismatch('Declared runtime input changed: ' + row['path'])
                except (ValueError, OSError) as error:
                    raise ArtifactMismatch('Runtime input cannot be verified: ' + row['path']) from error
        actual = {name: spec.declaration() for name, spec in registry.specs.items()}
        if canonical(components['tools']['config']) != canonical(actual):
            raise ArtifactMismatch('Loaded tool declarations differ from artifact')
        return self.artifact_id
