"""Verify the local query service inputs; start LM Studio only with --start.

Does not call embeddings, rebuild indexes, download weights or invoke the Agent.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

from omnishop.retrieval.qwen_query import INSTRUCTION, QwenQueryEncoder


def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def inspect(root=Path('.'), *, models=None, lms=None, config=Path('configs/query_runtime_v1.json')):
    root = Path(root).resolve()
    config_path = root / config
    spec = json.loads(config_path.read_text())
    encoder = QwenQueryEncoder()
    if (spec['version'] != 1 or spec['model_id'] != encoder.model
            or spec['query_instruction'] != INSTRUCTION or spec['dimensions'] != 1024
            or spec['context'] != 1024 or type(spec['port']) is not int
            or spec['port'] != 12346 or spec['gpu'] != 'max'):
        raise ValueError('Runtime configuration differs from the supported query contract')
    models = Path(models) if models is not None else Path.home() / '.lmstudio/models'
    model_path = models / spec['model_file']
    lms = Path(lms) if lms is not None else Path.home() / '.lmstudio/bin/lms'
    if not lms.is_file() or not os.access(lms, os.X_OK):
        raise ValueError('LM Studio CLI is missing or not executable')
    assets = {'config': config_path, 'model': model_path, 'lms': lms}
    for name in ('job', 'embedding_manifest', 'mmap_manifest'):
        assets[name] = root / spec[name]
    hashes = {name: digest(path) for name, path in assets.items()}
    if hashes['model'] != spec['model_sha256']:
        raise ValueError('Local model weights differ from the frozen query runtime')
    job, embedding, mmap = (json.loads(assets[name].read_text())
                             for name in ('job', 'embedding_manifest', 'mmap_manifest'))
    for name, document in [('job', job), ('embedding', embedding), ('mmap', mmap)]:
        if document.get('model_sha256') != hashes['model'] or document.get('dimensions') != spec['dimensions']:
            raise ValueError(f'{name} model hash or dimensions differ from local weights')
    if (job.get('model') != spec['model_file'] or embedding.get('model') != spec['model_file']
            or job.get('context') != spec['context'] or job.get('query_instruction') != INSTRUCTION):
        raise ValueError('Embedding build and query instructions/context/model differ')
    commands = {
        'status': [str(lms), 'server', 'status', '--json'],
        'start': [str(lms), 'server', 'start', '--port', str(spec['port']), '--bind', '127.0.0.1'],
        'load': [str(lms), 'load', spec['model_file'], '--exact', '--identifier', spec['model_id'],
                 '--context-length', str(spec['context']), '--gpu', spec['gpu'], '--yes'],
    }
    return {'status': 'local_inputs_verified_service_not_checked',
            'root': str(root), 'inputs': {name: {'path': str(path.resolve()), 'sha256': hashes[name]}
                                        for name, path in assets.items()},
            'runtime': spec, 'commands': commands,
            'limitations': ['No HTTP request or model inference has been performed.',
                           'Manifest agreement does not reverify every catalog/vector file.',
                           'LM Studio runtime/backend versions may affect vectors; numerical equivalence is not established.',
                           'A model alias is not a remote attestation of loaded weights.']}


def start(report, *, runner=subprocess.run):
    loaded_from = Path.home() / '.lmstudio/models' / report['runtime']['model_file']
    if Path(report['inputs']['model']['path']).resolve() != loaded_from.resolve():
        raise ValueError('Custom model storage is supported for inspection only; cannot prove LM Studio will load that file')
    commands = report['commands']
    result = runner(commands['status'], capture_output=True, text=True, check=True, timeout=30)
    # lms prints a human-readable preamble followed by its JSON status.
    lines = (result.stdout or '').strip().splitlines()
    if not lines:
        raise ValueError('Cannot establish whether LM Studio is already running')
    status = json.loads(lines[-1])
    if not isinstance(status, dict) or type(status.get('running')) is not bool:
        raise ValueError('Cannot establish whether LM Studio is already running')
    if status['running']:
        raise ValueError('LM Studio already runs a server; leave it untouched and inspect it manually')
    runner(commands['start'], check=True, timeout=60)
    # Never shut down the shared LM Studio process automatically after a load
    # error: another local client might have started using it in the meantime.
    try:
        runner(commands['load'], check=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError('Model load failed; this command started a server which may remain running. Inspect LM Studio manually.') from error
    return {'status': 'start_and_load_commands_succeeded_inference_unverified',
            'embedding_requests': 0, 'agent_runs': 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--models', type=Path, help='LM Studio model storage directory')
    parser.add_argument('--lms', type=Path, help='Executable LM Studio CLI')
    parser.add_argument('--config', type=Path, default=Path('configs/query_runtime_v1.json'))
    parser.add_argument('--start', action='store_true', help='After verification, explicitly start and load; never sends an embedding query')
    args = parser.parse_args()
    try:
        report = inspect(args.root, models=args.models, lms=args.lms, config=args.config)
        if args.start:
            report['launch'] = start(report)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(1, f'Query runtime check failed: {error}\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
