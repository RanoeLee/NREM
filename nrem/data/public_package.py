"""Read the independently published Motor evaluation package without path labels."""
import hashlib
import json
from pathlib import Path

import numpy as np


def load_public_split(root, split):
    root = Path(root).expanduser().resolve()
    if split not in ('val', 'test'):
        raise ValueError('Choose val or test')
    manifest = json.loads((root / 'manifests' / f'{split}.json').read_text())
    labels = json.loads((root / 'labels' / f'{split}.json').read_text())
    if manifest.get('dataset') != 'MotorEol' or manifest.get('role') != split:
        raise ValueError('Dataset or split identity mismatch')
    records = manifest['records']
    keys = [row['key'] for row in records]
    if not keys or len(set(keys)) != len(keys) or set(keys) != set(labels):
        raise ValueError('Duplicate products or incomplete label identity')
    if any(type(value) is not int or value not in (0, 1) for value in labels.values()):
        raise ValueError('Binary integer product labels required')
    files = []
    for row in records:
        relative = Path(row['path'])
        path = (root / relative).resolve()
        if (relative.is_absolute() or '..' in relative.parts or
                len(relative.parts) != 2 or relative.parts[0] != split or
                relative.name != row['key'] + '.npy' or root not in path.parents):
            raise ValueError('Product path outside declared split')
        if (root / relative).is_symlink() or not path.is_file():
            raise ValueError('Missing or linked product file')
        with path.open('rb') as stream:
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
            actual = digest.hexdigest()
        if path.stat().st_size != row['bytes'] or actual != row['sha256']:
            raise ValueError('Product content mismatch')
        files.append(path)
    if set((root / split).rglob('*.npy')) != set(files):
        raise ValueError('Unexpected products outside the declared membership')
    return files, np.asarray([labels[key] for key in keys], dtype=np.int64), keys
