import hashlib
import json

import numpy as np
import pytest


def package(tmp_path):
    (tmp_path / 'val').mkdir()
    (tmp_path / 'labels').mkdir()
    (tmp_path / 'manifests').mkdir()
    records = []
    # Opaque filenames deliberately contain no class tokens.
    for key, label in [('opaque_a', 1), ('opaque_b', 0)]:
        path = tmp_path / 'val' / (key + '.npy')
        np.save(path, np.ones((2, 48), dtype=np.float32))
        records.append(dict(key=key, path='val/' + path.name,
                            bytes=path.stat().st_size,
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (tmp_path / 'labels/val.json').write_text(json.dumps({'opaque_a': 1, 'opaque_b': 0}))
    (tmp_path / 'manifests/val.json').write_text(json.dumps(
        {'dataset': 'MotorEol', 'role': 'val', 'records': records}))
    return records


def test_reads_explicit_labels_in_manifest_order(tmp_path):
    package(tmp_path)
    from nrem.data.public_package import load_public_split
    files, labels, keys = load_public_split(tmp_path, 'val')
    assert [p.name for p in files] == ['opaque_a.npy', 'opaque_b.npy']
    assert labels.tolist() == [1, 0]
    assert keys == ['opaque_a', 'opaque_b']


def test_rejects_modified_waveform_before_model_execution(tmp_path):
    package(tmp_path)
    (tmp_path / 'val/opaque_a.npy').write_bytes(b'changed')
    from nrem.data.public_package import load_public_split
    with pytest.raises(ValueError, match='content'):
        load_public_split(tmp_path, 'val')


@pytest.mark.parametrize('bad', ['escape', 'duplicate', 'missing_label', 'wrong_role'])
def test_rejects_invalid_release_identity(tmp_path, bad):
    records = package(tmp_path)
    manifest_path = tmp_path / 'manifests/val.json'
    manifest = json.loads(manifest_path.read_text())
    if bad == 'escape':
        manifest['records'][0]['path'] = '../outside.npy'
    elif bad == 'duplicate':
        manifest['records'].append(records[0])
    elif bad == 'missing_label':
        (tmp_path / 'labels/val.json').write_text(json.dumps({'opaque_a': 1}))
    else:
        manifest['role'] = 'test'
    manifest_path.write_text(json.dumps(manifest))
    from nrem.data.public_package import load_public_split
    with pytest.raises(ValueError):
        load_public_split(tmp_path, 'val')
