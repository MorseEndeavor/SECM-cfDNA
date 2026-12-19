"""Content-addressed numerical checkpoints; never deserialize executable objects."""
from dataclasses import fields
import hashlib
import json
import os
from pathlib import Path
import tempfile
import warnings
import zipfile
import numpy as np

CACHE_SCHEMA = 'secm-performance-0.10.1-v1'


def _hash_value(h, value):
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        h.update(b'array'); h.update(str(array.dtype).encode()); h.update(str(array.shape).encode())
        h.update(memoryview(array).cast('B'))
    elif isinstance(value, dict):
        h.update(b'dict')
        for key in sorted(value):
            _hash_value(h, key); _hash_value(h, value[key])
    elif isinstance(value, (list, tuple)):
        h.update(b'list'); h.update(str(len(value)).encode())
        for item in value:
            _hash_value(h, item)
    else:
        raw = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=True).encode('utf-8')
        h.update(str(len(raw)).encode()+b':'+raw)


def fingerprint(*values):
    h = hashlib.sha256()
    _hash_value(h, CACHE_SCHEMA)
    for value in values:
        _hash_value(h, value)
    return h.hexdigest()


class CheckpointStore:
    def __init__(self, directory, resume=False):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.resume = resume
        self.hits = 0
        self.misses = 0

    def compute(self, namespace, identity, result_type, function, *args, **kwargs):
        # Worker count changes execution only. The deterministic draw reduction is unchanged.
        semantic_kwargs = {k: v for k, v in kwargs.items() if k != "workers"}
        key = fingerprint(namespace, identity, args, semantic_kwargs)
        path = self.directory/f'{namespace}-{key}.npz'
        if self.resume and path.exists():
            try:
                with np.load(path, allow_pickle=False) as saved:
                    metadata = json.loads(str(saved['__metadata__'].item()))
                    if metadata['key'] != key or metadata['schema'] != CACHE_SCHEMA:
                        raise ValueError('checkpoint identity mismatch')
                    values = dict(metadata['scalars'])
                    values.update({name: tuple(value) for name, value in metadata['tuples'].items()})
                    values.update({name: saved[name].copy() for name in metadata['arrays']})
                    if set(values) != {field.name for field in fields(result_type)}:
                        raise ValueError('checkpoint result schema mismatch')
                    result = result_type(**values)
                self.hits += 1
                return result
            except (OSError, ValueError, KeyError, EOFError, TypeError, zipfile.BadZipFile) as error:
                warnings.warn(f'Ignoring unreadable checkpoint {path.name}: {error}', RuntimeWarning)
        self.misses += 1
        result = function(*args, **kwargs)
        arrays, scalars, tuples = {}, {}, {}
        for field in fields(result):
            value = getattr(result, field.name)
            if isinstance(value, np.ndarray):
                arrays[field.name] = value
            elif isinstance(value, tuple):
                tuples[field.name] = value
            else:
                scalars[field.name] = value
        metadata = dict(key=key, schema=CACHE_SCHEMA, arrays=list(arrays), scalars=scalars, tuples=tuples)
        # Temp file and replace are on the same volume. An interruption cannot expose a partial checkpoint.
        fd, temporary = tempfile.mkstemp(prefix=path.stem+'-', suffix='.tmp', dir=self.directory)
        try:
            with os.fdopen(fd, 'wb') as handle:
                np.savez_compressed(handle, __metadata__=json.dumps(metadata), **arrays)
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        return result
