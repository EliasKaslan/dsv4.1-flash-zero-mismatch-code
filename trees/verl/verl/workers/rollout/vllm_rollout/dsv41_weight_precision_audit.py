"""Opt-in receiver-side value audit for sensitive HC parameters; no raw values."""
import hashlib
import json
import os
import re
import socket
from pathlib import Path

_SELECTED = re.compile(r'(layers\.(\d+)\.hc_(?:attn|ffn)_(?:fn|base|scale))$')


def audit_loaded_weights(model, weights):
    directory = os.environ.get('VERL_DSV41_SYNC_AUDIT_DIR')
    if not directory:
        return []
    layers = set(os.environ.get("VERL_DSV41_AUDIT_LAYERS", "0,20,39").split(","))
    selected = [(name, tensor, match[1]) for name, tensor in weights
                if (match := _SELECTED.search(name)) and match[2] in layers]
    if not selected:
        return []
    parameters = list(model.named_parameters()) + list(model.named_buffers())
    records = []
    for name, tensor, suffix in selected:
        matches = [(key, value) for key, value in parameters if key == suffix or key.endswith('.' + suffix)]
        row = {'source_name': name, 'suffix': suffix, 'source_dtype': str(tensor.dtype)}
        if len(matches) != 1:
            row.update(status='target_not_unique', matches=len(matches))
        else:
            key, value = matches[0]
            expected = tensor.detach().float().cpu().contiguous()
            actual = value.detach().float().cpu().contiguous()
            row.update(target_name=key, target_dtype=str(value.dtype), shape=list(expected.shape))
            if expected.shape != actual.shape:
                row.update(status='shape_mismatch', actual_shape=list(actual.shape))
            else:
                expected_hash = hashlib.sha256(expected.numpy().tobytes()).hexdigest()
                actual_hash = hashlib.sha256(actual.numpy().tobytes()).hexdigest()
                row.update(status='equal' if expected_hash == actual_hash else 'different', expected_sha256=expected_hash, actual_sha256=actual_hash, max_abs_diff=(actual - expected).abs().max().item())
        records.append(row)
    root = Path(directory)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    worker = str(os.getpid())
    if os.environ.get("VERL_DSV41_MULTINODE_AUDIT") == "1":
        worker = f"{socket.gethostname()}_{worker}"
    fd = os.open(root / f'{worker}.jsonl', os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, 'a') as stream:
        for row in records:
            stream.write(json.dumps(row, separators=(',', ':')) + '\n')
    return records
