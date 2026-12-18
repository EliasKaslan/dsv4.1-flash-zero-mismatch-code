"""Coordinate contract between the CP indexer and the fused BSND operator."""
from types import SimpleNamespace

import torch

from fsdp_turbo.models.deepseek.deepseek_v41 import context_parallel as cp


def test_aligned_cp_indices_survive_original_to_compressed_address_conversion(monkeypatch):
    indexer = SimpleNamespace(
        compress_ratio=2, rope_head_dim=2, n_local_heads=1, n_heads=1, index_head_dim=2,
        owns_k=False, is_candidate_source=False, uses_candidates=False, use_fused_lightning_indexer=False,
        stream_indexer_enabled=True, index_topk=2, softmax_scale=1.0,
        wq_b=lambda x: x.clone(), weights_proj=lambda x: torch.ones_like(x[..., :1]),
    )
    hidden = torch.ones(1, 2, 2)
    keys = torch.tensor([[[1., 0.], [9., 0.], [5., 0.], [1000., 0.]]])
    freqs = torch.ones(8, 1, dtype=torch.complex64)
    indices, _, _, _ = cp._indexer_forward(indexer, hidden, hidden, None, freqs, 4, 8, None,
                                            keys, None, valid_lengths=(6,))
    assert indices.tolist() == [[[8, 9], [9, 10]]]
    seen = {}
    def capture(*args, **kwargs):
        seen.update(kwargs)
        return args[0]
    monkeypatch.setattr(cp, "indexed_sparse_attention", capture)
    attention = SimpleNamespace(compress_ratio=2, attn_sink=None, window_size=4, softmax_scale=1.0)
    cp._bsnd_cp_flash_attention(attention, hidden.unsqueeze(2), torch.zeros(1, 8, 2),
                                 torch.zeros(1, 2, 4, dtype=torch.int32), keys, indices, 6)
    assert seen["compressed_topk_indices"].tolist() == [[[0, 1], [1, 2]]]
    assert seen["compressed_key_value"].shape[1] == 3
