"""Independent dense golden and differentiability of the CPU vision reference."""
import math

import pytest
import torch

from fsdp_turbo.ops.vision_flash_attention import fused_vision_flash_attention
from fsdp_turbo.utils.env import vision_batch_invariant


def test_cpu_dispatch_matches_dense_attention_and_gradients():
    generator = torch.Generator().manual_seed(17)
    inputs = tuple(torch.randn(1, 3, 2, 4, generator=generator, dtype=torch.float64).requires_grad_() for _ in range(3))
    query, key, value = inputs
    scores = torch.einsum("bsnd,btnd->bnst", query, key) / math.sqrt(4)
    expected = torch.einsum("bnst,btnd->bsnd", scores.softmax(-1), value)
    actual = fused_vision_flash_attention(*inputs)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    expected_grads = torch.autograd.grad(expected.square().sum(), inputs, retain_graph=True)
    actual_grads = torch.autograd.grad(actual.square().sum(), inputs)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-12, atol=1e-12)


def test_bi_environment_rejects_unsupported_value(monkeypatch):
    vision_batch_invariant.cache_clear()
    monkeypatch.setenv("FSDP_TURBO_VISION_BATCH_INVARIANT", "2")
    with pytest.raises(ValueError, match="must be 0 or 1"):
        vision_batch_invariant()
    vision_batch_invariant.cache_clear()
