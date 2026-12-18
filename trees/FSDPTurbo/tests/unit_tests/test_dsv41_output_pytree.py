"""Exercise the actual FSDP hook traversal used by the native adapter output."""
from types import SimpleNamespace

import pytest
import torch
from torch.distributed.fsdp._fully_shard._fsdp_state import FSDPState
from torch.utils._pytree import tree_flatten, tree_unflatten

from fsdp_turbo.models.deepseek.deepseek_v41.adapter import DeepseekV41CausalLMOutput


def test_native_output_exposes_logits_to_real_fsdp_pre_backward_registration():
    class UnregisteredOutput:
        def __init__(self, logits):
            self.logits = logits

    events = []

    def before_backward(gradient):
        events.append(gradient.detach().clone())
        return gradient

    owner = SimpleNamespace(_pre_backward=before_backward)
    old_logits = torch.tensor([1.0, 2.0], requires_grad=True) * 2
    old_output = UnregisteredOutput(old_logits)
    FSDPState._register_pre_backward_hook(owner, old_output)
    old_output.logits.sum().backward()
    assert not events  # An opaque output hides the tensor from FSDP.

    logits = torch.tensor([1.0, 2.0], requires_grad=True) * 2
    output = DeepseekV41CausalLMOutput(logits=logits)
    FSDPState._register_pre_backward_hook(owner, output)
    output.logits.sum().backward()
    assert len(events) == 1
    assert torch.equal(events[0], torch.ones_like(logits))


@pytest.mark.parametrize("has_loss", [False, True])
def test_native_output_pytree_roundtrip_preserves_tensor_identities(has_loss):
    logits = torch.randn(1, 3, 5, requires_grad=True)
    hidden = torch.randn(1, 3, 4, requires_grad=True)
    loss = logits.sum() if has_loss else None
    output = DeepseekV41CausalLMOutput(loss=loss, logits=logits, hidden_states=(hidden,))
    leaves, specification = tree_flatten(output)
    assert len(leaves) == (3 if has_loss else 2)
    assert all(isinstance(value, torch.Tensor) for value in leaves)
    rebuilt = tree_unflatten(leaves, specification)
    assert isinstance(rebuilt, DeepseekV41CausalLMOutput)
    assert rebuilt.loss is loss and rebuilt.logits is logits
    assert rebuilt.hidden_states[0] is hidden
