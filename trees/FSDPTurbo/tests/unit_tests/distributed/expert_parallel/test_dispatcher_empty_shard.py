from unittest.mock import patch

import pytest
import torch

from fsdp_turbo.distributed.expert_parallel import dispatcher


@pytest.mark.parametrize("fused", [True, False])
def test_empty_expert_shard_preserves_source_combine(fused):
    # This rank routes two tokens to a peer and receives no tokens for its own expert.
    source = torch.ones(2, 4, dtype=torch.bfloat16)
    indices = torch.zeros(2, 1, dtype=torch.int32)
    empty = torch.empty(0, dtype=torch.int32)
    weights = (torch.zeros(1, 8, 4), torch.zeros(1, 4, 4))
    split_sizes = torch.tensor([0, 2]), torch.tensor([0, 0])
    with (
        patch.object(dispatcher, "dispatch_preprocess", return_value=((torch.tensor([0]), empty), split_sizes)),
        patch.object(dispatcher, "permute", side_effect=[(source, indices.flatten()), (source[:0], empty)]) as permute,
        patch.object(dispatcher, "all_to_all_single_autograd", side_effect=[source[:0], source]),
        patch.object(dispatcher, "experts_computation", return_value=source[:0]),
        patch.object(dispatcher, "unpermute", side_effect=[source[:0], source]) as unpermute,
    ):
        dispatcher.all2all_experts_forward_fn(
            source, indices, torch.ones(2, 1), weights, 2, [0, 0], None, fused=fused
        )

    assert [call.kwargs["use_eager"] for call in permute.call_args_list] == [not fused, True]
    assert [call.kwargs["use_eager"] for call in unpermute.call_args_list] == [True, not fused]
