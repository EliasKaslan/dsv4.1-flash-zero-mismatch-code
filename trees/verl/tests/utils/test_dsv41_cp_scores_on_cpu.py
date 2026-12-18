from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _check_stripe(rank, rendezvous):
    from verl.utils.dsv41_logprob import cp_selected_log_probs

    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=4, init_method=rendezvous)
    try:
        group = dist.group.WORLD
        values = torch.randn((16, 9), generator=torch.Generator().manual_seed(712))
        # Includes both stripe boundaries and a partial final stripe, with a banned vision ID.
        ids = torch.arange(15) % 8
        full = values.clone().requires_grad_()
        reference = full[:len(ids)].index_fill(-1, torch.tensor([8]), float("-inf")).log_softmax(-1)
        reference = reference.gather(1, ids[:, None]).squeeze(1)
        local = values[rank * 4:(rank + 1) * 4].clone().requires_grad_()
        actual = cp_selected_log_probs(local, ids, group, [8])
        assert torch.equal(actual.view(torch.int32), reference.view(torch.int32))
        (actual.sum() / 4).backward()
        reference.sum().backward()
        torch.testing.assert_close(local.grad, full.grad[rank * 4:(rank + 1) * 4], rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="CPU Gloo backend required")
def test_cp4_selected_logprobs_and_gradient(tmp_path: Path):
    mp.spawn(_check_stripe, args=((tmp_path / "rendezvous").resolve().as_uri(),), nprocs=4)
