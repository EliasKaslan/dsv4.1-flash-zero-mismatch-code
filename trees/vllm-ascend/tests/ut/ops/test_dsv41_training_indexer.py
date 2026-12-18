# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch

from vllm_ascend.ops.dsv41_training_indexer import (
    _gather_decode_keys,
    select_training_indexer,
    select_training_indexer_decode_graph,
)


def test_decode_key_gather_preserves_physical_page_gaps_and_nonzero_storage_offset():
    backing = torch.arange(5 * 11 * 4, dtype=torch.int16).reshape(5, 11, 1, 4)
    cache = backing[1:, 1:5].view(torch.bfloat16)
    pages = torch.tensor([[3, 0, 1], [0, 2, 3]], dtype=torch.int32)
    rows = torch.tensor([0, 2, 3])
    for view in (cache, backing[1:, 1:9:2].view(torch.bfloat16)):
        expected = view[pages.long(), rows[None, :], 0]
        actual = _gather_decode_keys(view, pages, rows)
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def run(query, positions, cache, table, starts, lengths, **kwargs):
    options = dict(
        compress_ratio=1,
        topk=2,
        is_candidate_source=False,
        uses_candidate_filter=False,
        candidate_topk_blocks=1,
        candidate_block_size=2,
        candidates=None,
    )
    options.update(kwargs)
    return select_training_indexer(
        query,
        torch.ones(query.shape[:2], dtype=torch.bfloat16),
        torch.tensor(positions),
        cache,
        torch.tensor(table),
        starts,
        lengths,
        **options,
    )


def test_paged_stride_and_causal_prefix_have_known_positions():
    # Each physical page has padding between rows. Logical pages are 2 then 0.
    backing = torch.zeros(3, 4, 1, 1, dtype=torch.bfloat16)
    cache = backing[:, ::2]
    cache[2, :, 0, 0] = torch.tensor([1.0, 3.0])
    cache[0, :, 0, 0] = torch.tensor([2.0, 4.0])
    indexes, _ = run(torch.ones(2, 1, 1, dtype=torch.bfloat16), [1, 3], cache, [[2, 0]], [0, 2], [4])
    assert indexes.tolist() == [[0, 1], [1, 3]]


def test_newest_candidate_block_survives_lower_score_and_padding():
    cache = torch.tensor([100.0, 90.0, 80.0, 70.0, 60.0, 50.0, 1.0, 2.0], dtype=torch.bfloat16).view(2, 4, 1, 1)
    query = torch.ones(1, 1, 1, dtype=torch.bfloat16)
    _, candidates = run(query, [7], cache, [[0, 1]], [0, 1], [8], is_candidate_source=True)
    assert candidates.tolist() == [[[3]]]
    candidates = torch.cat((candidates, torch.full_like(candidates, -1)), dim=-1)
    indexes, _ = run(query, [7], cache, [[0, 1]], [0, 1], [8], uses_candidate_filter=True, candidates=candidates)
    assert indexes.tolist() == [[6, 7]]


def test_ratio_two_hides_incomplete_compression_group():
    cache = torch.tensor([1.0, 10.0, 100.0, 1000.0], dtype=torch.bfloat16).view(1, 4, 1, 1)
    indexes, _ = run(torch.ones(2, 1, 1, dtype=torch.bfloat16), [0, 2], cache, [[0]], [0, 2], [4], compress_ratio=2)
    assert indexes.tolist() == [[-1, -1], [0, -1]]


def test_packed_requests_do_not_share_keys():
    cache = torch.tensor([1.0, 2.0, 100.0, 50.0], dtype=torch.bfloat16).view(2, 2, 1, 1)
    indexes, _ = run(torch.ones(2, 1, 1, dtype=torch.bfloat16), [1, 1], cache, [[0], [1]], [0, 1, 2], [2, 2], topk=1)
    assert indexes.tolist() == [[1], [0]]


def test_empty_cache_keeps_all_positions_invalid():
    cache = torch.zeros(1, 2, 1, 1, dtype=torch.bfloat16)
    indexes, candidates = run(
        torch.ones(1, 1, 1, dtype=torch.bfloat16), [0], cache, [[0]], [0, 1], [0], is_candidate_source=True
    )
    assert indexes.tolist() == [[-1, -1]]
    assert candidates.tolist() == [[[-1]]]


def test_fixed_decode_capacity_uses_per_request_lengths_and_ignores_padding():
    cache = torch.tensor([1.0, 3.0, 2.0, 4.0, 100.0, 50.0, 20.0, 10.0]).view(4, 2, 1, 1)
    query = torch.ones(3, 1, 1)
    table = torch.tensor([[0, 1], [2, 3], [-99, -99]])
    indexes, _ = select_training_indexer_decode_graph(
        query,
        torch.ones(3, 1),
        torch.tensor([7, 3, 0]),
        cache,
        table,
        torch.tensor([4, 2, 0]),
        max_cache_tokens=4,
        compress_ratio=2,
        topk=2,
        is_candidate_source=False,
        uses_candidate_filter=False,
        candidate_topk_blocks=1,
        candidate_block_size=2,
        candidates=None,
    )
    assert indexes.tolist() == [[1, 3], [0, 1], [-1, -1]]


def test_fixed_decode_candidate_source_consumer_preserve_newest_and_empty_requests():
    cache = torch.tensor([100.0, 90.0, 80.0, 70.0, 60.0, 50.0, 1.0, 2.0]).view(2, 4, 1, 1)
    options = dict(max_cache_tokens=8, compress_ratio=1, topk=2, candidate_topk_blocks=1, candidate_block_size=2)
    arguments = (
        torch.ones(2, 1, 1),
        torch.ones(2, 1),
        torch.tensor([7, 0]),
        cache,
        torch.tensor([[0, 1], [-99, -99]]),
        torch.tensor([8, 0]),
    )
    _, candidates = select_training_indexer_decode_graph(
        *arguments,
        is_candidate_source=True,
        uses_candidate_filter=False,
        candidates=None,
        **options,
    )
    assert candidates.tolist() == [[[3]], [[-1]]]
    indexes, _ = select_training_indexer_decode_graph(
        *arguments,
        is_candidate_source=False,
        uses_candidate_filter=True,
        candidates=candidates,
        **options,
    )
    assert indexes.tolist() == [[6, 7], [-1, -1]]


def test_compact_decode_candidates_discard_only_sentinel_columns():
    capacity, page_rows, block_size = 3072, 128, 8
    pages = capacity // page_rows
    generator = torch.Generator().manual_seed(42)
    cache = torch.randn(pages, page_rows, 1, 2, generator=generator)
    query = torch.ones(3, 2, 2)
    length = torch.tensor([capacity, 1231, 0])
    table = torch.arange(pages).expand(3, -1).clone()
    table[2].fill_(-99)
    args = (query, torch.ones(3, 2), (length - 1).clamp_min(0), cache, table, length)
    common = dict(max_cache_tokens=capacity, compress_ratio=1, topk=512, candidate_block_size=block_size)

    def run(budget):
        selected, candidates = select_training_indexer_decode_graph(
            *args, **common, candidate_topk_blocks=budget, is_candidate_source=True, uses_candidate_filter=False,
            candidates=None,
        )
        filtered, _ = select_training_indexer_decode_graph(
            *args, **common, candidate_topk_blocks=budget, is_candidate_source=False, uses_candidate_filter=True,
            candidates=candidates,
        )
        return selected, candidates, filtered

    compact_width = capacity // block_size
    original = run(2048)
    compact = run(compact_width)
    assert torch.equal(original[0], compact[0])
    assert torch.equal(original[1][..., :compact_width], compact[1])
    assert (original[1][..., compact_width:] == -1).all()
    assert torch.equal(original[2], compact[2])
