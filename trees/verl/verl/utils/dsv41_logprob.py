"""Differentiable selected log probabilities matching the resident vLLM V2 scorer."""
import torch
from torch.autograd.function import once_differentiable

class _V2SelectedLogProbs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        from vllm_ascend.worker.v2.sample.logprob import compute_token_logprobs
        labels = labels.reshape(-1, 1).to(device=logits.device, dtype=torch.int64).contiguous()
        ctx.save_for_backward(logits, labels)
        return compute_token_logprobs(logits.contiguous(), labels).squeeze(-1)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        logits, labels = ctx.saved_tensors
        # d log p(label) / d logits = one_hot(label) - softmax(logits).
        probabilities = torch.softmax(logits.float(), dim=-1)
        incoming = grad_output.float().reshape(-1, 1)
        gradient = -probabilities * incoming
        selected = gradient.gather(-1, labels) + incoming
        gradient.scatter_(-1, labels, selected)
        return gradient.to(logits.dtype), None

def selected_log_probs(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Score one label per row; use the resident scorer and its analytic gradient on NPU."""
    if logits.ndim != 2 or logits.shape[0] != labels.numel():
        raise ValueError("Expected [tokens,vocabulary] logits and one label per token")
    if logits.device.type == "npu":
        return _V2SelectedLogProbs.apply(logits, labels)
    scores = torch.nn.functional.log_softmax(logits.float(), dim=-1)
    return scores.gather(-1, labels.reshape(-1, 1)).squeeze(-1)


def cp_selected_log_probs(local_logits, labels, group, banned_ids):
    """Score one contiguous CP stripe of a single sequence and gather FP32 scores."""
    from torch.distributed import get_rank, get_world_size
    from torch.distributed._functional_collectives import all_gather_tensor_autograd

    width = local_logits.shape[0]
    padded_length = width * get_world_size(group)
    if labels.ndim != 1 or labels.numel() > padded_length:
        raise ValueError("Expected one next-token label per valid CP sequence position")
    # Use the globally rolled labels. Rolling inside a stripe would score the
    # wrong token at its right boundary, including the prompt-to-response edge.
    stripe_start = get_rank(group) * width
    valid = max(0, min(width, labels.numel() - stripe_start))
    if valid:
        stripe_labels = labels.narrow(0, stripe_start, valid)
        logits = local_logits[:valid].float()
        if banned_ids:
            logits = logits.index_fill(-1, logits.new_tensor(banned_ids, dtype=torch.long), float("-inf"))
        selected = selected_log_probs(logits, stripe_labels)
    else:
        # Retain the autograd edge and scatter positive zero to padding. The
        # analytic NPU scorer may produce signed zeros on an extraneous row.
        selected = local_logits[:0, 0].float()
    selected = torch.nn.functional.pad(selected, (0, width - valid))
    # The autograd collective sums contributions from the replicated CP loss.
    gathered = all_gather_tensor_autograd(selected.contiguous(), gather_dim=0, group=group)
    # View operations preserve the collective's lazy tensor subclass. The
    # jagged policy output needs regular FP32 values with a live autograd edge.
    return gathered[:labels.numel()].clone()


def score_local_chunks(hidden, weight, compute_dtype, *, labels, rank, size, banned_ids, chunk_size):
    """Return one FP32 score per local position, retaining only checkpoint inputs across chunks."""
    from torch.utils.checkpoint import checkpoint
    from fsdp_turbo.memory.chunk_loss.chunked_logprob import _project_chunk

    if hidden.ndim != 3 or hidden.shape[0] != 1 or labels.ndim != 1:
        raise ValueError("Expected a single sequence and flat globally shifted labels")
    width = hidden.shape[1]
    if chunk_size <= 0 or not 0 <= rank < size or not 0 < labels.numel() <= width * size:
        raise ValueError("Invalid chunk size, rank or CP label coverage")
    start = rank * width
    valid = max(0, min(width, labels.numel() - start))
    banned = torch.as_tensor(banned_ids, dtype=torch.long, device=hidden.device)

    def project_and_score(x, matrix, target):
        # Match the aligned dense head dtype and vLLM V2 reduction. Mask before normalizing.
        logits = _project_chunk(x, matrix, compute_dtype, False).squeeze(0).float()
        if banned.numel():
            logits = logits.index_fill(-1, banned, float("-inf"))
        return selected_log_probs(logits, target)

    pieces = []
    for offset in range(0, valid, chunk_size):
        end = min(valid, offset + chunk_size)
        args = hidden[:, offset:end], weight, labels[start + offset:start + end]
        if torch.is_grad_enabled() and (hidden.requires_grad or weight.requires_grad):
            pieces.append(checkpoint(project_and_score, *args, use_reentrant=False))
        else:
            pieces.append(project_and_score(*args))
    # Empty stripes must participate in backward and leave a zero gradient on both inputs.
    scores = torch.cat(pieces) if pieces else hidden[0, :0, 0].float() + weight[:0, 0].float()
    return torch.nn.functional.pad(scores, (0, width - valid))


def gather_local_scores(scores, count, group):
    """Use the same sum-on-backward collective as the aligned dense CP path."""
    from torch.distributed import get_world_size
    from torch.distributed._functional_collectives import all_gather_tensor_autograd

    if scores.ndim != 1 or scores.dtype != torch.float32 or not 0 < count <= scores.numel() * get_world_size(group):
        raise ValueError("Invalid CP score coverage or dtype")
    gathered = all_gather_tensor_autograd(scores.contiguous(), gather_dim=0, group=group)
    return gathered[:count].clone()
