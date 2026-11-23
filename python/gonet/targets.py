"""Losses and predictions for the final-margin distribution head.

The head is one softmax over the mover's final area margin, so every P(margin >= s) comes from
the same distribution and they cannot contradict each other. Komi only chooses which of them to
read: the mover needs a margin above t = komi as Black and above t = -komi as White.
"""
import torch
import torch.nn.functional as F


def threshold_loss(logits, margin):
    """Logistic loss of P(margin >= s), summed over all thresholds s and averaged over the batch."""
    log_p = F.log_softmax(logits, 1)
    at_least = torch.logcumsumexp(log_p.flip(1), 1).flip(1)[:, 1:]  # log P(M >= s), lowest s excluded.
    below = torch.logcumsumexp(log_p, 1)[:, :-1]  # log P(M < s) for the same s.
    max_margin = logits.shape[1] // 2
    index = margin.round().long() + max_margin
    thresholds = torch.arange(1, logits.shape[1], device=logits.device)[None]
    return -torch.where(thresholds <= index[:, None], at_least, below).sum(1).mean()


def at_least(logits, thresholds):
    """P(margin >= s) for one integer threshold per position."""
    p = logits.softmax(1)
    tail = torch.cat([p.flip(1).cumsum(1).flip(1), torch.zeros_like(p[:, :1])], 1)
    max_margin = logits.shape[1] // 2
    index = (thresholds.long() + max_margin).clamp(0, logits.shape[1])
    return tail.gather(1, index[:, None]).squeeze(1).clamp(0, 1)


def win_value(logits, threshold):
    """P(margin > threshold) - P(margin < threshold), so a draw counts as zero at any komi."""
    return at_least(logits, torch.ceil(threshold)) + at_least(logits, torch.floor(threshold) + 1) - 1


def expected_margin(logits):
    max_margin = logits.shape[1] // 2
    values = torch.arange(-max_margin, max_margin + 1, device=logits.device, dtype=logits.dtype)
    return (logits.softmax(1) * values).sum(1)
