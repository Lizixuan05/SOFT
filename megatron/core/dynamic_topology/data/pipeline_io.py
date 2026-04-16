"""Pipeline I/O for dynamic topology: attention mask."""

from __future__ import annotations

from typing import Optional

import torch


def build_or_fix_attention_mask(
    tokens: Optional[torch.Tensor],
    attention_mask: Optional[torch.Tensor],
    loss_mask: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    """Return a valid causal attention mask for [batch, seq_len]; build one if missing or shape mismatch."""
    if tokens is None:
        return attention_mask

    batch, seq_len = tokens.shape
    if attention_mask is not None:
        if (
            attention_mask.dim() == 4
            and attention_mask.size(0) == batch
            and attention_mask.size(2) == seq_len
            and attention_mask.size(3) == seq_len
        ):
            return attention_mask

    device = tokens.device
    causal = torch.tril(
        torch.ones((seq_len, seq_len), device=device, dtype=torch.bool)
    ).view(1, 1, seq_len, seq_len).expand(batch, -1, -1, -1).clone()

    if loss_mask is not None:
        causal = causal & (loss_mask.view(batch, 1, 1, seq_len) > 0)

    return causal
