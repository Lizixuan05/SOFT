from __future__ import annotations

from typing import Any, Callable, Optional, Tuple

import torch.distributed as dist

from ..api.context import DynamicTopologyContext


class DataIteratorManager:
    """Rebuilds train/valid/test iterators and syncs consumed_train_samples after topology change."""

    def __init__(
        self,
        context: DynamicTopologyContext,
        dataset_provider: Optional[Callable] = None,
    ):
        self._ctx = context
        self._dataset_provider = dataset_provider
        self._rank = dist.get_rank()  

    def rebuild_iterators(
        self,
        dataset_provider: Optional[Callable] = None,
    ) -> Tuple[Any, Optional[Any], Optional[Any]]:
        """Rebuild iterators for current topology; sync consumed_train_samples from iteration. Returns (train, valid, test)."""
        from megatron.training import get_args
        from megatron.training.training import build_train_valid_test_data_iterators

        args = get_args()
        provider = dataset_provider or self._dataset_provider
        if provider is None:
            raise ValueError("No dataset provider available")

        consumed = self._sync_consumed_samples(args)
        new_train, new_valid, new_test = build_train_valid_test_data_iterators(provider)
        return new_train, new_valid, new_test

    def _sync_consumed_samples(self, args: Any) -> int:
        consumed = getattr(args, "consumed_train_samples", 0)
        curr = getattr(args, "curr_iteration", None)
        gbs = getattr(args, "global_batch_size", None)
        if curr is not None and gbs is not None:
            expected = curr * gbs
            if consumed != expected:
                if self._rank == 0:
                    print(
                        f"[Dynamic Scaling] Syncing consumed_train_samples to {expected} (was {consumed})",
                        flush=True,
                    )
                args.consumed_train_samples = expected
                consumed = expected
        return consumed
