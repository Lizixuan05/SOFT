"""Route plan for dynamic topology changes.

This module defines the RoutePlan dataclass which specifies how ranks are
mapped to pipeline stages and how they are grouped for data/tensor parallelism.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional


@dataclass
class RoutePlan:
    """Route plan for building a new topology snapshot.
    
    This class captures the complete topology specification in terms of:
    - Pipeline stage to rank mappings
    - Pipeline edges (dependencies between stages)
    - Data parallel and tensor parallel groups
    
    Attributes:
        topo_id: Unique identifier for this topology
        pp_stage_ranks: Pipeline stage ID -> list of ranks
        pp_edges: Directed edges (src_stage, dst_stage)
        dp_groups: Data parallel groups (list of rank lists)
        tp_groups: Tensor parallel groups (list of rank lists)
        meta: Extension metadata
    """
    topo_id: str
    pp_stage_ranks: Dict[int, List[int]]
    pp_edges: List[Tuple[int, int]]
    dp_groups: Optional[List[List[int]]] = None
    tp_groups: Optional[List[List[int]]] = None
    meta: Dict[str, object] = field(default_factory=dict)
    
    def validate(self) -> None:
        """Validate the route plan for consistency. Raises ValueError if invalid."""
        all_stages = set(self.pp_stage_ranks.keys())
        for src, dst in self.pp_edges:
            if src not in all_stages:
                raise ValueError(f"Source stage {src} in pp_edges not in pp_stage_ranks")
            if dst not in all_stages:
                raise ValueError(f"Destination stage {dst} in pp_edges not in pp_stage_ranks")
        seen_ranks = set()
        for ranks in self.pp_stage_ranks.values():
            for rank in ranks:
                if rank in seen_ranks:
                    raise ValueError(f"Rank {rank} appears in multiple stages")
                seen_ranks.add(rank)
        if self.dp_groups and self.tp_groups:
            tp_size = len(self.tp_groups[0])
            dp_size = len(self.dp_groups[0])
            if tp_size > 1 and dp_size > 1:
                for dg in self.dp_groups:
                    for tg in self.tp_groups:
                        if set(dg) == set(tg):
                            raise ValueError(
                                f"DP group {dg} and TP group {tg} have identical membership "
                                "(only allowed when tp_size=1 or dp_size=1)"
                            )

    @property
    def training_global_ranks(self) -> List[int]:
        """Return the sorted list of all training ranks in this plan."""
        return sorted({r for ranks in self.pp_stage_ranks.values() for r in ranks})

