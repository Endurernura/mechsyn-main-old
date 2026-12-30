"""
MechSyn Data Schemas: Dataclasses for samples, paths, and model outputs.
"""

from dataclasses import dataclass, field
from typing import Optional
import torch


# ==========================================
# Path type enum
# ==========================================
class PathType:
    SHARED_PATHWAY = 1
    BYPASS_BLOCKADE = 2
    TARGET_BRIDGE = 3
    CELL_STATE_VULNERABILITY = 4

    NAMES = {
        1: 'shared_pathway',
        2: 'bypass_blockade',
        3: 'target_bridge',
        4: 'cell_state_vulnerability',
    }

    @classmethod
    def to_name(cls, type_id):
        return cls.NAMES.get(type_id, 'unknown')


# ==========================================
# Single path record
# ==========================================
@dataclass
class PathRecord:
    """A single candidate evidence path."""
    path_id: int
    drug_a_id: str
    drug_b_id: str
    path_type: int                    # 1-4, see PathType
    target_a_id: Optional[str] = None
    target_b_id: Optional[str] = None
    pathway_a_id: Optional[str] = None
    pathway_b_id: Optional[str] = None
    mechanism_program_id: Optional[str] = None
    drug_target_conf_a: float = 0.5
    drug_target_conf_b: float = 0.5
    ppi_distance: Optional[float] = None
    pathway_crosstalk_score: Optional[float] = None
    evidence_source_ids: list = field(default_factory=list)

    # Integer indices for embedding lookup
    target_a_idx: int = 0
    target_b_idx: int = 0
    pathway_a_idx: int = 0
    pathway_b_idx: int = 0
    mechanism_program_idx: int = 0


# ==========================================
# Batched candidate paths
# ==========================================
@dataclass
class CandidatePathBatch:
    """Batched candidate paths for a batch of samples."""
    path_type: torch.Tensor              # [B, P] long
    target_a_idx: torch.Tensor           # [B, P] long
    target_b_idx: torch.Tensor           # [B, P] long
    pathway_a_idx: torch.Tensor          # [B, P] long
    pathway_b_idx: torch.Tensor          # [B, P] long
    mechanism_program_idx: torch.Tensor  # [B, P] long
    drug_target_conf: torch.Tensor       # [B, P, 2] float
    ppi_distance: torch.Tensor           # [B, P] float
    crosstalk_score: torch.Tensor        # [B, P] float
    pathway_activity: torch.Tensor       # [B, P, 1] float
    path_mask: torch.Tensor              # [B, P] bool (True = valid path)
    path_ids: torch.Tensor               # [B, P] long
    has_any_path: torch.Tensor           # [B] bool

    @property
    def batch_size(self):
        return self.path_type.shape[0]

    @property
    def num_paths(self):
        return self.path_type.shape[1]

    @property
    def device(self):
        return self.path_type.device

    def to(self, device):
        """Move all tensors to the given device."""
        for field_name in self.__dataclass_fields__:
            value = getattr(self, field_name)
            if isinstance(value, torch.Tensor):
                setattr(self, field_name, value.to(device))
        return self


# ==========================================
# Model prediction output
# ==========================================
@dataclass
class PredictionOutput:
    """Full model output including predictions and evidence."""
    y_hat: torch.Tensor                  # [B, 1] final prediction
    y_base: torch.Tensor                 # [B, 1] CMIB base prediction
    z_pair: torch.Tensor                 # [B, D] drug pair representation
    z_cell: torch.Tensor                 # [B, D] cell representation
    z_ctx: torch.Tensor                  # [B, D] context representation
    z_graph: Optional[torch.Tensor]      # [B, D] graph evidence representation (None if no paths)
    z_syn: torch.Tensor                  # [B, D] fused representation
    graph_reliance: torch.Tensor         # [B, 1] graph evidence reliance score α ∈ [0,1]
    router_probs: Optional[torch.Tensor] # [B, K, M] expert routing probabilities
    router_logits: Optional[torch.Tensor] = None  # [B, K, M] logits before availability masking
    masked_router_logits: Optional[torch.Tensor] = None  # [B, K, M] logits after masking
    attention_logits: Optional[torch.Tensor] = None  # [B, K, M, P] mean pre-softmax logits
    path_attention: Optional[torch.Tensor] = None  # [B, K, M, P] per-expert path attention weights
    global_path_scores: Optional[torch.Tensor] = None  # [B, P] global path importance scores
    candidate_paths: Optional[CandidatePathBatch] = None  # raw paths for explanation


# ==========================================
# Evidence decoder output
# ==========================================
@dataclass
class EvidenceOutput:
    """Intermediate output from Evidence decoder."""
    evidence_slots: torch.Tensor         # [B, K, D]
    router_probs: torch.Tensor           # [B, K, M]
    router_logits: torch.Tensor          # [B, K, M], before availability masking
    masked_router_logits: torch.Tensor   # [B, K, M], after availability masking
    attention_logits: torch.Tensor       # [B, K, M, P], mean over heads
    path_attention: torch.Tensor         # [B, K, M, P]
    global_path_scores: torch.Tensor     # [B, P]
