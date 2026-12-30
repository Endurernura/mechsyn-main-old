"""
MechSyn Model Components: context encoder, GraphQueryProjector, PathEncoder, EvidenceDecoder,
EvidenceEncoder, additive fusion, prediction heads, CMIB, and full MechSyn assembly.

"""


import torch
import torch.nn as nn
import torch.nn.functional as F

from .schemas import PredictionOutput, EvidenceOutput, CandidatePathBatch, PathType


# ==========================================
# 1. Relational Structuring Layer (context encoder)
# ==========================================
class RelationalStructuringLayer(nn.Module):
    """context encoder: Symmetric drug pair encoding + cell context transformer.

    1. Encodes both drugs with shared DrugEncoder → h_A, h_B
    2. Symmetric pair fusion:
       z_pair = FFN(concat([h_A + h_B, |h_A - h_B|, h_A ⊙ h_B]))
    3. Encodes cell with CellEncoder → z_cell
    4. Context: stack [z_pair, z_cell] → TransformerEncoderLayer → z_ctx

    Drug order invariance is guaranteed by the symmetric fusion formula.
    """

    def __init__(self, drug_encoder, cell_encoder, hidden_dim=256,
                 num_context_layers=1, context_num_heads=8, dropout=0.1):
        super().__init__()
        self.drug_encoder = drug_encoder
        self.cell_encoder = cell_encoder
        self.hidden_dim = hidden_dim

        # Symmetric pair encoder FFN
        pair_input_dim = hidden_dim * 3  # concat of sum + abs_diff + hadamard
        self.pair_encoder = nn.Sequential(
            nn.Linear(pair_input_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

        # Context Transformer (drug-cell interaction)
        self.context_transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=context_num_heads,
                dim_feedforward=hidden_dim * 4,
                dropout=dropout,
                batch_first=True,
            ),
            num_layers=num_context_layers,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, drug_a_gnn, drug_a_func, drug_a_morgan,
                drug_b_gnn, drug_b_func, drug_b_morgan,
                cell_expression, drug_modality_mask=None, cell_modality_mask=None,
                drug_a_modality_mask=None, drug_b_modality_mask=None):
        """
        Returns:
            dict with keys: z_pair [B, D], z_cell [B, D], z_ctx [B, D]
        """
        # Encode drugs with shared weights and optional per-drug availability masks.
        mask_a = (drug_a_modality_mask if drug_a_modality_mask is not None
                  else drug_modality_mask)
        mask_b = (drug_b_modality_mask if drug_b_modality_mask is not None
                  else drug_modality_mask)
        h_a = self.drug_encoder(drug_a_gnn, drug_a_func, drug_a_morgan, mask_a)
        h_b = self.drug_encoder(drug_b_gnn, drug_b_func, drug_b_morgan, mask_b)

        # Symmetric pair encoding — guarantees f(A,B) = f(B,A)
        pair_concat = torch.cat([
            h_a + h_b,
            torch.abs(h_a - h_b),
            h_a * h_b,
        ], dim=-1)
        z_pair = self.pair_encoder(pair_concat)  # [B, D]

        # Encode cell
        z_cell = self.cell_encoder(cell_expression, modality_mask=cell_modality_mask)

        # Context: drug-cell interaction via Transformer
        ctx_seq = torch.stack([z_pair, z_cell], dim=1)  # [B, 2, D]
        ctx_seq = self.context_transformer(ctx_seq)       # [B, 2, D]
        z_ctx = ctx_seq.mean(dim=1)                       # [B, D] (or take drug token)
        z_ctx = self.dropout(z_ctx)

        return {
            'z_pair': z_pair,
            'z_cell': z_cell,
            'z_ctx': z_ctx,
        }


# ==========================================
# 2. Prediction Heads
# ==========================================
class BasePredictionHead(nn.Module):
    """MLP prediction head for CMIB base output y_base."""

    def __init__(self, hidden_dim=256, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, z_ctx):
        return self.net(z_ctx)  # [B, 1]


class FinalPredictionHead(nn.Module):
    """MLP prediction head for final fused output y_hat."""

    def __init__(self, hidden_dim=256, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, z_syn):
        return self.net(z_syn)  # [B, 1]


# ==========================================
# 3. CMIB Backbone
# ==========================================
class CMIB(nn.Module):
    """Context-conditioned Multi-view Interaction Backbone.

    Composes: DrugEncoder, CellEncoder, context encoder, BasePredictionHead.
    Outputs: z_pair, z_cell, z_ctx, y_base.
    """

    def __init__(self, drug_encoder, cell_encoder, hidden_dim=256,
                 num_context_layers=1, context_num_heads=8, dropout=0.1):
        super().__init__()
        self.drug_encoder = drug_encoder
        self.cell_encoder = cell_encoder
        self.context = RelationalStructuringLayer(
            drug_encoder=drug_encoder,
            cell_encoder=cell_encoder,
            hidden_dim=hidden_dim,
            num_context_layers=num_context_layers,
            context_num_heads=context_num_heads,
            dropout=dropout,
        )
        self.base_head = BasePredictionHead(hidden_dim, dropout)
        self.hidden_dim = hidden_dim

    def forward(self, drug_a_gnn, drug_a_func, drug_a_morgan,
                drug_b_gnn, drug_b_func, drug_b_morgan,
                cell_expression, drug_modality_mask=None, cell_modality_mask=None,
                drug_a_modality_mask=None, drug_b_modality_mask=None):
        context_out = self.context(
            drug_a_gnn, drug_a_func, drug_a_morgan,
            drug_b_gnn, drug_b_func, drug_b_morgan,
            cell_expression, drug_modality_mask, cell_modality_mask,
            drug_a_modality_mask, drug_b_modality_mask,
        )
        y_base = self.base_head(context_out['z_ctx'])
        return {
            'z_pair': context_out['z_pair'],
            'z_cell': context_out['z_cell'],
            'z_ctx': context_out['z_ctx'],
            'y_base': y_base,
        }

    def unfreeze_all(self):
        """Unfreeze all parameters for joint training."""
        for param in self.parameters():
            param.requires_grad = True


# ==========================================
# 4. Graph Query Projector
# ==========================================
class GraphQueryProjector(nn.Module):
    """Projects CMIB representations into a graph evidence query vector.

    q_graph = FFN(concat([
        z_ctx,
        z_pair_proj,
        z_cell_proj,
        z_pair_proj ⊙ z_cell_proj,
        |z_pair_proj - z_cell_proj|
    ]))
    """

    def __init__(self, hidden_dim=256, query_dim=None, dropout=0.1):
        super().__init__()
        query_dim = query_dim or hidden_dim
        self.pair_proj = nn.Linear(hidden_dim, query_dim)
        self.cell_proj = nn.Linear(hidden_dim, query_dim)

        # Input: z_ctx [D] + z_pair_proj [Q] + z_cell_proj [Q] + hadamard [Q] + abs_diff [Q]
        ffn_input_dim = hidden_dim + query_dim * 4
        self.ffn = nn.Sequential(
            nn.Linear(ffn_input_dim, query_dim * 2),
            nn.LayerNorm(query_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(query_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, z_pair, z_cell, z_ctx):
        zp = self.pair_proj(z_pair)
        zc = self.cell_proj(z_cell)

        q_graph = self.ffn(torch.cat([
            z_ctx,
            zp,
            zc,
            zp * zc,
            torch.abs(zp - zc),
        ], dim=-1))

        return q_graph  # [B, D]


# ==========================================
# 5. Path Encoder
# ==========================================
class PathEncoder(nn.Module):
    """Encodes candidate evidence paths into path_tokens [B, P, D].

    For each path:
      - Discrete features → learnable embedding lookup
      - Numeric features → small MLP projection
      - Concatenate all → 2-layer MLP → path_token
    """

    def __init__(self, hidden_dim=256, num_targets=512, num_pathways=256,
                 num_mechanism_programs=16, dropout=0.1):
        super().__init__()
        embed_dim = hidden_dim // 4  # per-embedding dimension

        # Learnable embeddings for discrete path features
        self.path_type_embed = nn.Embedding(5, embed_dim)  # 4 types + padding(0)
        self.target_embed = nn.Embedding(num_targets, embed_dim, padding_idx=0)
        self.pathway_embed = nn.Embedding(num_pathways, embed_dim, padding_idx=0)
        self.mechanism_embed = nn.Embedding(num_mechanism_programs, embed_dim, padding_idx=0)

        # Numeric feature projection
        # confidence_a, confidence_b → 1 embedding-dim
        self.conf_mlp = nn.Sequential(
            nn.Linear(2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        # ppi_distance → embed_dim
        self.dist_mlp = nn.Sequential(
            nn.Linear(1, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        # crosstalk_score → embed_dim
        self.crosstalk_mlp = nn.Sequential(
            nn.Linear(1, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        # pathway_activity → embed_dim
        self.activity_mlp = nn.Sequential(
            nn.Linear(1, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

        # Final fusion: 10 embeddings concatenated
        total_concat_dim = embed_dim * 10
        self.fusion = nn.Sequential(
            nn.Linear(total_concat_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, path_batch):
        type_index = path_batch.path_type
        type_emb = self.path_type_embed(type_index)
        tgt_a_emb = self.target_embed(path_batch.target_a_idx)
        tgt_b_emb = self.target_embed(path_batch.target_b_idx)
        pw_a_emb = self.pathway_embed(path_batch.pathway_a_idx)
        pw_b_emb = self.pathway_embed(path_batch.pathway_b_idx)
        mech_emb = self.mechanism_embed(path_batch.mechanism_program_idx)
        conf_emb = self.conf_mlp(path_batch.drug_target_conf)
        dist_emb = self.dist_mlp(path_batch.ppi_distance.unsqueeze(-1))
        crosstalk_emb = self.crosstalk_mlp(path_batch.crosstalk_score.unsqueeze(-1))
        activity = torch.zeros_like(path_batch.pathway_activity)
        activity_emb = self.activity_mlp(activity)
        token = self.fusion(torch.cat([
            type_emb, tgt_a_emb, tgt_b_emb, pw_a_emb, pw_b_emb, mech_emb,
            conf_emb, dist_emb, crosstalk_emb, activity_emb,
        ], dim=-1))
        return token * path_batch.path_mask.unsqueeze(-1).float()


class EvidenceDecoder(nn.Module):
    """Mixture-of-Experts Evidence-chain Decoder.

    Architecture:
      - K learnable evidence slots [K, D]
      - Each slot conditioned by q_graph: s̃_k = s_k + W_q · q_graph
      - Expert router: per-slot MLP → softmax → router_probs [B, K, M]
      - Per-expert path attention (masked scaled dot-product with prior bias)
      - Expert output = weighted sum of value-transformed path tokens
      - Slot output = mixture of expert outputs weighted by router probs

    """

    def __init__(self, hidden_dim=256, num_experts=4, num_evidence_slots=4,
                 num_heads=4, dropout=0.1, experts_per_type=1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.num_evidence_slots = num_evidence_slots
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.experts_per_type = int(experts_per_type)

        if self.experts_per_type < 1:
            raise ValueError("experts_per_type must be at least 1")
        if self.num_experts != 4 * self.experts_per_type:
            raise ValueError(
                "num_experts must equal four path types times experts_per_type"
            )

        # Learnable evidence slots
        self.evidence_slots = nn.Parameter(torch.randn(num_evidence_slots, hidden_dim) * 0.02)

        # Slot conditioning: project q_graph to slot space
        self.slot_condition = nn.Linear(hidden_dim, hidden_dim)

        # Expert router: one small MLP per slot
        self.routers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 4),
                nn.GELU(),
                nn.Linear(hidden_dim // 4, num_experts),
            )
            for _ in range(num_evidence_slots)
        ])

        # Per-expert QKV projections for path attention
        self.expert_query_proj = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim) for _ in range(num_experts)
        ])
        self.expert_key_proj = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim) for _ in range(num_experts)
        ])
        self.expert_value_proj = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim) for _ in range(num_experts)
        ])

        # Path prior bias learnable weights
        # w3 is positive because the prior formula subtracts w3 * distance.
        self.prior_weights = nn.Parameter(torch.tensor([1.0, 1.0, 1.0, 0.5]))

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_dim)

    @staticmethod
    def _factored_scores(query, tokens, projection):
        batch, heads, slots, head_dim = query.shape
        hidden = tokens.size(-1)
        heads_first = query.transpose(0, 1).reshape(heads, batch * slots, head_dim)
        weight = projection.weight.view(heads, head_dim, hidden)
        projected = torch.bmm(heads_first, weight).view(heads, batch, slots, hidden)
        projected = projected.transpose(0, 1).reshape(batch, heads * slots, hidden)
        scores = torch.bmm(projected, tokens.transpose(1, 2)).view(batch, heads, slots, -1)
        bias = torch.einsum("bhkd,hd->bhk", query, projection.bias.view(heads, head_dim))
        return scores + bias.unsqueeze(-1)

    @staticmethod
    def _factored_values(weights, tokens, projection):
        batch, heads, slots, paths = weights.shape
        hidden = tokens.size(-1)
        head_dim = hidden // heads
        pooled = torch.bmm(weights.reshape(batch, heads * slots, paths), tokens)
        heads_first = pooled.view(batch, heads, slots, hidden).transpose(0, 1)
        weight = projection.weight.view(heads, head_dim, hidden).transpose(1, 2)
        projected = torch.bmm(heads_first.reshape(heads, batch * slots, hidden), weight)
        projected = projected.view(heads, batch, slots, head_dim).transpose(0, 1)
        # Fully masked samples have zero weight and still produce exactly zero.
        mass = weights.sum(dim=-1, keepdim=True).to(projected.dtype)
        bias = projection.bias.to(projected.dtype).view(1, heads, 1, head_dim)
        return projected + mass * bias

    def _compute_path_prior_bias(self, path_batch):
        w = self.prior_weights
        activity = path_batch.pathway_activity.squeeze(-1)
        bias = (
            w[0] * path_batch.drug_target_conf.mean(dim=-1)
            + w[1] * activity
            - w[2] * path_batch.ppi_distance
            + w[3] * path_batch.crosstalk_score
        )
        return bias

    def forward(self, q_graph, path_tokens, path_batch):
        batch_size, path_count, hidden_dim = path_tokens.shape
        slots_count = self.num_evidence_slots
        experts_count = self.num_experts
        slots = self.evidence_slots.unsqueeze(0).expand(
            batch_size, slots_count, hidden_dim
        )
        slots = self.layer_norm(
            slots + self.slot_condition(q_graph).unsqueeze(1)
        )
        router_logits = torch.stack(
            [self.routers[k](slots[:, k, :]) for k in range(slots_count)], dim=1
        )
        path_mask = path_batch.path_mask
        path_type = path_batch.path_type
        available = torch.zeros(
            batch_size, experts_count, device=q_graph.device
        )
        for expert in range(experts_count):
            available[:, expert] = (
                (path_type == expert + 1) & path_mask
            ).any(dim=1).float()
        expanded = available.unsqueeze(1).expand_as(router_logits)
        # Use dtype-aware minimum for AMP (FP16) compatibility
        mask_value = torch.finfo(router_logits.dtype).min
        masked_router_logits = router_logits.masked_fill(~expanded.bool(), mask_value)
        router_probs = F.softmax(masked_router_logits, dim=-1) * expanded
        prior = self._compute_path_prior_bias(path_batch)
        path_attention = torch.zeros(
            batch_size, slots_count, experts_count, path_count,
            device=q_graph.device,
        )
        attention_logits = torch.zeros_like(path_attention)
        evidence = torch.zeros(
            batch_size, slots_count, hidden_dim, device=q_graph.device
        )
        scale = self.head_dim ** -0.5
        mask = path_mask.unsqueeze(1).unsqueeze(2)
        for expert in range(experts_count):
            query = self.expert_query_proj[expert](slots)
            key_proj = self.expert_key_proj[expert]
            value_proj = self.expert_value_proj[expert]
            query = query.view(
                batch_size, slots_count, self.num_heads, self.head_dim
            ).transpose(1, 2)
            scores = self._factored_scores(query, path_tokens, key_proj)
            scores = scores * scale + prior.unsqueeze(1).unsqueeze(2)
            attention_logits[:, :, expert, :] = scores.mean(dim=1)
            mask_value = torch.finfo(scores.dtype).min
            weights = F.softmax(scores.masked_fill(~mask, mask_value), dim=-1)
            weights = torch.nan_to_num(weights * mask.float(), nan=0.0)
            expert_out = self._factored_values(weights, path_tokens, value_proj)
            expert_out = expert_out.transpose(1, 2)
            expert_out = expert_out.contiguous().view(
                batch_size, slots_count, hidden_dim
            )
            path_attention[:, :, expert, :] = weights.mean(dim=1)
            evidence = evidence + (
                router_probs[:, :, expert:expert + 1]
                * torch.nan_to_num(expert_out, nan=0.0)
            )
        global_scores = torch.zeros(
            batch_size, path_count, device=q_graph.device
        )
        for expert in range(experts_count):
            type_match = (path_type == expert + 1).float()
            contribution = (
                router_probs[:, :, expert:expert + 1]
                * path_attention[:, :, expert, :]
            ).sum(dim=1)
            global_scores = global_scores + type_match * contribution
        return EvidenceOutput(
            evidence_slots=torch.nan_to_num(evidence, nan=0.0),
            router_probs=torch.nan_to_num(router_probs, nan=0.0),
            router_logits=router_logits,
            masked_router_logits=masked_router_logits,
            attention_logits=attention_logits,
            path_attention=torch.nan_to_num(path_attention, nan=0.0),
            global_path_scores=torch.nan_to_num(global_scores, nan=0.0),
        )




class EvidenceEncoder(nn.Module):
    """Encodes evidence slots into a single graph representation z_graph.

    Configurable modes:
      - transformer: 1-layer TransformerEncoder over K slots → mean pool
      - mean_pool: simple mean over slots
      - attention_pool: learnable attention pooling over slots
    """

    def __init__(self, hidden_dim=256, num_layers=1, num_heads=4,
                 mode='transformer', dropout=0.1):
        super().__init__()
        self.mode = mode

        if mode == 'transformer':
            self.transformer = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    d_model=hidden_dim,
                    nhead=num_heads,
                    dim_feedforward=hidden_dim * 2,
                    dropout=dropout,
                    batch_first=True,
                ),
                num_layers=num_layers,
            )
        elif mode == 'attention_pool':
            self.attn_query = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
            self.attn_key = nn.Linear(hidden_dim, hidden_dim)
        elif mode == 'mean_pool':
            pass  # no params needed
        else:
            raise ValueError(f"Unknown evidence encoder mode: {mode}")

        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, evidence_slots, slot_mask=None):
        """
        Args:
            evidence_slots: [B, K, D]
            slot_mask: Optional [B, K] bool

        Returns:
            z_graph: [B, D]
        """
        if self.mode == 'transformer':
            # Transformer expects [B, K, D] with optional src_key_padding_mask
            key_padding_mask = None
            if slot_mask is not None:
                key_padding_mask = ~slot_mask
            encoded = self.transformer(evidence_slots, src_key_padding_mask=key_padding_mask)
            z_graph = encoded.mean(dim=1)  # [B, D]

        elif self.mode == 'attention_pool':
            keys = self.attn_key(evidence_slots)  # [B, K, D]
            query = self.attn_query.expand(evidence_slots.shape[0], -1, -1)  # [B, 1, D]
            attn_scores = torch.matmul(query, keys.transpose(-2, -1))  # [B, 1, K]
            attn_scores = attn_scores / (evidence_slots.shape[-1] ** 0.5)

            if slot_mask is not None:
                mask_value = torch.finfo(attn_scores.dtype).min
                attn_scores = attn_scores.masked_fill(
                    ~slot_mask.unsqueeze(1), mask_value
                )

            attn_weights = F.softmax(attn_scores, dim=-1)  # [B, 1, K]
            z_graph = torch.matmul(attn_weights, evidence_slots).squeeze(1)  # [B, D]

        elif self.mode == 'mean_pool':
            if slot_mask is not None:
                evidence_slots = evidence_slots * slot_mask.unsqueeze(-1).float()
                z_graph = evidence_slots.sum(dim=1) / (slot_mask.sum(dim=1, keepdim=True) + 1e-8)
            else:
                z_graph = evidence_slots.mean(dim=1)

        return self.layer_norm(z_graph)


# ==========================================
# 8. Gated Residual Fusion
# ==========================================
class GatedResidualFusion(nn.Module):
    """Scalar-gated residual fusion of CMIB context and graph evidence.

    α = σ(FFN(concat([z_ctx, z_graph])))  ∈ [0, 1]
    z_syn = LayerNorm(z_ctx + α · Linear(z_graph))

    α serves as graph_reliance score.
    If graph_available=False, forces α=0.
    """

    def __init__(self, hidden_dim=256, dropout=0.1):
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )
        self.graph_proj = nn.Linear(hidden_dim, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, z_ctx, z_graph, graph_available=None):
        """
        Args:
            z_ctx: [B, D] CMIB context representation
            z_graph: [B, D] graph evidence representation
            graph_available: Optional [B] bool — if False for any sample, force α=0

        Returns:
            z_syn: [B, D]
            graph_reliance: [B, 1]
        """
        alpha = self.gate_net(torch.cat([z_ctx, z_graph], dim=-1))  # [B, 1]

        # Force alpha=0 for samples without graph evidence
        if graph_available is not None:
            alpha = alpha * graph_available.unsqueeze(-1).float()

        z_graph_proj = self.graph_proj(z_graph)
        z_syn = self.layer_norm(z_ctx + alpha * z_graph_proj)

        return z_syn, alpha


# ==========================================
# 9. MechSyn — Full Model Assembly
# ==========================================
class MechSyn(nn.Module):
    """Full MechSyn model: CMIB backbone + evidence decoder.

    Composes all modules:
      CMIB → GraphQueryProjector → PathBank → PathEncoder → EvidenceDecoder
      → EvidenceEncoder → AdditiveFusion → FinalPredictionHead

    Returns PredictionOutput with all predictions and evidence information.
    """

    def __init__(self, cmib, graph_query, path_encoder, evidence_decoder,
                 evidence_encoder, fusion, final_head, path_bank):
        super().__init__()
        self.cmib = cmib
        self.graph_query = graph_query
        self.path_encoder = path_encoder
        self.evidence_decoder = evidence_decoder
        self.evidence_encoder = evidence_encoder
        self.fusion = fusion
        self.final_head = final_head
        self.path_bank = path_bank  # PathBank instance (not a nn.Module)

    def forward(self, batch):
        """Full forward pass.

        Args:
            batch: dict from collate_fn with keys:
                drug_a_gnn, drug_a_func, drug_a_morgan,
                drug_b_gnn, drug_b_func, drug_b_morgan,
                cell_expression, drug_a_id, drug_b_id, cell_id

        Returns:
            PredictionOutput
        """
        B = batch['drug_a_gnn'].shape[0]
        device = batch['drug_a_gnn'].device

        # 1. CMIB backbone
        cmib_out = self.cmib(
            batch['drug_a_gnn'], batch['drug_a_func'], batch['drug_a_morgan'],
            batch['drug_b_gnn'], batch['drug_b_func'], batch['drug_b_morgan'],
            batch['cell_expression'],
            drug_modality_mask=batch.get('drug_modality_mask'),
            cell_modality_mask=batch.get('cell_modality_mask'),
            drug_a_modality_mask=batch.get('drug_a_modality_mask'),
            drug_b_modality_mask=batch.get('drug_b_modality_mask'),
        )
        z_pair = cmib_out['z_pair']
        z_cell = cmib_out['z_cell']
        z_ctx = cmib_out['z_ctx']
        y_base = cmib_out['y_base']

        # 2. Graph query projection
        q_graph = self.graph_query(z_pair, z_cell, z_ctx)

        path_batch = batch["candidate_paths_override"].to(device)
        # 4. Empty path fallback
        if not path_batch.has_any_path.any():
            # No graph evidence available → CMIB-only prediction
            z_graph = torch.zeros(B, self.cmib.hidden_dim, device=device)
            z_syn = z_ctx
            graph_reliance = torch.zeros(B, 1, device=device)
            # No graph evidence means an exact CMIB prediction.
            y_hat = y_base
            z_graph_out = None

            return PredictionOutput(
                y_hat=y_hat,
                y_base=y_base,
                z_pair=z_pair,
                z_cell=z_cell,
                z_ctx=z_ctx,
                z_graph=z_graph_out,
                z_syn=z_syn,
                graph_reliance=graph_reliance,
                router_probs=None,
                router_logits=None,
                masked_router_logits=None,
                attention_logits=None,
                path_attention=None,
                global_path_scores=None,
                candidate_paths=path_batch,
            )

        # 5. Path encoding
        path_tokens = self.path_encoder(path_batch)  # [B, P, D]

        # 6. Evidence decoder
        evidence_out = self.evidence_decoder(q_graph, path_tokens, path_batch)

        # 7. Evidence encoding
        z_graph = self.evidence_encoder(evidence_out.evidence_slots)
        z_graph = torch.nan_to_num(z_graph, nan=0.0)

        # 8. Additive fusion
        z_syn, graph_reliance = self.fusion(
            z_ctx, z_graph, graph_available=path_batch.has_any_path,
        )

        # 9. Final prediction
        y_hat = self.final_head(z_syn)

        # Enforce the no-graph fallback per sample for mixed-coverage batches.
        no_path = ~path_batch.has_any_path
        if no_path.any():
            y_hat = torch.where(no_path.unsqueeze(-1), y_base, y_hat)

        return PredictionOutput(
            y_hat=y_hat,
            y_base=y_base,
            z_pair=z_pair,
            z_cell=z_cell,
            z_ctx=z_ctx,
            z_graph=z_graph,
            z_syn=z_syn,
            graph_reliance=graph_reliance,
            router_probs=evidence_out.router_probs,
            router_logits=evidence_out.router_logits,
            masked_router_logits=evidence_out.masked_router_logits,
            attention_logits=evidence_out.attention_logits,
            path_attention=evidence_out.path_attention,
            global_path_scores=evidence_out.global_path_scores,
            candidate_paths=path_batch,
        )



def build_mechsyn(config, path_bank):
    """Build the full MechSyn model from configuration.

    Args:
        config: Configuration dict (from config.yaml)
        path_bank: PathBank instance

    Returns:
        MechSyn model
    """
    cfg = config['model']
    hidden_dim = cfg['hidden_dim']
    dropout = cfg['dropout']

    # Build encoders
    from .modules import DrugEncoder, CellEncoder

    drug_encoder = DrugEncoder(
        gnn_dim=cfg['drug_encoder']['gnn_dim'],
        func_dim=cfg['drug_encoder']['func_dim'],
        morgan_dim=cfg['drug_encoder']['morgan_dim'],
        hidden_dim=hidden_dim,
        dropout=dropout,
    )

    cell_encoder = CellEncoder(
        input_dim=cfg['cell_encoder']['input_dim'],
        hidden_dim=hidden_dim,
        dropout=dropout,
    )

    # Build CMIB
    cmib = CMIB(
        drug_encoder=drug_encoder,
        cell_encoder=cell_encoder,
        hidden_dim=hidden_dim,
        num_context_layers=cfg['context']['num_context_layers'],
        context_num_heads=cfg['context']['context_num_heads'],
        dropout=dropout,
    )

    # Build evidence components
    graph_query = GraphQueryProjector(
        hidden_dim=hidden_dim,
        query_dim=cfg['graph_query']['hidden_dim'],
        dropout=dropout,
    )

    path_encoder = PathEncoder(
        hidden_dim=hidden_dim,
        num_targets=cfg['path_encoder']['num_targets'],
        num_pathways=cfg['path_encoder']['num_pathways'],
        num_mechanism_programs=cfg['path_encoder']['num_mechanism_programs'],
        dropout=dropout,
    )

    evidence_decoder = EvidenceDecoder(
        hidden_dim=hidden_dim,
        num_experts=cfg['evidence']['num_experts'],
        num_evidence_slots=cfg['evidence']['num_evidence_slots'],
        dropout=dropout,
        experts_per_type=cfg['evidence'].get('experts_per_type', 1),
    )

    evidence_encoder = EvidenceEncoder(
        hidden_dim=hidden_dim,
        num_layers=cfg['evidence_encoder']['num_layers'],
        num_heads=cfg['evidence_encoder']['num_heads'],
        mode=cfg['evidence_encoder']['type'],
        dropout=dropout,
    )

    # Preserve the initialization order across both phases. Pretraining
    # bypasses fusion on empty paths. Joint setup installs AdditiveFusion.
    fusion = GatedResidualFusion(
        hidden_dim=hidden_dim,
        dropout=dropout,
    )

    final_head = FinalPredictionHead(
        hidden_dim=hidden_dim,
        dropout=dropout,
    )

    # Assemble full model
    model = MechSyn(
        cmib=cmib,
        graph_query=graph_query,
        path_encoder=path_encoder,
        evidence_decoder=evidence_decoder,
        evidence_encoder=evidence_encoder,
        fusion=fusion,
        final_head=final_head,
        path_bank=path_bank,
    )

    return model
