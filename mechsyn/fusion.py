import torch
from torch import nn


class AdditiveFusion(nn.Module):
    """Additive fusion: z_syn = LayerNorm(W_ctx·z_ctx + W_graph·z_graph).

    No gate scalar — graph_reliance is always 1.0 (or graph_available).
    """

    def __init__(self, hidden_dim, dropout):
        super().__init__()
        self.ctx_proj = nn.Linear(hidden_dim, hidden_dim)
        self.graph_proj = nn.Linear(hidden_dim, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, z_ctx, z_graph, graph_available=None):
        if graph_available is not None:
            z_graph = z_graph * graph_available.unsqueeze(-1).float()
        z_syn = self.layer_norm(
            self.dropout(self.ctx_proj(z_ctx)) + self.dropout(self.graph_proj(z_graph))
        )
        reliance = (
            graph_available.unsqueeze(-1).float()
            if graph_available is not None
            else torch.ones(z_ctx.shape[0], 1, device=z_ctx.device)
        )
        return z_syn, reliance


def _mix_instance(instance, mixin):
    original = instance.__class__
    instance.__class__ = type(
        f"{mixin.__name__}{original.__name__}",
        (mixin, original),
        {},
    )


def configure(model, cfg):
    model.fusion = AdditiveFusion(cfg["hidden_dim"], cfg["dropout"])
    return model
