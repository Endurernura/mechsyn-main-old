"""Drug and cell encoders for fixed feature vectors."""
from torch import nn


class DrugEncoder(nn.Module):
    def __init__(self, gnn_dim, func_dim, morgan_dim, hidden_dim, dropout):
        super().__init__()
        self.hidden_dim = hidden_dim

        def project(width):
            return nn.Sequential(nn.Linear(width, hidden_dim), nn.LayerNorm(hidden_dim))

        self.gnn_proj = project(gnn_dim)
        self.func_proj = project(func_dim)
        self.morgan_mlp = nn.Sequential(
            nn.Linear(morgan_dim, 512), nn.LayerNorm(512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, hidden_dim), nn.LayerNorm(hidden_dim))
        self.fusion = project(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, drug_gnn, drug_func, drug_morgan, modality_mask=None):
        views = [self.gnn_proj(drug_gnn), self.func_proj(drug_func), self.morgan_mlp(drug_morgan)]
        if modality_mask is not None:
            views = [v * modality_mask[:, i:i+1].float() for i, v in enumerate(views)]
        return self.dropout(self.fusion(views[0] + views[1] + views[2]))


class CellEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, dropout):
        super().__init__()
        self.hidden_dim = hidden_dim
        width = 2 * hidden_dim
        self.feature_proj = nn.Sequential(
            nn.Linear(input_dim, width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(width, hidden_dim), nn.LayerNorm(hidden_dim))
        block = nn.TransformerEncoderLayer(hidden_dim, 4, width, dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(block, 2)
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, expression, modality_mask=None):
        token = self.feature_proj(expression)
        if modality_mask is not None:
            token = token * modality_mask.unsqueeze(-1).float()
        encoded = self.transformer(token.unsqueeze(1))
        return self.dropout(self.out_norm(encoded.squeeze(1)))
