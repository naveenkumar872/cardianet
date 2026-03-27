"""
Graph Neural Network module for spatial dependencies.
Models inter-lead correlations across the 12-lead ECG.
Outputs a 256-dimensional spatial vector.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphConvLayer(nn.Module):
    """Simple graph convolution layer (GCN-style)."""
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: node features (batch, num_nodes, in_features)
            adj: adjacency matrix (batch, num_nodes, num_nodes) or (num_nodes, num_nodes)
        """
        # Graph convolution: A @ X @ W
        if adj.dim() == 2:
            support = torch.matmul(adj.unsqueeze(0), x)
        else:
            support = torch.matmul(adj, x)
        return self.linear(support)


class LeadGNN(nn.Module):
    """
    GNN for modeling spatial dependencies between ECG leads.

    Each lead is a node. Edges represent anatomical/electrical
    proximity between lead positions.
    """
    def __init__(self, input_dim: int, hidden_channels: int = 128,
                 feature_dim: int = 256, num_layers: int = 3,
                 num_leads: int = 12, dropout: float = 0.1):
        super().__init__()
        self.num_leads = num_leads

        # Learnable lead-level feature extractor (per-lead CNN)
        self.lead_encoder = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(64),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten()
        )
        lead_feat_dim = 64

        # Learnable adjacency matrix (initialized with anatomical priors)
        self.adj_weight = nn.Parameter(torch.ones(num_leads, num_leads))
        self._init_adjacency()

        # GNN layers
        self.gnn_layers = nn.ModuleList()
        self.gnn_norms = nn.ModuleList()
        in_dim = lead_feat_dim
        for i in range(num_layers):
            out_dim = hidden_channels if i < num_layers - 1 else feature_dim
            self.gnn_layers.append(GraphConvLayer(in_dim, out_dim))
            self.gnn_norms.append(nn.LayerNorm(out_dim))
            in_dim = out_dim

        self.dropout = nn.Dropout(dropout)
        self.output_proj = nn.Linear(feature_dim, feature_dim)

    def _init_adjacency(self):
        """Initialize adjacency with anatomical ECG lead relationships."""
        # Leads: I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6
        # Limb leads (0-5) are more connected to each other
        # Precordial leads (6-11) are connected in sequence
        adj = torch.eye(self.num_leads) * 2.0
        # Limb lead connections
        limb = [0, 1, 2, 3, 4, 5]
        for i in limb:
            for j in limb:
                if i != j:
                    adj[i, j] = 0.5
        # Precordial lead sequential connections
        precordial = [6, 7, 8, 9, 10, 11]
        for i in range(len(precordial) - 1):
            adj[precordial[i], precordial[i + 1]] = 1.0
            adj[precordial[i + 1], precordial[i]] = 1.0
        # Cross connections between limb and precordial
        for i in limb:
            for j in precordial:
                adj[i, j] = 0.3
                adj[j, i] = 0.3

        self.adj_weight.data = adj

    def get_adjacency(self) -> torch.Tensor:
        """Get normalized adjacency matrix."""
        adj = torch.sigmoid(self.adj_weight)
        # Symmetric normalization: D^{-1/2} A D^{-1/2}
        deg = adj.sum(dim=-1)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        adj_norm = deg_inv_sqrt.unsqueeze(-1) * adj * deg_inv_sqrt.unsqueeze(-2)
        return adj_norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, num_leads, num_samples)

        Returns:
            Spatial vector: (batch, feature_dim)
        """
        batch_size = x.size(0)

        # Encode each lead independently
        lead_features = []
        for i in range(self.num_leads):
            lead_signal = x[:, i:i+1, :]  # (batch, 1, samples)
            feat = self.lead_encoder(lead_signal)  # (batch, lead_feat_dim)
            lead_features.append(feat)
        node_features = torch.stack(lead_features, dim=1)  # (batch, num_leads, lead_feat_dim)

        # Get adjacency
        adj = self.get_adjacency().to(x.device)

        # GNN message passing
        h = node_features
        for conv, norm in zip(self.gnn_layers, self.gnn_norms):
            h_new = conv(h, adj)
            h_new = norm(h_new)
            h_new = F.gelu(h_new)
            h_new = self.dropout(h_new)
            if h.size(-1) == h_new.size(-1):
                h = h + h_new  # residual
            else:
                h = h_new

        # Global graph pooling (mean over nodes)
        graph_feat = h.mean(dim=1)  # (batch, feature_dim)

        return self.output_proj(graph_feat)
