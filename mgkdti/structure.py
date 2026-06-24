import torch
import torch.nn as nn


class GatedFusion(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.gate = nn.Linear(hidden_dim * 3, hidden_dim)
        self.candidate = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, original, local_update, cross_update):
        z = torch.sigmoid(self.gate(torch.cat([original, local_update, cross_update], dim=-1)))
        proposal = torch.tanh(self.candidate(torch.cat([local_update, cross_update], dim=-1)))
        return (1 - z) * original + z * proposal


class DenseConvLayer(nn.Module):
    def __init__(self, in_channels, mid_channels, growth_rate, groups, pad=7):
        super().__init__()
        self.conv1 = nn.Conv1d(
            in_channels,
            mid_channels,
            kernel_size=2 * pad + 1,
            stride=1,
            groups=groups,
            padding=pad,
            bias=False,
        )
        self.conv2 = nn.Conv1d(
            mid_channels,
            growth_rate,
            kernel_size=2 * pad + 1,
            stride=1,
            groups=groups,
            padding=pad,
            bias=False,
        )
        self.bn2 = nn.BatchNorm1d(mid_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        h = self.relu(x)
        h = self.conv1(h)
        h = self.bn2(h)
        h = self.relu(h)
        h = self.conv2(h)
        return torch.cat([x, h], 1)


class ProteinConvEncoder(nn.Module):
    def __init__(self, in_channels, out_channels, growth_rate, layers, groups, pad1=15, pad2=7):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.conv_in = nn.Conv1d(
            in_channels,
            in_channels,
            kernel_size=pad1 * 2 + 1,
            stride=1,
            padding=pad1,
            bias=False,
        )
        self.dense_layers = nn.ModuleList(
            [
                DenseConvLayer(
                    in_channels + growth_rate * i,
                    in_channels + (growth_rate // 2) * i,
                    growth_rate,
                    groups,
                    pad2,
                )
                for i in range(layers)
            ]
        )
        self.conv_out = nn.Conv1d(
            in_channels + growth_rate * layers,
            out_channels,
            kernel_size=pad1 * 2 + 1,
            stride=1,
            padding=pad1,
            bias=False,
        )

    def forward(self, x):
        x = self.conv_in(x)
        for layer in self.dense_layers:
            x = layer(x)
        x = self.relu(x)
        x = self.conv_out(x)
        return self.relu(x)


class StructureEncoder(nn.Module):
    def __init__(self, layers, device, hidden_dim=75, max_nodes=1300):
        super().__init__()
        self.device = device
        self.layers = layers
        self.max_nodes = max_nodes

        self.protein_embedding = nn.Embedding(26, hidden_dim)
        self.drug_proj = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(layers)])
        self.protein_proj = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(layers)])
        self.depthwise_protein = nn.ModuleList(
            [
                nn.Conv1d(
                    hidden_dim,
                    hidden_dim,
                    kernel_size=3,
                    padding=1,
                    groups=hidden_dim,
                    bias=False,
                )
                for _ in range(layers)
            ]
        )
        self.protein_conv = ProteinConvEncoder(hidden_dim, hidden_dim, 15, 5, groups=1)

        self.bn_a = nn.ModuleList([nn.BatchNorm1d(hidden_dim) for _ in range(layers)])
        self.bn_b = nn.ModuleList([nn.BatchNorm1d(hidden_dim) for _ in range(layers)])
        self.bn_c = nn.ModuleList([nn.BatchNorm1d(hidden_dim) for _ in range(layers)])
        self.bn_d = nn.ModuleList([nn.BatchNorm1d(hidden_dim) for _ in range(layers)])

        self.gelu = nn.GELU()
        self.softmax_1 = nn.Softmax(-1)
        self.softmax_2 = nn.Softmax(-1)
        self.protein_gate = GatedFusion(hidden_dim)
        self.drug_gate = GatedFusion(hidden_dim)

    def normalize_adjacency(self, adjacency):
        batch_size, node_count, _ = adjacency.shape
        eye = torch.eye(node_count, device=adjacency.device).unsqueeze(0).expand(
            batch_size, -1, -1
        )
        adjacency = adjacency + eye
        degree = adjacency.sum(dim=-1)
        degree_inv_sqrt = torch.pow(degree, -0.5)
        degree_inv_sqrt = torch.where(
            torch.isinf(degree_inv_sqrt),
            torch.zeros_like(degree_inv_sqrt),
            degree_inv_sqrt,
        )
        return degree_inv_sqrt.unsqueeze(-1) * adjacency * degree_inv_sqrt.unsqueeze(-2)

    def forward(self, atom_features, adjacency, protein_tokens):
        protein_features = self.protein_embedding(protein_tokens.long().to(self.device))
        protein_features = self.protein_conv(protein_features.permute(0, 2, 1)).permute(0, 2, 1)

        norm_adjacency = self.normalize_adjacency(adjacency)
        drug_features = atom_features

        for i in range(self.layers):
            drug_state = self.gelu(self.drug_proj[i](drug_features))
            protein_state = self.gelu(self.protein_proj[i](protein_features))

            protein_local = self.bn_a[i](
                self.depthwise_protein[i](protein_state.permute(0, 2, 1))
            ).permute(0, 2, 1)
            protein_to_drug = torch.matmul(protein_features, drug_features.permute(0, 2, 1))
            protein_cross = self.bn_b[i](
                torch.matmul(self.softmax_1(protein_to_drug), drug_state).permute(0, 2, 1)
            ).permute(0, 2, 1)

            drug_local = self.bn_c[i](torch.matmul(norm_adjacency, drug_state).permute(0, 2, 1))
            drug_local = drug_local.permute(0, 2, 1)
            drug_to_protein = torch.matmul(drug_features, protein_features.permute(0, 2, 1))
            drug_cross = self.bn_d[i](
                torch.matmul(self.softmax_2(drug_to_protein), protein_state).permute(0, 2, 1)
            ).permute(0, 2, 1)

            protein_features = self.protein_gate(protein_features, protein_local, protein_cross)
            drug_features = self.drug_gate(drug_features, drug_local, drug_cross)

        pair_features = torch.cat((protein_features, drug_features), dim=1)
        batch_size, length, dim = pair_features.shape
        if length >= self.max_nodes:
            return pair_features[:, : self.max_nodes, :]

        padded = torch.zeros((batch_size, self.max_nodes, dim), device=self.device)
        padded[:, :length, :] = pair_features
        return padded
