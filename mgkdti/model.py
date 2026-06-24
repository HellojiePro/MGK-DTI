import torch
import torch.nn as nn
import torch.nn.functional as F

from .kan import KAN
from .sequence import SequenceEncoder
from .structure import StructureEncoder


class InteractionHead(nn.Module):
    def __init__(self, hidden_dim, classes=2, layers=3):
        super().__init__()
        self.convs = nn.ModuleList(
            [nn.Conv1d(hidden_dim, hidden_dim, kernel_size=7, padding=3) for _ in range(layers)]
        )
        self.linears = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(layers)])
        self.down = nn.Linear(hidden_dim, 128)
        self.out = nn.Linear(128, classes)
        self.layers = layers
        self.act = nn.ReLU()

    def forward(self, pair_features):
        x = pair_features.permute(0, 2, 1)
        for i in range(self.layers):
            x = self.act(self.convs[i](x)) + x
        x = x.permute(0, 2, 1)
        x = torch.mean(x, dim=1)
        for i in range(self.layers):
            x = self.act(self.linears[i](x))
        latent = self.down(x)
        logits = self.out(latent)
        return logits, latent


class MGKDTI(nn.Module):
    def __init__(self, device, gnn_layers=3, seq_dim=256, struct_dim=75, dropout=0.05):
        super().__init__()
        self.device = device

        self.structure = StructureEncoder(gnn_layers, device=device, hidden_dim=struct_dim)
        self.drug_sequence = SequenceEncoder(vocab_size=65, out_dim=seq_dim, max_length=100)
        self.protein_sequence = SequenceEncoder(vocab_size=26, out_dim=seq_dim, max_length=1000)

        self.sequence_head = InteractionHead(seq_dim, classes=2, layers=3)
        self.structure_head = InteractionHead(struct_dim, classes=2, layers=3)
        self.classifier = KAN(
            layers_hidden=[256, 64, 2],
            grid_size=5,
            spline_order=3,
            scale_noise=0.1,
            scale_base=1.0,
            scale_spline=1.0,
        )
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, batch):
        drug_tokens, atom_features, adjacency, protein_tokens = batch[:4]

        drug_seq = self.drug_sequence(drug_tokens)
        protein_seq = self.protein_sequence(protein_tokens)
        sequence_pair = torch.cat((protein_seq, drug_seq), dim=1)

        structure_pair = self.structure(atom_features, adjacency, protein_tokens)

        seq_logits, seq_latent = self.sequence_head(sequence_pair)
        struct_logits, struct_latent = self.structure_head(structure_pair)
        merged = torch.cat([seq_latent, struct_latent], dim=1)
        logits = self.classifier(merged)

        return logits, seq_logits, struct_logits, seq_latent, struct_latent, merged

    def training_loss(self, batch):
        labels = batch[-1].squeeze(-1).long().to(self.device)
        logits, seq_logits, struct_logits, _, _, _ = self.forward(batch)
        loss_main = F.cross_entropy(logits, labels)
        loss_seq = F.cross_entropy(seq_logits, labels)
        loss_struct = F.cross_entropy(struct_logits, labels)
        return loss_main + loss_seq + 1.25 * loss_struct

    @torch.no_grad()
    def predict_proba(self, batch):
        labels = batch[-1].squeeze(-1).long().to(self.device)
        logits, seq_logits, struct_logits, _, _, _ = self.forward(batch)
        scores = F.softmax(logits * 0.4 + seq_logits * 0.35 + struct_logits * 0.25, dim=1)
        return labels, scores
