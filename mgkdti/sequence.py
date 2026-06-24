import torch
import torch.nn as nn
import torch.nn.functional as F


def silu(x):
    return x * torch.sigmoid(x)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x, z):
        x = x * silu(z)
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class Mamba2(nn.Module):
    def __init__(
        self,
        d_model,
        n_layer=24,
        d_state=128,
        d_conv=4,
        expand=2,
        headdim=64,
        chunk_size=64,
    ):
        super().__init__()
        self.n_layer = n_layer
        self.d_state = d_state
        self.headdim = headdim
        self.chunk_size = chunk_size

        self.d_inner = expand * d_model
        assert self.d_inner % self.headdim == 0
        self.nheads = self.d_inner // self.headdim

        d_in_proj = 2 * self.d_inner + 2 * self.d_state + self.nheads
        self.in_proj = nn.Linear(d_model, d_in_proj, bias=False)

        conv_dim = self.d_inner + 2 * d_state
        self.conv1d = nn.Conv1d(
            conv_dim, conv_dim, d_conv, groups=conv_dim, padding=d_conv - 1
        )
        self.dt_bias = nn.Parameter(torch.empty(self.nheads))
        self.A_log = nn.Parameter(torch.empty(self.nheads))
        self.D = nn.Parameter(torch.empty(self.nheads))
        self.norm = RMSNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, tokens):
        A = -torch.exp(self.A_log)
        zxbcdt = self.in_proj(tokens)

        z, xBC, dt = torch.split(
            zxbcdt,
            [self.d_inner, self.d_inner + 2 * self.d_state, self.nheads],
            dim=-1,
        )
        dt = F.softplus(dt + self.dt_bias)

        xBC = silu(
            self.conv1d(xBC.transpose(1, 2)).transpose(1, 2)[:, : tokens.shape[1], :]
        )
        x, B, C = torch.split(xBC, [self.d_inner, self.d_state, self.d_state], dim=-1)

        batch, seq_len, hidden = x.shape
        heads = hidden // self.headdim
        x = x.reshape(batch, seq_len, heads, self.headdim)

        y = self.ssd(x * dt.unsqueeze(-1), A * dt, B.unsqueeze(2), C.unsqueeze(2))
        y = y + x * self.D.unsqueeze(-1)

        batch, seq_len, heads, head_dim = y.shape
        y = y.reshape(batch, seq_len, heads * head_dim)
        y = self.norm(y, z)
        return self.out_proj(y)

    def segsum(self, x):
        width = x.size(-1)
        x = x[..., None].repeat(1, 1, 1, 1, width)
        mask = torch.tril(torch.ones(width, width, dtype=torch.bool, device=x.device), diagonal=-1)
        x = x.masked_fill(~mask, 0)
        x_segsum = torch.cumsum(x, dim=-2)
        mask = torch.tril(torch.ones(width, width, dtype=torch.bool, device=x.device), diagonal=0)
        return x_segsum.masked_fill(~mask, -torch.inf)

    def ssd(self, x, A, B, C):
        chunk = self.chunk_size
        x = x.reshape(x.shape[0], x.shape[1] // chunk, chunk, x.shape[2], x.shape[3])
        B = B.reshape(B.shape[0], B.shape[1] // chunk, chunk, B.shape[2], B.shape[3])
        C = C.reshape(C.shape[0], C.shape[1] // chunk, chunk, C.shape[2], C.shape[3])
        A = A.reshape(A.shape[0], A.shape[1] // chunk, chunk, A.shape[2]).permute(0, 3, 1, 2)
        A_cumsum = torch.cumsum(A, dim=-1)

        L = torch.exp(self.segsum(A))
        Y_diag = torch.einsum("bclhn, bcshn, bhcls, bcshp -> bclhp", C, B, L, x)

        decay_states = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum)
        states = torch.einsum("bclhn, bhcl, bclhp -> bchpn", B, decay_states, x)

        initial_states = torch.zeros_like(states[:, :1])
        states = torch.cat([initial_states, states], dim=1)

        decay_chunk = torch.exp(self.segsum(F.pad(A_cumsum[:, :, :, -1], (1, 0))))[0]
        states = torch.einsum("bhzc, bchpn -> bzhpn", decay_chunk, states)[:, :-1]

        state_decay_out = torch.exp(A_cumsum)
        Y_off = torch.einsum("bclhn, bchpn, bhcl -> bclhp", C, states, state_decay_out)
        Y = Y_diag + Y_off
        return Y.reshape(Y.shape[0], Y.shape[1] * Y.shape[2], Y.shape[3], Y.shape[4])


class MambaLayer(nn.Module):
    def __init__(self, d_model, **kwargs):
        super().__init__()
        self.block = Mamba2(d_model, **kwargs)

    def forward(self, x):
        return self.block(x)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, embed_size, heads):
        super().__init__()
        self.embed_size = embed_size
        self.heads = heads
        self.head_dim = embed_size // heads
        assert self.head_dim * heads == embed_size

        self.values = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.keys = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.queries = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.fc_out = nn.Linear(heads * self.head_dim, embed_size)

    def forward(self, values, keys, queries, mask=None):
        batch = queries.shape[0]
        value_len, key_len, query_len = values.shape[1], keys.shape[1], queries.shape[1]

        values = values.reshape(batch, value_len, self.heads, self.head_dim)
        keys = keys.reshape(batch, key_len, self.heads, self.head_dim)
        queries = queries.reshape(batch, query_len, self.heads, self.head_dim)

        values = self.values(values)
        keys = self.keys(keys)
        queries = self.queries(queries)

        energy = torch.einsum("nqhd,nkhd->nhqk", [queries, keys])
        attention = torch.softmax(energy / (self.embed_size ** 0.5), dim=3)

        out = torch.einsum("nhql,nlhd->nqhd", [attention, values])
        out = out.reshape(batch, query_len, self.heads * self.head_dim)
        return self.fc_out(out)


class MambaFormerBlock(nn.Module):
    def __init__(self, embed_size, heads, dropout):
        super().__init__()
        self.attention = MultiHeadSelfAttention(embed_size, heads)
        self.norm1 = nn.LayerNorm(embed_size)
        self.norm2 = nn.LayerNorm(embed_size)
        self.mamba = MambaLayer(64, chunk_size=50)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        attention = self.attention(x, x, x, mask)
        x = self.dropout(self.norm1(attention + x))
        forward = self.mamba(x)
        return self.dropout(self.norm2(forward + x))


class SequenceEncoder(nn.Module):
    def __init__(
        self,
        vocab_size,
        out_dim,
        max_length,
        embed_size=64,
        num_layers=1,
        heads=8,
        dropout=0.1,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.position_embedding = nn.Embedding(max_length, embed_size)
        self.layers = nn.ModuleList(
            [MambaFormerBlock(embed_size, heads, dropout) for _ in range(num_layers)]
        )
        self.dropout = nn.Dropout(dropout)
        self.projection = nn.Linear(embed_size, out_dim)
        self.first_mamba = MambaLayer(64, chunk_size=50)

    def forward(self, token_ids):
        x = self.dropout(self.embedding(token_ids))
        x = x + self.first_mamba(x)
        for layer in self.layers:
            x = layer(x)
        return self.projection(x)
