# Adapted from the GGS predictor implementation at commit 033c543:
# https://github.com/kirjner/GGS/blob/033c543c44aa76655e4868bb71e5713c962401ea/ggs/models/predictors.py

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


ALPHABET = "ARNDCQEGHILKMFPSTWYV"


def encode(sequences: list[str]) -> torch.Tensor:
    index = {residue: position for position, residue in enumerate(ALPHABET)}
    return torch.tensor([[index[residue] for residue in sequence] for sequence in sequences])


class LengthMaxPool1D(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.layer = nn.Linear(in_dim, out_dim)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return torch.max(F.relu(self.layer(values)), dim=1)[0]


class BaseCNN(nn.Module):
    def __init__(
        self,
        n_tokens: int = 20,
        kernel_size: int = 5,
        input_size: int = 256,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.encoder = nn.Conv1d(n_tokens, input_size, kernel_size=kernel_size)
        self.embedding = LengthMaxPool1D(
            in_dim=input_size,
            out_dim=input_size * 2,
        )
        self.decoder = nn.Linear(input_size * 2, 1)
        self.n_tokens = n_tokens
        self.dropout = nn.Dropout(dropout)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        values = F.one_hot(values.long(), num_classes=self.n_tokens)
        values = values.permute(0, 2, 1).float()
        values = self.encoder(values).permute(0, 2, 1)
        values = self.dropout(values)
        return self.decoder(self.embedding(values)).squeeze(1)
