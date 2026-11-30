"""ABL3 models (docs/specs/ABL3.md 4): the GNN3 encoder with the heads of the arms, and the SumBarrier output wrapper.

Every model offers ``encode_reactions(batch) -> r`` and ``pair_output(vec_a, vec_b) -> [n, n_out]`` (U-7) besides the usual
``forward(batch, index_a, index_b)``. All builders take ``(cell, token_width, n_global, n_outputs, dropout)``; the arm
decides the real number of outputs (3, or 4 for Y4): ``n_outputs`` from the trainer is the number of target columns.

    AntisymmetricGNN   GNNPairModel + pair_output; f(a, b) = 1/2 [h(r_a, r_b) - h(r_b, r_a)]          B0 .. Y3, A (n_global 0), A0G (0 layers)
    GlobalOnly         r = Linear(182 -> W)(global), head make_mlp(2W, 2W, n_out, ...), antisymmetric   G
    PlainGNN           f(a, b) = h(r_a, r_b) (no antisymmetric formula)                                   PLAIN, PLAINFLIP
    DiffGNN            f(a, b) = g(r_a) - g(r_b), g = make_mlp(3W, 2W, n_out, ...)                       DIFF
    SumBarrier         wraps a 3-output model; 4th column = sum_c o_c s_c / s_4 (standardised units)   every arm but Y4
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ab_common as C  # noqa: E402

C.import_gnn3()
from gnn3 import constants as K  # noqa: E402
from gnn3.model import GNNPairModel, make_mlp  # noqa: E402


class AntisymmetricGNN(GNNPairModel):
    """GNN3's network with the pair head exposed as ``pair_output`` (same numbers as GNNPairModel.forward)."""

    def pair_output(self, vector_a: torch.Tensor, vector_b: torch.Tensor) -> torch.Tensor:
        return 0.5 * (self.pair_head(torch.cat([vector_a, vector_b], -1)) - self.pair_head(torch.cat([vector_b, vector_a], -1)))

    def forward(self, batch: dict, index_a: torch.Tensor, index_b: torch.Tensor) -> torch.Tensor:
        vectors = self.encode_reactions(batch)
        return self.pair_output(vectors[index_a], vectors[index_b])


class PlainGNN(AntisymmetricGNN):
    """The same encoder and head without the antisymmetric formula: f(a, b) = h(r_a, r_b) (PLAIN, PLAINFLIP)."""

    def pair_output(self, vector_a: torch.Tensor, vector_b: torch.Tensor) -> torch.Tensor:
        return self.pair_head(torch.cat([vector_a, vector_b], -1))


class DiffGNN(AntisymmetricGNN):
    """A score per reaction, the pair = the difference: f(a, b) = g(r_a) - g(r_b), g = make_mlp(3W, 2W, n_out) (DIFF)."""

    def __init__(self, token_width: int, n_outputs: int, width: int = 64, n_layers: int = 4, n_global: int = 0,
                 dropout: float = K.DROPOUT):
        super().__init__(token_width, n_outputs, width=width, n_layers=n_layers, n_global=n_global, dropout=dropout)
        reaction_width = 2 * width + (width if n_global else 0)
        self.pair_head = make_mlp(reaction_width, 2 * width, n_outputs, dropout, n_hidden_layers=2)      # g

    def pair_output(self, vector_a: torch.Tensor, vector_b: torch.Tensor) -> torch.Tensor:
        return self.pair_head(vector_a) - self.pair_head(vector_b)


class GlobalOnly(nn.Module):
    """r = Linear(182 -> W)(global features) only; head make_mlp(2W, 2W, n_out, dropout, 2); antisymmetric formula (G)."""

    def __init__(self, n_global: int, n_outputs: int, width: int, dropout: float):
        super().__init__()
        self.global_projection = nn.Linear(n_global, width)
        self.pair_head = make_mlp(2 * width, 2 * width, n_outputs, dropout, n_hidden_layers=2)

    def encode_reactions(self, batch: dict) -> torch.Tensor:
        return self.global_projection(batch["global_features"])

    def pair_output(self, vector_a: torch.Tensor, vector_b: torch.Tensor) -> torch.Tensor:
        return 0.5 * (self.pair_head(torch.cat([vector_a, vector_b], -1)) - self.pair_head(torch.cat([vector_b, vector_a], -1)))

    def forward(self, batch: dict, index_a: torch.Tensor, index_b: torch.Tensor) -> torch.Tensor:
        vectors = self.encode_reactions(batch)
        return self.pair_output(vectors[index_a], vectors[index_b])


class SumBarrier(nn.Module):
    """Output wrapper (4-1): the inner model gives o = (strain, inter, solv) in standardised units; the 4th column is
    sum_c o_c s_c / s_4 with the kcal/mol target scale s (buffer, filled by ``set_target_scale``, U-4). Linear in o, so
    the inner model's antisymmetry carries over exactly. Forward before ``set_target_scale`` raises (C-3)."""

    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner
        # float64 so that the exact kcal/mol scale survives a later .double() (self-test C-3); append_sum casts it to the
        # output dtype, so float32 training is unchanged
        self.register_buffer("target_scale", torch.zeros(4, dtype=torch.float64))
        self.register_buffer("scale_set", torch.zeros(1, dtype=torch.uint8))

    def set_target_scale(self, scale) -> None:
        scale = torch.as_tensor(scale, dtype=self.target_scale.dtype, device=self.target_scale.device)
        if scale.shape != (4,) or not torch.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError(f"target scale must be 4 positive numbers, got {scale}")
        self.target_scale.copy_(scale)
        self.scale_set.fill_(1)

    def append_sum(self, output: torch.Tensor) -> torch.Tensor:
        if int(self.scale_set.item()) != 1:
            raise RuntimeError("SumBarrier: set_target_scale was not called before the forward pass")
        scale = self.target_scale.to(output.dtype)
        fourth = (output * scale[:3]).sum(-1, keepdim=True) / scale[3]
        return torch.cat([output, fourth], -1)

    def encode_reactions(self, batch: dict) -> torch.Tensor:
        return self.inner.encode_reactions(batch)

    def pair_output(self, vector_a: torch.Tensor, vector_b: torch.Tensor) -> torch.Tensor:
        return self.append_sum(self.inner.pair_output(vector_a, vector_b))

    def forward(self, batch: dict, index_a: torch.Tensor, index_b: torch.Tensor) -> torch.Tensor:
        return self.append_sum(self.inner(batch, index_a, index_b))


def inner_model(kind: str, cell: dict, token_width: int, n_global: int, dropout: float) -> nn.Module:
    """The inner model of an arm (4-2). kind: gnn (3 outputs), gnn4 (4 outputs), global, a0g, atoms, plain, diff."""
    width, n_layers = int(cell["width"]), int(cell["n_layers"])
    if kind == "gnn":
        return AntisymmetricGNN(token_width, 3, width=width, n_layers=n_layers, n_global=n_global, dropout=dropout)
    if kind == "gnn4":
        return AntisymmetricGNN(token_width, 4, width=width, n_layers=n_layers, n_global=n_global, dropout=dropout)
    if kind == "global":
        return GlobalOnly(n_global, 3, width, dropout)
    if kind == "a0g":
        return AntisymmetricGNN(token_width, 3, width=width, n_layers=0, n_global=n_global, dropout=dropout)
    if kind == "atoms":
        return AntisymmetricGNN(token_width, 3, width=width, n_layers=n_layers, n_global=0, dropout=dropout)
    if kind == "plain":
        return PlainGNN(token_width, 3, width=width, n_layers=n_layers, n_global=n_global, dropout=dropout)
    if kind == "diff":
        return DiffGNN(token_width, 3, width=width, n_layers=n_layers, n_global=n_global, dropout=dropout)
    raise ValueError(kind)


def builder_for(arm: str):
    """callable(cell, token_width, n_global, n_outputs, dropout) -> model of ``arm`` (SumBarrier-wrapped unless Y4)."""
    config = C.ARM_CONFIG[arm]

    def build(cell: dict, token_width: int, n_global: int, n_outputs: int = len(K.TARGETS), dropout: float = K.DROPOUT):
        inner = inner_model(config["inner"], cell, token_width, n_global, dropout)
        return SumBarrier(inner) if config["sum"] else inner
    build.__name__ = f"build_{arm}"
    return build


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
