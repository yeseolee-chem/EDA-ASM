"""IMP3 arm EQ (docs/specs/IMP3.md 7): GNN3 with the message-passing layers replaced by direction-aware (PaiNN-style)
layers. Everything else is the GNN3 network: atom embedding, read-out (masked sum | attention pool | projected global
features), pair head and the antisymmetric pair formula f(a, b) = 1/2 [h(r_a, r_b) - h(r_b, r_a)].

Atom state = scalars s_i (W) and vectors v_i (W x 3), v^0 = 0. Messages travel only along the bond graph of the TS
(edge type 1 covalent, 2 forming; no distance cutoff graph). With u_ij = (x_j - x_i) / (|x_j - x_i| + 1e-12) and
e_ij = Embedding(type_ij) + MLP(RBF32(d_ij)) (one per layer, as in GNN3):

    message   x_ij = phi(s_j) * omega(e_ij) -> (x^s, x^vv, x^vs)
              s_i += sum_j A_ij x^s_ij ;  v_i += sum_j A_ij [x^vv_ij * v_j + x^vs_ij * u_ij]
    update    n_i = sqrt(sum_xyz (V v_i)^2 + 1e-8) ;  (a^vv, a^sv, a^ss) = MLP([s_i | n_i])
              v_i += a^vv * (U v_i) ;  s_i = LayerNorm(s_i + a^sv <U v_i, V v_i> + a^ss)

Scalars are invariant and vectors equivariant under every rotation, reflection and translation of the coordinates
(only inner products and norms reach the scalars), which gate EQ-1 checks numerically. The sums over bonded neighbours
run over the edge list of each batch (index_add_), never over a dense [r, N, N, W, 3] tensor. Padded atoms are kept
at s = 0, v = 0 after every layer. The scalar LayerNorm is GNN3's (PaiNN has none): DECISIONS.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import im_common as C  # noqa: E402

C.import_gnn3()
from gnn3 import constants as K  # noqa: E402
from gnn3.model import GNNPairModel, masked_sum, radial_basis  # noqa: E402


def bond_edges(positions: torch.Tensor, atom_mask: torch.Tensor, edge_types: torch.Tensor) -> dict:
    """The directed bond list of a padded batch.

    Parameters
    ----------
    positions : tensor [r, N, 3] (angstrom);  atom_mask : [r, N] bool;  edge_types : [r, N, N] long

    Returns
    -------
    dict
        source / target : [E] long flat atom indices (b * N + j, b * N + i) of every bonded ordered pair (i, j) of real
        atoms; distance [E]; unit [E, 3] = (x_j - x_i) / (d + 1e-12); type [E] long; mask [r * N] bool; n_atoms N.
    """
    n_reactions, n_atoms = atom_mask.shape
    adjacency = (edge_types > 0) & atom_mask.unsqueeze(2) & atom_mask.unsqueeze(1)
    batch_index, i, j = adjacency.nonzero(as_tuple=True)
    difference = positions[batch_index, j] - positions[batch_index, i]
    distance = torch.sqrt((difference ** 2).sum(-1))
    return dict(source=batch_index * n_atoms + j, target=batch_index * n_atoms + i, distance=distance,
                unit=difference / (distance + 1e-12).unsqueeze(-1), type=edge_types[batch_index, i, j],
                mask=atom_mask.reshape(-1), n_atoms=n_atoms)


class EquivariantMessageLayer(nn.Module):
    """One PaiNN-style message + update step on the TS bond graph (spec 7-2)."""

    def __init__(self, width: int, n_radial_basis: int, max_distance_angstrom: float, dropout: float):
        super().__init__()
        self.width, self.n_radial_basis, self.max_distance_angstrom = width, n_radial_basis, max_distance_angstrom
        self.edge_type_embedding = nn.Embedding(K.N_EDGE_TYPES, width)
        self.edge_distance_mlp = nn.Sequential(nn.Linear(n_radial_basis, width), nn.SiLU(), nn.Linear(width, width))
        self.message_scalar = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3 * width))   # phi
        self.message_edge = nn.Linear(width, 3 * width)                                                       # omega
        self.vector_u = nn.Linear(width, width, bias=False)                                                   # U
        self.vector_v = nn.Linear(width, width, bias=False)                                                   # V
        self.update_mlp = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Dropout(dropout),
                                        nn.Linear(width, 3 * width))
        self.layer_norm = nn.LayerNorm(width)

    def forward(self, scalars: torch.Tensor, vectors: torch.Tensor, edges: dict):
        """scalars [r * N, W], vectors [r * N, W, 3] -> the same shapes."""
        width = self.width
        edge_vector = self.edge_type_embedding(edges["type"]) + self.edge_distance_mlp(
            radial_basis(edges["distance"], self.n_radial_basis, self.max_distance_angstrom))        # [E, W]
        message = self.message_scalar(scalars[edges["source"]]) * self.message_edge(edge_vector)      # [E, 3W]
        message_s, message_vv, message_vs = torch.split(message, width, dim=-1)
        message_v = message_vv.unsqueeze(-1) * vectors[edges["source"]] \
            + message_vs.unsqueeze(-1) * edges["unit"].unsqueeze(1)                                   # [E, W, 3]
        scalars = scalars + torch.zeros_like(scalars).index_add_(0, edges["target"], message_s)
        vectors = vectors + torch.zeros_like(vectors).index_add_(0, edges["target"], message_v)
        # update: the linear maps act on the W axis, the same weights for x, y and z
        u_vectors = self.vector_u(vectors.transpose(1, 2)).transpose(1, 2)                          # [n, W, 3]
        v_vectors = self.vector_v(vectors.transpose(1, 2)).transpose(1, 2)
        norm = torch.sqrt((v_vectors ** 2).sum(-1) + 1e-8)                                            # [n, W]
        gates = self.update_mlp(torch.cat([scalars, norm], -1))
        gate_vv, gate_sv, gate_ss = torch.split(gates, width, dim=-1)
        vectors = vectors + gate_vv.unsqueeze(-1) * u_vectors
        scalars = self.layer_norm(scalars + gate_sv * (u_vectors * v_vectors).sum(-1) + gate_ss)
        mask = edges["mask"].to(scalars.dtype)
        return scalars * mask.unsqueeze(-1), vectors * mask.unsqueeze(-1).unsqueeze(-1)


class EQPairModel(GNNPairModel):
    """GNN3 with equivariant message layers (same embedding, read-out, head and antisymmetric formula)."""

    def __init__(self, token_width: int, n_outputs: int, width: int = 64, n_layers: int = 4, n_global: int = 0,
                 n_radial_basis: int = K.N_RADIAL_BASIS,
                 max_distance_angstrom: float = K.RADIAL_BASIS_MAX_DISTANCE_ANGSTROM, dropout: float = K.DROPOUT):
        super().__init__(token_width, n_outputs, width=width, n_layers=0, n_global=n_global,
                         n_radial_basis=n_radial_basis, max_distance_angstrom=max_distance_angstrom, dropout=dropout)
        self.width = width
        self.message_layers = nn.ModuleList([EquivariantMessageLayer(width, n_radial_basis, max_distance_angstrom, dropout)
                                             for _ in range(n_layers)])

    def encode_reactions(self, batch: dict) -> torch.Tensor:
        """Reaction vectors r = [sum of atom scalars | attention pool of the scalars | projected global features]."""
        atom_mask = batch["atom_mask"]
        n_reactions, n_atoms = atom_mask.shape
        edges = bond_edges(batch["positions_angstrom"], atom_mask, batch["edge_types"])
        scalars = (self.atom_embedding(batch["atom_features"]) * atom_mask.unsqueeze(-1).to(batch["atom_features"].dtype))
        scalars = scalars.reshape(n_reactions * n_atoms, self.width)
        vectors = torch.zeros(n_reactions * n_atoms, self.width, 3, dtype=scalars.dtype, device=scalars.device)
        for layer in self.message_layers:
            scalars, vectors = layer(scalars, vectors, edges)
        node_states = scalars.reshape(n_reactions, n_atoms, self.width)
        parts = [masked_sum(node_states, atom_mask), self.attention_pool(node_states, atom_mask)]
        if self.global_projection is not None:
            parts.append(self.global_projection(batch["global_features"]))
        return torch.cat(parts, -1)


def build_model(cell: dict, token_width: int, n_global: int, n_outputs: int = len(K.TARGETS),
                dropout: float = K.DROPOUT) -> EQPairModel:
    """The EQ network of one grid cell (same signature as gnn3.model.build_model)."""
    return EQPairModel(token_width, n_outputs, width=int(cell["width"]), n_layers=int(cell["n_layers"]),
                       n_global=n_global, dropout=dropout)
