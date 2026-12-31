"""TriadGRN: the fixed two-role Soft-P/Soft-R architecture."""

import math
from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class ModelConfig:
    input_dim: int
    node_dim: int = 64
    edge_dim: int = 128
    heads: int = 4
    layers: int = 2
    dropout: float = 0.15


def mlp(d_in, hidden, d_out, dropout):
    return nn.Sequential(
        nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, d_out)
    )


def pair_features(a, b):
    return torch.cat((a, b, a * b, a - b), dim=-1)


def symmetric_features(a, b):
    return torch.cat((a + b, (a - b).abs(), a * b), dim=-1)


def segment_softmax(logits, groups, n_groups):
    """Stable softmax independently for every owner edge and head."""
    indices = groups[:, None].expand_as(logits)
    maximum = torch.full(
        (n_groups, logits.shape[1]), -torch.inf, device=logits.device, dtype=logits.dtype
    )
    maximum.scatter_reduce_(0, indices, logits.detach(), reduce="amax", include_self=True)
    exponent = torch.exp(logits - maximum[groups])
    denominator = torch.zeros_like(maximum).index_add(0, groups, exponent)
    return exponent / denominator[groups].clamp_min(torch.finfo(exponent.dtype).tiny)


class SoftTriadAttention(nn.Module):
    """One Soft-P or Soft-R attention channel."""

    def __init__(self, edge_dim, node_dim, heads, dropout, channel):
        super().__init__()
        if channel not in ("SP", "SR"):
            raise ValueError(channel)
        self.channel = channel
        self.heads = heads
        self.dk = edge_dim // heads
        self.relation = mlp(3 * node_dim, 2 * edge_dim, edge_dim, dropout)
        self.q = nn.Linear(edge_dim, edge_dim, bias=False)
        self.k = nn.Linear(edge_dim, edge_dim, bias=False)
        self.k_relation = nn.Linear(edge_dim, edge_dim, bias=False)
        self.v = nn.Linear(edge_dim, edge_dim, bias=False)
        self.gate = nn.Linear(edge_dim, heads, bias=False)

    def relation_token(self, tf, target, pairs, owner, third):
        source, destination = pairs[owner].unbind(1)
        if self.channel == "SP":
            relation = symmetric_features(target[third], target[destination])
        else:
            relation = symmetric_features(tf[source], tf[third])
        return self.relation(relation)

    def forward(self, tf, target, edge, pairs, rows):
        if not len(rows):
            return torch.zeros_like(edge)
        owner, real_leg, third = rows[:, 0], rows[:, 1], rows[:, 2]
        relation = self.relation_token(tf, target, pairs, owner, third)
        query = self.q(edge[owner]).reshape(-1, self.heads, self.dk)
        key = (self.k(edge[real_leg]) + self.k_relation(relation)) / math.sqrt(2.0)
        key = key.reshape(-1, self.heads, self.dk)
        value = self.v(edge[real_leg]).reshape(-1, self.heads, self.dk)
        logits = (query * key).sum(-1) / math.sqrt(self.dk)
        weight = segment_softmax(logits, owner, len(edge))
        weight = weight * torch.sigmoid(self.gate(relation))
        return torch.zeros_like(edge).index_add(0, owner, (weight[..., None] * value).flatten(1))


class SoftMessages(nn.Module):
    """Soft-P/R channels followed by the fixed unbiased linear fusion."""

    def __init__(self, cfg):
        super().__init__()
        edge_dim = cfg.edge_dim
        self.channels = nn.ModuleDict(
            {
                name: SoftTriadAttention(edge_dim, cfg.node_dim, cfg.heads, cfg.dropout, name)
                for name in ("SP", "SR")
            }
        )
        self.fuse = nn.Linear(2 * edge_dim, edge_dim, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, tf, target, edge, graph):
        messages = []
        for name in ("SP", "SR"):
            message = self.channels[name](tf, target, edge, graph.pairs, graph.soft_motifs[name])
            messages.append(message)
        return self.drop(self.fuse(torch.cat(messages, dim=-1)))


class TriadBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.soft = SoftMessages(cfg)

    def forward(self, tf, target, edge, graph):
        return edge + self.soft(tf, target, edge, graph)


class GRNLayer(nn.Module):
    """One canonical N -> T -> F layer."""

    def __init__(self, cfg):
        super().__init__()
        node_dim, edge_dim, dropout = (cfg.node_dim, cfg.edge_dim, cfg.dropout)
        self.g_tf = mlp(edge_dim, edge_dim, node_dim, dropout)
        self.g_target = mlp(edge_dim, edge_dim, node_dim, dropout)
        self.f_tf = mlp(2 * node_dim, 2 * node_dim, node_dim, dropout)
        self.f_target = mlp(2 * node_dim, 2 * node_dim, node_dim, dropout)
        self.tf_norm = nn.LayerNorm(node_dim)
        self.target_norm = nn.LayerNorm(node_dim)
        self.edge_ffn_norm = nn.LayerNorm(edge_dim)
        self.edge_ffn = mlp(edge_dim, 2 * edge_dim, edge_dim, dropout)

    def node_update(self, tf, target, edge, graph):
        context = graph.context_local
        if len(context):
            source, destination = graph.pairs[context].unbind(1)
            sum_tf = edge.new_zeros((graph.n_nodes, edge.shape[1])).index_add(
                0, source, edge[context]
            )
            sum_target = edge.new_zeros((graph.n_nodes, edge.shape[1])).index_add(
                0, destination, edge[context]
            )
        else:
            sum_tf = edge.new_zeros((graph.n_nodes, edge.shape[1]))
            sum_target = edge.new_zeros((graph.n_nodes, edge.shape[1]))
        tf = self.tf_norm(tf + self.f_tf(torch.cat((tf, self.g_tf(sum_tf)), dim=-1)))
        target = self.target_norm(
            target + self.f_target(torch.cat((target, self.g_target(sum_target)), dim=-1))
        )
        return tf, target

    def edge_ffn_update(self, edge):
        return edge + self.edge_ffn(self.edge_ffn_norm(edge))


class TriadGRN(nn.Module):
    """Two-role GRN predictor with the fixed final architecture."""

    def __init__(self, cfg):
        super().__init__()
        if (
            min(cfg.layers, cfg.heads, cfg.edge_dim, cfg.node_dim, cfg.input_dim) < 1
            or cfg.edge_dim % cfg.heads
        ):
            raise ValueError("Invalid layers/head dimensions")
        self.cfg = cfg
        node_dim, edge_dim, dropout = (cfg.node_dim, cfg.edge_dim, cfg.dropout)
        self.tf_encoder = nn.Sequential(
            mlp(cfg.input_dim, 2 * node_dim, node_dim, dropout), nn.LayerNorm(node_dim)
        )
        self.target_encoder = nn.Sequential(
            mlp(cfg.input_dim, 2 * node_dim, node_dim, dropout), nn.LayerNorm(node_dim)
        )
        self.edge_encoder = mlp(4 * node_dim, 2 * edge_dim, edge_dim, dropout)
        self.layers = nn.ModuleList([GRNLayer(cfg) for _ in range(cfg.layers)])
        self.triad = nn.ModuleList([TriadBlock(cfg) for _ in range(cfg.layers)])
        self.predictor = mlp(edge_dim, node_dim, 1, dropout)

    def initial_states(self, x, graph):
        tf = self.tf_encoder(x)
        target = self.target_encoder(x)
        source, destination = graph.pairs.unbind(1)
        edge = self.edge_encoder(pair_features(tf[source], target[destination]))
        return tf, target, edge

    def forward(self, x, graph, return_states=False):
        tf, target, edge = self.initial_states(x, graph)
        for number, layer in enumerate(self.layers):
            tf, target = layer.node_update(tf, target, edge, graph)
            edge = self.triad[number](tf, target, edge, graph)
            edge = layer.edge_ffn_update(edge)
        logits = self.predictor(edge[graph.query_local]).squeeze(-1)
        if return_states:
            return logits, tf, target, edge
        return logits
