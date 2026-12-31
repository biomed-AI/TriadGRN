"""Validate the full search plan before fitting any model."""

import math
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Candidate:
    k_target: int
    k_tf: int
    lr: float

    def __post_init__(self):
        for k in (self.k_target, self.k_tf):
            if type(k) is not int or k < 1:
                raise ValueError("Both K values must be positive integers")
        if type(self.lr) not in (float, int) or not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("Learning rate must be finite and positive")


@dataclass(frozen=True)
class Plan:
    dataset: str
    samples: list[str]
    candidates: list[Candidate]
    seed: int = 42
    epochs: int = 60
    patience: int = 15
    batch_size: int = 256
    eval_batch_size: int = 2048
    weight_decay: float = 1e-4
    lr_step: int = 10
    lr_gamma: float = 0.5
    grad_clip: float = 5.0
    node_dim: int = 64
    edge_dim: int = 128
    heads: int = 4
    layers: int = 2
    dropout: float = 0.15

    @classmethod
    def parse(cls, config):
        return cls(**{**config, "candidates": [Candidate(**row) for row in config["candidates"]]})

    def __post_init__(self):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", self.dataset):
            raise ValueError("Expected a dataset name, not a path")
        if (
            not isinstance(self.samples, list)
            or not self.samples
            or any(not re.fullmatch(r"sample[1-5]", name) for name in self.samples)
            or len(set(self.samples)) != len(self.samples)
        ):
            raise ValueError("Specify distinct split names from sample1 to sample5")
        if not self.candidates or len(set(self.candidates)) != len(self.candidates):
            raise ValueError("Specify a nonempty list of unique candidates")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an unsigned 32-bit integer")
        for name in (
            "epochs",
            "patience",
            "batch_size",
            "eval_batch_size",
            "lr_step",
            "node_dim",
            "edge_dim",
            "heads",
            "layers",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.edge_dim % self.heads:
            raise ValueError("edge_dim must be divisible by heads")
        for number in (self.grad_clip, self.weight_decay, self.dropout, self.lr_gamma):
            if type(number) not in (float, int) or not math.isfinite(number):
                raise ValueError("Plan requires finite numeric parameters")
        if (
            not 0 <= self.dropout < 1
            or self.grad_clip <= 0
            or self.weight_decay < 0
            or not 0 < self.lr_gamma <= 1
        ):
            raise ValueError("Invalid dropout, grad_clip, weight_decay or lr_gamma")
