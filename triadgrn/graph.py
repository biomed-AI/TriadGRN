"""Build minibatches with positive query edges masked before top-K selection."""

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class GraphBatch:
    pairs: torch.Tensor
    query_local: torch.Tensor
    context_local: torch.Tensor
    soft_motifs: dict
    global_ids: np.ndarray
    context_global: np.ndarray
    n_nodes: int


class GraphIndex:
    """Training-positive context plus fixed Soft-P/R motif indices.

    Soft rows: (owner edge id, one real context edge id, k).
    Precomputed soft rows contain an expression-ranked candidate list for every
    owner. It may be complete or a validated prefix longer than the requested K.
    Strict masking is applied first and Top-K truncation second, so a masked real
    leg is refilled by the next valid candidate available in the cached prefix.
    """

    def __init__(
        self,
        n_nodes,
        pairs,
        context_ids,
        soft_channels=(),
        k_soft_p=16,
        k_soft_r=4,
        precomputed_soft=None,
    ):
        self.n = int(n_nodes)
        self.pairs = np.asarray(pairs, dtype=np.int64)
        self.context_ids = np.asarray(context_ids, dtype=np.int64)
        self.soft_channels = tuple(soft_channels)
        self.soft_limits = {"SP": int(k_soft_p), "SR": int(k_soft_r)}
        self.base_active = np.zeros(len(self.pairs), dtype=bool)
        self.base_active[self.context_ids] = True
        self.soft_rows = {}
        self.soft_offsets = {}
        if self.soft_channels:
            if precomputed_soft is None:
                raise ValueError("Soft channels require an expression cache")
            self.soft_rows = {
                channel: np.asarray(precomputed_soft[channel], dtype=np.int64).reshape(-1, 3)
                for channel in self.soft_channels
            }
            for channel, rows in self.soft_rows.items():
                if len(rows):
                    if (rows < 0).any():
                        raise ValueError(f"Negative id in {channel} cache")
                    if rows[:, 0].max() >= len(self.pairs):
                        raise ValueError(f"Owner id outside candidate set in {channel} cache")
                    if rows[:, 1].max() >= len(self.pairs):
                        raise ValueError(f"Real-leg id outside candidate set in {channel} cache")
                    if not self.base_active[rows[:, 1]].all():
                        raise ValueError("Candidate leg outside the training-positive graph")
                    if rows[:, 2].max() >= self.n:
                        raise ValueError(f"Third-node id outside graph in {channel} cache")
                    if np.any(rows[1:, 0] < rows[:-1, 0]):
                        raise ValueError(f"{channel} cache must be grouped by owner")
            for channel in self.soft_channels:
                counts = np.bincount(self.soft_rows[channel][:, 0], minlength=len(self.pairs))
                self.soft_offsets[channel] = np.concatenate(([0], np.cumsum(counts)))

    @staticmethod
    def _rows_for_owners(rows, offsets, owners):
        pieces = [rows[offsets[q] : offsets[q + 1]] for q in owners if offsets[q + 1] > offsets[q]]
        return np.vstack(pieces) if pieces else rows[:0]

    @staticmethod
    def _first_k_per_owner(rows, limit):
        """Keep the first K still-valid ranked rows for every global owner."""
        if not len(rows):
            return rows
        # Masking preserves owner order. Rank the surviving rows within each group.
        positions = np.arange(len(rows), dtype=np.int64)
        boundaries = np.empty(len(rows), dtype=bool)
        boundaries[0] = True
        boundaries[1:] = rows[1:, 0] != rows[:-1, 0]
        starts = np.where(boundaries, positions, 0)
        np.maximum.accumulate(starts, out=starts)
        return rows[(positions - starts) < limit]

    def batch(self, query_ids, training, device):
        query_ids = np.asarray(query_ids, dtype=np.int64)
        if len(np.unique(query_ids)) != len(query_ids):
            raise ValueError("Repeated query ids")
        active = self.base_active.copy()
        if training:
            active[query_ids] = False
        elif not training and active[query_ids].any():
            raise ValueError("Evaluation queries overlap known-positive context")
        ctx = np.flatnonzero(active)
        selected = np.concatenate((ctx, query_ids))
        motif_owners = np.unique(selected)
        context_map = np.full(len(self.pairs), -1, dtype=np.int64)
        query_map = np.full(len(self.pairs), -1, dtype=np.int64)
        context_map[ctx] = np.arange(len(ctx))
        query_map[query_ids] = len(ctx) + np.arange(len(query_ids))

        soft = {}
        for channel, rows in self.soft_rows.items():
            selected_rows = self._rows_for_owners(rows, self.soft_offsets[channel], motif_owners)
            selected_rows = selected_rows[active[selected_rows[:, 1]]]
            selected_rows = self._first_k_per_owner(selected_rows, self.soft_limits[channel])
            cr = selected_rows[context_map[selected_rows[:, 0]] >= 0]
            qr = selected_rows[query_map[selected_rows[:, 0]] >= 0]
            mapped_c = np.column_stack((context_map[cr[:, 0]], context_map[cr[:, 1]], cr[:, 2]))
            mapped_q = np.column_stack((query_map[qr[:, 0]], context_map[qr[:, 1]], qr[:, 2]))
            mapped = np.vstack((mapped_c, mapped_q))
            soft[channel] = torch.as_tensor(mapped, dtype=torch.long, device=device)

        pairs = self.pairs[selected]
        return GraphBatch(
            torch.as_tensor(pairs, dtype=torch.long, device=device),
            torch.arange(len(ctx), len(selected), device=device),
            torch.arange(len(ctx), device=device),
            soft,
            selected,
            ctx,
            self.n,
        )

    def statistics(self):
        return {
            "nodes": self.n,
            "candidates": len(self.pairs),
            "train_positive": len(self.context_ids),
            "soft_instances": {k: len(v) for k, v in self.soft_rows.items()},
            "soft_limits": dict(self.soft_limits),
        }

    def query_statistics(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        result = {"queries": len(ids), "context_positive_edges": len(self.context_ids)}
        for channel, rows in self.soft_rows.items():
            counts = np.bincount(rows[:, 0], minlength=len(self.pairs))[ids]
            counts = np.minimum(counts, self.soft_limits[channel])
            result[f"soft_{channel}_coverage"] = float((counts > 0).mean())
            result[f"soft_{channel}_mean"] = float(counts.mean())
            result[f"soft_{channel}_zero"] = float((counts == 0).mean())
        return result
