"""Fit candidates using only the training graph and split-local validation labels."""

from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .engine import predict_model, seed_all
from .evaluation import metrics
from .graph import GraphIndex
from .model import ModelConfig, TriadGRN
from .retrieval import rank_context


def build_rows(data, plan, candidates, *, training):
    """Reuse sorted prefixes. At most one minibatch of real legs can be masked."""
    extra = plan.batch_size if training else 0
    limits = {
        "SP": max(c.k_target for c in candidates) + extra,
        "SR": max(c.k_tf for c in candidates) + extra,
    }
    # A query cannot have more real legs than there are distinct third nodes.
    limits = {k: min(v, len(data.genes)) for k, v in limits.items()}
    return rank_context(data, limits)


def setup(data, plan, candidate, rows, device):
    seed_all(plan.seed)
    config = ModelConfig(
        input_dim=data.x.shape[1],
        node_dim=plan.node_dim,
        edge_dim=plan.edge_dim,
        heads=plan.heads,
        layers=plan.layers,
        dropout=plan.dropout,
    )
    model = TriadGRN(config).to(device)
    index = GraphIndex(
        len(data.genes),
        data.pairs,
        data.context_ids,
        soft_channels=("SP", "SR"),
        precomputed_soft=rows,
        k_soft_p=candidate.k_target,
        k_soft_r=candidate.k_tf,
    )
    x = torch.as_tensor(data.x, dtype=torch.float32, device=device)
    return model, index, x


def fit(data, plan, candidate, rows, device, output: Path):
    """Keep the earliest checkpoint attaining the highest validation AUROC."""
    if set(data.split_ids) != {"train", "val"}:
        raise ValueError("Model selection requires development data only")
    model, index, x = setup(data, plan, candidate, rows, device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=candidate.lr, weight_decay=plan.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, plan.lr_step, gamma=plan.lr_gamma)
    criterion = torch.nn.BCEWithLogitsLoss()
    train_ids, context = data.split_ids["train"], data.context_ids
    val_ids = data.split_ids["val"]
    best = None
    history = []
    for epoch in range(1, plan.epochs + 1):
        model.train()
        order = np.random.default_rng(plan.seed + epoch).permutation(train_ids)
        total = 0.0
        for start in range(0, len(order), plan.batch_size):
            ids = order[start : start + plan.batch_size]
            graph = index.batch(ids, training=True, device=device)
            labels = torch.as_tensor(data.labels[ids], dtype=torch.float32, device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x, graph), labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), plan.grad_clip, error_if_nonfinite=True
            )
            optimizer.step()
            total += loss.item() * len(ids)
        probability = predict_model(model, x, index, val_ids, device, plan.eval_batch_size)
        val = metrics(data.labels[val_ids], probability)
        row = {
            "epoch": epoch,
            "loss": total / len(order),
            "validation": val,
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        if best is None or val["auroc"] > best["validation"]["auroc"]:
            best = row
            torch.save(model.state_dict(), output / "weights.pt")
        scheduler.step()
        if epoch - best["epoch"] >= plan.patience:
            break
    return {
        "candidate": asdict(candidate),
        "best": best,
        "history": history,
        "supervised_edges": len(train_ids),
        "observed_positive_edges": len(context),
    }
