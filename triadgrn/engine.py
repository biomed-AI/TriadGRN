"""Training reproducibility and evaluation of directed edges."""

import random

import numpy as np
import torch


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


@torch.no_grad()
def predict_model(model, x, index, ids, device, batch_size):
    model.eval()
    predictions = []
    for start in range(0, len(ids), batch_size):
        batch_ids = ids[start : start + batch_size]
        graph = index.batch(batch_ids, training=False, device=device)
        predictions.append(model(x, graph).sigmoid().cpu().numpy())
    return np.concatenate(predictions)
