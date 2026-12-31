"""Verify context masking and the two distinct retrieval channels."""

import numpy as np
import pytest
import torch

from triadgrn.graph import GraphIndex
from triadgrn.model import segment_softmax


def test_mask_before_truncation_and_separate_k():
    # Query 0 removes its own positive leg. Owner 1 must refill with leg 2.
    pairs = [[0, 2], [0, 3], [0, 4], [1, 3], [2, 3], [0, 1]]
    ranked = {"SP": [[1, 0, 2], [1, 2, 4]], "SR": [[1, 3, 1], [1, 4, 2]]}
    idx = GraphIndex(5, pairs, np.arange(5), ("SP", "SR"), 1, 2, ranked)
    batch = idx.batch([0, 1], training=True, device="cpu")
    assert batch.context_global.tolist() == [2, 3, 4]
    assert batch.soft_motifs["SP"].tolist() == [[4, 0, 4]]
    assert batch.soft_motifs["SR"].tolist() == [[4, 1, 1], [4, 2, 2]]
    with pytest.raises(ValueError, match="overlap"):
        idx.batch([1], training=False, device="cpu")
    with pytest.raises(ValueError, match="outside the training"):
        GraphIndex(5, pairs, np.arange(5), ("SP",), 1, 1, {"SP": [[1, 5, 1]]})


def test_segment_softmax_normalization_and_gradients():
    logits = torch.tensor([[0.1, 1.0], [2.0, 1.0], [1000.0, -1000.0]], requires_grad=True)
    groups = torch.tensor([0, 0, 2])
    values = segment_softmax(logits, groups, 3)
    torch.testing.assert_close(values[:2].sum(0), torch.ones(2))
    torch.testing.assert_close(values[2], torch.ones(2))
    values[0].sum().backward()
    assert torch.isfinite(logits.grad).all()
