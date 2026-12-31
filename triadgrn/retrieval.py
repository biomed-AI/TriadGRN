"""Reusable similarity-ranked Soft-P/R candidate caches."""

import numpy as np

def _normalize(array):
    array = np.asarray(array, dtype=np.float32)
    return array / np.maximum(np.linalg.norm(array, axis=1, keepdims=True), 1e-8)


def _bounded_storage(pair_count, limit):
    if limit is None:
        return None
    if limit < 1:
        raise ValueError("Expression-cache limits must be positive")
    return np.empty((pair_count * limit, 3), dtype=np.int32)


def rank_context(data, candidate_limits=None):
    """Order eligible candidates by expression similarity or fixed randomness.

    ``candidate_limits`` optionally keeps a bounded ranked prefix per owner.
    This is exact for evaluation Top-K whenever the requested K does not exceed
    the prefix. During strict-mask training, removed query-positive real legs
    are refilled from the remaining cached prefix.
    """
    candidate_limits = candidate_limits or {"SP": None, "SR": None}
    limits = {channel: candidate_limits.get(channel) for channel in ("SP", "SR")}
    expression = _normalize(data.x)
    outgoing = [dict() for _ in data.genes]
    incoming = [dict() for _ in data.genes]
    for edge_id in data.context_ids:
        source, destination = map(int, data.pairs[edge_id])
        outgoing[source][destination] = int(edge_id)
        incoming[destination][source] = int(edge_id)

    rows = {}
    cursors = {"SP": 0, "SR": 0}
    for channel, neighbors in (("SP", outgoing), ("SR", incoming)):
        if limits[channel] is not None:
            limits[channel] = min(limits[channel], max(1, max(map(len, neighbors))))
        bounded_rows = _bounded_storage(len(data.pairs), limits[channel])
        rows[channel] = [] if bounded_rows is None else bounded_rows
    for query_id, (source, destination) in enumerate(data.pairs):
        source, destination = int(source), int(destination)
        soft_p = [
            (float(expression[third] @ expression[destination]), int(third), int(edge_id))
            for third, edge_id in outgoing[source].items()
            if third not in (source, destination)
        ]
        soft_r = [
            (float(expression[source] @ expression[third]), int(third), int(edge_id))
            for third, edge_id in incoming[destination].items()
            if third not in (source, destination)
        ]
        soft_p.sort(key=lambda item: (-item[0], item[1], item[2]))
        soft_r.sort(key=lambda item: (-item[0], item[1], item[2]))
        for channel, ranked in (("SP", soft_p), ("SR", soft_r)):
            limit = limits[channel]
            selected = ranked if limit is None else ranked[:limit]
            if limit is None:
                for _, third, edge_id in selected:
                    rows[channel].append((query_id, edge_id, third))
            elif selected:
                start = cursors[channel]
                stop = start + len(selected)
                rows[channel][start:stop, 0] = query_id
                rows[channel][start:stop, 1] = [item[2] for item in selected]
                rows[channel][start:stop, 2] = [item[1] for item in selected]
                cursors[channel] = stop
    return {
        channel: (
            np.asarray(values, dtype=np.int64).reshape(-1, 3)
            if limits[channel] is None
            else values[: cursors[channel]].copy()
        )
        for channel, values in rows.items()
    }
