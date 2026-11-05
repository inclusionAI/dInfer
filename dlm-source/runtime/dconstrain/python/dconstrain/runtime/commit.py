"""Explicit sampling policies over an already chosen, source-aligned path.

Refreshing a projection changes the transfer set, not the MAP score or its
confidence. These references are shared by CPU adapters and CUDA tests.
"""


def refresh_positions(positions, selected, proposal, *, ignored_positions=(), masked_positions=()):
    """Commit corrections first; recompute the other proposals next forward.

    Masked corrections can be staged as editable conditioning context even
    below the ordinary confidence threshold. Other candidates are deferred;
    this never changes their model probabilities or claims semantic certainty.
    Ignored corrections (e.g. a protocol counter) do not trigger refresh alone.
    """
    positions = tuple(positions)
    candidates = sorted(set(positions) | set(masked_positions))
    corrections = tuple(p for p in candidates if selected[p] != proposal[p])
    refresh = any(p not in ignored_positions for p in corrections) and any(
        selected[p] == proposal[p] for p in positions
    )
    return corrections if refresh else positions


def progress_delete_mask(kinds):
    """Retain token DELETE and holes that can shift a real editable token."""
    last_token = max((i for i, kind in enumerate(kinds) if kind == 1), default=-1)
    return tuple(kind == 1 or (kind == 2 and i < last_token) for i, kind in enumerate(kinds))
