"""Stable selection by caller-owned coordinates, independent of dataset format."""


def select_items(items, indices, *, key):
    items = tuple(items)
    indices = tuple(indices)
    lookup = {key(item): item for item in items}
    if len(lookup) != len(items):
        raise ValueError("duplicate input indices")
    if len(indices) != len(set(indices)) or any(index not in lookup for index in indices):
        raise ValueError("requested case missing or duplicated")
    return [lookup[index] for index in indices]
