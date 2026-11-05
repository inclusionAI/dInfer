"""Dependency-free canonical encoding for immutable compiler keys."""

from __future__ import annotations

from dataclasses import fields, is_dataclass


def canonical_key_bytes(value: object) -> bytes:
    """Encode stable compiler keys without object identity or ``repr``."""

    if value is None:
        return b"N"
    if isinstance(value, bool):
        return b"B1" if value else b"B0"
    if isinstance(value, int):
        return b"I" + str(value).encode("ascii") + b";"
    if isinstance(value, str):
        data = value.encode("utf-8")
        return b"S" + len(data).to_bytes(8, "big") + data
    if isinstance(value, bytes):
        return b"Y" + len(value).to_bytes(8, "big") + value
    if isinstance(value, (tuple, frozenset)):
        encoded = [canonical_key_bytes(item) for item in value]
        if isinstance(value, frozenset):
            encoded.sort()
        tag = b"T" if isinstance(value, tuple) else b"F"
        return (
            tag
            + len(encoded).to_bytes(8, "big")
            + b"".join(len(item).to_bytes(8, "big") + item for item in encoded)
        )
    if is_dataclass(value) and not isinstance(value, type):
        type_name = (type(value).__module__ + "." + type(value).__qualname__).encode(
            "utf-8"
        )
        encoded_fields = []
        for descriptor in fields(value):
            name = descriptor.name.encode("utf-8")
            item = canonical_key_bytes(getattr(value, descriptor.name))
            encoded_fields.append(
                len(name).to_bytes(8, "big")
                + name
                + len(item).to_bytes(8, "big")
                + item
            )
        return (
            b"D"
            + len(type_name).to_bytes(8, "big")
            + type_name
            + len(encoded_fields).to_bytes(8, "big")
            + b"".join(encoded_fields)
        )
    raise TypeError(
        "adaptive parser configuration_key() must contain only stable "
        f"None/bool/int/str/bytes/tuple/frozenset values, got "
        f"{type(value).__name__}"
    )


__all__ = ["canonical_key_bytes"]
