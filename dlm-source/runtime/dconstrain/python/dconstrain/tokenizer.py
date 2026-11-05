"""Framework-independent tokenizer data and owned DLM byte vocabulary."""

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class TokenizerData:
    """Decoded token bytes and explicit model/control-domain metadata.

    This type does not import or depend on a tokenizer framework. Containers
    are snapshotted at construction; compilation validates IDs and bytes.
    ``source_info`` is an optional opaque reference returned to the caller by
    CompiledGrammar.tokenizer_info. It never participates in compilation or
    cache identity, and is never inspected or modified by DConstrain.
    """

    decoded_vocab: tuple[bytes, ...]
    vocab_size: int
    stop_token_ids: tuple[int, ...]
    special_token_ids: tuple[int, ...] = ()
    source_info: object = field(default=None, compare=False, repr=False)

    def __post_init__(self):
        for name in ("decoded_vocab", "stop_token_ids", "special_token_ids"):
            object.__setattr__(self, name, tuple(getattr(self, name)))


def _token_ids(values, vocab_size, name):
    values = tuple(values)
    if any(type(token) is not int or not 0 <= token < vocab_size for token in values):
        raise ValueError(f"{name} must contain in-vocabulary integer token IDs")
    return tuple(dict.fromkeys(values))


@dataclass(frozen=True, slots=True)
class _TokenizerInput:
    info: object
    vocab_size: int
    pieces: tuple[tuple[int, bytes], ...]
    stop_token_ids: tuple[int, ...]
    control_token_ids: tuple[int, ...]

    @classmethod
    def from_info(cls, info, control_token_ids=()):
        if not isinstance(info, TokenizerData):
            raise TypeError("tokenizer_info must be a dconstrain.TokenizerData")
        size = info.vocab_size
        if type(size) is not int or size <= 0:
            raise ValueError("tokenizer vocab_size must be positive")
        stops = _token_ids(info.stop_token_ids, size, "stop_token_ids")
        if not stops:
            raise ValueError("DLM decoding requires at least one explicit stop token")
        controls = _token_ids(control_token_ids, size, "control_token_ids")
        if set(stops).intersection(controls):
            raise ValueError("stop tokens and DLM control tokens must be disjoint")
        special = _token_ids(info.special_token_ids, size, "special_token_ids")
        excluded = set(stops).union(controls, special)
        decoded = info.decoded_vocab
        if len(decoded) > size:
            raise ValueError("decoded vocabulary exceeds the model vocabulary size")
        pieces = []
        for token, value in enumerate(decoded):
            if not isinstance(value, bytes):
                raise TypeError("TokenizerData.decoded_vocab must contain bytes")
            if token not in excluded and value:
                pieces.append((token, value))
        if not pieces:
            raise ValueError("DLM tokenizer contains no ordinary byte tokens")
        # Never blank or mutate the caller's tokenizer data. DLM edit controls
        # are excluded only from this independently owned ordinary vocabulary.
        return cls(info, size, tuple(pieces), stops, controls)
