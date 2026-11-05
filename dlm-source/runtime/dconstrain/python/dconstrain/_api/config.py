"""Public configuration. Compiler policy is independent of model policy."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class CompilerConfig:
    property_order: str = "any"
    depth: int = 8
    cpu_threads: int = 4
    semantic_loss: bool = False
    native_start_index: int = 0
    native_max_new_tokens: int = 2048

    def __post_init__(self):
        if type(self.native_start_index) is not int or self.native_start_index < 0:
            raise ValueError("native_start_index must be a nonnegative integer")
        if type(self.native_max_new_tokens) is not int or self.native_max_new_tokens < 1:
            raise ValueError("native_max_new_tokens must be a positive integer")
        if type(self.semantic_loss) is not bool:
            raise TypeError("semantic_loss must be bool")
        if self.property_order not in {"any", "schema"}:
            raise ValueError("property_order must be any or schema")
        for name in ("depth", "cpu_threads"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")

    def settings(self):
        return asdict(self)
