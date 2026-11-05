"""Native availability and public score contracts after boundary consolidation."""

import numpy as np
import pytest
import torch


def test_optional_extension_distinguishes_missing_and_broken(tmp_path, monkeypatch):
    from dconstrain._core.native.extensions import load_optional_extension

    variable = "DCONSTRAIN_TEST_EXTENSION"
    monkeypatch.delenv(variable, raising=False)
    assert load_optional_extension("_nonexistent_audit_extension", variable) is None
    broken = tmp_path / "broken.py"
    broken.write_text("raise ModuleNotFoundError('missing dependency', name='audit_dependency')\n")
    monkeypatch.setenv(variable, str(broken))
    with pytest.raises(ModuleNotFoundError, match="missing dependency"):
        load_optional_extension("_nonexistent_audit_extension", variable)


def test_numpy_reference_remains_available_without_native_extension(monkeypatch):
    from dconstrain._core.native import packed_rows

    rows = np.array([[3, 1], [0, 5], [3, 1], [0, 4]], dtype=np.uint32)
    expected = packed_rows.canonicalize_u32_rows(rows)
    monkeypatch.setattr(packed_rows, "_native_module", None)
    actual = packed_rows.canonicalize_u32_rows(rows)
    assert all(np.array_equal(a, b) for a, b in zip(expected, actual, strict=True))


@pytest.mark.parametrize("method", ["solve", "prepare_sampling", "minimize_semantic_loss"])
@pytest.mark.parametrize(
    "scores", [None, torch.zeros(2), torch.zeros(1, 2, dtype=torch.long), torch.zeros(1, 3)]
)
def test_public_score_boundary_rejects_before_request(method, scores):
    from dconstrain.decoder import BlockDecoder

    class Request:
        def __getattr__(self, name):
            pytest.fail("malformed public scores reached the internal request")

    decoder = object.__new__(BlockDecoder)
    decoder._vocab_size = 2
    decoder._request = Request()
    extra = (torch.zeros(1, dtype=torch.long),) if method == "minimize_semantic_loss" else ()
    with pytest.raises((TypeError, ValueError)):
        getattr(decoder, method)(scores, *extra)
