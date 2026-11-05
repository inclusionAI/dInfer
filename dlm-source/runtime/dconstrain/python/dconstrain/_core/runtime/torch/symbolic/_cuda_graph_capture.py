"""Known capture limitations are distinct from allocation and solver faults."""

from contextlib import contextmanager

import torch


class _CudaGraphCaptureUnavailable(RuntimeError):
    """A known capture limitation or the caller's explicit workspace budget."""


def _is_capture_unsupported(error: BaseException) -> bool:
    # Torch versions supported by this package have no dedicated capture error
    # type. Do not match generic 'capture', 'unsupported', or invalidated errors.
    return (
        isinstance(error, RuntimeError)
        and not isinstance(error, torch.cuda.OutOfMemoryError)
        and str(error).partition("\n")[0]
        == "CUDA error: operation not permitted when stream is capturing"
    )


@contextmanager
def capture_cuda_graph(graph, *, stream):
    # Callers warm up and synchronize their owned stream before capture. Avoid
    # torch.cuda.graph's process-wide GC and allocator cache flushes: other
    # frameworks may have live graphs whose storage must remain untouched.
    # The outer context also restores the stream if capture_end raises.
    with torch.cuda.stream(stream):
        body_error = None
        try:
            graph.capture_begin()
            try:
                try:
                    yield
                except BaseException as error:
                    body_error = error
                    raise
            finally:
                graph.capture_end()
        except BaseException as error:
            if body_error is not None and body_error is not error:
                if not _is_capture_unsupported(body_error):
                    # capture_end can mask the original OOM or solver failure.
                    raise body_error from error
                if (
                    not isinstance(error, RuntimeError)
                    or isinstance(error, torch.cuda.OutOfMemoryError)
                    or str(error).partition("\n")[0]
                    != "CUDA error: operation failed due to a previous error during capture"
                ):
                    # An independent cleanup failure is not a capability miss.
                    raise
                error = body_error
            if _is_capture_unsupported(error):
                raise _CudaGraphCaptureUnavailable(str(error)) from error
            raise
