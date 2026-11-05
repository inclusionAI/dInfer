"""Explicit extension point for confidence operators after the shared MAP DP.

Register before creating requests. A factory(runtime, lease, storage) returns
a bound operator with bind(lease), capture(lease, scores, selected, invalid),
and device tensors values[H] (FP32) and status (int32). Capture only enqueues
work; the runtime owns preparation, Graph caching, publication and receipts.
Additional owned buffers can declare storage_bytes for the shared cache budget.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class PreparedScores:
    """Read-only borrowed FP32 scores and their GPU validity receipt.

    Consume before the workspace prepares another batch. Mutating these tensors
    invalidates the receipt's contract; ordinary tensors use full validation.
    """
    values: object
    invalid: object
    _owner: object
    _epoch: int

    def validate(self, scores):
        if self._epoch != self._owner.epoch or scores is not self.values:
            raise ValueError('prepared score receipt is stale or belongs to another tensor')


class NativeScoreWorkspace:
    """Shared model-output conversion, reused for every canvas/round of a request."""
    def __init__(self, template):
        import torch
        from .strategy_runtime import load_strategy_native
        self.native = load_strategy_native()
        self.values = torch.empty(template.shape,device=template.device,dtype=torch.float32)
        self.invalid = torch.empty(template.shape[0],device=template.device,dtype=torch.int32)
        self.epoch = 0

    def prepare(self, raw_scores):
        self.native.prepare_native_scores(raw_scores,self.values,self.invalid)
        self.epoch += 1
        return PreparedScores(self.values,self.invalid,self,self.epoch)


class _PosteriorOperator:
    def __init__(self, runtime, lease, storage):
        self.context = runtime._posterior_context(lease, storage)
        self.values, self.status = self.context.values, self.context.status
        self.borrowed_source = runtime.borrowed_scores

    def bind(self, lease):
        self.context.bind(lease)

    def capture(self, lease, scores, selected, invalid):
        if self.borrowed_source:self.context.launch(lease,scores,True,invalid,True)
        else:self.context.launch(lease,scores,True,invalid)


_CONFIDENCE_OPERATORS = {'posterior': _PosteriorOperator}


def register_map_confidence(name, factory):
    """Install one backend operator without modifying model adapters or MAP.

    The operator supplies finite ranking values and status 1 on success,
    -1 for no accepting mass, or a lower negative code for invalid input.
    The existing native controller preserves the model's write quota and uses
    stable descending confidence/ascending position order. A different witness
    objective or commit rule remains a different algorithm, not this extension.
    """
    if not isinstance(name, str) or not name or name == 'model' or name in _CONFIDENCE_OPERATORS:
        raise ValueError('confidence operator name must be new and nonempty')
    if not callable(factory):
        raise TypeError('confidence operator factory must be callable')
    _CONFIDENCE_OPERATORS[name] = factory


def confidence_factory(name):
    try:
        return _CONFIDENCE_OPERATORS[name]
    except KeyError:
        raise NotImplementedError(f'no native MAP confidence operator registered for {name!r}') from None
