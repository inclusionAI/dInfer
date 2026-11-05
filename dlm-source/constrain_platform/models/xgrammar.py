"""Reuse XGrammar's native HF loops and generic ModelAdapter/Sampler protocols."""

import json
from dataclasses import replace
from time import perf_counter

from ..contracts import Generation


def _generator(seed, device):
    if seed is None:
        return None
    import torch

    return torch.Generator(device=device).manual_seed(seed)


def _prompt(case, encoder):
    if isinstance(case.prompt, str):
        if encoder is None:
            raise ValueError("text prompts require the model's explicit prompt encoder")
        return encoder(case.prompt)
    return list(case.prompt)


def _validate_prompt(case, encoder):
    if isinstance(case.prompt, str) and encoder is None:
        raise ValueError("text prompts require the model's explicit prompt encoder")


def _collect(codec, token_ids, completed, *, trace, metrics, details):
    tokens = tuple(token_ids)
    text, value, error = "", None, None
    controls = set(codec.special_token_ids) | set(codec.control_token_ids) | set(codec.stop_token_ids)
    content_tokens = sum(token not in controls for token in tokens)
    try:
        decoded = codec.decode(tokens, require_stop=completed)
        text = decoded.text()
        content_tokens = len(decoded.content_token_ids)
        protocol = dict(valid=completed, has_eos=decoded.terminated)
    except Exception as failure:
        error = repr(failure)
        protocol = dict(valid=False, error=error)
    if error is None:
        try:
            value = json.loads(text, parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)))
        except Exception as failure:
            error = repr(failure)
    return Generation(
        True,
        tokens,
        text,
        value,
        error,
        protocol,
        trace,
        dict(metrics, content_tokens=content_tokens, returned_tokens=len(tokens)),
        details,
    )


class _GrammarDriver:
    """One validation/preparation path; concrete adapters own only generation."""

    _allow_native = False

    def __init__(self, name, model, compiler, codec, config, *, device, prompt_encoder):
        self.name, self.model, self.compiler, self.codec, self.config = name, model, compiler, codec, config
        self.device, self.prompt_encoder = device, prompt_encoder

    def validate(self, case, strategy):
        if case.output_format != "json" or (not strategy.constrained and not self._allow_native):
            raise ValueError("this model driver requires JSON and a supported constrained/native strategy")
        _validate_prompt(case, self.prompt_encoder)
        if strategy.constrained:
            from xgrammar.dlm.algorithm import device_type, resolve_sampler

            sampler = resolve_sampler(strategy.algorithm)
            if device_type(self.device) not in sampler.info.devices:
                raise ValueError("sampler does not support the selected device")
            replace(self.config, algorithm=strategy.algorithm)

    def prepare(self, case, strategy, context):
        started = perf_counter()
        grammar = self.compiler.compile_json_schema(case.schema) if strategy.constrained else None
        preparation = perf_counter() - started
        prompt = _prompt(case, self.prompt_encoder)
        config = replace(self.config, algorithm=strategy.algorithm) if strategy.constrained else self.config
        return self._request_type(self, grammar, prompt, config, strategy.seed, preparation)

    def finish(self):
        return None  # Model lifetime belongs to the caller; each decoder closes in our DLM extension.


class _GrammarRequest:
    def __init__(self, driver, grammar, prompt, config, seed, preparation):
        self.driver, self.grammar, self.prompt, self.config = driver, grammar, prompt, config
        self.generator = _generator(seed, driver.device)
        self.preparation = preparation
        self.calls = []


class NativeHFDriver(_GrammarDriver):
    """LLaDA-8B/Dream use their existing native scheduling, logits and RNG rules."""

    _allow_native = True

    def __init__(
        self,
        backbone,
        model,
        compiler,
        codec,
        config,
        *,
        mask_token_id,
        device="cpu",
        prompt_encoder=None,
        model_forward=None,
    ):
        from xgrammar.dlm.models import get_backbone

        self.backbone = get_backbone(backbone)
        if self.backbone.family not in ("llada1", "dream"):
            raise ValueError("this driver uses the existing LLaDA-8B or Dream native HF entry")
        self._generate = self.backbone.entrypoint()
        super().__init__(
            self.backbone.name, model, compiler, codec, config, device=device, prompt_encoder=prompt_encoder
        )
        if type(mask_token_id) is not int or mask_token_id not in codec.control_token_ids:
            raise ValueError("mask_token_id must be an explicit excluded codec control")
        self.mask_token_id = mask_token_id
        self.model_forward = model_forward
        self._request_type = _HFRequest


class _HFRequest(_GrammarRequest):
    def forward(self, *args, **kwargs):
        # Observe the native entry's exact call; do not duplicate model-family
        # conventions here (LLaDA kwargs and Dream positional arguments differ).
        tape = kwargs["input_ids"] if "input_ids" in kwargs else args[0]
        self.calls.append(list(tape.shape))
        driver = self.driver
        target = driver.model if driver.model_forward is None else driver.model_forward
        return target(*args, **kwargs)

    __call__ = forward

    def generate(self):
        driver = self.driver
        return driver._generate(
            self,
            self.prompt,
            compiled_grammar=self.grammar,
            config=self.config,
            mask_token_id=driver.mask_token_id,
            stop_token_ids=driver.codec.stop_token_ids,
            device=driver.device,
            generator=self.generator,
            model_forward=None if driver.model_forward is None else self.forward,
        )

    def collect(self, result):
        return _collect(
            self.driver.codec,
            result.token_ids,
            result.completed,
            trace=dict(forward_shapes=self.calls, blocks=result.blocks, forwards=result.forwards),
            metrics=dict(forwards=result.forwards, blocks=result.blocks, compile_seconds=self.preparation),
            details=dict(stats=result.decoder_diagnostics),
        )


class XGrammarDriver(_GrammarDriver):
    """Any public ModelAdapter plus any public Sampler, using the existing controller.

    This generic acceptance schedule is explicit. It does not claim equivalence
    to a checkpoint's native schedule; NativeHFDriver preserves those schedules.
    """

    def __init__(self, name, model, compiler, codec, config, *, device="cpu", prompt_encoder=None):
        if config.mask_token_id not in codec.control_token_ids:
            raise ValueError("mask_token_id must be an explicit excluded codec control")
        super().__init__(name, model, compiler, codec, config, device=device, prompt_encoder=prompt_encoder)
        self._request_type = _GenericRequest


class _GenericRequest(_GrammarRequest):
    def forward(self, canvas, prefix, step, block_index):
        self.calls.append(
            dict(shape=list(canvas.shape), prefix_length=prefix.numel(), step=step, block=block_index)
        )
        return self.driver.model.forward(canvas, prefix, step, block_index)

    def generate(self):
        result = self.grammar.generate(
            self, self.config, prefix=self.prompt, device=self.driver.device, generator=self.generator
        )
        # Materialize the returned IDs inside the timer, as the native HF loops
        # already do. An asynchronous device result must not undercount latency.
        return result, result.tokens.tolist()

    def collect(self, response):
        result, token_ids = response
        return _collect(
            self.driver.codec,
            token_ids,
            result.complete,
            trace=dict(forwards=self.calls, blocks=result.blocks, steps=result.steps),
            metrics=dict(forwards=len(self.calls), blocks=result.blocks, compile_seconds=self.preparation),
            details=dict(stats=dict(complete=result.complete, reason=result.reason, steps=result.steps)),
        )
