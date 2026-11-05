"""BLOCK-owned probability-semiring consumption of a native planner ticket.

Probability mass, not MAP max, is reduced over disjoint token classes. The
application array retains derivation multiplicity. Random path sampling is
deliberately not reinterpreted as a class/token categorical distribution: its
ordered edge/label RNG contract requires a separate compatible adapter.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace

import torch

from ....native import cooperative_beta
from .parametric_chain import ParametricKernelChainResult
from .solver_plan import NumericDomain, SolverOperators, solver_requirements
from .solver_workspace import (
    BlockScoreWorkspace,
    consume_score_preparation,
    validate_block_owner,
)

@dataclass(slots=True)
class PlannerFullWorkspace:
    owner: tuple[object, ...]
    context: object | None
    module: object
    outputs: tuple[torch.Tensor, ...]
    chain: ParametricKernelChainResult
    vocabulary: int
    operators: SolverOperators
    score_backing: BlockScoreWorkspace | None = None
    semantic_metadata: object | None = None
    round_guard: object | None = None
    marginal_recipe_owner: tuple[object, object, bool] | None = None
    result_transferred: bool = False

    @classmethod
    def prepare(cls, *, owner, bridge, probabilities, operators):
        operators = SolverOperators(operators)
        if int(operators) not in (2, 3, 7, 11, 15):
            raise ValueError("unmapped native full operator requirements")
        module = cooperative_beta._native_module()
        if module is None or not hasattr(module, "make_planner_full_context"):
            return None
        if (
            not probabilities.is_cuda
            or probabilities.ndim != 2
            or probabilities.dtype != torch.float64
            or not probabilities.is_contiguous()
        ):
            return None
        prepared = module.make_planner_full_context(
            bridge, probabilities, int(operators)
        )
        if prepared is None:
            return None  # Explicit capacity, unsupported device, or STAGED.
        context, outputs = prepared
        outputs = tuple(outputs)
        chain = ParametricKernelChainResult(
            alpha=outputs[2],
            beta=outputs[3],
            log_partition=outputs[6],
            viterbi_tokens=outputs[7],
            token_marginals=None,
            queried_token_ids=outputs[10]
            if operators & SolverOperators.MARGINAL
            else None,
            queried_token_marginals=outputs[9]
            if operators & SolverOperators.MARGINAL
            else None,
            marginal_materialization_mode="native_queried"
            if operators & SolverOperators.MARGINAL
            else "none",
        )
        return cls(
            owner, context, module, outputs, chain, probabilities.shape[1], operators
        )

    @classmethod
    @consume_score_preparation
    def prepare_logits(
        cls,
        *,
        owner,
        bridge,
        logits,
        prompt_tail,
        reserved,
        requirements=None,
        backing=None,
    ):
        """Uncommitted, nonstructural, zero-prior serving specialization.

        Public/committed/penalized inputs must first apply the original score
        transformation and enter ``run`` with its FP64 probability mass.
        This does not renormalize any observed/committed row to unit mass.
        """
        requirements = requirements or solver_requirements("alpha_beta_viterbi")
        if (
            int(requirements.operators) not in (11, 15)
            or requirements.domain is not NumericDomain.PROBABILITY
        ):
            raise ValueError("solver primitive requirements do not match the objective")
        module = cooperative_beta._native_module()
        if module is None:
            return None
        if backing is None:
            backing = BlockScoreWorkspace.allocate(
                owner=owner,
                requirements=requirements,
                module=module,
                logits=logits,
                prompt_tail=prompt_tail,
                reserved=reserved,
            )
        else:
            backing.validate_preparation(
                owner=owner,
                requirements=requirements,
                module=module,
                logits=logits,
                prompt_tail=prompt_tail,
                reserved=reserved,
            )
        if backing is None:
            return None
        probabilities = backing.buffers[0]
        workspace = cls.prepare(
            owner=owner,
            bridge=bridge,
            probabilities=probabilities,
            operators=requirements.operators,
        )
        if workspace is None:
            return None
        workspace.score_backing = backing
        return workspace

    def run_logits(self, *, owner, logits, canvas):
        self.validate_owner(owner)
        probabilities, current = self.score_backing.buffers
        self.score_backing.prepare(owner=owner, logits=logits, canvas=canvas)
        chain = self.run(
            owner=owner, probabilities=probabilities, current_tokens=current
        )
        return chain, chain.queried_token_marginals, probabilities

    def validate_owner(self, owner):
        validate_block_owner(self.owner, owner, self.context)

    def run_prepared(self, *, owner, logits, canvas, guard, prefix=None):
        self.validate_owner(owner)
        if (
            guard is not self.round_guard
            or self.score_backing is None
            or self.score_backing.mass_normalization_context is None
        ):
            raise RuntimeError("prepared Full lost its complete guarded BLOCK owner")
        if (
            (prefix is None) != (self.semantic_metadata is None)
            or prefix is not None
            and prefix.owner is not self.semantic_metadata.kernel
        ):
            raise RuntimeError("prepared Full prefix lost its exact BLOCK owner")
        guard.validate(owner)
        self.score_backing.prepare(
            owner=owner, logits=logits, canvas=canvas, round_control=guard.control
        )
        probabilities, current = self.score_backing.buffers
        if prefix is None:
            self.module.run_prepared_planner_full_into(
                self.context, probabilities, current, guard.control
            )
        else:
            self.module.run_prepared_planner_semantic_full_into(
                self.context,
                probabilities,
                current,
                prefix.tape,
                *prefix.hole_tokens,
                prefix.argument_begin,
                prefix.include_scalar_values,
                guard.control,
            )
        return self.chain, self.chain.queried_token_marginals, probabilities

    def run(self, *, owner, probabilities, current_tokens):
        self.validate_owner(owner)
        self.module.run_planner_full_into(self.context, probabilities, current_tokens)
        return self.chain

    def prepare_marginals(self, *, owner, publication, kernel, positive_queries=False):
        """Bind public Full's signed arithmetic, without a semantic objective.

        The explicit positive-query compatibility API keeps its own policy.
        No semantic prefix/choice layout, executor or H×V output is created.
        """
        from .planner_semantic import prepare_signed_marginal_recipe

        self.validate_owner(owner)
        if type(positive_queries) is not bool:
            raise ValueError("Full marginal policy must be a boolean")
        if (
            not self.operators & SolverOperators.MARGINAL
            or self.semantic_metadata is not None
        ):
            raise RuntimeError("Full marginal requirements changed within BLOCK")
        base = publication.runtime.program
        if self.marginal_recipe_owner is not None:
            if (
                self.marginal_recipe_owner[0] is not kernel
                or self.marginal_recipe_owner[1] is not base
                or self.marginal_recipe_owner[2] is not positive_queries
            ):
                raise RuntimeError("Full marginal recipe lost its exact BLOCK owner")
            return True
        if positive_queries:
            self.marginal_recipe_owner = kernel, base, True
            return True
        recipe = prepare_signed_marginal_recipe(
            kernel,
            base,
            self.outputs[0].device,
            publication=publication,
            anchor=self.outputs[0],
        )
        if recipe is None or not self.module.prepare_planner_full_signed_queries(
            self.context, recipe
        ):
            return False
        self.chain = replace(
            self.chain, marginal_materialization_mode="native_signed_queried"
        )
        self.marginal_recipe_owner = kernel, base, False
        return True

    def prepare_semantic(
        self,
        *,
        owner,
        publication,
        kernel,
        source,
        include_scalar=False,
    ):
        """BLOCK-only provenance binding; the native ticket supplies all CSR."""
        from .planner_semantic import (
            prepare_planner_semantic_metadata,
            prepare_planner_semantic_policy,
            prepare_signed_marginal_recipe,
        )

        self.validate_owner(owner)
        if self.marginal_recipe_owner is not None:
            raise RuntimeError("Full marginal requirements changed within BLOCK")
        if self.semantic_metadata is not None:
            if self.semantic_metadata.kernel is not kernel:
                raise RuntimeError("semantic full BLOCK kernel changed")
            if (self.semantic_metadata.prefix.scalar is not None) != include_scalar:
                raise RuntimeError("semantic full BLOCK scalar policy changed")
            return True
        metadata = prepare_planner_semantic_metadata(
            kernel,
            source.shape[0],
            source.device,
            publication=publication,
            anchor=source,
        )
        if metadata is None:
            return False
        schema = publication.runtime.sampling_schema(
            publication.ticket, publication.bridge, self.module, source
        )
        # Freeze the existing numerical contract once per BLOCK. Query=0
        # preserves full-materializer cancellation; query=1 sums positive terms.
        raw = os.environ.get("FA_DECODE_SEMANTIC_QUERY_MARGINALS", "0").strip().lower()
        if raw not in {"0", "false", "no", "off", "1", "true", "yes", "on"}:
            raise ValueError("FA_DECODE_SEMANTIC_QUERY_MARGINALS must be a boolean")
        positive_queries = raw in {"1", "true", "yes", "on"}
        recipe = (
            ()
            if positive_queries
            else prepare_signed_marginal_recipe(
                kernel,
                publication.runtime.program,
                source.device,
                publication=publication,
                anchor=source,
            )
        )
        if recipe is None:
            return False
        if not self.module.prepare_planner_full_semantic(
            self.context,
            schema,
            metadata.columns,
            metadata.prefix.output,
            metadata.prefix.witness_output,
            metadata.cells,
            metadata.start,
            recipe,
            native_columns=metadata.native_columns,
        ):
            return False
        metadata = prepare_planner_semantic_policy(
            metadata,
            publication,
            self.module,
            self.context,
            full=True,
            source=source,
            include_scalar=include_scalar,
        )
        if metadata is None:
            return False
        self.semantic_metadata = metadata
        return True

    def run_semantic_logits(self, *, owner, logits, canvas, prefix):
        self.validate_owner(owner)
        if (
            self.semantic_metadata is None
            or prefix.owner is not self.semantic_metadata.kernel
            or self.score_backing is None
        ):
            raise RuntimeError("semantic full prefix lost its exact BLOCK owner")
        probabilities, current = self.score_backing.buffers
        self.score_backing.prepare(owner=owner, logits=logits, canvas=canvas)
        self.module.run_planner_semantic_full_into(
            self.context,
            probabilities,
            current,
            prefix.tape,
            *prefix.hole_tokens,
            prefix.argument_begin,
            prefix.include_scalar_values,
        )
        return self.chain, self.chain.queried_token_marginals, probabilities

    @property
    def status(self):
        return self.outputs[8]

    @property
    def probability_input_bytes(self):
        """Dense numerical input, NOT part of the native-layout cap.

        One FP64 H×V buffer replaces both effective/log-probability copies;
        it exists only for a real full BLOCK, never for Boolean-only rounds.
        """
        return self.score_backing.buffers[0].nbytes if self.score_backing is not None else 0

    def release(self):
        if (
            self.semantic_metadata is not None
            and self.semantic_metadata.prefix.scalar is not None
        ):
            self.semantic_metadata.prefix.scalar.release()
        if self.round_guard is not None:
            self.round_guard.release()
        if self.score_backing is not None:
            self.score_backing.release()
        self.context = None
