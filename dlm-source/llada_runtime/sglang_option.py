"""Optional DConstrain hooks for LLaDA's JointThresholdInDel.

The upstream module/class and source tree are untouched. Only run() is
specialized; edit, anti-loop, fused and explicit kernels are inherited.
Call install() explicitly in each scheduler process before creating algorithms.
"""

import torch
from sglang.srt.dllm.algorithm.joint_threshold_indel import (
    _DECODE_BACKEND,
    _HISTORY_CAP,
    _SEEN_STATES_CAP,
)
from sglang.srt.dllm.algorithm.joint_threshold_indel import (
    JointThresholdInDel as UpstreamJointThresholdInDel,
)
from sglang.srt.dllm.algorithm.sampling import sample_logits
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.model_runner import ModelRunner


class JointThresholdInDelOption(UpstreamJointThresholdInDel):
    """Reuse the original loop with proposal, layout and measurement hooks."""

    def _outer_proposals(self, index, logits, batch):
        x, p = sample_logits(
            logits=logits,
            temperature=batch.sampling_info.temperatures[index],
            top_k=batch.sampling_info.top_ks[index],
            top_p=batch.sampling_info.top_ps[index],
        )
        ex, ep = sample_logits(logits=logits, temperature=0.0, top_k=None, top_p=None)
        return x, p, ex, ep

    def _known_constraint_layout(self):
        return None

    def _record_initial_canvas(self, prompt_tail_lens):
        """Optional measurement hook using already computed host geometry."""

    def run(
        self,
        model_runner: ModelRunner,
        forward_batch: ForwardBatch,
    ) -> tuple[LogitsProcessorOutput | torch.Tensor, torch.Tensor | None, bool]:
        batch_size = forward_batch.batch_size
        device = forward_batch.input_ids.device

        mask_index = forward_batch.input_ids == self.mask_id
        constraint_layout = self._known_constraint_layout()
        if not mask_index.any():
            out = model_runner.forward(forward_batch, pp_proxy_tensors=None)
            return out.logits_output, [], out.can_run_graph

        start_list = []
        prompt_masks = []
        is_orig_mask = []
        for i in range(batch_size):
            block_start = i * self.block_size
            block_end = block_start + self.block_size
            block_input_ids = forward_batch.input_ids[block_start:block_end]
            prompt_mask = block_input_ids != self.mask_id
            prompt_masks.append(prompt_mask)
            start_list.append(prompt_mask.sum().item() if constraint_layout is None else constraint_layout[i])
            is_orig_mask.append(block_input_ids == self.mask_id)

        self._record_initial_canvas(start_list)
        return_step_maps = forward_batch.return_step_maps
        if return_step_maps:
            step_maps = torch.full_like(forward_batch.input_ids, -1)
            prev_token_ids = forward_batch.input_ids.clone()

        post_edit_steps = [0] * batch_size
        use_fused = _DECODE_BACKEND == "fused" and constraint_layout is None

        # Anti-loop state
        seen_input_keys_list: list[set] = [set() for _ in range(batch_size)]
        sampled_history_list: list[dict] = [{} for _ in range(batch_size)]

        # GPU ring buffers for fused path
        if use_fused:
            seen_states_gpu = torch.full(
                (batch_size, _SEEN_STATES_CAP, self.block_size),
                -1,
                dtype=torch.long,
                device=device,
            )
            seen_write_idx = [0] * batch_size
            seen_write_idx_gpu = torch.zeros(
                (batch_size,),
                dtype=torch.long,
                device=device,
            )
            sampled_history_gpu = torch.full(
                (batch_size, self.block_size, _HISTORY_CAP),
                -1,
                dtype=torch.long,
                device=device,
            )
            sampled_history_count = torch.zeros(
                (batch_size, self.block_size),
                dtype=torch.long,
                device=device,
            )

        finished = [False] * batch_size
        any_changed_in_last_step = False

        max_iterations = self.block_size + self.max_post_edit_steps + 1
        for _ in range(max_iterations):
            if all(finished):
                break

            out = model_runner.forward(forward_batch, pp_proxy_tensors=None)
            logits_output, can_run_cuda_graph = out.logits_output, out.can_run_graph

            any_changed_in_last_step = False

            for i in range(batch_size):
                if finished[i]:
                    continue

                block_start = i * self.block_size
                block_end = block_start + self.block_size
                curr_input_ids = forward_batch.input_ids[block_start:block_end]
                curr_logits = logits_output.full_logits[block_start:block_end]
                curr_prompt_mask = prompt_masks[i]
                cur_is_orig_mask = is_orig_mask[i]
                mask_index = curr_input_ids == self.mask_id

                x, p, e_x, e_p = self._outer_proposals(i, curr_logits, forward_batch)

                # --- Dispatch to fused or explicit step ---
                if use_fused and self._fused_eligible(i, post_edit_steps, return_step_maps):
                    result, old_block = self._step_fused(
                        i,
                        curr_input_ids,
                        curr_logits,
                        curr_prompt_mask,
                        cur_is_orig_mask,
                        x,
                        p,
                        e_x,
                        e_p,
                        post_edit_steps,
                        seen_states_gpu,
                        seen_write_idx,
                        seen_write_idx_gpu,
                        sampled_history_gpu,
                        sampled_history_count,
                        forward_batch,
                        device,
                    )
                else:
                    result, old_block, _ = self._step_explicit(
                        i,
                        curr_input_ids,
                        curr_logits,
                        curr_prompt_mask,
                        cur_is_orig_mask,
                        x,
                        p,
                        e_x,
                        e_p,
                        post_edit_steps,
                        seen_input_keys_list,
                        sampled_history_list,
                        mask_index,
                        forward_batch,
                        device,
                        return_step_maps,
                        block_start,
                        step_maps if return_step_maps else None,
                        prev_token_ids if return_step_maps else None,
                    )

                if result.no_transfer:
                    finished[i] = True
                    continue

                any_changed_in_last_step = True

                # --- Indel compaction ---
                if result.has_indel:
                    self._apply_indel_and_update(
                        i,
                        block_start,
                        curr_input_ids,
                        old_block,
                        cur_is_orig_mask,
                        is_orig_mask,
                        device,
                        forward_batch,
                        step_maps if return_step_maps else None,
                        prev_token_ids if return_step_maps else None,
                        return_step_maps,
                    )

                if result.force_finish:
                    finished[i] = True

        if any_changed_in_last_step:
            out = model_runner.forward(forward_batch, pp_proxy_tensors=None)
            logits_output, can_run_cuda_graph = out.logits_output, out.can_run_graph

        next_token_ids = torch.reshape(forward_batch.input_ids, (batch_size, -1))
        next_token_ids_list = [next_token_ids[i, start_list[i] :] for i in range(batch_size)]

        if return_step_maps:
            logits_output.dllm_steps = forward_batch.dllm_steps
            step_maps_flat = torch.reshape(step_maps, (batch_size, -1))
            prev_ids_flat = torch.reshape(prev_token_ids, (batch_size, -1))
            logits_output.step_maps = []
            for i in range(batch_size):
                start_idx = start_list[i]
                prev_ids_list = prev_ids_flat[i, start_idx:].tolist()
                step_maps_list = step_maps_flat[i, start_idx:].tolist()
                logits_output.step_maps.append(list(zip(prev_ids_list, step_maps_list)))

        return logits_output, next_token_ids_list, can_run_cuda_graph


def install():
    """Register our own algorithms/backends; never replace SGLang modules."""
    from dconstrain._core.integrations.sglang.register import register_sglang

    register_sglang(base_algorithm=JointThresholdInDelOption)
