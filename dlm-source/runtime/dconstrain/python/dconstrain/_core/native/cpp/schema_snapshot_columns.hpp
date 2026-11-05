#pragma once

// Versioned SCHEMA-only wire allowlist. No ticket, H/start-specific layout,
// workspace, device address, runtime handle, or dynamic registry suffix.
// Order and element types are the v1 native schema payload ABI.
#define FA_SCHEMA_COLUMNS(X) \
 X(row_offsets) X(transition_targets) X(transition_effects) \
 X(productivity_modes) X(productivity_effects) \
 X(spec_field_counts) X(spec_required_masks) \
 X(registry_specs) X(registry_masks) X(registry_parents) X(registry_depths) \
 X(effect_step_offsets) X(step_program_offsets) X(step_commits) \
 X(program_op_offsets) X(op_kinds) X(op_specs) X(op_fields) \
 X(ordinary_token_ids) X(partition_defaults) X(partition_override_offsets) \
 X(override_outcomes) X(override_partition_ids) \
 X(class_override_offsets) X(class_override_ids) X(class_token_offsets) \
 X(class_token_indices) X(ordinary_class_ids) \
 X(state_core_ids) X(state_continuation_ids) X(edge_offsets) \
 X(edge_target_core_ids) X(edge_continuation_program_ids) X(edge_choice_effect_ids) \
 X(continuation_kinds) X(continuation_source_counts) X(continuation_guard_offsets) \
 X(continuation_guard_words) X(continuation_constants) \
 X(continuation_table_offsets) X(continuation_table) \
 X(packed_choice_effect_step_offsets) X(packed_choice_step_program_offsets) \
 X(packed_choice_step_commits) X(packed_choice_program_op_offsets) \
 X(packed_choice_op_kinds) X(packed_choice_op_specs) X(packed_choice_op_fields) \
 X(ordinary_label_codes) X(all_edge_label_offsets) X(all_edge_label_ids) \
 X(special_token_ids) X(sampling_member_offsets) X(sampling_label_membership_ids) \
 X(sampling_exclusion_offsets) X(sampling_label_exclusion_ids) \
 X(sampling_member_tokens) X(sampling_exclusion_positions)
