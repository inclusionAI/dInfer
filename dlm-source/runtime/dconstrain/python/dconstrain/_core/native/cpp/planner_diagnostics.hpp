#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>

namespace fa_decode::planner_diagnostics {

// Caller-owned, opt-in CPU diagnostics. No allocation, callbacks, CUDA or I/O.
// Durations within a parent phase are exclusive; timeline/wait intervals must
// never be added to worker CPU phases as another copy of the same work.
enum Phase : unsigned {
  kReserveValidate, kReserveLock, kReserveCopy, kPublishLock,
  kTopologyInitialize, kTopologyTraverse, kTopologySelect, kTopologyProductive,
  kTopologyExport, kClassifierBase, kClassifierTokens, kClassifierEvents,
  kClassifierBits, kClassifierCopy, kDeriveCollect, kDeriveRelocate,
  kDeriveScatter, kDeriveMap, kDeriveTokens, kPackLayout, kPackApplications,
  kPackSampling, kPackOther, kWait, kClassifierSignatures,
  kClassifierProjection, kExecutorCells, kExecutorApplications,
  kDeriveRelocateMap, kTopologyUnion, kTopologyApply,
  // Nested inside executor_applications. These are wall-clock fork/join
  // phases, NOT a sum of helper-thread CPU durations.
  kParallelApplicationBind, kParallelApplicationCount,
  kParallelApplicationPrefix, kParallelApplicationEmit,
  // Nested in the existing topology phases. Effect scatter is apply minus
  // plain/evaluation; do not timestamp every edge or helper-thread store.
  kTopologyGroup, kTopologyAdvance, kUnionLookup, kUnionCollect,
  kUnionSort, kUnionMemo, kPlainApply, kEffectEvaluate,
  kParallelApplicationAdmission, kPackSemantic, kGpuApplicationConstruction, kPhaseCount
};
enum Counter : unsigned {
  kEffectCalls, kEffectHits, kIdentityApplications, kTargetQueries,
  kClosureMisses, kProgramCalls, kProgramHits, kClassInput, kClassOutput,
  kEventExpansions, kGroupOccurrences, kGroupRuns, kBitChanges,
  kRowCopiedBytes, kApplicationCopiedBytes, kSamplingCopiedBytes,
  kOtherCopiedBytes, kPairSorts, kPairSortSkipped, kEffectRowReuse,
  kEffectiveEvents, kEffectiveClassHits, kProjectedOverrides,
  kSignatureVisits, kSignatureStoredLabels, kSignatureArenaMisses,
  kTargetRowHits, kTransitionHits, kTransitionCells, kMissingTargetCells,
  kFrontierUnionHits, kApplicationRuns, kApplicationArenaCells,
  kApplicationGroupBytes, kInactiveLabelOccurrences, kLabelWords,
  kTemplateRows, kBoundEffectHits, kTopologyGroups, kUnionInputPairs,
  kUnionUniqueChoices, kUnionMemoBytes, kAdvanceWords, kEffectRows, kUnionInputChunks, kUnionChunkHits,
  kSemanticPreparedBytes, kParallelRetainedRuns, kParallelRunOverflowEdges,
  kParallelAdmissionReject, kParallelAdmissionGroups, kParallelAdmissionRecipeEdges,
  kParallelAdmissionEffects, kParallelAdmissionEffectBudget, kGpuApplicationBuilt, kGpuApplicationFallback, kGpuApplicationRanges, kStateBatchQueries, kStateBatchNodes, kStateBatchFallback, kCounterCount
};
enum Stamp : unsigned {
  kReserveBegin, kReserveEnd, kArm, kWorkerBegin, kTopologyReady,
  kWorkerEnd, kTerminal, kStampCount
};
struct Record {
  std::array<std::uint64_t, kPhaseCount> ns{};
  std::array<std::uint64_t, kCounterCount> counts{};
  std::array<std::uint64_t, kStampCount> stamps{};
};
inline constexpr std::array<const char*, kPhaseCount> kPhaseNames = {
    "reserve_validate", "reserve_lock_wait", "reserve_copy", "publication_lock_wait", "topology_initialize", "topology_traverse", "topology_select", "topology_productive", "topology_export", "classifier_base", "classifier_tokens", "classifier_events", "classifier_bits", "classifier_copy", "derive_collect", "derive_relocate", "derive_scatter", "derive_map", "derive_tokens", "pack_layout", "pack_applications", "pack_sampling", "pack_other", "wait_inclusive", "classifier_signatures", "classifier_projection", "executor_cells", "executor_applications", "derive_relocate_map", "topology_union", "topology_apply",
    "parallel_application_bind", "parallel_application_count", "parallel_application_prefix", "parallel_application_emit",
    "topology_group", "topology_advance", "topology_union_lookup", "topology_union_collect",
    "topology_union_sort", "topology_union_memo", "topology_plain_apply", "topology_effect_evaluate",
    "parallel_application_admission", "pack_semantic", "gpu_application_construction"};
inline constexpr std::array<const char*, kCounterCount> kCounterNames = {
    "effect_calls", "effect_hits", "identity_applications", "target_row_queries", "closure_misses", "program_calls", "program_hits", "class_input", "class_output", "event_expansions", "label_occurrences", "group_runs", "bit_changes", "classifier_copied_bytes", "application_copied_bytes", "sampling_copied_bytes", "other_copied_bytes", "pair_sorts", "pair_sort_skipped", "effect_row_reuse", "effective_events", "effective_class_hits", "projected_overrides", "signature_visits", "signature_stored_labels", "signature_arena_misses", "target_row_hits", "transition_hits", "transition_cells_reused", "missing_target_cells", "frontier_union_hits", "application_runs", "application_arena_cells", "application_group_bytes", "inactive_label_occurrences", "touched_label_words", "application_template_rows", "bound_effect_hits",
    "topology_groups", "union_input_pairs", "union_unique_choices", "union_memo_copied_bytes", "advance_words", "effect_rows_evaluated", "union_input_chunks", "union_chunk_hits",
    "semantic_prepared_bytes", "parallel_retained_runs", "parallel_run_overflow_edges",
    "parallel_admission_reject", "parallel_admission_groups", "parallel_admission_recipe_edges",
    "parallel_admission_effects", "parallel_admission_effect_budget", "gpu_application_built", "gpu_application_fallback", "gpu_application_ranges", "state_batch_queries", "state_batch_nodes", "state_batch_fallback"};
inline constexpr std::array<const char*, kStampCount> kStampNames = {
    "reserve_begin", "reserve_end", "arm", "worker_begin", "topology_ready", "worker_end", "terminal"};
inline std::uint64_t Now() {
  return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count());
}
inline void Count(Record* record, Counter key, std::uint64_t n = 1) {
  if (record) record->counts[key] += n;
}
class PhaseClock {
 public:
  PhaseClock(Record* record, Phase phase) : record_(record), phase_(phase),
      start_(record ? Now() : 0) {}
  ~PhaseClock() { Stop(); }
  void Next(Phase phase) { Stop(); phase_ = phase; start_ = record_ ? Now() : 0; }
  void Stop() {
    if (record_ && start_) { record_->ns[phase_] += Now() - start_; start_ = 0; }
  }
 private:
  Record* record_; Phase phase_; std::uint64_t start_;
};
inline bool Canceled(const std::atomic<bool>* flag) {
  return flag && flag->load(std::memory_order_relaxed);
}
}  // namespace fa_decode::planner_diagnostics
