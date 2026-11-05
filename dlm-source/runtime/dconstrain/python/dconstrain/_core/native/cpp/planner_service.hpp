#pragma once

#include "planner_dma_bridge.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

#include "choice_frontier_core.hpp"
#include "planner_core.hpp"
#include "planner_parallel.hpp"

namespace fa_decode::planner_service {

enum class TicketStatus : std::uint32_t {
  kFree = 0,
  kReserved = 1,
  kArmed = 2,
  kRunning = 3,
  kReady = 4,
  kOversize = 5,
  kCanceled = 6,
  kError = 7,
  kClosed = 8,
  kStale = 9,
  kBusy = 10,
};

// Immutable SERVICE dictionary. Exact row comparison occurs only at cold
// publication. A subset/reordering borrows this CSR without changing it; a
// novel dictionary is prepared cold, never expanded on a request.
struct ExclusionDictionary {
  std::uint64_t identity = 0;
  std::vector<std::uint32_t> positions;
  std::vector<std::int64_t> offsets;
  std::size_t ResidentBytes(bool capacity = false) const;
};

struct RerootableSchemaSnapshot {
  // Universal protocol coordinates followed by per-core flags:
  // [start core, start continuation, padding core, padding continuation, flags...].
  // Flags: prefix=1, JSON=2, complete=4, padding=8, parameterized schema=16.
  // Empty only for old standalone/serialized descriptors, never new cold output.
  std::vector<std::uint32_t> runtime_metadata;
  std::vector<std::uint8_t> scalar_edge_flags;  // edge-major [JSON source, enum event]
  // Source token-edge semantic provenance for CPU exact fallback. These are
  // global schema choice/occurrence IDs, unlike GPU-local projected slots.
  std::array<std::vector<std::uint32_t>, 4> replay_semantics; // offsets, choice, alternative, occurrence
  std::vector<std::uint8_t> semantic_enum_flags;
  // Native-owned compatibility recipes for the shared CPU/Torch fallback.
  // Partition/core columns, label values, spec counts/depths/terminal CSR,
  // UTF-8 offsets and continuation target cores. No Python object graph.
  std::array<std::vector<std::uint32_t>, 9> kernel_columns;
  std::vector<std::uint8_t> kernel_label_kinds, semantic_text;
  // Missing fallback reduction/control columns only. Existing planner columns
  // are borrowed, not duplicated. Fixed typed ABI; no PyObject or row cache.
  std::array<std::vector<std::uint8_t>, 40> execution_columns;
  std::vector<std::uint32_t> row_offsets;
  std::vector<std::uint32_t> transition_targets;
  std::vector<std::int32_t> transition_effects;
  // Reachability-only dictionary: duplicates have no multiplicity here.
  // Original transitions and all probability/application groups stay intact.
  std::vector<std::uint32_t> union_row_offsets, union_pair_ids, union_effect_counts;
  std::vector<std::uint64_t> union_pairs;
  std::vector<std::uint32_t> union_chunk_offsets, union_row_chunks;
  std::vector<std::uint8_t> productivity_modes;
  std::vector<std::int32_t> productivity_effects;
  std::vector<std::uint32_t> spec_field_counts;
  std::vector<std::uint32_t> spec_required_masks;
  std::vector<std::uint32_t> registry_specs;
  std::vector<std::uint32_t> registry_masks;
  std::vector<std::uint32_t> registry_parents;
  std::vector<std::uint32_t> registry_depths;
  std::vector<std::uint32_t> effect_step_offsets;
  std::vector<std::uint32_t> step_program_offsets;
  std::vector<std::uint8_t> step_commits;
  std::vector<std::uint32_t> program_op_offsets;
  std::vector<std::uint8_t> op_kinds;
  std::vector<std::uint32_t> op_specs;
  std::vector<std::int32_t> op_fields;

  std::vector<std::uint32_t> ordinary_token_ids;
  std::vector<std::uint32_t> partition_defaults;
  std::vector<std::uint32_t> partition_override_offsets;
  std::vector<std::uint32_t> override_outcomes;
  std::vector<std::uint32_t> membership_offsets;
  std::vector<std::uint8_t> membership_tokens_u32be;
  std::vector<std::uint32_t> token_override_offsets;
  std::vector<std::uint32_t> token_override_ids;
  std::vector<std::uint32_t> override_partition_ids;
  std::vector<std::uint32_t> class_override_offsets;
  std::vector<std::uint32_t> class_override_ids;
  std::vector<std::uint32_t> class_token_offsets;
  std::vector<std::uint32_t> class_token_indices;
  std::vector<std::uint32_t> ordinary_class_ids;
  std::size_t max_labels_per_partition = 0;
  // SCHEMA-universal token predicates. Geometry=[class count,predicate count].
  // Dynamic application groups keep their own identity and only reference this
  // dictionary; probability/semantic occurrences are never merged.
  std::vector<std::uint32_t> support_geometry, edge_predicate_ids, support_class_ids;
  std::vector<std::uint8_t> support_rows;
  bool HasSupportPredicates() const { return support_geometry.size() == 2; }
  void BuildSupportPredicates();

  // Start-independent packed-program recipes.  These columns are immutable
  // SCHEMA data; active edges, cells, applications and terminal rows remain
  // ticket-local outputs.
  std::vector<std::uint32_t> state_core_ids;
  std::vector<std::uint32_t> state_continuation_ids;
  std::vector<std::uint32_t> edge_offsets;
  std::vector<std::uint32_t> edge_target_core_ids;
  std::vector<std::uint32_t> edge_continuation_program_ids;
  std::vector<std::int32_t> edge_choice_effect_ids;
  std::vector<std::int8_t> continuation_kinds;
  std::vector<std::int64_t> continuation_source_counts;
  std::vector<std::int64_t> continuation_guard_offsets;
  std::vector<std::int64_t> continuation_guard_words;
  std::vector<std::int64_t> continuation_constants;
  std::vector<std::int64_t> continuation_table_offsets;
  std::vector<std::int64_t> continuation_table;

  // SCHEMA-universal continuation templates, edge-major within each core.
  // Entries are global target row IDs (-1 for a guard/missing-row rejection),
  // never environment/cell IDs. Oversized cores retain the exact interpreter.
  // Built at cold admission (or disk restoration), not on the request worker.
  std::vector<std::uint32_t> application_core_rows;
  std::vector<std::uint64_t> application_template_offsets;
  std::vector<std::int32_t> application_template_targets;
  std::vector<std::uint8_t> application_recipe_cores;
  std::uint64_t application_template_build_ns = 0;
  // Small cold-only index of distinct non-identity effects per core. It is
  // independent of active rows, registry, start and H; targets remain runtime
  // bindings. Empty means use the existing exact edge scan, not a solver fallback.
  std::vector<std::uint32_t> application_effect_offsets, application_effect_ids;
  std::uint64_t application_effect_index_build_ns = 0;
  void BuildApplicationEffectIndex(std::size_t byte_budget);
  // Sparse per-core union, independent of start/H/environment. Empty offsets
  // retain exact edge-wise collection for legacy snapshots.
  std::vector<std::uint64_t> core_label_word_offsets;
  std::vector<std::uint32_t> core_label_word_indices;
  std::vector<std::uint64_t> core_label_word_bits;
  std::uint64_t core_label_index_build_ns = 0;
  void BuildCoreLabelIndex();
  void BuildFrontierUnionIndex();
  void BuildApplicationTemplates(std::size_t byte_budget = std::size_t{16} << 20);

  // The authoritative packed edge-program choice namespace is distinct from
  // the rerootable frontier's topology-choice namespace above.  These
  // normalized columns are derived once when the immutable snapshot is
  // created; the request worker then resolves edge_choice_effect_ids without
  // Python-side object hashing or ID translation.
  std::vector<std::uint32_t> packed_choice_effect_step_offsets;
  std::vector<std::uint32_t> packed_choice_step_program_offsets;
  std::vector<std::uint8_t> packed_choice_step_commits;
  std::vector<std::uint32_t> packed_choice_program_op_offsets;
  std::vector<std::uint8_t> packed_choice_op_kinds;
  std::vector<std::uint32_t> packed_choice_op_specs;
  std::vector<std::int32_t> packed_choice_op_fields;

  // Start-independent reduction geometry. Global label IDs are ordered as
  // ordinary_label_codes followed by special_token_ids; the worker projects
  // only labels reached by the ticket-local topology into compact IDs.
  std::vector<std::uint64_t> ordinary_label_codes;
  std::vector<std::uint32_t> all_edge_label_offsets;
  std::vector<std::int64_t> all_edge_label_ids;
  std::vector<std::uint32_t> special_token_ids;

  // Optional universal *original sampler* rows, not the compact Boolean
  // signature dictionary. No start/H/path or probability content is stored.
  std::vector<std::int64_t> sampling_member_offsets, sampling_label_membership_ids;
  std::vector<std::int64_t> sampling_exclusion_offsets, sampling_label_exclusion_ids;
  std::vector<std::uint32_t> sampling_member_tokens, sampling_exclusion_positions;
  std::shared_ptr<const ExclusionDictionary> exclusion_dictionary;
  // CPU canonical membership order -> shared dictionary order. Sampling
  // label IDs are relocated once at cold publication, not by the GPU kernel.
  std::vector<std::uint32_t> execution_exclusion_rows;
  const std::vector<std::uint32_t>& ExclusionPositions() const;
  const std::vector<std::int64_t>& ExclusionOffsets() const;
  void ShareExclusions(const std::shared_ptr<RerootableSchemaSnapshot>& owner);
  template <typename T>
  const std::vector<T>& WireColumn(const std::vector<T>& column) const {
    if constexpr (std::is_same_v<T, std::uint32_t>) {
      if (&column == &sampling_exclusion_positions) return ExclusionPositions();
    } else if constexpr (std::is_same_v<T, std::int64_t>) {
      if (&column == &sampling_exclusion_offsets) return ExclusionOffsets();
    }
    return column;
  }
  bool has_sampling_labels = false;
  // Immutable across every start/H/sample. Dynamic projection stays in the
  // live ticket and is consumed only on the first actual weighted BLOCK use.
  std::array<std::vector<std::int64_t>, FA_DECODE_WEIGHTED_SCHEMA_COLUMNS> weighted_columns;
  bool has_weighted_metadata = false;
  planner::OrderedSamplingLabels SamplingLabels() const;

  choice_frontier::RerootableTopologyView TopologyView() const;
  choice_frontier::RerootableTopologyView PackedChoiceProgramView() const;
  planner::ClassifierSchemaSnapshotView ClassifierView() const;
  std::size_t ResidentBytes(bool allocated_capacity = false) const;
  bool Validate() const;
};

struct ServiceCapacities {
  std::size_t ring_capacity = 0;
  std::size_t environment_capacity = 0;
  std::size_t horizon_capacity = 0;
  std::size_t active_code_capacity = 0;
  std::size_t edge_label_capacity = 0;
  std::size_t group_capacity = 0;
  std::size_t total_label_capacity = 0;
  std::size_t token_capacity = 0;
  std::size_t special_token_capacity = 0;
  std::size_t cell_capacity = 0;
  std::size_t application_capacity = 0;
  // Capacities are initial allocations when elastic; integer ABI bounds remain.
  bool elastic_topology = false;
};

// One exact token-tape transaction over a live native BLOCK. No Python
// compiler, byte-tokenizer, allocator or device synchronization is involved.
struct NativeReplayResult {
  std::uint32_t core = 0, continuation = 0, environment = 0;
  bool accepted = false, ended_in_padding = false;
};

struct TicketInputView {
  std::uint64_t request_identity = 0;
  std::uint64_t generation = 0;
  std::uint64_t start_state = 0;
  std::uint32_t start_row = 0;
  std::uint32_t start_core = 0;
  std::uint32_t start_continuation = 0;
  std::uint32_t start_environment = 0;
  std::uint32_t horizon = 0;
  planner::Span<std::uint64_t> active_codes;
  planner::Span<std::int64_t> edge_label_ids;
  planner::Span<std::int64_t> group_label_lengths;
  std::size_t total_label_count = 0;
  planner::Span<std::uint32_t> token_ids;
  planner::Span<std::uint32_t> special_token_ids;
  std::size_t ordinary_label_count = 0;
  // Request-local choice environments following the immutable schema prefix.
  // These columns are copied into the reserved slot and never mutate snapshot_.
  planner::Span<std::uint32_t> registry_suffix_specs;
  planner::Span<std::uint32_t> registry_suffix_masks;
  planner::Span<std::uint32_t> registry_suffix_parents;
  planner::Span<std::uint32_t> registry_suffix_depths;
  bool derive_classifier_from_snapshot = false;
  bool resolve_start_row = false;
  // Existing final-block objective: one exact terminal coordinate instead of
  // all productive cells. Request-owned POD; never a schema snapshot property.
  bool has_terminal_coordinate = false;
  std::uint32_t terminal_core = 0;
  std::uint32_t terminal_continuation = 0;
  std::uint32_t terminal_environment = 0;
  // False only for a declared Boolean-only ticket. Mixed safe/unsafe callers
  // keep the default so an immediate weighted fallback remains available.
  bool require_sampling = true;
  bool require_semantic = false;
};

struct TicketKey {
  std::uint32_t slot = 0;
  std::uint64_t request_identity = 0;
  std::uint64_t generation = 0;
};

struct TicketDescriptor {
  TicketStatus status = TicketStatus::kFree;
  std::uint64_t request_identity = 0;
  std::uint64_t generation = 0;
  std::uint64_t worker_nanoseconds = 0;
  std::uint64_t terminal_monotonic_nanoseconds = 0;
  std::uint64_t candidate_application_count = 0;
  std::uint64_t visited_application_count = 0;
  // Exclusive CPU phases: topology, executor, derive, generic plan, rows, pack.
  std::array<std::uint64_t, 6> phase_nanoseconds{};
  bool diagnostics_enabled = false;
  planner_diagnostics::Record diagnostics;
  std::uint32_t active_count = 0;
  std::uint32_t registry_count = 0;
  std::uint32_t word_stride = 0;
  std::uint32_t frontier_count = 0;
  std::uint32_t classifier_group_id_count = 0;
  std::uint32_t classifier_total_label_count = 0;
  std::uint32_t classifier_group_count = 0;
  std::uint32_t packed_token_count = 0;
  std::uint32_t packed_class_count = 0;
  std::uint32_t packed_row_bytes = 0;
  std::uint32_t predicate_count = 0;
  std::uint32_t cell_count = 0;
  std::uint32_t application_count = 0;
  std::uint32_t start_cell = 0;
  std::uint32_t error_domain = 0;
  std::uint32_t error_code = 0;
};

// Fixed-order byte layout written by the native planner directly into a
// caller-provided transfer slab.  Offsets are relative to the slab base and
// remain valid only while the owning ticket is READY and unreleased.
struct NativeTransferLayout {
  // H2D copies exactly [0, input_bytes). logical_bytes is the full device
  // footprint including output-only workspaces which kernels overwrite.
  // The remaining compatibility fields stay zero in the production layout;
  // callers needing them use NativeExecutorDescriptor instead.
  std::uint64_t input_bytes = 0;
  std::uint64_t logical_bytes = 0;
  std::uint64_t active_rows_offset = 0;
  std::uint64_t reachable_words_offset = 0;
  std::uint64_t productive_words_offset = 0;
  std::uint64_t frontier_cells_offset = 0;
  std::uint64_t appended_specs_offset = 0;
  std::uint64_t appended_masks_offset = 0;
  std::uint64_t appended_parents_offset = 0;
  std::uint64_t appended_depths_offset = 0;
  std::uint64_t default_labels_offset = 0;
  std::uint64_t override_labels_offset = 0;
  std::uint64_t group_offsets_offset = 0;
  std::uint64_t group_ids_offset = 0;
  std::uint64_t packed_rows_offset = 0;
  std::uint64_t token_ids_offset = 0;
  std::uint64_t token_class_ids_offset = 0;
  std::uint64_t application_sources_offset = 0;
  std::uint64_t application_targets_offset = 0;
  std::uint64_t application_groups_offset = 0;
  std::uint64_t terminal_offset = 0;
  std::uint64_t sampling_group_offsets = 0;
  std::uint64_t sampling_group_labels_offset = 0;
  std::uint64_t sampling_global_labels_offset = 0;
  std::uint64_t sampling_group_origins_offset = 0;
  std::uint32_t sampling_public_group_count = 0;
  std::uint32_t sampling_edge_label_count = 0;
  std::uint32_t sampling_label_count = 0;
  std::uint64_t viability_target_offset = 0;
  std::uint64_t viability_source_offset = 0;
  std::uint64_t group_support_offset = 0;
  std::uint32_t active_row_count = 0;
  std::uint32_t reachable_word_count = 0;
  std::uint32_t productive_word_count = 0;
  std::uint32_t frontier_cell_count = 0;
  std::uint32_t appended_count = 0;
  std::uint32_t default_label_count = 0;
  std::uint32_t override_label_count = 0;
  std::uint32_t group_offset_count = 0;
  std::uint32_t group_id_count = 0;
  std::uint32_t packed_row_byte_count = 0;
  std::uint32_t packed_class_count = 0;
  std::uint32_t token_id_count = 0;
  std::uint32_t application_count = 0;
  std::uint32_t cell_count = 0;
  std::uint32_t group_support_count = 0;
  std::uint32_t group_count = 0;
  std::uint32_t horizon = 0;
  std::uint32_t start_cell = 0;
  std::uint64_t group_predicate_ids_offset = 0;
  std::uint32_t predicate_count = 0;
  std::uint32_t sampling_index_bytes = 8;
  std::uint64_t application_ranges_offset = 0;
  std::uint32_t application_range_count = 0;
  FaDecodeSemanticPreparationV1 semantic{};
};

struct NativeTransferView {
  const std::uint8_t* host_data = nullptr;
  NativeTransferLayout layout;
};

struct NativeExecutorDescriptor {
  // Views are valid only for a READY ticket while that ticket remains owned by
  // the caller.  A native caller must finish consuming them before Release or
  // service Close.  The Python adapter copies every view while the GIL
  // serializes its lifecycle calls.
  TicketDescriptor descriptor;
  choice_frontier::Span<std::uint32_t> active_rows;
  choice_frontier::Span<std::uint64_t> reachable_words;
  choice_frontier::Span<std::uint64_t> productive_words;
  choice_frontier::Span<std::uint64_t> frontier_cells;
  choice_frontier::Span<std::uint32_t> appended_specs;
  choice_frontier::Span<std::uint32_t> appended_masks;
  choice_frontier::Span<std::uint32_t> appended_parents;
  choice_frontier::Span<std::uint32_t> appended_depths;
  planner::Span<std::int32_t> default_labels;
  planner::Span<std::int32_t> override_labels;
  // Classifier/applications share the final compact group namespace for a
  // schema-derived ticket. Ordered sampling below retains original groups.
  planner::Span<std::int64_t> group_offsets;
  planner::Span<std::int32_t> group_ids;
  planner::Span<std::uint8_t> packed_rows;
  planner::Span<std::uint32_t> token_ids;
  planner::Span<std::uint32_t> token_class_ids;
  planner::Span<std::int32_t> application_sources;
  planner::Span<std::int32_t> application_targets;
  planner::Span<std::int32_t> application_groups;
  planner::Span<std::uint8_t> terminal;
  NativeTransferView transfer;
  // Borrowed under the same exact READY ticket lease as the executor. The
  // ordinary/special global mapping is native-produced, never reconstructed
  // from a Python oracle executor. An older/generic snapshot leaves available
  // false and must use the exact compatibility sampler.
  bool ordered_sampling_available = false;
  planner::OrderedSamplingInput ordered_sampling;
  planner::Span<std::int64_t> active_global_labels;
  planner::OrderedSamplingLabels sampling_labels;
  planner::Span<std::uint32_t> group_predicate_ids;
};

// Read-only request-local topology produced by the native planner before
// executor/classifier/transfer materialization.  Every span aliases one live
// planner slot and remains valid only while the matching ticket is terminal
// and unreleased.  The schema registry prefix is immutable; appended_* owns
// only the exact suffix materialized by this ticket.
struct NativeTopologyResultView {
  TicketStatus status = TicketStatus::kFree;
  std::uint64_t request_identity = 0;
  std::uint64_t generation = 0;
  std::uint64_t start_state = 0;
  std::uint32_t start_row = 0;
  std::uint32_t start_environment = 0;
  std::uint32_t horizon = 0;
  std::uint32_t schema_registry_count = 0;
  std::uint32_t registry_count = 0;
  std::uint32_t word_stride = 0;
  choice_frontier::Span<std::uint32_t> active_rows;
  choice_frontier::Span<std::uint64_t> reachable_words;
  choice_frontier::Span<std::uint64_t> productive_words;
  choice_frontier::Span<std::uint64_t> frontier_cells;
  choice_frontier::Span<std::uint32_t> appended_specs;
  choice_frontier::Span<std::uint32_t> appended_masks;
  choice_frontier::Span<std::uint32_t> appended_parents;
  choice_frontier::Span<std::uint32_t> appended_depths;
  std::uint32_t positions_visited = 0;
  std::int64_t fixed_point_position = -1;
  std::uint64_t state_visits = 0;
  std::uint64_t edge_visits = 0;
  std::uint64_t choice_applications = 0;
  std::uint64_t traversal_nanoseconds = 0;
  std::uint64_t productivity_nanoseconds = 0;
};

// Compatibility name for the Python materialization adapter.  Production
// native consumers use NativeExecutorDescriptor directly.

struct BooleanExecutorQuery {
  // All input and output spans have the same length.  active_indices address
  // compact topology rows; token_rows and group_ids address the packed
  // classifier result.  Outputs remain caller-owned.
  planner::Span<std::uint32_t> active_indices;
  planner::Span<std::uint32_t> token_rows;
  planner::Span<std::uint32_t> group_ids;
  planner::MutableSpan<std::uint32_t> active_rows;
  planner::MutableSpan<std::uint8_t> group_support;
};

class PersistentPlannerService final {
 public:
  PersistentPlannerService(std::shared_ptr<const RerootableSchemaSnapshot> snapshot,
                           ServiceCapacities capacities, bool diagnostics = false);
  // Internal cold-publication entry: snapshot must be immutable and have
  // passed Validate(). Python exposes this only through an admitted capsule.
  static std::shared_ptr<PersistentPlannerService> FromAdmittedSnapshot(
      std::shared_ptr<const RerootableSchemaSnapshot> snapshot,
      ServiceCapacities capacities, bool diagnostics = false);
  ~PersistentPlannerService();

  PersistentPlannerService(const PersistentPlannerService&) = delete;
  PersistentPlannerService& operator=(const PersistentPlannerService&) = delete;

  TicketStatus Reserve(const TicketInputView& input, TicketKey* key);
  TicketStatus Arm(const TicketKey& key);
  TicketDescriptor Poll(const TicketKey& key) const;
  TicketDescriptor Wait(const TicketKey& key, std::uint64_t timeout_ns);
  TicketStatus Cancel(const TicketKey& key);
  TicketStatus Release(const TicketKey& key);
  // Executor performs O(1) descriptor publication.  The caller must consume
  // its views before any concurrent Release or Close.  ConsumeBoolean keeps
  // the ticket lock through native consumption when that coordination is not
  // already guaranteed by the caller.
  TicketStatus Executor(const TicketKey& key,
                         NativeExecutorDescriptor* descriptor,
                         bool materialize_applications = true) const;
  TicketStatus WeightedMetadata(const TicketKey& key,
                                FaDecodePlannerWeightedMetadataV1* metadata) const;
  // Topology remains available when a later transfer pack is oversized.  It
  // is never returned for a failed/canceled/stale topology transaction.
  TicketStatus Topology(const TicketKey& key,
                        NativeTopologyResultView* topology) const;
  TicketStatus ConsumeBoolean(const TicketKey& key,
                              const BooleanExecutorQuery& query) const;
  TicketStatus Replay(const TicketKey& key,
                      planner::Span<std::int64_t> tokens,
                      planner::Span<std::int64_t> non_emitting_tokens,
                      std::uint32_t padding_core,
                      std::uint32_t padding_continuation,
                      std::int64_t pad_token,
                      NativeReplayResult* result) const;
  // The DMA owner attaches each slot before admission. Elastic owners may
  // grow its private slab during layout preflight, before any copy or model
  // publication. The callback must preserve ticket identity and pinned result.
  using TransferGrowth = std::function<TicketStatus(
      std::uint64_t, std::uint64_t, std::size_t, std::uint8_t**, std::size_t*)>;
  TicketStatus ConfigureTransferSlot(std::uint32_t slot, std::uint8_t* data,
                                     std::size_t capacity,
                                     TransferGrowth growth = {});
  TicketStatus UnconfigureTransferSlot(std::uint32_t slot,
                                       const std::uint8_t* expected_data);
  // Detach the owner's callback after its worker becomes terminal, even if
  // a later CUDA fence fails and raw slab/lease ownership must be retained.
  TicketStatus ClearTransferGrowth(std::uint32_t slot,
                                   const std::uint8_t* expected_data);
  TicketStatus AcquireTransferLease(const TicketKey& key);
  // kFree confirms the lease was released, independently of ticket status.
  TicketStatus ReleaseTransferLease(const TicketKey& key);
  TicketStatus Transfer(const TicketKey& key, NativeTransferView* view) const;
  void Close();

  const ServiceCapacities& capacities() const { return capacities_; }
  // Capacity of this service's team, not a claim that every dispatch uses it.
  std::size_t parallel_team_width() const { return parallel_ ? parallel_->width() : 1; }
  std::size_t slot_resident_bytes() const;
  bool closed() const { return closed_.load(std::memory_order_acquire); }

 private:
  struct Slot;
  PersistentPlannerService(std::shared_ptr<const RerootableSchemaSnapshot> snapshot,
                           ServiceCapacities capacities, bool diagnostics,
                           bool admitted);

  bool Matches(const Slot& slot, const TicketKey& key) const;
  TicketDescriptor Describe(const Slot& slot) const;
  TicketStatus ExecutorLocked(const TicketKey& key,
                               NativeExecutorDescriptor* descriptor,
                               bool materialize_applications = true) const;
  void PublishTerminal(Slot* slot, TicketStatus status,
                       std::uint64_t worker_nanoseconds,
                       std::uint32_t error_domain,
                       std::uint32_t error_code,
                       const choice_frontier::RerootableTopologyOutput* output);
  void WorkerMain();
  void RunTicket(Slot* slot);
  TicketStatus PackTransfer(Slot* slot,
                            const choice_frontier::RerootableTopologyOutput& output,
                            bool prepare_only = false);
  TicketStatus MaterializeExecutor(
      Slot* slot,
      const choice_frontier::RerootableTopologyOutput& output,
      std::uint32_t* error_code);
  TicketStatus DeriveClassifierInputs(Slot* slot);
  TicketStatus ParallelApplications(Slot* slot,
      const choice_frontier::RerootableTopologyOutput& output);
  template <class F> bool ParallelFor(std::size_t count, std::size_t grain, F&& fn) {
    if (parallel_) return parallel_->For(count, grain, std::forward<F>(fn));
    if (count) fn(0, count);
    return false;
  }
  void InvalidateSlot(Slot* slot);

  std::shared_ptr<const RerootableSchemaSnapshot> snapshot_;
  // Universal (partition,outcome) -> global label. Never stores a BLOCK map.
  std::vector<std::int32_t> default_global_labels_, override_global_labels_;
  ServiceCapacities capacities_;
  bool diagnostics_enabled_ = false;
  planner_parallel::Team* parallel_ = nullptr; // SERVICE-owned team; no schema payload
  std::vector<std::unique_ptr<Slot>> slots_;
  mutable std::mutex mutex_;
  std::condition_variable work_ready_;
  std::condition_variable state_changed_;
  std::atomic<bool> closed_{false};
  std::thread worker_;
};

}  // namespace fa_decode::planner_service
