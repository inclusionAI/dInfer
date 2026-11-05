#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include "planner_diagnostics.hpp"

namespace fa_decode::planner_parallel { class Team; }

namespace fa_decode::choice_frontier {

enum class Status : std::uint32_t {
  kOk = 0,
  kInvalidInput = 1,
  kInsufficientOutput = 2,
  kOverflow = 3,
  kCanceled = 4,
};

template <typename T>
struct Span {
  const T* data = nullptr;
  std::size_t size = 0;
};

template <typename T>
struct MutableSpan {
  T* data = nullptr;
  std::size_t size = 0;
};

template <typename T>
inline bool ValidSpan(Span<T> span) {
  return span.size == 0 || span.data != nullptr;
}

template <typename T>
inline bool ValidSpan(MutableSpan<T> span) {
  return span.size == 0 || span.data != nullptr;
}

// Number of uint64 words required for one live registry prefix.  Use division
// instead of (count + 63) so the maximum size_t value remains well-defined.
inline constexpr std::size_t RegistryWordCount(std::size_t count) {
  return count / 64 + (count % 64 != 0 ? 1 : 0);
}

struct ExpandCellsInput {
  const std::uint32_t* active_rows = nullptr;
  std::size_t active_count = 0;
  const std::uint64_t* reachable_words = nullptr;
  std::size_t word_stride = 0;
  const std::uint32_t* state_core_ids = nullptr;
  const std::uint32_t* state_continuation_ids = nullptr;
  std::size_t state_count = 0;
  std::size_t core_count = 0;
};

struct ExpandCellsOutput {
  std::int64_t* coordinates = nullptr;
  std::size_t coordinate_capacity = 0;
  std::int64_t* core_offsets = nullptr;
  std::size_t core_offset_capacity = 0;
  std::size_t cell_count = 0;
  // Optional compact index aligned with ExpandCellsInput::active_rows. Entry
  // i is the first cell emitted for active row i; the final entry is
  // cell_count. Cells within a row remain environment-sorted.
  std::size_t* active_row_cell_offsets = nullptr;
  std::size_t active_row_cell_offset_capacity = 0;
};

// Immutable topology/program/registry columns. Dynamic start/H and all
// request-local workspace are deliberately absent.
struct RerootableTopologyView {
  Span<std::uint32_t> row_offsets;
  Span<std::uint32_t> transition_targets;
  Span<std::int32_t> transition_effects;
  Span<std::uint8_t> productivity_modes;
  Span<std::int32_t> productivity_effects;
  Span<std::uint32_t> spec_field_counts;
  Span<std::uint32_t> spec_required_masks;
  Span<std::uint32_t> registry_specs;
  Span<std::uint32_t> registry_masks;
  Span<std::uint32_t> registry_parents;
  Span<std::uint32_t> registry_depths;
  Span<std::uint32_t> effect_step_offsets;
  Span<std::uint32_t> step_program_offsets;
  Span<std::uint8_t> step_commits;
  Span<std::uint32_t> program_op_offsets;
  Span<std::uint8_t> op_kinds;
  Span<std::uint32_t> op_specs;
  Span<std::int32_t> op_fields;
  // Optional cold canonical union. Pair high word is effect+1 (0=identity).
  Span<std::uint32_t> union_row_offsets, union_pair_ids, union_effect_counts;
  Span<std::uint64_t> union_pairs;
  // Optional shared ordered chunks. Row offsets index union_row_chunks;
  // chunk offsets index union_pair_ids. Pair order is never changed.
  Span<std::uint32_t> union_chunk_offsets, union_row_chunks;
};

struct RerootableTopologyInput {
  std::uint32_t start_row = 0;
  std::uint32_t start_environment = 0;
  std::uint32_t horizon = 0;
};

// Proof that one persistent caller-owned registry has the immutable schema
// prefix installed. Source and destination identities prevent a prepared
// token from being reused with another snapshot or slot. Entries beyond
// initial_count remain transaction-local scratch.
struct RerootableTopologyPreparedRegistryPrefix {
  const void* snapshot_identity = nullptr;
  const std::uint32_t* source_specs = nullptr;
  const std::uint32_t* source_masks = nullptr;
  const std::uint32_t* source_parents = nullptr;
  const std::uint32_t* source_depths = nullptr;
  std::uint32_t* destination_specs = nullptr;
  std::uint32_t* destination_masks = nullptr;
  std::uint32_t* destination_parents = nullptr;
  std::uint32_t* destination_depths = nullptr;
  std::size_t initial_count = 0;
  std::size_t capacity = 0;
};

// Mutable ticket-slot state. The state belongs to exactly one caller-owned
// workspace and is never shared across concurrent transactions. It lets a
// reused slot clear only rows touched by its previous transaction and reuse
// preallocated epoch tables without retaining any request result. Persistent
// services may additionally retain only the immutable schema registry prefix.
struct RerootableTopologyState {
  std::size_t touched_row_count = 0;
  std::size_t matrix_word_stride = 0;
  // High-water word count that may contain bits in any touched matrix row.
  // This is request-slot-local cleanup state, not a retained result.
  std::size_t matrix_live_word_count = 0;
  std::uint32_t touched_row_epoch = 0;
  std::uint32_t target_epoch = 0;
  std::uint32_t group_hash_epoch = 0;
  std::uint32_t registry_hash_epoch = 0;
  // A prepared immutable registry prefix owns the stable portion of the
  // slot-local hash table.  Per-ticket appended environments journal only
  // their newly occupied buckets, allowing the next ticket to remove the
  // dynamic overlay without rebuilding the universal prefix.
  std::uint32_t prepared_registry_hash_epoch = 0;
  std::size_t prepared_registry_hash_count = 0;
  std::size_t dynamic_registry_hash_bucket_count = 0;
  RerootableTopologyPreparedRegistryPrefix prepared_registry_prefix;
};

struct EffectMemoEntry {
  std::uint64_t key = 0;
  std::uint32_t epoch = 0, target = 0;
  bool valid = false;
};
// Optional production scratch. All values are reset logically per transaction;
// no dynamic result may be inherited by another sample.
struct FrontierOptimizationWorkspace {
  MutableSpan<EffectMemoEntry> effects, programs;
  MutableSpan<std::uint64_t> effect_row, row_hashes, row_counts;
  MutableSpan<std::uint32_t> row_widths, following_stamps;
  std::uint32_t memo_epoch = 0, following_epoch = 0;
  MutableSpan<std::uint32_t> following_widths, reachable_stamps;
  MutableSpan<std::uint32_t> union_sources, union_plain;
  MutableSpan<std::uint64_t> union_choices;
  std::size_t union_source_count = 0, union_plain_count = 0, union_choice_count = 0;
  std::uint64_t union_edges = 0, union_effect_edges = 0;
  std::size_t effect_dirty_width = 0;
  bool effect_row_initialized = false;
  MutableSpan<std::uint32_t> union_pair_stamps;
  std::uint32_t union_pair_epoch = 0;
  MutableSpan<std::uint32_t> union_chunk_stamps;
};

// Bounded, slot-owned speculative tails; never a full registry per worker.
// Candidates are evaluated against one immutable prefix, then interned in
// original source/program order. The depth column doubles as the ID remap
// after evaluation has joined. No per-dispatch allocations.
inline constexpr std::size_t kStateBatchQueries = 256;
inline constexpr std::size_t kStateBatchNodes = 64;
struct StateBatchQuery {
  std::uint32_t source = 0, target = 0, nodes = 0;
  Status status = Status::kOk;
  bool valid = false;
};
struct StateBatchWorkspace {
  MutableSpan<std::uint32_t> storage;
  MutableSpan<StateBatchQuery> queries;
};

// Every span is caller-owned scratch. Ordinary transactions retain no pointer;
// an explicitly prepared persistent state retains only verified registry
// source/destination identities.
struct RerootableTopologyWorkspace {
  MutableSpan<std::uint32_t> registry_specs;
  MutableSpan<std::uint32_t> registry_masks;
  MutableSpan<std::uint32_t> registry_parents;
  MutableSpan<std::uint32_t> registry_depths;
  MutableSpan<std::uint64_t> reachable_words;
  MutableSpan<std::uint64_t> frontier_words;
  MutableSpan<std::uint64_t> following_words;
  MutableSpan<std::uint32_t> frontier_order;
  MutableSpan<std::uint32_t> following_order;
  MutableSpan<std::uint32_t> next_order;
  MutableSpan<std::uint32_t> group_representatives;
  MutableSpan<std::uint32_t> group_heads;
  MutableSpan<std::uint32_t> group_tails;
  MutableSpan<std::uint32_t> next_group_source;
  MutableSpan<std::uint32_t> target_stamps;
  MutableSpan<std::uint32_t> plain_targets;
  MutableSpan<std::uint64_t> choice_targets;
  MutableSpan<std::uint32_t> touched_rows;
  MutableSpan<std::uint32_t> touched_row_stamps;
  MutableSpan<std::uint32_t> group_hash_groups;
  MutableSpan<std::uint32_t> group_hash_stamps;
  MutableSpan<std::uint32_t> registry_hash_indices;
  MutableSpan<std::uint32_t> registry_hash_stamps;
  MutableSpan<std::uint32_t> dynamic_registry_hash_buckets;
  RerootableTopologyState* state = nullptr;
  FrontierOptimizationWorkspace* optimization = nullptr;
  const std::atomic<bool>* cancel = nullptr;
  planner_diagnostics::Record* diagnostics = nullptr;
  // Optional native-only team. Registry creation remains ordered.
  planner_parallel::Team* parallel = nullptr;
  MutableSpan<std::uint64_t> parallel_sort_scratch;
  bool work_balanced = false;
  StateBatchWorkspace* state_batch = nullptr;
};

// Compact caller-owned result buffers. Registry columns remain in workspace;
// registry_count identifies their valid prefix.
struct RerootableTopologyOutput {
  MutableSpan<std::uint32_t> active_rows;
  MutableSpan<std::uint64_t> reachable_words;
  MutableSpan<std::uint64_t> productive_words;
  MutableSpan<std::uint64_t> frontier_cells_by_position;
  std::size_t active_count = 0;
  std::size_t registry_count = 0;
  std::size_t word_stride = 0;
  std::size_t frontier_count = 0;
  std::uint32_t positions_visited = 0;
  std::int64_t fixed_point_position = -1;
  std::uint64_t state_visits = 0;
  std::uint64_t edge_visits = 0;
  std::uint64_t choice_applications = 0;
  std::uint64_t traversal_nanoseconds = 0;
  std::uint64_t productivity_nanoseconds = 0;
  std::uint64_t initialization_nanoseconds = 0;
  std::uint64_t selection_nanoseconds = 0;
  std::uint64_t export_nanoseconds = 0;
};

// Read-only view of the request-slot registry closure and the exact
// open-addressing index built while materializing that closure. Entries in
// the backing registry/index beyond registry_count are transaction-local
// productivity scratch and must never be returned by lookup-only users.
struct RerootableTopologyRegistryIndexView {
  MutableSpan<std::uint32_t> registry_specs;
  MutableSpan<std::uint32_t> registry_masks;
  MutableSpan<std::uint32_t> registry_parents;
  MutableSpan<std::uint32_t> registry_depths;
  std::size_t registry_count = 0;
  MutableSpan<std::uint32_t> hash_indices;
  MutableSpan<std::uint32_t> hash_stamps;
  std::uint32_t hash_epoch = 0;
  // Disjoint caller-owned fallback storage with the same registry capacity.
  // Only speculative tail indices are written on a closure miss. Prefix reads
  // borrow the published columns/index; capacity/overflow and numeric order
  // remain identical to the legacy copy-and-resolve path.
  MutableSpan<std::uint32_t> fallback_specs;
  MutableSpan<std::uint32_t> fallback_masks;
  MutableSpan<std::uint32_t> fallback_parents;
  MutableSpan<std::uint32_t> fallback_depths;
  // Optional index for the private speculative tail. Published prefix entries
  // are looked up through the original closure index, never copied/rehashed.
  MutableSpan<std::uint32_t> fallback_hash_indices{};
  MutableSpan<std::uint32_t> fallback_hash_stamps{};
  std::uint32_t* fallback_hash_epoch = nullptr;
  planner_diagnostics::Record* diagnostics = nullptr;
};

Status ValidateRerootableTopology(const RerootableTopologyView& topology);

// Decide whether the immutable four-column registry prefix fits one caller
// supplied resident cap. This inspects only span validity/sizes and performs
// overflow-checked byte accounting; it never reads registry contents.
Status EvaluateRerootableTopologyRegistryPrefixAdmission(
    const RerootableTopologyView& topology,
    std::size_t resident_cap_bytes,
    std::size_t* resident_bytes,
    bool* admitted);

// Advance one reusable stamp epoch. A wrapped counter clears the complete
// caller-owned stamp table before publishing epoch one again.
Status AdvanceWorkspaceEpoch(MutableSpan<std::uint32_t> stamps,
                             std::uint32_t* epoch,
                             std::uint32_t* value);

Status MaterializeRerootableTopology(
    const RerootableTopologyView& topology,
    const RerootableTopologyInput& input,
    RerootableTopologyWorkspace* workspace,
    RerootableTopologyOutput* output);

// Internal fast path for an immutable view already accepted by
// ValidateRerootableTopology. Dynamic start/H, caller spans and capacities
// are still checked on every transaction.
Status MaterializeRerootableTopologyTrusted(
    const RerootableTopologyView& topology,
    const RerootableTopologyInput& input,
    RerootableTopologyWorkspace* workspace,
    RerootableTopologyOutput* output);

// Install an immutable snapshot's initial registry prefix into one persistent
// caller-owned slot. This is a one-time setup operation, not a ticket path.
Status PrepareRerootableTopologyRegistryPrefixTrusted(
    const RerootableTopologyView& topology,
    const void* immutable_snapshot_identity,
    MutableSpan<std::uint32_t> registry_specs,
    MutableSpan<std::uint32_t> registry_masks,
    MutableSpan<std::uint32_t> registry_parents,
    MutableSpan<std::uint32_t> registry_depths,
    RerootableTopologyState* state);

// Persistent-slot fast path. It accepts only the exact snapshot and registry
// storage installed by PrepareRerootableTopologyRegistryPrefixTrusted.
Status MaterializeRerootableTopologyPreparedPrefixTrusted(
    const RerootableTopologyView& topology,
    const void* immutable_snapshot_identity,
    const RerootableTopologyInput& input,
    RerootableTopologyWorkspace* workspace,
    RerootableTopologyOutput* output);

// Resolve one immutable choice program against a completed request-local
// registry.  The registry spans are caller owned and may contain spare
// capacity, while ``registry_count`` identifies the closed valid prefix.
// Application edges that would create an environment outside that closure
// are reported as invalid applications rather than extending solver cells.
Status ResolveChoiceEffect(
    const RerootableTopologyView& topology,
    MutableSpan<std::uint32_t> registry_specs,
    MutableSpan<std::uint32_t> registry_masks,
    MutableSpan<std::uint32_t> registry_parents,
    MutableSpan<std::uint32_t> registry_depths,
    std::size_t registry_count, std::uint32_t source,
    std::int32_t effect, bool* valid, std::uint32_t* target);

// Exact CPU replay uses a request-owned registry, not the closed solver-cell
// registry. The caller supplies spare capacity and publishes the new prefix
// only after the whole replay/adoption transaction succeeds.
Status AppendChoiceEffectTrusted(
    const RerootableTopologyView& topology,
    MutableSpan<std::uint32_t> specs, MutableSpan<std::uint32_t> masks,
    MutableSpan<std::uint32_t> parents, MutableSpan<std::uint32_t> depths,
    std::size_t* count, std::uint32_t source, std::int32_t effect,
    bool* valid, std::uint32_t* target);

// Indexed request-owned registry operations shared by both compiler backends.
// Reindex rebuilds the hash; Intern and Append may extend the live prefix.
// Append preserves intermediate nodes on capacity failure, so callers must
// retain the returned count before growing storage and retrying.
Status ReindexChoiceRegistryTrusted(const RerootableTopologyRegistryIndexView& registry);
Status InternChoiceEnvironmentIndexedTrusted(
    const RerootableTopologyRegistryIndexView& registry, std::size_t* count,
    std::uint32_t spec, std::uint32_t mask, std::uint32_t parent,
    std::uint32_t* target);
Status AppendChoiceEffectIndexedTrusted(
    const RerootableTopologyView& topology,
    const RerootableTopologyRegistryIndexView& registry, std::size_t* count,
    FrontierOptimizationWorkspace* optimization, std::uint32_t source,
    std::int32_t effect, bool* valid, std::uint32_t* target);

// Exact non-publishing evaluation against a frozen env prefix. Temporary
// intermediate nodes live in caller-owned compact columns, never the request.
Status EvaluateChoiceEffectReadOnlyTrusted(
    const RerootableTopologyView& topology,
    const RerootableTopologyRegistryIndexView& registry,
    MutableSpan<std::uint32_t> scratch, std::uint32_t source,
    std::int32_t effect, bool* valid, std::uint32_t* target);

// Lookup-only against an already closed registry: a missing environment
// invalidates the application without appending or changing environment IDs.
// Hash collisions use exact column comparison. Topology must have passed
// ValidateRerootableTopology; registry/index spans are checked on each call.
Status ResolveChoiceEffectIndexedTrusted(
    const RerootableTopologyView& topology,
    const RerootableTopologyRegistryIndexView& registry,
    std::uint32_t source, std::int32_t effect, bool* valid,
    std::uint32_t* target);

inline unsigned CountBits(std::uint64_t value) {
#if defined(_MSC_VER)
  unsigned count = 0;
  while (value != 0) {
    value &= value - 1;
    ++count;
  }
  return count;
#else
  return static_cast<unsigned>(__builtin_popcountll(value));
#endif
}

inline unsigned LeastBit(std::uint64_t value) {
#if defined(_MSC_VER)
  unsigned bit = 0;
  while (((value >> bit) & 1U) == 0) ++bit;
  return bit;
#else
  return static_cast<unsigned>(__builtin_ctzll(value));
#endif
}

inline Status ValidateExpandedCellSchema(const ExpandCellsInput& input) {
  if (input.core_count == 0 ||
      (input.state_count != 0 &&
       (input.state_core_ids == nullptr ||
        input.state_continuation_ids == nullptr))) {
    return Status::kInvalidInput;
  }
  for (std::size_t row = 0; row < input.state_count; ++row) {
    if (input.state_core_ids[row] >= input.core_count ||
        (row != 0 &&
         (input.state_core_ids[row - 1] > input.state_core_ids[row] ||
          (input.state_core_ids[row - 1] == input.state_core_ids[row] &&
           input.state_continuation_ids[row - 1] >=
               input.state_continuation_ids[row])))) {
      return Status::kInvalidInput;
    }
  }
  return Status::kOk;
}

inline Status CountExpandedCellsTrusted(const ExpandCellsInput& input,
                                        std::int64_t* core_offsets,
                                        std::size_t core_offset_capacity,
                                        std::size_t* cell_count) {
  if (cell_count == nullptr || input.word_stride == 0 || input.core_count == 0 ||
      core_offsets == nullptr || core_offset_capacity < input.core_count + 1 ||
      (input.active_count != 0 &&
       (input.active_rows == nullptr || input.reachable_words == nullptr)) ||
      (input.state_count != 0 &&
       (input.state_core_ids == nullptr ||
        input.state_continuation_ids == nullptr))) {
    return Status::kInvalidInput;
  }
  for (std::size_t index = 0; index < input.active_count; ++index) {
    if (input.active_rows[index] >= input.state_count ||
        (index != 0 &&
         input.active_rows[index - 1] >= input.active_rows[index])) {
      return Status::kInvalidInput;
    }
  }
  for (std::size_t core = 0; core <= input.core_count; ++core) {
    core_offsets[core] = 0;
  }
  std::uint64_t total = 0;
  for (std::size_t index = 0; index < input.active_count; ++index) {
    std::uint64_t row_cells = 0;
    for (std::size_t word = 0; word < input.word_stride; ++word) {
      row_cells += CountBits(
          input.reachable_words[index * input.word_stride + word]);
    }
    if (row_cells > std::numeric_limits<std::uint64_t>::max() - total) {
      return Status::kOverflow;
    }
    total += row_cells;
    const std::size_t core =
        input.state_core_ids[input.active_rows[index]];
    if (row_cells > static_cast<std::uint64_t>(
                        std::numeric_limits<std::int64_t>::max() -
                        core_offsets[core + 1])) {
      return Status::kOverflow;
    }
    core_offsets[core + 1] += static_cast<std::int64_t>(row_cells);
  }
  for (std::size_t core = 1; core <= input.core_count; ++core) {
    if (core_offsets[core] >
        std::numeric_limits<std::int64_t>::max() - core_offsets[core - 1]) {
      return Status::kOverflow;
    }
    core_offsets[core] += core_offsets[core - 1];
  }
  if (total > std::numeric_limits<std::size_t>::max()) {
    return Status::kOverflow;
  }
  *cell_count = static_cast<std::size_t>(total);
  return Status::kOk;
}

inline Status CountExpandedCells(const ExpandCellsInput& input,
                                 std::int64_t* core_offsets,
                                 std::size_t core_offset_capacity,
                                 std::size_t* cell_count) {
  const Status validated = ValidateExpandedCellSchema(input);
  if (validated != Status::kOk) return validated;
  return CountExpandedCellsTrusted(input, core_offsets, core_offset_capacity,
                                   cell_count);
}

inline Status ExpandCellsIntoImpl(const ExpandCellsInput& input,
                                  ExpandCellsOutput* output,
                                  bool schema_validated) {
  if (output == nullptr || output->core_offsets == nullptr) {
    return Status::kInvalidInput;
  }
  std::size_t count = 0;
  const Status counted = schema_validated
      ? CountExpandedCellsTrusted(input, output->core_offsets,
                                  output->core_offset_capacity, &count)
      : CountExpandedCells(input, output->core_offsets,
                           output->core_offset_capacity, &count);
  if (counted != Status::kOk) return counted;
  const bool row_offsets_requested =
      output->active_row_cell_offsets != nullptr ||
      output->active_row_cell_offset_capacity != 0;
  if (row_offsets_requested &&
      (output->active_row_cell_offsets == nullptr ||
       input.active_count == std::numeric_limits<std::size_t>::max() ||
       output->active_row_cell_offset_capacity < input.active_count + 1)) {
    return Status::kInvalidInput;
  }
  if (count == 0 || output->coordinates == nullptr ||
      count > output->coordinate_capacity / 3) {
    return count == 0 ? Status::kInvalidInput : Status::kInsufficientOutput;
  }
  std::size_t cursor = 0;
  for (std::size_t index = 0; index < input.active_count; ++index) {
    if (row_offsets_requested) output->active_row_cell_offsets[index] = cursor;
    const std::uint32_t row = input.active_rows[index];
    for (std::size_t word_index = 0; word_index < input.word_stride;
         ++word_index) {
      std::uint64_t word =
          input.reachable_words[index * input.word_stride + word_index];
      while (word != 0) {
        const unsigned bit = LeastBit(word);
        output->coordinates[cursor * 3] = input.state_core_ids[row];
        output->coordinates[cursor * 3 + 1] =
            input.state_continuation_ids[row];
        output->coordinates[cursor * 3 + 2] =
            static_cast<std::int64_t>(word_index * 64 + bit);
        ++cursor;
        word &= word - 1;
      }
    }
  }
  if (row_offsets_requested)
    output->active_row_cell_offsets[input.active_count] = cursor;
  if (cursor != count) return Status::kInvalidInput;
  output->cell_count = count;
  return Status::kOk;
}

inline Status ExpandCellsInto(const ExpandCellsInput& input,
                              ExpandCellsOutput* output) {
  return ExpandCellsIntoImpl(input, output, false);
}

inline Status ExpandCellsIntoTrusted(const ExpandCellsInput& input,
                                     ExpandCellsOutput* output) {
  return ExpandCellsIntoImpl(input, output, true);
}

}  // namespace fa_decode::choice_frontier
