#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include "planner_diagnostics.hpp"

namespace fa_decode::planner {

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

// Allocation-free identity intersection in cell-rank coordinates. A bit
// absent from BOTH sets creates no rank gap; their symmetric difference does.
template <typename Emit>
bool EmitIdentityWordRanges(std::uint64_t source, std::uint64_t target,
                           std::uint32_t source_base, std::uint32_t target_base,
                           Emit&& emit) {
  auto both = source & target;
  while (both) {
    const auto bit = static_cast<unsigned>(__builtin_ctzll(both));
    const auto lower = (UINT64_C(1) << bit) - 1;
    const auto boundary = (source ^ target) & ~lower;
    const auto limit = boundary ? (boundary & (~boundary + 1)) - 1 : UINT64_MAX;
    const auto run = both & limit;
    if (!emit(source_base + __builtin_popcountll(source & lower),
              target_base + __builtin_popcountll(target & lower),
              static_cast<std::uint32_t>(__builtin_popcountll(run)))) return false;
    both &= ~run;
  }
  return true;
}

// Immutable, schema-universal classifier state. Dynamic start/H/generation and
// request-local topology are deliberately absent.
struct ClassifierSchemaSnapshotView {
  Span<std::uint32_t> ordinary_token_ids;
  Span<std::uint32_t> partition_defaults;
  Span<std::uint32_t> partition_override_offsets;
  Span<std::uint32_t> override_outcomes;
  Span<std::uint32_t> membership_offsets;
  Span<std::uint8_t> membership_tokens_u32be;
  // Optional schema-built inverse index.  Standalone compatibility callers
  // may leave these empty. Once canonical signature classes exist, the
  // persistent snapshot can discard the construction-only token CSR while
  // retaining the override -> partition map used by those classes.
  Span<std::uint32_t> token_override_offsets;
  Span<std::uint32_t> token_override_ids;
  Span<std::uint32_t> override_partition_ids;
  // Canonical first-wins override signatures.  Each ordinary token appears
  // exactly once in class_token_indices; a class applies one override slice
  // and then fans the resulting row out to all member tokens.
  Span<std::uint32_t> class_override_offsets;
  Span<std::uint32_t> class_override_ids;
  Span<std::uint32_t> class_token_offsets;
  Span<std::uint32_t> class_token_indices;
  Span<std::uint32_t> ordinary_class_ids;
  // Capsule-built schema statistic. Zero means a compatibility view did not
  // retain the statistic and must use the binary-search plan path.
  std::size_t max_labels_per_partition = 0;
  // Optional override -> shared raw membership row. Empty means legacy identity.
  Span<std::uint32_t> membership_row_ids{};
};

template <typename T>
inline bool ValidSpan(Span<T> span) {
  return span.size == 0 || span.data != nullptr;
}

template <typename T>
inline bool ValidSpan(MutableSpan<T> span) {
  return span.size == 0 || span.data != nullptr;
}

// POD input for one future planner transaction. Identity scalars are carried
// for generation validation but never retained in the schema snapshot.
struct ClassifierPlanInput {
  std::uint64_t start_state = 0;
  std::uint32_t start_environment = 0;
  std::uint32_t horizon = 0;
  std::uint64_t generation = 0;
  Span<std::uint64_t> active_codes;
  Span<std::int64_t> edge_label_ids;
  Span<std::int64_t> group_label_lengths;
  std::size_t total_label_count = 0;
};

// All output and workspace ownership belongs to the caller. No core routine
// allocates, touches Python, or retains any pointer after returning.
struct ClassifierPlanOutput {
  MutableSpan<std::int32_t> default_labels;
  MutableSpan<std::int32_t> override_labels;
  MutableSpan<std::int64_t> group_offsets;
  MutableSpan<std::int32_t> group_ids;
  MutableSpan<std::uint64_t> label_counts;
  MutableSpan<std::int64_t> label_cursors;
};

struct ClassifierRowsInput {
  Span<std::uint32_t> token_ids;
  Span<std::uint32_t> special_token_ids;
  Span<std::int32_t> default_labels;
  Span<std::int32_t> override_labels;
  Span<std::int64_t> group_offsets;
  Span<std::int32_t> group_ids;
  std::size_t ordinary_label_count = 0;
  std::size_t group_count = 0;
  // Run weights compress only Boolean incidences, never ordered labels.
  Span<std::uint32_t> group_weights{};
  bool native_constructed_csr = false;
  bool native_token_classes = false;
  // Producer proves sorted first-wins signatures and partition-specific labels.
  // Generic aliases/multisets retain the signed-histogram reference path.
  bool native_partition_labels = false;
  const std::atomic<bool>* cancel = nullptr;
  planner_diagnostics::Record* diagnostics = nullptr;
};

struct ClassifierRowsOutput {
  MutableSpan<std::uint8_t> packed_rows;
  MutableSpan<std::uint8_t> base_row;
  MutableSpan<std::uint32_t> base_group_counts;
  MutableSpan<std::int32_t> group_deltas;
  MutableSpan<std::uint32_t> group_delta_stamps;
  MutableSpan<std::uint32_t> touched_groups;
  MutableSpan<std::uint32_t> ordinary_output_indices;
  // Optional compact dictionary output used by the persistent planner.  When
  // present, rows are emitted once per schema signature class plus one class
  // per active special token, and token_class_ids maps the merged token table
  // onto that dictionary.  Standalone compatibility callers leave these
  // empty and receive the legacy dense packed_rows output.
  MutableSpan<std::uint8_t> class_packed_rows;
  MutableSpan<std::uint32_t> token_class_ids;
  std::size_t* packed_class_count = nullptr;
  // Optional caller-owned workspace for exact cross-class multiset deltas.
  // Unlike a sorted merge this also handles unsorted/duplicate event IDs.
  MutableSpan<std::int64_t> signature_event_deltas{};
  MutableSpan<std::uint32_t> signature_event_stamps{};
  MutableSpan<std::uint32_t> signature_touched_events{};
  // Optional BLOCK-local dictionary relocation. Hashes index exact bit rows;
  // running fingerprints are updated only at changed bits (no matrix digest).
  MutableSpan<std::uint32_t> class_relocation{}, class_hash_slots{};
  MutableSpan<std::uint64_t> class_hashes{};
  // BLOCK-local projection: one pair per override, then one exact signed
  // histogram per class. With these spans the signature workspace above is
  // indexed by LABEL, not override ID. Never rescan a representative class.
  MutableSpan<std::uint64_t> projected_event_pairs{};
  MutableSpan<std::int64_t> previous_label_counts{};
  MutableSpan<std::uint32_t> previous_touched_labels{};
  // Bounded sparse histogram dictionary. Equality reads stored (label,count)
  // pairs against the current stamped histogram, with no sorting or rescans.
  // Arena exhaustion only disables admission, never changes Boolean results.
  MutableSpan<std::uint32_t> signature_slots{}, signature_offsets{}, signature_lengths{};
  MutableSpan<std::uint64_t> signature_keys{};
  MutableSpan<std::uint32_t> signature_labels{};
  MutableSpan<std::int64_t> signature_counts{};
  // Native exact projected signatures: one (before,after) pair per partition.
  // BLOCK-local scratch/arena; no schema or cross-request output cache.
  MutableSpan<std::uint64_t> projected_event_keys{}, signature_pairs{}, signature_pair_arena{};
};

inline bool OrderedOffsets(Span<std::uint32_t> offsets,
                           std::size_t terminal) {
  if (!ValidSpan(offsets) || offsets.size == 0 || offsets.data[0] != 0 ||
      offsets.data[offsets.size - 1] != terminal) {
    return false;
  }
  for (std::size_t index = 1; index < offsets.size; ++index) {
    if (offsets.data[index] < offsets.data[index - 1]) return false;
  }
  return true;
}

inline Status ValidateClassifierLayout(
    const ClassifierSchemaSnapshotView& snapshot) {
  if (!ValidSpan(snapshot.partition_defaults) ||
      !ValidSpan(snapshot.partition_override_offsets) ||
      !ValidSpan(snapshot.override_outcomes)) {
    return Status::kInvalidInput;
  }
  const std::size_t partition_count = snapshot.partition_defaults.size;
  const std::size_t override_count = snapshot.override_outcomes.size;
  if (partition_count > std::numeric_limits<std::uint32_t>::max()) {
    return Status::kOverflow;
  }
  if (snapshot.partition_override_offsets.size != partition_count + 1 ||
      !OrderedOffsets(snapshot.partition_override_offsets, override_count)) {
    return Status::kInvalidInput;
  }
  if ((partition_count == 0 && snapshot.max_labels_per_partition != 0) ||
      (partition_count != 0 && snapshot.max_labels_per_partition != 0 &&
       snapshot.max_labels_per_partition > override_count &&
       snapshot.max_labels_per_partition - override_count != 1)) {
    return Status::kInvalidInput;
  }
  return Status::kOk;
}

inline std::size_t MaxClassifierLabelsPerPartition(
    const ClassifierSchemaSnapshotView& snapshot) {
  std::size_t maximum = 0;
  for (std::size_t partition = 0;
       partition < snapshot.partition_defaults.size; ++partition) {
    maximum = std::max(
        maximum,
        static_cast<std::size_t>(
            snapshot.partition_override_offsets.data[partition + 1] -
            snapshot.partition_override_offsets.data[partition]) +
            1);
  }
  return maximum;
}

inline std::uint32_t ReadBigEndianU32(const std::uint8_t* data);

inline Status ValidateSnapshot(const ClassifierSchemaSnapshotView& snapshot) {
  if (!ValidSpan(snapshot.ordinary_token_ids) ||
      !ValidSpan(snapshot.membership_offsets) ||
      !ValidSpan(snapshot.membership_tokens_u32be) ||
      !ValidSpan(snapshot.membership_row_ids)) {
    return Status::kInvalidInput;
  }
  const std::size_t override_count = snapshot.override_outcomes.size;
  const Status layout_status = ValidateClassifierLayout(snapshot);
  if (layout_status != Status::kOk) return layout_status;
  // A native-owned snapshot may keep only the exact canonical signatures.
  // The builder validates the full source first; absence is legal only with
  // the complete class index validated below, never for a legacy view.
  const bool memberships_absent = snapshot.membership_offsets.size == 0 &&
      snapshot.membership_tokens_u32be.size == 0;
  const bool shared_rows = snapshot.membership_row_ids.size != 0;
  if ((!memberships_absent &&
       (snapshot.membership_offsets.size == 0 ||
        (!shared_rows && snapshot.membership_offsets.size != override_count + 1) ||
        (shared_rows && snapshot.membership_row_ids.size != override_count) ||
        !OrderedOffsets(snapshot.membership_offsets,
                        snapshot.membership_tokens_u32be.size / 4) ||
        snapshot.membership_tokens_u32be.size % 4 != 0)) ||
      (memberships_absent && snapshot.class_override_offsets.size == 0)) {
    return Status::kInvalidInput;
  }
  for (std::size_t index = 0; index < snapshot.membership_row_ids.size; ++index) {
    if (memberships_absent || snapshot.membership_row_ids.data[index] >=
        snapshot.membership_offsets.size - 1) return Status::kInvalidInput;
  }
  for (std::size_t index = 1; index < snapshot.ordinary_token_ids.size;
       ++index) {
    if (snapshot.ordinary_token_ids.data[index - 1] >=
        snapshot.ordinary_token_ids.data[index]) {
      return Status::kInvalidInput;
    }
  }
  for (std::size_t override_index = 0; !memberships_absent && override_index + 1 < snapshot.membership_offsets.size;
       ++override_index) {
    const std::size_t first = snapshot.membership_offsets.data[override_index];
    const std::size_t last =
        snapshot.membership_offsets.data[override_index + 1];
    for (std::size_t index = first + 1; index < last; ++index) {
      if (ReadBigEndianU32(snapshot.membership_tokens_u32be.data +
                           4 * (index - 1)) >=
          ReadBigEndianU32(snapshot.membership_tokens_u32be.data + 4 * index)) {
        return Status::kInvalidInput;
      }
    }
  }
  const bool inverse_absent = snapshot.token_override_offsets.size == 0 &&
      snapshot.token_override_ids.size == 0 &&
      snapshot.override_partition_ids.size == 0 &&
      snapshot.class_override_offsets.size == 0 &&
      snapshot.class_override_ids.size == 0 &&
      snapshot.class_token_offsets.size == 0 &&
      snapshot.class_token_indices.size == 0 &&
      snapshot.ordinary_class_ids.size == 0;
  if (!inverse_absent) {
    const bool token_csr_absent = snapshot.token_override_offsets.size == 0 &&
        snapshot.token_override_ids.size == 0;
    if (!ValidSpan(snapshot.token_override_offsets) ||
        !ValidSpan(snapshot.token_override_ids) ||
        !ValidSpan(snapshot.override_partition_ids) ||
        (!token_csr_absent &&
         (snapshot.token_override_offsets.size !=
              snapshot.ordinary_token_ids.size + 1 ||
          !OrderedOffsets(snapshot.token_override_offsets,
                          snapshot.token_override_ids.size))) ||
        snapshot.override_partition_ids.size != override_count ||
        !ValidSpan(snapshot.class_override_offsets) ||
        !ValidSpan(snapshot.class_override_ids) ||
        !ValidSpan(snapshot.class_token_offsets) ||
        !ValidSpan(snapshot.class_token_indices) ||
        !ValidSpan(snapshot.ordinary_class_ids) ||
        snapshot.class_override_offsets.size == 0 ||
        snapshot.class_token_offsets.size !=
            snapshot.class_override_offsets.size ||
        !OrderedOffsets(snapshot.class_override_offsets,
                        snapshot.class_override_ids.size) ||
        !OrderedOffsets(snapshot.class_token_offsets,
                        snapshot.class_token_indices.size) ||
        snapshot.class_token_indices.size !=
            snapshot.ordinary_token_ids.size ||
        snapshot.ordinary_class_ids.size !=
            snapshot.ordinary_token_ids.size) {
      return Status::kInvalidInput;
    }
    for (std::size_t index = 0; index < snapshot.token_override_ids.size;
         ++index) {
      if (snapshot.token_override_ids.data[index] >= override_count)
        return Status::kInvalidInput;
    }
    for (std::size_t index = 0; index < override_count; ++index) {
      if (snapshot.override_partition_ids.data[index] >=
          snapshot.partition_defaults.size)
        return Status::kInvalidInput;
    }
    for (std::size_t index = 0; index < snapshot.class_override_ids.size;
         ++index) {
      if (snapshot.class_override_ids.data[index] >= override_count)
        return Status::kInvalidInput;
    }
    for (std::size_t index = 0; index < snapshot.class_token_indices.size;
         ++index) {
      if (snapshot.class_token_indices.data[index] >=
          snapshot.ordinary_token_ids.size)
        return Status::kInvalidInput;
    }
    const std::size_t class_count = snapshot.class_override_offsets.size - 1;
    for (std::size_t index = 0; index < snapshot.ordinary_class_ids.size;
         ++index) {
      if (snapshot.ordinary_class_ids.data[index] >= class_count)
        return Status::kInvalidInput;
    }
  }
  return Status::kOk;
}

inline Status ValidateClassifierPlanCounts(std::size_t group_count,
                                           std::size_t total_label_count) {
  if (group_count >
          static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) ||
      total_label_count == std::numeric_limits<std::size_t>::max()) {
    return Status::kOverflow;
  }
  return Status::kOk;
}

inline Status IncrementLabelCount(std::uint64_t* count) {
  if (count == nullptr) return Status::kInvalidInput;
  if (*count == std::numeric_limits<std::uint64_t>::max()) {
    return Status::kOverflow;
  }
  ++*count;
  return Status::kOk;
}

inline bool PreferLinearClassifierLabelScan(
    const ClassifierSchemaSnapshotView& snapshot,
    Span<std::uint64_t> active_codes) {
  if (active_codes.size == 0 || snapshot.partition_defaults.size == 0)
    return false;
  const std::size_t max_labels_in_partition =
      snapshot.max_labels_per_partition;
  if (max_labels_in_partition == 0) return false;
  std::size_t binary_search_depth = 0;
  for (std::size_t size = active_codes.size; size != 0; size >>= 1)
    ++binary_search_depth;
  if (snapshot.partition_defaults.size >
      std::numeric_limits<std::size_t>::max() -
          snapshot.override_outcomes.size) {
    return false;
  }
  const std::size_t label_count = snapshot.partition_defaults.size +
      snapshot.override_outcomes.size;
  if (label_count > std::numeric_limits<std::size_t>::max() /
                        binary_search_depth) {
    return false;
  }
  const std::size_t binary_search_budget =
      label_count * binary_search_depth;
  // The scan has one comparison against the default plus one per override.
  // Use its worst partition width so it is only selected when it cannot do
  // more outcome comparisons than the replaced per-label binary searches.
  return active_codes.size <=
      binary_search_budget / max_labels_in_partition;
}

inline Status BuildClassifierPlanTrusted(
    const ClassifierSchemaSnapshotView& snapshot,
    const ClassifierPlanInput& input, ClassifierPlanOutput* output) {
  if (output == nullptr || input.horizon == 0 ||
      !ValidSpan(input.active_codes) || !ValidSpan(input.edge_label_ids) ||
      !ValidSpan(input.group_label_lengths) ||
      !ValidSpan(output->default_labels) ||
      !ValidSpan(output->override_labels) ||
      !ValidSpan(output->group_offsets) || !ValidSpan(output->group_ids) ||
      !ValidSpan(output->label_counts) ||
      !ValidSpan(output->label_cursors)) {
    return Status::kInvalidInput;
  }
  const std::size_t partition_count = snapshot.partition_defaults.size;
  const std::size_t override_count = snapshot.override_outcomes.size;
  const Status count_status = ValidateClassifierPlanCounts(
      input.group_label_lengths.size, input.total_label_count);
  if (count_status != Status::kOk) return count_status;
  if (output->default_labels.size < partition_count ||
      output->override_labels.size < override_count ||
      output->group_offsets.size < input.total_label_count + 1 ||
      output->label_counts.size < input.total_label_count ||
      output->label_cursors.size < input.total_label_count) {
    return Status::kInsufficientOutput;
  }
  if (input.active_codes.size >
          static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
    return Status::kOverflow;
  }
  for (std::size_t index = 1; index < input.active_codes.size; ++index) {
    if (input.active_codes.data[index - 1] >= input.active_codes.data[index]) {
      return Status::kInvalidInput;
    }
  }
  std::size_t covered = 0;
  for (std::size_t group = 0; group < input.group_label_lengths.size; ++group) {
    const std::int64_t length = input.group_label_lengths.data[group];
    if (length < 0 ||
        static_cast<std::uint64_t>(length) >
            std::numeric_limits<std::size_t>::max() - covered) {
      return Status::kOverflow;
    }
    covered += static_cast<std::size_t>(length);
  }
  if (covered != input.edge_label_ids.size || output->group_ids.size < covered) {
    return covered == input.edge_label_ids.size ? Status::kInsufficientOutput
                                                : Status::kInvalidInput;
  }
  auto find_label = [&](std::uint32_t partition,
                        std::uint32_t outcome) -> std::int32_t {
    if (input.active_codes.size == 0) return -1;
    const std::uint64_t code =
        (static_cast<std::uint64_t>(partition) << 32) | outcome;
    const auto* found = std::lower_bound(
        input.active_codes.data, input.active_codes.data + input.active_codes.size,
        code);
    return found != input.active_codes.data + input.active_codes.size &&
                   *found == code
               ? static_cast<std::int32_t>(found - input.active_codes.data)
               : -1;
  };
  if (PreferLinearClassifierLabelScan(snapshot, input.active_codes)) {
    // A small active-code set and a wide schema are common for ticket-local
    // plans. Clear the output once, then merge its partition-ordered codes
    // with each partition's labels. This preserves duplicate outcomes (a
    // default and any number of overrides may share one active label) while
    // removing a lower_bound for every default and override.
    std::fill_n(output->default_labels.data, partition_count, -1);
    std::fill_n(output->override_labels.data, override_count, -1);
    std::size_t active_index = 0;
    for (std::size_t partition = 0; partition < partition_count; ++partition) {
      while (active_index < input.active_codes.size &&
             static_cast<std::uint32_t>(
                 input.active_codes.data[active_index] >> 32) < partition) {
        ++active_index;
      }
      const std::size_t override_first =
          snapshot.partition_override_offsets.data[partition];
      const std::size_t override_last =
          snapshot.partition_override_offsets.data[partition + 1];
      for (; active_index < input.active_codes.size &&
             static_cast<std::uint32_t>(
                 input.active_codes.data[active_index] >> 32) == partition;
           ++active_index) {
        const std::uint32_t outcome =
            static_cast<std::uint32_t>(input.active_codes.data[active_index]);
        const std::int32_t label = static_cast<std::int32_t>(active_index);
        if (snapshot.partition_defaults.data[partition] == outcome)
          output->default_labels.data[partition] = label;
        for (std::size_t index = override_first; index < override_last;
             ++index) {
          if (snapshot.override_outcomes.data[index] == outcome)
            output->override_labels.data[index] = label;
        }
      }
    }
  } else {
    for (std::size_t partition = 0; partition < partition_count; ++partition) {
      output->default_labels.data[partition] = find_label(
          static_cast<std::uint32_t>(partition),
          snapshot.partition_defaults.data[partition]);
      for (std::size_t index =
               snapshot.partition_override_offsets.data[partition];
           index < snapshot.partition_override_offsets.data[partition + 1];
           ++index) {
        output->override_labels.data[index] = find_label(
            static_cast<std::uint32_t>(partition),
            snapshot.override_outcomes.data[index]);
      }
    }
  }
  std::fill_n(output->label_counts.data, input.total_label_count, 0);
  for (std::size_t index = 0; index < covered; ++index) {
    const std::int64_t label = input.edge_label_ids.data[index];
    if (label < 0 || static_cast<std::size_t>(label) >= input.total_label_count) {
      return Status::kInvalidInput;
    }
    const Status incremented = IncrementLabelCount(
        &output->label_counts.data[static_cast<std::size_t>(label)]);
    if (incremented != Status::kOk) return incremented;
  }
  output->group_offsets.data[0] = 0;
  for (std::size_t label = 0; label < input.total_label_count; ++label) {
    const std::uint64_t next = output->label_counts.data[label];
    if (next > static_cast<std::uint64_t>(
                   std::numeric_limits<std::int64_t>::max() -
                   output->group_offsets.data[label])) {
      return Status::kOverflow;
    }
    output->group_offsets.data[label + 1] =
        output->group_offsets.data[label] + static_cast<std::int64_t>(next);
    output->label_cursors.data[label] = output->group_offsets.data[label];
  }
  std::size_t edge = 0;
  for (std::size_t group = 0; group < input.group_label_lengths.size; ++group) {
    for (std::int64_t local = 0; local < input.group_label_lengths.data[group];
         ++local) {
      const std::size_t label =
          static_cast<std::size_t>(input.edge_label_ids.data[edge++]);
      output->group_ids.data[output->label_cursors.data[label]++] =
          static_cast<std::int32_t>(group);
    }
  }
  return Status::kOk;
}

inline Status BuildClassifierPlan(
    const ClassifierSchemaSnapshotView& snapshot,
    const ClassifierPlanInput& input, ClassifierPlanOutput* output) {
  const Status layout_status = ValidateClassifierLayout(snapshot);
  if (layout_status != Status::kOk) return layout_status;
  return BuildClassifierPlanTrusted(snapshot, input, output);
}

inline std::uint32_t ReadBigEndianU32(const std::uint8_t* data) {
  return (static_cast<std::uint32_t>(data[0]) << 24) |
         (static_cast<std::uint32_t>(data[1]) << 16) |
         (static_cast<std::uint32_t>(data[2]) << 8) |
         static_cast<std::uint32_t>(data[3]);
}

inline bool ContainsBigEndianU32(const std::uint8_t* data, std::size_t count,
                                 std::uint32_t target) {
  std::size_t first = 0;
  std::size_t last = count;
  while (first < last) {
    const std::size_t middle = first + (last - first) / 2;
    const std::uint32_t value = ReadBigEndianU32(data + 4 * middle);
    if (value < target)
      first = middle + 1;
    else
      last = middle;
  }
  return first < count && ReadBigEndianU32(data + 4 * first) == target;
}

// The exact-universe path only ever reads its group scratch for groups named
// by group_ids. Slots are request-local but deliberately reused by the
// persistent service, so leaving an unreferenced slot stale is safe while
// leaving a referenced one stale is not. Prefer touching that sparse support
// set when it is smaller than the whole group universe; a dense relation keeps
// the original contiguous clears. group_ids may contain malformed entries:
// those are ignored here exactly as for_label_groups ignores them below.
inline void InitializeClassifierGroupScratch(
    const ClassifierRowsInput& input, ClassifierRowsOutput* output) {
  if (input.group_ids.size < input.group_count) {
    for (std::size_t index = 0; index < input.group_ids.size; ++index) {
      const std::int32_t group = input.group_ids.data[index];
      if (group < 0 || static_cast<std::size_t>(group) >= input.group_count)
        continue;
      const std::size_t group_index = static_cast<std::size_t>(group);
      output->base_group_counts.data[group_index] = 0;
      output->group_delta_stamps.data[group_index] = 0;
    }
    return;
  }
  std::fill_n(output->base_group_counts.data, input.group_count, 0);
  std::fill_n(output->group_delta_stamps.data, input.group_count, 0);
}

inline Status ClassifyPackedGroupRowsTrustedImpl(
    const ClassifierSchemaSnapshotView& snapshot,
    const ClassifierRowsInput& input, ClassifierRowsOutput* output,
    bool exact_token_universe) {
  const bool compact_requested = output != nullptr &&
      (output->class_packed_rows.size != 0 ||
       output->token_class_ids.size != 0 ||
       output->packed_class_count != nullptr);
  if (output == nullptr || input.group_count == 0 ||
      !ValidSpan(input.token_ids) || !ValidSpan(input.special_token_ids) ||
      !ValidSpan(input.default_labels) ||
      !ValidSpan(input.override_labels) ||
      !ValidSpan(input.group_offsets) || !ValidSpan(input.group_ids) ||
      !ValidSpan(input.group_weights) ||
      (input.group_weights.size != 0 &&
       input.group_weights.size != input.group_ids.size) ||
      !ValidSpan(output->packed_rows) ||
      !ValidSpan(output->class_packed_rows) ||
      !ValidSpan(output->token_class_ids)) {
    return Status::kInvalidInput;
  }
  const std::size_t partition_count = snapshot.partition_defaults.size;
  const std::size_t override_count = snapshot.override_outcomes.size;
  const std::size_t special_count = input.special_token_ids.size;
  if (input.ordinary_label_count >
          std::numeric_limits<std::size_t>::max() - special_count ||
      input.group_count > std::numeric_limits<std::size_t>::max() - 7) {
    return Status::kOverflow;
  }
  const std::size_t total_label_count =
      input.ordinary_label_count + special_count;
  const std::size_t row_bytes = (input.group_count + 7) / 8;
  if (input.default_labels.size != partition_count ||
      input.override_labels.size != override_count ||
      input.group_offsets.size != total_label_count + 1 ||
      input.group_offsets.data[0] != 0 ||
      input.group_offsets.data[total_label_count] < 0 ||
      static_cast<std::size_t>(input.group_offsets.data[total_label_count]) !=
          input.group_ids.size ||
      input.token_ids.size > std::numeric_limits<std::size_t>::max() / row_bytes ||
      (!compact_requested &&
       output->packed_rows.size < input.token_ids.size * row_bytes)) {
    return Status::kInvalidInput;
  }
  for (std::size_t index = 1; index < input.special_token_ids.size; ++index) {
    if (input.special_token_ids.data[index - 1] >=
        input.special_token_ids.data[index]) {
      return Status::kInvalidInput;
    }
  }
  for (std::size_t index = 1; !input.native_constructed_csr &&
       index < input.group_offsets.size; ++index) {
    if (input.group_offsets.data[index] < input.group_offsets.data[index - 1]) {
      return Status::kInvalidInput;
    }
  }
  const bool has_inverse =
      snapshot.token_override_offsets.size ==
          snapshot.ordinary_token_ids.size + 1 &&
      snapshot.override_partition_ids.size == override_count;
  const bool has_signature_classes =
      snapshot.class_override_offsets.size > 0 &&
      snapshot.class_token_offsets.size == snapshot.class_override_offsets.size &&
      snapshot.class_token_indices.size == snapshot.ordinary_token_ids.size &&
      snapshot.override_partition_ids.size == override_count;
  bool full_universe = has_inverse || has_signature_classes;
  if (full_universe && !exact_token_universe) {
    std::size_t ordinary = 0;
    std::size_t special = 0;
    for (std::size_t token = 0; token < input.token_ids.size; ++token) {
      const std::uint32_t value = input.token_ids.data[token];
      if (token != 0 && input.token_ids.data[token - 1] >= value) {
        full_universe = false;
        break;
      }
      if (ordinary < snapshot.ordinary_token_ids.size &&
          snapshot.ordinary_token_ids.data[ordinary] < value) {
        full_universe = false;
        break;
      }
      if (special < input.special_token_ids.size &&
          input.special_token_ids.data[special] < value) {
        full_universe = false;
        break;
      }
      if (ordinary < snapshot.ordinary_token_ids.size &&
          snapshot.ordinary_token_ids.data[ordinary] == value)
        ++ordinary;
      if (special < input.special_token_ids.size &&
          input.special_token_ids.data[special] == value)
        ++special;
    }
    if (ordinary != snapshot.ordinary_token_ids.size ||
        special != input.special_token_ids.size)
      full_universe = false;
  }
  if (full_universe) {
    planner_diagnostics::PhaseClock clock(
        input.diagnostics, planner_diagnostics::kClassifierBase);
    if (!ValidSpan(output->base_row) ||
        !ValidSpan(output->base_group_counts) ||
        !ValidSpan(output->group_deltas) ||
        !ValidSpan(output->group_delta_stamps) ||
        !ValidSpan(output->touched_groups) ||
        output->base_row.size < row_bytes ||
        output->base_group_counts.size < input.group_count ||
        output->group_deltas.size < input.group_count ||
        output->group_delta_stamps.size < input.group_count ||
        output->touched_groups.size < input.group_count) {
      return Status::kInsufficientOutput;
    }
    std::fill_n(output->base_row.data, row_bytes, 0);
    InitializeClassifierGroupScratch(input, output);
    bool base_count_overflow = false;
    auto for_label_groups = [&](std::int32_t label, const auto& callback) {
      if (label < 0 || static_cast<std::size_t>(label) >= total_label_count)
        return;
      const std::int64_t first = input.group_offsets.data[label];
      const std::int64_t last = input.group_offsets.data[label + 1];
      planner_diagnostics::Count(input.diagnostics,
          planner_diagnostics::kGroupRuns, last - first);
      for (std::int64_t index = first; index < last; ++index) {
        const std::int32_t group = input.group_ids.data[index];
        if (group >= 0 && static_cast<std::size_t>(group) < input.group_count)
          callback(static_cast<std::uint32_t>(group),
                   input.group_weights.size == 0 ? 1U :
                       input.group_weights.data[index]);
      }
    };
    for (std::size_t partition = 0; partition < partition_count; ++partition) {
      for_label_groups(input.default_labels.data[partition],
                       [&](std::uint32_t group, std::uint32_t weight) {
                         if (weight > std::numeric_limits<std::uint32_t>::max() -
                                          output->base_group_counts.data[group]) {
                           base_count_overflow = true;
                           return;
                         }
                         output->base_group_counts.data[group] += weight;
                         if (weight == 0) return;
                         output->base_row.data[group / 8] |=
                             static_cast<std::uint8_t>(1U << (group % 8));
                       });
    }
    if (base_count_overflow) return Status::kOverflow;
    if (has_signature_classes) {
      if (!compact_requested &&
          (!ValidSpan(output->ordinary_output_indices) ||
           output->ordinary_output_indices.size <
               snapshot.ordinary_token_ids.size)) {
        return Status::kInsufficientOutput;
      }
      const std::size_t class_count =
          snapshot.class_override_offsets.size - 1;
      planner_diagnostics::Count(input.diagnostics,
          planner_diagnostics::kClassInput, class_count + special_count);
      if (compact_requested &&
          (!ValidSpan(output->class_packed_rows) ||
           !ValidSpan(output->token_class_ids) ||
           output->packed_class_count == nullptr ||
           output->token_class_ids.size < input.token_ids.size ||
           class_count > std::numeric_limits<std::size_t>::max() -
                             input.special_token_ids.size ||
           (row_bytes != 0 &&
               class_count + input.special_token_ids.size >
                   output->class_packed_rows.size / row_bytes))) {
        return Status::kInsufficientOutput;
      }
      constexpr std::uint32_t kNoOutput =
          std::numeric_limits<std::uint32_t>::max();
      std::size_t ordinary = 0;
      std::size_t special = 0;
      auto write_special_row = [&](std::size_t token_index,
                                   std::size_t special_index) {
        const std::size_t special_class = class_count + special_index;
        auto* row = compact_requested
            ? output->class_packed_rows.data + special_class * row_bytes
            : output->packed_rows.data + token_index * row_bytes;
        if (compact_requested) {
          output->token_class_ids.data[token_index] =
              static_cast<std::uint32_t>(special_class);
        }
        std::fill_n(row, row_bytes, 0);
        const std::int32_t label = static_cast<std::int32_t>(
            input.ordinary_label_count + special_index);
        for_label_groups(label, [&](std::uint32_t group, std::uint32_t weight) {
          if (weight == 0) return;
          row[group / 8] |= static_cast<std::uint8_t>(1U << (group % 8));
        });
      };
      clock.Next(planner_diagnostics::kClassifierTokens);
      if (compact_requested && input.native_token_classes) {
        // The producer filled both union columns in one traversal.  Specials
        // still need their rows, but no second token-universe merge is needed.
        for (; special < special_count; ++special) {
          auto* row = output->class_packed_rows.data +
              (class_count + special) * row_bytes;
          std::fill_n(row, row_bytes, 0);
          for_label_groups(static_cast<std::int32_t>(
              input.ordinary_label_count + special),
              [&](std::uint32_t group, std::uint32_t weight) {
                if (weight != 0)
                  row[group / 8] |= static_cast<std::uint8_t>(1U << (group % 8));
              });
        }
        ordinary = snapshot.ordinary_token_ids.size;
      } else if (compact_requested && exact_token_universe) {
        // DeriveClassifierInputs constructs the exact sorted union.  Copy the
        // immutable ordinary class runs and only write the sparse active
        // special positions.  This preserves overlap precedence (special
        // wins) without a per-BLOCK walk over the whole ordinary universe.
        std::size_t token_index = 0;
        for (; special < input.special_token_ids.size; ++special) {
          const std::uint32_t special_token =
              input.special_token_ids.data[special];
          std::size_t next = snapshot.ordinary_token_ids.size;
          if (ordinary < snapshot.ordinary_token_ids.size) {
            const auto* found = std::lower_bound(
                snapshot.ordinary_token_ids.data + ordinary,
                snapshot.ordinary_token_ids.data +
                    snapshot.ordinary_token_ids.size,
                special_token);
            next = static_cast<std::size_t>(
                found - snapshot.ordinary_token_ids.data);
          }
          const std::size_t run = next - ordinary;
          if (run > input.token_ids.size - token_index)
            return Status::kInvalidInput;
          if (run != 0)
            std::copy_n(snapshot.ordinary_class_ids.data + ordinary, run,
                        output->token_class_ids.data + token_index);
          token_index += run;
          ordinary = next;
          if (ordinary < snapshot.ordinary_token_ids.size &&
              snapshot.ordinary_token_ids.data[ordinary] == special_token) {
            ++ordinary;
          }
          if (token_index >= input.token_ids.size ||
              input.token_ids.data[token_index] != special_token)
            return Status::kInvalidInput;
          write_special_row(token_index++, special);
        }
        const std::size_t run = snapshot.ordinary_token_ids.size - ordinary;
        if (run != input.token_ids.size - token_index)
          return Status::kInvalidInput;
        if (run != 0)
          std::copy_n(snapshot.ordinary_class_ids.data + ordinary, run,
                      output->token_class_ids.data + token_index);
        ordinary = snapshot.ordinary_token_ids.size;
      } else {
        for (std::size_t token_index = 0;
             token_index < input.token_ids.size; ++token_index) {
          const std::uint32_t token = input.token_ids.data[token_index];
          const bool is_ordinary =
              ordinary < snapshot.ordinary_token_ids.size &&
              snapshot.ordinary_token_ids.data[ordinary] == token;
          const bool is_special = special < input.special_token_ids.size &&
              input.special_token_ids.data[special] == token;
          if (!is_ordinary && !is_special && !compact_requested)
            return Status::kInvalidInput;
          if (!is_ordinary && !is_special) {
            // A token absent from the sparse schema inverse is unsupported by
            // the classifier and therefore belongs to the reserved zero row.
            output->token_class_ids.data[token_index] = 0;
          }
          if (is_ordinary) {
            if (!compact_requested) {
              output->ordinary_output_indices.data[ordinary] =
                  is_special ? kNoOutput
                             : static_cast<std::uint32_t>(token_index);
            }
            if (compact_requested) {
              output->token_class_ids.data[token_index] =
                  snapshot.ordinary_class_ids.data[ordinary];
            }
            ++ordinary;
          }
          if (is_special) {
            write_special_row(token_index, special);
            ++special;
          }
        }
      }
      if (ordinary != snapshot.ordinary_token_ids.size ||
          special != input.special_token_ids.size) {
        return Status::kInvalidInput;
      }
      if (compact_requested) {
        *output->packed_class_count = class_count + special;
      }
      const bool projected = output->projected_event_pairs.size != 0 ||
          output->previous_label_counts.size != 0 ||
          output->previous_touched_labels.size != 0;
      if (projected &&
          (!ValidSpan(output->projected_event_pairs) ||
           !ValidSpan(output->previous_label_counts) ||
           !ValidSpan(output->previous_touched_labels) ||
           output->projected_event_pairs.size < override_count ||
           output->previous_label_counts.size < total_label_count ||
           output->previous_touched_labels.size < total_label_count))
        return Status::kInsufficientOutput;
      const auto signature_capacity = projected ? total_label_count : override_count;
      const bool incremental = projected || output->signature_event_deltas.size != 0 ||
          output->signature_event_stamps.size != 0 ||
          output->signature_touched_events.size != 0;
      if (incremental &&
          (!ValidSpan(output->signature_event_deltas) ||
           !ValidSpan(output->signature_event_stamps) ||
           !ValidSpan(output->signature_touched_events) ||
           output->signature_event_deltas.size < signature_capacity ||
           output->signature_event_stamps.size < signature_capacity ||
           output->signature_touched_events.size < signature_capacity))
        return Status::kInsufficientOutput;
      if (incremental)
        std::fill_n(output->signature_event_stamps.data, signature_capacity, 0);
      const bool deduplicate = compact_requested && incremental &&
          output->class_relocation.size != 0;
      if (deduplicate &&
          (!ValidSpan(output->class_relocation) ||
           !ValidSpan(output->class_hash_slots) ||
           !ValidSpan(output->class_hashes) ||
           output->class_relocation.size < class_count ||
           output->class_hash_slots.size <= class_count ||
           output->class_hashes.size < class_count))
        return Status::kInsufficientOutput;
      const bool signature_dictionary = projected && deduplicate && output->signature_slots.size != 0;
      const bool pair_dictionary = signature_dictionary && input.native_partition_labels;
      if (pair_dictionary &&
          (!ValidSpan(output->projected_event_keys) || !ValidSpan(output->signature_pairs) ||
           !ValidSpan(output->signature_pair_arena) ||
           output->projected_event_keys.size < override_count ||
           output->signature_pairs.size < partition_count ||
           output->signature_pair_arena.size > UINT32_MAX))
        return Status::kInsufficientOutput;
      if (signature_dictionary &&
          (!ValidSpan(output->signature_slots) || !ValidSpan(output->signature_offsets) ||
           !ValidSpan(output->signature_lengths) || !ValidSpan(output->signature_keys) ||
           !ValidSpan(output->signature_labels) || !ValidSpan(output->signature_counts) ||
           output->signature_slots.size <= class_count ||
           output->signature_offsets.size < class_count ||
           output->signature_lengths.size < class_count || output->signature_keys.size < class_count ||
           (!pair_dictionary && (output->signature_labels.size > UINT32_MAX ||
           output->signature_counts.size != output->signature_labels.size))))
        return Status::kInsufficientOutput;
      std::size_t signature_used = 0;
      if (signature_dictionary)
        std::fill_n(output->signature_slots.data, output->signature_slots.size, 0);
      // This is an incremental exact-dictionary index, not a content digest.
      // Equality always compares the final row; collisions cannot merge rows.
      auto bit_key = [](std::uint64_t value) {
        value += 0x9e3779b97f4a7c15ULL;
        value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
        value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
        return value ^ (value >> 31);
      };
      std::uint64_t row_key = 0;
      std::size_t unique_classes = 0;
      if (deduplicate) {
        std::fill_n(output->class_hash_slots.data,
                    output->class_hash_slots.size, 0);
        for (std::size_t group = 0; group < input.group_count; ++group)
          if (output->base_group_counts.data[group] != 0)
            row_key ^= bit_key(group);
      }
      std::size_t previous_first = 0, previous_last = 0;
      auto effective_label = [&](std::int32_t label) {
        return label < 0 || static_cast<std::size_t>(label) >= total_label_count ||
            input.group_offsets.data[label] == input.group_offsets.data[label + 1]
            ? -1 : label;
      };
      std::size_t previous_label_count = 0;
      auto current_labels = output->signature_touched_events;
      auto previous_labels = output->previous_touched_labels;
      std::size_t previous_class = 0;
      if (projected) {
        clock.Next(planner_diagnostics::kClassifierProjection);
        std::fill_n(output->previous_label_counts.data, total_label_count, 0);
        for (std::size_t event = 0; event < override_count; ++event) {
          if ((event & 4095U) == 0 && planner_diagnostics::Canceled(input.cancel))
            return Status::kCanceled;
          const auto partition = snapshot.override_partition_ids.data[event];
          if (partition >= partition_count) return Status::kInvalidInput;
          const auto before = effective_label(input.default_labels.data[partition]);
          const auto after = effective_label(input.override_labels.data[event]);
          output->projected_event_pairs.data[event] = before == after ? 0 :
              (static_cast<std::uint64_t>(static_cast<std::uint32_t>(before) + 1U) << 32) |
              (static_cast<std::uint32_t>(after) + 1U);
          if (pair_dictionary)
            output->projected_event_keys.data[event] =
                bit_key(output->projected_event_pairs.data[event]);
        }
        planner_diagnostics::Count(input.diagnostics,
            planner_diagnostics::kProjectedOverrides, override_count);
      }
      std::uint32_t epoch = 0;
      for (std::size_t class_id = 0; class_id < class_count; ++class_id) {
        if (planner_diagnostics::Canceled(input.cancel))
          return Status::kCanceled;
        clock.Next(planner_diagnostics::kClassifierEvents);
        const std::size_t member_first =
            snapshot.class_token_offsets.data[class_id];
        const std::size_t member_last =
            snapshot.class_token_offsets.data[class_id + 1];
        std::uint8_t* class_row = compact_requested
            ? output->class_packed_rows.data +
                  (deduplicate ? unique_classes : class_id) * row_bytes
            : nullptr;
        if (!compact_requested) {
          for (std::size_t member = member_first; member < member_last;
               ++member) {
            const std::uint32_t ordinary_index =
                snapshot.class_token_indices.data[member];
            const std::uint32_t output_index =
                output->ordinary_output_indices.data[ordinary_index];
            if (output_index != kNoOutput) {
              class_row = output->packed_rows.data + output_index * row_bytes;
              break;
            }
          }
        }
        if (class_row == nullptr) continue;
        if (class_id == 0) {
          std::fill_n(class_row, row_bytes, 0);
          if (deduplicate) {
            output->class_relocation.data[0] = 0;
            output->class_hashes.data[0] = 0;
            output->class_hash_slots.data[0] = 1;
            unique_classes = 1;
          }
          continue;
        }
        if (!incremental)
          std::memcpy(class_row, output->base_row.data, row_bytes);
        if (++epoch == 0) {
          std::fill_n(output->group_delta_stamps.data, input.group_count, 0);
          if (incremental)
            std::fill_n(output->signature_event_stamps.data, signature_capacity, 0);
          epoch = 1;
        }
        std::size_t touched = 0;
        bool delta_overflow = false;
        auto add_delta = [&](std::int32_t label, std::int64_t delta) {
          for_label_groups(label, [&](std::uint32_t group, std::uint32_t weight) {
            if (output->group_delta_stamps.data[group] != epoch) {
              output->group_delta_stamps.data[group] = epoch;
              output->group_deltas.data[group] = 0;
              output->touched_groups.data[touched++] = group;
            }
            if (weight != 0 && (delta > INT64_MAX / weight || delta < INT64_MIN / weight)) {
              delta_overflow = true;
              return;
            }
            const auto old_delta = output->group_deltas.data[group];
            const auto change = delta * weight;
            if (change < static_cast<std::int64_t>(INT32_MIN) - old_delta ||
                change > static_cast<std::int64_t>(INT32_MAX) - old_delta) {
              delta_overflow = true;
            } else {
              output->group_deltas.data[group] = static_cast<std::int32_t>(old_delta + change);
            }
          });
        };
        const std::size_t override_first =
            snapshot.class_override_offsets.data[class_id];
        const std::size_t override_last =
            snapshot.class_override_offsets.data[class_id + 1];
        if (override_first > override_last || override_last > snapshot.class_override_ids.size)
          return Status::kInvalidInput;
        auto apply_event = [&](std::uint32_t override_index,
                               std::int64_t multiplicity) {
          const std::uint32_t partition =
              snapshot.override_partition_ids.data[override_index];
          const auto default_label = input.default_labels.data[partition];
          const auto override_label = input.override_labels.data[override_index];
          if (default_label == override_label || multiplicity == 0) return;
          planner_diagnostics::Count(input.diagnostics,
              planner_diagnostics::kEventExpansions);
          add_delta(default_label, -multiplicity);
          add_delta(override_label, multiplicity);
        };
        if (projected) {
          clock.Next(planner_diagnostics::kClassifierSignatures);
          std::size_t label_count = 0;
          auto count_label = [&](std::uint32_t encoded, std::int64_t delta) {
            if (encoded == 0) return;
            const auto label = encoded - 1;
            if (output->signature_event_stamps.data[label] != epoch) {
              output->signature_event_stamps.data[label] = epoch;
              output->signature_event_deltas.data[label] = 0;
              current_labels.data[label_count++] = label;
            }
            output->signature_event_deltas.data[label] += delta;
          };
          std::uint64_t effective_events = 0;
          std::uint64_t pair_key = 0;
          std::size_t pair_count = 0;
          for (std::size_t event = override_first; event < override_last; ++event) {
            const auto id = snapshot.class_override_ids.data[event];
            if (id >= override_count) return Status::kInvalidInput;
            const auto pair = output->projected_event_pairs.data[id];
            if (pair == 0) continue;
            ++effective_events;
            if (pair_dictionary) {
              if (pair_count == output->signature_pairs.size) return Status::kInsufficientOutput;
              output->signature_pairs.data[pair_count++] = pair;
              pair_key ^= output->projected_event_keys.data[id];
              continue;
            }
            count_label(static_cast<std::uint32_t>(pair >> 32), -1);
            count_label(static_cast<std::uint32_t>(pair), 1);
          }
          planner_diagnostics::Count(input.diagnostics,
              planner_diagnostics::kSignatureVisits, override_last - override_first);
          planner_diagnostics::Count(input.diagnostics,
              planner_diagnostics::kEffectiveEvents, effective_events);
          if (pair_dictionary) {
            auto bucket = pair_key % output->signature_slots.size;
            bool reused = false;
            while (output->signature_slots.data[bucket]) {
              const auto representative = output->signature_slots.data[bucket] - 1;
              if (output->signature_keys.data[representative] == pair_key &&
                  output->signature_lengths.data[representative] == pair_count &&
                  (pair_count == 0 || std::memcmp(output->signature_pairs.data,
                      output->signature_pair_arena.data + output->signature_offsets.data[representative],
                      pair_count * sizeof(std::uint64_t)) == 0)) {
                output->class_relocation.data[class_id] = output->class_relocation.data[representative];
                planner_diagnostics::Count(input.diagnostics, planner_diagnostics::kEffectiveClassHits);
                reused = true;
                break;
              }
              bucket = (bucket + 1) % output->signature_slots.size;
            }
            if (reused) continue; // No histogram construction on an exact pair hit.
            if (pair_count <= output->signature_pair_arena.size - signature_used) {
              output->signature_slots.data[bucket] = static_cast<std::uint32_t>(class_id + 1);
              output->signature_offsets.data[class_id] = static_cast<std::uint32_t>(signature_used);
              output->signature_lengths.data[class_id] = static_cast<std::uint32_t>(pair_count);
              output->signature_keys.data[class_id] = pair_key;
              if (pair_count) std::memcpy(output->signature_pair_arena.data + signature_used,
                  output->signature_pairs.data, pair_count * sizeof(std::uint64_t));
              signature_used += pair_count;
              planner_diagnostics::Count(input.diagnostics, planner_diagnostics::kSignatureStoredLabels, pair_count);
            } else {
              planner_diagnostics::Count(input.diagnostics, planner_diagnostics::kSignatureArenaMisses);
            }
            for (std::size_t i = 0; i < pair_count; ++i) {
              const auto pair = output->signature_pairs.data[i];
              count_label(static_cast<std::uint32_t>(pair >> 32), -1);
              count_label(static_cast<std::uint32_t>(pair), 1);
            }
          } else if (signature_dictionary) {
            std::uint64_t key = 0;
            std::size_t nonzero = 0;
            for (std::size_t i = 0; i < label_count; ++i) {
              const auto label = current_labels.data[i];
              const auto count = output->signature_event_deltas.data[label];
              if (count == 0) continue;
              ++nonzero;
              key ^= bit_key(bit_key(label) ^ static_cast<std::uint64_t>(count));
            }
            auto bucket = key % output->signature_slots.size;
            bool reused = false;
            while (output->signature_slots.data[bucket] != 0) {
              const auto representative = output->signature_slots.data[bucket] - 1;
              if (output->signature_keys.data[representative] == key &&
                  output->signature_lengths.data[representative] == nonzero) {
                bool equal = true;
                const auto first = output->signature_offsets.data[representative];
                for (std::size_t i = 0; i < nonzero; ++i) {
                  const auto label = output->signature_labels.data[first + i];
                  if (output->signature_event_stamps.data[label] != epoch ||
                      output->signature_event_deltas.data[label] != output->signature_counts.data[first + i]) {
                    equal = false;
                    break;
                  }
                }
                if (equal) {
                  output->class_relocation.data[class_id] = output->class_relocation.data[representative];
                  planner_diagnostics::Count(input.diagnostics, planner_diagnostics::kEffectiveClassHits);
                  reused = true;
                  break;
                }
              }
              bucket = (bucket + 1) % output->signature_slots.size;
            }
            // Previous histogram/base row still describe the last COMPUTED
            // class. A dictionary hit must not advance either state.
            if (reused) continue;
            if (nonzero <= output->signature_labels.size - signature_used) {
              output->signature_slots.data[bucket] = static_cast<std::uint32_t>(class_id + 1);
              output->signature_offsets.data[class_id] = static_cast<std::uint32_t>(signature_used);
              output->signature_lengths.data[class_id] = static_cast<std::uint32_t>(nonzero);
              output->signature_keys.data[class_id] = key;
              for (std::size_t i = 0; i < label_count; ++i) {
                const auto label = current_labels.data[i];
                const auto count = output->signature_event_deltas.data[label];
                if (count == 0) continue;
                output->signature_labels.data[signature_used] = label;
                output->signature_counts.data[signature_used++] = count;
              }
              planner_diagnostics::Count(input.diagnostics, planner_diagnostics::kSignatureStoredLabels, nonzero);
            } else {
              planner_diagnostics::Count(input.diagnostics, planner_diagnostics::kSignatureArenaMisses);
            }
          }
          clock.Next(planner_diagnostics::kClassifierEvents);
          bool changed = false;
          auto emit_change = [&](std::uint32_t label, std::int64_t delta) {
            changed = true;
            planner_diagnostics::Count(input.diagnostics, planner_diagnostics::kEventExpansions);
            if (!pair_dictionary) { add_delta(static_cast<std::int32_t>(label), delta); return; }
            if (delta != -1 && delta != 1) { delta_overflow = true; return; }
            for_label_groups(static_cast<std::int32_t>(label), [&](std::uint32_t group, std::uint32_t weight) {
              const auto old = output->base_group_counts.data[group];
              const auto next = static_cast<std::int64_t>(old) + delta * weight;
              if (next < 0 || next > UINT32_MAX) { delta_overflow = true; return; }
              output->base_group_counts.data[group] = static_cast<std::uint32_t>(next);
              if ((old != 0) == (next != 0)) return;
              row_key ^= bit_key(group);
              auto& byte = output->base_row.data[group / 8];
              const auto mask = static_cast<std::uint8_t>(1U << (group % 8));
              if (next) byte |= mask; else byte &= static_cast<std::uint8_t>(~mask);
              planner_diagnostics::Count(input.diagnostics, planner_diagnostics::kBitChanges);
            });
          };
          // Remove old incidences before adding new ones. Native first-wins
          // counts stay nonnegative and do not exceed the final maxima.
          for (unsigned pass = 0; pass < (pair_dictionary ? 2U : 1U); ++pass) {
            for (std::size_t i = 0; i < label_count; ++i) {
              const auto label = current_labels.data[i];
              const auto count = output->signature_event_deltas.data[label];
              const auto delta = count - output->previous_label_counts.data[label];
              if (pair_dictionary && delta && ((delta < 0) != (pass == 0))) continue;
              output->previous_label_counts.data[label] = count;
              if (delta == 0) continue;
              emit_change(label, delta);
            }
            for (std::size_t i = 0; i < previous_label_count; ++i) {
              const auto label = previous_labels.data[i];
              if (output->signature_event_stamps.data[label] == epoch) continue;
              const auto delta = -output->previous_label_counts.data[label];
              if (pair_dictionary && delta && ((delta < 0) != (pass == 0))) continue;
              output->previous_label_counts.data[label] = 0;
              if (delta == 0) continue;
              emit_change(label, delta);
            }
          }
          std::swap(current_labels, previous_labels);
          previous_label_count = label_count;
          // Exact histogram equality, not hash equality. The first real class
          // still must publish the default row (class zero is unsupported).
          if (!changed && deduplicate && previous_class != 0) {
            output->class_relocation.data[class_id] = output->class_relocation.data[previous_class];
            planner_diagnostics::Count(input.diagnostics, planner_diagnostics::kEffectiveClassHits);
            continue;
          }
          previous_class = class_id;
        } else if (incremental) {
          std::size_t event_count = 0;
          auto count_event = [&](std::uint32_t id, std::int64_t delta) {
            if (output->signature_event_stamps.data[id] != epoch) {
              output->signature_event_stamps.data[id] = epoch;
              output->signature_event_deltas.data[id] = 0;
              output->signature_touched_events.data[event_count++] = id;
            }
            output->signature_event_deltas.data[id] += delta;
          };
          for (std::size_t event = previous_first; event < previous_last; ++event)
            count_event(snapshot.class_override_ids.data[event], -1);
          for (std::size_t event = override_first; event < override_last; ++event)
            count_event(snapshot.class_override_ids.data[event], 1);
          for (std::size_t event = 0; event < event_count; ++event) {
            const auto id = output->signature_touched_events.data[event];
            apply_event(id, output->signature_event_deltas.data[id]);
          }
          previous_first = override_first;
          previous_last = override_last;
        } else {
          for (std::size_t event = override_first; event < override_last; ++event)
            apply_event(snapshot.class_override_ids.data[event], 1);
        }
        if (delta_overflow) return Status::kOverflow;
        clock.Next(planner_diagnostics::kClassifierBits);
        for (std::size_t index = 0; index < touched; ++index) {
          const std::uint32_t group = output->touched_groups.data[index];
          const auto old_count = output->base_group_counts.data[group];
          const std::int64_t count =
              static_cast<std::int64_t>(old_count) +
              output->group_deltas.data[group];
          if (count < 0) return Status::kInvalidInput;
          if (count > std::numeric_limits<std::uint32_t>::max())
            return Status::kOverflow;
          if (incremental)
            output->base_group_counts.data[group] = static_cast<std::uint32_t>(count);
          // Counts can change without changing Boolean support.
          if ((count != 0) == (old_count != 0)) continue;
          if (deduplicate) row_key ^= bit_key(group);
          planner_diagnostics::Count(input.diagnostics,
              planner_diagnostics::kBitChanges);
          auto* row = incremental ? output->base_row.data : class_row;
          const std::uint8_t mask =
              static_cast<std::uint8_t>(1U << (group % 8));
          if (count == 0)
            row[group / 8] &= static_cast<std::uint8_t>(~mask);
          else
            row[group / 8] |= mask;
        }
        clock.Next(planner_diagnostics::kClassifierCopy);
        if (deduplicate) {
          auto bucket = row_key % output->class_hash_slots.size;
          while (output->class_hash_slots.data[bucket] != 0) {
            const auto found = output->class_hash_slots.data[bucket] - 1;
            if (output->class_hashes.data[found] == row_key &&
                std::memcmp(output->class_packed_rows.data + found * row_bytes,
                            output->base_row.data, row_bytes) == 0) {
              output->class_relocation.data[class_id] = found;
              break;
            }
            bucket = (bucket + 1) % output->class_hash_slots.size;
          }
          if (output->class_hash_slots.data[bucket] == 0) {
            output->class_relocation.data[class_id] = unique_classes;
            output->class_hash_slots.data[bucket] = unique_classes + 1;
            output->class_hashes.data[unique_classes++] = row_key;
            std::memcpy(class_row, output->base_row.data, row_bytes);
            planner_diagnostics::Count(input.diagnostics,
                planner_diagnostics::kRowCopiedBytes, row_bytes);
          }
        } else if (incremental) {
          std::memcpy(class_row, output->base_row.data, row_bytes);
          planner_diagnostics::Count(input.diagnostics,
              planner_diagnostics::kRowCopiedBytes, row_bytes);
        }
        if (!compact_requested) {
          for (std::size_t member = member_first; member < member_last;
               ++member) {
            const std::uint32_t ordinary_index =
                snapshot.class_token_indices.data[member];
            const std::uint32_t output_index =
                output->ordinary_output_indices.data[ordinary_index];
            if (output_index == kNoOutput) continue;
            auto* row = output->packed_rows.data + output_index * row_bytes;
            if (row != class_row) std::memcpy(row, class_row, row_bytes);
          }
        }
      }
      if (deduplicate) {
        std::memmove(output->class_packed_rows.data + unique_classes * row_bytes,
                     output->class_packed_rows.data + class_count * row_bytes,
                     special_count * row_bytes);
        for (std::size_t token = 0; token < input.token_ids.size; ++token) {
          const auto old = output->token_class_ids.data[token];
          if (old >= class_count + special_count) return Status::kInvalidInput;
          output->token_class_ids.data[token] = old < class_count
              ? output->class_relocation.data[old]
              : static_cast<std::uint32_t>(unique_classes + old - class_count);
        }
        *output->packed_class_count = unique_classes + special_count;
      }
      planner_diagnostics::Count(input.diagnostics,
          planner_diagnostics::kClassOutput,
          compact_requested ? *output->packed_class_count : class_count);
      return Status::kOk;
    }
    std::uint32_t epoch = 0;
    std::size_t ordinary = 0;
    std::size_t special = 0;
    for (std::size_t token_index = 0; token_index < input.token_ids.size;
         ++token_index) {
      const std::uint32_t token = input.token_ids.data[token_index];
      const bool is_ordinary = ordinary < snapshot.ordinary_token_ids.size &&
          snapshot.ordinary_token_ids.data[ordinary] == token;
      const bool is_special = special < input.special_token_ids.size &&
          input.special_token_ids.data[special] == token;
      auto* row = output->packed_rows.data + token_index * row_bytes;
      if (is_special) {
        std::fill_n(row, row_bytes, 0);
        const std::int32_t label = static_cast<std::int32_t>(
            input.ordinary_label_count + special);
        for_label_groups(label, [&](std::uint32_t group, std::uint32_t weight) {
          if (weight == 0) return;
          row[group / 8] |= static_cast<std::uint8_t>(1U << (group % 8));
        });
      } else {
        if (!is_ordinary) return Status::kInvalidInput;
        std::memcpy(row, output->base_row.data, row_bytes);
        if (++epoch == 0) {
          std::fill_n(output->group_delta_stamps.data, input.group_count, 0);
          epoch = 1;
        }
        std::size_t touched = 0;
        bool delta_overflow = false;
        auto add_delta = [&](std::int32_t label, std::int32_t delta) {
          for_label_groups(label, [&](std::uint32_t group, std::uint32_t weight) {
            if (output->group_delta_stamps.data[group] != epoch) {
              output->group_delta_stamps.data[group] = epoch;
              output->group_deltas.data[group] = 0;
              output->touched_groups.data[touched++] = group;
            }
            const auto sum = static_cast<std::int64_t>(
                output->group_deltas.data[group]) +
                static_cast<std::int64_t>(delta) * weight;
            if (sum < INT32_MIN || sum > INT32_MAX) delta_overflow = true;
            else output->group_deltas.data[group] = static_cast<std::int32_t>(sum);
          });
        };
        const std::size_t first =
            snapshot.token_override_offsets.data[ordinary];
        const std::size_t last =
            snapshot.token_override_offsets.data[ordinary + 1];
        std::uint32_t previous_partition =
            std::numeric_limits<std::uint32_t>::max();
        for (std::size_t event = first; event < last; ++event) {
          const std::uint32_t override_index =
              snapshot.token_override_ids.data[event];
          const std::uint32_t partition =
              snapshot.override_partition_ids.data[override_index];
          // The compatibility path chooses the first matching override in a
          // partition.  Preserve that exact rule for malformed overlap too.
          if (partition == previous_partition) continue;
          previous_partition = partition;
          if (input.default_labels.data[partition] ==
              input.override_labels.data[override_index]) continue;
          add_delta(input.default_labels.data[partition], -1);
          add_delta(input.override_labels.data[override_index], 1);
        }
        if (delta_overflow) return Status::kOverflow;
        for (std::size_t index = 0; index < touched; ++index) {
          const std::uint32_t group = output->touched_groups.data[index];
          const std::int64_t count =
              static_cast<std::int64_t>(output->base_group_counts.data[group]) +
              output->group_deltas.data[group];
          if (count < 0) return Status::kInvalidInput;
          if ((count != 0) == (output->base_group_counts.data[group] != 0))
            continue;
          const std::uint8_t mask =
              static_cast<std::uint8_t>(1U << (group % 8));
          if (count == 0)
            row[group / 8] &= static_cast<std::uint8_t>(~mask);
          else
            row[group / 8] |= mask;
        }
      }
      if (is_ordinary) ++ordinary;
      if (is_special) ++special;
    }
    return ordinary == snapshot.ordinary_token_ids.size &&
                   special == input.special_token_ids.size
               ? Status::kOk
               : Status::kInvalidInput;
  }
  // Compact publication has no dense compatibility buffer.  A token table
  // that is not exactly the schema ordinary universe plus active specials
  // cannot be represented by token_class_ids and must fail closed instead of
  // falling through to the legacy dense writer.
  if (compact_requested) return Status::kInvalidInput;
  std::fill_n(output->packed_rows.data, input.token_ids.size * row_bytes, 0);
  auto set_label = [&](std::size_t token_index, std::int32_t label) {
    if (label < 0 || static_cast<std::size_t>(label) >= total_label_count) return;
    const std::int64_t first = input.group_offsets.data[label];
    const std::int64_t last = input.group_offsets.data[label + 1];
    for (std::int64_t index = first; index < last; ++index) {
      const std::int32_t group = input.group_ids.data[index];
      if (group >= 0 && static_cast<std::size_t>(group) < input.group_count) {
        output->packed_rows.data[token_index * row_bytes + group / 8] |=
            static_cast<std::uint8_t>(1U << (group % 8));
      }
    }
  };
  for (std::size_t token_index = 0; token_index < input.token_ids.size;
       ++token_index) {
    const std::uint32_t token = input.token_ids.data[token_index];
    const auto* special = input.special_token_ids.size == 0
                              ? nullptr
                              : std::lower_bound(
                                    input.special_token_ids.data,
                                    input.special_token_ids.data +
                                        input.special_token_ids.size,
                                    token);
    if (special != nullptr &&
        special != input.special_token_ids.data + input.special_token_ids.size &&
        *special == token) {
      set_label(token_index,
                static_cast<std::int32_t>(input.ordinary_label_count +
                                          (special - input.special_token_ids.data)));
      continue;
    }
    if (snapshot.ordinary_token_ids.size == 0) continue;
    const auto* found = std::lower_bound(snapshot.ordinary_token_ids.data,
        snapshot.ordinary_token_ids.data + snapshot.ordinary_token_ids.size, token);
    if (found == snapshot.ordinary_token_ids.data + snapshot.ordinary_token_ids.size ||
        *found != token) {
      continue;
    }
    // Subset/unsorted compatibility input can use the same immutable first-
    // wins signature. This does not expand memberships or construct a new
    // per-BLOCK representation, and preserves unsupported/special handling.
    if (has_signature_classes) {
      const auto class_id = snapshot.ordinary_class_ids.data[
          static_cast<std::size_t>(found - snapshot.ordinary_token_ids.data)];
      std::size_t event = snapshot.class_override_offsets.data[class_id];
      const auto end = snapshot.class_override_offsets.data[class_id + 1];
      for (std::size_t partition = 0; partition < partition_count; ++partition) {
        auto label = input.default_labels.data[partition];
        if (event < end && snapshot.override_partition_ids.data[
                snapshot.class_override_ids.data[event]] == partition) {
          label = input.override_labels.data[snapshot.class_override_ids.data[event++]];
        }
        set_label(token_index, label);
      }
      continue;
    }
    for (std::size_t partition = 0; partition < partition_count; ++partition) {
      std::int32_t label = input.default_labels.data[partition];
      for (std::size_t override_index =
               snapshot.partition_override_offsets.data[partition];
           override_index <
           snapshot.partition_override_offsets.data[partition + 1];
           ++override_index) {
        const auto membership_row = snapshot.membership_row_ids.size
            ? snapshot.membership_row_ids.data[override_index] : override_index;
        const std::size_t first = snapshot.membership_offsets.data[membership_row];
        const std::size_t last =
            snapshot.membership_offsets.data[membership_row + 1];
        if (ContainsBigEndianU32(snapshot.membership_tokens_u32be.data + 4 * first,
                                 last - first, token)) {
          label = input.override_labels.data[override_index];
          break;
        }
      }
      set_label(token_index, label);
    }
  }
  return Status::kOk;
}

inline Status ClassifyPackedGroupRowsTrusted(
    const ClassifierSchemaSnapshotView& snapshot,
    const ClassifierRowsInput& input, ClassifierRowsOutput* output) {
  return ClassifyPackedGroupRowsTrustedImpl(snapshot, input, output, false);
}

inline Status ClassifyPackedGroupRowsTrustedExactUniverse(
    const ClassifierSchemaSnapshotView& snapshot,
    const ClassifierRowsInput& input, ClassifierRowsOutput* output) {
  return ClassifyPackedGroupRowsTrustedImpl(snapshot, input, output, true);
}

inline Status ClassifyPackedGroupRows(
    const ClassifierSchemaSnapshotView& snapshot,
    const ClassifierRowsInput& input, ClassifierRowsOutput* output) {
  const Status snapshot_status = ValidateSnapshot(snapshot);
  if (snapshot_status != Status::kOk) return snapshot_status;
  return ClassifyPackedGroupRowsTrusted(snapshot, input, output);
}

// Request-owned, nonstructural ordered sampling topology. Public application
// groups follow the original program edge order, NOT compact Boolean group
// order. Label occurrences are never sorted/deduplicated: their position fixes
// the legacy multinomial RNG element and preserves derivation multiplicity.
struct OrderedSamplingInput {
  Span<std::int32_t> sources, targets, groups;
  Span<std::int64_t> group_label_lengths, edge_label_ids;
  std::size_t cell_count = 0, label_count = 0;
  // Optional device -> public group map. Avoid a second per-application
  // column; explicit compatibility exports may materialize public groups.
  Span<std::uint32_t> group_origins;
  // Native production borrows immutable schema recipes. Only the transfer
  // writer materializes compact IDs, directly in the final pinned span.
  Span<std::uint32_t> recipe_edges, recipe_offsets;
  Span<std::int64_t> recipe_labels;
  Span<std::int32_t> label_to_compact;
  bool BorrowedRecipes() const { return recipe_offsets.size != 0; }
  std::int64_t Label(std::size_t group, std::size_t ordinal,
                     std::size_t flat_index) const {
    if (!BorrowedRecipes()) return edge_label_ids.data[flat_index];
    if (group >= recipe_edges.size) return -1;
    const auto edge = recipe_edges.data[group];
    if (static_cast<std::size_t>(edge) + 1 >= recipe_offsets.size) return -1;
    const auto first = recipe_offsets.data[edge], last = recipe_offsets.data[edge + 1];
    if (last < first || last > recipe_labels.size || ordinal >= last - first) return -1;
    const auto global = recipe_labels.data[first + ordinal];
    return global >= 0 && static_cast<std::size_t>(global) < label_to_compact.size
        ? label_to_compact.data[global] : -1;
  }
  std::int64_t PublicGroup(std::size_t application) const {
    const auto group = groups.data[application];
    if (group_origins.size == 0) return group;
    return group >= 0 && static_cast<std::size_t>(group) < group_origins.size
        ? static_cast<std::int64_t>(group_origins.data[group]) : -1;
  }
};

// Schema-universal sampling rows keep the original membership slots (including
// excluded positions) instead of flattening labels into a duplicated H x T
// matrix. Negative membership ID means the shared ordinary universe; negative
// exclusion ID means no exclusions. Label IDs here are GLOBAL schema IDs.
struct OrderedSamplingLabels {
  Span<std::uint32_t> ordinary_tokens, member_tokens, exclusion_positions, special_tokens;
  Span<std::int64_t> member_offsets, label_membership_ids, exclusion_offsets, label_exclusion_ids;
  std::uint64_t exclusion_identity = 0;  // immutable SERVICE dictionary, never a pointer key
};

inline bool ValidateOrderedSamplingLabels(
    const OrderedSamplingLabels& labels,
    MutableSpan<std::uint8_t> checked_rows = {}) {
  if (!ValidSpan(labels.ordinary_tokens) || !ValidSpan(labels.member_tokens) ||
      !ValidSpan(labels.exclusion_positions) || !ValidSpan(labels.special_tokens) ||
      !ValidSpan(labels.member_offsets) || !ValidSpan(labels.label_membership_ids) ||
      !ValidSpan(labels.exclusion_offsets) || !ValidSpan(labels.label_exclusion_ids) ||
      labels.label_membership_ids.size != labels.label_exclusion_ids.size) return false;
  const auto offsets_valid = [](Span<std::int64_t> offsets, std::size_t length) {
    if (offsets.size == 0 || offsets.data[0] != 0 || offsets.data[offsets.size - 1] < 0 ||
        static_cast<std::uint64_t>(offsets.data[offsets.size - 1]) != length) return false;
    for (std::size_t i = 1; i < offsets.size; ++i)
      if (offsets.data[i] < offsets.data[i - 1]) return false;
    return true;
  };
  if (!offsets_valid(labels.member_offsets, labels.member_tokens.size) ||
      !offsets_valid(labels.exclusion_offsets, labels.exclusion_positions.size)) return false;
  const bool memoize = checked_rows.data != nullptr;
  if (memoize) {
    if (checked_rows.size < labels.exclusion_offsets.size - 1) return false;
    std::fill(checked_rows.data,
              checked_rows.data + labels.exclusion_offsets.size - 1, 0);
  }
  for (std::size_t label = 0; label < labels.label_membership_ids.size; ++label) {
    const auto member = labels.label_membership_ids.data[label];
    const auto excluded = labels.label_exclusion_ids.data[label];
    if (member < -1 || excluded < -1 ||
        (member >= 0 && static_cast<std::uint64_t>(member) >= labels.member_offsets.size - 1) ||
        (excluded >= 0 && static_cast<std::uint64_t>(excluded) >= labels.exclusion_offsets.size - 1)) return false;
    const std::size_t length = member < 0 ? labels.ordinary_tokens.size :
        labels.member_offsets.data[member + 1] - labels.member_offsets.data[member];
    if (excluded >= 0) {
      const auto begin = labels.exclusion_offsets.data[excluded];
      const auto end = labels.exclusion_offsets.data[excluded + 1];
      // Row ordering is invariant across labels; its upper bound is not.
      if (!memoize || !checked_rows.data[excluded]) {
        for (auto i = begin; i < end; ++i)
          if (labels.exclusion_positions.data[i] >= length ||
              (i > begin && labels.exclusion_positions.data[i] <= labels.exclusion_positions.data[i - 1])) return false;
        if (memoize) checked_rows.data[excluded] = 1;
      } else if (end > begin && labels.exclusion_positions.data[end - 1] >= length) {
        return false;
      }
    }
  }
  return true;
}

struct OrderedSamplingWorkspace {
  MutableSpan<std::uint64_t> cell_counts, cell_cursors, group_offsets;
};

struct OrderedSamplingOutput {
  MutableSpan<std::int64_t> cell_offsets;
  MutableSpan<std::int64_t> targets, labels, groups, applications;
  std::size_t candidate_count = 0;
};

// All spans are caller-owned and non-overlapping. Workspace may be overwritten
// on failure; output spans are untouched until validation/capacity succeeds.
// No allocation, Python, or retained pointers. Empty topology is valid. This
// routine handles nonstructural ordinary/special labels; layered structural
// actions require their own ordered suffix and must not silently use this ABI.
inline Status BuildOrderedSamplingCandidates(
    const OrderedSamplingInput& input, OrderedSamplingWorkspace* workspace,
    OrderedSamplingOutput* output) {
  if (workspace == nullptr || output == nullptr) return Status::kInvalidInput;
  output->candidate_count = 0;
  const std::size_t cells = input.cell_count;
  const std::size_t groups = input.group_label_lengths.size;
  const std::size_t applications = input.sources.size;
  if (cells > static_cast<std::size_t>(INT32_MAX) ||
      groups > static_cast<std::size_t>(INT32_MAX) ||
      input.label_count > static_cast<std::size_t>(INT64_MAX) ||
      applications > static_cast<std::size_t>(INT64_MAX)) return Status::kOverflow;
  if (!ValidSpan(input.sources) || !ValidSpan(input.targets) ||
      !ValidSpan(input.groups) || !ValidSpan(input.group_origins) || !ValidSpan(input.group_label_lengths) ||
      !ValidSpan(input.edge_label_ids) || !ValidSpan(input.recipe_edges) ||
      !ValidSpan(input.recipe_offsets) || !ValidSpan(input.recipe_labels) ||
      !ValidSpan(input.label_to_compact) || !ValidSpan(workspace->cell_counts) ||
      !ValidSpan(workspace->cell_cursors) || !ValidSpan(workspace->group_offsets) ||
      !ValidSpan(output->cell_offsets) || !ValidSpan(output->targets) ||
      !ValidSpan(output->labels) || !ValidSpan(output->groups) ||
      !ValidSpan(output->applications) || input.targets.size != applications ||
      input.groups.size != applications) return Status::kInvalidInput;
  if (workspace->cell_counts.size < cells || workspace->cell_cursors.size < cells ||
      workspace->group_offsets.size < groups + 1 || output->cell_offsets.size < cells + 1)
    return Status::kInsufficientOutput;
  for (std::size_t cell = 0; cell < cells; ++cell) {
    workspace->cell_counts.data[cell] = 0;
    // During validation this is the previous edge group for the cell + 1.
    workspace->cell_cursors.data[cell] = 0;
  }
  std::uint64_t covered = 0;
  workspace->group_offsets.data[0] = 0;
  for (std::size_t group = 0; group < groups; ++group) {
    const auto length = input.group_label_lengths.data[group];
    if (length < 0) return Status::kInvalidInput;
    if (static_cast<std::uint64_t>(length) > static_cast<std::uint64_t>(INT64_MAX) - covered)
      return Status::kOverflow;
    covered += static_cast<std::uint64_t>(length);
    workspace->group_offsets.data[group + 1] = covered;
  }
  if (!input.BorrowedRecipes() && covered != input.edge_label_ids.size) return Status::kInvalidInput;
  for (std::size_t group = 0; group < groups; ++group) {
    const auto first = workspace->group_offsets.data[group];
    for (std::size_t k = 0; k < static_cast<std::size_t>(input.group_label_lengths.data[group]); ++k) {
      const auto label = input.Label(group, k, first + k);
      if (label < 0 || static_cast<std::uint64_t>(label) >= input.label_count)
        return Status::kInvalidInput;
    }
  }
  std::uint64_t required = 0;
  for (std::size_t app = 0; app < applications; ++app) {
    const auto source = input.sources.data[app], target = input.targets.data[app];
    const auto group = input.PublicGroup(app);
    if (source == -1 && target == -1 && group == -1) continue;
    if (source < 0 || target < 0 || group < 0 ||
        static_cast<std::size_t>(source) >= cells ||
        static_cast<std::size_t>(target) >= cells ||
        static_cast<std::size_t>(group) >= groups) return Status::kInvalidInput;
    // One target per edge/source; malformed duplicate or reordered edges must
    // not alter the RNG candidate order while still producing a valid CSR.
    if (workspace->cell_cursors.data[source] > static_cast<std::uint64_t>(group))
      return Status::kInvalidInput;
    workspace->cell_cursors.data[source] = static_cast<std::uint64_t>(group) + 1;
    const auto length = static_cast<std::uint64_t>(input.group_label_lengths.data[group]);
    if (length > static_cast<std::uint64_t>(INT64_MAX) - required) return Status::kOverflow;
    required += length;
    workspace->cell_counts.data[source] += length;
  }
  if (required > output->targets.size || required > output->labels.size ||
      required > output->groups.size || required > output->applications.size)
    return Status::kInsufficientOutput;
  std::uint64_t cursor = 0;
  output->cell_offsets.data[0] = 0;
  for (std::size_t cell = 0; cell < cells; ++cell) {
    workspace->cell_cursors.data[cell] = cursor;
    cursor += workspace->cell_counts.data[cell];
    output->cell_offsets.data[cell + 1] = static_cast<std::int64_t>(cursor);
  }
  for (std::size_t app = 0; app < applications; ++app) {
    const auto source = input.sources.data[app];
    const auto group = input.PublicGroup(app);
    if (source < 0) continue;
    auto& next = workspace->cell_cursors.data[source];
    const auto first = workspace->group_offsets.data[group];
    const auto length = workspace->group_offsets.data[group + 1] - first;
    if (length != 0) {
      std::fill_n(output->targets.data + next, length, input.targets.data[app]);
      if (!input.BorrowedRecipes())
        std::copy_n(input.edge_label_ids.data + first, length, output->labels.data + next);
      else
        for (std::size_t k = 0; k < length; ++k)
          output->labels.data[next + k] = input.Label(group, k, first + k);
      std::fill_n(output->groups.data + next, length, group);
      std::fill_n(output->applications.data + next, length, static_cast<std::int64_t>(app));
      next += length;
    }
  }
  output->candidate_count = static_cast<std::size_t>(required);
  return Status::kOk;
}

}  // namespace fa_decode::planner
