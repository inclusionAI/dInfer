#include "choice_frontier_core.hpp"
#include "planner_parallel.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>

namespace fa_decode::choice_frontier {
namespace {

constexpr std::uint32_t kNoRow =
    std::numeric_limits<std::uint32_t>::max();

bool OrderedOffsets(Span<std::uint32_t> offsets, std::size_t terminal) {
  if (!ValidSpan(offsets) || offsets.size == 0 || offsets.data[0] != 0 ||
      offsets.data[offsets.size - 1] != terminal) {
    return false;
  }
  for (std::size_t index = 1; index < offsets.size; ++index) {
    if (offsets.data[index] < offsets.data[index - 1]) return false;
  }
  return true;
}

template <typename T>
bool AddChecked(T value, T* target) {
  if (value > std::numeric_limits<T>::max() - *target) return false;
  *target += value;
  return true;
}

struct RuntimeRegistry {
  MutableSpan<std::uint32_t> specs;
  MutableSpan<std::uint32_t> masks;
  MutableSpan<std::uint32_t> parents;
  MutableSpan<std::uint32_t> depths;
  std::size_t count = 0;
  MutableSpan<std::uint32_t> hash_indices{};
  MutableSpan<std::uint32_t> hash_stamps{};
  std::uint32_t hash_epoch = 0;
  bool lookup_only = false;
  bool closure_miss = false;
  std::size_t immutable_hash_prefix_count = 0;
  MutableSpan<std::uint32_t> dynamic_hash_buckets{};
  std::size_t* dynamic_hash_bucket_count = nullptr;
  // Resolve-only overlay: indices below prefix->count refer to immutable
  // published columns; new indices refer to caller-owned speculative storage.
  const RuntimeRegistry* prefix = nullptr;
  FrontierOptimizationWorkspace* optimization = nullptr;
  planner_diagnostics::Record* diagnostics = nullptr;
  const std::atomic<bool>* cancel = nullptr;
  // Zero for ordinary/published registries. Compact speculative storage holds
  // only [storage_base, count), while IDs still use the frozen prefix namespace.
  std::size_t storage_base = 0;

  std::size_t Capacity() const { return storage_base + specs.size; }

  std::uint32_t Spec(std::size_t i) const {
    return prefix && i < prefix->count ? prefix->specs.data[i] : specs.data[i - storage_base];
  }
  std::uint32_t Mask(std::size_t i) const {
    return prefix && i < prefix->count ? prefix->masks.data[i] : masks.data[i - storage_base];
  }
  std::uint32_t Parent(std::size_t i) const {
    return prefix && i < prefix->count ? prefix->parents.data[i] : parents.data[i - storage_base];
  }
  std::uint32_t Depth(std::size_t i) const {
    return prefix && i < prefix->count ? prefix->depths.data[i] : depths.data[i - storage_base];
  }
};

std::uint64_t HashRegistryEntry(std::uint32_t spec, std::uint32_t mask,
                                std::uint32_t parent) {
  std::uint64_t value = static_cast<std::uint64_t>(spec) << 32 | mask;
  value ^= static_cast<std::uint64_t>(parent) + UINT64_C(0x9e3779b97f4a7c15) +
           (value << 6) + (value >> 2);
  value ^= value >> 33;
  value *= UINT64_C(0xff51afd7ed558ccd);
  value ^= value >> 33;
  return value;
}

bool RegistryHashEnabled(const RuntimeRegistry& registry) {
  return registry.hash_epoch != 0 && registry.hash_indices.size != 0 &&
         registry.hash_indices.size == registry.hash_stamps.size &&
         registry.specs.size <=
             std::numeric_limits<std::size_t>::max() / 2 &&
         registry.hash_indices.size >= registry.specs.size * 2 &&
         (registry.hash_indices.size & (registry.hash_indices.size - 1)) == 0;
}

Status InsertRegistryHash(RuntimeRegistry* registry, std::uint32_t index) {
  const std::size_t mask = registry->hash_indices.size - 1;
  std::size_t bucket = static_cast<std::size_t>(HashRegistryEntry(
                           registry->Spec(index),
                           registry->Mask(index),
                           registry->Parent(index))) & mask;
  for (std::size_t probe = 0; probe < registry->hash_indices.size; ++probe) {
    if (registry->hash_stamps.data[bucket] != registry->hash_epoch) {
      if (index >= registry->immutable_hash_prefix_count &&
          registry->dynamic_hash_bucket_count != nullptr) {
        if (*registry->dynamic_hash_bucket_count >=
                registry->dynamic_hash_buckets.size ||
            bucket > std::numeric_limits<std::uint32_t>::max()) {
          return Status::kInsufficientOutput;
        }
        registry->dynamic_hash_buckets
            .data[(*registry->dynamic_hash_bucket_count)++] =
            static_cast<std::uint32_t>(bucket);
      }
      registry->hash_stamps.data[bucket] = registry->hash_epoch;
      registry->hash_indices.data[bucket] = index;
      return Status::kOk;
    }
    const std::uint32_t existing = registry->hash_indices.data[bucket];
    if (existing >= registry->count) return Status::kInvalidInput;
    if (registry->Spec(existing) == registry->Spec(index) &&
        registry->Mask(existing) == registry->Mask(index) &&
        registry->Parent(existing) == registry->Parent(index)) {
      return Status::kOk;
    }
    bucket = (bucket + 1) & mask;
  }
  return Status::kInsufficientOutput;
}

Status Intern(RuntimeRegistry* registry, std::uint32_t spec,
              std::uint32_t mask, std::uint32_t parent,
              std::uint32_t* result, bool* resolved = nullptr) {
  if (parent >= registry->count) return Status::kInvalidInput;
  if (resolved != nullptr) *resolved = false;
  if (registry->prefix != nullptr) {
    const auto& prefix = *registry->prefix;
    const auto hash_mask = prefix.hash_indices.size - 1;
    std::size_t bucket = HashRegistryEntry(spec, mask, parent) & hash_mask;
    for (std::size_t probe = 0; probe < prefix.hash_indices.size; ++probe) {
      if (prefix.hash_stamps.data[bucket] != prefix.hash_epoch) break;
      const auto index = prefix.hash_indices.data[bucket];
      if (index > 0 && index < prefix.count &&
          prefix.specs.data[index] == spec && prefix.masks.data[index] == mask &&
          prefix.parents.data[index] == parent) {
        *result = index;
        if (resolved != nullptr) *resolved = true;
        return Status::kOk;
      }
      bucket = (bucket + 1) & hash_mask;
    }
  }
  // A lookup-only registry is constructed only after the indexed resolver
  // validates its hash once, outside the effect/program/op loops.
  if (registry->lookup_only || RegistryHashEnabled(*registry)) {
    const std::size_t hash_mask = registry->hash_indices.size - 1;
    std::size_t bucket = static_cast<std::size_t>(
                             HashRegistryEntry(spec, mask, parent)) & hash_mask;
    for (std::size_t probe = 0; probe < registry->hash_indices.size; ++probe) {
      if (registry->hash_stamps.data[bucket] != registry->hash_epoch) break;
      const std::uint32_t index = registry->hash_indices.data[bucket];
      if (index >= registry->Capacity()) return Status::kInvalidInput;
      // Lookup-only executor resolution shares the materializer's epoch.
      // Productivity analysis may have inserted unpublished tail entries;
      // root and that tail remain probe-chain occupants but are not members
      // of the published request closure.
      if (registry->lookup_only &&
          (index == 0 || index >= registry->count)) {
        bucket = (bucket + 1) & hash_mask;
        continue;
      }
      if (index >= registry->count) return Status::kInvalidInput;
      if (registry->Spec(index) == spec && registry->Mask(index) == mask &&
          registry->Parent(index) == parent) {
        *result = index;
        if (resolved != nullptr) *resolved = true;
        return Status::kOk;
      }
      bucket = (bucket + 1) & hash_mask;
    }
  } else {
    for (std::size_t index = registry->prefix ? registry->prefix->count : 1;
         index < registry->count; ++index) {
      if (registry->Spec(index) == spec && registry->Mask(index) == mask &&
          registry->Parent(index) == parent) {
        *result = static_cast<std::uint32_t>(index);
        if (resolved != nullptr) *resolved = true;
        return Status::kOk;
      }
    }
  }
  if (registry->lookup_only) {
    registry->closure_miss = true;
    return Status::kOk;
  }
  if (registry->count >= registry->Capacity() ||
      registry->count >= std::numeric_limits<std::uint32_t>::max() ||
      registry->Depth(parent) ==
          std::numeric_limits<std::uint32_t>::max()) {
    return registry->count >= registry->Capacity()
               ? Status::kInsufficientOutput
               : Status::kOverflow;
  }
  const std::size_t index = registry->count++;
  const auto local = index - registry->storage_base;
  registry->specs.data[local] = spec;
  registry->masks.data[local] = mask;
  registry->parents.data[local] = parent;
  registry->depths.data[local] = registry->Depth(parent) + 1;
  if (RegistryHashEnabled(*registry)) {
    const Status inserted =
        InsertRegistryHash(registry, static_cast<std::uint32_t>(index));
    if (inserted != Status::kOk) return inserted;
  }
  *result = static_cast<std::uint32_t>(index);
  if (resolved != nullptr) *resolved = true;
  return Status::kOk;
}

Status ApplyOp(RuntimeRegistry* registry,
               const RerootableTopologyView& topology,
               std::uint32_t source, std::uint32_t op_index,
               bool* valid, std::uint32_t* target) {
  const std::uint8_t kind = topology.op_kinds.data[op_index];
  const std::uint32_t spec = topology.op_specs.data[op_index];
  if (kind == 0) {
    if (registry->lookup_only)
      return Intern(registry, spec, 0, source, target, valid);
    *valid = true;
    return Intern(registry, spec, 0, source, target);
  }
  if (source == 0 || source >= registry->count ||
      registry->Spec(source) != spec) {
    *valid = false;
    return Status::kOk;
  }
  const std::uint32_t seen = registry->Mask(source);
  if (kind == 1 || kind == 2) {
    const std::int32_t field = topology.op_fields.data[op_index];
    if ((kind == 1 && seen != 0) || (kind == 2 && seen == 0)) {
      *valid = false;
      return Status::kOk;
    }
    const std::uint32_t field_bit = std::uint32_t{1} << field;
    if ((seen & field_bit) != 0) {
      *valid = false;
      return Status::kOk;
    }
    if (registry->lookup_only) {
      return Intern(registry, spec, seen | field_bit,
                    registry->Parent(source), target, valid);
    }
    *valid = true;
    return Intern(registry, spec, seen | field_bit,
                  registry->Parent(source), target);
  }
  if ((seen & topology.spec_required_masks.data[spec]) !=
      topology.spec_required_masks.data[spec]) {
    *valid = false;
    return Status::kOk;
  }
  *valid = true;
  *target = registry->Parent(source);
  return Status::kOk;
}

Status ApplyProgramUncached(RuntimeRegistry* registry,
                    const RerootableTopologyView& topology,
                    std::uint32_t source, std::uint32_t program_index,
                    bool* valid, std::uint32_t* target) {
  std::uint32_t current = source;
  for (std::uint32_t op = topology.program_op_offsets.data[program_index];
       op < topology.program_op_offsets.data[program_index + 1]; ++op) {
    bool op_valid = false;
    const Status status =
        ApplyOp(registry, topology, current, op, &op_valid, &current);
    if (status != Status::kOk) return status;
    if (!op_valid) {
      *valid = false;
      return Status::kOk;
    }
  }
  *valid = true;
  *target = current;
  return Status::kOk;
}

template <typename Function>
Status Memoized(RuntimeRegistry* registry, MutableSpan<EffectMemoEntry> entries,
                std::uint32_t source, std::uint32_t operation, bool* valid,
                std::uint32_t* target, bool program, Function&& evaluate) {
  planner_diagnostics::Count(registry->diagnostics, program
      ? planner_diagnostics::kProgramCalls : planner_diagnostics::kEffectCalls);
  EffectMemoEntry* entry = nullptr;
  const auto key = (static_cast<std::uint64_t>(operation) << 32) | source;
  if (registry->optimization && entries.size != 0) {
    const auto mixed = (key ^ (key >> 29)) * 0x9e3779b97f4a7c15ULL;
    entry = entries.data + (mixed ^ (mixed >> 32)) % entries.size;
    if (entry->epoch == registry->optimization->memo_epoch && entry->key == key) {
      planner_diagnostics::Count(registry->diagnostics, program
          ? planner_diagnostics::kProgramHits : planner_diagnostics::kEffectHits);
      *valid = entry->valid;
      if (*valid) *target = entry->target;
      return Status::kOk;
    }
  }
  const auto status = evaluate();
  // Never memoize an error/oversize. Every unseen alternative still runs in
  // original order, including non-committing programs and their interning.
  if (entry && status == Status::kOk) {
    *entry = {key, registry->optimization->memo_epoch, *valid ? *target : 0, *valid};
  }
  return status;
}

Status ApplyProgram(RuntimeRegistry* registry,
                    const RerootableTopologyView& topology,
                    std::uint32_t source, std::uint32_t program_index,
                    bool* valid, std::uint32_t* target) {
  return Memoized(registry, registry->optimization ? registry->optimization->programs
                                                 : MutableSpan<EffectMemoEntry>{},
                  source, program_index, valid, target, true, [&] {
    return ApplyProgramUncached(registry, topology, source, program_index, valid, target);
  });
}

Status ApplyEffectUncached(RuntimeRegistry* registry,
                   const RerootableTopologyView& topology,
                   std::uint32_t source, std::uint32_t effect,
                   bool* valid, std::uint32_t* target) {
  std::uint32_t current = source;
  for (std::uint32_t step = topology.effect_step_offsets.data[effect];
       step < topology.effect_step_offsets.data[effect + 1]; ++step) {
    bool any_valid = false;
    std::uint32_t first_target = 0;
    for (std::uint32_t candidate =
             topology.step_program_offsets.data[step];
         candidate < topology.step_program_offsets.data[step + 1];
         ++candidate) {
      bool candidate_valid = false;
      std::uint32_t candidate_target = 0;
      const Status status = ApplyProgram(registry, topology, current, candidate,
                                         &candidate_valid, &candidate_target);
      if (status != Status::kOk) return status;
      if (candidate_valid) {
        if (!any_valid) first_target = candidate_target;
        any_valid = true;
      }
    }
    if (!any_valid) {
      *valid = false;
      return Status::kOk;
    }
    if (topology.step_commits.data[step] != 0) current = first_target;
  }
  *valid = true;
  *target = current;
  return Status::kOk;
}

Status ApplyEffect(RuntimeRegistry* registry,
                   const RerootableTopologyView& topology,
                   std::uint32_t source, std::uint32_t effect,
                   bool* valid, std::uint32_t* target) {
  return Memoized(registry, registry->optimization ? registry->optimization->effects
                                                 : MutableSpan<EffectMemoEntry>{},
                  source, effect, valid, target, false, [&] {
    return ApplyEffectUncached(registry, topology, source, effect, valid, target);
  });
}

// Workers only read the frozen registry. Their local interning journals include
// ALL intermediate nodes, including failed and non-committing alternatives.
// The submitter replays journals in source order; parent IDs are translated
// before Intern, so duplicates created by earlier queries get the same IDs as
// serial evaluation. Oversized/error queries rerun serially at their position.
Status EvaluateStateBatch(RuntimeRegistry* registry,
                          const RerootableTopologyView& topology,
                          std::uint32_t effect, StateBatchWorkspace* batch,
                          std::size_t count, planner_parallel::Team* team) {
  if (planner_diagnostics::Canceled(registry->cancel)) return Status::kCanceled;
  const bool parallel = team && count >= 128 && RegistryHashEnabled(*registry);
  const RuntimeRegistry prefix = *registry;
  if (parallel) {
    team->For(count, 8, [&](std::size_t begin, std::size_t end) {
      for (auto i = begin; i < end; ++i) {
        auto& q = batch->queries.data[i];
        q.valid = false; q.target = 0; q.nodes = 0;
        if (planner_diagnostics::Canceled(registry->cancel)) {
          q.status = Status::kCanceled;
          continue;
        }
        auto* columns = batch->storage.data + i * 4 * kStateBatchNodes;
        RuntimeRegistry local{{columns, kStateBatchNodes},
            {columns + kStateBatchNodes, kStateBatchNodes},
            {columns + 2 * kStateBatchNodes, kStateBatchNodes},
            {columns + 3 * kStateBatchNodes, kStateBatchNodes}, prefix.count};
        local.prefix = &prefix;
        local.storage_base = prefix.count;
        q.status = q.source >= prefix.count ? Status::kInvalidInput :
            ApplyEffect(&local, topology, q.source, effect, &q.valid, &q.target);
        q.nodes = static_cast<std::uint32_t>(local.count - prefix.count);
      }
    });
    planner_diagnostics::Count(registry->diagnostics, planner_diagnostics::kStateBatchQueries, count);
  }
  for (std::size_t i = 0; i < count; ++i) {
    if (planner_diagnostics::Canceled(registry->cancel)) return Status::kCanceled;
    auto& q = batch->queries.data[i];
    if (!parallel || q.status != Status::kOk) {
      if (parallel) planner_diagnostics::Count(registry->diagnostics, planner_diagnostics::kStateBatchFallback);
      if (q.source >= registry->count) return Status::kInvalidInput;
      q.status = ApplyEffect(registry, topology, q.source, effect, &q.valid, &q.target);
      if (q.status != Status::kOk) return q.status;
      continue;
    }
    auto* columns = batch->storage.data + i * 4 * kStateBatchNodes;
    auto* mapping = columns + 3 * kStateBatchNodes;
    planner_diagnostics::Count(registry->diagnostics, planner_diagnostics::kStateBatchNodes, q.nodes);
    for (std::size_t n = 0; n < q.nodes; ++n) {
      const auto parent = columns[2 * kStateBatchNodes + n];
      const auto mapped_parent = parent < prefix.count ? parent : mapping[parent - prefix.count];
      const auto status = Intern(registry, columns[n], columns[kStateBatchNodes + n],
                                  mapped_parent, mapping + n);
      if (status != Status::kOk) return status;
    }
    if (q.valid && q.target >= prefix.count) q.target = mapping[q.target - prefix.count];
    // Publish only on the submitter. Program memo warming can differ, but
    // never the registry, valid result, target, or publication order.
    if (registry->optimization) {
      bool valid = q.valid; std::uint32_t target = q.target;
      const auto status = Memoized(registry, registry->optimization->effects,
          q.source, effect, &valid, &target, false, [&] { return Status::kOk; });
      if (status != Status::kOk || valid != q.valid || (valid && target != q.target))
        return Status::kInvalidInput;
    }
  }
  return Status::kOk;
}

template <class Emit>
Status ApplyBatchedRow(RuntimeRegistry* registry, const RerootableTopologyView& topology,
                       const std::uint64_t* words, std::size_t word_count,
                       std::uint32_t effect, StateBatchWorkspace* batch,
                       planner_parallel::Team* team, Emit&& emit) {
  std::size_t pending = 0;
  const auto flush = [&]() -> Status {
    const auto status = EvaluateStateBatch(registry, topology, effect, batch, pending, team);
    if (status != Status::kOk) return status;
    for (std::size_t i = 0; i < pending; ++i) {
      const auto& q = batch->queries.data[i];
      if (q.valid) {
        const auto emitted = emit(q.source, q.target);
        if (emitted != Status::kOk) return emitted;
      }
    }
    pending = 0;
    return Status::kOk;
  };
  for (std::size_t w = 0; w < word_count; ++w) {
    if ((w & 255) == 0 && planner_diagnostics::Canceled(registry->cancel)) return Status::kCanceled;
    auto bits = words[w];
    while (bits) {
      batch->queries.data[pending++].source = static_cast<std::uint32_t>(w * 64 + LeastBit(bits));
      if (pending == kStateBatchQueries) {
        const auto status = flush();
        if (status != Status::kOk) return status;
      }
      bits &= bits - 1;
    }
  }
  return pending ? flush() : Status::kOk;
}

std::size_t RowOffset(std::uint32_t row, std::size_t word_stride) {
  return static_cast<std::size_t>(row) * word_stride;
}

bool RowEmpty(const std::uint64_t* rows, std::uint32_t row,
              std::size_t row_stride, std::size_t word_count) {
  const std::size_t offset = RowOffset(row, row_stride);
  for (std::size_t word = 0; word < word_count; ++word) {
    if (rows[offset + word] != 0) return false;
  }
  return true;
}

bool RowsEqual(const std::uint64_t* rows, std::uint32_t left,
               std::uint32_t right, std::size_t row_stride,
               std::size_t word_count) {
  return std::memcmp(rows + RowOffset(left, row_stride),
                     rows + RowOffset(right, row_stride),
                     word_count * sizeof(std::uint64_t)) == 0;
}

std::uint64_t HashRowWord(std::uint64_t hash, std::uint64_t value) {
  value ^= value >> 33;
  value *= UINT64_C(0xff51afd7ed558ccd);
  value ^= value >> 33;
  return (hash ^ value) * UINT64_C(0x100000001b3);
}

std::uint64_t FinishRowHash(std::uint64_t hash) {
  hash ^= hash >> 33;
  hash *= UINT64_C(0xc4ceb9fe1a85ec53);
  return hash ^ (hash >> 33);
}

std::uint64_t HashRow(const std::uint64_t* rows, std::uint32_t row,
                      std::size_t row_stride, std::size_t word_count) {
  const std::size_t offset = RowOffset(row, row_stride);
  std::uint64_t hash = UINT64_C(0xcbf29ce484222325);
  for (std::size_t word = 0; word < word_count; ++word) {
    hash = HashRowWord(hash, rows[offset + word]);
  }
  return FinishRowHash(hash);
}

std::uint64_t CountRow(const std::uint64_t* rows, std::uint32_t row,
                       std::size_t row_stride, std::size_t word_count) {
  std::uint64_t result = 0;
  const std::size_t offset = RowOffset(row, row_stride);
  for (std::size_t word = 0; word < word_count; ++word) {
    result += CountBits(rows[offset + word]);
  }
  return result;
}

void SetRowBit(std::uint64_t* rows, std::uint32_t row,
               std::size_t word_stride, std::uint32_t bit) {
  rows[RowOffset(row, word_stride) + (bit >> 6)] |=
      std::uint64_t{1} << (bit & 63);
}

Status ApplyEffectRow(RuntimeRegistry* registry,
                      const RerootableTopologyView& topology,
                      const std::uint64_t* frontier,
                      std::size_t row_stride, std::size_t source_word_count,
                      std::size_t* matrix_live_word_count,
                      std::uint32_t source_row,
                      std::uint32_t target_row, std::uint32_t effect,
                      std::uint64_t* following, std::size_t* output_width = nullptr,
                      StateBatchWorkspace* batch = nullptr, planner_parallel::Team* team = nullptr) {
  if (matrix_live_word_count == nullptr) return Status::kInvalidInput;
  const std::size_t offset = RowOffset(source_row, row_stride);
  if (batch && team && registry->optimization &&
      registry->optimization->row_counts.data[source_row] >= 128) {
    return ApplyBatchedRow(registry, topology, frontier + offset, source_word_count,
        effect, batch, team, [&](std::uint32_t, std::uint32_t resolved) {
          const auto width = RegistryWordCount(static_cast<std::size_t>(resolved) + 1);
          if (width > row_stride) return Status::kInvalidInput;
          *matrix_live_word_count = std::max(*matrix_live_word_count, width);
          SetRowBit(following, target_row, row_stride, resolved);
          if (output_width) *output_width = std::max(*output_width, width);
          return Status::kOk;
        });
  }
  for (std::size_t word_index = 0; word_index < source_word_count;
       ++word_index) {
    if ((word_index & 255) == 0 && planner_diagnostics::Canceled(registry->cancel))
      return Status::kCanceled;
    std::uint64_t word = frontier[offset + word_index];
    while (word != 0) {
      const unsigned bit = LeastBit(word);
      const std::uint64_t source_id = word_index * 64 + bit;
      if (source_id >= registry->count) return Status::kInvalidInput;
      bool valid = false;
      std::uint32_t resolved = 0;
      const Status status = ApplyEffect(
          registry, topology, static_cast<std::uint32_t>(source_id), effect,
          &valid, &resolved);
      if (status != Status::kOk) return status;
      if (valid) {
        const std::size_t target_word_count =
            RegistryWordCount(static_cast<std::size_t>(resolved) + 1);
        if (target_word_count > row_stride) return Status::kInvalidInput;
        *matrix_live_word_count =
            std::max(*matrix_live_word_count, target_word_count);
        SetRowBit(following, target_row, row_stride, resolved);
        if (output_width) *output_width = std::max(*output_width, target_word_count);
      }
      word &= word - 1;
    }
  }
  return Status::kOk;
}

bool WorkspaceSpansValid(const RerootableTopologyWorkspace& workspace) {
  return ValidSpan(workspace.registry_specs) &&
         ValidSpan(workspace.registry_masks) &&
         ValidSpan(workspace.registry_parents) &&
         ValidSpan(workspace.registry_depths) &&
         ValidSpan(workspace.reachable_words) &&
         ValidSpan(workspace.frontier_words) &&
         ValidSpan(workspace.following_words) &&
         ValidSpan(workspace.frontier_order) &&
         ValidSpan(workspace.following_order) &&
         ValidSpan(workspace.next_order) &&
         ValidSpan(workspace.group_representatives) &&
         ValidSpan(workspace.group_heads) &&
         ValidSpan(workspace.group_tails) &&
         ValidSpan(workspace.next_group_source) &&
         ValidSpan(workspace.target_stamps) &&
         ValidSpan(workspace.plain_targets) &&
         ValidSpan(workspace.choice_targets) &&
         ValidSpan(workspace.touched_rows) &&
         ValidSpan(workspace.touched_row_stamps) &&
         ValidSpan(workspace.group_hash_groups) &&
         ValidSpan(workspace.group_hash_stamps) &&
         ValidSpan(workspace.registry_hash_indices) &&
         ValidSpan(workspace.registry_hash_stamps) &&
         ValidSpan(workspace.dynamic_registry_hash_buckets) &&
         workspace.state != nullptr;
}

bool OutputSpansValid(const RerootableTopologyOutput& output) {
  return ValidSpan(output.active_rows) && ValidSpan(output.reachable_words) &&
         ValidSpan(output.productive_words) &&
         ValidSpan(output.frontier_cells_by_position);
}

Status PrepareRowMatrices(RerootableTopologyWorkspace* workspace,
                          std::size_t row_count,
                          std::size_t word_capacity,
                          std::size_t matrix_words,
                          std::size_t initial_live_word_count,
                          std::uint32_t* row_epoch) {
  auto& state = *workspace->state;
  if (initial_live_word_count > word_capacity) return Status::kInvalidInput;
  if (state.matrix_word_stride != word_capacity) {
    std::fill_n(workspace->reachable_words.data, matrix_words, 0);
    std::fill_n(workspace->frontier_words.data, matrix_words, 0);
    std::fill_n(workspace->following_words.data, matrix_words, 0);
    std::fill_n(workspace->touched_row_stamps.data, row_count, 0);
    std::fill_n(workspace->target_stamps.data, row_count, 0);
    std::fill_n(workspace->group_hash_stamps.data,
                workspace->group_hash_stamps.size, 0);
    std::fill_n(workspace->registry_hash_stamps.data,
                workspace->registry_hash_stamps.size, 0);
    state.touched_row_count = 0;
    state.touched_row_epoch = 0;
    state.target_epoch = 0;
    state.group_hash_epoch = 0;
    state.registry_hash_epoch = 0;
    state.prepared_registry_hash_epoch = 0;
    state.prepared_registry_hash_count = 0;
    state.dynamic_registry_hash_bucket_count = 0;
    state.matrix_word_stride = word_capacity;
    state.matrix_live_word_count = initial_live_word_count;
  } else {
    if (state.touched_row_count > row_count ||
        state.touched_row_count > workspace->touched_rows.size ||
        state.matrix_live_word_count > word_capacity) {
      return Status::kInvalidInput;
    }
    for (std::size_t index = 0; index < state.touched_row_count; ++index) {
      const std::uint32_t row = workspace->touched_rows.data[index];
      if (row >= row_count) return Status::kInvalidInput;
      const std::size_t offset = RowOffset(row, word_capacity);
      std::fill_n(workspace->reachable_words.data + offset,
                  state.matrix_live_word_count, 0);
      std::fill_n(workspace->frontier_words.data + offset,
                  state.matrix_live_word_count, 0);
      std::fill_n(workspace->following_words.data + offset,
                  state.matrix_live_word_count, 0);
    }
    state.touched_row_count = 0;
    state.matrix_live_word_count = initial_live_word_count;
  }
  return AdvanceWorkspaceEpoch(workspace->touched_row_stamps,
                               &state.touched_row_epoch, row_epoch);
}

Status TrackRow(RerootableTopologyWorkspace* workspace, std::uint32_t row,
                std::size_t row_count, std::uint32_t row_epoch) {
  auto& state = *workspace->state;
  if (row >= row_count) return Status::kInvalidInput;
  if (workspace->touched_row_stamps.data[row] == row_epoch)
    return Status::kOk;
  if (state.touched_row_count >= workspace->touched_rows.size)
    return Status::kInsufficientOutput;
  workspace->touched_row_stamps.data[row] = row_epoch;
  workspace->touched_rows.data[state.touched_row_count++] = row;
  if (workspace->optimization && workspace->optimization->reachable_stamps.size)
    workspace->optimization->reachable_stamps.data[row] = 0;
  return Status::kOk;
}

bool PreparedRegistryPrefixMatches(
    const RerootableTopologyView& topology,
    const void* immutable_snapshot_identity,
    const RerootableTopologyWorkspace& workspace) {
  if (immutable_snapshot_identity == nullptr || workspace.state == nullptr)
    return false;
  const auto& prepared = workspace.state->prepared_registry_prefix;
  return prepared.snapshot_identity == immutable_snapshot_identity &&
         prepared.source_specs == topology.registry_specs.data &&
         prepared.source_masks == topology.registry_masks.data &&
         prepared.source_parents == topology.registry_parents.data &&
         prepared.source_depths == topology.registry_depths.data &&
         prepared.destination_specs == workspace.registry_specs.data &&
         prepared.destination_masks == workspace.registry_masks.data &&
         prepared.destination_parents == workspace.registry_parents.data &&
         prepared.destination_depths == workspace.registry_depths.data &&
         prepared.initial_count == topology.registry_specs.size &&
         prepared.initial_count == topology.registry_masks.size &&
         prepared.initial_count == topology.registry_parents.size &&
         prepared.initial_count == topology.registry_depths.size &&
         prepared.capacity == workspace.registry_specs.size;
}

}  // namespace

Status AdvanceWorkspaceEpoch(MutableSpan<std::uint32_t> stamps,
                             std::uint32_t* epoch,
                             std::uint32_t* value) {
  if (epoch == nullptr || value == nullptr || !ValidSpan(stamps))
    return Status::kInvalidInput;
  ++*epoch;
  if (*epoch == 0) {
    std::fill_n(stamps.data, stamps.size, 0);
    *epoch = 1;
  }
  *value = *epoch;
  return Status::kOk;
}

Status ValidateRerootableTopology(const RerootableTopologyView& topology) {
  const bool spans_valid =
      ValidSpan(topology.row_offsets) &&
      ValidSpan(topology.transition_targets) &&
      ValidSpan(topology.transition_effects) &&
      ValidSpan(topology.productivity_modes) &&
      ValidSpan(topology.productivity_effects) &&
      ValidSpan(topology.spec_field_counts) &&
      ValidSpan(topology.spec_required_masks) &&
      ValidSpan(topology.registry_specs) &&
      ValidSpan(topology.registry_masks) &&
      ValidSpan(topology.registry_parents) &&
      ValidSpan(topology.registry_depths) &&
      ValidSpan(topology.effect_step_offsets) &&
      ValidSpan(topology.step_program_offsets) &&
      ValidSpan(topology.step_commits) &&
      ValidSpan(topology.program_op_offsets) &&
      ValidSpan(topology.op_kinds) && ValidSpan(topology.op_specs) &&
      ValidSpan(topology.op_fields) && ValidSpan(topology.union_row_offsets) &&
      ValidSpan(topology.union_pair_ids) && ValidSpan(topology.union_effect_counts) && ValidSpan(topology.union_pairs) &&
      ValidSpan(topology.union_chunk_offsets) && ValidSpan(topology.union_row_chunks);
  if (!spans_valid || topology.row_offsets.size < 2 ||
      topology.registry_specs.size == 0 ||
      topology.effect_step_offsets.size == 0 ||
      topology.program_op_offsets.size == 0) {
    return Status::kInvalidInput;
  }
  const std::size_t row_count = topology.row_offsets.size - 1;
  const std::size_t transition_count = topology.transition_targets.size;
  const std::size_t registry_count = topology.registry_specs.size;
  const std::size_t spec_count = topology.spec_field_counts.size;
  const std::size_t step_count = topology.step_commits.size;
  const std::size_t program_count = topology.program_op_offsets.size - 1;
  const std::size_t op_count = topology.op_kinds.size;
  const std::size_t effect_count = topology.effect_step_offsets.size - 1;
  if (topology.union_row_offsets.size) {
    if (topology.union_row_offsets.size != row_count + 1 || topology.union_effect_counts.size != row_count ||
        topology.union_row_offsets.data[0] != 0 || topology.union_row_offsets.data[row_count] !=
          (topology.union_chunk_offsets.size ? topology.union_row_chunks.size : topology.union_pair_ids.size))
      return Status::kInvalidInput;
    for (std::size_t row = 0; row < row_count; ++row)
      if (topology.union_row_offsets.data[row] > topology.union_row_offsets.data[row + 1]) return Status::kInvalidInput;
    if (topology.union_chunk_offsets.size) {
      if (topology.union_chunk_offsets.size < 2 || topology.union_chunk_offsets.data[0] != 0 ||
          topology.union_chunk_offsets.data[topology.union_chunk_offsets.size - 1] != topology.union_pair_ids.size)
        return Status::kInvalidInput;
      for (std::size_t k = 0; k + 1 < topology.union_chunk_offsets.size; ++k) {
        const auto a = topology.union_chunk_offsets.data[k], b = topology.union_chunk_offsets.data[k + 1];
        if (b <= a || b - a > 16) return Status::kInvalidInput;
      }
      for (std::size_t k = 0; k < topology.union_row_chunks.size; ++k)
        if (topology.union_row_chunks.data[k] >= topology.union_chunk_offsets.size - 1) return Status::kInvalidInput;
    }
    for (std::size_t k = 0; k < topology.union_pair_ids.size; ++k)
      if (topology.union_pair_ids.data[k] >= topology.union_pairs.size) return Status::kInvalidInput;
    for (std::size_t k = 0; k < topology.union_pairs.size; ++k)
      if (static_cast<std::uint32_t>(topology.union_pairs.data[k]) >= row_count ||
          (topology.union_pairs.data[k] >> 32) > effect_count) return Status::kInvalidInput;
  }
  if (row_count > std::numeric_limits<std::uint32_t>::max() ||
      transition_count > std::numeric_limits<std::uint32_t>::max() ||
      registry_count > std::numeric_limits<std::uint32_t>::max() ||
      step_count > std::numeric_limits<std::uint32_t>::max() ||
      program_count > std::numeric_limits<std::uint32_t>::max() ||
      op_count > std::numeric_limits<std::uint32_t>::max() ||
      effect_count >
          static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
    return Status::kOverflow;
  }
  if (transition_count != topology.transition_effects.size ||
      row_count != topology.productivity_modes.size ||
      row_count != topology.productivity_effects.size ||
      spec_count != topology.spec_required_masks.size ||
      registry_count != topology.registry_masks.size ||
      registry_count != topology.registry_parents.size ||
      registry_count != topology.registry_depths.size ||
      topology.step_program_offsets.size != step_count + 1 ||
      op_count != topology.op_specs.size || op_count != topology.op_fields.size ||
      !OrderedOffsets(topology.row_offsets, transition_count) ||
      !OrderedOffsets(topology.effect_step_offsets, step_count) ||
      !OrderedOffsets(topology.step_program_offsets, program_count) ||
      !OrderedOffsets(topology.program_op_offsets, op_count)) {
    return Status::kInvalidInput;
  }
  for (std::size_t spec = 0; spec < spec_count; ++spec) {
    if (topology.spec_field_counts.data[spec] > 30 ||
        (topology.spec_required_masks.data[spec] >>
         topology.spec_field_counts.data[spec]) != 0) {
      return Status::kInvalidInput;
    }
  }
  for (std::size_t op = 0; op < op_count; ++op) {
    const std::uint8_t kind = topology.op_kinds.data[op];
    const std::uint32_t spec = topology.op_specs.data[op];
    if (kind > 3 || spec >= spec_count ||
        ((kind == 1 || kind == 2) &&
         (topology.op_fields.data[op] < 0 ||
          static_cast<std::uint32_t>(topology.op_fields.data[op]) >=
              topology.spec_field_counts.data[spec]))) {
      return Status::kInvalidInput;
    }
  }
  for (std::size_t step = 0; step < step_count; ++step) {
    const std::uint32_t count =
        topology.step_program_offsets.data[step + 1] -
        topology.step_program_offsets.data[step];
    if (count == 0 ||
        (topology.step_commits.data[step] != 0 && count != 1)) {
      return Status::kInvalidInput;
    }
  }
  for (std::size_t edge = 0; edge < transition_count; ++edge) {
    if (topology.transition_targets.data[edge] >= row_count ||
        topology.transition_effects.data[edge] < -1 ||
        topology.transition_effects.data[edge] >=
            static_cast<std::int32_t>(effect_count)) {
      return Status::kInvalidInput;
    }
  }
  for (std::size_t row = 0; row < row_count; ++row) {
    const std::uint8_t mode = topology.productivity_modes.data[row];
    const std::int32_t effect = topology.productivity_effects.data[row];
    if (mode > 3 ||
        (mode == 3 &&
         (effect < 0 || effect >= static_cast<std::int32_t>(effect_count))) ||
        (mode != 3 && effect != -1)) {
      return Status::kInvalidInput;
    }
  }
  for (std::size_t environment = 1; environment < registry_count;
       ++environment) {
    const std::uint32_t spec = topology.registry_specs.data[environment];
    const std::uint32_t parent = topology.registry_parents.data[environment];
    if (spec >= spec_count || parent >= environment ||
        topology.registry_masks.data[environment] >=
            (std::uint32_t{1} << topology.spec_field_counts.data[spec]) ||
        topology.registry_depths.data[environment] !=
            topology.registry_depths.data[parent] + 1) {
      return Status::kInvalidInput;
    }
  }
  return Status::kOk;
}

Status EvaluateRerootableTopologyRegistryPrefixAdmission(
    const RerootableTopologyView& topology,
    std::size_t resident_cap_bytes,
    std::size_t* resident_bytes,
    bool* admitted) {
  if (resident_bytes == nullptr || admitted == nullptr) {
    return Status::kInvalidInput;
  }
  *resident_bytes = 0;
  *admitted = false;
  const std::size_t initial_count = topology.registry_specs.size;
  if (initial_count == 0 || !ValidSpan(topology.registry_specs) ||
      !ValidSpan(topology.registry_masks) ||
      !ValidSpan(topology.registry_parents) ||
      !ValidSpan(topology.registry_depths) ||
      topology.registry_masks.size != initial_count ||
      topology.registry_parents.size != initial_count ||
      topology.registry_depths.size != initial_count) {
    return Status::kInvalidInput;
  }
  constexpr std::size_t kColumnCount = 4;
  constexpr std::size_t kElementBytes = sizeof(std::uint32_t);
  if (initial_count >
      std::numeric_limits<std::size_t>::max() / kElementBytes) {
    return Status::kOverflow;
  }
  const std::size_t column_bytes = initial_count * kElementBytes;
  if (column_bytes >
      std::numeric_limits<std::size_t>::max() / kColumnCount) {
    return Status::kOverflow;
  }
  *resident_bytes = column_bytes * kColumnCount;
  *admitted = *resident_bytes <= resident_cap_bytes;
  return Status::kOk;
}

Status MaterializeRerootableTopology(
    const RerootableTopologyView& topology,
    const RerootableTopologyInput& input,
    RerootableTopologyWorkspace* workspace,
    RerootableTopologyOutput* output) {
  const Status topology_status = ValidateRerootableTopology(topology);
  if (topology_status != Status::kOk) return topology_status;
  return MaterializeRerootableTopologyTrusted(topology, input, workspace,
                                               output);
}

Status PrepareRerootableTopologyRegistryPrefixTrusted(
    const RerootableTopologyView& topology,
    const void* immutable_snapshot_identity,
    MutableSpan<std::uint32_t> registry_specs,
    MutableSpan<std::uint32_t> registry_masks,
    MutableSpan<std::uint32_t> registry_parents,
    MutableSpan<std::uint32_t> registry_depths,
    RerootableTopologyState* state) {
  if (state == nullptr) return Status::kInvalidInput;
  state->prepared_registry_prefix = {};
  state->prepared_registry_hash_epoch = 0;
  state->prepared_registry_hash_count = 0;
  state->dynamic_registry_hash_bucket_count = 0;
  const std::size_t initial_count = topology.registry_specs.size;
  const std::size_t capacity = registry_specs.size;
  if (immutable_snapshot_identity == nullptr || initial_count == 0 ||
      !ValidSpan(topology.registry_specs) ||
      !ValidSpan(topology.registry_masks) ||
      !ValidSpan(topology.registry_parents) ||
      !ValidSpan(topology.registry_depths) || !ValidSpan(registry_specs) ||
      !ValidSpan(registry_masks) || !ValidSpan(registry_parents) ||
      !ValidSpan(registry_depths) ||
      topology.registry_masks.size != initial_count ||
      topology.registry_parents.size != initial_count ||
      topology.registry_depths.size != initial_count) {
    return Status::kInvalidInput;
  }
  if (capacity < initial_count ||
      capacity > std::numeric_limits<std::uint32_t>::max() ||
      registry_masks.size != capacity ||
      registry_parents.size != capacity || registry_depths.size != capacity) {
    return Status::kInsufficientOutput;
  }
  std::copy_n(topology.registry_specs.data, initial_count,
              registry_specs.data);
  std::copy_n(topology.registry_masks.data, initial_count,
              registry_masks.data);
  std::copy_n(topology.registry_parents.data, initial_count,
              registry_parents.data);
  std::copy_n(topology.registry_depths.data, initial_count,
              registry_depths.data);
  state->prepared_registry_prefix = {
      immutable_snapshot_identity,
      topology.registry_specs.data,
      topology.registry_masks.data,
      topology.registry_parents.data,
      topology.registry_depths.data,
      registry_specs.data,
      registry_masks.data,
      registry_parents.data,
      registry_depths.data,
      initial_count,
      capacity,
  };
  return Status::kOk;
}

namespace {

Status MaterializeRerootableTopologyTrustedImpl(
    const RerootableTopologyView& topology,
    const void* immutable_snapshot_identity,
    bool use_prepared_registry_prefix,
    const RerootableTopologyInput& input,
    RerootableTopologyWorkspace* workspace,
    RerootableTopologyOutput* output) {
  const auto initialization_start = std::chrono::steady_clock::now();
  planner_diagnostics::PhaseClock clock(workspace ? workspace->diagnostics : nullptr,
                                        planner_diagnostics::kTopologyInitialize);
  if (workspace == nullptr || output == nullptr || input.horizon == 0 ||
      input.start_row >= topology.row_offsets.size - 1 ||
      input.start_environment >= topology.registry_specs.size ||
      !WorkspaceSpansValid(*workspace) || !OutputSpansValid(*output)) {
    return Status::kInvalidInput;
  }
  const std::size_t row_count = topology.row_offsets.size - 1;
  const std::size_t transition_count = topology.transition_targets.size;
  const std::size_t initial_registry_count = topology.registry_specs.size;
  const std::size_t environment_capacity = workspace->registry_specs.size;
  if (environment_capacity < initial_registry_count ||
      environment_capacity > std::numeric_limits<std::uint32_t>::max() ||
      workspace->registry_masks.size != environment_capacity ||
      workspace->registry_parents.size != environment_capacity ||
      workspace->registry_depths.size != environment_capacity ||
      environment_capacity > std::numeric_limits<std::size_t>::max() - 63) {
    return Status::kInsufficientOutput;
  }
  const std::size_t word_capacity = (environment_capacity + 63) / 64;
  if (row_count > std::numeric_limits<std::size_t>::max() / word_capacity) {
    return Status::kOverflow;
  }
  const std::size_t matrix_words = row_count * word_capacity;
  auto* optimization = workspace->optimization;
  const bool indexed_union = optimization && topology.union_row_offsets.size == row_count + 1 &&
      topology.union_effect_counts.size == row_count && topology.union_pairs.size != 0;
  const bool chunk_union = indexed_union && topology.union_chunk_offsets.size != 0;
  if (indexed_union && (!ValidSpan(topology.union_row_offsets) || !ValidSpan(topology.union_pair_ids) ||
      !ValidSpan(topology.union_pairs) || !ValidSpan(topology.union_effect_counts) ||
      !ValidSpan(optimization->union_pair_stamps) || optimization->union_pair_stamps.size < topology.union_pairs.size ||
      (chunk_union && (!ValidSpan(topology.union_chunk_offsets) || !ValidSpan(topology.union_row_chunks) ||
       !ValidSpan(optimization->union_chunk_stamps) || optimization->union_chunk_stamps.size < topology.union_chunk_offsets.size - 1))))
    return Status::kInsufficientOutput;
  if (optimization &&
      (!ValidSpan(optimization->effects) || !ValidSpan(optimization->programs) ||
       !ValidSpan(optimization->effect_row) ||
       !ValidSpan(optimization->row_hashes) || !ValidSpan(optimization->row_counts) ||
       !ValidSpan(optimization->row_widths) || !ValidSpan(optimization->following_stamps) ||
       optimization->effect_row.size < word_capacity ||
       optimization->row_hashes.size < row_count ||
       optimization->row_counts.size < row_count ||
       optimization->row_widths.size < row_count ||
       optimization->following_stamps.size < row_count ||
       (optimization->following_widths.size && (!ValidSpan(optimization->following_widths) || optimization->following_widths.size < row_count)) ||
       (optimization->reachable_stamps.size && (!ValidSpan(optimization->reachable_stamps) || optimization->reachable_stamps.size < row_count)) ||
       !ValidSpan(optimization->union_sources) || !ValidSpan(optimization->union_plain) || !ValidSpan(optimization->union_choices)))
    return Status::kInsufficientOutput;
  if (optimization && ++optimization->memo_epoch == 0) {
    for (std::size_t i = 0; i < optimization->effects.size; ++i)
      optimization->effects.data[i].epoch = 0;
    for (std::size_t i = 0; i < optimization->programs.size; ++i)
      optimization->programs.data[i].epoch = 0;
    optimization->memo_epoch = 1;
  }
  if (optimization) {
    optimization->union_source_count = 0; // never inherit a previous sample's union
    if (optimization->effect_dirty_width > word_capacity) return Status::kInvalidInput;
    if (!optimization->effect_row_initialized) {
      std::fill_n(optimization->effect_row.data, word_capacity, 0);
      optimization->effect_row_initialized = true;
    }
  }
  const bool workspace_sized =
      workspace->reachable_words.size >= matrix_words &&
      workspace->frontier_words.size >= matrix_words &&
      workspace->following_words.size >= matrix_words &&
      workspace->frontier_order.size >= row_count &&
      workspace->following_order.size >= row_count &&
      workspace->next_order.size >= row_count &&
      workspace->group_representatives.size >= row_count &&
      workspace->group_heads.size >= row_count &&
      workspace->group_tails.size >= row_count &&
      workspace->next_group_source.size >= row_count &&
      workspace->target_stamps.size >= row_count &&
      workspace->plain_targets.size >= row_count &&
      workspace->choice_targets.size >= transition_count &&
      workspace->touched_rows.size >= row_count &&
      workspace->touched_row_stamps.size >= row_count &&
      row_count <= std::numeric_limits<std::size_t>::max() / 2 &&
      workspace->group_hash_groups.size >= row_count * 2 &&
      (workspace->group_hash_groups.size &
       (workspace->group_hash_groups.size - 1)) == 0 &&
      workspace->group_hash_stamps.size ==
          workspace->group_hash_groups.size &&
      environment_capacity <=
          std::numeric_limits<std::size_t>::max() / 2 &&
      workspace->registry_hash_indices.size >= environment_capacity * 2 &&
      (workspace->registry_hash_indices.size &
       (workspace->registry_hash_indices.size - 1)) == 0 &&
      workspace->registry_hash_stamps.size ==
          workspace->registry_hash_indices.size &&
      (!use_prepared_registry_prefix ||
       workspace->dynamic_registry_hash_buckets.size >=
           environment_capacity);
  const bool output_sized =
      output->active_rows.size >= row_count &&
      output->reachable_words.size >= matrix_words &&
      output->productive_words.size >= matrix_words &&
      output->frontier_cells_by_position.size >=
          static_cast<std::size_t>(input.horizon) + 1;
  if (!workspace_sized || !output_sized) return Status::kInsufficientOutput;

  if (use_prepared_registry_prefix) {
    if (!PreparedRegistryPrefixMatches(topology,
                                       immutable_snapshot_identity,
                                       *workspace)) {
      return Status::kInvalidInput;
    }
  } else {
    workspace->state->prepared_registry_prefix = {};
    workspace->state->prepared_registry_hash_epoch = 0;
    workspace->state->prepared_registry_hash_count = 0;
    workspace->state->dynamic_registry_hash_bucket_count = 0;
    if (topology.registry_specs.data != workspace->registry_specs.data)
      std::copy_n(topology.registry_specs.data, initial_registry_count,
                workspace->registry_specs.data);
    if (topology.registry_masks.data != workspace->registry_masks.data)
      std::copy_n(topology.registry_masks.data, initial_registry_count,
                workspace->registry_masks.data);
    if (topology.registry_parents.data != workspace->registry_parents.data)
      std::copy_n(topology.registry_parents.data, initial_registry_count,
                workspace->registry_parents.data);
    if (topology.registry_depths.data != workspace->registry_depths.data)
      std::copy_n(topology.registry_depths.data, initial_registry_count,
                workspace->registry_depths.data);
  }
  RuntimeRegistry registry{workspace->registry_specs, workspace->registry_masks,
                           workspace->registry_parents,
                           workspace->registry_depths,
                           initial_registry_count};
  const std::size_t initial_live_word_count =
      RegistryWordCount(initial_registry_count);
  std::uint32_t row_epoch = 0;
  const Status prepared = PrepareRowMatrices(
      workspace, row_count, word_capacity, matrix_words,
      initial_live_word_count, &row_epoch);
  if (prepared != Status::kOk) return prepared;
  std::uint32_t registry_hash_epoch = 0;
  const bool reuse_prepared_registry_hash =
      use_prepared_registry_prefix &&
      workspace->state->prepared_registry_hash_epoch != 0 &&
      workspace->state->prepared_registry_hash_epoch ==
          workspace->state->registry_hash_epoch &&
      workspace->state->prepared_registry_hash_count ==
          initial_registry_count;
  if (reuse_prepared_registry_hash) {
    if (workspace->state->dynamic_registry_hash_bucket_count >
        workspace->dynamic_registry_hash_buckets.size) {
      return Status::kInvalidInput;
    }
    registry_hash_epoch = workspace->state->prepared_registry_hash_epoch;
    for (std::size_t index = 0;
         index < workspace->state->dynamic_registry_hash_bucket_count;
         ++index) {
      const std::uint32_t bucket =
          workspace->dynamic_registry_hash_buckets.data[index];
      if (bucket >= workspace->registry_hash_stamps.size ||
          workspace->registry_hash_stamps.data[bucket] !=
              registry_hash_epoch) {
        return Status::kInvalidInput;
      }
      workspace->registry_hash_stamps.data[bucket] = 0;
    }
    workspace->state->dynamic_registry_hash_bucket_count = 0;
  } else {
    const Status registry_epoch_status = AdvanceWorkspaceEpoch(
        workspace->registry_hash_stamps,
        &workspace->state->registry_hash_epoch, &registry_hash_epoch);
    if (registry_epoch_status != Status::kOk) return registry_epoch_status;
  }
  registry.hash_indices = workspace->registry_hash_indices;
  registry.hash_stamps = workspace->registry_hash_stamps;
  registry.hash_epoch = registry_hash_epoch;
  if (use_prepared_registry_prefix) {
    registry.immutable_hash_prefix_count = initial_registry_count;
    registry.dynamic_hash_buckets =
        workspace->dynamic_registry_hash_buckets;
    registry.dynamic_hash_bucket_count =
        &workspace->state->dynamic_registry_hash_bucket_count;
  }
  // Index zero is the distinguished root and was intentionally excluded by
  // the legacy linear lookup. Preserve that exact identity rule.
  if (!reuse_prepared_registry_hash) {
    for (std::size_t index = 1; index < registry.count; ++index) {
      const Status inserted =
          InsertRegistryHash(&registry, static_cast<std::uint32_t>(index));
      if (inserted != Status::kOk) return inserted;
    }
    if (use_prepared_registry_prefix) {
      workspace->state->prepared_registry_hash_epoch = registry_hash_epoch;
      workspace->state->prepared_registry_hash_count = initial_registry_count;
    }
  }
  const Status tracked_start =
      TrackRow(workspace, input.start_row, row_count, row_epoch);
  if (tracked_start != Status::kOk) return tracked_start;
  registry.optimization = optimization;
  registry.diagnostics = workspace->diagnostics;
  registry.cancel = workspace->cancel;
  SetRowBit(workspace->reachable_words.data, input.start_row, word_capacity,
            input.start_environment);
  SetRowBit(workspace->frontier_words.data, input.start_row, word_capacity,
            input.start_environment);
  if (optimization) {
    optimization->row_hashes.data[input.start_row] = HashRow(
        workspace->frontier_words.data, input.start_row, word_capacity,
        input.start_environment / 64 + 1);
    optimization->row_counts.data[input.start_row] = 1;
    optimization->row_widths.data[input.start_row] = input.start_environment / 64 + 1;
    if (optimization->reachable_stamps.size) optimization->reachable_stamps.data[input.start_row] = 1;
  }

  std::uint32_t* current_order = workspace->frontier_order.data;
  std::uint32_t* next_order = workspace->next_order.data;
  std::size_t current_count = 1;
  current_order[0] = input.start_row;
  output->frontier_cells_by_position.data[0] = 1;
  output->frontier_count = 1;
  output->active_count = 0;
  output->registry_count = 0;
  output->word_stride = 0;
  output->positions_visited = 0;
  output->fixed_point_position = -1;
  output->state_visits = 0;
  output->edge_visits = 0;
  output->choice_applications = 0;
  output->traversal_nanoseconds = 0;
  output->productivity_nanoseconds = 0;

  bool union_enabled = optimization && optimization->union_sources.size != 0;
  bool union_reused = false;
  std::size_t union_misses = 0;
  const auto traversal_start = std::chrono::steady_clock::now();
  clock.Next(planner_diagnostics::kTopologyTraverse);
  output->initialization_nanoseconds = std::chrono::duration_cast<std::chrono::nanoseconds>(
      traversal_start - initialization_start).count();
  for (std::uint32_t position = 0; position < input.horizon; ++position) {
    if (planner_diagnostics::Canceled(workspace->cancel)) return Status::kCanceled;
    if (optimization && ++optimization->following_epoch == 0) {
      std::fill_n(optimization->following_stamps.data, row_count, 0);
      optimization->following_epoch = 1;
    }
    if (current_count == 0) {
      output->fixed_point_position = position;
      break;
    }
    ++output->positions_visited;
    if (!AddChecked(static_cast<std::uint64_t>(current_count),
                    &output->state_visits)) {
      return Status::kOverflow;
    }
    // Environments interned while processing this position can only enter the
    // following frontier.  Current rows therefore never require words beyond
    // this immutable per-position prefix.
    const std::size_t source_word_count = RegistryWordCount(registry.count);
    if (source_word_count > word_capacity) return Status::kInvalidInput;
    std::uint32_t group_hash_epoch = 0;
    const Status group_epoch_status = AdvanceWorkspaceEpoch(
        workspace->group_hash_stamps, &workspace->state->group_hash_epoch,
        &group_hash_epoch);
    if (group_epoch_status != Status::kOk) return group_epoch_status;
    const std::size_t group_hash_capacity =
        workspace->group_hash_groups.size;
    const std::size_t group_hash_mask = group_hash_capacity - 1;
    std::size_t group_count = 0;
    planner_diagnostics::PhaseClock group_clock(workspace->diagnostics, planner_diagnostics::kTopologyGroup);
    for (std::size_t index = 0; index < current_count; ++index) {
      const std::uint32_t source_row = current_order[index];
      workspace->next_group_source.data[source_row] = kNoRow;
      std::size_t bucket = static_cast<std::size_t>(optimization
          ? optimization->row_hashes.data[source_row] : HashRow(
                               workspace->frontier_words.data, source_row,
                               word_capacity, source_word_count)) &
                           group_hash_mask;
      bool placed = false;
      for (std::size_t probe = 0; probe < group_hash_capacity; ++probe) {
        if (workspace->group_hash_stamps.data[bucket] != group_hash_epoch) {
          if (group_count >= workspace->group_representatives.size)
            return Status::kInsufficientOutput;
          workspace->group_hash_stamps.data[bucket] = group_hash_epoch;
          workspace->group_hash_groups.data[bucket] =
              static_cast<std::uint32_t>(group_count);
          workspace->group_representatives.data[group_count] = source_row;
          workspace->group_heads.data[group_count] = source_row;
          workspace->group_tails.data[group_count] = source_row;
          ++group_count;
          placed = true;
          break;
        }
        const std::uint32_t group =
            workspace->group_hash_groups.data[bucket];
        if (group >= group_count) return Status::kInvalidInput;
        const auto representative = workspace->group_representatives.data[group];
        const bool metadata_equal = !optimization ||
            (optimization->row_hashes.data[representative] == optimization->row_hashes.data[source_row] &&
             optimization->row_widths.data[representative] == optimization->row_widths.data[source_row]);
        if (metadata_equal && RowsEqual(workspace->frontier_words.data,
                      workspace->group_representatives.data[group],
                      source_row, word_capacity, optimization
                          ? optimization->row_widths.data[source_row] : source_word_count)) {
          workspace->next_group_source.data[
              workspace->group_tails.data[group]] = source_row;
          workspace->group_tails.data[group] = source_row;
          placed = true;
          break;
        }
        bucket = (bucket + 1) & group_hash_mask;
      }
      if (!placed) return Status::kInsufficientOutput;
    }

    group_clock.Stop();
    planner_diagnostics::Count(workspace->diagnostics, planner_diagnostics::kTopologyGroups, group_count);
    std::size_t following_count = 0;
    for (std::size_t group = 0; group < group_count; ++group) {
      clock.Next(planner_diagnostics::kTopologyUnion);
      planner_diagnostics::PhaseClock detail(workspace->diagnostics, planner_diagnostics::kUnionLookup);
      if (planner_diagnostics::Canceled(workspace->cancel)) return Status::kCanceled;
      std::uint32_t target_stamp = 0;
      const Status target_epoch_status = AdvanceWorkspaceEpoch(
          workspace->target_stamps, &workspace->state->target_epoch,
          &target_stamp);
      if (target_epoch_status != Status::kOk) return target_epoch_status;
      std::size_t plain_count = 0;
      std::size_t choice_count = 0;
      bool choice_sorted = true;
      const std::uint32_t representative =
          workspace->group_representatives.data[group];
      const std::size_t representative_width = optimization
          ? optimization->row_widths.data[representative] : source_word_count;
      std::uint64_t source_environment_count = 0;
      bool source_environment_count_ready = false;
      std::size_t source_rows = 0;
      bool union_hit = union_enabled && optimization->union_source_count != 0;
      if (union_hit) {
        for (auto row = workspace->group_heads.data[group]; row != kNoRow;
             row = workspace->next_group_source.data[row], ++source_rows) {
          if (source_rows >= optimization->union_source_count || optimization->union_sources.data[source_rows] != row) {
            union_hit = false; break;
          }
        }
        union_hit &= source_rows == optimization->union_source_count;
      }
      if (!union_hit) source_rows = 0; // count during the required collect pass
      const std::uint32_t* plain_data = workspace->plain_targets.data;
      const std::uint64_t* choice_data = workspace->choice_targets.data;
      const auto edge_visits_before = output->edge_visits;
      std::uint64_t effect_edges = 0;
      if (indexed_union && ++optimization->union_pair_epoch == 0) {
        std::fill_n(optimization->union_pair_stamps.data, optimization->union_pair_stamps.size, 0);
        if (chunk_union)
          std::fill_n(optimization->union_chunk_stamps.data, optimization->union_chunk_stamps.size, 0);
        optimization->union_pair_epoch = 1;
      }
      if (union_hit) {
        union_reused = true;
        plain_count = optimization->union_plain_count;
        choice_count = optimization->union_choice_count;
        // Borrow the immutable memo until this group's scatter completes.
        // No copy-out, sort or unique of an already canonical result.
        plain_data = optimization->union_plain.data;
        choice_data = optimization->union_choices.data;
        const auto cells = optimization->row_counts.data[representative];
        if ((cells && optimization->union_effect_edges > UINT64_MAX / cells) ||
            !AddChecked(optimization->union_edges, &output->edge_visits) ||
            !AddChecked(cells * optimization->union_effect_edges, &output->choice_applications)) return Status::kOverflow;
        planner_diagnostics::Count(workspace->diagnostics, planner_diagnostics::kFrontierUnionHits);
      }
      detail.Next(planner_diagnostics::kUnionCollect);
      for (std::uint32_t source_row = workspace->group_heads.data[group];
           !union_hit && source_row != kNoRow;
           source_row = workspace->next_group_source.data[source_row], ++source_rows) {
        if (indexed_union) {
          const auto edges = topology.row_offsets.data[source_row + 1] - topology.row_offsets.data[source_row];
          const auto effects = topology.union_effect_counts.data[source_row];
          if (!AddChecked(std::uint64_t{edges}, &output->edge_visits)) return Status::kOverflow;
          effect_edges += effects;
          if (effects) {
            if (!source_environment_count_ready) {
              source_environment_count = optimization->row_counts.data[representative];
              source_environment_count_ready = true;
            }
            if (source_environment_count && effects > UINT64_MAX / source_environment_count)
              return Status::kOverflow;
            if (!AddChecked(source_environment_count * effects, &output->choice_applications)) return Status::kOverflow;
          }
          // Each schema pair is visited once for the whole frontier group,
          // before sorting. Original edge counts and solver groups are kept.
          const auto take_pair = [&](std::uint32_t id) {
            const auto encoded = topology.union_pairs.data[id];
            const auto target = static_cast<std::uint32_t>(encoded);
            const auto effect = static_cast<std::uint32_t>(encoded >> 32);
            if (!effect) {
              if (workspace->target_stamps.data[target] != target_stamp) {
                workspace->target_stamps.data[target] = target_stamp;
                workspace->plain_targets.data[plain_count++] = target;
              }
            } else {
              const auto pair = encoded - (UINT64_C(1) << 32);
              if (choice_count && workspace->choice_targets.data[choice_count - 1] > pair) choice_sorted = false;
              workspace->choice_targets.data[choice_count++] = pair;
            }
          };
          std::uint64_t input_pairs = 0, chunk_hits = 0;
          const auto collect_pairs = [&](std::uint32_t begin, std::uint32_t end) {
            input_pairs += end - begin;
            for (auto k = begin; k < end; ++k) {
              const auto id = topology.union_pair_ids.data[k];
              if (optimization->union_pair_stamps.data[id] == optimization->union_pair_epoch) continue;
              optimization->union_pair_stamps.data[id] = optimization->union_pair_epoch;
              take_pair(id);
            }
          };
          const auto begin = topology.union_row_offsets.data[source_row], end = topology.union_row_offsets.data[source_row + 1];
          if (chunk_union) {
            for (auto k = begin; k < end; ++k) {
              const auto chunk = topology.union_row_chunks.data[k];
              if (optimization->union_chunk_stamps.data[chunk] == optimization->union_pair_epoch) { ++chunk_hits; continue; }
              optimization->union_chunk_stamps.data[chunk] = optimization->union_pair_epoch;
              collect_pairs(topology.union_chunk_offsets.data[chunk], topology.union_chunk_offsets.data[chunk + 1]);
            }
            planner_diagnostics::Count(workspace->diagnostics, planner_diagnostics::kUnionInputChunks, end - begin);
            planner_diagnostics::Count(workspace->diagnostics, planner_diagnostics::kUnionChunkHits, chunk_hits);
          } else {
            collect_pairs(begin, end);
          }
          planner_diagnostics::Count(workspace->diagnostics, planner_diagnostics::kUnionInputPairs, input_pairs);
          continue;
        }
        for (std::uint32_t edge = topology.row_offsets.data[source_row];
             edge < topology.row_offsets.data[source_row + 1]; ++edge) {
          if (!AddChecked(std::uint64_t{1}, &output->edge_visits))
            return Status::kOverflow;
          const std::uint32_t target = topology.transition_targets.data[edge];
          const std::int32_t effect = topology.transition_effects.data[edge];
          if (effect < 0) {
            if (workspace->target_stamps.data[target] != target_stamp) {
              workspace->target_stamps.data[target] = target_stamp;
              workspace->plain_targets.data[plain_count++] = target;
            }
          } else {
            ++effect_edges;
            if (!source_environment_count_ready) {
              source_environment_count = optimization
                  ? optimization->row_counts.data[representative] :
                  CountRow(workspace->frontier_words.data, representative,
                           word_capacity, source_word_count);
              source_environment_count_ready = true;
            }
            if (!AddChecked(source_environment_count,
                            &output->choice_applications)) {
              return Status::kOverflow;
            }
            const auto pair = (static_cast<std::uint64_t>(effect) << 32) | target;
            if (choice_count && workspace->choice_targets.data[choice_count - 1] > pair)
              choice_sorted = false;
            workspace->choice_targets.data[choice_count++] = pair;
          }
        }
      }
      clock.Next(planner_diagnostics::kTopologyApply);
      detail.Next(planner_diagnostics::kPlainApply);
      const auto* representative_words = workspace->frontier_words.data + RowOffset(representative, word_capacity);
      const auto plain_live_width = RegistryWordCount(registry.count);
      for (std::size_t index = 0; index < plain_count; ++index) {
        const std::uint32_t target = plain_data[index];
        const Status tracked =
            TrackRow(workspace, target, row_count, row_epoch);
        if (tracked != Status::kOk) return tracked;
        const bool was_empty = optimization
            ? optimization->following_stamps.data[target] != optimization->following_epoch :
            RowEmpty(workspace->following_words.data, target, word_capacity,
                     plain_live_width);
        const std::size_t target_offset = RowOffset(target, word_capacity);
        if (was_empty) std::copy_n(representative_words, representative_width,
                                   workspace->following_words.data + target_offset);
        else for (std::size_t word = 0; word < representative_width; ++word) {
          workspace->following_words.data[target_offset + word] |=
              representative_words[word];
        }
        if (optimization && optimization->following_widths.size)
          optimization->following_widths.data[target] = was_empty ? representative_width :
              std::max<std::size_t>(optimization->following_widths.data[target], representative_width);
        // Every current frontier row is non-empty, so OR-ing the
        // representative into an empty target always makes it non-empty.
        if (was_empty) {
          workspace->following_order.data[following_count++] = target;
          if (optimization)
            optimization->following_stamps.data[target] = optimization->following_epoch;
        }
      }
      clock.Next(planner_diagnostics::kTopologyUnion);
      detail.Next(planner_diagnostics::kUnionSort);
      if (!union_hit && choice_count > 1 && !choice_sorted) {
        planner_diagnostics::Count(workspace->diagnostics, planner_diagnostics::kPairSorts);
        if (workspace->parallel && workspace->parallel_sort_scratch.size >= choice_count)
          workspace->parallel->Sort(workspace->choice_targets.data, choice_count, workspace->parallel_sort_scratch.data);
        else std::sort(workspace->choice_targets.data,
                       workspace->choice_targets.data + choice_count);
      } else if (choice_count > 1) {
        planner_diagnostics::Count(workspace->diagnostics, planner_diagnostics::kPairSortSkipped);
      }
      std::size_t unique_count = union_hit ? choice_count : 0;
      for (std::size_t index = 0; !union_hit && index < choice_count; ++index) {
        if (unique_count == 0 ||
            workspace->choice_targets.data[index] !=
                workspace->choice_targets.data[unique_count - 1]) {
          workspace->choice_targets.data[unique_count++] =
              workspace->choice_targets.data[index];
        }
      }
      planner_diagnostics::Count(workspace->diagnostics, planner_diagnostics::kUnionUniqueChoices, unique_count);
      detail.Next(planner_diagnostics::kUnionMemo);
      if (union_enabled && !union_hit) {
        optimization->union_source_count = 0;
        if (source_rows <= optimization->union_sources.size && plain_count <= optimization->union_plain.size &&
            unique_count <= optimization->union_choices.size) {
          std::size_t i = 0;
          for (auto row = workspace->group_heads.data[group]; row != kNoRow; row = workspace->next_group_source.data[row])
            optimization->union_sources.data[i++] = row;
          std::copy_n(workspace->plain_targets.data, plain_count, optimization->union_plain.data);
          std::copy_n(workspace->choice_targets.data, unique_count, optimization->union_choices.data);
          planner_diagnostics::Count(workspace->diagnostics, planner_diagnostics::kUnionMemoBytes,
              source_rows * 4 + plain_count * 4 + unique_count * 8);
          optimization->union_source_count = source_rows;
          optimization->union_plain_count = plain_count;
          optimization->union_choice_count = unique_count;
          optimization->union_edges = output->edge_visits - edge_visits_before;
          optimization->union_effect_edges = effect_edges;
        }
        // Do not repeatedly scan/copy source lists if this ticket's groups
        // are all distinct. This changes only memoization, never traversal.
        if (!union_reused && ++union_misses == 128) union_enabled = false;
      }
      std::uint32_t previous_effect = UINT32_MAX;
      detail.Stop();
      clock.Next(planner_diagnostics::kTopologyApply);
      std::size_t effect_width = 0;
      bool effect_nonempty = false;
      for (std::size_t index = 0; index < unique_count; ++index) {
        const std::uint64_t packed = choice_data[index];
        const std::uint32_t effect = static_cast<std::uint32_t>(packed >> 32);
        const std::uint32_t target = static_cast<std::uint32_t>(packed);
        const Status tracked =
            TrackRow(workspace, target, row_count, row_epoch);
        if (tracked != Status::kOk) return tracked;
        const std::size_t before_word_count = RegistryWordCount(registry.count);
        const bool was_empty = optimization
            ? optimization->following_stamps.data[target] != optimization->following_epoch :
            RowEmpty(workspace->following_words.data, target, word_capacity,
                     before_word_count);
        planner_diagnostics::PhaseClock evaluate_clock(!optimization || effect != previous_effect
            ? workspace->diagnostics : nullptr, planner_diagnostics::kEffectEvaluate);
        if (optimization && effect != previous_effect) {
          std::fill_n(optimization->effect_row.data, optimization->effect_dirty_width, 0);
          optimization->effect_dirty_width = 0;
        }
        const Status status = optimization && effect == previous_effect
            ? Status::kOk : ApplyEffectRow(
            &registry, topology, workspace->frontier_words.data, word_capacity,
            representative_width,
            &workspace->state->matrix_live_word_count, representative,
            optimization ? 0 : target, effect,
            optimization ? optimization->effect_row.data : workspace->following_words.data,
            optimization ? &optimization->effect_dirty_width : nullptr,
            workspace->state_batch, workspace->parallel);
        if (status != Status::kOk) return status;
        evaluate_clock.Stop();
        if (!optimization || effect != previous_effect)
          planner_diagnostics::Count(workspace->diagnostics, planner_diagnostics::kEffectRows);
        const std::size_t after_word_count = RegistryWordCount(registry.count);
        if (after_word_count > word_capacity) return Status::kInvalidInput;
        if (optimization) {
          if (effect != previous_effect) {
            effect_width = optimization->effect_dirty_width;
            effect_nonempty = effect_width != 0;
          } else {
            planner_diagnostics::Count(workspace->diagnostics, planner_diagnostics::kEffectRowReuse);
          }
          auto* target_words = workspace->following_words.data + RowOffset(target, word_capacity);
          for (std::size_t word = 0; word < effect_width; ++word)
            target_words[word] |= optimization->effect_row.data[word];
          if (optimization->following_widths.size)
            optimization->following_widths.data[target] = was_empty ? effect_width :
                std::max<std::size_t>(optimization->following_widths.data[target], effect_width);
          previous_effect = effect;
        }
        if (was_empty && (optimization ? effect_nonempty :
            !RowEmpty(workspace->following_words.data, target, word_capacity, after_word_count))) {
          workspace->following_order.data[following_count++] = target;
          if (optimization)
            optimization->following_stamps.data[target] = optimization->following_epoch;
        }
      }
    }

    std::size_t next_count = 0;
    clock.Next(planner_diagnostics::kTopologyTraverse);
    planner_diagnostics::PhaseClock advance_clock(workspace->diagnostics, planner_diagnostics::kTopologyAdvance);
    std::uint64_t next_cells = 0;
    const std::size_t following_word_count = RegistryWordCount(registry.count);
    if (following_word_count > word_capacity) return Status::kInvalidInput;
    const auto advance_row = [&](std::uint32_t target) {
      const std::size_t offset = RowOffset(target, word_capacity);
      std::uint64_t novel_count = 0;
      std::size_t live_width = 0;
      std::uint64_t novel_hash = UINT64_C(0xcbf29ce484222325);
      std::uint64_t live_hash = novel_hash;
      const std::size_t target_width = optimization && optimization->following_widths.size
          ? optimization->following_widths.data[target] : following_word_count;
      for (std::size_t word = 0; word < target_width; ++word) {
        const std::uint64_t novel =
            workspace->following_words.data[offset + word] &
            ~workspace->reachable_words.data[offset + word];
        workspace->following_words.data[offset + word] = 0;
        workspace->frontier_words.data[offset + word] = novel;
        workspace->reachable_words.data[offset + word] |= novel;
        novel_count += CountBits(novel);
        if (optimization) novel_hash = HashRowWord(novel_hash, novel);
        if (novel != 0) {
          live_width = word + 1;
          live_hash = novel_hash;
        }
      }
      if (optimization) {
        optimization->row_widths.data[target] = live_width;
        optimization->row_counts.data[target] = novel_count;
        optimization->row_hashes.data[target] = FinishRowHash(live_hash);
      }
      return novel_count;
    };
    // Rows in following_order are unique. Finish disjoint bit/count/hash
    // updates in parallel, then publish the next frontier in exactly the old
    // order. Registry creation and group representative order do not race.
    bool parallel_advance = false;
    if (workspace->parallel && optimization) {
      auto update_rows = [&](std::size_t begin, std::size_t end) {
        for (auto i = begin; i < end; ++i) advance_row(workspace->following_order.data[i]);
      };
      if (workspace->work_balanced) {
        if (following_count * following_word_count >= 32768)
          parallel_advance = workspace->parallel->TryWeighted(following_count, 32768,
              [&](std::size_t i) -> std::size_t {
                return optimization->following_widths.size
                    ? optimization->following_widths.data[workspace->following_order.data[i]]
                    : following_word_count;
              }, update_rows);
      } else if (following_count >= 4096 && following_count * following_word_count >= 8192) {
        workspace->parallel->For(following_count, 512, update_rows);
        parallel_advance = true;
      }
    }
    std::uint64_t advanced_words = 0;
    for (std::size_t index = 0; index < following_count; ++index) {
      const std::uint32_t target = workspace->following_order.data[index];
      const auto novel_count = parallel_advance ? optimization->row_counts.data[target] : advance_row(target);
      if (workspace->diagnostics) advanced_words += optimization && optimization->following_widths.size
          ? optimization->following_widths.data[target] : following_word_count;
      if (novel_count != 0) {
        if (optimization && optimization->reachable_stamps.size)
          optimization->reachable_stamps.data[target] = 1;
        if (!AddChecked(novel_count, &next_cells)) return Status::kOverflow;
        next_order[next_count++] = target;
      }
    }
    planner_diagnostics::Count(workspace->diagnostics, planner_diagnostics::kAdvanceWords, advanced_words);
    output->frontier_cells_by_position.data[output->frontier_count++] =
        next_cells;
    std::swap(current_order, next_order);
    current_count = next_count;
    if (current_count == 0) {
      output->fixed_point_position = static_cast<std::int64_t>(position) + 1;
      break;
    }
  }
  output->traversal_nanoseconds = static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now() - traversal_start)
          .count());

  output->registry_count = registry.count;
  output->word_stride =
      std::max<std::size_t>(1, RegistryWordCount(registry.count));
  // Productivity effects may intern speculative environments, but Intern is
  // append-only: it never mutates the published [0, registry_count) prefix.
  // Keep a private count while reusing the caller-owned registry tail instead
  // of copying all four registry columns into the scratch buffers.  The next
  // ticket restores the immutable registry prefix and resets its count.
  RuntimeRegistry productivity_registry = registry;

  const auto productivity_start = std::chrono::steady_clock::now();
  clock.Next(planner_diagnostics::kTopologySelect);
  for (std::size_t index = 0;
       index < workspace->state->touched_row_count; ++index) {
    const std::uint32_t row = workspace->touched_rows.data[index];
    if (optimization && optimization->reachable_stamps.size ? optimization->reachable_stamps.data[row] != 0 :
        !RowEmpty(workspace->reachable_words.data, row, word_capacity, output->word_stride))
      output->active_rows.data[output->active_count++] = row;
  }
  std::sort(output->active_rows.data,
            output->active_rows.data + output->active_count);
  const auto selected = std::chrono::steady_clock::now();
  output->selection_nanoseconds = std::chrono::duration_cast<std::chrono::nanoseconds>(
      selected - productivity_start).count();
  output->export_nanoseconds = 0;
  const bool parallel_export = workspace->parallel && (workspace->work_balanced
      ? output->active_count >= workspace->parallel->width() * 2 &&
        output->active_count * output->word_stride >= 32768
      : output->active_count >= 2048 && output->active_count * output->word_stride >= 16384);
  if (parallel_export) {
    clock.Next(planner_diagnostics::kTopologyExport);
    workspace->parallel->For(output->active_count, workspace->work_balanced
        ? std::max<std::size_t>(1, 8192 / output->word_stride) : 256, [&](std::size_t begin, std::size_t end) {
      for (auto r = begin; r < end; ++r) {
        const auto row = output->active_rows.data[r];
        const auto* source = workspace->reachable_words.data + RowOffset(row, word_capacity);
        auto* reachable = output->reachable_words.data + r * output->word_stride;
        auto* productive = output->productive_words.data + r * output->word_stride;
        std::copy_n(source, output->word_stride, reachable);
        if (topology.productivity_modes.data[row] == 2) std::copy_n(source, output->word_stride, productive);
        else {
          std::fill_n(productive, output->word_stride, 0);
          if (topology.productivity_modes.data[row] == 1) productive[0] = source[0] & 1;
        }
      }
    });
    clock.Next(planner_diagnostics::kTopologyProductive);
  }
  for (std::size_t output_row = 0; output_row < output->active_count;
       ++output_row) {
    if (planner_diagnostics::Canceled(workspace->cancel)) return Status::kCanceled;
    if (!parallel_export) clock.Next(planner_diagnostics::kTopologyExport);
    const std::uint32_t row = output->active_rows.data[output_row];
    const std::size_t source_offset = RowOffset(row, word_capacity);
    const std::size_t target_offset = output_row * output->word_stride;
    if (!parallel_export) std::copy_n(workspace->reachable_words.data + source_offset,
                output->word_stride,
                output->reachable_words.data + target_offset);
    const std::uint8_t mode = topology.productivity_modes.data[row];
    if (!parallel_export && mode == 2) {
      std::copy_n(workspace->reachable_words.data + source_offset,
                  output->word_stride,
                  output->productive_words.data + target_offset);
    } else if (!parallel_export) {
      std::fill_n(output->productive_words.data + target_offset,
                  output->word_stride, 0);
    }
    if (!parallel_export) clock.Next(planner_diagnostics::kTopologyProductive);
    if (mode == 1) {
      if (!parallel_export && (workspace->reachable_words.data[source_offset] & 1) != 0)
        output->productive_words.data[target_offset] |= 1;
    } else if (mode == 3) {
      const std::uint32_t effect = static_cast<std::uint32_t>(
          topology.productivity_effects.data[row]);
      if (workspace->state_batch && workspace->parallel) {
        const auto status = ApplyBatchedRow(&productivity_registry, topology,
            workspace->reachable_words.data + source_offset, output->word_stride,
            effect, workspace->state_batch, workspace->parallel,
            [&](std::uint32_t environment, std::uint32_t target) {
              if (target != environment) return Status::kInvalidInput;
              output->productive_words.data[target_offset + (environment >> 6)] |=
                  std::uint64_t{1} << (environment & 63);
              return Status::kOk;
            });
        if (status != Status::kOk) return status;
        continue;
      }
      for (std::size_t word_index = 0; word_index < output->word_stride;
           ++word_index) {
        std::uint64_t word =
            workspace->reachable_words.data[source_offset + word_index];
        while (word != 0) {
          const unsigned bit = LeastBit(word);
          const std::uint32_t environment = static_cast<std::uint32_t>(
              word_index * 64 + bit);
          bool valid = false;
          std::uint32_t target = 0;
          const Status status = ApplyEffect(&productivity_registry, topology,
                                            environment, effect, &valid,
                                            &target);
          if (status != Status::kOk) return status;
          if (valid) {
            if (target != environment) return Status::kInvalidInput;
            output->productive_words.data[target_offset + word_index] |=
                std::uint64_t{1} << bit;
          }
          word &= word - 1;
        }
      }
    }
  }
  output->productivity_nanoseconds = static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now() - productivity_start)
          .count());
  clock.Stop();
  if (workspace->diagnostics)
    output->export_nanoseconds = workspace->diagnostics->ns[planner_diagnostics::kTopologyExport];
  return Status::kOk;
}

}  // namespace

Status MaterializeRerootableTopologyTrusted(
    const RerootableTopologyView& topology,
    const RerootableTopologyInput& input,
    RerootableTopologyWorkspace* workspace,
    RerootableTopologyOutput* output) {
  return MaterializeRerootableTopologyTrustedImpl(
      topology, nullptr, false, input, workspace, output);
}

Status MaterializeRerootableTopologyPreparedPrefixTrusted(
    const RerootableTopologyView& topology,
    const void* immutable_snapshot_identity,
    const RerootableTopologyInput& input,
    RerootableTopologyWorkspace* workspace,
    RerootableTopologyOutput* output) {
  return MaterializeRerootableTopologyTrustedImpl(
      topology, immutable_snapshot_identity, true, input, workspace, output);
}

Status AppendChoiceEffectTrusted(
    const RerootableTopologyView& topology,
    MutableSpan<std::uint32_t> specs, MutableSpan<std::uint32_t> masks,
    MutableSpan<std::uint32_t> parents, MutableSpan<std::uint32_t> depths,
    std::size_t* count, std::uint32_t source, std::int32_t effect,
    bool* valid, std::uint32_t* target) {
  if (!count || !valid || !target || effect < -1 || !ValidSpan(specs) ||
      !ValidSpan(masks) || !ValidSpan(parents) || !ValidSpan(depths) ||
      specs.size != masks.size || specs.size != parents.size || specs.size != depths.size ||
      !*count || *count > specs.size || source >= *count ||
      (effect >= 0 && static_cast<std::size_t>(effect) + 1 >= topology.effect_step_offsets.size))
    return Status::kInvalidInput;
  if (effect == -1) { *valid = true; *target = source; return Status::kOk; }
  RuntimeRegistry registry{specs, masks, parents, depths, *count};
  const auto status = ApplyEffect(&registry, topology, source, effect, valid, target);
  if (status == Status::kOk) *count = registry.count;
  return status;
}

Status ReindexChoiceRegistryTrusted(const RerootableTopologyRegistryIndexView& view) {
  RuntimeRegistry r{view.registry_specs, view.registry_masks, view.registry_parents,
                    view.registry_depths, view.registry_count, view.hash_indices,
                    view.hash_stamps, view.hash_epoch};
  if (!RegistryHashEnabled(r) || !r.count || r.count > r.specs.size)
    return Status::kInvalidInput;
  std::fill_n(r.hash_stamps.data, r.hash_stamps.size, 0);
  for (std::size_t i = 1; i < r.count; ++i) {
    auto status = InsertRegistryHash(&r, static_cast<std::uint32_t>(i));
    if (status != Status::kOk) return status;
  }
  return Status::kOk;
}

Status InternChoiceEnvironmentIndexedTrusted(
    const RerootableTopologyRegistryIndexView& view, std::size_t* count,
    std::uint32_t spec, std::uint32_t mask, std::uint32_t parent,
    std::uint32_t* target) {
  if (!count || !target || *count != view.registry_count || parent >= *count)
    return Status::kInvalidInput;
  RuntimeRegistry r{view.registry_specs, view.registry_masks, view.registry_parents,
                    view.registry_depths, *count, view.hash_indices,
                    view.hash_stamps, view.hash_epoch};
  if (!RegistryHashEnabled(r)) return Status::kInvalidInput;
  auto status = Intern(&r, spec, mask, parent, target);
  *count = r.count;
  return status;
}

Status AppendChoiceEffectIndexedTrusted(
    const RerootableTopologyView& topology,
    const RerootableTopologyRegistryIndexView& view, std::size_t* count,
    FrontierOptimizationWorkspace* optimization, std::uint32_t source,
    std::int32_t effect, bool* valid, std::uint32_t* target) {
  if (!count || !valid || !target || effect < -1 || source >= *count ||
      *count != view.registry_count || *count > view.registry_specs.size ||
      (effect >= 0 && std::size_t(effect) + 1 >= topology.effect_step_offsets.size))
    return Status::kInvalidInput;
  if (effect < 0) { *valid = true; *target = source; return Status::kOk; }
  RuntimeRegistry r{view.registry_specs, view.registry_masks, view.registry_parents,
                    view.registry_depths, *count, view.hash_indices,
                    view.hash_stamps, view.hash_epoch};
  if (!RegistryHashEnabled(r)) return Status::kInvalidInput;
  r.optimization = optimization;
  auto status = ApplyEffect(&r, topology, source, effect, valid, target);
  // Appends are retained even on capacity failure. Retrying an effect after
  // growth must never leave its memo/index pointing outside the live prefix.
  *count = r.count;
  return status;
}

Status EvaluateChoiceEffectReadOnlyTrusted(
    const RerootableTopologyView& topology,
    const RerootableTopologyRegistryIndexView& view,
    MutableSpan<std::uint32_t> scratch, std::uint32_t source,
    std::int32_t effect, bool* valid, std::uint32_t* target) {
  if(!valid||!target||effect < -1||source>=view.registry_count||
     scratch.size%4||!ValidSpan(scratch)||
     (effect>=0&&std::size_t(effect)+1>=topology.effect_step_offsets.size))return Status::kInvalidInput;
  if(effect<0){*valid=true;*target=source;return Status::kOk;}
  RuntimeRegistry prefix{view.registry_specs,view.registry_masks,view.registry_parents,
      view.registry_depths,view.registry_count,view.hash_indices,view.hash_stamps,view.hash_epoch};
  if(!RegistryHashEnabled(prefix))return Status::kInvalidInput;
  const auto capacity=scratch.size/4;
  RuntimeRegistry local{{scratch.data,capacity},{scratch.data+capacity,capacity},
      {scratch.data+2*capacity,capacity},{scratch.data+3*capacity,capacity},prefix.count};
  local.prefix=&prefix;local.storage_base=prefix.count;
  return ApplyEffect(&local,topology,source,static_cast<std::uint32_t>(effect),valid,target);
}

Status ResolveChoiceEffect(
    const RerootableTopologyView& topology,
    MutableSpan<std::uint32_t> registry_specs,
    MutableSpan<std::uint32_t> registry_masks,
    MutableSpan<std::uint32_t> registry_parents,
    MutableSpan<std::uint32_t> registry_depths,
    std::size_t registry_count, std::uint32_t source,
    std::int32_t effect, bool* valid, std::uint32_t* target) {
  if (valid == nullptr || target == nullptr || effect < -1 ||
      !ValidSpan(registry_specs) || !ValidSpan(registry_masks) ||
      !ValidSpan(registry_parents) || !ValidSpan(registry_depths) ||
      registry_specs.size != registry_masks.size ||
      registry_specs.size != registry_parents.size ||
      registry_specs.size != registry_depths.size || registry_count == 0 ||
      registry_count > registry_specs.size || source >= registry_count) {
    return Status::kInvalidInput;
  }
  if (effect < 0) {
    *valid = true;
    *target = source;
    return Status::kOk;
  }
  if (static_cast<std::size_t>(effect) + 1 >=
      topology.effect_step_offsets.size) {
    return Status::kInvalidInput;
  }
  RuntimeRegistry registry{registry_specs, registry_masks, registry_parents,
                           registry_depths, registry_count};
  const Status status = ApplyEffect(&registry, topology, source,
                                    static_cast<std::uint32_t>(effect), valid,
                                    target);
  if (status == Status::kOk && registry.count != registry_count) {
    *valid = false;
    *target = source;
  }
  return status;
}

Status ResolveChoiceEffectIndexedTrusted(
    const RerootableTopologyView& topology,
    const RerootableTopologyRegistryIndexView& registry,
    std::uint32_t source, std::int32_t effect, bool* valid,
    std::uint32_t* target) {
  if (valid == nullptr || target == nullptr || effect < -1 ||
      !ValidSpan(registry.registry_specs) ||
      !ValidSpan(registry.registry_masks) ||
      !ValidSpan(registry.registry_parents) ||
      !ValidSpan(registry.registry_depths) ||
      !ValidSpan(registry.hash_indices) ||
      !ValidSpan(registry.hash_stamps) ||
      registry.registry_specs.size != registry.registry_masks.size ||
      registry.registry_specs.size != registry.registry_parents.size ||
      registry.registry_specs.size != registry.registry_depths.size ||
      registry.registry_count == 0 ||
      registry.registry_count > registry.registry_specs.size ||
      source >= registry.registry_count) {
    return Status::kInvalidInput;
  }
  if (effect < 0) {
    *valid = true;
    *target = source;
    return Status::kOk;
  }
  if (static_cast<std::size_t>(effect) + 1 >=
      topology.effect_step_offsets.size) {
    return Status::kInvalidInput;
  }
  RuntimeRegistry closure{
      registry.registry_specs, registry.registry_masks,
      registry.registry_parents, registry.registry_depths,
      registry.registry_count, registry.hash_indices, registry.hash_stamps,
      registry.hash_epoch, true, false};
  if (!RegistryHashEnabled(closure)) return Status::kInvalidInput;
  bool indexed_valid = false;
  std::uint32_t indexed_target = source;
  const Status status = ApplyEffect(
      &closure, topology, source, static_cast<std::uint32_t>(effect),
      &indexed_valid, &indexed_target);
  if (status != Status::kOk) return status;
  if (closure.closure_miss) {
    planner_diagnostics::Count(registry.diagnostics, planner_diagnostics::kClosureMisses);
    const bool fallback_valid =
        ValidSpan(registry.fallback_specs) &&
        ValidSpan(registry.fallback_masks) &&
        ValidSpan(registry.fallback_parents) &&
        ValidSpan(registry.fallback_depths) &&
        registry.fallback_specs.size == registry.registry_specs.size &&
        registry.fallback_masks.size == registry.registry_masks.size &&
        registry.fallback_parents.size == registry.registry_parents.size &&
        registry.fallback_depths.size == registry.registry_depths.size &&
        registry.fallback_specs.data != registry.registry_specs.data &&
        registry.fallback_masks.data != registry.registry_masks.data &&
        registry.fallback_parents.data != registry.registry_parents.data &&
        registry.fallback_depths.data != registry.registry_depths.data;
    if (!fallback_valid) return Status::kInvalidInput;
    RuntimeRegistry speculative{
        registry.fallback_specs, registry.fallback_masks,
        registry.fallback_parents, registry.fallback_depths,
        registry.registry_count};
    speculative.prefix = &closure;
    if (registry.fallback_hash_epoch != nullptr) {
      if (!ValidSpan(registry.fallback_hash_indices) ||
          !ValidSpan(registry.fallback_hash_stamps)) return Status::kInvalidInput;
      speculative.hash_indices = registry.fallback_hash_indices;
      speculative.hash_stamps = registry.fallback_hash_stamps;
      const auto advanced = AdvanceWorkspaceEpoch(
          speculative.hash_stamps, registry.fallback_hash_epoch,
          &speculative.hash_epoch);
      if (advanced != Status::kOk || !RegistryHashEnabled(speculative))
        return Status::kInvalidInput;
    }
    // No published-column copy. Preserve the legacy numeric allocation order,
    // capacity/error behavior and "any new node => not in closure" rule.
    const auto fallback_status = ApplyEffect(
        &speculative, topology, source, static_cast<std::uint32_t>(effect),
        valid, target);
    if (fallback_status == Status::kOk &&
        speculative.count != registry.registry_count) {
      *valid = false;
      *target = source;
    }
    return fallback_status;
  }
  *valid = indexed_valid;
  if (indexed_valid) *target = indexed_target;
  return Status::kOk;
}

}  // namespace fa_decode::choice_frontier
