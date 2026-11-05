#include "planner_service.hpp"
#include "planner_gpu_applications.h"
#include <dlfcn.h>
#include <cstdio>

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <unordered_map>
#include <unordered_set>
#include <stdexcept>
#include <type_traits>

namespace fa_decode::planner_service {
namespace {

constexpr std::size_t kPersistentRegistryPrefixResidentCapBytes =
    std::size_t{16} * 1024 * 1024;

const std::array<std::uint8_t, 1U << 16>& ByteCompressTable() {
  // Portable byte-sized PEXT. The table is schema independent and built once
  // per process, outside request/BLOCK ownership. PackTransfer then projects
  // one occupied source byte at a time instead of visiting every selected bit
  // for every classifier row.
  static const auto table = [] {
    std::array<std::uint8_t, 1U << 16> values{};
    for (std::uint32_t mask = 0; mask < 256; ++mask) {
      for (std::uint32_t value = 0; value < 256; ++value) {
        std::uint8_t compressed = 0;
        std::uint8_t output_bit = 0;
        for (std::uint8_t input_bit = 0; input_bit < 8; ++input_bit) {
          const std::uint32_t bit = 1U << input_bit;
          if ((mask & bit) == 0) continue;
          if ((value & bit) != 0)
            compressed |= static_cast<std::uint8_t>(1U << output_bit);
          ++output_bit;
        }
        values[(mask << 8) | value] = compressed;
      }
    }
    return values;
  }();
  return table;
}

template <typename T>
choice_frontier::Span<T> ChoiceSpan(const std::vector<T>& values) {
  return {values.data(), values.size()};
}

template <typename T>
planner::Span<T> PlannerSpan(const std::vector<T>& values) {
  return {values.data(), values.size()};
}

template <typename T>
std::size_t Bytes(const std::vector<T>& values) {
  return values.size() * sizeof(T);
}

bool Terminal(TicketStatus status) {
  return status == TicketStatus::kReady ||
         status == TicketStatus::kOversize ||
         status == TicketStatus::kCanceled ||
         status == TicketStatus::kError ||
         status == TicketStatus::kClosed;
}

bool OrderedOffsets(const std::vector<std::uint32_t>& offsets,
                    std::size_t terminal) {
  return !offsets.empty() && offsets.front() == 0 &&
         offsets.back() == terminal &&
         std::is_sorted(offsets.begin(), offsets.end());
}

std::size_t AlignUp(std::size_t value, std::size_t alignment) {
  return (value + alignment - 1) & ~(alignment - 1);
}

std::uint32_t Popcount64(std::uint64_t word) {
#if defined(_MSC_VER)
  std::uint32_t count = 0;
  for (; word; word &= word - 1) ++count;
  return count;
#else
  return static_cast<std::uint32_t>(__builtin_popcountll(word));
#endif
}

std::size_t HashCell(std::uint32_t core, std::int64_t continuation,
                     std::uint32_t environment) {
  std::uint64_t value = static_cast<std::uint64_t>(core) *
                        UINT64_C(0x9e3779b185ebca87);
  value ^= static_cast<std::uint64_t>(continuation) +
           UINT64_C(0x9e3779b97f4a7c15) + (value << 6) + (value >> 2);
  value ^= static_cast<std::uint64_t>(environment) +
           UINT64_C(0xc2b2ae3d27d4eb4f) + (value << 6) + (value >> 2);
  value ^= value >> 33;
  value *= UINT64_C(0xff51afd7ed558ccd);
  value ^= value >> 33;
  return static_cast<std::size_t>(value);
}

// One authoritative rule interpreter for cold templates and the bounded
// warm fallback. Its result does not depend on start, H or environment.
std::int64_t ResolveApplicationContinuation(const RerootableSchemaSnapshot& s,
    std::uint32_t program, std::uint32_t source) {
  if (source >= s.continuation_source_counts[program]) return -1;
  const auto a = s.continuation_guard_offsets[program], b = s.continuation_guard_offsets[program + 1];
  if (a < 0 || b < a || static_cast<std::uint64_t>(b) > s.continuation_guard_words.size() ||
      source / 64 >= b - a || !(static_cast<std::uint64_t>(s.continuation_guard_words[a + source / 64]) &
                               (UINT64_C(1) << (source % 64)))) return -1;
  switch (s.continuation_kinds[program]) {
    case 0: return source;
    case 1: return s.continuation_constants[program];
    case 2: {
      const auto first = s.continuation_table_offsets[program], stop = s.continuation_table_offsets[program + 1];
      return first >= 0 && stop >= first && static_cast<std::uint64_t>(stop) <= s.continuation_table.size() && source < stop - first
          ? s.continuation_table[first + source] : -1;
    }
    default: return -1;
  }
}

std::size_t GroupHashCapacity(std::size_t row_count) {
  if (row_count == 0 ||
      row_count > std::numeric_limits<std::size_t>::max() / 2) {
    throw std::invalid_argument("planner topology exceeds native hash index");
  }
  const std::size_t required = row_count * 2;
  std::size_t capacity = 1;
  while (capacity < required) {
    if (capacity > std::numeric_limits<std::size_t>::max() / 2) {
      throw std::invalid_argument("planner topology hash index overflow");
    }
    capacity *= 2;
  }
  return capacity;
}

template <typename T>
bool ReserveTransfer(std::size_t count, std::size_t capacity,
                     std::size_t* cursor, std::uint64_t* offset) {
  if (cursor == nullptr || offset == nullptr ||
      count > std::numeric_limits<std::size_t>::max() / sizeof(T))
    return false;
  const std::size_t aligned = AlignUp(*cursor, alignof(T));
  const std::size_t bytes = count * sizeof(T);
  if (aligned < *cursor || aligned > capacity || bytes > capacity - aligned)
    return false;
  *offset = aligned;
  *cursor = aligned + bytes;
  return true;
}

template <typename T>
const T* OffsetData(const std::vector<T>& values, std::size_t offset) {
  return offset >= values.size() ? nullptr : values.data() + offset;
}

}  // namespace

choice_frontier::RerootableTopologyView
RerootableSchemaSnapshot::TopologyView() const {
  return {
      ChoiceSpan(row_offsets),          ChoiceSpan(transition_targets),
      ChoiceSpan(transition_effects),   ChoiceSpan(productivity_modes),
      ChoiceSpan(productivity_effects), ChoiceSpan(spec_field_counts),
      ChoiceSpan(spec_required_masks),  ChoiceSpan(registry_specs),
      ChoiceSpan(registry_masks),       ChoiceSpan(registry_parents),
      ChoiceSpan(registry_depths),      ChoiceSpan(effect_step_offsets),
      ChoiceSpan(step_program_offsets), ChoiceSpan(step_commits),
      ChoiceSpan(program_op_offsets),   ChoiceSpan(op_kinds),
      ChoiceSpan(op_specs),             ChoiceSpan(op_fields),
      ChoiceSpan(union_row_offsets), ChoiceSpan(union_pair_ids),
      ChoiceSpan(union_effect_counts), ChoiceSpan(union_pairs),
      ChoiceSpan(union_chunk_offsets), ChoiceSpan(union_row_chunks),
  };
}

choice_frontier::RerootableTopologyView
RerootableSchemaSnapshot::PackedChoiceProgramView() const {
  auto view = TopologyView();
  view.effect_step_offsets = ChoiceSpan(packed_choice_effect_step_offsets);
  view.step_program_offsets = ChoiceSpan(packed_choice_step_program_offsets);
  view.step_commits = ChoiceSpan(packed_choice_step_commits);
  view.program_op_offsets = ChoiceSpan(packed_choice_program_op_offsets);
  view.op_kinds = ChoiceSpan(packed_choice_op_kinds);
  view.op_specs = ChoiceSpan(packed_choice_op_specs);
  view.op_fields = ChoiceSpan(packed_choice_op_fields);
  return view;
}

planner::ClassifierSchemaSnapshotView
RerootableSchemaSnapshot::ClassifierView() const {
  return {PlannerSpan(ordinary_token_ids),
          PlannerSpan(partition_defaults),
          PlannerSpan(partition_override_offsets),
          PlannerSpan(override_outcomes),
          PlannerSpan(membership_offsets),
          PlannerSpan(membership_tokens_u32be),
          PlannerSpan(token_override_offsets),
          PlannerSpan(token_override_ids),
          PlannerSpan(override_partition_ids),
          PlannerSpan(class_override_offsets),
          PlannerSpan(class_override_ids),
          PlannerSpan(class_token_offsets),
          PlannerSpan(class_token_indices),
          PlannerSpan(ordinary_class_ids),
          max_labels_per_partition};
}

void RerootableSchemaSnapshot::BuildApplicationTemplates(std::size_t byte_budget) {
  const auto begin = planner_diagnostics::Now();
  std::vector<std::uint32_t> rows;
  std::vector<std::uint64_t> offsets;
  std::vector<std::int32_t> targets;
  if (!state_core_ids.empty() && state_core_ids.size() <= INT32_MAX &&
      edge_offsets.size() >= 2 &&
      edge_offsets.size() <= byte_budget / (sizeof(std::uint32_t) + sizeof(std::uint64_t))) {
    // The snapshot has already passed structural admission. There is no
    // environment, H, initial BLOCK or model path in this transaction.
    const auto cores = edge_offsets.size() - 1;
    rows.resize(cores + 1);
    offsets.assign(cores + 1, UINT64_MAX);
    std::size_t row = 0;
    for (std::size_t core = 0; core < cores; ++core) {
      rows[core] = row;
      while (row < state_core_ids.size() && state_core_ids[row] == core) ++row;
    }
    rows[cores] = row;
    const auto limit = (byte_budget - rows.size() * 4 - offsets.size() * 8) / 4;
    std::size_t count = 0;
    for (std::size_t core = 0; core < cores; ++core) {
      const std::size_t width = rows[core + 1] - rows[core];
      const std::size_t edges = edge_offsets[core + 1] - edge_offsets[core];
      if (!width || edges <= (limit - count) / width) {
        offsets[core] = count;
        count += width * edges;
      }
    }
    targets.assign(count, -1);
    for (std::size_t core = 0; core < cores; ++core) {
      if (offsets[core] == UINT64_MAX) continue;
      const auto width = rows[core + 1] - rows[core];
      for (auto edge = edge_offsets[core]; edge < edge_offsets[core + 1]; ++edge) {
        const auto program = edge_continuation_program_ids[edge];
        const auto target_core = edge_target_core_ids[edge];
        if (continuation_source_counts[program] < 0 || continuation_guard_offsets[program] < 0 ||
            continuation_guard_offsets[program + 1] < continuation_guard_offsets[program] ||
            static_cast<std::uint64_t>(continuation_guard_offsets[program + 1]) > continuation_guard_words.size() ||
            continuation_table_offsets[program] < 0 ||
            continuation_table_offsets[program + 1] < continuation_table_offsets[program] ||
            static_cast<std::uint64_t>(continuation_table_offsets[program + 1]) > continuation_table.size())
          throw std::invalid_argument("invalid application continuation template geometry");
        for (auto r = rows[core]; r < rows[core + 1]; ++r) {
          const auto target = ResolveApplicationContinuation(*this, program, state_continuation_ids[r]);
          if (target < 0 || target > UINT32_MAX) continue;
          const auto a = state_continuation_ids.begin() + rows[target_core];
          const auto b = state_continuation_ids.begin() + rows[target_core + 1];
          const auto found = std::lower_bound(a, b, static_cast<std::uint32_t>(target));
          if (found != b && *found == target)
            targets[offsets[core] + (edge - edge_offsets[core]) * std::size_t{width} + r - rows[core]] =
                static_cast<std::int32_t>(found - state_continuation_ids.begin());
        }
      }
    }
  }
  application_core_rows.swap(rows);
  application_template_offsets.swap(offsets);
  application_template_targets.swap(targets);
  // A memo cannot help a core whose (source row, target row, effect) mappings
  // are all unique. Prove possible reuse from universal templates once, not
  // by recording millions of one-use runtime recipes on every request.
  application_recipe_cores.assign(application_template_offsets.size(), 0);
  std::vector<std::uint64_t> recipe_keys;
  for (std::size_t core = 0; core + 1 < application_template_offsets.size(); ++core) {
    if (application_template_offsets[core] == UINT64_MAX) continue;
    const auto width = application_core_rows[core + 1] - application_core_rows[core];
    for (std::size_t row = 0; row < width; ++row) {
      recipe_keys.clear();
      for (auto edge = edge_offsets[core]; edge < edge_offsets[core + 1]; ++edge) {
        const auto target = application_template_targets[application_template_offsets[core] +
            std::size_t{edge - edge_offsets[core]} * width + row];
        if (target < 0) continue;
        const auto effect = edge_choice_effect_ids[edge];
        const bool identity = effect < 0 || packed_choice_effect_step_offsets[effect] ==
            packed_choice_effect_step_offsets[effect + 1];
        recipe_keys.push_back((std::uint64_t{identity ? 0U : static_cast<std::uint32_t>(effect) + 1U} << 32) |
                             static_cast<std::uint32_t>(target));
      }
      std::sort(recipe_keys.begin(), recipe_keys.end());
      if (std::adjacent_find(recipe_keys.begin(), recipe_keys.end()) != recipe_keys.end()) {
        application_recipe_cores[core] = 1; break;
      }
    }
  }
  BuildApplicationEffectIndex(std::min<std::size_t>(byte_budget / 16, 256 * 1024));
  BuildFrontierUnionIndex();
  application_template_build_ns = planner_diagnostics::Now() - begin;
}

void RerootableSchemaSnapshot::BuildApplicationEffectIndex(std::size_t byte_budget) {
  const auto begin = planner_diagnostics::Now();
  std::vector<std::uint32_t> offsets, ids;
  // Bound the index by actual allocated bytes, not just its logical payload.
  // No second edge-major copy; low-reuse/oversize schemas retain the edge scan.
  if (edge_offsets.size() >= 2 && edge_offsets.size() <= byte_budget / sizeof(std::uint32_t)) {
    offsets.assign(edge_offsets.size(), 0);
    bool fits = offsets.capacity() <= byte_budget / sizeof(std::uint32_t);
    const auto max_ids = fits ? byte_budget / sizeof(std::uint32_t) - offsets.capacity() : 0;
    std::vector<std::uint32_t> seen(packed_choice_effect_step_offsets.size(), UINT32_MAX);
    for (std::size_t core = 0; fits && core + 1 < edge_offsets.size(); ++core) {
      for (auto edge = edge_offsets[core]; edge < edge_offsets[core + 1]; ++edge) {
        const auto effect = edge_choice_effect_ids[edge];
        if (effect < 0 || packed_choice_effect_step_offsets[effect] == packed_choice_effect_step_offsets[effect + 1] ||
            seen[effect] == core) continue;
        seen[effect] = static_cast<std::uint32_t>(core);
        if (ids.size() == max_ids) { fits = false; break; }
        if (ids.size() == ids.capacity())
          ids.reserve(std::min(max_ids, std::max<std::size_t>(16, ids.capacity() * 2)));
        if (ids.capacity() > max_ids) { fits = false; break; }
        ids.push_back(static_cast<std::uint32_t>(effect));
      }
      offsets[core + 1] = static_cast<std::uint32_t>(ids.size());
    }
    if (!fits) { std::vector<std::uint32_t>().swap(offsets); std::vector<std::uint32_t>().swap(ids); }
  }
  application_effect_offsets.swap(offsets);
  application_effect_ids.swap(ids);
  application_effect_index_build_ns = planner_diagnostics::Now() - begin;
}

void RerootableSchemaSnapshot::BuildFrontierUnionIndex() {
  std::vector<std::uint32_t> offsets{0}, ids, effect_counts, seen;
  std::vector<std::uint64_t> pairs;
  std::unordered_map<std::uint64_t, std::uint32_t> dictionary;
  if (row_offsets.empty()) return;
  offsets.reserve(row_offsets.size());
  effect_counts.reserve(row_offsets.size() - 1);
  for (std::size_t row = 0; row + 1 < row_offsets.size(); ++row) {
    std::uint32_t effects = 0;
    for (auto e = row_offsets[row]; e < row_offsets[row + 1]; ++e) {
      const auto effect = transition_effects[e];
      effects += effect >= 0;
      const bool identity = effect < 0 || effect_step_offsets[effect] == effect_step_offsets[effect + 1];
      const auto key = (std::uint64_t{identity ? 0U : static_cast<std::uint32_t>(effect) + 1U} << 32) |
          transition_targets[e];
      auto found = dictionary.find(key);
      if (found == dictionary.end()) {
        if (pairs.size() >= UINT32_MAX) throw std::overflow_error("frontier union dictionary overflow");
        found = dictionary.emplace(key, static_cast<std::uint32_t>(pairs.size())).first;
        pairs.push_back(key); seen.push_back(UINT32_MAX);
      }
      const auto id = found->second;
      if (seen[id] != row) {
        if (ids.size() >= UINT32_MAX) throw std::overflow_error("frontier union rows overflow");
        ids.push_back(id); seen[id] = static_cast<std::uint32_t>(row);
      }
    }
    offsets.push_back(static_cast<std::uint32_t>(ids.size()));
    effect_counts.push_back(effects);
  }
  // Intern ordered 16-pair pieces, not entire rows: different rows often
  // share long fragments but differ at their prefix/suffix. Warm groups skip
  // a previously visited piece in O(1), retaining first-seen pair order.
  struct Chunk {
    std::array<std::uint32_t, 16> ids{};
    std::uint32_t size = 0;
    bool operator==(const Chunk& other) const { return size == other.size && ids == other.ids; }
  };
  struct ChunkHash {
    std::size_t operator()(const Chunk& key) const {
      std::uint64_t hash = key.size;
      for (std::size_t i = 0; i < key.size; ++i) hash = (hash ^ key.ids[i]) * UINT64_C(1099511628211);
      return hash;
    }
  };
  std::vector<std::uint32_t> chunk_offsets{0}, row_chunks, shared_ids, shared_offsets{0};
  if (ids.size() >= 4096) {
    std::unordered_map<Chunk, std::uint32_t, ChunkHash> chunks;
    shared_offsets.reserve(offsets.size());
    for (std::size_t row = 0; row + 1 < offsets.size(); ++row) {
      for (std::size_t begin = offsets[row]; begin < offsets[row + 1]; begin += 16) {
        Chunk key;
        key.size = std::min<std::size_t>(16, offsets[row + 1] - begin);
        std::copy_n(ids.data() + begin, key.size, key.ids.data());
        auto found = chunks.find(key);
        if (found == chunks.end()) {
          const auto id = static_cast<std::uint32_t>(chunk_offsets.size() - 1);
          found = chunks.emplace(key, id).first;
          shared_ids.insert(shared_ids.end(), key.ids.data(), key.ids.data() + key.size);
          chunk_offsets.push_back(static_cast<std::uint32_t>(shared_ids.size()));
        }
        row_chunks.push_back(found->second);
      }
      shared_offsets.push_back(static_cast<std::uint32_t>(row_chunks.size()));
    }
  }
  // Charge actual resident capacity, including all indirection columns.
  // Keep only one representation; no dynamic/H/start-dependent data here.
  if (shared_offsets.size() == offsets.size() &&
      shared_offsets.capacity() + shared_ids.capacity() + chunk_offsets.capacity() + row_chunks.capacity() <
          offsets.capacity() + ids.capacity()) {
    offsets.swap(shared_offsets); ids.swap(shared_ids);
    union_chunk_offsets.swap(chunk_offsets); union_row_chunks.swap(row_chunks);
  } else {
    std::vector<std::uint32_t>().swap(union_chunk_offsets);
    std::vector<std::uint32_t>().swap(union_row_chunks);
  }
  union_row_offsets.swap(offsets); union_pair_ids.swap(ids);
  union_pairs.swap(pairs); union_effect_counts.swap(effect_counts);
}

void RerootableSchemaSnapshot::BuildCoreLabelIndex() {
  const auto begin = planner_diagnostics::Now();
  std::vector<std::uint64_t> offsets, bits;
  std::vector<std::uint32_t> indices;
  if (all_edge_label_offsets.size() == edge_target_core_ids.size() + 1 && !edge_offsets.empty()) {
    const auto words = (ordinary_label_codes.size() + special_token_ids.size() + 63) / 64;
    std::vector<std::uint64_t> scratch(words, 0);
    std::vector<std::uint32_t> touched;
    touched.reserve(words);
    offsets.push_back(0);
    for (std::size_t core = 0; core + 1 < edge_offsets.size(); ++core) {
      for (auto edge = edge_offsets[core]; edge < edge_offsets[core + 1]; ++edge) {
        for (auto k = all_edge_label_offsets[edge]; k < all_edge_label_offsets[edge + 1]; ++k) {
          const auto label = all_edge_label_ids[k];
          if (label < 0 || std::size_t(label) >= ordinary_label_codes.size() + special_token_ids.size())
            throw std::invalid_argument("invalid core label index");
          const auto word = std::size_t(label) >> 6;
          if (!scratch[word]) touched.push_back(static_cast<std::uint32_t>(word));
          scratch[word] |= UINT64_C(1) << (label & 63);
        }
      }
      std::sort(touched.begin(), touched.end());
      for (auto word : touched) {
        indices.push_back(word); bits.push_back(scratch[word]); scratch[word] = 0;
      }
      offsets.push_back(bits.size());
      touched.clear();
    }
  }
  core_label_word_offsets.swap(offsets);
  core_label_word_indices.swap(indices);
  core_label_word_bits.swap(bits);
  core_label_index_build_ns = planner_diagnostics::Now() - begin;
}

std::size_t ExclusionDictionary::ResidentBytes(bool capacity) const {
  return sizeof(*this) + 4 * (capacity ? positions.capacity() : positions.size()) +
      8 * (capacity ? offsets.capacity() : offsets.size());
}

const std::vector<std::uint32_t>& RerootableSchemaSnapshot::ExclusionPositions() const {
  return exclusion_dictionary ? exclusion_dictionary->positions : sampling_exclusion_positions;
}
const std::vector<std::int64_t>& RerootableSchemaSnapshot::ExclusionOffsets() const {
  return exclusion_dictionary ? exclusion_dictionary->offsets : sampling_exclusion_offsets;
}

void RerootableSchemaSnapshot::ShareExclusions(const std::shared_ptr<RerootableSchemaSnapshot>& owner) {
  if (exclusion_dictionary || !has_sampling_labels) return;
  if (owner.get() != this) throw std::invalid_argument("exclusion publication owner mismatch");
  if (sampling_exclusion_offsets.empty() || sampling_exclusion_offsets.front() != 0 ||
      sampling_exclusion_offsets.back() != static_cast<std::int64_t>(sampling_exclusion_positions.size()) ||
      !std::is_sorted(sampling_exclusion_offsets.begin(), sampling_exclusion_offsets.end()) ||
      std::any_of(sampling_exclusion_positions.begin(), sampling_exclusion_positions.end(),
                  [&](auto position) { return position >= ordinary_token_ids.size(); }))
    throw std::invalid_argument("invalid exclusion dictionary geometry");
  const auto rows = sampling_exclusion_offsets.size() - 1;
  using RowCandidates = std::unordered_multimap<std::uint64_t, std::uint32_t>;
  const auto row_key = [](std::size_t count, std::uint32_t first, std::uint32_t last) {
    return (static_cast<std::uint64_t>(first) << 32 | last) ^
           (count * UINT64_C(0x9e3779b97f4a7c15));
  };
  const auto index_rows = [&](const auto& offsets, const auto& positions, bool tokens) {
    RowCandidates index;
    index.reserve(offsets.size());
    for (std::size_t row = 0; row + 1 < offsets.size(); ++row) {
      const auto a = offsets[row], b = offsets[row + 1];
      const auto first = a == b ? 0 : (tokens ? ordinary_token_ids[positions[a]] : positions[a]);
      const auto last = a == b ? 0 : (tokens ? ordinary_token_ids[positions[b - 1]] : positions[b - 1]);
      index.emplace(row_key(b - a, first, last), row);
    }
    return index;
  };
  const auto match_row = [&](const RowCandidates& candidates,
                             const auto& offsets, const auto& positions,
                             const auto& source, std::size_t begin, std::size_t end,
                             bool source_tokens) -> std::uint32_t {
    const auto range = candidates.equal_range(row_key(end - begin,
        end == begin ? 0 : source(begin), end == begin ? 0 : source(end - 1)));
    auto best = UINT32_MAX;
    for (auto entry = range.first; entry != range.second; ++entry) {
      const auto row = entry->second;
      const auto a = static_cast<std::size_t>(offsets[row]);
      const auto b = static_cast<std::size_t>(offsets[row + 1]);
      if (b - a != end - begin) continue;
      const auto equal = [&](std::size_t i) {
        return source(begin + i) == (source_tokens ? ordinary_token_ids[positions[a + i]] : positions[a + i]);
      };
      if (a != b && (!equal(0) || !equal(b - a - 1))) continue;
      std::size_t i = 0;
      while (i < b - a && equal(i)) ++i;
      if (i == b - a) best = std::min(best, row);
    }
    return best;
  };
  // Canonical CPU rows and sampler rows have independent order. Reconcile
  // once while the cold transaction still owns its uint32 source tokens.
  if (!execution_columns[31].empty() && execution_exclusion_rows.empty()) {
    const auto& raw_offsets = execution_columns[19];
    const auto& raw_tokens = execution_columns[20];
    if (raw_offsets.empty() || raw_offsets.size() % 8 || raw_tokens.size() % 4)
      throw std::invalid_argument("invalid CPU exclusion geometry");
    const auto count = raw_offsets.size() / 8 - 1;
    const auto token = [&](std::size_t i) {
      std::uint32_t value;
      std::memcpy(&value, raw_tokens.data() + i * 4, 4);
      return value;
    };
    const auto candidates = index_rows(sampling_exclusion_offsets, sampling_exclusion_positions, true);
    execution_exclusion_rows.resize(count);
    const auto offset = [&](std::size_t i) {
      std::int64_t value; std::memcpy(&value, raw_offsets.data() + i * 8, 8); return value;
    };
    for (std::size_t row = 0; row < count; ++row) {
      if (offset(row) < 0 || offset(row + 1) < offset(row) ||
          static_cast<std::uint64_t>(offset(row + 1)) > raw_tokens.size() / 4)
        throw std::invalid_argument("invalid CPU exclusion offsets");
      const auto id = match_row(candidates, sampling_exclusion_offsets, sampling_exclusion_positions,
                               token, offset(row), offset(row + 1), true);
      if (id == UINT32_MAX) throw std::invalid_argument("CPU exclusion row is absent from sampling dictionary");
      execution_exclusion_rows[row] = id;
    }
  }
  // Weak registration is not an unbounded process cache. A dictionary lives
  // exactly as long as a schema/borrowed view owns it. New contents are prepared
  // cold as an immutable dictionary; existing live pointers are never resized.
  static std::mutex mutex;
  struct Entry {
    std::weak_ptr<const ExclusionDictionary> dictionary;
    // Reuse the ordinary universe already retained by live schemas rather
    // than storing another SERVICE copy of the token table. Weak witnesses
    // cannot create dictionary <-> schema ownership cycles.
    std::vector<std::weak_ptr<const RerootableSchemaSnapshot>> schemas;
  };
  static std::vector<Entry> pool;
  static std::atomic<std::uint64_t> next_identity{1};
  std::vector<std::pair<std::shared_ptr<const ExclusionDictionary>,
                        std::shared_ptr<const RerootableSchemaSnapshot>>> live;
  {
    std::lock_guard<std::mutex> lock(mutex);
    pool.erase(std::remove_if(pool.begin(), pool.end(), [](const auto& entry) { return entry.dictionary.expired(); }), pool.end());
    for (auto& entry : pool) {
      auto candidate = entry.dictionary.lock();
      entry.schemas.erase(std::remove_if(entry.schemas.begin(), entry.schemas.end(),
          [](const auto& witness) { return witness.expired(); }), entry.schemas.end());
      auto witness = entry.schemas.empty() ? nullptr : entry.schemas.front().lock();
      if (candidate && witness) live.emplace_back(std::move(candidate), std::move(witness));
    }
  }
  std::vector<std::uint32_t> relocation(rows);
  std::shared_ptr<const ExclusionDictionary> chosen;
  for (const auto& entry : live) {
    auto candidate = entry.first;
    const auto& witness = entry.second;
    if (!candidate || candidate->offsets.size() < sampling_exclusion_offsets.size() ||
        !witness || witness->ordinary_token_ids != ordinary_token_ids) continue;
    bool matches = true;
    const auto candidates = index_rows(candidate->offsets, candidate->positions, false);
    const auto source = [&](std::size_t i) { return sampling_exclusion_positions[i]; };
    for (std::size_t row = 0; row < rows; ++row) {
      relocation[row] = match_row(candidates, candidate->offsets, candidate->positions, source,
          sampling_exclusion_offsets[row], sampling_exclusion_offsets[row + 1], false);
      if (relocation[row] == UINT32_MAX) { matches = false; break; }
    }
    if (matches) {
      chosen = std::move(candidate);
      break;
    }
  }
  if (!chosen) {
    auto fresh = std::make_shared<ExclusionDictionary>();
    fresh->identity = next_identity.fetch_add(1, std::memory_order_relaxed);
    fresh->positions = std::move(sampling_exclusion_positions);
    fresh->offsets = std::move(sampling_exclusion_offsets);
    for (std::size_t row = 0; row < rows; ++row) relocation[row] = static_cast<std::uint32_t>(row);
    chosen = std::move(fresh);
  }
  {
    std::lock_guard<std::mutex> lock(mutex);
    const auto found = std::find_if(pool.begin(), pool.end(), [&](const auto& entry) {
      return entry.dictionary.lock() == chosen;
    });
    if (found == pool.end()) pool.push_back({chosen, {owner}});
    else found->schemas.emplace_back(owner);
  }
  for (auto& id : sampling_label_exclusion_ids) if (id >= 0) id = relocation.at(id);
  for (auto& id : execution_exclusion_rows) id = relocation.at(id);
  exclusion_dictionary = std::move(chosen);
  std::vector<std::uint32_t>().swap(sampling_exclusion_positions);
  std::vector<std::int64_t>().swap(sampling_exclusion_offsets);
  std::vector<std::uint8_t>().swap(execution_columns[20]);
}

planner::OrderedSamplingLabels RerootableSchemaSnapshot::SamplingLabels() const {
  return {{ordinary_token_ids.data(), ordinary_token_ids.size()},
          {sampling_member_tokens.data(), sampling_member_tokens.size()},
          {ExclusionPositions().data(), ExclusionPositions().size()},
          {special_token_ids.data(), special_token_ids.size()},
          {sampling_member_offsets.data(), sampling_member_offsets.size()},
          {sampling_label_membership_ids.data(), sampling_label_membership_ids.size()},
          {ExclusionOffsets().data(), ExclusionOffsets().size()},
          {sampling_label_exclusion_ids.data(), sampling_label_exclusion_ids.size()},
          exclusion_dictionary ? exclusion_dictionary->identity : 0};
}

void RerootableSchemaSnapshot::BuildSupportPredicates() {
  // Cold publication only. Intern exact token predicates, NOT weighted edges.
  // Exclusions index membership positions (they are not token IDs).
  if (HasSupportPredicates() || !has_sampling_labels || edge_offsets.empty() ||
      class_override_offsets.empty()) return;
  const std::size_t ordinary_classes = class_override_offsets.size() - 1;
  const std::size_t classes = ordinary_classes + special_token_ids.size();
  if (classes == 0 || classes > UINT32_MAX ||
      sampling_label_membership_ids.size() != ordinary_label_codes.size() ||
      sampling_label_exclusion_ids.size() != ordinary_label_codes.size())
    throw std::invalid_argument("invalid schema predicate geometry");
  using Bits = std::vector<std::uint64_t>;
  struct BitsHash {
    std::size_t operator()(const Bits& bits) const {
      std::uint64_t h = 1469598103934665603ULL;
      for (auto word : bits) { h ^= word; h *= 1099511628211ULL; }
      return static_cast<std::size_t>(h);
    }
  };
  const std::size_t words = (classes + 63) / 64;
  std::vector<std::uint32_t> class_sizes(ordinary_classes);
  for (auto cls : ordinary_class_ids) {
    if (cls >= ordinary_classes) throw std::invalid_argument("invalid token class");
    ++class_sizes[cls];
  }
  // Bounded dense token lookup; unusual sparse token namespaces use binary
  // search. Temporary cold scratch, never retained in the schema cache.
  std::vector<std::uint32_t> token_classes;
  if (!ordinary_token_ids.empty() && ordinary_token_ids.back() < (1U << 24)) {
    token_classes.assign(static_cast<std::size_t>(ordinary_token_ids.back()) + 1, UINT32_MAX);
    for (std::size_t i = 0; i < ordinary_token_ids.size(); ++i)
      token_classes[ordinary_token_ids[i]] = ordinary_class_ids[i];
  }
  const auto token_class = [&](std::uint32_t token) {
    if (!token_classes.empty())
      return token < token_classes.size() ? token_classes[token] : UINT32_MAX;
    auto it = std::lower_bound(ordinary_token_ids.begin(), ordinary_token_ids.end(), token);
    return it != ordinary_token_ids.end() && *it == token
        ? ordinary_class_ids[it - ordinary_token_ids.begin()] : UINT32_MAX;
  };
  std::map<std::pair<std::int64_t, std::int64_t>, std::uint32_t> recipes;
  std::vector<Bits> recipe_bits;
  std::vector<std::uint32_t> label_recipe(ordinary_label_codes.size());
  std::vector<std::uint32_t> counts(ordinary_classes);
  const auto& exclusions = ExclusionPositions();
  const auto& exclusion_offsets = ExclusionOffsets();
  for (std::size_t label = 0; label < label_recipe.size(); ++label) {
    const auto member = sampling_label_membership_ids[label];
    const auto exclusion = sampling_label_exclusion_ids[label];
    const auto key = std::make_pair(member, exclusion);
    auto known = recipes.find(key);
    if (known != recipes.end()) { label_recipe[label] = known->second; continue; }
    const auto& tokens = member < 0 ? ordinary_token_ids : sampling_member_tokens;
    const std::size_t begin = member < 0 ? 0 : sampling_member_offsets.at(member);
    const std::size_t end = member < 0 ? tokens.size() : sampling_member_offsets.at(member + 1);
    std::size_t ex = exclusion < 0 ? 0 : exclusion_offsets.at(exclusion);
    const std::size_t ex_end = exclusion < 0 ? 0 : exclusion_offsets.at(exclusion + 1);
    if (end > tokens.size() || begin > end || ex_end > exclusions.size() || ex > ex_end)
      throw std::invalid_argument("invalid predicate membership span");
    std::fill(counts.begin(), counts.end(), 0);
    for (std::size_t p = begin; p < end; ++p) {
      if (ex < ex_end && exclusions[ex] == p - begin) { ++ex; continue; }
      const auto cls = token_class(tokens[p]);
      if (cls == UINT32_MAX) throw std::invalid_argument("predicate token outside ordinary universe");
      ++counts[cls];
    }
    if (ex != ex_end) throw std::invalid_argument("invalid predicate exclusion position");
    Bits bits(words);
    for (std::size_t cls = 0; cls < ordinary_classes; ++cls) {
      if (!counts[cls]) continue;
      if (counts[cls] != class_sizes[cls])
        throw std::invalid_argument("schema predicate splits a signature class");
      bits[cls / 64] |= std::uint64_t{1} << (cls % 64);
    }
    const auto id = static_cast<std::uint32_t>(recipe_bits.size());
    recipes.emplace(key, id); recipe_bits.push_back(std::move(bits));
    label_recipe[label] = id;
  }
  std::unordered_map<Bits, std::uint32_t, BitsHash> predicates;
  std::vector<std::uint32_t> edge_ids(edge_target_core_ids.size());
  Bits bits(words);
  for (std::size_t edge = 0; edge < edge_ids.size(); ++edge) {
    std::fill(bits.begin(), bits.end(), 0);
    for (auto p = all_edge_label_offsets.at(edge); p < all_edge_label_offsets.at(edge + 1); ++p) {
      const auto label = all_edge_label_ids.at(p);
      if (label < 0) throw std::invalid_argument("negative schema edge label");
      if (static_cast<std::size_t>(label) < label_recipe.size()) {
        const auto& row = recipe_bits[label_recipe[label]];
        for (std::size_t w = 0; w < words; ++w) bits[w] |= row[w];
      } else {
        const auto special = static_cast<std::size_t>(label) - label_recipe.size();
        if (special >= special_token_ids.size()) throw std::invalid_argument("invalid special label");
        const auto cls = ordinary_classes + special;
        bits[cls / 64] |= std::uint64_t{1} << (cls % 64);
      }
    }
    if (predicates.size() >= UINT32_MAX) throw std::overflow_error("too many schema predicates");
    edge_ids[edge] = predicates.emplace(bits, static_cast<std::uint32_t>(predicates.size())).first->second;
  }
  const auto row_bytes = (predicates.size() + 7) / 8;
  if (row_bytes && classes > UINT32_MAX / row_bytes)
    throw std::overflow_error("schema predicate table exceeds transfer ABI");
  std::vector<std::uint8_t> rows(classes * row_bytes);
  for (const auto& entry : predicates)
    for (std::size_t cls = 0; cls < classes; ++cls)
      if (entry.first[cls / 64] & (std::uint64_t{1} << (cls % 64)))
        rows[cls * row_bytes + entry.second / 8] |= std::uint8_t(1U << (entry.second % 8));
  // Coalesce classes against ALL schema edge predicates at cold time. Do not
  // burden GPU solvers with distinctions that no token edge can observe.
  std::unordered_map<Bits, std::uint32_t, BitsHash> row_ids;
  std::vector<std::uint32_t> class_ids(classes);
  std::vector<std::uint8_t> compact;
  Bits row_key((row_bytes + 7) / 8);
  for (std::size_t cls = 0; cls < classes; ++cls) {
    std::fill(row_key.begin(), row_key.end(), 0);
    if (row_bytes) std::memcpy(row_key.data(), rows.data() + cls * row_bytes, row_bytes);
    auto inserted = row_ids.emplace(row_key, static_cast<std::uint32_t>(row_ids.size()));
    class_ids[cls] = inserted.first->second;
    if (inserted.second && row_bytes)
      compact.insert(compact.end(), rows.data() + cls * row_bytes, rows.data() + (cls + 1) * row_bytes);
  }
  // Publish atomically only after the complete immutable dictionary exists.
  std::vector<std::uint32_t> geometry{static_cast<std::uint32_t>(row_ids.size()),
                                     static_cast<std::uint32_t>(predicates.size())};
  edge_predicate_ids.swap(edge_ids); support_rows.swap(compact);
  support_class_ids.swap(class_ids); support_geometry.swap(geometry);
}

std::size_t RerootableSchemaSnapshot::ResidentBytes(bool allocated_capacity) const {
  // Default preserves existing admission accounting. The explicit capacity
  // view measures owned column allocations, not merely vector logical size.
  const auto Bytes = [allocated_capacity](const auto& column) {
    return (allocated_capacity ? column.capacity() : column.size()) * sizeof(column[0]);
  };
  std::size_t weighted_bytes = 0;
  for (const auto& column : weighted_columns) weighted_bytes += Bytes(column);
  for (const auto& column : replay_semantics) weighted_bytes += Bytes(column);
  weighted_bytes += Bytes(semantic_enum_flags);
  for (const auto& column : kernel_columns) weighted_bytes += Bytes(column);
  weighted_bytes += Bytes(kernel_label_kinds) + Bytes(semantic_text);
  for (const auto& column : execution_columns) weighted_bytes += Bytes(column);
  return weighted_bytes + Bytes(support_geometry) + Bytes(edge_predicate_ids) + Bytes(support_rows) + Bytes(support_class_ids) +
         Bytes(execution_exclusion_rows) + Bytes(runtime_metadata) + Bytes(scalar_edge_flags) +
         Bytes(row_offsets) + Bytes(transition_targets) +
         Bytes(union_row_offsets) + Bytes(union_pair_ids) + Bytes(union_pairs) + Bytes(union_chunk_offsets) + Bytes(union_row_chunks) + Bytes(union_effect_counts) + Bytes(application_recipe_cores) +
         Bytes(transition_effects) + Bytes(productivity_modes) +
         Bytes(productivity_effects) + Bytes(spec_field_counts) +
         Bytes(spec_required_masks) + Bytes(registry_specs) +
         Bytes(registry_masks) + Bytes(registry_parents) +
         Bytes(registry_depths) + Bytes(effect_step_offsets) +
         Bytes(step_program_offsets) + Bytes(step_commits) +
         Bytes(program_op_offsets) + Bytes(op_kinds) + Bytes(op_specs) +
         Bytes(op_fields) + Bytes(ordinary_token_ids) +
         Bytes(partition_defaults) + Bytes(partition_override_offsets) +
         Bytes(override_outcomes) + Bytes(membership_offsets) +
         Bytes(membership_tokens_u32be) + Bytes(token_override_offsets) +
         Bytes(token_override_ids) + Bytes(override_partition_ids) +
         Bytes(class_override_offsets) + Bytes(class_override_ids) +
         Bytes(class_token_offsets) + Bytes(class_token_indices) +
         Bytes(ordinary_class_ids) + sizeof(max_labels_per_partition) +
         Bytes(state_core_ids) +
         Bytes(state_continuation_ids) + Bytes(edge_offsets) +
         Bytes(application_core_rows) + Bytes(application_template_offsets) + Bytes(application_template_targets) +
         Bytes(application_effect_offsets) + Bytes(application_effect_ids) +
         Bytes(core_label_word_offsets) + Bytes(core_label_word_indices) + Bytes(core_label_word_bits) +
         Bytes(edge_target_core_ids) + Bytes(edge_continuation_program_ids) +
         Bytes(edge_choice_effect_ids) + Bytes(continuation_kinds) +
         Bytes(continuation_source_counts) + Bytes(continuation_guard_offsets) +
         Bytes(continuation_guard_words) + Bytes(continuation_constants) +
         Bytes(continuation_table_offsets) + Bytes(continuation_table) +
         Bytes(packed_choice_effect_step_offsets) +
         Bytes(packed_choice_step_program_offsets) +
         Bytes(packed_choice_step_commits) +
         Bytes(packed_choice_program_op_offsets) +
         Bytes(packed_choice_op_kinds) + Bytes(packed_choice_op_specs) +
         Bytes(packed_choice_op_fields) +
         Bytes(ordinary_label_codes) + Bytes(all_edge_label_offsets) +
         Bytes(all_edge_label_ids) + Bytes(special_token_ids) +
         Bytes(sampling_member_offsets) + Bytes(sampling_label_membership_ids) +
         Bytes(sampling_member_tokens) + Bytes(sampling_exclusion_positions) +
         Bytes(sampling_exclusion_offsets) + Bytes(sampling_label_exclusion_ids);
}

bool RerootableSchemaSnapshot::Validate() const {
  if (!support_geometry.empty() || !edge_predicate_ids.empty() || !support_rows.empty() || !support_class_ids.empty()) {
    if (!HasSupportPredicates() || class_override_offsets.empty() ||
        support_geometry[0] == 0 ||
        support_class_ids.size() != class_override_offsets.size() - 1 + special_token_ids.size() ||
        std::any_of(support_class_ids.begin(), support_class_ids.end(),
                    [&](auto id) { return id >= support_geometry[0]; }) ||
        edge_predicate_ids.size() != edge_target_core_ids.size() ||
        support_rows.size() != static_cast<std::size_t>(support_geometry[0]) *
                                   ((static_cast<std::size_t>(support_geometry[1]) + 7) / 8) ||
        std::any_of(edge_predicate_ids.begin(), edge_predicate_ids.end(),
                    [&](auto id) { return id >= support_geometry[1]; })) return false;
  }
  if (!execution_columns[31].empty()) {
    // ABI/bounds checks at schema admission, never per BLOCK or FORWARD.
    // No content digest or reconstruction of Python recipes.
    if (execution_columns[31].size() != 8 * sizeof(std::int64_t)) return false;
    for (std::size_t i = 0; i < execution_columns.size(); ++i) {
      const std::size_t width = (i == 20 || i == 32 || i == 34 || i == 35) ? 4 :
          (i == 33 || i == 36 || i == 37 || i == 38) ? 1 : 8;
      if (execution_columns[i].size() % width != 0) return false;
    }
    const auto at = [&](std::size_t column, std::size_t i) {
      std::int64_t value;
      std::memcpy(&value, execution_columns[column].data() + i * sizeof(value), sizeof(value));
      return value;
    };
    const auto csr = [&](std::size_t offsets, std::size_t values, std::size_t width = 8) {
      const auto count = execution_columns[offsets].size() / 8;
      if (!count || at(offsets, 0) != 0 || at(offsets, count - 1) !=
          static_cast<std::int64_t>(execution_columns[values].size() / width)) return false;
      for (std::size_t i = 1; i < count; ++i) if (at(offsets, i) < at(offsets, i - 1)) return false;
      return true;
    };
    bool exclusions_valid = csr(19, 20, 4);
    if (exclusion_dictionary) {
      exclusions_valid = execution_columns[20].empty() &&
          execution_columns[19].size() == (execution_exclusion_rows.size() + 1) * 8 && at(19, 0) == 0;
      for (std::size_t row = 0; exclusions_valid && row < execution_exclusion_rows.size(); ++row) {
        const auto id = execution_exclusion_rows[row];
        exclusions_valid = id + std::size_t{1} < ExclusionOffsets().size() &&
            at(19, row + 1) - at(19, row) == ExclusionOffsets()[id + 1] - ExclusionOffsets()[id];
      }
    }
    if (!csr(16, 18) || !exclusions_valid || !csr(4, 5) ||
        execution_columns[16].size() != execution_columns[17].size() + 8 ||
        execution_columns[22].size() % 16 || execution_columns[24].size() % 16 ||
        execution_columns[28].size() % 24 || execution_columns[29].size() % 24 ||
        execution_columns[30].size() % 24 || execution_columns[39].size() != 16 ||
        at(39, 0) != 0 || at(39, 1) != static_cast<std::int64_t>(ordinary_token_ids.size())) return false;
  } else {
    for (const auto& column : execution_columns) if (!column.empty()) return false;
  }
  if (!kernel_columns[0].empty()) {
    if (edge_offsets.empty() || all_edge_label_offsets.empty()) return false;
    const auto cores = edge_offsets.size() - 1;
    const auto specs = kernel_columns[3].size();
    if (kernel_columns[0].size() != cores || kernel_columns[1].size() != cores ||
        kernel_columns[2].size() != kernel_label_kinds.size() ||
        all_edge_label_offsets.back() != kernel_label_kinds.size() ||
        kernel_columns[4].size() != specs || kernel_columns[5].size() != specs + 1 ||
        kernel_columns[5].front() != 0 || kernel_columns[5].back() != kernel_columns[6].size() ||
        !std::is_sorted(kernel_columns[5].begin(), kernel_columns[5].end()) ||
        kernel_columns[7].size() != specs * 2 + 1 || kernel_columns[7].front() != 0 ||
        kernel_columns[7].back() != semantic_text.size() ||
        !std::is_sorted(kernel_columns[7].begin(), kernel_columns[7].end()) ||
        kernel_columns[8].size() != continuation_kinds.size()) return false;
    for (auto p : kernel_columns[0]) if (p >= partition_defaults.size()) return false;
    for (auto k : kernel_label_kinds) if (k > 1) return false;
  }
  if (!replay_semantics[0].empty()) {
    const auto& offsets = replay_semantics[0];
    const auto& choices = replay_semantics[1];
    if (offsets.size() != edge_target_core_ids.size() + 1 || offsets.front() != 0 ||
        offsets.back() != choices.size() || !std::is_sorted(offsets.begin(), offsets.end()) ||
        replay_semantics[2].size() != choices.size() || replay_semantics[3].size() != choices.size()) return false;
    for (auto choice : choices) if (choice >= semantic_enum_flags.size()) return false;
    for (auto flag : semantic_enum_flags) if (flag > 1) return false;
  } else if (!replay_semantics[1].empty() || !replay_semantics[2].empty() ||
             !replay_semantics[3].empty() || !semantic_enum_flags.empty()) return false;
  if (!runtime_metadata.empty()) {
    if (edge_offsets.empty() || runtime_metadata.size() != edge_offsets.size() + 3 ||
        scalar_edge_flags.size() != 2 * edge_target_core_ids.size()) return false;
    const auto cores = edge_offsets.size() - 1;
    if (runtime_metadata[0] >= cores || runtime_metadata[2] >= cores ||
        !(runtime_metadata[4 + runtime_metadata[2]] & 8)) return false;
    for (std::size_t i = 4; i < runtime_metadata.size(); ++i)
      if (runtime_metadata[i] > 31) return false;
    for (auto flag : scalar_edge_flags) if (flag > 1) return false;
  } else if (!scalar_edge_flags.empty()) return false;
  if (has_weighted_metadata) {
    if (!has_sampling_labels || edge_offsets.empty() || edge_offsets.front() != 0 ||
        edge_offsets.back() != edge_target_core_ids.size() ||
        !std::is_sorted(edge_offsets.begin(), edge_offsets.end())) return false;
    const auto& w = weighted_columns;
    const auto monotonic = [](const auto& a, std::size_t end) {
      return !a.empty() && a.front() == 0 && a.back() == static_cast<std::int64_t>(end) &&
          std::is_sorted(a.begin(), a.end());
    };
    const std::size_t labels = ordinary_label_codes.size() + special_token_ids.size();
    if (w[1].size() != w[2].size() || w[1].size() != w[3].size() ||
        !monotonic(w[5], w[6].size()) || w[7].size() + 1 != edge_offsets.size() ||
        w[8].size() != edge_target_core_ids.size() + 1 || !monotonic(w[8], w[9].size()) ||
        w[9].size() != w[10].size() || w[9].size() != w[11].size() || w[9].size() != w[12].size() ||
        w[13].size() != w[4].size() || !std::is_sorted(w[3].begin(), w[3].end())) return false;
    std::vector<bool> seen_rows(w[4].size(), false); // SCHEMA setup only.
    for (std::size_t i = 0; i < w[13].size(); ++i) {
      const auto row = w[13][i];
      if (row < 0 || static_cast<std::uint64_t>(row) >= w[4].size() || seen_rows[row]) return false;
      seen_rows[row] = true;
      if (i && (w[4][w[13][i - 1]] > w[4][row] ||
          (w[4][w[13][i - 1]] == w[4][row] && w[13][i - 1] >= row))) return false;
    }
    for (std::size_t c = 0; c < 3; ++c)
      for (auto id : w[c]) if (id < -1 || (id >= 0 && static_cast<std::uint64_t>(id) >= labels)) return false;
    for (auto row : w[3]) if (row < 0 || static_cast<std::uint64_t>(row) >= w[4].size()) return false;
    for (auto member : w[4]) if (member < 0 || static_cast<std::uint64_t>(member) + 1 >= w[5].size()) return false;
    for (auto token : w[6]) if (token < 0 || token > UINT32_MAX) return false;
    std::unordered_set<std::int64_t> event_sources;
    for (std::size_t core = 0; core < w[7].size(); ++core) {
      if (w[7][core] < 0) return false;
      for (std::uint32_t edge = edge_offsets[core]; edge < edge_offsets[core + 1]; ++edge) {
        if (edge + 1 >= w[8].size()) return false;
        event_sources.clear();
        for (auto i = w[8][edge]; i < w[8][edge + 1]; ++i) {
          if (w[9][i] < 0 || w[9][i] >= w[7][core] || w[10][i] < 0 ||
              w[10][i] >= w[12][i] || w[11][i] < 0) return false;
          if (!event_sources.insert(w[9][i]).second) return false;
        }
      }
    }
  } else {
    for (const auto& column : weighted_columns) if (!column.empty()) return false;
  }
  if (has_sampling_labels) {
    // SCHEMA admission only: temporary scratch avoids rescanning shared rows.
    std::vector<std::uint8_t> checked_rows(ExclusionOffsets().size());
    if (sampling_label_membership_ids.size() != ordinary_label_codes.size() ||
        !planner::ValidateOrderedSamplingLabels(
            SamplingLabels(), {checked_rows.data(), checked_rows.size()})) return false;
  }
  if (!has_sampling_labels && (!sampling_member_offsets.empty() ||
      !sampling_label_membership_ids.empty() || !sampling_member_tokens.empty() ||
      !sampling_exclusion_positions.empty() || !sampling_exclusion_offsets.empty() ||
      !sampling_label_exclusion_ids.empty())) return false;
  const bool program_absent = state_core_ids.empty() &&
      state_continuation_ids.empty() && edge_offsets.empty() &&
      edge_target_core_ids.empty() && edge_continuation_program_ids.empty() &&
      edge_choice_effect_ids.empty() && continuation_kinds.empty() &&
      continuation_source_counts.empty() && continuation_guard_offsets.empty() &&
      continuation_guard_words.empty() && continuation_constants.empty() &&
      continuation_table_offsets.empty() && continuation_table.empty() &&
      packed_choice_effect_step_offsets.empty() &&
      packed_choice_step_program_offsets.empty() &&
      packed_choice_step_commits.empty() &&
      packed_choice_program_op_offsets.empty() &&
      packed_choice_op_kinds.empty() && packed_choice_op_specs.empty() &&
      packed_choice_op_fields.empty();
  const std::size_t packed_choice_step_count =
      packed_choice_step_commits.size();
  const std::size_t packed_choice_program_count =
      packed_choice_program_op_offsets.empty()
          ? 0
          : packed_choice_program_op_offsets.size() - 1;
  const std::size_t packed_choice_op_count = packed_choice_op_kinds.size();
  const bool packed_choice_valid =
      OrderedOffsets(packed_choice_effect_step_offsets,
                     packed_choice_step_count) &&
      OrderedOffsets(packed_choice_step_program_offsets,
                     packed_choice_program_count) &&
      OrderedOffsets(packed_choice_program_op_offsets,
                     packed_choice_op_count) &&
      packed_choice_op_specs.size() == packed_choice_op_count &&
      packed_choice_op_fields.size() == packed_choice_op_count &&
      std::all_of(packed_choice_op_kinds.begin(),
                  packed_choice_op_kinds.end(),
                  [](std::uint8_t kind) { return kind <= 3; }) &&
      std::all_of(packed_choice_op_specs.begin(),
                  packed_choice_op_specs.end(),
                  [&](std::uint32_t spec) {
                    return spec < spec_field_counts.size();
                  }) &&
      std::all_of(edge_choice_effect_ids.begin(),
                  edge_choice_effect_ids.end(), [&](std::int32_t effect) {
                    return effect >= -1 &&
                           (effect < 0 ||
                            static_cast<std::size_t>(effect) + 1 <
                                packed_choice_effect_step_offsets.size());
                  }) &&
      [&]() {
        for (std::size_t op = 0; op < packed_choice_op_count; ++op) {
          const std::uint8_t kind = packed_choice_op_kinds[op];
          const std::uint32_t spec = packed_choice_op_specs[op];
          if ((kind == 1 || kind == 2) &&
              (packed_choice_op_fields[op] < 0 ||
               static_cast<std::uint32_t>(packed_choice_op_fields[op]) >=
                   spec_field_counts[spec]))
            return false;
        }
        for (std::size_t step = 0; step < packed_choice_step_count; ++step) {
          const std::uint32_t count =
              packed_choice_step_program_offsets[step + 1] -
              packed_choice_step_program_offsets[step];
          if (count == 0 ||
              (packed_choice_step_commits[step] != 0 && count != 1))
            return false;
        }
        return true;
      }();
  const bool program_valid = program_absent ||
      (state_core_ids.size() == row_offsets.size() - 1 &&
       state_continuation_ids.size() == state_core_ids.size() &&
       edge_offsets.size() >= 2 && edge_offsets.front() == 0 &&
       edge_offsets.back() == edge_target_core_ids.size() &&
       edge_continuation_program_ids.size() == edge_target_core_ids.size() &&
       edge_choice_effect_ids.size() == edge_target_core_ids.size() &&
       continuation_kinds.size() == continuation_source_counts.size() &&
       continuation_constants.size() == continuation_kinds.size() &&
       continuation_guard_offsets.size() == continuation_kinds.size() + 1 &&
       continuation_table_offsets.size() == continuation_kinds.size() + 1 &&
       continuation_guard_offsets.front() == 0 &&
       continuation_table_offsets.front() == 0 &&
       static_cast<std::size_t>(continuation_guard_offsets.back()) ==
           continuation_guard_words.size() &&
       static_cast<std::size_t>(continuation_table_offsets.back()) ==
           continuation_table.size() && packed_choice_valid &&
       [&]() {
         const std::size_t core_count = edge_offsets.size() - 1;
         if (core_count == 0 ||
             !std::is_sorted(edge_offsets.begin(), edge_offsets.end()))
           return false;
         for (std::size_t row = 0; row < state_core_ids.size(); ++row) {
           if (state_core_ids[row] >= core_count ||
               (row != 0 &&
                (state_core_ids[row - 1] > state_core_ids[row] ||
                 (state_core_ids[row - 1] == state_core_ids[row] &&
                  state_continuation_ids[row - 1] >=
                      state_continuation_ids[row]))))
             return false;
         }
         for (std::size_t edge = 0; edge < edge_target_core_ids.size();
              ++edge) {
           if (edge_target_core_ids[edge] >= core_count ||
               edge_continuation_program_ids[edge] >=
                   continuation_kinds.size())
             return false;
         }
         return true;
       }());
  const bool reduction_absent = ordinary_label_codes.empty() &&
      all_edge_label_offsets.empty() && all_edge_label_ids.empty() &&
      special_token_ids.empty();
  const bool reduction_valid = reduction_absent ||
      (!program_absent && all_edge_label_offsets.size() ==
                              edge_target_core_ids.size() + 1 &&
       all_edge_label_offsets.front() == 0 &&
       all_edge_label_offsets.back() == all_edge_label_ids.size() &&
       std::is_sorted(all_edge_label_offsets.begin(),
                      all_edge_label_offsets.end()) &&
       std::adjacent_find(ordinary_label_codes.begin(),
                          ordinary_label_codes.end(),
                          std::greater_equal<std::uint64_t>()) ==
           ordinary_label_codes.end() &&
       std::adjacent_find(special_token_ids.begin(), special_token_ids.end(),
                          std::greater_equal<std::uint32_t>()) ==
           special_token_ids.end() &&
       std::all_of(all_edge_label_ids.begin(), all_edge_label_ids.end(),
                   [&](std::int64_t label) {
                     return label >= 0 &&
                            static_cast<std::uint64_t>(label) <
                                ordinary_label_codes.size() +
                                    special_token_ids.size();
                   }));
  return choice_frontier::ValidateRerootableTopology(TopologyView()) ==
             choice_frontier::Status::kOk &&
         planner::ValidateSnapshot(ClassifierView()) == planner::Status::kOk &&
         program_valid && reduction_valid;
}

struct PersistentPlannerService::Slot {
  struct ApplicationRun { std::uint32_t first, count, group; };
  struct RowResolution {
    std::uint64_t key = 0;
    std::int32_t row = -1;
    std::uint32_t epoch = 0;
  };
  // Refers only to already-emitted immutable S/T spans in this ticket. The
  // originating edge is NOT merged: each edge still emits its own group.
  struct TransitionResolution {
    std::uint32_t source_row = 0, target_core = 0, continuation = 0;
    std::int32_t effect = -1;
    std::uint32_t first = 0, count = 0, epoch = 0;
  };
  struct EffectResolution {
    std::uint64_t key = 0;
    std::uint32_t target = 0;
    std::uint32_t epoch = 0;
    bool valid = false;
  };
  struct BoundEffectTemplate {
    std::uint32_t effect = 0, epoch = 0;
    std::uint64_t known = 0, valid = 0;
    std::array<std::uint32_t, 64> targets{};
  };
  struct RowRecipe { std::uint32_t source, target, count; };
  struct RowRecipeMemo {
    std::uint32_t source = 0, target = 0, first = 0, count = 0, applications = 0, epoch = 0;
    std::int32_t effect = -1;
  };
  struct SamplingRun { std::size_t first, count; };
  struct ParallelEdge {
    std::uint32_t core = 0, edge = 0;
    std::uint32_t applications = 0, ranges = 0, first = 0, range_first = 0;
    std::int32_t group = -1;
    std::uint32_t retained_first = 0;
    bool retained = false;
  };
  explicit Slot(const RerootableSchemaSnapshot& snapshot,
                const ServiceCapacities& capacities)
      : registry_specs(capacities.environment_capacity),
        registry_masks(capacities.environment_capacity),
        registry_parents(capacities.environment_capacity),
        registry_depths(capacities.environment_capacity),
        ticket_registry_input_specs(capacities.environment_capacity),
        ticket_registry_input_masks(capacities.environment_capacity),
        ticket_registry_input_parents(capacities.environment_capacity),
        ticket_registry_input_depths(capacities.environment_capacity),
        scratch_specs(capacities.environment_capacity),
        scratch_masks(capacities.environment_capacity),
        scratch_parents(capacities.environment_capacity),
        scratch_depths(capacities.environment_capacity),
        resolver_hash_indices(GroupHashCapacity(capacities.environment_capacity)),
        resolver_hash_stamps(resolver_hash_indices.size()),
        effect_resolutions(std::min<std::size_t>(65536,
            GroupHashCapacity(capacities.environment_capacity))),
        continuation_resolutions(effect_resolutions.size()),
        row_resolutions(effect_resolutions.size()),
        transition_resolutions(effect_resolutions.size()),
        bound_effect_templates(snapshot.application_template_offsets.empty() ? 0 : 256),
        row_recipe_memos(snapshot.application_template_offsets.empty() ? 0 : 32768),
        row_recipes(snapshot.application_template_offsets.empty() ? 0 : std::min<std::size_t>(capacities.application_capacity, 262144)),
        schema_core_row_offsets(snapshot.edge_offsets.size()),
        frontier_effects(effect_resolutions.size()),
        frontier_programs(effect_resolutions.size()),
        frontier_effect_row((capacities.environment_capacity + 63) / 64),
        frontier_hashes(snapshot.row_offsets.size() - 1),
        frontier_counts(frontier_hashes.size()),
        frontier_widths(frontier_hashes.size()),
        following_stamps(frontier_hashes.size()),
        following_widths(frontier_hashes.size()),
        reachable_stamps(frontier_hashes.size()),
        union_sources(std::min<std::size_t>(frontier_hashes.size(), 1024)),
        union_plain(std::min<std::size_t>(frontier_hashes.size(), 4096)),
        union_pair_stamps(snapshot.union_pairs.size()),
        union_chunk_stamps(snapshot.union_chunk_offsets.empty() ? 0 : snapshot.union_chunk_offsets.size() - 1),
        union_choices(std::min<std::size_t>(snapshot.transition_targets.size(), 65536)),
        reachable_words((snapshot.row_offsets.size() - 1) *
                        ((capacities.environment_capacity + 63) / 64)),
        frontier_words(reachable_words.size()),
        following_words(reachable_words.size()),
        compact_reachable(reachable_words.size()),
        compact_productive(reachable_words.size()),
        frontier_order(snapshot.row_offsets.size() - 1),
        following_order(frontier_order.size()),
        next_order(frontier_order.size()),
        group_representatives(frontier_order.size()),
        group_heads(frontier_order.size()),
        group_tails(frontier_order.size()),
        next_group_source(frontier_order.size()),
        target_stamps(frontier_order.size()),
        plain_targets(frontier_order.size()),
        choice_targets(snapshot.transition_targets.size()),
        touched_rows(frontier_order.size()),
        touched_row_stamps(frontier_order.size()),
        group_hash_groups(GroupHashCapacity(frontier_order.size())),
        group_hash_stamps(group_hash_groups.size()),
        registry_hash_indices(
            GroupHashCapacity(capacities.environment_capacity)),
        registry_hash_stamps(registry_hash_indices.size()),
        dynamic_registry_hash_buckets(capacities.environment_capacity),
        active_rows(frontier_order.size()),
        frontier_cells(capacities.horizon_capacity + 1),
        public_group_edges(capacities.group_capacity),
        active_global_labels(capacities.total_label_capacity),
        group_label_lengths(capacities.group_capacity),
        sampling_group_offsets(capacities.group_capacity + 1),
        sampling_runs(std::min<std::size_t>(capacities.group_capacity, 4096)),
        token_ids(capacities.token_capacity),
        special_token_ids(capacities.special_token_capacity),
        token_class_ids(capacities.token_capacity),
        cell_environments(capacities.cell_capacity),
        active_row_lookup(snapshot.row_offsets.size() - 1),
        cell_word_ranks(compact_reachable.size()),
        core_offsets(snapshot.edge_offsets.empty()
                         ? 0
                         : snapshot.edge_offsets.size()),
        replay_edge_application_offsets(snapshot.edge_target_core_ids.size() + 1),
        replay_edge_groups(snapshot.edge_target_core_ids.size()),
        core_active_row_offsets(snapshot.edge_offsets.size()),
        active_row_cell_offsets(snapshot.row_offsets.size()),
        active_cores(snapshot.edge_offsets.empty()
                         ? 0
                         : snapshot.edge_offsets.size() - 1),
        application_sources(capacities.application_capacity),
        application_targets(capacities.application_capacity),
        application_runs(std::min(capacities.application_capacity, capacities.group_capacity)),
        application_ranges(std::min(capacities.application_capacity / 3,
            capacities.group_capacity <= SIZE_MAX / 2 ? capacities.group_capacity * 2 : SIZE_MAX)),
        device_application_groups(capacities.application_capacity),
        device_group_original_ids(capacities.group_capacity),
        device_group_predicate_ids(snapshot.HasSupportPredicates() ? capacities.group_capacity : 0),
        terminal_cells(capacities.cell_capacity),
        global_label_to_compact(snapshot.ordinary_label_codes.size() +
                                snapshot.special_token_ids.size()),
        global_label_stamps(global_label_to_compact.size()),
        global_label_words((global_label_to_compact.size() + 63) / 64),
        global_label_word_stamps(global_label_words.size()),
        touched_label_words(global_label_words.size()) {
    schema = &snapshot;
    elastic_topology = capacities.elastic_topology;
    application_capacity = elastic_topology ? UINT32_MAX : capacities.application_capacity;
    if (snapshot.has_weighted_metadata) {
      semantic_core_max_events.resize(snapshot.edge_offsets.size() - 1);
      semantic_core_plans.resize(snapshot.edge_offsets.size() - 1);
      const auto& events = snapshot.weighted_columns[8];
      for (std::size_t c = 0; c < semantic_core_max_events.size(); ++c)
        for (auto e = snapshot.edge_offsets[c]; e < snapshot.edge_offsets[c + 1]; ++e)
          semantic_core_max_events[c] = std::max<std::uint32_t>(semantic_core_max_events[c], events[e + 1] - events[e]);
    }
    std::size_t schema_row = 0;
    for (std::size_t core = 0; core < schema_core_row_offsets.size(); ++core) {
      while (schema_row < snapshot.state_core_ids.size() &&
             snapshot.state_core_ids[schema_row] < core) ++schema_row;
      schema_core_row_offsets[core] = static_cast<std::uint32_t>(schema_row);
    }
    if (!snapshot.HasSupportPredicates()) AllocateClassifierScratch(snapshot, capacities);
    // All vector-backed matrix and stamp storage is value-initialized here.
    // Publish that known-zero stride to the reusable core state so the first
    // ticket does not clear the three full R x W matrices and stamp tables a
    // second time.
    topology_state.matrix_word_stride =
        (capacities.environment_capacity + 63) / 64;
    topology_state.matrix_live_word_count =
        (snapshot.registry_specs.size() + 63) / 64;
    const auto topology = snapshot.TopologyView();
    std::size_t prefix_resident_bytes = 0;
    bool prefix_admitted = false;
    const auto admission_status =
        choice_frontier::EvaluateRerootableTopologyRegistryPrefixAdmission(
            topology, kPersistentRegistryPrefixResidentCapBytes,
            &prefix_resident_bytes, &prefix_admitted);
    if (admission_status == choice_frontier::Status::kOk &&
        prefix_admitted) {
      const auto prefix_status =
          choice_frontier::PrepareRerootableTopologyRegistryPrefixTrusted(
              topology, &snapshot,
              {registry_specs.data(), registry_specs.size()},
              {registry_masks.data(), registry_masks.size()},
              {registry_parents.data(), registry_parents.size()},
              {registry_depths.data(), registry_depths.size()},
              &topology_state);
      if (prefix_status != choice_frontier::Status::kOk) {
        throw std::invalid_argument(
            "invalid persistent planner registry prefix capacity");
      }
      registry_prefix_admitted = true;
      registry_prefix_prepared = true;
    }
  }


  bool elastic_topology = false;
  std::size_t application_capacity = 0;

  void GrowTopology(std::size_t environments) {
    const auto rows = frontier_order.size();
    if (environments > UINT32_MAX || environments > SIZE_MAX - 63)
      throw std::overflow_error("native topology registry integer overflow");
    const auto words = (environments + 63) / 64;
    if (rows && words > SIZE_MAX / rows)
      throw std::overflow_error("native topology matrix integer overflow");
    const auto matrix_words = rows * words;
    registry_specs.resize(environments); registry_masks.resize(environments);
    registry_parents.resize(environments); registry_depths.resize(environments);
    ticket_registry_input_specs.resize(environments);
    ticket_registry_input_masks.resize(environments);
    ticket_registry_input_parents.resize(environments);
    ticket_registry_input_depths.resize(environments);
    scratch_specs.resize(environments); scratch_masks.resize(environments);
    scratch_parents.resize(environments); scratch_depths.resize(environments);
    resolver_hash_indices.assign(GroupHashCapacity(environments), 0);
    resolver_hash_stamps.assign(resolver_hash_indices.size(), 0);
    resolver_hash_epoch = 0;
    registry_hash_indices.assign(GroupHashCapacity(environments), 0);
    registry_hash_stamps.assign(registry_hash_indices.size(), 0);
    dynamic_registry_hash_buckets.assign(environments, 0);
    reachable_words.assign(matrix_words, 0); frontier_words.assign(matrix_words, 0);
    following_words.assign(matrix_words, 0); compact_reachable.assign(matrix_words, 0);
    compact_productive.assign(matrix_words, 0); cell_word_ranks.resize(matrix_words);
    frontier_effect_row.assign(words, 0);
    const auto clear = [](auto& vector) {
      std::fill(vector.begin(), vector.end(), typename std::decay_t<decltype(vector)>::value_type{});
    };
    clear(frontier_effects); clear(frontier_programs); clear(frontier_hashes);
    clear(frontier_counts); clear(frontier_widths); clear(following_stamps);
    clear(following_widths); clear(reachable_stamps); clear(target_stamps);
    clear(touched_row_stamps); clear(group_hash_stamps);
    clear(union_pair_stamps); clear(union_chunk_stamps); union_pair_epoch = 0;
    frontier_optimization = {}; topology_state = {};
    registry_prefix_prepared = false;
  }

  void EnsureApplicationStorage(std::size_t required) {
    if (required <= application_sources.size()) return;
    if (!elastic_topology || required > UINT32_MAX)
      throw std::overflow_error("native application descriptor integer overflow");
    const auto capacity = std::min<std::size_t>(UINT32_MAX,
        std::max(required, application_sources.size() * 2));
    application_sources.resize(capacity); application_targets.resize(capacity);
    device_application_groups.resize(capacity);
    if (!application_groups.empty()) application_groups.resize(capacity);
  }

  std::atomic<TicketStatus> status{TicketStatus::kFree};
  std::atomic<bool> cancel_requested{false};
  std::uint64_t request_identity = 0;
  std::uint64_t generation = 0;
  std::uint64_t start_state = 0;
  std::uint32_t start_row = 0;
  std::uint32_t start_environment = 0;
  std::uint32_t horizon = 0;
  bool has_terminal_coordinate = false;
  std::uint32_t terminal_row = 0;
  std::uint32_t terminal_environment = 0;
  std::size_t ticket_registry_count = 0;
  std::size_t active_code_count = 0;
  std::size_t edge_label_count = 0;
  std::size_t group_count = 0;
  std::size_t total_label_count = 0;
  std::size_t token_count = 0;
  std::size_t special_token_count = 0;
  std::size_t ordinary_label_count = 0;
  bool derive_classifier_from_snapshot = false;
  bool require_sampling = true;
  bool require_semantic = false;
  std::vector<std::uint32_t> semantic_core_max_events;
  struct SemanticCorePlan {
    std::uint32_t core, first_group, first_event;
    std::int64_t first_cell, cells, occurrence, choices;
  };
  std::vector<SemanticCorePlan> semantic_core_plans;
  bool semantic_plan_ready = false;
  std::size_t semantic_transfer_begin = 0, semantic_transfer_end = 0;
  std::uint64_t worker_nanoseconds = 0;
  std::uint64_t terminal_monotonic_nanoseconds = 0;
  std::uint64_t candidate_application_count = 0;
  std::uint64_t visited_application_count = 0;
  std::array<std::uint64_t, 6> phase_nanoseconds{};
  bool diagnostics_enabled = false;
  planner_diagnostics::Record diagnostics;
  planner_diagnostics::Record* Diagnostics() {
    return diagnostics_enabled ? &diagnostics : nullptr;
  }
  std::uint32_t error_domain = 0;
  std::uint32_t error_code = 0;
  choice_frontier::RerootableTopologyOutput topology_output;
  std::atomic<bool> topology_ready{false};
  std::uint8_t* transfer_data = nullptr;
  std::size_t transfer_capacity = 0;
  TransferGrowth transfer_growth;
  NativeTransferLayout transfer_layout;
  bool transfer_leased = false;
  bool classifier_in_transfer = false;

  std::vector<std::uint32_t> registry_specs;
  std::vector<std::uint32_t> registry_masks;
  std::vector<std::uint32_t> registry_parents;
  std::vector<std::uint32_t> registry_depths;
  std::vector<std::uint32_t> ticket_registry_input_specs;
  std::vector<std::uint32_t> ticket_registry_input_masks;
  std::vector<std::uint32_t> ticket_registry_input_parents;
  std::vector<std::uint32_t> ticket_registry_input_depths;
  std::vector<std::uint32_t> scratch_specs;
  std::vector<std::uint32_t> scratch_masks;
  std::vector<std::uint32_t> scratch_parents;
  std::vector<std::uint32_t> scratch_depths;
  std::vector<std::uint32_t> resolver_hash_indices, resolver_hash_stamps;
  std::uint32_t resolver_hash_epoch = 0;
  std::vector<EffectResolution> effect_resolutions;
  std::vector<EffectResolution> continuation_resolutions;
  std::vector<RowResolution> row_resolutions;
  std::vector<TransitionResolution> transition_resolutions;
  // Bound only to the current ticket registry, lazily by actually encountered
  // source environments. No all-environment cold expansion or cross-ticket reuse.
  std::vector<BoundEffectTemplate> bound_effect_templates;
  std::vector<RowRecipeMemo> row_recipe_memos;
  std::vector<RowRecipe> row_recipes;
  std::vector<ParallelEdge> parallel_edges;
  std::vector<RowRecipe> parallel_runs;
  std::vector<std::size_t> parallel_core_group_offsets;
  std::vector<std::int32_t> parallel_effect_offsets, parallel_effect_targets;
  std::vector<std::uint64_t> parallel_effect_needed, parallel_effect_rows;
  std::vector<FaDecodeGpuEdge> gpu_edges;
  std::vector<FaDecodeGpuEdgeResult> gpu_results;
  std::size_t row_recipe_count = 0;
  std::vector<std::uint32_t> schema_core_row_offsets;
  std::vector<choice_frontier::EffectMemoEntry> frontier_effects, frontier_programs;
  std::vector<std::uint64_t> frontier_effect_row, frontier_hashes, frontier_counts;
  std::vector<std::uint32_t> frontier_widths, following_stamps;
  std::vector<std::uint32_t> following_widths, reachable_stamps, union_sources, union_plain;
  std::vector<std::uint32_t> union_pair_stamps;
  std::vector<std::uint32_t> union_chunk_stamps;
  std::uint32_t union_pair_epoch = 0;
  std::vector<std::uint64_t> union_choices;
  choice_frontier::FrontierOptimizationWorkspace frontier_optimization;
  std::vector<std::uint32_t> state_batch_storage;
  std::vector<choice_frontier::StateBatchQuery> state_batch_queries;
  choice_frontier::StateBatchWorkspace state_batch;
  std::uint32_t effect_resolution_epoch = 0;
  std::vector<std::uint64_t> reachable_words;
  std::vector<std::uint64_t> frontier_words;
  std::vector<std::uint64_t> following_words;
  std::vector<std::uint64_t> compact_reachable;
  std::vector<std::uint64_t> compact_productive;
  std::vector<std::uint32_t> frontier_order;
  std::vector<std::uint32_t> following_order;
  std::vector<std::uint32_t> next_order;
  std::vector<std::uint32_t> group_representatives;
  std::vector<std::uint32_t> group_heads;
  std::vector<std::uint32_t> group_tails;
  std::vector<std::uint32_t> next_group_source;
  std::vector<std::uint32_t> target_stamps;
  std::vector<std::uint32_t> plain_targets;
  std::vector<std::uint64_t> choice_targets;
  std::vector<std::uint64_t> parallel_sort_scratch;
  std::vector<std::uint32_t> touched_rows;
  std::vector<std::uint32_t> touched_row_stamps;
  std::vector<std::uint32_t> group_hash_groups;
  std::vector<std::uint32_t> group_hash_stamps;
  std::vector<std::uint32_t> registry_hash_indices;
  std::vector<std::uint32_t> registry_hash_stamps;
  std::vector<std::uint32_t> dynamic_registry_hash_buckets;
  choice_frontier::RerootableTopologyState topology_state;
  bool registry_prefix_admitted = false;
  bool registry_prefix_prepared = false;
  std::vector<std::uint32_t> active_rows;
  std::vector<std::uint64_t> frontier_cells;

  std::vector<std::uint64_t> active_codes;
  std::vector<std::int64_t> edge_label_ids;
  std::vector<std::uint32_t> public_group_edges;
  std::vector<std::int64_t> active_global_labels;
  std::vector<std::int64_t> group_label_lengths;
  std::vector<std::int64_t> sampling_group_offsets;
  std::vector<SamplingRun> sampling_runs;
  std::size_t sampling_run_count = 0;
  bool sampling_runs_available = false;
  std::vector<std::int32_t> default_labels;
  std::vector<std::int32_t> override_labels;
  std::vector<std::int64_t> classifier_group_offsets;
  std::vector<std::int32_t> classifier_group_ids;
  std::vector<std::uint32_t> classifier_group_weights;
  std::vector<std::uint64_t> label_counts;
  std::vector<std::int64_t> label_cursors;
  std::vector<std::uint32_t> token_ids;
  std::vector<std::uint32_t> special_token_ids;
  std::vector<std::uint8_t> class_packed_rows;
  std::vector<std::uint32_t> token_class_ids;
  std::size_t packed_class_count = 0;
  std::vector<std::uint8_t> classifier_base_row;
  std::vector<std::uint32_t> classifier_base_group_counts;
  std::vector<std::int32_t> classifier_group_deltas;
  std::vector<std::uint32_t> classifier_group_delta_stamps;
  std::vector<std::uint32_t> classifier_touched_groups;
  std::vector<std::int64_t> classifier_event_deltas;
  std::vector<std::uint32_t> classifier_event_stamps, classifier_touched_events;
  std::vector<std::uint32_t> classifier_ordinary_output_indices;
  std::vector<std::uint32_t> class_relocation, class_hash_slots;
  std::vector<std::uint64_t> class_hashes;
  std::vector<std::uint64_t> projected_event_pairs;
  std::vector<std::uint64_t> projected_event_keys, signature_pairs;
  std::vector<std::int64_t> previous_label_counts;
  std::vector<std::uint32_t> previous_touched_labels;
  std::vector<std::uint32_t> signature_slots, signature_offsets, signature_lengths;
  std::vector<std::uint64_t> signature_keys;
  std::vector<std::uint64_t> signature_pair_arena;
  std::vector<std::uint32_t> cell_environments;
  std::size_t CellRow(std::size_t cell) const {
    const auto end = active_row_cell_offsets.begin() + topology_output.active_count + 1;
    const auto row = std::upper_bound(active_row_cell_offsets.begin(), end, cell) - active_row_cell_offsets.begin() - 1;
    return active_rows[row];
  }
  // Epoch-tagged global row -> active row; per-word rank gives exact cells
  // without a hash/probe of (core, continuation, environment) per application.
  std::vector<std::uint64_t> active_row_lookup;
  std::vector<std::uint32_t> cell_word_ranks;
  std::vector<std::int64_t> core_offsets;
  std::vector<std::uint32_t> replay_edge_application_offsets;
  std::vector<std::int32_t> replay_edge_groups;
  std::vector<std::uint32_t> core_active_row_offsets;
  std::vector<std::uint32_t> active_row_cell_offsets;
  std::vector<std::uint32_t> active_cores;
  // Valid-only applications in edge/source order. Replay binary-searches
  // the edge's source range; no invalid Cartesian-product slots are kept.
  // CPU/GPU share source/target columns; only group namespaces differ.
  std::vector<std::int32_t> application_sources;
  std::vector<std::int32_t> application_targets;
  std::vector<ApplicationRun> application_runs;
  std::vector<FaDecodeApplicationRangeV1> application_ranges;
  std::size_t application_range_count = 0;
  bool ranged_applications = false, host_applications_ready = false;
  void ExpandApplicationRanges() {
    std::size_t required = 0;
    for (std::size_t i = 0; i < application_range_count; ++i)
      required = std::max(required, std::size_t{application_ranges[i].first} + application_ranges[i].count);
    EnsureApplicationStorage(required);
    if (host_applications_ready) return;
    for (std::size_t i = 0; i < application_range_count; ++i) {
      const auto& r = application_ranges[i];
      for (std::uint32_t k = 0; k < r.count; ++k) {
        application_sources[r.first + k] = static_cast<std::int32_t>(r.source + k);
        application_targets[r.first + k] = static_cast<std::int32_t>(r.target + k);
        device_application_groups[r.first + k] = static_cast<std::int32_t>(r.group);
      }
    }
    host_applications_ready = true;
  }
  void EmitApplicationRange(std::uint32_t first, std::uint32_t count,
                            std::uint32_t source, std::uint32_t target, std::uint32_t group) {
    if (!count) return;
    if (ranged_applications && application_range_count) {
      auto& r = application_ranges[application_range_count - 1];
      if (r.group == group && r.first + r.count == first &&
          r.source + r.count == source && r.target + r.count == target) {
        r.count += count; return;
      }
    }
    if (ranged_applications && application_range_count < application_ranges.size()) {
      application_ranges[application_range_count++] = {first, count, source, target, group};
      return;
    }
    if (ranged_applications) { ExpandApplicationRanges(); ranged_applications = false; }
    EnsureApplicationStorage(std::size_t{first} + count);
    for (std::uint32_t k = 0; k < count; ++k) {
      application_sources[first + k] = static_cast<std::int32_t>(source + k);
      application_targets[first + k] = static_cast<std::int32_t>(target + k);
      device_application_groups[first + k] = static_cast<std::int32_t>(group);
    }
  }
  std::size_t application_run_count = 0;
  bool deferred_applications = false, applications_in_transfer = false;
  bool support_prefix_initialized = false;
  const std::int32_t* ApplicationSources() const {
    return applications_in_transfer ? reinterpret_cast<const std::int32_t*>(transfer_data + transfer_layout.application_sources_offset) : application_sources.data();
  }
  const std::int32_t* ApplicationTargets() const {
    return applications_in_transfer ? reinterpret_cast<const std::int32_t*>(transfer_data + transfer_layout.application_targets_offset) : application_targets.data();
  }
  const std::int32_t* ApplicationDeviceGroups() const {
    return applications_in_transfer ? reinterpret_cast<const std::int32_t*>(transfer_data + transfer_layout.application_groups_offset) : device_application_groups.data();
  }
  std::vector<std::int32_t> application_groups;  // generic classifier only
  std::vector<std::int32_t> device_application_groups;
  std::vector<std::uint32_t> device_group_original_ids;
  std::vector<std::uint32_t> device_group_predicate_ids;
  const RerootableSchemaSnapshot* schema = nullptr;
  bool shared_predicates = false;
  bool classifier_scratch_ready = false;
  void AllocateClassifierScratch(const RerootableSchemaSnapshot& snapshot,
                                 const ServiceCapacities& capacities) {
    if (classifier_scratch_ready) return;
    edge_label_ids.resize(capacities.edge_label_capacity);
    global_label_last_group.resize(global_label_to_compact.size());
    application_groups.resize(capacities.application_capacity);
    default_labels.resize(snapshot.partition_defaults.size());
    override_labels.resize(snapshot.override_outcomes.size());
    classifier_group_offsets.resize(capacities.total_label_capacity + 1);
    classifier_group_ids.resize(capacities.edge_label_capacity);
    classifier_group_weights.resize(capacities.edge_label_capacity);
    label_counts.resize(capacities.total_label_capacity);
    label_cursors.resize(capacities.total_label_capacity);
    classifier_base_row.resize((capacities.group_capacity + 7) / 8);
    classifier_base_group_counts.resize(capacities.group_capacity);
    classifier_group_deltas.resize(capacities.group_capacity);
    classifier_group_delta_stamps.resize(capacities.group_capacity);
    classifier_touched_groups.resize(capacities.group_capacity);
    classifier_event_deltas.resize(std::max(snapshot.override_outcomes.size(), capacities.total_label_capacity));
    classifier_event_stamps.resize(classifier_event_deltas.size());
    classifier_touched_events.resize(classifier_event_deltas.size());
    class_relocation.resize(snapshot.class_override_offsets.size());
    class_hash_slots.resize(GroupHashCapacity(std::max<std::size_t>(1, snapshot.class_override_offsets.size())));
    class_hashes.resize(snapshot.class_override_offsets.size());
    projected_event_pairs.resize(snapshot.override_outcomes.size());
    projected_event_keys.resize(snapshot.override_outcomes.size());
    signature_pairs.resize(snapshot.partition_defaults.size());
    previous_label_counts.resize(capacities.total_label_capacity);
    previous_touched_labels.resize(capacities.total_label_capacity);
    signature_slots.resize(class_hash_slots.size());
    signature_offsets.resize(class_relocation.size());
    signature_lengths.resize(class_relocation.size());
    signature_keys.resize(class_relocation.size());
    signature_pair_arena.resize(std::min<std::size_t>(snapshot.class_override_ids.size(),
            (64ULL * 1024 * 1024) / sizeof(std::uint64_t)));
    classifier_scratch_ready = true;
  }
  std::vector<std::uint8_t> terminal_cells;
  std::size_t classifier_edge_label_count = 0;

  std::size_t ClassifierGroupCount() const {
    return derive_classifier_from_snapshot ? device_group_count : group_count;
  }
  const std::uint8_t* ClassifierRowsData() const {
    if (shared_predicates) return schema->support_rows.data();
    return classifier_in_transfer
        ? transfer_data + transfer_layout.packed_rows_offset
        : class_packed_rows.data();
  }
  std::size_t ClassifierEdgeLabelCount() const {
    if (shared_predicates) return 0;
    return derive_classifier_from_snapshot ? classifier_edge_label_count : edge_label_count;
  }
  const std::int32_t* ClassifierApplicationGroups() const {
    return derive_classifier_from_snapshot ? ApplicationDeviceGroups() : application_groups.data();
  }
  std::size_t ClassifierColumnCount() const {
    return shared_predicates ? schema->support_geometry[1] : ClassifierGroupCount();
  }
  std::size_t ClassifierRowBytes() const { return (ClassifierColumnCount() + 7) / 8; }
  std::size_t Predicate(std::size_t group) const {
    return shared_predicates ? device_group_predicate_ids[group] : group;
  }
  std::vector<std::int32_t> global_label_to_compact;
  std::vector<std::uint64_t> global_label_stamps;
  std::vector<std::uint32_t> global_label_last_group;
  std::vector<std::uint64_t> global_label_words, global_label_word_stamps;
  std::vector<std::uint32_t> touched_label_words;
  std::uint64_t global_label_epoch = 0;
  std::uint32_t cell_index_epoch = 0;
  std::size_t cell_count = 0;
  std::size_t application_count = 0;
  std::size_t active_core_count = 0;
  std::size_t device_application_count = 0;
  std::size_t device_group_count = 0;
  std::uint32_t start_cell = 0;
};

PersistentPlannerService::PersistentPlannerService(
    std::shared_ptr<const RerootableSchemaSnapshot> snapshot,
    ServiceCapacities capacities, bool diagnostics)
    : PersistentPlannerService(std::move(snapshot), capacities, diagnostics, false) {}

std::shared_ptr<PersistentPlannerService> PersistentPlannerService::FromAdmittedSnapshot(
    std::shared_ptr<const RerootableSchemaSnapshot> snapshot,
    ServiceCapacities capacities, bool diagnostics) {
  return std::shared_ptr<PersistentPlannerService>(
      new PersistentPlannerService(std::move(snapshot), capacities, diagnostics, true));
}

PersistentPlannerService::PersistentPlannerService(
    std::shared_ptr<const RerootableSchemaSnapshot> snapshot,
    ServiceCapacities capacities, bool diagnostics, bool admitted)
    : snapshot_(std::move(snapshot)), capacities_(capacities),
      diagnostics_enabled_(diagnostics) {
  // Pay the schema-independent LUT initialization at service construction,
  // never on the first request or BLOCK.
  (void)ByteCompressTable();
  if (!snapshot_ || (!admitted && !snapshot_->Validate()) || capacities_.ring_capacity == 0 ||
      capacities_.environment_capacity < snapshot_->registry_specs.size() ||
      capacities_.horizon_capacity == 0 ||
      capacities_.cell_capacity == 0 ||
      capacities_.application_capacity == 0 ||
      capacities_.total_label_capacity ==
          std::numeric_limits<std::size_t>::max()) {
    throw std::invalid_argument("invalid persistent planner service capacities");
  }
  const std::size_t row_count = snapshot_->row_offsets.size() - 1;
  const std::size_t word_capacity =
      (capacities_.environment_capacity + 63) / 64;
  if (row_count > std::numeric_limits<std::size_t>::max() / 2 ||
      (row_count != 0 &&
       word_capacity > std::numeric_limits<std::size_t>::max() / row_count)) {
    throw std::overflow_error("planner service topology capacity overflow");
  }
  if (capacities_.ring_capacity >
          std::numeric_limits<std::uint32_t>::max() ||
      row_count > std::numeric_limits<std::uint32_t>::max() ||
      capacities_.environment_capacity >
          std::numeric_limits<std::uint32_t>::max() ||
      capacities_.horizon_capacity >
          std::numeric_limits<std::uint32_t>::max() ||
      capacities_.edge_label_capacity >
          std::numeric_limits<std::uint32_t>::max() ||
      capacities_.group_capacity >
          std::numeric_limits<std::uint32_t>::max() ||
      capacities_.total_label_capacity >
          std::numeric_limits<std::uint32_t>::max() ||
      capacities_.cell_capacity > std::numeric_limits<std::uint32_t>::max() ||
      capacities_.application_capacity >
          std::numeric_limits<std::uint32_t>::max()) {
    throw std::overflow_error("planner service descriptor capacity overflow");
  }
  const std::size_t packed_row_bytes = (capacities_.group_capacity + 7) / 8;
  const std::size_t signature_class_count =
      snapshot_->class_override_offsets.empty()
      ? 0
      : snapshot_->class_override_offsets.size() - 1;
  if (capacities_.token_capacity >
          std::numeric_limits<std::uint32_t>::max() ||
      capacities_.special_token_capacity >
          std::numeric_limits<std::uint32_t>::max() ||
      signature_class_count >
          std::numeric_limits<std::size_t>::max() -
              capacities_.special_token_capacity ||
      (packed_row_bytes != 0 &&
       signature_class_count + capacities_.special_token_capacity >
           std::numeric_limits<std::size_t>::max() / packed_row_bytes)) {
    throw std::overflow_error("planner service packed-row capacity overflow");
  }
  const auto resolve_global = [&](std::size_t partition, std::uint32_t outcome) {
    const auto key = (static_cast<std::uint64_t>(partition) << 32) | outcome;
    const auto found = std::lower_bound(snapshot_->ordinary_label_codes.begin(),
                                       snapshot_->ordinary_label_codes.end(), key);
    return found == snapshot_->ordinary_label_codes.end() || *found != key
        ? -1 : static_cast<std::int32_t>(found - snapshot_->ordinary_label_codes.begin());
  };
  default_global_labels_.resize(snapshot_->HasSupportPredicates() ? 0 : snapshot_->partition_defaults.size());
  override_global_labels_.resize(snapshot_->HasSupportPredicates() ? 0 : snapshot_->override_outcomes.size());
  for (std::size_t partition = 0; partition < default_global_labels_.size(); ++partition) {
    default_global_labels_[partition] = resolve_global(partition, snapshot_->partition_defaults[partition]);
    for (auto index = snapshot_->partition_override_offsets[partition];
         index < snapshot_->partition_override_offsets[partition + 1]; ++index)
      override_global_labels_[index] = resolve_global(partition, snapshot_->override_outcomes[index]);
  }
  slots_.reserve(capacities_.ring_capacity);
  if (planner_parallel::ConfiguredThreads() > 1 && capacities_.application_capacity >= 262144)
    parallel_ = &planner_parallel::SharedTeam();
  for (std::size_t index = 0; index < capacities_.ring_capacity; ++index) {
    slots_.push_back(std::make_unique<Slot>(*snapshot_, capacities_));
    slots_.back()->diagnostics_enabled = diagnostics;
    if (parallel_ && planner_parallel::BatchStatesEnabled()) {
      auto& slot = *slots_.back();
      slot.state_batch_storage.resize(choice_frontier::kStateBatchQueries * 4 * choice_frontier::kStateBatchNodes);
      slot.state_batch_queries.resize(choice_frontier::kStateBatchQueries);
      slot.state_batch = {{slot.state_batch_storage.data(), slot.state_batch_storage.size()},
                          {slot.state_batch_queries.data(), slot.state_batch_queries.size()}};
    }
    if (parallel_ && snapshot_->HasSupportPredicates() && !snapshot_->application_template_offsets.empty()) {
      auto& slot = *slots_.back();
      slot.parallel_edges.resize(capacities_.group_capacity);
      slot.parallel_core_group_offsets.resize(snapshot_->edge_offsets.size());
      slot.parallel_effect_offsets.resize(snapshot_->packed_choice_effect_step_offsets.size());
      // Bounded request-owned binding scratch, not a schema cache. Larger
      // effect universes use the existing exact emitter without a trial run.
      slot.parallel_effect_targets.resize(1024 * 1024);
      slot.parallel_runs.resize(slot.application_ranges.size());
      slot.parallel_sort_scratch.resize(slot.choice_targets.size());
    }
  }
  worker_ = std::thread(&PersistentPlannerService::WorkerMain, this);
}

PersistentPlannerService::~PersistentPlannerService() { Close(); }

bool PersistentPlannerService::Matches(const Slot& slot,
                                       const TicketKey& key) const {
  return key.slot < capacities_.ring_capacity &&
         slot.request_identity == key.request_identity &&
         slot.generation == key.generation;
}

TicketDescriptor PersistentPlannerService::Describe(const Slot& slot) const {
  const TicketStatus status = slot.status.load(std::memory_order_acquire);
  TicketDescriptor descriptor{status, slot.request_identity, slot.generation};
  // mutex_ protects terminal publication.  Before a terminal acquire there is
  // no happens-before edge from RunTicket, so do not inspect worker-owned
  // result metadata while the slot is RESERVED, ARMED, or RUNNING.
  if (!Terminal(status)) return descriptor;
  const auto& output = slot.topology_output;
  descriptor.worker_nanoseconds = slot.worker_nanoseconds;
  descriptor.candidate_application_count = slot.candidate_application_count;
  descriptor.visited_application_count = slot.visited_application_count;
  descriptor.phase_nanoseconds = slot.phase_nanoseconds;
  descriptor.diagnostics_enabled = slot.diagnostics_enabled;
  if (slot.diagnostics_enabled) descriptor.diagnostics = slot.diagnostics;
  descriptor.terminal_monotonic_nanoseconds =
      slot.terminal_monotonic_nanoseconds;
  descriptor.active_count = static_cast<std::uint32_t>(output.active_count);
  descriptor.registry_count = static_cast<std::uint32_t>(output.registry_count);
  descriptor.word_stride = static_cast<std::uint32_t>(output.word_stride);
  descriptor.frontier_count = static_cast<std::uint32_t>(output.frontier_count);
  descriptor.classifier_group_id_count =
      static_cast<std::uint32_t>(slot.ClassifierEdgeLabelCount());
  descriptor.classifier_total_label_count =
      static_cast<std::uint32_t>(slot.total_label_count);
  descriptor.classifier_group_count =
      static_cast<std::uint32_t>(slot.ClassifierGroupCount());
  descriptor.packed_token_count = static_cast<std::uint32_t>(slot.token_count);
  descriptor.packed_class_count =
      static_cast<std::uint32_t>(slot.packed_class_count);
  descriptor.packed_row_bytes =
      static_cast<std::uint32_t>(slot.ClassifierRowBytes());
  descriptor.predicate_count = slot.shared_predicates
      ? static_cast<std::uint32_t>(slot.ClassifierColumnCount()) : 0;
  descriptor.cell_count = static_cast<std::uint32_t>(slot.cell_count);
  descriptor.application_count =
      static_cast<std::uint32_t>(slot.application_count);
  descriptor.start_cell = slot.start_cell;
  descriptor.error_domain = slot.error_domain;
  descriptor.error_code = slot.error_code;
  return descriptor;
}

TicketStatus PersistentPlannerService::Reserve(const TicketInputView& input,
                                               TicketKey* key) {
  const auto reserve_start = diagnostics_enabled_ ? planner_diagnostics::Now() : 0;
  const bool empty_classifier_input = input.active_codes.size == 0 &&
      input.edge_label_ids.size == 0 && input.group_label_lengths.size == 0 &&
      input.total_label_count == 0 && input.token_ids.size == 0 &&
      input.special_token_ids.size == 0 && input.ordinary_label_count == 0;
  std::uint32_t start_row = input.start_row;
  if (input.resolve_start_row) {
    const auto target = std::pair<std::uint32_t, std::uint32_t>(
        input.start_core, input.start_continuation);
    std::size_t low = 0;
    std::size_t high = snapshot_->state_core_ids.size();
    while (low < high) {
      const std::size_t middle = low + (high - low) / 2;
      const auto candidate = std::pair<std::uint32_t, std::uint32_t>(
          snapshot_->state_core_ids[middle],
          snapshot_->state_continuation_ids[middle]);
      if (candidate < target)
        low = middle + 1;
      else
        high = middle;
    }
    if (low >= snapshot_->state_core_ids.size() ||
        snapshot_->state_core_ids[low] != input.start_core ||
        snapshot_->state_continuation_ids[low] != input.start_continuation ||
        low > std::numeric_limits<std::uint32_t>::max())
      return TicketStatus::kError;
    start_row = static_cast<std::uint32_t>(low);
  }
  const std::size_t schema_registry_count = snapshot_->registry_specs.size();
  const std::size_t suffix_count = input.registry_suffix_specs.size;
  const bool registry_suffix_valid =
      planner::ValidSpan(input.registry_suffix_specs) &&
      planner::ValidSpan(input.registry_suffix_masks) &&
      planner::ValidSpan(input.registry_suffix_parents) &&
      planner::ValidSpan(input.registry_suffix_depths) &&
      input.registry_suffix_masks.size == suffix_count &&
      input.registry_suffix_parents.size == suffix_count &&
      input.registry_suffix_depths.size == suffix_count;
  if (key == nullptr || input.request_identity == 0 || input.generation == 0 ||
      input.horizon == 0 || input.horizon > capacities_.horizon_capacity ||
      start_row >= snapshot_->row_offsets.size() - 1 ||
      !registry_suffix_valid ||
      suffix_count > std::numeric_limits<std::size_t>::max() -
                         schema_registry_count ||
      !planner::ValidSpan(input.active_codes) ||
      !planner::ValidSpan(input.edge_label_ids) ||
      !planner::ValidSpan(input.group_label_lengths) ||
      !planner::ValidSpan(input.token_ids) ||
      !planner::ValidSpan(input.special_token_ids) ||
      input.ordinary_label_count >
          std::numeric_limits<std::size_t>::max() -
              input.special_token_ids.size ||
      input.ordinary_label_count + input.special_token_ids.size !=
          input.total_label_count ||
      (input.derive_classifier_from_snapshot &&
       (!empty_classifier_input || snapshot_->all_edge_label_offsets.empty()))) {
    return TicketStatus::kError;
  }
  const std::size_t ticket_registry_count = schema_registry_count + suffix_count;
  if (input.start_environment >= ticket_registry_count) {
    return TicketStatus::kError;
  }
  std::size_t terminal_row = 0;
  if (input.has_terminal_coordinate) {
    if (input.terminal_environment >= ticket_registry_count) return TicketStatus::kError;
    const auto target = std::make_pair(input.terminal_core, input.terminal_continuation);
    std::size_t high = snapshot_->state_core_ids.size();
    while (terminal_row < high) {
      const auto middle = terminal_row + (high - terminal_row) / 2;
      const auto candidate = std::make_pair(snapshot_->state_core_ids[middle],
                                            snapshot_->state_continuation_ids[middle]);
      if (candidate < target) terminal_row = middle + 1;
      else high = middle;
    }
    if (terminal_row >= snapshot_->state_core_ids.size() ||
        snapshot_->state_core_ids[terminal_row] != input.terminal_core ||
        snapshot_->state_continuation_ids[terminal_row] != input.terminal_continuation ||
        terminal_row > std::numeric_limits<std::uint32_t>::max()) return TicketStatus::kError;
  }
  if (input.active_codes.size > capacities_.active_code_capacity ||
      input.edge_label_ids.size > capacities_.edge_label_capacity ||
      input.group_label_lengths.size > capacities_.group_capacity ||
      input.total_label_count > capacities_.total_label_capacity ||
      input.token_ids.size > capacities_.token_capacity ||
      input.special_token_ids.size > capacities_.special_token_capacity ||
      (!capacities_.elastic_topology && ticket_registry_count > capacities_.environment_capacity)) {
    return TicketStatus::kOversize;
  }
  for (std::size_t index = 1; index < input.token_ids.size; ++index) {
    if (input.token_ids.data[index - 1] >= input.token_ids.data[index])
      return TicketStatus::kError;
  }
  // The snapshot is immutable and validated at admission. Only the appended
  // request registry can differ here; do not rescan all schema programs and
  // transitions under the service mutex for every later BLOCK.
  for (std::size_t index = 0; index < suffix_count; ++index) {
    const std::size_t environment = schema_registry_count + index;
    const auto spec = input.registry_suffix_specs.data[index];
    const auto parent = input.registry_suffix_parents.data[index];
    if (spec >= snapshot_->spec_field_counts.size() || parent >= environment ||
        input.registry_suffix_masks.data[index] >=
            (std::uint32_t{1} << snapshot_->spec_field_counts[spec]))
      return TicketStatus::kError;
    const auto parent_depth = parent < schema_registry_count
        ? snapshot_->registry_depths[parent]
        : input.registry_suffix_depths.data[parent - schema_registry_count];
    if (parent_depth == UINT32_MAX ||
        input.registry_suffix_depths.data[index] != parent_depth + 1)
      return TicketStatus::kError;
  }
  const auto lock_start = diagnostics_enabled_ ? planner_diagnostics::Now() : 0;
  std::lock_guard<std::mutex> lock(mutex_);
  const auto lock_end = diagnostics_enabled_ ? planner_diagnostics::Now() : 0;
  if (closed_.load(std::memory_order_acquire)) return TicketStatus::kClosed;
  for (std::size_t index = 0; index < capacities_.ring_capacity; ++index) {
    const Slot& occupied = *slots_[index];
    if (occupied.status.load(std::memory_order_acquire) != TicketStatus::kFree &&
        occupied.request_identity == input.request_identity) {
      return TicketStatus::kBusy;
    }
  }
  for (std::size_t index = 0; index < capacities_.ring_capacity; ++index) {
    Slot& slot = *slots_[index];
    if (slot.status.load(std::memory_order_acquire) != TicketStatus::kFree)
      continue;
    if (diagnostics_enabled_) {
      slot.diagnostics = {};
      slot.diagnostics.stamps[planner_diagnostics::kReserveBegin] = reserve_start;
      slot.diagnostics.ns[planner_diagnostics::kReserveValidate] = lock_start - reserve_start;
      slot.diagnostics.ns[planner_diagnostics::kReserveLock] = lock_end - lock_start;
    }
    planner_diagnostics::PhaseClock copy_clock(slot.Diagnostics(), planner_diagnostics::kReserveCopy);
    if (capacities_.elastic_topology && ticket_registry_count > slot.registry_specs.size()) {
      try { slot.GrowTopology(ticket_registry_count); }
      catch (const std::bad_alloc&) { return TicketStatus::kOversize; }
      catch (const std::overflow_error&) { return TicketStatus::kOversize; }
    }
    if (suffix_count != 0) {
      std::copy(snapshot_->registry_specs.begin(), snapshot_->registry_specs.end(),
                slot.ticket_registry_input_specs.begin());
      std::copy(snapshot_->registry_masks.begin(), snapshot_->registry_masks.end(),
                slot.ticket_registry_input_masks.begin());
      std::copy(snapshot_->registry_parents.begin(),
                snapshot_->registry_parents.end(),
                slot.ticket_registry_input_parents.begin());
      std::copy(snapshot_->registry_depths.begin(),
                snapshot_->registry_depths.end(),
                slot.ticket_registry_input_depths.begin());
      std::copy_n(input.registry_suffix_specs.data, suffix_count,
                  slot.ticket_registry_input_specs.data() +
                      schema_registry_count);
      std::copy_n(input.registry_suffix_masks.data, suffix_count,
                  slot.ticket_registry_input_masks.data() +
                      schema_registry_count);
      std::copy_n(input.registry_suffix_parents.data, suffix_count,
                  slot.ticket_registry_input_parents.data() +
                      schema_registry_count);
      std::copy_n(input.registry_suffix_depths.data, suffix_count,
                  slot.ticket_registry_input_depths.data() +
                      schema_registry_count);
    }
    slot.request_identity = input.request_identity;
    slot.generation = input.generation;
    slot.start_state = input.start_state;
    slot.start_row = start_row;
    slot.start_environment = input.start_environment;
    slot.horizon = input.horizon;
    slot.has_terminal_coordinate = input.has_terminal_coordinate;
    slot.terminal_row = static_cast<std::uint32_t>(terminal_row);
    slot.terminal_environment = input.terminal_environment;
    slot.ticket_registry_count = ticket_registry_count;
    slot.active_code_count = input.active_codes.size;
    slot.edge_label_count = input.edge_label_ids.size;
    slot.group_count = input.group_label_lengths.size;
    slot.total_label_count = input.total_label_count;
    slot.token_count = input.token_ids.size;
    slot.special_token_count = input.special_token_ids.size;
    slot.ordinary_label_count = input.ordinary_label_count;
    slot.derive_classifier_from_snapshot =
        input.derive_classifier_from_snapshot;
    slot.shared_predicates = input.derive_classifier_from_snapshot && snapshot_->HasSupportPredicates();
    if (!slot.shared_predicates) {
      try { slot.AllocateClassifierScratch(*snapshot_, capacities_); }
      catch (const std::bad_alloc&) { return TicketStatus::kOversize; }
    }
    slot.require_sampling = input.require_sampling;
    slot.require_semantic = input.require_semantic;
    slot.semantic_plan_ready = false;
    if (input.active_codes.size != 0) {
      try { slot.active_codes.resize(input.active_codes.size); }
      catch (const std::bad_alloc&) { return TicketStatus::kOversize; }
      std::copy_n(input.active_codes.data, input.active_codes.size,
                  slot.active_codes.data());
    }
    if (input.edge_label_ids.size != 0)
      std::copy_n(input.edge_label_ids.data, input.edge_label_ids.size,
                  slot.edge_label_ids.data());
    if (input.group_label_lengths.size != 0)
      std::copy_n(input.group_label_lengths.data,
                  input.group_label_lengths.size,
                  slot.group_label_lengths.data());
    if (input.token_ids.size != 0)
      std::copy_n(input.token_ids.data, input.token_ids.size,
                  slot.token_ids.data());
    if (input.special_token_ids.size != 0)
      std::copy_n(input.special_token_ids.data, input.special_token_ids.size,
                  slot.special_token_ids.data());
    slot.cancel_requested.store(false, std::memory_order_release);
    slot.worker_nanoseconds = 0;
    slot.classifier_edge_label_count = 0;
    slot.candidate_application_count = slot.visited_application_count = 0;
    slot.phase_nanoseconds = {};
    slot.terminal_monotonic_nanoseconds = 0;
    slot.error_domain = 0;
    slot.error_code = 0;
    slot.topology_output = {};
    slot.topology_ready = false;
    slot.cell_count = 0;
    slot.application_count = 0;
    slot.active_core_count = 0;
    slot.device_application_count = 0;
    slot.device_group_count = 0;
    slot.start_cell = 0;
    slot.transfer_layout = {};
    slot.status.store(TicketStatus::kReserved, std::memory_order_release);
    *key = {static_cast<std::uint32_t>(index), input.request_identity,
            input.generation};
    if (diagnostics_enabled_)
      slot.diagnostics.stamps[planner_diagnostics::kReserveEnd] = planner_diagnostics::Now();
    return TicketStatus::kReserved;
  }
  return TicketStatus::kBusy;
}

TicketStatus PersistentPlannerService::Arm(const TicketKey& key) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (closed_.load(std::memory_order_acquire)) return TicketStatus::kClosed;
  if (key.slot >= capacities_.ring_capacity) return TicketStatus::kStale;
  Slot& slot = *slots_[key.slot];
  if (!Matches(slot, key)) return TicketStatus::kStale;
  if (slot.status.load(std::memory_order_acquire) != TicketStatus::kReserved)
    return TicketStatus::kError;
  // Only the CPU-only / generic compatibility route needs a normal host
  // matrix. Production leased rows are written directly into pinned memory.
  // Allocation is before worker ownership, never inside the native worker.
  if (!slot.shared_predicates && (!slot.transfer_leased || !slot.derive_classifier_from_snapshot)) {
    const auto classes = (snapshot_->class_override_offsets.empty() ? 0 :
                         snapshot_->class_override_offsets.size() - 1) +
                         capacities_.special_token_capacity;
    try {
      slot.class_packed_rows.resize(classes * ((capacities_.group_capacity + 7) / 8));
    } catch (const std::bad_alloc&) { return TicketStatus::kOversize; }
  }
  if (diagnostics_enabled_)
    slot.diagnostics.stamps[planner_diagnostics::kArm] = planner_diagnostics::Now();
  slot.status.store(TicketStatus::kArmed, std::memory_order_release);
  work_ready_.notify_one();
  return TicketStatus::kArmed;
}

TicketDescriptor PersistentPlannerService::Poll(const TicketKey& key) const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (key.slot >= capacities_.ring_capacity ||
      !Matches(*slots_[key.slot], key)) {
    return {TicketStatus::kStale, key.request_identity, key.generation};
  }
  return Describe(*slots_[key.slot]);
}

TicketDescriptor PersistentPlannerService::Wait(const TicketKey& key,
                                                std::uint64_t timeout_ns) {
  const auto wait_start = diagnostics_enabled_ ? planner_diagnostics::Now() : 0;
  std::unique_lock<std::mutex> lock(mutex_);
  if (key.slot >= capacities_.ring_capacity ||
      !Matches(*slots_[key.slot], key)) {
    return {TicketStatus::kStale, key.request_identity, key.generation};
  }
  Slot& slot = *slots_[key.slot];
  state_changed_.wait_for(lock, std::chrono::nanoseconds(timeout_ns), [&] {
    return !Matches(slot, key) ||
           Terminal(slot.status.load(std::memory_order_acquire));
  });
  if (diagnostics_enabled_ && Matches(slot, key))
    slot.diagnostics.ns[planner_diagnostics::kWait] += planner_diagnostics::Now() - wait_start;
  return Matches(slot, key)
             ? Describe(slot)
             : TicketDescriptor{TicketStatus::kStale, key.request_identity,
                                key.generation};
}

TicketStatus PersistentPlannerService::Cancel(const TicketKey& key) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (key.slot >= capacities_.ring_capacity ||
      !Matches(*slots_[key.slot], key))
    return TicketStatus::kStale;
  Slot& slot = *slots_[key.slot];
  const TicketStatus status = slot.status.load(std::memory_order_acquire);
  if (status == TicketStatus::kReserved || status == TicketStatus::kArmed) {
    slot.cancel_requested.store(true, std::memory_order_release);
    slot.status.store(TicketStatus::kCanceled, std::memory_order_release);
    state_changed_.notify_all();
    return TicketStatus::kCanceled;
  }
  if (status == TicketStatus::kRunning) {
    slot.cancel_requested.store(true, std::memory_order_release);
    return TicketStatus::kRunning;
  }
  return status;
}

void PersistentPlannerService::InvalidateSlot(Slot* slot) {
  // Invalidate logical ticket ownership.  Preallocated physical workspace and
  // output capacity intentionally remain resident for bounded slot reuse.
  // Input tails are likewise left resident. Reserve copies every live prefix
  // before publishing kReserved, while RunTicket, ExecutorLocked and
  // PackTransfer expose only the per-ticket counts below. Snapshot-derived
  // inputs also overwrite their complete produced prefixes before updating
  // those counts. Consequently no consumer can observe a released tail, and
  // scrubbing the previous ticket here is redundant hot-path work.
  slot->active_code_count = 0;
  slot->edge_label_count = 0;
  slot->group_count = 0;
  slot->total_label_count = 0;
  slot->token_count = 0;
  slot->special_token_count = 0;
  slot->packed_class_count = 0;
  slot->classifier_in_transfer = false;
  slot->ordinary_label_count = 0;
  slot->derive_classifier_from_snapshot = false;
  slot->request_identity = 0;
  slot->generation = 0;
  slot->start_state = 0;
  slot->start_row = 0;
  slot->start_environment = 0;
  slot->horizon = 0;
  slot->has_terminal_coordinate = false;
  slot->terminal_row = 0;
  slot->terminal_environment = 0;
  slot->worker_nanoseconds = 0;
  slot->classifier_edge_label_count = 0;
  slot->candidate_application_count = slot->visited_application_count = 0;
  slot->phase_nanoseconds = {};
  slot->terminal_monotonic_nanoseconds = 0;
  slot->error_domain = 0;
  slot->error_code = 0;
  slot->topology_output = {};
  slot->topology_ready = false;
  slot->ticket_registry_count = 0;
  slot->cell_count = 0;
  slot->application_count = 0;
  slot->active_core_count = 0;
  slot->device_application_count = 0;
  slot->device_group_count = 0;
  slot->start_cell = 0;
  slot->transfer_layout = {};
  slot->cancel_requested.store(false, std::memory_order_release);
  slot->status.store(TicketStatus::kFree, std::memory_order_release);
}

TicketStatus PersistentPlannerService::Release(const TicketKey& key) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (key.slot >= capacities_.ring_capacity ||
      !Matches(*slots_[key.slot], key))
    return TicketStatus::kStale;
  Slot& slot = *slots_[key.slot];
  const TicketStatus status = slot.status.load(std::memory_order_acquire);
  if (status == TicketStatus::kRunning || status == TicketStatus::kArmed)
    return TicketStatus::kBusy;
  if (slot.transfer_leased) return TicketStatus::kBusy;
  InvalidateSlot(&slot);
  state_changed_.notify_all();
  return TicketStatus::kFree;
}

TicketStatus PersistentPlannerService::ExecutorLocked(
    const TicketKey& key, NativeExecutorDescriptor* descriptor, bool materialize_applications) const {
  if (descriptor == nullptr) return TicketStatus::kError;
  if (closed_.load(std::memory_order_acquire)) return TicketStatus::kClosed;
  if (key.slot >= capacities_.ring_capacity ||
      !Matches(*slots_[key.slot], key))
    return TicketStatus::kStale;
  Slot& slot = *slots_[key.slot];
  if (slot.status.load(std::memory_order_acquire) != TicketStatus::kReady)
    return slot.status.load(std::memory_order_acquire);
  // Explicit compatibility/result consumers may request expanded CPU spans.
  // Replay and native metadata do not: never recreate millions of entries
  // merely to fetch schema metadata or advance one accepted token sequence.
  if (materialize_applications && slot.ranged_applications) slot.ExpandApplicationRanges();
  const auto application_span_count = slot.ranged_applications && !materialize_applications ? 0 : slot.application_count;
  const auto& output = slot.topology_output;
  const std::size_t compact_words = output.active_count * output.word_stride;
  const std::size_t initial_registry_count = snapshot_->registry_specs.size();
  const std::size_t appended = output.registry_count - initial_registry_count;
  *descriptor = {
      Describe(slot),
      {slot.active_rows.data(), output.active_count},
      {slot.compact_reachable.data(), compact_words},
      {slot.compact_productive.data(), compact_words},
      {slot.frontier_cells.data(), output.frontier_count},
      {OffsetData(slot.registry_specs, initial_registry_count), appended},
      {OffsetData(slot.registry_masks, initial_registry_count), appended},
      {OffsetData(slot.registry_parents, initial_registry_count), appended},
      {OffsetData(slot.registry_depths, initial_registry_count), appended},
      {slot.default_labels.data(), slot.shared_predicates ? 0 : snapshot_->partition_defaults.size()},
      {slot.override_labels.data(), slot.shared_predicates ? 0 : snapshot_->override_outcomes.size()},
      {slot.classifier_group_offsets.data(), slot.shared_predicates ? 0 : slot.total_label_count + 1},
      {slot.classifier_group_ids.data(), slot.ClassifierEdgeLabelCount()},
      {slot.ClassifierRowsData(),
       slot.packed_class_count * slot.ClassifierRowBytes()},
      {slot.token_ids.data(), slot.token_count},
      {slot.token_class_ids.data(), slot.token_count},
      {slot.ApplicationSources(), application_span_count},
      {slot.ApplicationTargets(), application_span_count},
      {slot.ClassifierApplicationGroups(), application_span_count},
      {slot.terminal_cells.data(), slot.cell_count},
      {slot.transfer_data, slot.transfer_layout},
  };
  if (slot.shared_predicates)
    descriptor->group_predicate_ids = {slot.device_group_predicate_ids.data(), slot.device_group_count};
  if (slot.derive_classifier_from_snapshot && (slot.require_sampling || slot.require_semantic) && snapshot_->has_sampling_labels)
    descriptor->sampling_labels = snapshot_->SamplingLabels();
  if (slot.derive_classifier_from_snapshot && slot.require_sampling && snapshot_->has_sampling_labels) {
    descriptor->ordered_sampling_available = true;
    descriptor->ordered_sampling = {
        {slot.ApplicationSources(), application_span_count},
        {slot.ApplicationTargets(), application_span_count},
        {slot.ApplicationDeviceGroups(), application_span_count},
        {slot.group_label_lengths.data(), slot.group_count},
        {slot.edge_label_ids.data(), slot.shared_predicates ? 0 : slot.edge_label_count},
        slot.cell_count, slot.total_label_count,
        {slot.device_group_original_ids.data(), slot.device_group_count}};
    if (slot.shared_predicates) {
      descriptor->ordered_sampling.recipe_edges = {slot.public_group_edges.data(), slot.group_count};
      descriptor->ordered_sampling.recipe_offsets = PlannerSpan(snapshot_->all_edge_label_offsets);
      descriptor->ordered_sampling.recipe_labels = PlannerSpan(snapshot_->all_edge_label_ids);
      descriptor->ordered_sampling.label_to_compact = PlannerSpan(slot.global_label_to_compact);
    }
    descriptor->active_global_labels = {slot.active_global_labels.data(), slot.total_label_count};
  }
  return TicketStatus::kReady;
}

TicketStatus PersistentPlannerService::Replay(
    const TicketKey& key, planner::Span<std::int64_t> tokens,
    planner::Span<std::int64_t> non_emitting_tokens,
    std::uint32_t padding_core, std::uint32_t padding_continuation,
    std::int64_t pad_token, NativeReplayResult* result) const {
  if (result == nullptr || (tokens.size && tokens.data == nullptr) ||
      (non_emitting_tokens.size && non_emitting_tokens.data == nullptr))
    return TicketStatus::kError;
  *result = {};
  std::lock_guard<std::mutex> lock(mutex_);
  NativeExecutorDescriptor descriptor;
  const auto status = ExecutorLocked(key, &descriptor, false);
  if (status != TicketStatus::kReady) return status;
  const Slot& slot = *slots_[key.slot];
  if (slot.cell_count == 0 || slot.start_cell >= slot.cell_count)
    return TicketStatus::kError;
  if (tokens.size != slot.horizon) return TicketStatus::kReady;
  std::size_t cell = slot.start_cell;
  const std::size_t row_bytes = slot.ClassifierRowBytes();
  auto padding = [&]() {
    const auto row = slot.CellRow(cell);
    return snapshot_->state_core_ids[row] == padding_core &&
           snapshot_->state_continuation_ids[row] == padding_continuation && slot.cell_environments[cell] == 0;
  };
  for (std::size_t position = 0; position < tokens.size; ++position) {
    const auto token = tokens.data[position];
    bool skip = false;
    for (std::size_t i = 0; i < non_emitting_tokens.size; ++i)
      skip |= token == non_emitting_tokens.data[i];
    if (skip) continue;
    if (padding()) {
      if (token != pad_token) return TicketStatus::kReady;
      continue;
    }
    if (token < 0 || static_cast<std::uint64_t>(token) > UINT32_MAX)
      return TicketStatus::kReady;
    const auto begin = slot.token_ids.begin();
    const auto end = begin + slot.token_count;
    const auto found = std::lower_bound(begin, end, static_cast<std::uint32_t>(token));
    if (found == end || *found != token) return TicketStatus::kReady;
    const auto class_id = slot.token_class_ids[found - begin];
    if (class_id >= slot.packed_class_count) return TicketStatus::kError;
    const auto core = static_cast<std::size_t>(snapshot_->state_core_ids[slot.CellRow(cell)]);
    if (core + 1 >= snapshot_->edge_offsets.size()) return TicketStatus::kError;
    const auto source_begin = static_cast<std::size_t>(slot.core_offsets[core]);
    const auto source_end = static_cast<std::size_t>(slot.core_offsets[core + 1]);
    if (cell < source_begin || cell >= source_end) return TicketStatus::kError;
    std::int32_t target = -1;
    for (std::uint32_t edge = snapshot_->edge_offsets[core];
         edge < snapshot_->edge_offsets[core + 1]; ++edge) {
      const auto supported_group = slot.replay_edge_groups[edge];
      if (supported_group < 0) continue;
      if (static_cast<std::size_t>(supported_group) >= slot.ClassifierGroupCount())
        return TicketStatus::kError;
      const auto supported_predicate = slot.Predicate(supported_group);
      if ((slot.ClassifierRowsData()[class_id * row_bytes + supported_predicate / 8] &
           (1U << (supported_predicate % 8))) == 0) continue;
      const auto first = slot.replay_edge_application_offsets[edge];
      const auto last = slot.replay_edge_application_offsets[edge + 1];
      if (first > last || last > slot.application_count) return TicketStatus::kError;
      if (slot.ranged_applications) {
        const auto a = slot.application_ranges.begin();
        const auto b = a + slot.application_range_count;
        const auto begin_range = std::lower_bound(a, b, first,
            [](const auto& r, auto index) { return r.first < index; });
        const auto end_range = std::lower_bound(begin_range, b, last,
            [](const auto& r, auto index) { return r.first < index; });
        const auto r = std::upper_bound(begin_range, end_range, cell,
            [](auto source, const auto& range) { return source < range.source; });
        if (r == begin_range) continue;
        const auto& range = *(r - 1);
        if (cell - range.source >= range.count) continue;
        const auto next = range.target + cell - range.source;
        if (next >= slot.cell_count || (target >= 0 && next != std::size_t(target))) return TicketStatus::kError;
        target = static_cast<std::int32_t>(next);
        continue;
      }
      const auto begin = slot.ApplicationSources() + first;
      const auto end = slot.ApplicationSources() + last;
      const auto found = std::lower_bound(begin, end, static_cast<std::int32_t>(cell));
      if (found == end || *found != static_cast<std::int32_t>(cell)) continue;
      const auto application = static_cast<std::size_t>(found - slot.ApplicationSources());
      const auto group = slot.ClassifierApplicationGroups()[application];
      if (group < 0 || static_cast<std::size_t>(group) >= slot.ClassifierGroupCount() ||
          slot.ApplicationSources()[application] != static_cast<std::int32_t>(cell))
        return TicketStatus::kError;
      const auto predicate = slot.Predicate(group);
      if ((slot.ClassifierRowsData()[class_id * row_bytes + predicate / 8] &
           (1U << (predicate % 8))) == 0) continue;
      const auto next = slot.ApplicationTargets()[application];
      if (next < 0 || static_cast<std::size_t>(next) >= slot.cell_count ||
          (target >= 0 && next != target)) return TicketStatus::kError;
      target = next;
    }
    if (target < 0) return TicketStatus::kReady;
    cell = static_cast<std::size_t>(target);
  }
  if (!slot.terminal_cells[cell]) return TicketStatus::kReady;
  const auto row = slot.CellRow(cell);
  result->core = snapshot_->state_core_ids[row];
  result->continuation = snapshot_->state_continuation_ids[row];
  result->environment = slot.cell_environments[cell];
  result->accepted = true;
  result->ended_in_padding = padding();
  return TicketStatus::kReady;
}

TicketStatus PersistentPlannerService::Executor(
    const TicketKey& key, NativeExecutorDescriptor* descriptor, bool materialize_applications) const {
  std::lock_guard<std::mutex> lock(mutex_);
  return ExecutorLocked(key, descriptor, materialize_applications);
}

TicketStatus PersistentPlannerService::WeightedMetadata(
    const TicketKey& key, FaDecodePlannerWeightedMetadataV1* metadata) const {
  if (metadata == nullptr) return TicketStatus::kError;
  *metadata = {};
  std::lock_guard<std::mutex> lock(mutex_);
  NativeExecutorDescriptor descriptor;
  const auto status = ExecutorLocked(key, &descriptor, false);
  if (status != TicketStatus::kReady) return status;
  if (!snapshot_->has_weighted_metadata || (!descriptor.ordered_sampling_available && !slots_[key.slot]->require_semantic))
    return TicketStatus::kReady;  // Absent capability is exact compatibility fallback.
  const auto& slot = *slots_[key.slot];
  metadata->schema_identity = reinterpret_cast<std::uint64_t>(snapshot_.get());
  for (std::size_t i = 0; i < snapshot_->weighted_columns.size(); ++i) {
    metadata->addresses[i] = reinterpret_cast<std::uint64_t>(snapshot_->weighted_columns[i].data());
    metadata->counts[i] = snapshot_->weighted_columns[i].size();
  }
  metadata->active_labels = slot.active_global_labels.data();
  metadata->label_to_compact = slot.global_label_to_compact.data();
  metadata->label_stamps = slot.global_label_stamps.data();
  metadata->label_epoch = slot.global_label_epoch;
  metadata->core_offsets = slot.core_offsets.data();
  metadata->active_cores = slot.active_cores.data();
  metadata->edge_offsets = snapshot_->edge_offsets.data();
  metadata->ordinary_tokens = snapshot_->ordinary_token_ids.data();
  metadata->special_tokens = snapshot_->special_token_ids.data();
  metadata->label_count = slot.total_label_count;
  metadata->ordinary_label_count = snapshot_->ordinary_label_codes.size();
  metadata->special_count = snapshot_->special_token_ids.size();
  metadata->ordinary_count = snapshot_->ordinary_token_ids.size();
  metadata->core_count = snapshot_->edge_offsets.size() - 1;
  metadata->active_core_count = slot.active_core_count;
  metadata->edge_count = snapshot_->edge_target_core_ids.size();
  metadata->public_group_count = slot.group_count;
  metadata->cells = slot.cell_count;
  metadata->start = slot.start_cell;
  metadata->horizon = slot.horizon;
  metadata->edge_predicate_ids = slot.shared_predicates ? snapshot_->edge_predicate_ids.data() : nullptr;
  return TicketStatus::kReady;
}

TicketStatus PersistentPlannerService::Topology(
    const TicketKey& key, NativeTopologyResultView* topology) const {
  if (topology == nullptr) return TicketStatus::kError;
  std::lock_guard<std::mutex> lock(mutex_);
  if (closed_.load(std::memory_order_acquire)) return TicketStatus::kClosed;
  if (key.slot >= capacities_.ring_capacity ||
      !Matches(*slots_[key.slot], key))
    return TicketStatus::kStale;
  const Slot& slot = *slots_[key.slot];
  const TicketStatus status = slot.status.load(std::memory_order_acquire);
  if (status != TicketStatus::kReady && status != TicketStatus::kOversize &&
      status != TicketStatus::kRunning)
    return status;
  if (!slot.topology_ready.load(std::memory_order_acquire))
    return status == TicketStatus::kRunning ? status : TicketStatus::kError;
  if (slot.cancel_requested.load(std::memory_order_acquire)) return TicketStatus::kCanceled;
  const auto published_status = status == TicketStatus::kRunning ? TicketStatus::kReady : status;
  const auto& output = slot.topology_output;
  const std::size_t schema_registry_count = snapshot_->registry_specs.size();
  if (output.registry_count < schema_registry_count ||
      schema_registry_count > std::numeric_limits<std::uint32_t>::max() ||
      output.registry_count > std::numeric_limits<std::uint32_t>::max() ||
      output.active_count > std::numeric_limits<std::uint32_t>::max() ||
      output.word_stride > std::numeric_limits<std::uint32_t>::max() ||
      output.frontier_count > std::numeric_limits<std::uint32_t>::max() ||
      (output.word_stride != 0 &&
       output.active_count >
           std::numeric_limits<std::size_t>::max() / output.word_stride))
    return TicketStatus::kError;
  const std::size_t compact_words = output.active_count * output.word_stride;
  const std::size_t appended = output.registry_count - schema_registry_count;
  *topology = {
      published_status,
      slot.request_identity,
      slot.generation,
      slot.start_state,
      slot.start_row,
      slot.start_environment,
      slot.horizon,
      static_cast<std::uint32_t>(schema_registry_count),
      static_cast<std::uint32_t>(output.registry_count),
      static_cast<std::uint32_t>(output.word_stride),
      {slot.active_rows.data(), output.active_count},
      {slot.compact_reachable.data(), compact_words},
      {slot.compact_productive.data(), compact_words},
      {slot.frontier_cells.data(), output.frontier_count},
      {OffsetData(slot.registry_specs, schema_registry_count), appended},
      {OffsetData(slot.registry_masks, schema_registry_count), appended},
      {OffsetData(slot.registry_parents, schema_registry_count), appended},
      {OffsetData(slot.registry_depths, schema_registry_count), appended},
      output.positions_visited,
      output.fixed_point_position,
      output.state_visits,
      output.edge_visits,
      output.choice_applications,
      output.traversal_nanoseconds,
      output.productivity_nanoseconds,
  };
  return published_status;
}

TicketStatus PersistentPlannerService::ConsumeBoolean(
    const TicketKey& key, const BooleanExecutorQuery& query) const {
  if (!planner::ValidSpan(query.active_indices) ||
      !planner::ValidSpan(query.token_rows) ||
      !planner::ValidSpan(query.group_ids) ||
      !planner::ValidSpan(query.active_rows) ||
      !planner::ValidSpan(query.group_support) ||
      query.token_rows.size != query.active_indices.size ||
      query.group_ids.size != query.active_indices.size ||
      query.active_rows.size != query.active_indices.size ||
      query.group_support.size != query.active_indices.size) {
    return TicketStatus::kError;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  NativeExecutorDescriptor descriptor;
  const TicketStatus status = ExecutorLocked(key, &descriptor, false);
  if (status != TicketStatus::kReady) return status;
  const std::size_t row_bytes = descriptor.descriptor.packed_row_bytes;
  const std::size_t token_count = descriptor.descriptor.packed_token_count;
  const std::size_t class_count = descriptor.descriptor.packed_class_count;
  const std::size_t group_count = descriptor.descriptor.classifier_group_count;
  const auto columns = descriptor.descriptor.predicate_count
      ? descriptor.descriptor.predicate_count : group_count;
  if (row_bytes != (columns + 7) / 8 ||
      (row_bytes == 0 && descriptor.packed_rows.size != 0) ||
      (row_bytes != 0 && class_count > descriptor.packed_rows.size / row_bytes) ||
      descriptor.token_class_ids.size != token_count)
    return TicketStatus::kError;
  for (std::size_t index = 0; index < query.active_indices.size; ++index) {
    const std::size_t active_index = query.active_indices.data[index];
    const std::size_t token_row = query.token_rows.data[index];
    const std::size_t group_id = query.group_ids.data[index];
    if (active_index >= descriptor.active_rows.size || token_row >= token_count ||
        descriptor.token_class_ids.data[token_row] >= class_count ||
        group_id >= group_count)
      return TicketStatus::kError;
  }
  for (std::size_t index = 0; index < query.active_indices.size; ++index) {
    const std::size_t active_index = query.active_indices.data[index];
    const std::size_t token_row = query.token_rows.data[index];
    const std::size_t group_id = query.group_ids.data[index];
    query.active_rows.data[index] = descriptor.active_rows.data[active_index];
    const std::size_t class_id = descriptor.token_class_ids.data[token_row];
    const auto predicate = descriptor.group_predicate_ids.size
        ? descriptor.group_predicate_ids.data[group_id] : group_id;
    const std::uint8_t byte =
        descriptor.packed_rows.data[class_id * row_bytes + predicate / 8];
    query.group_support.data[index] =
        static_cast<std::uint8_t>((byte >> (predicate % 8)) & 1U);
  }
  return TicketStatus::kReady;
}

TicketStatus PersistentPlannerService::ConfigureTransferSlot(
    std::uint32_t slot_index, std::uint8_t* data, std::size_t capacity,
    TransferGrowth growth) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (closed_.load(std::memory_order_acquire)) return TicketStatus::kClosed;
  if (slot_index >= capacities_.ring_capacity || data == nullptr ||
      capacity == 0)
    return TicketStatus::kError;
  Slot& slot = *slots_[slot_index];
  if (slot.status.load(std::memory_order_acquire) != TicketStatus::kFree ||
      slot.transfer_leased)
    return TicketStatus::kBusy;
  slot.transfer_data = data;
  slot.support_prefix_initialized = false;
  std::vector<std::uint8_t>().swap(slot.class_packed_rows);
  slot.transfer_capacity = capacity;
  slot.transfer_growth = std::move(growth);
  slot.transfer_layout = {};
  return TicketStatus::kFree;
}

TicketStatus PersistentPlannerService::UnconfigureTransferSlot(
    std::uint32_t slot_index, const std::uint8_t* expected_data) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (slot_index >= capacities_.ring_capacity) return TicketStatus::kStale;
  Slot& slot = *slots_[slot_index];
  if (slot.status.load(std::memory_order_acquire) != TicketStatus::kFree ||
      slot.transfer_leased)
    return TicketStatus::kBusy;
  if (slot.transfer_data != expected_data) return TicketStatus::kStale;
  slot.transfer_data = nullptr;
  slot.transfer_capacity = 0;
  slot.transfer_growth = {};
  slot.transfer_layout = {};
  return TicketStatus::kFree;
}

TicketStatus PersistentPlannerService::ClearTransferGrowth(
    std::uint32_t slot_index, const std::uint8_t* expected_data) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (slot_index >= capacities_.ring_capacity) return TicketStatus::kStale;
  Slot& slot = *slots_[slot_index];
  const auto status = slot.status.load(std::memory_order_acquire);
  if (status == TicketStatus::kArmed || status == TicketStatus::kRunning)
    return TicketStatus::kBusy;
  if (slot.transfer_data != expected_data) return TicketStatus::kStale;
  slot.transfer_growth = {};
  return TicketStatus::kFree;
}

TicketStatus PersistentPlannerService::AcquireTransferLease(
    const TicketKey& key) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (closed_.load(std::memory_order_acquire)) return TicketStatus::kClosed;
  if (key.slot >= capacities_.ring_capacity ||
      !Matches(*slots_[key.slot], key))
    return TicketStatus::kStale;
  Slot& slot = *slots_[key.slot];
  if (slot.status.load(std::memory_order_acquire) != TicketStatus::kReserved ||
      slot.transfer_data == nullptr || slot.transfer_capacity == 0)
    return TicketStatus::kError;
  if (slot.transfer_leased) return TicketStatus::kBusy;
  slot.transfer_leased = true;
  return TicketStatus::kReserved;
}

TicketStatus PersistentPlannerService::ReleaseTransferLease(
    const TicketKey& key) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (key.slot >= capacities_.ring_capacity ||
      !Matches(*slots_[key.slot], key))
    return TicketStatus::kStale;
  Slot& slot = *slots_[key.slot];
  if (!slot.transfer_leased) return TicketStatus::kError;
  const auto status = slot.status.load(std::memory_order_acquire);
  if (status == TicketStatus::kArmed || status == TicketStatus::kRunning)
    return TicketStatus::kBusy;
  slot.transfer_leased = false;
  return TicketStatus::kFree;
}

TicketStatus PersistentPlannerService::Transfer(
    const TicketKey& key, NativeTransferView* view) const {
  if (view == nullptr) return TicketStatus::kError;
  std::lock_guard<std::mutex> lock(mutex_);
  if (closed_.load(std::memory_order_acquire)) return TicketStatus::kClosed;
  if (key.slot >= capacities_.ring_capacity ||
      !Matches(*slots_[key.slot], key))
    return TicketStatus::kStale;
  const Slot& slot = *slots_[key.slot];
  const TicketStatus status = slot.status.load(std::memory_order_acquire);
  if (status != TicketStatus::kReady) return status;
  if (!slot.transfer_leased || slot.transfer_data == nullptr ||
      slot.transfer_layout.logical_bytes == 0)
    return TicketStatus::kError;
  *view = {slot.transfer_data, slot.transfer_layout};
  return TicketStatus::kReady;
}

TicketStatus PersistentPlannerService::PackTransfer(
    Slot* slot, const choice_frontier::RerootableTopologyOutput& output,
    bool prepare_only) {
  (void)output;
  if (slot == nullptr) return TicketStatus::kError;
  if (!slot->transfer_leased) return TicketStatus::kReady;
  if (slot->transfer_data == nullptr || slot->transfer_capacity == 0)
    return TicketStatus::kError;
  if (slot->device_group_count > slot->group_count)
    return TicketStatus::kError;
  const std::size_t host_row_bytes = slot->ClassifierRowBytes();
  if (slot->cancel_requested.load(std::memory_order_relaxed)) return TicketStatus::kCanceled;
  planner_diagnostics::PhaseClock pack_clock(slot->Diagnostics(), planner_diagnostics::kPackLayout);
  const std::size_t device_row_bytes = slot->shared_predicates
      ? host_row_bytes : (slot->device_group_count + 7) / 8;
  if ((device_row_bytes != 0 &&
       slot->packed_class_count >
           std::numeric_limits<std::size_t>::max() / device_row_bytes) ||
      (!slot->derive_classifier_from_snapshot && host_row_bytes != 0 &&
       slot->packed_class_count >
           slot->class_packed_rows.size() / host_row_bytes))
    return TicketStatus::kOversize;
  const std::size_t packed_bytes =
      slot->packed_class_count * device_row_bytes;
  if (slot->device_group_count != 0 &&
      slot->horizon >
          std::numeric_limits<std::size_t>::max() /
              slot->device_group_count)
    return TicketStatus::kOversize;
  const std::size_t group_support_count =
      slot->horizon * slot->device_group_count;
  // The compact->public mapping is monotone because groups are discovered in
  // public edge order.
  bool device_groups_are_identity =
      slot->device_group_count == slot->group_count;
  for (std::size_t device_group = 0; !slot->derive_classifier_from_snapshot &&
       device_group < slot->device_group_count; ++device_group) {
    const std::uint32_t original =
        slot->device_group_original_ids[device_group];
    if (original >= slot->group_count ||
        (device_group != 0 &&
         slot->device_group_original_ids[device_group - 1] >= original))
      return TicketStatus::kError;
    device_groups_are_identity &= original == device_group;
  }
  const bool device_applications_are_public =
      device_groups_are_identity &&
      slot->device_application_count == slot->application_count;
  if (!slot->ranged_applications && !slot->deferred_applications &&
      !device_applications_are_public &&
      slot->device_application_count > slot->device_application_groups.size())
    return TicketStatus::kError;
  // Compute the complete checked layout without touching an undersized
  // slab. A bounded owner keeps the original fail-before-write behavior.
  const bool may_grow = prepare_only && capacities_.elastic_topology &&
                        static_cast<bool>(slot->transfer_growth);
  const std::size_t transfer_capacity = may_grow
      ? std::numeric_limits<std::size_t>::max() : slot->transfer_capacity;
  NativeTransferLayout layout;
  std::size_t cursor = 0;
  auto copy_phase = planner_diagnostics::kPackOther;
  auto copy_counter = planner_diagnostics::kOtherCopiedBytes;
  const auto append = [&](const auto* source, std::size_t count,
      std::uint8_t* target, std::size_t capacity, std::size_t* position,
      std::uint64_t* offset) {
    using T = std::remove_cv_t<std::remove_pointer_t<decltype(source)>>;
    if (prepare_only) return ReserveTransfer<T>(count, capacity, position, offset);
    pack_clock.Next(copy_phase);
    const bool result = (count == 0 || (source && target))
        ? ReserveTransfer<T>(count, capacity, position, offset) : false;
    if (result && count) {
      if (parallel_) parallel_->Copy(target + *offset, source, count * sizeof(T));
      else std::memcpy(target + *offset, source, count * sizeof(T));
    }
    if (result) planner_diagnostics::Count(slot->Diagnostics(), copy_counter, count * sizeof(T));
    pack_clock.Next(planner_diagnostics::kPackLayout);
    return result;
  };
  // Production CUDA consumes only this compact prefix. Host compatibility
  // fields remain available through NativeExecutorDescriptor and deliberately
  // do not enter the pinned transfer slab or H2D copy.
  bool ok =
      ReserveTransfer<std::uint8_t>(packed_bytes, transfer_capacity,
                                    &cursor, &layout.packed_rows_offset) &&
      append(slot->token_ids.data(), slot->token_count,
                     slot->transfer_data, transfer_capacity, &cursor,
                     &layout.token_ids_offset) &&
      append(slot->token_class_ids.data(), slot->token_count,
                     slot->transfer_data, transfer_capacity, &cursor,
                     &layout.token_class_ids_offset);
  copy_phase = planner_diagnostics::kPackApplications;
  copy_counter = planner_diagnostics::kApplicationCopiedBytes;
  if (slot->cancel_requested.load(std::memory_order_relaxed)) return TicketStatus::kCanceled;
  if (ok && slot->ranged_applications) {
    ok = append(slot->application_ranges.data(), slot->application_range_count,
                slot->transfer_data, transfer_capacity, &cursor, &layout.application_ranges_offset);
    layout.application_range_count = static_cast<std::uint32_t>(slot->application_range_count);
  } else if (ok && slot->deferred_applications) {
    ok = ReserveTransfer<std::int32_t>(slot->application_count, transfer_capacity, &cursor, &layout.application_sources_offset) &&
         ReserveTransfer<std::int32_t>(slot->application_count, transfer_capacity, &cursor, &layout.application_targets_offset) &&
         ReserveTransfer<std::int32_t>(slot->application_count, transfer_capacity, &cursor, &layout.application_groups_offset);
    if (ok && !prepare_only) {
      pack_clock.Next(planner_diagnostics::kPackApplications);
      auto* sources = reinterpret_cast<std::int32_t*>(slot->transfer_data + layout.application_sources_offset);
      auto* targets = reinterpret_cast<std::int32_t*>(slot->transfer_data + layout.application_targets_offset);
      auto* groups = reinterpret_cast<std::int32_t*>(slot->transfer_data + layout.application_groups_offset);
      std::size_t emitted = 0;
      for (std::size_t i = 0; i < slot->application_run_count; ++i) {
        const auto& run = slot->application_runs[i];
        std::copy_n(slot->application_sources.data() + run.first, run.count, sources + emitted);
        std::copy_n(slot->application_targets.data() + run.first, run.count, targets + emitted);
        std::fill_n(groups + emitted, run.count, static_cast<std::int32_t>(run.group));
        emitted += run.count;
      }
      if (emitted != slot->application_count) return TicketStatus::kError;
      planner_diagnostics::Count(slot->Diagnostics(), planner_diagnostics::kApplicationCopiedBytes, emitted * 8);
      planner_diagnostics::Count(slot->Diagnostics(), planner_diagnostics::kApplicationGroupBytes, emitted * 4);
      pack_clock.Next(planner_diagnostics::kPackLayout);
      slot->applications_in_transfer = true;
    }
  } else if (ok && device_applications_are_public) {
    ok = append(slot->application_sources.data(),
                        slot->application_count, slot->transfer_data,
                        transfer_capacity, &cursor,
                        &layout.application_sources_offset) &&
         append(slot->application_targets.data(),
                        slot->application_count, slot->transfer_data,
                        transfer_capacity, &cursor,
                        &layout.application_targets_offset) &&
         append(slot->device_application_groups.data(),
                        slot->application_count, slot->transfer_data,
                        transfer_capacity, &cursor,
                        &layout.application_groups_offset);
  } else if (ok) {
    ok = append(slot->application_sources.data(),
                        slot->device_application_count, slot->transfer_data,
                        transfer_capacity, &cursor,
                        &layout.application_sources_offset) &&
         append(slot->application_targets.data(),
                        slot->device_application_count, slot->transfer_data,
                        transfer_capacity, &cursor,
                        &layout.application_targets_offset) &&
         append(slot->device_application_groups.data(),
                        slot->device_application_count, slot->transfer_data,
                        transfer_capacity, &cursor,
                        &layout.application_groups_offset);
  }
  copy_phase = planner_diagnostics::kPackOther;
  copy_counter = planner_diagnostics::kOtherCopiedBytes;
  if (ok) {
    ok = append(slot->terminal_cells.data(), slot->cell_count,
                        slot->transfer_data, transfer_capacity, &cursor,
                        &layout.terminal_offset);
  }
  if (!ok) return TicketStatus::kOversize;
  copy_phase = planner_diagnostics::kPackSampling;
  copy_counter = planner_diagnostics::kSamplingCopiedBytes;
  if (slot->shared_predicates) {
    if (!append(slot->device_group_predicate_ids.data(), slot->device_group_count,
                slot->transfer_data, transfer_capacity, &cursor,
                &layout.group_predicate_ids_offset)) return TicketStatus::kOversize;
    layout.predicate_count = static_cast<std::uint32_t>(slot->ClassifierColumnCount());
  }
  copy_counter = planner_diagnostics::kSamplingCopiedBytes;
  if (slot->derive_classifier_from_snapshot && slot->require_sampling && snapshot_->has_sampling_labels) {
    layout.sampling_index_bytes = slot->edge_label_count <= UINT32_MAX &&
        slot->total_label_count <= UINT32_MAX && slot->global_label_to_compact.size() <= UINT32_MAX ? 4 : 8;
    const auto append_indices = [&](const std::int64_t* data, std::size_t count, std::uint64_t* offset) {
      if (layout.sampling_index_bytes == 8)
        return append(data, count, slot->transfer_data, transfer_capacity, &cursor, offset);
      if (!ReserveTransfer<std::uint32_t>(count, transfer_capacity, &cursor, offset)) return false;
      if (!prepare_only) {
        pack_clock.Next(planner_diagnostics::kPackSampling);
        auto* target = reinterpret_cast<std::uint32_t*>(slot->transfer_data + *offset);
        ParallelFor(count, 65536, [&](std::size_t begin, std::size_t end) {
          std::transform(data + begin, data + end, target + begin,
                         [](auto value) { return static_cast<std::uint32_t>(value); });
        });
        planner_diagnostics::Count(slot->Diagnostics(), planner_diagnostics::kSamplingCopiedBytes, count * 4);
        pack_clock.Next(planner_diagnostics::kPackLayout);
      }
      return true;
    };
    ok = append_indices(slot->sampling_group_offsets.data(), slot->group_count + 1, &layout.sampling_group_offsets);
    if (ok && slot->shared_predicates) {
      ok = ReserveTransfer<std::uint8_t>(slot->edge_label_count * layout.sampling_index_bytes, transfer_capacity,
                                         &cursor, &layout.sampling_group_labels_offset);
      if (ok && !prepare_only) {
        pack_clock.Next(planner_diagnostics::kPackSampling);
        auto* labels = slot->transfer_data + layout.sampling_group_labels_offset;
        const auto fill_labels = [&](auto* target) {
          using Index = std::remove_pointer_t<decltype(target)>;
          const auto* output_begin = target;
          const auto copy_run = [&](std::size_t first, std::size_t count) {
            const auto* source = snapshot_->all_edge_label_ids.data() + first;
            ParallelFor(count, 65536, [&](std::size_t begin, std::size_t end) {
              std::transform(source + begin, source + end, target + begin, [&](auto global) {
                return static_cast<Index>(slot->global_label_to_compact[global]);
              });
            });
            target += count;
          };
          if (slot->sampling_runs_available) {
            for (std::size_t r = 0; r < slot->sampling_run_count; ++r)
              copy_run(slot->sampling_runs[r].first, slot->sampling_runs[r].count);
          } else {
            for (std::size_t group = 0; group < slot->group_count; ++group)
              copy_run(snapshot_->all_edge_label_offsets[slot->public_group_edges[group]], slot->group_label_lengths[group]);
          }
          return static_cast<std::size_t>(target - output_begin) == slot->edge_label_count;
        };
        const bool filled = layout.sampling_index_bytes == 4
            ? fill_labels(reinterpret_cast<std::uint32_t*>(labels))
            : fill_labels(reinterpret_cast<std::int64_t*>(labels));
        if (!filled) return TicketStatus::kError;
        planner_diagnostics::Count(slot->Diagnostics(), planner_diagnostics::kSamplingCopiedBytes, slot->edge_label_count * layout.sampling_index_bytes);
        pack_clock.Next(planner_diagnostics::kPackLayout);
      }
    } else if (ok) {
      ok = append_indices(slot->edge_label_ids.data(), slot->edge_label_count, &layout.sampling_group_labels_offset);
    }
    ok = ok && append_indices(slot->active_global_labels.data(), slot->total_label_count, &layout.sampling_global_labels_offset) &&
         append(slot->device_group_original_ids.data(), slot->device_group_count,
                        slot->transfer_data, transfer_capacity, &cursor, &layout.sampling_group_origins_offset);
    if (!ok) return TicketStatus::kOversize;
    layout.sampling_public_group_count = static_cast<std::uint32_t>(slot->group_count);
    layout.sampling_edge_label_count = static_cast<std::uint32_t>(slot->edge_label_count);
    layout.sampling_label_count = static_cast<std::uint32_t>(slot->total_label_count);
  }
  if (slot->require_semantic && snapshot_->has_weighted_metadata && slot->shared_predicates) {
    auto& sem = layout.semantic;
    const auto& w = snapshot_->weighted_columns;
    if (!slot->require_sampling) {
      layout.sampling_index_bytes = 4;
      if (!append(slot->device_group_original_ids.data(), slot->device_group_count, slot->transfer_data,
                  transfer_capacity, &cursor, &layout.sampling_group_origins_offset)) return TicketStatus::kOversize;
      layout.sampling_public_group_count = static_cast<std::uint32_t>(slot->group_count);
    }
    if (prepare_only) {
      // Preflight owns all prefix arithmetic and capacity checks. Emit reuses
      // this exact ticket plan, including offsets, instead of scanning cores again.
      if (slot->group_count > UINT32_MAX || slot->active_core_count > UINT32_MAX ||
          slot->active_core_count > slot->semantic_core_plans.size()) return TicketStatus::kOversize;
      std::size_t groups = 0, events = 0;
      std::int64_t occurrence = 0;
      slot->semantic_transfer_begin = cursor;
      for (std::size_t a = 0; a < slot->active_core_count; ++a) {
        const auto core = slot->active_cores[a];
        const auto first = snapshot_->edge_offsets[core], last = snapshot_->edge_offsets[core + 1];
        const auto base = slot->core_offsets[core], cells = slot->core_offsets[core + 1] - base;
        const auto choices = w[7][core];
        if (choices && cells > (INT64_MAX - occurrence) / choices) return TicketStatus::kOversize;
        const auto n = static_cast<std::uint64_t>(w[8][last] - w[8][first]);
        if (n > UINT32_MAX - events || last - first > UINT32_MAX - groups) return TicketStatus::kOversize;
        slot->semantic_core_plans[a] = {core, static_cast<std::uint32_t>(groups),
            static_cast<std::uint32_t>(events), base, cells, choices ? occurrence : 0, choices};
        groups += last - first; events += n; occurrence += cells * choices;
        sem.max_events = std::max(sem.max_events, slot->semantic_core_max_events[core]);
        sem.max_core_groups = std::max(sem.max_core_groups, last - first);
      }
      if (groups != slot->group_count) return TicketStatus::kError;
      sem.groups = static_cast<std::uint32_t>(groups);
      sem.events = static_cast<std::uint32_t>(events);
      sem.cores = static_cast<std::uint32_t>(slot->active_core_count);
      if (!ReserveTransfer<std::int64_t>(6ULL * sem.cores, transfer_capacity, &cursor, &sem.columns[0]) ||
          !ReserveTransfer<std::uint32_t>(groups + 1, transfer_capacity, &cursor, &sem.columns[1]) ||
          !ReserveTransfer<std::int64_t>(events * 2, transfer_capacity, &cursor, &sem.columns[2]) ||
          !ReserveTransfer<std::int64_t>(events, transfer_capacity, &cursor, &sem.columns[3]) ||
          !ReserveTransfer<std::uint32_t>(groups, transfer_capacity, &cursor, &sem.edge_predicates_offset))
        return TicketStatus::kOversize;
      sem.core_ranges_offset = sem.columns[0];
      slot->semantic_transfer_end = cursor;
      slot->semantic_plan_ready = true;
    } else {
      if (!slot->semantic_plan_ready || cursor != slot->semantic_transfer_begin)
        return TicketStatus::kError;
      sem = slot->transfer_layout.semantic;
      cursor = slot->semantic_transfer_end;
    }
    if (!prepare_only) {
      pack_clock.Next(planner_diagnostics::kPackSemantic);
      auto* ranges = reinterpret_cast<std::int64_t*>(slot->transfer_data + sem.core_ranges_offset);
      auto* offsets = reinterpret_cast<std::uint32_t*>(slot->transfer_data + sem.columns[1]);
      auto* events = reinterpret_cast<std::int64_t*>(slot->transfer_data + sem.columns[2]);
      auto* depths = reinterpret_cast<std::int64_t*>(slot->transfer_data + sem.columns[3]);
      auto* predicates = reinterpret_cast<std::uint32_t*>(slot->transfer_data + sem.edge_predicates_offset);
      for (std::size_t a = 0; a < sem.cores; ++a) {
        const auto& p = slot->semantic_core_plans[a];
        ranges[6 * a] = p.first_cell; ranges[6 * a + 1] = p.cells;
        ranges[6 * a + 2] = p.first_group;
        ranges[6 * a + 3] = snapshot_->edge_offsets[p.core + 1] - snapshot_->edge_offsets[p.core];
        ranges[6 * a + 4] = p.occurrence; ranges[6 * a + 5] = p.choices;
      }
      // Split by edges, not cores: one large core must not serialize the team.
      // Each chunk performs one core lookup, then writes disjoint ordered spans.
      ParallelFor(sem.groups, 16384, [&](std::size_t begin, std::size_t end) {
        const auto* plans = slot->semantic_core_plans.data();
        auto* p = std::upper_bound(plans, plans + sem.cores, begin,
            [](std::size_t group, const Slot::SemanticCorePlan& x) { return group < x.first_group; }) - 1;
        while (begin < end) {
          if (slot->cancel_requested.load(std::memory_order_relaxed)) return;
          const auto first = snapshot_->edge_offsets[p->core], last = snapshot_->edge_offsets[p->core + 1];
          const auto stop = std::min<std::size_t>(end, p->first_group + last - first);
          for (std::size_t g = begin; g < stop; ++g) {
            const auto e = first + g - p->first_group;
            const auto event = p->first_event + w[8][e] - w[8][first];
            offsets[g] = static_cast<std::uint32_t>(event);
            predicates[g] = snapshot_->edge_predicate_ids[e];
            auto target = event;
            for (auto j = w[8][e]; j < w[8][e + 1]; ++j, ++target) {
              events[2 * target] = w[9][j]; events[2 * target + 1] = w[10][j]; depths[target] = w[11][j];
            }
          }
          begin = stop; ++p;
        }
      });
      if (slot->cancel_requested.load(std::memory_order_relaxed)) return TicketStatus::kCanceled;
      offsets[sem.groups] = sem.events;
      planner_diagnostics::Count(slot->Diagnostics(), planner_diagnostics::kSemanticPreparedBytes,
          (6ULL * sem.cores + 3ULL * sem.events) * 8 + (2ULL * sem.groups + 1) * 4);
      pack_clock.Next(planner_diagnostics::kPackLayout);
    }
  }
  // Production classification already uses the final valid-group namespace.
  // Replay and applications consume that table; weighted membership recipes
  // alone retain the original groups through an explicit mapping. Generic
  // caller-supplied plans use the compatibility projection below.
  // Every destination byte is assigned exactly once; no host memset or
  // per-ticket temporary allocation is required. Preserve the common no-gap
  // case as one memcpy instead of paying the bit projection cost.
  auto* device_rows = prepare_only ? nullptr : slot->transfer_data + layout.packed_rows_offset;
  if (prepare_only || slot->classifier_in_transfer) {
    // Preflight never writes bytes. Native production emits the final table
    // directly into this leased region before PackTransfer copies other data.
  } else if (slot->shared_predicates) {
    if (!slot->support_prefix_initialized && packed_bytes != 0) {
      pack_clock.Next(planner_diagnostics::kPackOther);
      std::memcpy(device_rows, snapshot_->support_rows.data(), packed_bytes);
      planner_diagnostics::Count(slot->Diagnostics(), planner_diagnostics::kRowCopiedBytes, packed_bytes);
      pack_clock.Next(planner_diagnostics::kPackLayout);
      slot->support_prefix_initialized = true;
    }
  } else if (slot->derive_classifier_from_snapshot || device_groups_are_identity) {
    if (packed_bytes != 0)
      std::memcpy(device_rows, slot->class_packed_rows.data(), packed_bytes);
  } else {
    // Build a compact projection plan once per BLOCK. The selected original
    // group ids are strictly increasing, so grouping them by source byte also
    // preserves the exact destination-bit order. Reuse classifier scratch
    // after classification has completed; this adds no allocation or resident
    // memory to the request hot path.
    std::size_t projection_count = 0;
    for (std::size_t device_group = 0;
         device_group < slot->device_group_count; ++device_group) {
      const std::uint32_t original =
          slot->device_group_original_ids[device_group];
      const std::uint32_t source_byte = original / 8;
      const std::uint8_t source_mask =
          static_cast<std::uint8_t>(1U << (original % 8));
      if (projection_count != 0 &&
          slot->classifier_touched_groups[projection_count - 1] ==
              source_byte) {
        slot->classifier_group_deltas[projection_count - 1] |= source_mask;
        slot->classifier_group_deltas[projection_count - 1] += 1 << 8;
      } else {
        if (projection_count >= slot->classifier_touched_groups.size() ||
            projection_count >= slot->classifier_group_deltas.size())
          return TicketStatus::kOversize;
        slot->classifier_touched_groups[projection_count] = source_byte;
        slot->classifier_group_deltas[projection_count] =
            source_mask | (1 << 8);
        ++projection_count;
      }
    }
    const auto& byte_compress = ByteCompressTable();
    for (std::size_t packed_class = 0;
         device_row_bytes != 0 && packed_class < slot->packed_class_count;
         ++packed_class) {
      const auto* host_row =
          slot->class_packed_rows.data() + packed_class * host_row_bytes;
      auto* device_row = device_rows + packed_class * device_row_bytes;
      std::uint32_t pending = 0;
      std::uint8_t pending_bits = 0;
      std::size_t output_byte = 0;
      for (std::size_t projection = 0; projection < projection_count;
           ++projection) {
        const std::uint32_t source_byte =
            slot->classifier_touched_groups[projection];
        const std::uint32_t projection_word = static_cast<std::uint32_t>(
            slot->classifier_group_deltas[projection]);
        const std::uint8_t source_mask =
            static_cast<std::uint8_t>(projection_word);
        const std::uint8_t selected_count =
            static_cast<std::uint8_t>(projection_word >> 8);
        const std::uint8_t selected_bits = byte_compress[
            (static_cast<std::uint32_t>(source_mask) << 8) |
            host_row[source_byte]];
        pending |= static_cast<std::uint32_t>(selected_bits) << pending_bits;
        pending_bits =
            static_cast<std::uint8_t>(pending_bits + selected_count);
        if (pending_bits >= 8) {
          if (output_byte >= device_row_bytes) return TicketStatus::kError;
          device_row[output_byte++] = static_cast<std::uint8_t>(pending);
          pending >>= 8;
          pending_bits = static_cast<std::uint8_t>(pending_bits - 8);
        }
      }
      if (pending_bits != 0) {
        if (output_byte >= device_row_bytes) return TicketStatus::kError;
        device_row[output_byte++] = static_cast<std::uint8_t>(pending);
      }
      if (output_byte != device_row_bytes) return TicketStatus::kError;
    }
  }
  layout.input_bytes = cursor;
  if (slot->ranged_applications &&
      (!ReserveTransfer<std::int32_t>(slot->application_count, transfer_capacity, &cursor, &layout.application_sources_offset) ||
       !ReserveTransfer<std::int32_t>(slot->application_count, transfer_capacity, &cursor, &layout.application_targets_offset) ||
       !ReserveTransfer<std::int32_t>(slot->application_count, transfer_capacity, &cursor, &layout.application_groups_offset)))
    return TicketStatus::kOversize;
  // Device outputs are fully overwritten by their kernels. Reserve address
  // space without touching pinned host memory or extending the H2D prefix.
  if (!ReserveTransfer<std::int32_t>(slot->cell_count, transfer_capacity,
                                     &cursor,
                                     &layout.viability_target_offset) ||
      !ReserveTransfer<std::int32_t>(slot->cell_count, transfer_capacity,
                                     &cursor,
                                     &layout.viability_source_offset) ||
      !ReserveTransfer<std::uint8_t>(group_support_count,
                                     transfer_capacity, &cursor,
                                     &layout.group_support_offset)) {
    return TicketStatus::kOversize;
  }
  if (cursor > std::numeric_limits<std::uint64_t>::max() ||
      packed_bytes > std::numeric_limits<std::uint32_t>::max() ||
      slot->packed_class_count > std::numeric_limits<std::uint32_t>::max() ||
      slot->token_count > std::numeric_limits<std::uint32_t>::max() ||
      slot->device_application_count >
          std::numeric_limits<std::uint32_t>::max() ||
      slot->cell_count > std::numeric_limits<std::uint32_t>::max() ||
      group_support_count > std::numeric_limits<std::uint32_t>::max())
    return TicketStatus::kOversize;
  layout.logical_bytes = cursor;
  layout.packed_row_byte_count = static_cast<std::uint32_t>(packed_bytes);
  layout.packed_class_count =
      static_cast<std::uint32_t>(slot->packed_class_count);
  layout.token_id_count = static_cast<std::uint32_t>(slot->token_count);
  layout.application_count =
      static_cast<std::uint32_t>(slot->device_application_count);
  layout.cell_count = static_cast<std::uint32_t>(slot->cell_count);
  layout.group_support_count =
      static_cast<std::uint32_t>(group_support_count);
  layout.group_count =
      static_cast<std::uint32_t>(slot->device_group_count);
  layout.horizon = slot->horizon;
  layout.start_cell = slot->start_cell;
  if (prepare_only && layout.logical_bytes > slot->transfer_capacity) {
    std::uint8_t* data = nullptr;
    std::size_t capacity = 0;
    const auto grown = slot->transfer_growth(
        slot->request_identity, slot->generation, cursor, &data, &capacity);
    if (grown != TicketStatus::kReady) return grown;
    if (!data || capacity < cursor) return TicketStatus::kError;
    slot->transfer_data = data;
    slot->transfer_capacity = capacity;
    slot->support_prefix_initialized = false;
  }
  slot->transfer_layout = layout;
  return TicketStatus::kReady;
}

TicketStatus PersistentPlannerService::MaterializeExecutor(
    Slot* slot, const choice_frontier::RerootableTopologyOutput& output,
    std::uint32_t* error_code) {
  if (error_code == nullptr) return TicketStatus::kError;
  *error_code = 0;
  if (slot == nullptr) {
    *error_code = 1;
    return TicketStatus::kError;
  }
  slot->deferred_applications = slot->applications_in_transfer = false;
  slot->ranged_applications = slot->host_applications_ready = false;
  slot->application_range_count = 0;
  slot->application_run_count = 0;
  planner_diagnostics::PhaseClock executor_clock(slot->Diagnostics(), planner_diagnostics::kExecutorCells);
  // Legacy Phase-2 snapshots remain valid for their CPU classifier tests but
  // deliberately cannot be published as a production solver descriptor.
  if (snapshot_->state_core_ids.empty()) {
    slot->cell_count = 0;
    slot->application_count = 0;
    slot->active_core_count = 0;
    slot->device_application_count = 0;
    slot->device_group_count = 0;
    slot->start_cell = 0;
    return TicketStatus::kReady;
  }
  const std::size_t core_count = snapshot_->edge_offsets.size() - 1;
  if (output.active_count == 0 || output.word_stride == 0 ||
      output.active_count > slot->active_rows.size() ||
      output.active_count >
          slot->compact_reachable.size() / output.word_stride ||
      output.active_count >
          slot->compact_productive.size() / output.word_stride ||
      slot->core_offsets.size() < core_count + 1 ||
      slot->active_row_lookup.empty()) {
    *error_code = 3;
    return TicketStatus::kError;
  }

  // Expand exact cells once in active-row order. This simultaneously emits
  // terminal flags, active-core boundaries and the target lookup index. The
  // former generic path counted cells first, expanded them in a second pass,
  // then rescanned them to recover terminal flags.
  if (++slot->cell_index_epoch == 0) {
    std::fill(slot->active_row_lookup.begin(), slot->active_row_lookup.end(), 0);
    for (auto& entry : slot->row_resolutions) entry.epoch = 0;
    slot->cell_index_epoch = 1;
  }
  const std::uint32_t cell_index_epoch = slot->cell_index_epoch;
  if (slot->elastic_topology) {
    std::size_t required = 0;
    for (std::size_t index = 0; index < output.active_count * output.word_stride; ++index) {
      required += Popcount64(slot->compact_reachable[index]);
      if (required > std::size_t{INT32_MAX} + 1) {
        *error_code = 2; return TicketStatus::kOversize;
      }
    }
    if (required > slot->cell_environments.size()) slot->cell_environments.resize(required);
    if (required > slot->terminal_cells.size()) slot->terminal_cells.resize(required);
  }
  const std::size_t cell_capacity =
      std::min(slot->terminal_cells.size(), slot->cell_environments.size());
  slot->active_core_count = 0;
  std::size_t cell_count = 0;
  std::uint32_t current_core = 0;
  bool have_core = false;
  for (std::size_t active_index = 0; active_index < output.active_count;
       ++active_index) {
    const std::uint32_t row = slot->active_rows[active_index];
    if (row >= snapshot_->state_core_ids.size() ||
        (active_index != 0 &&
         slot->active_rows[active_index - 1] >= row)) {
      *error_code = 3;
      return TicketStatus::kError;
    }
    const std::uint32_t core = snapshot_->state_core_ids[row];
    if (core >= core_count || (have_core && core < current_core)) {
      *error_code = 3;
      return TicketStatus::kError;
    }
    if (!have_core || core != current_core) {
      if (have_core) {
        slot->core_offsets[current_core + 1] = cell_count;
        slot->core_active_row_offsets[current_core + 1] = active_index;
      }
      if (slot->active_core_count >= slot->active_cores.size()) {
        *error_code = 2;
        return TicketStatus::kOversize;
      }
      current_core = core;
      have_core = true;
      slot->active_cores[slot->active_core_count++] = core;
      slot->core_offsets[core] = cell_count;
      slot->core_active_row_offsets[core] = active_index;
    }
    slot->active_row_cell_offsets[active_index] = cell_count;
    slot->active_row_lookup[row] =
        (static_cast<std::uint64_t>(cell_index_epoch) << 32) | active_index;
    const auto* reachable = slot->compact_reachable.data() +
                            active_index * output.word_stride;
    const auto* productive = slot->compact_productive.data() +
                             active_index * output.word_stride;
    for (std::size_t word_index = 0; word_index < output.word_stride;
         ++word_index) {
      slot->cell_word_ranks[active_index * output.word_stride + word_index] =
          static_cast<std::uint32_t>(cell_count -
              slot->active_row_cell_offsets[active_index]);
      std::uint64_t word = reachable[word_index];
      while (word != 0) {
#if defined(_MSC_VER)
        unsigned bit = 0;
        while (((word >> bit) & 1U) == 0) ++bit;
#else
        const unsigned bit = static_cast<unsigned>(__builtin_ctzll(word));
#endif
        const std::size_t environment = word_index * 64 + bit;
        if (environment >= output.registry_count ||
            environment > std::numeric_limits<std::uint32_t>::max()) {
          *error_code = 3;
          return TicketStatus::kError;
        }
        if (cell_count >= cell_capacity ||
            cell_count > static_cast<std::size_t>(
                             std::numeric_limits<std::int32_t>::max())) {
          *error_code = 2;
          return TicketStatus::kOversize;
        }
        slot->cell_environments[cell_count] = static_cast<std::uint32_t>(environment);
        slot->terminal_cells[cell_count] = static_cast<std::uint8_t>(
            slot->has_terminal_coordinate
                ? row == slot->terminal_row && environment == slot->terminal_environment
                : ((productive[word_index] >> bit) & UINT64_C(1)) != 0);
        ++cell_count;
        word &= word - 1;
      }
    }
  }
  if (!have_core || cell_count == 0) {
    *error_code = 3;
    return TicketStatus::kError;
  }
  slot->core_offsets[current_core + 1] = cell_count;
  slot->core_active_row_offsets[current_core + 1] = output.active_count;
  slot->active_row_cell_offsets[output.active_count] = cell_count;
  const std::size_t expected_group_count = slot->group_count;

  // Count the old Cartesian workload without materializing it. Capacity is
  // charged only to valid applications, not this candidate upper bound.
  slot->candidate_application_count = 0;
  slot->visited_application_count = 0;
  for (std::size_t i = 0; i < slot->active_core_count; ++i) {
    const auto core = slot->active_cores[i];
    const auto sources = slot->core_offsets[core + 1] - slot->core_offsets[core];
    const auto edges = snapshot_->edge_offsets[core + 1] - snapshot_->edge_offsets[core];
    slot->candidate_application_count += static_cast<std::uint64_t>(sources) * edges;
  }

  auto find_row = [&](std::uint32_t core, std::int64_t continuation) -> std::int64_t {
    planner_diagnostics::Count(slot->Diagnostics(), planner_diagnostics::kTargetQueries);
    if (continuation < 0 || static_cast<std::uint64_t>(continuation) > UINT32_MAX)
      return -1;
    if (core + std::uint64_t{1} >= slot->schema_core_row_offsets.size()) return -1;
    const auto key = (static_cast<std::uint64_t>(core) << 32) |
                     static_cast<std::uint32_t>(continuation);
    auto& memo = slot->row_resolutions[HashCell(core, continuation, 0) &
                                     (slot->row_resolutions.size() - 1)];
    if (memo.epoch == cell_index_epoch && memo.key == key) {
      planner_diagnostics::Count(slot->Diagnostics(), planner_diagnostics::kTargetRowHits);
      return memo.row;
    }
    std::size_t first = slot->schema_core_row_offsets[core];
    const auto stop = slot->schema_core_row_offsets[core + 1];
    std::size_t last = stop;
    const auto target = std::make_pair(core, static_cast<std::uint32_t>(continuation));
    while (first < last) {
      const auto middle = first + (last - first) / 2;
      if (std::make_pair(snapshot_->state_core_ids[middle],
                         snapshot_->state_continuation_ids[middle]) < target)
        first = middle + 1;
      else last = middle;
    }
    if (first == stop ||
        snapshot_->state_core_ids[first] != core ||
        snapshot_->state_continuation_ids[first] != continuation) {
      memo = {key, -1, cell_index_epoch};
      return -1;
    }
    const auto entry = slot->active_row_lookup[first];
    const auto row = static_cast<std::uint32_t>(entry >> 32) == cell_index_epoch
        ? static_cast<std::int32_t>(entry) : -1;
    memo = {key, row, cell_index_epoch};
    return row;
  };
  auto find_cell_in_row = [&](std::int64_t row, std::uint32_t environment) -> std::int64_t {
    if (row < 0 || environment >= output.registry_count) return -1;
    const auto offset = static_cast<std::size_t>(row) * output.word_stride + environment / 64;
    const auto word = slot->compact_reachable[offset];
    const auto bit = UINT64_C(1) << (environment % 64);
    if ((word & bit) == 0) return -1;
    return slot->active_row_cell_offsets[row] + slot->cell_word_ranks[offset] +
        Popcount64(word & (bit - 1));
  };

  std::size_t application = 0;
  std::size_t device_group_count = 0;
  std::size_t group = 0;
  auto topology = snapshot_->PackedChoiceProgramView();
  const choice_frontier::RerootableTopologyRegistryIndexView registry_index{
      {slot->registry_specs.data(), slot->registry_specs.size()},
      {slot->registry_masks.data(), slot->registry_masks.size()},
      {slot->registry_parents.data(), slot->registry_parents.size()},
      {slot->registry_depths.data(), slot->registry_depths.size()},
      output.registry_count,
      {slot->registry_hash_indices.data(), slot->registry_hash_indices.size()},
      {slot->registry_hash_stamps.data(), slot->registry_hash_stamps.size()},
      slot->topology_state.registry_hash_epoch,
      {slot->scratch_specs.data(), slot->scratch_specs.size()},
      {slot->scratch_masks.data(), slot->scratch_masks.size()},
      {slot->scratch_parents.data(), slot->scratch_parents.size()},
      {slot->scratch_depths.data(), slot->scratch_depths.size()},
      {slot->resolver_hash_indices.data(), slot->resolver_hash_indices.size()},
      {slot->resolver_hash_stamps.data(), slot->resolver_hash_stamps.size()},
      &slot->resolver_hash_epoch,
      slot->Diagnostics(),
  };
  if (++slot->effect_resolution_epoch == 0) {
    for (auto& entry : slot->effect_resolutions) entry.epoch = 0;
    for (auto& entry : slot->continuation_resolutions) entry.epoch = 0;
    for (auto& entry : slot->transition_resolutions) entry.epoch = 0;
    for (auto& entry : slot->bound_effect_templates) entry.epoch = 0;
    for (auto& entry : slot->row_recipe_memos) entry.epoch = 0;
    slot->effect_resolution_epoch = 1;
  }
  // Bound the number of row recipes using core geometry, not a second
  // application traversal. Oversize run metadata keeps the ordinary emitter.
  std::size_t run_bound = 0;
  for (std::size_t i = 0; i < slot->active_core_count; ++i) {
    const auto core = slot->active_cores[i];
    const std::size_t rows = slot->core_active_row_offsets[core + 1] - slot->core_active_row_offsets[core];
    const std::size_t edges = snapshot_->edge_offsets[core + 1] - snapshot_->edge_offsets[core];
    if (rows && edges > (slot->application_runs.size() - run_bound) / rows) {
      run_bound = slot->application_runs.size() + 1; break;
    }
    run_bound += edges * rows;
  }
  slot->deferred_applications = slot->shared_predicates && slot->transfer_leased && run_bound <= slot->application_runs.size();
  // Small BLOCKs retain the existing direct path (no extra launch). Large
  // native transfers use exact affine ranges and bounded fallback if their
  // geometry is fragmented. Host-only/generic descriptors remain unchanged.
  slot->ranged_applications = slot->shared_predicates && slot->transfer_leased &&
      slot->candidate_application_count >= 4096 && output.registry_count > 1 &&
      !snapshot_->application_template_offsets.empty();
  const bool range_candidate = slot->ranged_applications;
  slot->row_recipe_count = 0;
  if (range_candidate) slot->deferred_applications = false;
  std::size_t arena_count = 0;
  std::size_t transition_misses = 0;
  bool transition_enabled = !range_candidate, transition_reused = false;
  executor_clock.Next(planner_diagnostics::kExecutorApplications);
  const auto parallel_status = ParallelApplications(slot, output);
  if (parallel_status != TicketStatus::kReady && parallel_status != TicketStatus::kBusy) {
    *error_code = 18; return parallel_status;
  }
  if (parallel_status == TicketStatus::kReady) {
    application = slot->application_count;
    device_group_count = slot->device_group_count;
    group = slot->group_count;
  }
  for (std::size_t active_core = 0; active_core < slot->active_core_count;
       ++active_core) {
    if (parallel_status == TicketStatus::kReady) break;
    const std::size_t core = slot->active_cores[active_core];
    const bool row_recipes_enabled = range_candidate && !slot->row_recipe_memos.empty() &&
        core < snapshot_->application_recipe_cores.size() && snapshot_->application_recipe_cores[core];
    if (row_recipes_enabled) transition_enabled = false;
    const std::size_t source_begin =
        static_cast<std::size_t>(slot->core_offsets[core]);
    const std::size_t source_end =
        static_cast<std::size_t>(slot->core_offsets[core + 1]);
    if (source_begin == source_end) continue;
    const bool templated = !snapshot_->application_template_offsets.empty() &&
        snapshot_->application_template_offsets[core] != UINT64_MAX;
    const auto template_width = templated
        ? snapshot_->application_core_rows[core + 1] - snapshot_->application_core_rows[core] : 0;
    slot->replay_edge_application_offsets[snapshot_->edge_offsets[core]] = application;
    for (std::uint32_t edge = snapshot_->edge_offsets[core];
         edge < snapshot_->edge_offsets[core + 1]; ++edge, ++group) {
      if (slot->cancel_requested.load(std::memory_order_relaxed))
        return TicketStatus::kCanceled;
      if (group >= capacities_.group_capacity ||
          group >= static_cast<std::size_t>(
                       std::numeric_limits<std::int32_t>::max())) {
        *error_code = 5;
        return TicketStatus::kOversize;
      }
      std::int32_t device_group = -1;
      const std::uint32_t continuation_program =
          snapshot_->edge_continuation_program_ids[edge];
      if (continuation_program >= snapshot_->continuation_kinds.size()) {
        *error_code = 7;
        return TicketStatus::kError;
      }
      const std::int64_t source_domain =
          snapshot_->continuation_source_counts[continuation_program];
      const std::int64_t guard_start =
          snapshot_->continuation_guard_offsets[continuation_program];
      const std::int64_t guard_stop =
          snapshot_->continuation_guard_offsets[continuation_program + 1];
      const std::int64_t table_start =
          snapshot_->continuation_table_offsets[continuation_program];
      const std::int64_t table_stop =
          snapshot_->continuation_table_offsets[continuation_program + 1];
      if (source_domain < 0 || guard_start < 0 || guard_stop < guard_start ||
          table_start < 0 || table_stop < table_start) {
        *error_code = 8;
        return TicketStatus::kError;
      }
      const auto target_core = snapshot_->edge_target_core_ids[edge];
      const auto effect = snapshot_->edge_choice_effect_ids[edge];
      // Packed cold output represents the empty effect with an ordinary
      // effect ID, not necessarily -1. Its interpreter has zero steps and
      // returns the input environment unchanged. Do not memoize/resolve it
      // once per cell, or miss the affine whole-row path because of its ID.
      const bool identity_effect = effect == -1 ||
          snapshot_->packed_choice_effect_step_offsets[effect] ==
              snapshot_->packed_choice_effect_step_offsets[effect + 1];
      // One continuation row can contain thousands of choice environments.
      // Resolve its guard and continuation once, before enumerating any of
      // those cells. Invalid rows never enter the effect/target loop.
      for (std::size_t row_index = slot->core_active_row_offsets[core];
           row_index < slot->core_active_row_offsets[core + 1]; ++row_index) {
        std::int64_t bound_target_row = -1;
        std::int64_t target_continuation = -1;
        bool valid = false;
        if (templated) {
          const auto target = snapshot_->application_template_targets[
              snapshot_->application_template_offsets[core] +
              std::size_t{edge - snapshot_->edge_offsets[core]} * template_width +
              slot->active_rows[row_index] - snapshot_->application_core_rows[core]];
          if (target >= 0) {
            const auto entry = slot->active_row_lookup[target];
            bound_target_row = static_cast<std::uint32_t>(entry >> 32) == cell_index_epoch
                ? static_cast<std::int32_t>(entry) : -1;
            valid = bound_target_row >= 0;
          }
          planner_diagnostics::Count(slot->Diagnostics(), planner_diagnostics::kTemplateRows);
        } else {
          const auto source_continuation = snapshot_->state_continuation_ids[slot->active_rows[row_index]];
          const auto key = (static_cast<std::uint64_t>(continuation_program) << 32) | source_continuation;
          auto& memo = slot->continuation_resolutions[
              HashCell(continuation_program, 0, source_continuation) & (slot->continuation_resolutions.size() - 1)];
          if (memo.epoch == slot->effect_resolution_epoch && memo.key == key) {
            valid = memo.valid;
            target_continuation = memo.target;
          } else {
            target_continuation = ResolveApplicationContinuation(*snapshot_, continuation_program, source_continuation);
            valid = target_continuation >= 0 && target_continuation <= UINT32_MAX;
            memo = {key, valid ? static_cast<std::uint32_t>(target_continuation) : 0, slot->effect_resolution_epoch, valid};
          }
        }
        if (!valid) continue;
        const auto first = slot->active_row_cell_offsets[row_index];
        const auto last = slot->active_row_cell_offsets[row_index + 1];
        slot->visited_application_count += last - first;
        const auto target_row = templated ? bound_target_row : find_row(target_core, target_continuation);
        if (target_row < 0) {
          planner_diagnostics::Count(slot->Diagnostics(), planner_diagnostics::kMissingTargetCells, last - first);
          continue;
        }
        const auto ensure_group = [&]() {
          if (device_group >= 0) return true;
          if (device_group_count >= slot->device_group_original_ids.size() || device_group_count > INT32_MAX) return false;
          device_group = static_cast<std::int32_t>(device_group_count);
          if (slot->shared_predicates) slot->device_group_predicate_ids[device_group_count] = snapshot_->edge_predicate_ids[edge];
          slot->device_group_original_ids[device_group_count++] = static_cast<std::uint32_t>(group);
          return true;
        };
        // Keep the original O(words) whole-row identity fast path ahead of
        // all memo/bit-rank work; most dense identity rows need just one run.
        if (range_candidate && identity_effect &&
            std::equal(slot->compact_reachable.data() + row_index * output.word_stride,
                       slot->compact_reachable.data() + (row_index + 1) * output.word_stride,
                       slot->compact_reachable.data() + target_row * output.word_stride)) {
          const auto count = last - first;
          if (count > slot->application_capacity - application || count > UINT32_MAX - application || !ensure_group()) {
            *error_code = 18; return TicketStatus::kOversize;
          }
          slot->EmitApplicationRange(application, count, first, slot->active_row_cell_offsets[target_row], device_group);
          application += count;
          continue;
        }
        const auto recipe_effect = identity_effect ? -1 : effect;
        Slot::RowRecipeMemo* recipe = row_recipes_enabled && last - first > 1
            ? &slot->row_recipe_memos[HashCell(static_cast<std::uint32_t>(target_row),
                 static_cast<std::uint32_t>(recipe_effect), static_cast<std::uint32_t>(row_index)) &
                (slot->row_recipe_memos.size() - 1)] : nullptr;
        if (recipe && recipe->epoch == slot->effect_resolution_epoch && recipe->source == row_index &&
            recipe->target == target_row && recipe->effect == recipe_effect) {
          if (recipe->applications > slot->application_capacity - application || recipe->applications > UINT32_MAX - application) {
            *error_code = 18; return TicketStatus::kOversize;
          }
          if (recipe->applications && !ensure_group()) { *error_code = 15; return TicketStatus::kOversize; }
          for (std::size_t k = recipe->first; k < recipe->first + recipe->count; ++k) {
            const auto& run = slot->row_recipes[k];
            slot->EmitApplicationRange(application, run.count, run.source, run.target, device_group);
            application += run.count;
          }
          planner_diagnostics::Count(slot->Diagnostics(), planner_diagnostics::kTransitionHits);
          planner_diagnostics::Count(slot->Diagnostics(), planner_diagnostics::kTransitionCells, recipe->applications);
          continue;
        }
        const auto recipe_begin = slot->row_recipe_count;
        const auto application_begin = application;
        bool save_recipe = recipe && recipe_begin < slot->row_recipes.size();
        const auto emit_recipe = [&](std::uint32_t source, std::uint32_t target, std::uint32_t count) {
          if (!count) return true;
          if (count > slot->application_capacity - application || count > UINT32_MAX - application || !ensure_group()) return false;
          if (save_recipe) {
            if (slot->row_recipe_count > recipe_begin &&
                slot->row_recipes[slot->row_recipe_count - 1].source + slot->row_recipes[slot->row_recipe_count - 1].count == source &&
                slot->row_recipes[slot->row_recipe_count - 1].target + slot->row_recipes[slot->row_recipe_count - 1].count == target) {
              slot->row_recipes[slot->row_recipe_count - 1].count += count;
            } else if (slot->row_recipe_count < slot->row_recipes.size()) {
              slot->row_recipes[slot->row_recipe_count++] = {source, target, count};
            } else {
              save_recipe = false; slot->row_recipe_count = recipe_begin;
            }
          }
          slot->EmitApplicationRange(application, count, source, target, device_group);
          application += count;
          return true;
        };
        const auto finish_recipe = [&]() {
          if (save_recipe) *recipe = {static_cast<std::uint32_t>(row_index), static_cast<std::uint32_t>(target_row),
              static_cast<std::uint32_t>(recipe_begin), static_cast<std::uint32_t>(slot->row_recipe_count - recipe_begin),
              static_cast<std::uint32_t>(application - application_begin), slot->effect_resolution_epoch, recipe_effect};
        };
        // Only the symmetric difference breaks contiguous cell ranks. Gaps
        // absent from both sets do not. Unequal rows need no per-cell lookup.
        if (range_candidate && slot->ranged_applications && identity_effect &&
            last - first >= 4 * output.word_stride) {
          for (std::size_t w = 0; w < output.word_stride; ++w) {
            const auto s = slot->compact_reachable[row_index * output.word_stride + w];
            const auto t = slot->compact_reachable[target_row * output.word_stride + w];
            if (!planner::EmitIdentityWordRanges(s, t,
                first + slot->cell_word_ranks[row_index * output.word_stride + w],
                slot->active_row_cell_offsets[target_row] + slot->cell_word_ranks[target_row * output.word_stride + w],
                emit_recipe)) { *error_code = 18; return TicketStatus::kOversize; }
          }
          finish_recipe();
          continue;
        }
        Slot::TransitionResolution uncached_transition;
        auto& transition = transition_enabled ? slot->transition_resolutions[
            (HashCell(target_core, continuation_program, static_cast<std::uint32_t>(row_index)) ^
             HashCell(static_cast<std::uint32_t>(effect), 0, 0)) &
            (slot->transition_resolutions.size() - 1)] : uncached_transition;
        if (transition.epoch == slot->effect_resolution_epoch &&
            transition.source_row == row_index && transition.target_core == target_core &&
            transition.continuation == continuation_program && transition.effect == effect) {
          transition_reused = true;
          planner_diagnostics::Count(slot->Diagnostics(), planner_diagnostics::kTransitionHits);
          planner_diagnostics::Count(slot->Diagnostics(), planner_diagnostics::kTransitionCells, last - first);
          const auto count = transition.count;
          if (count > slot->application_capacity - application ||
              count > UINT32_MAX - application) {
            *error_code = 18;
            return TicketStatus::kOversize;
          }
          if (count && device_group < 0) {
            if (device_group_count >= slot->device_group_original_ids.size() ||
                device_group_count > static_cast<std::size_t>(INT32_MAX)) {
              *error_code = 15; return TicketStatus::kOversize;
            }
            device_group = static_cast<std::int32_t>(device_group_count);
            if (slot->shared_predicates)
              slot->device_group_predicate_ids[device_group_count] = snapshot_->edge_predicate_ids[edge];
            slot->device_group_original_ids[device_group_count++] = static_cast<std::uint32_t>(group);
          }
          if (count) {
            if (slot->deferred_applications) {
              slot->application_runs[slot->application_run_count++] = {transition.first, count, static_cast<std::uint32_t>(device_group)};
            } else {
              slot->EnsureApplicationStorage(application + count);
              std::copy_n(slot->application_sources.data() + transition.first, count,
                          slot->application_sources.data() + application);
              std::copy_n(slot->application_targets.data() + transition.first, count,
                          slot->application_targets.data() + application);
              std::fill_n(slot->device_application_groups.data() + application, count, device_group);
              if (!slot->derive_classifier_from_snapshot)
                std::fill_n(slot->application_groups.data() + application, count, static_cast<std::int32_t>(group));
            }
          }
          application += count;
          continue;
        }
        // Unique templates are common in real schemas. Bound the trial cost
        // instead of paying two hashes and a run record for every edge when
        // this ticket has shown no reuse. No S/T relocation is necessary:
        // without a hit, the compact arena is already the exact final order.
        if (transition_enabled && !transition_reused && ++transition_misses == 256) {
          transition_enabled = false;
          if (slot->deferred_applications) {
            if (arena_count != application) return TicketStatus::kError;
            std::size_t emitted = 0;
            for (std::size_t i = 0; i < slot->application_run_count; ++i) {
              const auto& run = slot->application_runs[i];
              std::fill_n(slot->device_application_groups.data() + emitted, run.count,
                          static_cast<std::int32_t>(run.group));
              emitted += run.count;
            }
            if (emitted != application) return TicketStatus::kError;
            slot->deferred_applications = false;
            slot->application_run_count = 0;
          }
        }
        transition = {static_cast<std::uint32_t>(row_index), target_core, continuation_program,
                      effect, static_cast<std::uint32_t>(slot->deferred_applications ? arena_count : application), 0, slot->effect_resolution_epoch};
        Slot::BoundEffectTemplate* bound_effect = nullptr;
        if (!identity_effect && output.registry_count <= 64 && !slot->bound_effect_templates.empty()) {
          bound_effect = &slot->bound_effect_templates[
              static_cast<std::uint32_t>(effect) & (slot->bound_effect_templates.size() - 1)];
          if (bound_effect->epoch != slot->effect_resolution_epoch || bound_effect->effect != static_cast<std::uint32_t>(effect)) {
            bound_effect->effect = static_cast<std::uint32_t>(effect);
            bound_effect->epoch = slot->effect_resolution_epoch;
            bound_effect->known = bound_effect->valid = 0;
          }
        }
        for (std::size_t source = first; source < last; ++source) {
          const auto source_environment = slot->cell_environments[source];
          bool valid = true;
          std::uint32_t target_environment = source_environment;
          auto effect_status = choice_frontier::Status::kOk;
          planner_diagnostics::Count(slot->Diagnostics(), identity_effect
              ? planner_diagnostics::kIdentityApplications : planner_diagnostics::kEffectCalls);
          if (!identity_effect) {
            if (bound_effect) {
              const auto bit = UINT64_C(1) << source_environment;
              if (bound_effect->known & bit) {
                valid = (bound_effect->valid & bit) != 0;
                target_environment = bound_effect->targets[source_environment];
                planner_diagnostics::Count(slot->Diagnostics(), planner_diagnostics::kEffectHits);
                planner_diagnostics::Count(slot->Diagnostics(), planner_diagnostics::kBoundEffectHits);
              } else {
                effect_status = choice_frontier::ResolveChoiceEffectIndexedTrusted(
                    topology, registry_index, source_environment, effect, &valid, &target_environment);
                if (effect_status == choice_frontier::Status::kOk) {
                  bound_effect->known |= bit;
                  if (valid) bound_effect->valid |= bit;
                  bound_effect->targets[source_environment] = target_environment;
                }
              }
            } else {
              const auto key = (static_cast<std::uint64_t>(static_cast<std::uint32_t>(effect)) << 32) |
                               source_environment;
              auto& memo = slot->effect_resolutions[
                  HashCell(static_cast<std::uint32_t>(effect), 0, source_environment) &
                  (slot->effect_resolutions.size() - 1)];
              if (memo.epoch == slot->effect_resolution_epoch && memo.key == key) {
                planner_diagnostics::Count(slot->Diagnostics(), planner_diagnostics::kEffectHits);
                valid = memo.valid;
                target_environment = memo.target;
              } else {
                effect_status = choice_frontier::ResolveChoiceEffectIndexedTrusted(
                    topology, registry_index, source_environment,
                    effect, &valid, &target_environment);
                if (effect_status == choice_frontier::Status::kOk)
                  memo = {key, target_environment, slot->effect_resolution_epoch, valid};
              }
            }
          }
          if (effect_status != choice_frontier::Status::kOk) {
            *error_code = effect_status ==
                                  choice_frontier::Status::kInsufficientOutput
                              ? 9
                              : 10;
            return effect_status == choice_frontier::Status::kInsufficientOutput
                       ? TicketStatus::kOversize
                       : TicketStatus::kError;
          }
          std::int64_t target = -1;
          if (valid) {
            target = find_cell_in_row(target_row, target_environment);
          }
          if (valid && target >= 0) {
            if (row_recipes_enabled) {
              if (!emit_recipe(source, target, 1)) { *error_code = 18; return TicketStatus::kOversize; }
              continue;
            }
            if (application >= slot->application_capacity ||
                application >= std::numeric_limits<std::uint32_t>::max()) {
              slot->cell_count = cell_count;
              slot->application_count = application + 1;
              *error_code = 18;
              return TicketStatus::kOversize;
            }
            if (device_group < 0) {
              if (device_group_count >= slot->device_group_original_ids.size() ||
                  device_group_count >
                      static_cast<std::size_t>(
                          std::numeric_limits<std::int32_t>::max())) {
                *error_code = 15;
                return TicketStatus::kOversize;
              }
              device_group = static_cast<std::int32_t>(device_group_count);
              if (slot->shared_predicates)
                slot->device_group_predicate_ids[device_group_count] = snapshot_->edge_predicate_ids[edge];
              slot->device_group_original_ids[device_group_count++] =
                  static_cast<std::uint32_t>(group);
            }
            const auto stored = slot->deferred_applications ? arena_count++ : application;
            if (slot->ranged_applications) slot->EmitApplicationRange(application, 1, source, target, device_group);
            else {
              slot->EnsureApplicationStorage(stored + 1);
              slot->application_sources[stored] = static_cast<std::int32_t>(source);
              slot->application_targets[stored] = static_cast<std::int32_t>(target);
            }
            if (!slot->derive_classifier_from_snapshot)
              slot->application_groups[application] = static_cast<std::int32_t>(group);
            if (!slot->ranged_applications && !slot->deferred_applications) slot->device_application_groups[application] = device_group;
            ++application;
          }
        }
        finish_recipe();
        transition.count = static_cast<std::uint32_t>((slot->deferred_applications ? arena_count : application) - transition.first);
        if (slot->deferred_applications && transition.count)
          slot->application_runs[slot->application_run_count++] = {transition.first, transition.count, static_cast<std::uint32_t>(device_group)};
      }
      slot->replay_edge_application_offsets[edge + 1] = application;
      slot->replay_edge_groups[edge] = slot->derive_classifier_from_snapshot
          ? device_group : (device_group < 0 ? -1 : static_cast<std::int32_t>(group));
      // A fragmented ticket must not construct millions of range records
      // only to expand all of them at the end. Use the same byte admission
      // rule after a bounded prefix, then keep the exact ordinary emitter.
      // A later compressible region may forgo compression, never semantics.
      if (slot->ranged_applications && application >= 4096 &&
          slot->application_range_count * sizeof(FaDecodeApplicationRangeV1) >= application * 8) {
        slot->ExpandApplicationRanges();
        slot->ranged_applications = false;
        transition_enabled = !row_recipes_enabled;
      }
    }
  }
  if (!slot->derive_classifier_from_snapshot &&
      group != expected_group_count) {
    *error_code = 6;
    return TicketStatus::kError;
  }
  slot->group_count = group;

  const std::uint32_t start_core = snapshot_->state_core_ids[slot->start_row];
  const std::uint32_t start_continuation =
      snapshot_->state_continuation_ids[slot->start_row];
  const std::int64_t start =
      find_cell_in_row(find_row(start_core, start_continuation), slot->start_environment);
  if (start < 0) {
    *error_code = 13;
    return TicketStatus::kError;
  }
  slot->cell_count = cell_count;
  slot->application_count = application;
  slot->device_application_count = application;
  slot->device_group_count = device_group_count;
  // Only transfer ranges when they eliminate meaningful traffic. Fragmented
  // geometry expands on CPU once, under the same executor timing window.
  if (slot->ranged_applications && slot->application_range_count * sizeof(FaDecodeApplicationRangeV1) >= application * 8) {
    slot->ExpandApplicationRanges();
    slot->ranged_applications = false;
  }
  planner_diagnostics::Count(slot->Diagnostics(), planner_diagnostics::kApplicationRuns, slot->application_run_count);
  planner_diagnostics::Count(slot->Diagnostics(), planner_diagnostics::kApplicationArenaCells,
                             slot->deferred_applications ? arena_count : application);
  slot->start_cell = static_cast<std::uint32_t>(start);
  return TicketStatus::kReady;
}

TicketStatus PersistentPlannerService::ParallelApplications(
    Slot* slot, const choice_frontier::RerootableTopologyOutput& output) {
  // Ordered count/prefix/emit: each edge retains its original multiplicity,
  // public ID and replay interval. Only disjoint CPU spans are written in
  // parallel. Dynamic registry mutation/closure resolution stays before join.
  const auto reject = [&](std::uint64_t reason) {
    planner_diagnostics::Count(slot->Diagnostics(), planner_diagnostics::kParallelAdmissionReject, reason);
    return TicketStatus::kBusy;
  };
  if (!parallel_ || !slot->shared_predicates || !slot->derive_classifier_from_snapshot ||
      slot->parallel_edges.empty() || slot->candidate_application_count < 262144 ||
      output.registry_count == 0) return reject(1);
  auto& s = *snapshot_;
  planner_diagnostics::PhaseClock clock(slot->Diagnostics(), planner_diagnostics::kParallelApplicationAdmission);
  std::size_t groups = 0, effect_cells = 0, recipe_edges = 0;
  for (std::size_t a = 0; a < slot->active_core_count; ++a) {
    const auto core = slot->active_cores[a];
    if (s.application_template_offsets[core] == UINT64_MAX) return reject(2);
    const auto edges = s.edge_offsets[core + 1] - s.edge_offsets[core];
    if (core < s.application_recipe_cores.size() && s.application_recipe_cores[core]) recipe_edges += edges;
    if (edges > slot->parallel_edges.size() - groups) return reject(3);
    groups += edges;
  }
  // Reject from O(active cores) metadata before initializing O(edges) tasks.
  planner_diagnostics::Count(slot->Diagnostics(), planner_diagnostics::kParallelAdmissionGroups, groups);
  planner_diagnostics::Count(slot->Diagnostics(), planner_diagnostics::kParallelAdmissionRecipeEdges, recipe_edges);
  if (groups < 2048) return reject(4);
  if (recipe_edges > groups / 2) return reject(5);
  if (groups > INT32_MAX) return TicketStatus::kOversize;
  // Opt-in measured trial. The conservative default prices effect binding
  // against group count; large choice registries need a work-based budget.
  // Storage grows only for admitted large tickets, never per cold schema.
  static const bool wide_effects = [] {
    const char* flag = std::getenv("FA_DECODE_PLANNER_WIDE_EFFECTS");
    return flag && std::strcmp(flag, "1") == 0;
  }();
  static const bool sparse_effects = [] {
    const char* flag = std::getenv("FA_DECODE_PLANNER_SPARSE_EFFECTS");
    return flag && std::strcmp(flag, "1") == 0;
  }();
  const bool expanded_binding = wide_effects || sparse_effects;
  const std::size_t effect_budget = expanded_binding
      ? std::min<std::size_t>(slot->candidate_application_count, std::size_t{16} << 20)
      : groups / 4;
  std::fill(slot->parallel_effect_offsets.begin(), slot->parallel_effect_offsets.end(), -1);
  std::uint64_t effect_rejection = 0;
  planner_diagnostics::Count(slot->Diagnostics(), planner_diagnostics::kParallelAdmissionEffectBudget, effect_budget);
  const auto add_effect = [&](std::uint32_t effect) {
      auto& offset = slot->parallel_effect_offsets[effect];
      if (offset >= 0) return true;
      planner_diagnostics::Count(slot->Diagnostics(), planner_diagnostics::kParallelAdmissionEffects);
      if (!expanded_binding && output.registry_count > slot->parallel_effect_targets.size() - effect_cells) {
        effect_rejection = 6; return false;
      }
      if (output.registry_count > effect_budget - effect_cells) {
        effect_rejection = 7; return false;
      }
      offset = static_cast<std::int32_t>(effect_cells);
      effect_cells += output.registry_count;
      return true;
  };
  const bool indexed = s.application_effect_offsets.size() == s.edge_offsets.size();
  for (std::size_t a = 0; a < slot->active_core_count; ++a) {
    const auto core = slot->active_cores[a];
    if (indexed) {
      for (auto i = s.application_effect_offsets[core]; i < s.application_effect_offsets[core + 1]; ++i)
        if (!add_effect(s.application_effect_ids[i])) return reject(effect_rejection);
    } else {
      for (auto edge = s.edge_offsets[core]; edge < s.edge_offsets[core + 1]; ++edge) {
        const auto effect = s.edge_choice_effect_ids[edge];
        if (effect < 0 || s.packed_choice_effect_step_offsets[effect] == s.packed_choice_effect_step_offsets[effect + 1]) continue;
        if (!add_effect(static_cast<std::uint32_t>(effect))) return reject(effect_rejection);
      }
    }
  }
  if (expanded_binding && effect_cells > slot->parallel_effect_targets.size())
    slot->parallel_effect_targets.resize(effect_cells);
  // Do not replace cheap lazy binding/row memo hits with a full environment
  // table or a second row pass. This is a cost admission, not an input limit:
  // larger/sparser registries keep the same existing exact implementation.
  clock.Next(planner_diagnostics::kParallelApplicationBind);
  const choice_frontier::RerootableTopologyRegistryIndexView registry{
      {slot->registry_specs.data(), slot->registry_specs.size()}, {slot->registry_masks.data(), slot->registry_masks.size()},
      {slot->registry_parents.data(), slot->registry_parents.size()}, {slot->registry_depths.data(), slot->registry_depths.size()}, output.registry_count,
      {slot->registry_hash_indices.data(), slot->registry_hash_indices.size()},
      {slot->registry_hash_stamps.data(), slot->registry_hash_stamps.size()}, slot->topology_state.registry_hash_epoch,
      {slot->scratch_specs.data(), slot->scratch_specs.size()}, {slot->scratch_masks.data(), slot->scratch_masks.size()},
      {slot->scratch_parents.data(), slot->scratch_parents.size()}, {slot->scratch_depths.data(), slot->scratch_depths.size()},
      {slot->resolver_hash_indices.data(), slot->resolver_hash_indices.size()},
      {slot->resolver_hash_stamps.data(), slot->resolver_hash_stamps.size()}, &slot->resolver_hash_epoch, slot->Diagnostics()};
  // Resolve only environments on source rows with a live template target.
  // Deduplicate (effect,row) unions and (effect,env) resolution. The trusted
  // resolver remains authoritative, including intermediate closure misses.
  const auto row_words = (output.active_count + 63) / 64;
  const auto effects = effect_cells / output.registry_count;
  if (sparse_effects) {
    slot->parallel_effect_needed.assign(effects * output.word_stride, 0);
    slot->parallel_effect_rows.assign(effects * row_words, 0);
    for (std::size_t a = 0; a < slot->active_core_count; ++a) {
      const auto core = slot->active_cores[a];
      const auto width = s.application_core_rows[core + 1] - s.application_core_rows[core];
      for (auto edge = s.edge_offsets[core]; edge < s.edge_offsets[core + 1]; ++edge) {
        const auto effect = s.edge_choice_effect_ids[edge];
        const auto binding = effect < 0 ? -1 : slot->parallel_effect_offsets[effect];
        if (binding < 0) continue;
        const auto e = binding / output.registry_count;
        const auto template_first = s.application_template_offsets[core] +
            std::size_t{edge - s.edge_offsets[core]} * width;
        for (auto row = slot->core_active_row_offsets[core]; row < slot->core_active_row_offsets[core + 1]; ++row) {
          const auto target = s.application_template_targets[template_first + slot->active_rows[row] - s.application_core_rows[core]];
          if (target < 0 || static_cast<std::uint32_t>(slot->active_row_lookup[target] >> 32) != slot->cell_index_epoch) continue;
          auto& seen = slot->parallel_effect_rows[e * row_words + row / 64];
          const auto bit = UINT64_C(1) << (row % 64);
          if (seen & bit) continue;
          seen |= bit;
          auto* needed = slot->parallel_effect_needed.data() + e * output.word_stride;
          const auto* source = slot->compact_reachable.data() + row * output.word_stride;
          for (std::size_t w = 0; w < output.word_stride; ++w) needed[w] |= source[w];
        }
      }
    }
  }
  for (std::size_t effect = 0; effect < slot->parallel_effect_offsets.size(); ++effect) {
    const auto offset = slot->parallel_effect_offsets[effect];
    if (offset < 0) continue;
    if (slot->cancel_requested.load(std::memory_order_relaxed)) return TicketStatus::kCanceled;
    const auto resolve = [&](std::size_t env) {
      bool valid = false; std::uint32_t target = 0;
      const auto status = choice_frontier::ResolveChoiceEffectIndexedTrusted(
          s.PackedChoiceProgramView(), registry, env, effect, &valid, &target);
      if (status != choice_frontier::Status::kOk) return false;
      slot->parallel_effect_targets[offset + env] = valid ? static_cast<std::int32_t>(target) : -1;
      return true;
    };
    if (sparse_effects) {
      std::fill_n(slot->parallel_effect_targets.data() + offset, output.registry_count, -1);
      const auto* needed = slot->parallel_effect_needed.data() +
          (offset / output.registry_count) * output.word_stride;
      for (std::size_t w = 0; w < output.word_stride; ++w) {
        auto bits = needed[w];
        while (bits) {
          const auto env = w * 64 + __builtin_ctzll(bits); bits &= bits - 1;
          if (env < output.registry_count && !resolve(env)) return reject(8);
        }
      }
    } else {
      for (std::size_t env = 0; env < output.registry_count; ++env)
        if (!resolve(env)) return reject(8);
    }
  }
  const auto visit = [&](const Slot::ParallelEdge& task, auto&& emit) {
    const auto core = task.core, edge = task.edge;
    const auto width = s.application_core_rows[core + 1] - s.application_core_rows[core];
    const auto template_first = s.application_template_offsets[core] +
        std::size_t{edge - s.edge_offsets[core]} * width;
    const auto effect = s.edge_choice_effect_ids[edge];
    const auto binding = effect < 0 ? -1 : slot->parallel_effect_offsets[effect];
    std::uint64_t visited = 0;
    for (auto row = slot->core_active_row_offsets[core]; row < slot->core_active_row_offsets[core + 1]; ++row) {
      const auto schema_target = s.application_template_targets[template_first + slot->active_rows[row] - s.application_core_rows[core]];
      if (schema_target < 0) continue;
      const auto entry = slot->active_row_lookup[schema_target];
      if (static_cast<std::uint32_t>(entry >> 32) != slot->cell_index_epoch) continue;
      const auto target_row = static_cast<std::uint32_t>(entry);
      const auto first = slot->active_row_cell_offsets[row], last = slot->active_row_cell_offsets[row + 1];
      visited += last - first;
      const auto* source_words = slot->compact_reachable.data() + row * output.word_stride;
      const auto* target_words = slot->compact_reachable.data() + target_row * output.word_stride;
      const auto target_first = slot->active_row_cell_offsets[target_row];
      if (binding < 0 && std::equal(source_words, source_words + output.word_stride, target_words)) {
        emit(first, target_first, last - first); continue;
      }
      if (binding < 0 && last - first >= 4 * output.word_stride) {
        for (std::size_t w = 0; w < output.word_stride; ++w)
          planner::EmitIdentityWordRanges(source_words[w], target_words[w],
              first + slot->cell_word_ranks[row * output.word_stride + w],
              target_first + slot->cell_word_ranks[target_row * output.word_stride + w],
              [&](auto src, auto dst, auto n) { emit(src, dst, n); return true; });
        continue;
      }
      for (auto source = first; source < last; ++source) {
        const auto env = slot->cell_environments[source];
        const auto target_env = binding < 0 ? static_cast<std::int32_t>(env) : slot->parallel_effect_targets[binding + env];
        if (target_env < 0 || static_cast<std::size_t>(target_env) >= output.registry_count) continue;
        const auto word_index = static_cast<std::size_t>(target_env) / 64;
        const auto bit = UINT64_C(1) << (target_env % 64);
        if (!(target_words[word_index] & bit)) continue;
        emit(source, target_first + slot->cell_word_ranks[target_row * output.word_stride + word_index] +
            Popcount64(target_words[word_index] & (bit - 1)), 1);
      }
    }
    return visited;
  };
  // Optional native GPU construction. The worker supplies compact topology;
  // the GPU generates and compacts actual legal applications. Returning only
  // affine ranges keeps replay and DMA ABI13 unchanged. This first experiment
  // intentionally includes its roundtrip in measured planner/E2E latency.
  static const auto gpu_build = []() -> FaDecodeGpuBuild {
    const char* path = std::getenv("FA_DECODE_PLANNER_GPU_LIBRARY");
    if (!path || !*path) return nullptr;
    void* library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!library) throw std::runtime_error(dlerror());
    auto function = reinterpret_cast<FaDecodeGpuBuild>(dlsym(library, "fa_decode_gpu_applications_v1"));
    if (!function) throw std::runtime_error("missing GPU application builder export");
    return function;
  }();
  static const bool large_ranges=[] { const char* f=std::getenv("FA_DECODE_PLANNER_LARGE_RANGES");return f && std::strcmp(f,"1")==0; }();
  if (large_ranges && sparse_effects && slot->candidate_application_count >= (std::size_t{1} << 20)) {
    const auto capacity=std::min<std::size_t>(slot->application_capacity/3,std::size_t{4}<<20);
    if(slot->application_ranges.size()<capacity) slot->application_ranges.resize(capacity);
  }
  if (gpu_build && sparse_effects && slot->transfer_leased && slot->candidate_application_count >= (std::size_t{1} << 20)) {
    clock.Next(planner_diagnostics::kGpuApplicationConstruction);
    slot->gpu_edges.resize(groups);slot->gpu_results.resize(groups);
    std::size_t i = 0;std::uint64_t candidates = 0;
    for (std::size_t a = 0; a < slot->active_core_count; ++a) {
      const auto core = slot->active_cores[a];
      const auto first = static_cast<std::uint32_t>(slot->core_offsets[core]);
      const auto last = static_cast<std::uint32_t>(slot->core_offsets[core + 1]);
      const auto width = s.application_core_rows[core + 1] - s.application_core_rows[core];
      for (auto edge = s.edge_offsets[core]; edge < s.edge_offsets[core + 1]; ++edge, ++i) {
        const auto effect = s.edge_choice_effect_ids[edge];
        slot->gpu_edges[i] = {first,last,s.application_core_rows[core],
            effect < 0 ? -1 : slot->parallel_effect_offsets[effect],
            s.application_template_offsets[core] + std::size_t{edge-s.edge_offsets[core]}*width,candidates};
        candidates += last-first;
      }
    }
    const auto cells = slot->active_row_cell_offsets[output.active_count];
    FaDecodeGpuInput input{};
    input.groups=groups;input.rows=output.active_count;input.cells=cells;
    input.registry=output.registry_count;input.stride=output.word_stride;input.epoch=slot->cell_index_epoch;input.candidates=candidates;
    const auto span = [](const auto& v, std::size_t n) { return FaDecodeGpuSpan{v.data(),n*sizeof(v[0])}; };
    input.columns[kGpuEdges]=span(slot->gpu_edges,groups);
    input.columns[kGpuRows]=span(slot->active_rows,output.active_count);
    input.columns[kGpuRowOffsets]=span(slot->active_row_cell_offsets,output.active_count+1);
    input.columns[kGpuEnvironments]=span(slot->cell_environments,cells);
    input.columns[kGpuTemplates]=span(s.application_template_targets,s.application_template_targets.size());
    input.columns[kGpuRowLookup]=span(slot->active_row_lookup,slot->active_row_lookup.size());
    input.columns[kGpuReachable]=span(slot->compact_reachable,output.active_count*output.word_stride);
    input.columns[kGpuRanks]=span(slot->cell_word_ranks,output.active_count*output.word_stride);
    input.columns[kGpuEffects]=span(slot->parallel_effect_targets,effect_cells);
    // The old group*2 arena is tuned for CPU affine identity runs. Choice
    // graphs have more discontinuities; keep a bounded range arena large
    // enough to avoid constructing on GPU only to discard the result.
    const auto range_capacity=std::min<std::size_t>(slot->application_capacity/3,std::size_t{4}<<20);
    if(slot->application_ranges.size()<range_capacity) slot->application_ranges.resize(range_capacity);
    FaDecodeGpuOutput result{slot->application_ranges.data(),slot->gpu_results.data(),
        static_cast<std::uint32_t>(slot->application_ranges.size()),static_cast<std::uint32_t>(slot->application_capacity),0,0,0};
    char error[256]{};
    const int built=gpu_build(&input,&result,error,sizeof(error));
    if (slot->cancel_requested.load(std::memory_order_relaxed)) return TicketStatus::kCanceled;
    if (built<0) { std::fprintf(stderr,"GPU application construction failed: %s\n",error);return TicketStatus::kError; }
    planner_diagnostics::Count(slot->Diagnostics(), built>0 ? planner_diagnostics::kGpuApplicationBuilt : planner_diagnostics::kGpuApplicationFallback);
    planner_diagnostics::Count(slot->Diagnostics(), planner_diagnostics::kGpuApplicationRanges,result.range_count);
    if (built>0) {
      static const bool verify=[] { const char* f=std::getenv("FA_DECODE_PLANNER_GPU_VERIFY");return f && std::strcmp(f,"1")==0; }();
      i=0;
      for (std::size_t a=0;a<slot->active_core_count;++a) {
        const auto core=slot->active_cores[a];
        for (auto edge=s.edge_offsets[core];edge<s.edge_offsets[core+1];++edge,++i) {
          const auto& out=slot->gpu_results[i];
          if (verify) {
            Slot::ParallelEdge task{};task.core=core;task.edge=edge;
            std::size_t range=out.range_first,inside=0,apps=0;
            visit(task,[&](std::uint32_t src,std::uint32_t dst,std::uint32_t count) {
              while(count) {
                if(range>=out.range_first+out.ranges) throw std::runtime_error("GPU application verification: missing range");
                const auto& r=slot->application_ranges[range];
                if(r.source+inside!=src || r.target+inside!=dst || r.group!=static_cast<std::uint32_t>(out.group) || r.first+inside!=out.first+apps)
                  throw std::runtime_error("GPU application verification: ordered edge mismatch");
                const auto n=std::min<std::size_t>(count,r.count-inside);
                if(!n) throw std::runtime_error("GPU application verification: empty range");
                count-=n;src+=n;dst+=n;inside+=n;apps+=n;
                if(inside==r.count) { ++range;inside=0; }
              }
            });
            if(apps!=out.applications || range!=out.range_first+out.ranges || inside) throw std::runtime_error("GPU application verification: extra applications");
          }
          slot->replay_edge_application_offsets[edge]=out.first;
          slot->replay_edge_groups[edge]=out.group;
          if(out.group>=0) {
            slot->device_group_original_ids[out.group]=i;
            slot->device_group_predicate_ids[out.group]=s.edge_predicate_ids[edge];
          }
        }
        // As in the CPU path, the final offset aliases the next core start.
        slot->replay_edge_application_offsets[s.edge_offsets[core+1]]=i ? slot->gpu_results[i-1].first+slot->gpu_results[i-1].applications : 0;
      }
      slot->ranged_applications=true;slot->deferred_applications=false;
      slot->application_run_count=0;slot->application_range_count=result.range_count;
      slot->application_count=result.applications;slot->group_count=groups;slot->device_group_count=result.groups;
      return TicketStatus::kReady;
    }
    // Geometry exceeds this experiment's capacity: use existing CPU emitter.
  }
  // Retained CPU runs are needed only after GPU construction was skipped or
  // fell back. A successful GPU ticket must not allocate/clear this CPU arena.
  if (large_ranges && sparse_effects && slot->candidate_application_count >= (std::size_t{1} << 20) &&
      slot->parallel_runs.size() < slot->application_ranges.size())
    slot->parallel_runs.resize(slot->application_ranges.size());
  clock.Next(planner_diagnostics::kParallelApplicationCount);
  // Record only tiny per-core public ranges; helpers construct each task as
  // part of its first use instead of serially clearing the entire task array.
  std::size_t next_group = 0;
  for (std::size_t a = 0; a < slot->active_core_count; ++a) {
    const auto core = slot->active_cores[a];
    slot->parallel_core_group_offsets[a] = next_group;
    next_group += s.edge_offsets[core + 1] - s.edge_offsets[core];
  }
  slot->parallel_core_group_offsets[slot->active_core_count] = next_group;
  constexpr std::size_t tiles = 64;
  std::array<std::uint64_t, tiles + 1> app_prefix{}, range_prefix{}, group_prefix{}, visits{};
  std::array<std::uint64_t, tiles> retained_runs{}, overflow_edges{};
  ParallelFor(tiles, 1, [&](std::size_t begin, std::size_t end) {
    const auto* first = slot->parallel_core_group_offsets.data();
    for (auto tile = begin; tile < end; ++tile) {
     const auto tile_begin = groups * tile / tiles, tile_end = groups * (tile + 1) / tiles;
     std::size_t arena = slot->parallel_runs.size() * tile / tiles;
     const auto arena_end = slot->parallel_runs.size() * (tile + 1) / tiles;
     auto active_core = std::upper_bound(first, first + slot->active_core_count + 1, tile_begin) - first - 1;
     // Keep hot counters private. Adjacent tile totals share cache lines;
     // updating them per edge creates cross-core cache-line ping-pong.
     std::uint64_t app_total = 0, range_total = 0, group_total = 0, visit_total = 0;
     for (auto i = tile_begin; i < tile_end; ++i) {
      if (slot->cancel_requested.load(std::memory_order_relaxed)) break;
      while (i >= first[active_core + 1]) ++active_core;
      auto& task = slot->parallel_edges[i];
      task = {};
      task.core = slot->active_cores[active_core];
      task.edge = s.edge_offsets[task.core] + static_cast<std::uint32_t>(i - first[active_core]);
      std::uint64_t count = 0, runs = 0, source_end = UINT64_MAX, target_end = UINT64_MAX;
      task.retained_first = static_cast<std::uint32_t>(arena);
      task.retained = true;
      const auto visited = visit(task, [&](std::uint32_t source, std::uint32_t target, std::uint32_t n) {
        if (!n) return;
        const bool new_run = source != source_end || target != target_end;
        if (new_run) ++runs;
        if (task.retained) {
          if (!new_run) slot->parallel_runs[arena - 1].count += n;
          else if (arena < arena_end) slot->parallel_runs[arena++] = {source, target, n};
          else { task.retained = false; arena = task.retained_first; ++overflow_edges[tile]; }
        }
        source_end = std::uint64_t{source} + n; target_end = std::uint64_t{target} + n; count += n;
      });
      if (task.retained) retained_runs[tile] += runs;
      task.applications = static_cast<std::uint32_t>(std::min<std::uint64_t>(count, UINT32_MAX));
      task.ranges = static_cast<std::uint32_t>(std::min<std::uint64_t>(runs, UINT32_MAX));
      // Compute tile-local prefixes while this task is already hot. Overflow
      // is rejected from the 64-bit totals before these offsets are consumed.
      task.first = static_cast<std::uint32_t>(std::min<std::uint64_t>(app_total, UINT32_MAX));
      task.range_first = static_cast<std::uint32_t>(std::min<std::uint64_t>(range_total, UINT32_MAX));
      if (task.applications) task.group = static_cast<std::int32_t>(group_total++);
      app_total += count;
      range_total += runs;
      visit_total += visited;
     }
     app_prefix[tile + 1] = app_total;
     range_prefix[tile + 1] = range_total;
     group_prefix[tile + 1] = group_total;
     visits[tile + 1] = visit_total;
    }
  });
  if (slot->cancel_requested.load(std::memory_order_relaxed)) return TicketStatus::kCanceled;
  clock.Next(planner_diagnostics::kParallelApplicationPrefix);
  for (std::size_t tile = 0; tile < tiles; ++tile) {
    planner_diagnostics::Count(slot->Diagnostics(), planner_diagnostics::kParallelRetainedRuns, retained_runs[tile]);
    planner_diagnostics::Count(slot->Diagnostics(), planner_diagnostics::kParallelRunOverflowEdges, overflow_edges[tile]);
  }
  // Tile-local prefix followed by a 64-entry scan and disjoint publication.
  // Tasks and public/device group IDs keep the exact original edge order.
  for (std::size_t tile = 0; tile < tiles; ++tile) {
    app_prefix[tile + 1] += app_prefix[tile]; range_prefix[tile + 1] += range_prefix[tile];
    group_prefix[tile + 1] += group_prefix[tile]; visits[tile + 1] += visits[tile];
  }
  const std::size_t applications = app_prefix[tiles], ranges = range_prefix[tiles], device_groups = group_prefix[tiles];
  if (applications > slot->application_capacity || applications >= UINT32_MAX ||
      device_groups > slot->device_group_original_ids.size() || device_groups > slot->device_group_predicate_ids.size())
    return TicketStatus::kOversize;
  slot->visited_application_count += visits[tiles];
  ParallelFor(tiles, 1, [&](std::size_t begin, std::size_t end) {
    for (auto tile = begin; tile < end; ++tile) {
      for (auto i = groups * tile / tiles; i < groups * (tile + 1) / tiles; ++i) {
        auto& task = slot->parallel_edges[i];
        task.first += static_cast<std::uint32_t>(app_prefix[tile]);
        task.range_first += static_cast<std::uint32_t>(range_prefix[tile]);
        slot->replay_edge_application_offsets[task.edge] = task.first;
        if (task.applications) {
          task.group += static_cast<std::int32_t>(group_prefix[tile]);
          const auto group = static_cast<std::uint32_t>(task.group);
          slot->device_group_original_ids[group] = static_cast<std::uint32_t>(i);
          slot->device_group_predicate_ids[group] = s.edge_predicate_ids[task.edge];
        }
        slot->replay_edge_groups[task.edge] = task.group;
      }
    }
  });
  // Core terminal offsets can alias the next core's first edge, so publish
  // them only after helper writers join (including zero-edge cores/gaps).
  for (std::size_t a = 0; a < slot->active_core_count; ++a) {
    const auto stop = slot->parallel_core_group_offsets[a + 1];
    const auto total = stop ? slot->parallel_edges[stop - 1].first +
        slot->parallel_edges[stop - 1].applications : 0;
    slot->replay_edge_application_offsets[s.edge_offsets[slot->active_cores[a] + 1]] = total;
  }
  slot->ranged_applications = slot->transfer_leased && ranges <= slot->application_ranges.size() &&
      ranges * sizeof(FaDecodeApplicationRangeV1) < applications * 8;
  slot->deferred_applications = false;
  slot->application_run_count = 0;
  slot->application_range_count = slot->ranged_applications ? ranges : 0;
  if (!slot->ranged_applications) slot->EnsureApplicationStorage(applications);
  clock.Next(planner_diagnostics::kParallelApplicationEmit);
  ParallelFor(groups, 512, [&](std::size_t begin, std::size_t end) {
    for (auto i = begin; i < end; ++i) {
      if (slot->cancel_requested.load(std::memory_order_relaxed)) break;
      const auto& task = slot->parallel_edges[i];
      auto cursor = task.first, range = task.range_first;
      const auto emit = [&](std::uint32_t source, std::uint32_t target, std::uint32_t n) {
        if (!n) return;
        if (slot->ranged_applications) {
          if (range > task.range_first && slot->application_ranges[range - 1].source + slot->application_ranges[range - 1].count == source &&
              slot->application_ranges[range - 1].target + slot->application_ranges[range - 1].count == target) {
            slot->application_ranges[range - 1].count += n;
          } else slot->application_ranges[range++] = {cursor, n, source, target, static_cast<std::uint32_t>(task.group)};
        } else {
          for (std::uint32_t k = 0; k < n; ++k) {
            slot->application_sources[cursor + k] = source + k;
            slot->application_targets[cursor + k] = target + k;
            slot->device_application_groups[cursor + k] = task.group;
          }
        }
        cursor += n;
      };
      if (task.retained) {
        for (std::size_t r = task.retained_first; r < std::size_t(task.retained_first) + task.ranges; ++r) {
          const auto& span = slot->parallel_runs[r]; emit(span.source, span.target, span.count);
        }
      } else visit(task, emit);
    }
  });
  if (slot->cancel_requested.load(std::memory_order_relaxed)) return TicketStatus::kCanceled;
  slot->application_count = applications;
  slot->group_count = groups;
  slot->device_group_count = device_groups;
  return TicketStatus::kReady;
}

TicketStatus PersistentPlannerService::DeriveClassifierInputs(Slot* slot) {
  if (slot == nullptr || !slot->derive_classifier_from_snapshot)
    return TicketStatus::kReady;
  if (slot->shared_predicates && slot->require_semantic && !slot->require_sampling) {
    // Semantic local MAP consumes the schema predicate universe directly.
    // Do not build an ordered label relocation just for prefix membership.
    slot->edge_label_count = slot->total_label_count = slot->ordinary_label_count = 0;
    slot->global_label_epoch = 1;
    const auto& ordinary = snapshot_->ordinary_token_ids;
    const auto& specials = snapshot_->special_token_ids;
    if (ordinary.size() + specials.size() > slot->token_ids.size()) return TicketStatus::kOversize;
    std::size_t i = 0, j = 0, n = 0;
    const auto classes = snapshot_->class_override_offsets.size() - 1;
    while (i < ordinary.size() || j < specials.size()) {
      if (j < specials.size() && (i == ordinary.size() || specials[j] <= ordinary[i])) {
        slot->token_ids[n] = specials[j]; slot->token_class_ids[n++] = snapshot_->support_class_ids[classes + j];
        if (i < ordinary.size() && ordinary[i] == specials[j]) ++i;
        ++j;
      } else {
        slot->token_ids[n] = ordinary[i]; slot->token_class_ids[n++] = snapshot_->support_class_ids[snapshot_->ordinary_class_ids[i++]];
      }
    }
    slot->token_count = n;
    slot->packed_class_count = snapshot_->support_geometry[0];
    return TicketStatus::kReady;
  }
  const std::size_t ordinary_count = snapshot_->ordinary_label_codes.size();
  const std::size_t special_count = snapshot_->special_token_ids.size();
  const std::size_t global_count = ordinary_count + special_count;
  if (global_count != slot->global_label_stamps.size() ||
      snapshot_->all_edge_label_offsets.size() !=
          snapshot_->edge_target_core_ids.size() + 1)
    return TicketStatus::kError;

  if (++slot->global_label_epoch == 0) {
    std::fill(slot->global_label_stamps.begin(),
              slot->global_label_stamps.end(), 0);
    std::fill(slot->global_label_word_stamps.begin(), slot->global_label_word_stamps.end(), 0);
    slot->global_label_epoch = 1;
  }
  const std::uint64_t epoch = slot->global_label_epoch;
  const bool core_label_index = slot->shared_predicates &&
      snapshot_->core_label_word_offsets.size() == snapshot_->edge_offsets.size();
  planner_diagnostics::PhaseClock derive_clock(slot->Diagnostics(), planner_diagnostics::kDeriveCollect);
  std::size_t touched_labels = 0;
  std::size_t touched_words = 0;
  std::size_t group = 0;
  std::size_t label_count = 0;
  std::size_t device_group = 0;
  slot->sampling_run_count = 0;
  slot->sampling_runs_available = slot->shared_predicates && slot->require_sampling;
  const bool parallel_collect = parallel_ && core_label_index && slot->group_count >= 32768;
  slot->sampling_group_offsets[0] = 0;
  for (std::size_t active_core = 0; active_core < slot->active_core_count;
       ++active_core) {
    if (slot->cancel_requested.load(std::memory_order_relaxed)) return TicketStatus::kCanceled;
    const std::size_t core = slot->active_cores[active_core];
    if (core_label_index) {
      for (auto k = snapshot_->core_label_word_offsets[core]; k < snapshot_->core_label_word_offsets[core + 1]; ++k) {
        const auto word = snapshot_->core_label_word_indices[k];
        if (slot->global_label_word_stamps[word] != epoch) {
          slot->global_label_word_stamps[word] = epoch;
          slot->global_label_words[word] = 0;
          slot->touched_label_words[touched_words++] = word;
        }
        slot->global_label_words[word] |= snapshot_->core_label_word_bits[k];
      }
    }
    if (parallel_collect) {
      const auto first = snapshot_->edge_offsets[core], stop = snapshot_->edge_offsets[core + 1];
      if (stop - first > capacities_.group_capacity - group) return TicketStatus::kOversize;
      std::iota(slot->public_group_edges.begin() + group,
                slot->public_group_edges.begin() + group + stop - first, first);
      group += stop - first;
      continue;
    }
    for (std::uint32_t edge = snapshot_->edge_offsets[core];
         edge < snapshot_->edge_offsets[core + 1]; ++edge, ++group) {
      const std::size_t begin = snapshot_->all_edge_label_offsets[edge];
      const std::size_t end = snapshot_->all_edge_label_offsets[edge + 1];
      if (end <= begin) return TicketStatus::kError;
      if (group >= capacities_.group_capacity ||
          label_count > capacities_.edge_label_capacity ||
          end - begin > capacities_.edge_label_capacity - label_count)
        return TicketStatus::kOversize;
      const bool used = device_group < slot->device_group_count &&
          slot->device_group_original_ids[device_group] == group;
      // Empty public origins remain addressable, but have no sampling work.
      // Keep the same active global universe (including their labels): other
      // semantic consumers must not acquire a different compact namespace.
      const auto length = slot->shared_predicates && slot->require_sampling && !used ? 0 : end - begin;
      if (!used) planner_diagnostics::Count(slot->Diagnostics(), planner_diagnostics::kInactiveLabelOccurrences, end - begin);
      slot->public_group_edges[group] = edge;
      slot->group_label_lengths[group] = static_cast<std::int64_t>(length);
      // Capture contiguous immutable membership spans during the existing
      // edge walk. Pack no longer re-enters a million per-group descriptors.
      if (length && slot->sampling_runs_available) {
        if (slot->sampling_run_count && slot->sampling_runs[slot->sampling_run_count - 1].first +
            slot->sampling_runs[slot->sampling_run_count - 1].count == begin) {
          slot->sampling_runs[slot->sampling_run_count - 1].count += length;
        } else if (slot->sampling_run_count < slot->sampling_runs.size()) {
          slot->sampling_runs[slot->sampling_run_count++] = {begin, length};
        } else {
          slot->sampling_runs_available = false;
        }
      }
      label_count += length;
      if (slot->require_sampling)
        slot->sampling_group_offsets[group + 1] = static_cast<std::int64_t>(label_count);
      for (std::size_t index = begin; index < end; ++index) {
        if (core_label_index) break;
        const std::int64_t label = snapshot_->all_edge_label_ids[index];
        if (label < 0 || static_cast<std::size_t>(label) >= global_count)
          return TicketStatus::kError;
        if (slot->shared_predicates) {
          const auto word = static_cast<std::size_t>(label) >> 6;
          if (slot->global_label_word_stamps[word] != epoch) {
            slot->global_label_word_stamps[word] = epoch;
            slot->global_label_words[word] = 0;
            slot->touched_label_words[touched_words++] = static_cast<std::uint32_t>(word);
          }
          slot->global_label_words[word] |= UINT64_C(1) << (label & 63);
          continue;
        }
        if (slot->global_label_stamps[label] != epoch) {
          if (touched_labels == slot->active_global_labels.size())
            return TicketStatus::kOversize;
          slot->active_global_labels[touched_labels++] = label;
          slot->global_label_to_compact[label] = 0;
          slot->global_label_last_group[label] = 0;
        }
        slot->global_label_stamps[static_cast<std::size_t>(label)] = epoch;
        // Before relocation this scratch holds occurrence counts. Count only
        // labels on valid application groups, during the existing edge scan.
        if (!slot->shared_predicates && used && slot->global_label_last_group[label] != group + 1) {
          slot->global_label_last_group[label] = group + 1;
          if (slot->global_label_to_compact[label] == INT32_MAX)
            return TicketStatus::kOversize;
          ++slot->global_label_to_compact[label];
        }
      }
      device_group += used;
    }
  }
  if (parallel_collect) {
    // Immutable edge CSR plus disjoint lengths; prefix publication stays in
    // original public order. No shared atomic OR/scatter in the label universe.
    ParallelFor(group, 8192, [&](std::size_t begin, std::size_t end) {
      for (auto g = begin; g < end; ++g) {
        const auto edge = slot->public_group_edges[g];
        const auto length = snapshot_->all_edge_label_offsets[edge + 1] - snapshot_->all_edge_label_offsets[edge];
        const bool used = slot->replay_edge_groups[edge] >= 0;
        slot->group_label_lengths[g] = slot->require_sampling && !used ? 0 : length;
      }
    });
    for (std::size_t g = 0; g < group; ++g) {
      const auto edge = slot->public_group_edges[g];
      const auto begin = snapshot_->all_edge_label_offsets[edge];
      const auto original = snapshot_->all_edge_label_offsets[edge + 1] - begin;
      const auto length = static_cast<std::size_t>(slot->group_label_lengths[g]);
      if (!original || length > capacities_.edge_label_capacity - label_count) return TicketStatus::kOversize;
      const bool used = slot->replay_edge_groups[edge] >= 0;
      device_group += used;
      if (!used) planner_diagnostics::Count(slot->Diagnostics(), planner_diagnostics::kInactiveLabelOccurrences, original);
      label_count += length;
      if (slot->require_sampling) slot->sampling_group_offsets[g + 1] = label_count;
      if (length && slot->sampling_runs_available) {
        if (slot->sampling_run_count && slot->sampling_runs[slot->sampling_run_count - 1].first +
            slot->sampling_runs[slot->sampling_run_count - 1].count == begin)
          slot->sampling_runs[slot->sampling_run_count - 1].count += length;
        else if (slot->sampling_run_count < slot->sampling_runs.size())
          slot->sampling_runs[slot->sampling_run_count++] = {begin, length};
        else slot->sampling_runs_available = false;
      }
    }
  }
  if (group != slot->group_count || device_group != slot->device_group_count)
    return TicketStatus::kError;

  std::size_t active_ordinary = 0;
  std::size_t active_special = 0;
  // Preserve ascending global IDs, but do not scan the untouched schema.
  derive_clock.Next(planner_diagnostics::kDeriveRelocate);
  if (slot->shared_predicates) {
    // Sort at most one ID per 64 labels, then enumerate bits in exact global
    // order. Avoid full-schema scans and millions of comparison-sort keys.
    if (touched_words != slot->global_label_words.size())
      std::sort(slot->touched_label_words.begin(), slot->touched_label_words.begin() + touched_words);
    // Count by contiguous word chunks, prefix only the tiny chunk totals, then
    // enumerate into disjoint sorted ID ranges. No atomics on label mappings.
    constexpr std::size_t chunks = 64;
    std::array<std::size_t, chunks + 1> offsets{};
    std::array<std::size_t, chunks> ordinary{};
    const bool parallel_relocate = parallel_ && touched_words >= 4096;
    const auto word_at = [&](std::size_t i) {
      return touched_words == slot->global_label_words.size() ? i : slot->touched_label_words[i];
    };
    if (parallel_relocate) {
      ParallelFor(chunks, 1, [&](std::size_t first, std::size_t last) {
        for (auto c = first; c < last; ++c) {
          for (auto i = touched_words * c / chunks; i < touched_words * (c + 1) / chunks; ++i) {
            const auto word = word_at(i);
            const auto bits = slot->global_label_words[word];
            const auto ordinary_bits = word < ordinary_count / 64 ? bits :
                word == ordinary_count / 64 ? bits & ((UINT64_C(1) << (ordinary_count % 64)) - 1) : 0;
            offsets[c + 1] += Popcount64(bits);
            ordinary[c] += Popcount64(ordinary_bits);
          }
        }
      });
      for (std::size_t c = 0; c < chunks; ++c) {
        offsets[c + 1] += offsets[c]; active_ordinary += ordinary[c];
      }
      touched_labels = offsets[chunks];
      if (touched_labels > slot->active_global_labels.size() || touched_labels > INT32_MAX ||
          active_ordinary > capacities_.active_code_capacity) return TicketStatus::kOversize;
      ParallelFor(chunks, 1, [&](std::size_t first, std::size_t last) {
        for (auto c = first; c < last; ++c) {
          auto target = offsets[c];
          for (auto i = touched_words * c / chunks; i < touched_words * (c + 1) / chunks; ++i) {
            const auto word = word_at(i); auto bits = slot->global_label_words[word];
            while (bits) {
              const auto label = word * 64 + static_cast<std::size_t>(__builtin_ctzll(bits)); bits &= bits - 1;
              slot->active_global_labels[target] = label;
              slot->global_label_stamps[label] = epoch;
              slot->global_label_to_compact[label] = static_cast<std::int32_t>(target++);
            }
          }
        }
      });
    }
    for (std::size_t i = 0; !parallel_relocate && i < touched_words; ++i) {
      const auto word = touched_words == slot->global_label_words.size() ? i : slot->touched_label_words[i];
      auto bits = slot->global_label_words[word];
      const auto ordinary_bits = word < ordinary_count / 64 ? bits :
          (word == ordinary_count / 64 ? bits & ((UINT64_C(1) << (ordinary_count % 64)) - 1) : 0);
      active_ordinary += static_cast<std::size_t>(__builtin_popcountll(ordinary_bits));
      const auto count = static_cast<std::size_t>(__builtin_popcountll(bits));
      if (count > slot->active_global_labels.size() - touched_labels ||
          active_ordinary > capacities_.active_code_capacity || touched_labels + count > INT32_MAX)
        return TicketStatus::kOversize;
      while (bits) {
        const auto label = word * 64 + static_cast<std::size_t>(__builtin_ctzll(bits));
        bits &= bits - 1;
        slot->active_global_labels[touched_labels++] = static_cast<std::int64_t>(label);
        slot->global_label_stamps[label] = epoch;
        slot->global_label_to_compact[label] = static_cast<std::int32_t>(touched_labels - 1);
      }
    }
  } else if (touched_labels > global_count / 4) {
    // A dense projection is cheaper to enumerate in schema order than sort.
    std::size_t next = 0;
    for (std::size_t label = 0; label < global_count; ++label)
      if (slot->global_label_stamps[label] == epoch)
        slot->active_global_labels[next++] = label;
  } else {
    std::sort(slot->active_global_labels.begin(),
              slot->active_global_labels.begin() + touched_labels);
  }
  planner_diagnostics::Count(slot->Diagnostics(), planner_diagnostics::kLabelWords, touched_words);
  derive_clock.Next(planner_diagnostics::kDeriveRelocateMap);
  for (std::size_t touched = 0; !slot->shared_predicates && touched < touched_labels; ++touched) {
    const auto label = static_cast<std::size_t>(slot->active_global_labels[touched]);
    if (label >= ordinary_count) break;
    if (active_ordinary >= capacities_.active_code_capacity ||
        active_ordinary >= slot->active_global_labels.size())
      return TicketStatus::kOversize;
    // Production consumes compact/global IDs directly. active_codes belongs
    // only to the caller-supplied generic plan and is never generated here.
    if (!slot->shared_predicates) {
      slot->label_counts[active_ordinary] = slot->global_label_to_compact[label];
      slot->global_label_to_compact[label] = static_cast<std::int32_t>(active_ordinary);
    }
    ++active_ordinary;
  }
  for (std::size_t touched = active_ordinary; touched < touched_labels; ++touched) {
    const auto label = static_cast<std::size_t>(slot->active_global_labels[touched]);
    const auto index = label - ordinary_count;
    if (active_special >= capacities_.special_token_capacity ||
        active_ordinary + active_special >= slot->active_global_labels.size() ||
        active_ordinary + active_special >
            static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
      return TicketStatus::kOversize;
    slot->special_token_ids[active_special] =
        snapshot_->special_token_ids[index];
    if (!slot->shared_predicates) {
      slot->label_counts[active_ordinary + active_special] = slot->global_label_to_compact[label];
      slot->global_label_to_compact[label] = static_cast<std::int32_t>(active_ordinary + active_special);
    }
    ++active_special;
  }
  const std::size_t total_labels = active_ordinary + active_special;
  if (total_labels > capacities_.total_label_capacity)
    return TicketStatus::kOversize;

  if (!slot->shared_predicates) {
    slot->classifier_group_offsets[0] = 0;
    for (std::size_t label = 0; label < total_labels; ++label) {
      const auto first = slot->classifier_group_offsets[label];
      if (slot->label_counts[label] > capacities_.edge_label_capacity - first)
        return TicketStatus::kOversize;
      slot->classifier_group_offsets[label + 1] = first + slot->label_counts[label];
      slot->label_cursors[label] = first;
    }
    slot->classifier_edge_label_count = slot->classifier_group_offsets[total_labels];
  }

  std::size_t edge_cursor = 0;
  derive_clock.Next(planner_diagnostics::kDeriveScatter);
  group = device_group = 0;
  if (slot->shared_predicates) edge_cursor = label_count;
  for (std::size_t active_core = 0; active_core < slot->active_core_count;
       ++active_core) {
    if (slot->shared_predicates) break;
    const std::size_t core = slot->active_cores[active_core];
    for (std::uint32_t edge = snapshot_->edge_offsets[core];
         edge < snapshot_->edge_offsets[core + 1]; ++edge, ++group) {
      const std::size_t begin = snapshot_->all_edge_label_offsets[edge];
      const std::size_t end = snapshot_->all_edge_label_offsets[edge + 1];
      const bool used = device_group < slot->device_group_count &&
          slot->device_group_original_ids[device_group] == group;
      for (std::size_t index = begin; index < end; ++index) {
        if (edge_cursor >= capacities_.edge_label_capacity)
          return TicketStatus::kOversize;
        const std::size_t label =
            static_cast<std::size_t>(snapshot_->all_edge_label_ids[index]);
        if (slot->global_label_stamps[label] != epoch)
          return TicketStatus::kError;
        const auto compact = slot->global_label_to_compact[label];
        if (slot->require_sampling) slot->edge_label_ids[edge_cursor] = compact;
        ++edge_cursor;
        if (used && !slot->shared_predicates) {
          auto& cursor = slot->label_cursors[compact];
          if (cursor > slot->classifier_group_offsets[compact] &&
              slot->classifier_group_ids[cursor - 1] ==
                  static_cast<std::int32_t>(device_group)) {
            if (slot->classifier_group_weights[cursor - 1] == UINT32_MAX)
              return TicketStatus::kOversize;
            ++slot->classifier_group_weights[cursor - 1];
          } else {
            if (cursor >= slot->classifier_group_offsets[compact + 1])
              return TicketStatus::kError;
            slot->classifier_group_ids[cursor] = static_cast<std::int32_t>(device_group);
            slot->classifier_group_weights[cursor++] = 1;
          }
        }
      }
      device_group += used;
    }
  }
  if (edge_cursor != label_count) return TicketStatus::kError;
  planner_diagnostics::Count(slot->Diagnostics(), planner_diagnostics::kGroupOccurrences, label_count);
  derive_clock.Next(planner_diagnostics::kDeriveMap);

  const auto mapped = [&](std::int32_t global) -> std::int32_t {
    return global >= 0 && slot->global_label_stamps[global] == epoch
        ? slot->global_label_to_compact[global] : -1;
  };
  std::transform(default_global_labels_.begin(), default_global_labels_.end(),
                 slot->default_labels.begin(), mapped);
  std::transform(override_global_labels_.begin(), override_global_labels_.end(),
                 slot->override_labels.begin(), mapped);

  // The ordinary token universe is immutable SCHEMA data.  Active specials
  // are sparse and already sorted in snapshot order, so copy the unchanged
  // ordinary runs and splice only those dynamic rows instead of comparing and
  // rewriting every ordinary token for every BLOCK.
  std::size_t left = 0;
  derive_clock.Next(planner_diagnostics::kDeriveTokens);
  std::size_t token_count = 0;
  const auto copy_classes = [&](std::size_t first, std::size_t count, std::size_t target) {
    if (slot->shared_predicates)
      std::transform(snapshot_->ordinary_class_ids.data() + first,
                      snapshot_->ordinary_class_ids.data() + first + count,
                      slot->token_class_ids.data() + target,
                      [&](auto cls) { return snapshot_->support_class_ids[cls]; });
    else
      std::copy_n(snapshot_->ordinary_class_ids.data() + first, count,
                  slot->token_class_ids.data() + target);
  };
  for (std::size_t right = 0; right < active_special; ++right) {
    const std::uint32_t special = slot->special_token_ids[right];
    const auto found = std::lower_bound(
        snapshot_->ordinary_token_ids.begin() + left,
        snapshot_->ordinary_token_ids.end(), special);
    const std::size_t next = static_cast<std::size_t>(
        found - snapshot_->ordinary_token_ids.begin());
    const std::size_t run = next - left;
    if (run > capacities_.token_capacity - token_count)
      return TicketStatus::kOversize;
    if (run != 0) {
      std::copy_n(snapshot_->ordinary_token_ids.data() + left, run,
                  slot->token_ids.data() + token_count);
      copy_classes(left, run, token_count);
    }
    token_count += run;
    left = next;
    if (left < snapshot_->ordinary_token_ids.size() &&
        snapshot_->ordinary_token_ids[left] == special) {
      ++left;
    }
    if (token_count >= capacities_.token_capacity)
      return TicketStatus::kOversize;
    slot->token_class_ids[token_count] =
        snapshot_->class_override_offsets.size() - 1 +
        (slot->shared_predicates
            ? static_cast<std::size_t>(slot->active_global_labels[active_ordinary + right]) - ordinary_count
            : right);
    if (slot->shared_predicates)
      slot->token_class_ids[token_count] = snapshot_->support_class_ids[slot->token_class_ids[token_count]];
    slot->token_ids[token_count++] = special;
  }
  const std::size_t final_run = snapshot_->ordinary_token_ids.size() - left;
  if (final_run > capacities_.token_capacity - token_count)
    return TicketStatus::kOversize;
  if (final_run != 0) {
    std::copy_n(snapshot_->ordinary_token_ids.data() + left, final_run,
                slot->token_ids.data() + token_count);
    copy_classes(left, final_run, token_count);
  }
  token_count += final_run;
  slot->active_code_count = active_ordinary;
  slot->special_token_count = active_special;
  slot->ordinary_label_count = active_ordinary;
  slot->total_label_count = total_labels;
  slot->edge_label_count = edge_cursor;
  slot->token_count = token_count;
  return TicketStatus::kReady;
}

void PersistentPlannerService::RunTicket(Slot* slot) {
  const auto start = std::chrono::steady_clock::now();
  if (slot->diagnostics_enabled)
    slot->diagnostics.stamps[planner_diagnostics::kWorkerBegin] = planner_diagnostics::Now();
  if (slot->cancel_requested.load(std::memory_order_relaxed)) {
    PublishTerminal(slot, TicketStatus::kCanceled, 0, 0, 0, nullptr);
    return;
  }
  const bool moved_suffix = slot->ticket_registry_count > snapshot_->registry_specs.size();
  if (moved_suffix) {
    // Reserve input is independent until arm. Transfer ownership, not bytes,
    // after the worker is sole owner; the generic core accepts self-backed input.
    slot->registry_specs.swap(slot->ticket_registry_input_specs);
    slot->registry_masks.swap(slot->ticket_registry_input_masks);
    slot->registry_parents.swap(slot->ticket_registry_input_parents);
    slot->registry_depths.swap(slot->ticket_registry_input_depths);
  }
  auto phase_start = start;
  const auto finish_phase = [&](std::size_t phase) {
    const auto now = std::chrono::steady_clock::now();
    slot->phase_nanoseconds[phase] = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(now - phase_start).count());
    phase_start = now;
  };
  const std::size_t row_count = snapshot_->row_offsets.size() - 1;
  choice_frontier::RerootableTopologyOutput topology_output;
  choice_frontier::Status topology_status;
  const auto materialize_topology = [&]() -> choice_frontier::Status {
  choice_frontier::RerootableTopologyWorkspace workspace{
      {slot->registry_specs.data(), slot->registry_specs.size()},
      {slot->registry_masks.data(), slot->registry_masks.size()},
      {slot->registry_parents.data(), slot->registry_parents.size()},
      {slot->registry_depths.data(), slot->registry_depths.size()},
      {slot->reachable_words.data(), slot->reachable_words.size()},
      {slot->frontier_words.data(), slot->frontier_words.size()},
      {slot->following_words.data(), slot->following_words.size()},
      {slot->frontier_order.data(), row_count},
      {slot->following_order.data(), row_count},
      {slot->next_order.data(), row_count},
      {slot->group_representatives.data(), row_count},
      {slot->group_heads.data(), row_count},
      {slot->group_tails.data(), row_count},
      {slot->next_group_source.data(), row_count},
      {slot->target_stamps.data(), row_count},
      {slot->plain_targets.data(), row_count},
      {slot->choice_targets.data(), slot->choice_targets.size()},
      {slot->touched_rows.data(), row_count},
      {slot->touched_row_stamps.data(), row_count},
      {slot->group_hash_groups.data(), slot->group_hash_groups.size()},
      {slot->group_hash_stamps.data(), slot->group_hash_stamps.size()},
      {slot->registry_hash_indices.data(), slot->registry_hash_indices.size()},
      {slot->registry_hash_stamps.data(), slot->registry_hash_stamps.size()},
      {slot->dynamic_registry_hash_buckets.data(),
       slot->dynamic_registry_hash_buckets.size()},
      &slot->topology_state,
  };
  auto& optimization = slot->frontier_optimization;
  optimization.effects = {slot->frontier_effects.data(), slot->frontier_effects.size()};
  optimization.programs = {slot->frontier_programs.data(), slot->frontier_programs.size()};
  optimization.effect_row = {slot->frontier_effect_row.data(), slot->frontier_effect_row.size()};
  optimization.row_hashes = {slot->frontier_hashes.data(), slot->frontier_hashes.size()};
  optimization.row_counts = {slot->frontier_counts.data(), slot->frontier_counts.size()};
  optimization.row_widths = {slot->frontier_widths.data(), slot->frontier_widths.size()};
  optimization.following_stamps = {slot->following_stamps.data(), slot->following_stamps.size()};
  optimization.following_widths = {slot->following_widths.data(), slot->following_widths.size()};
  optimization.reachable_stamps = {slot->reachable_stamps.data(), slot->reachable_stamps.size()};
  optimization.union_sources = {slot->union_sources.data(), slot->union_sources.size()};
  optimization.union_pair_stamps = {slot->union_pair_stamps.data(), slot->union_pair_stamps.size()};
  optimization.union_chunk_stamps = {slot->union_chunk_stamps.data(), slot->union_chunk_stamps.size()};
  optimization.union_pair_epoch = slot->union_pair_epoch;
  optimization.union_plain = {slot->union_plain.data(), slot->union_plain.size()};
  optimization.union_choices = {slot->union_choices.data(), slot->union_choices.size()};
  workspace.optimization = &optimization;
  workspace.cancel = &slot->cancel_requested;
  workspace.diagnostics = slot->Diagnostics();
  workspace.parallel = parallel_;
  workspace.work_balanced = planner_parallel::WorkBalancedEnabled();
  workspace.state_batch = slot->state_batch_queries.empty() ? nullptr : &slot->state_batch;
  workspace.parallel_sort_scratch = {slot->parallel_sort_scratch.data(), slot->parallel_sort_scratch.size()};
  topology_output = choice_frontier::RerootableTopologyOutput{
      {slot->active_rows.data(), slot->active_rows.size()},
      {slot->compact_reachable.data(), slot->compact_reachable.size()},
      {slot->compact_productive.data(), slot->compact_productive.size()},
      {slot->frontier_cells.data(), slot->frontier_cells.size()},
  };
  auto topology = snapshot_->TopologyView();
  const bool has_request_registry_suffix =
      slot->ticket_registry_count > snapshot_->registry_specs.size();
  if (has_request_registry_suffix) {
    topology.registry_specs =
        {slot->registry_specs.data(), slot->ticket_registry_count};
    topology.registry_masks =
        {slot->registry_masks.data(), slot->ticket_registry_count};
    topology.registry_parents =
        {slot->registry_parents.data(), slot->ticket_registry_count};
    topology.registry_depths =
        {slot->registry_depths.data(), slot->ticket_registry_count};
  }
  const choice_frontier::RerootableTopologyInput topology_input{
      slot->start_row, slot->start_environment, slot->horizon};

  if (!has_request_registry_suffix && slot->registry_prefix_admitted) {
    // The immutable schema prefix was admitted and copied when the persistent
    // slot was created.  Consume that prepared storage directly instead of
    // copying all four registry columns for every ticket.  A suffix ticket uses
    // the generic transaction and invalidates the proof, so restore it once
    // before the next base-only transaction.
    if (!slot->registry_prefix_prepared) {
      const auto prefix_status =
          choice_frontier::PrepareRerootableTopologyRegistryPrefixTrusted(
              topology, snapshot_.get(),
              {slot->registry_specs.data(), slot->registry_specs.size()},
              {slot->registry_masks.data(), slot->registry_masks.size()},
              {slot->registry_parents.data(), slot->registry_parents.size()},
              {slot->registry_depths.data(), slot->registry_depths.size()},
              &slot->topology_state);
      if (prefix_status != choice_frontier::Status::kOk) return prefix_status;
      slot->registry_prefix_prepared = true;
    }
    topology_status =
        choice_frontier::MaterializeRerootableTopologyPreparedPrefixTrusted(
            topology, snapshot_.get(), topology_input, &workspace,
            &topology_output);
  } else {
    // A request suffix lives in independent ticket-input spans.  The generic
    // transaction copies that exact combined input and deliberately clears the
    // immutable-prefix proof; an over-cap base prefix also stays on this
    // uncached path.  An admitted prefix is restored lazily for the next
    // base-only ticket using this slot.
    topology_status = choice_frontier::MaterializeRerootableTopologyTrusted(
        topology, topology_input, &workspace, &topology_output);
    if (has_request_registry_suffix) slot->registry_prefix_prepared = false;
  }
  slot->union_pair_epoch = optimization.union_pair_epoch;
    return topology_status;
  };
  for (;;) {
    topology_status = materialize_topology();
    if (!slot->elastic_topology || topology_status != choice_frontier::Status::kInsufficientOutput)
      break;
    if (slot->cancel_requested.load(std::memory_order_relaxed)) {
      PublishTerminal(slot, TicketStatus::kCanceled, 0, 0, 0, nullptr); return;
    }
    const auto previous = slot->registry_specs.size();
    if (previous >= UINT32_MAX) {
      topology_status = choice_frontier::Status::kOverflow; break;
    }
    slot->GrowTopology(std::min<std::size_t>(UINT32_MAX, previous * 2));
  }
  finish_phase(0);
  if (topology_status != choice_frontier::Status::kOk) {
    const auto worker_nanoseconds = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start)
            .count());
    PublishTerminal(
        slot,
        topology_status == choice_frontier::Status::kInsufficientOutput
            ? TicketStatus::kOversize
            : TicketStatus::kError,
        worker_nanoseconds, 1, static_cast<std::uint32_t>(topology_status),
        nullptr);
    return;
  }
  // The topology is authoritative as soon as rerooting succeeds.  Later
  // executor/classifier/transfer failures must not force a second reroot.
  slot->topology_output = topology_output;
  if (slot->diagnostics_enabled)
    slot->diagnostics.stamps[planner_diagnostics::kTopologyReady] = planner_diagnostics::Now();
  slot->topology_ready.store(true, std::memory_order_release);

  std::uint32_t executor_error_code = 0;
  const TicketStatus executor_status =
      MaterializeExecutor(slot, topology_output, &executor_error_code);
  finish_phase(1);
  if (executor_status != TicketStatus::kReady) {
    const auto worker_nanoseconds = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start)
            .count());
    PublishTerminal(slot, executor_status, worker_nanoseconds, 4,
                    executor_error_code,
                    nullptr);
    return;
  }
  const TicketStatus derived_status = DeriveClassifierInputs(slot);
  finish_phase(2);
  if (derived_status != TicketStatus::kReady) {
    const auto worker_nanoseconds = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start)
            .count());
    PublishTerminal(slot, derived_status, worker_nanoseconds, 6,
                    derived_status == TicketStatus::kOversize ? 2 : 1,
                    nullptr);
    return;
  }

  planner::ClassifierPlanInput classifier_input{
      slot->start_state,
      slot->start_environment,
      slot->horizon,
      slot->generation,
      {slot->active_codes.data(), slot->derive_classifier_from_snapshot
                                      ? 0 : slot->active_code_count},
      {slot->edge_label_ids.data(), slot->edge_label_count},
      {slot->group_label_lengths.data(), slot->group_count},
      slot->total_label_count,
  };
  planner::ClassifierPlanOutput classifier_output{
      {slot->default_labels.data(), slot->default_labels.size()},
      {slot->override_labels.data(), slot->override_labels.size()},
      {slot->classifier_group_offsets.data(),
       slot->classifier_group_offsets.size()},
      {slot->classifier_group_ids.data(), slot->classifier_group_ids.size()},
      {slot->label_counts.data(), slot->label_counts.size()},
      {slot->label_cursors.data(), slot->label_cursors.size()},
  };
  // Production derives the label map and compact-group CSR together above.
  // Generic caller-supplied plans still use the standalone API.
  const auto classifier_status = slot->derive_classifier_from_snapshot
      ? planner::Status::kOk
      : planner::BuildClassifierPlanTrusted(
            snapshot_->ClassifierView(), classifier_input, &classifier_output);
  finish_phase(3);
  if (classifier_status != planner::Status::kOk) {
    const auto worker_nanoseconds = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start)
            .count());
    PublishTerminal(
        slot,
        classifier_status == planner::Status::kInsufficientOutput
            ? TicketStatus::kOversize
            : TicketStatus::kError,
        worker_nanoseconds, 2, static_cast<std::uint32_t>(classifier_status),
        nullptr);
    return;
  }
  slot->classifier_in_transfer = false;
  // A generic classifier may overwrite the same slab prefix. Only the
  // immutable schema dictionary is reusable there, never a BLOCK table.
  if (!slot->shared_predicates) slot->support_prefix_initialized = false;
  const auto schema_class_count = snapshot_->class_override_offsets.empty()
      ? 0 : snapshot_->class_override_offsets.size() - 1;
  slot->packed_class_count = slot->shared_predicates ? snapshot_->support_geometry[0] : slot->ClassifierGroupCount() == 0
      ? (slot->token_count != 0 ? 1 : 0)
      : schema_class_count + slot->special_token_count;
  if (slot->transfer_leased) {
    // Check the full input + device-output layout before building a potentially
    // very large class matrix. No partial slab writes on capacity failure.
    const auto preflight = PackTransfer(slot, topology_output, true);
    if (preflight != TicketStatus::kReady) {
      const auto elapsed = static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              std::chrono::steady_clock::now() - start).count());
      PublishTerminal(slot, preflight, elapsed, 5,
                      preflight == TicketStatus::kOversize ? 2 : 1, nullptr);
      return;
    }
    slot->classifier_in_transfer = slot->derive_classifier_from_snapshot && !slot->shared_predicates;
  }
  if (!slot->shared_predicates) {
    auto* class_rows = slot->classifier_in_transfer
        ? slot->transfer_data + slot->transfer_layout.packed_rows_offset
        : slot->class_packed_rows.data();
    const auto class_capacity = slot->classifier_in_transfer
        ? static_cast<std::size_t>(slot->transfer_layout.packed_row_byte_count)
        : slot->class_packed_rows.size();
    planner::ClassifierRowsInput rows_input{
        {slot->token_ids.data(), slot->token_count},
        {slot->special_token_ids.data(), slot->special_token_count},
        {slot->default_labels.data(), slot->default_labels.size()},
        {slot->override_labels.data(), slot->override_labels.size()},
        {slot->classifier_group_offsets.data(), slot->total_label_count + 1},
        {slot->classifier_group_ids.data(), slot->ClassifierEdgeLabelCount()},
        slot->ordinary_label_count,
        slot->ClassifierGroupCount(),
    };
    rows_input.native_constructed_csr = slot->derive_classifier_from_snapshot;
    rows_input.native_token_classes = slot->derive_classifier_from_snapshot;
    rows_input.native_partition_labels = slot->derive_classifier_from_snapshot;
    if (slot->derive_classifier_from_snapshot)
      rows_input.group_weights = {slot->classifier_group_weights.data(),
                                 slot->classifier_edge_label_count};
    rows_input.cancel = &slot->cancel_requested;
    rows_input.diagnostics = slot->Diagnostics();
    planner::ClassifierRowsOutput rows_output{
        {},
        {slot->classifier_base_row.data(), slot->classifier_base_row.size()},
        {slot->classifier_base_group_counts.data(),
         slot->classifier_base_group_counts.size()},
        {slot->classifier_group_deltas.data(),
         slot->classifier_group_deltas.size()},
        {slot->classifier_group_delta_stamps.data(),
         slot->classifier_group_delta_stamps.size()},
        {slot->classifier_touched_groups.data(),
         slot->classifier_touched_groups.size()},
        {slot->classifier_ordinary_output_indices.data(),
         slot->classifier_ordinary_output_indices.size()},
        {class_rows, class_capacity},
        {slot->token_class_ids.data(), slot->token_class_ids.size()},
        &slot->packed_class_count,
        {slot->classifier_event_deltas.data(), slot->classifier_event_deltas.size()},
        {slot->classifier_event_stamps.data(), slot->classifier_event_stamps.size()},
        {slot->classifier_touched_events.data(), slot->classifier_touched_events.size()}};
    if (slot->derive_classifier_from_snapshot) {
      rows_output.class_relocation = {slot->class_relocation.data(), slot->class_relocation.size()};
      rows_output.class_hash_slots = {slot->class_hash_slots.data(), slot->class_hash_slots.size()};
      rows_output.class_hashes = {slot->class_hashes.data(), slot->class_hashes.size()};
      rows_output.projected_event_pairs = {slot->projected_event_pairs.data(), slot->projected_event_pairs.size()};
      rows_output.previous_label_counts = {slot->previous_label_counts.data(), slot->previous_label_counts.size()};
      rows_output.previous_touched_labels = {slot->previous_touched_labels.data(), slot->previous_touched_labels.size()};
      rows_output.signature_slots = {slot->signature_slots.data(), slot->signature_slots.size()};
      rows_output.signature_offsets = {slot->signature_offsets.data(), slot->signature_offsets.size()};
      rows_output.signature_lengths = {slot->signature_lengths.data(), slot->signature_lengths.size()};
      rows_output.signature_keys = {slot->signature_keys.data(), slot->signature_keys.size()};
      rows_output.projected_event_keys = {slot->projected_event_keys.data(), slot->projected_event_keys.size()};
      rows_output.signature_pairs = {slot->signature_pairs.data(), slot->signature_pairs.size()};
      rows_output.signature_pair_arena = {slot->signature_pair_arena.data(), slot->signature_pair_arena.size()};
    }
    if (slot->ClassifierGroupCount() == 0) {
      // A zero-width table still has a valid all-zero dictionary class. Replay
      // must reject an emitting path normally, not report a corrupt class ID.
      std::fill_n(slot->token_class_ids.data(), slot->token_count, 0);
      slot->packed_class_count = slot->token_count != 0 ? 1 : 0;
    }
    const auto rows_status =
        slot->ClassifierGroupCount() == 0
            ? planner::Status::kOk
            : slot->derive_classifier_from_snapshot
            ? planner::ClassifyPackedGroupRowsTrustedExactUniverse(
                  snapshot_->ClassifierView(), rows_input, &rows_output)
            : planner::ClassifyPackedGroupRowsTrusted(
                  snapshot_->ClassifierView(), rows_input, &rows_output);
    if (rows_status != planner::Status::kOk) {
      const auto worker_nanoseconds = static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              std::chrono::steady_clock::now() - start)
              .count());
      PublishTerminal(
          slot,
          rows_status == planner::Status::kInsufficientOutput
              ? TicketStatus::kOversize
              : TicketStatus::kError,
          worker_nanoseconds, 3, static_cast<std::uint32_t>(rows_status),
          nullptr);
      return;
    }
  }
  finish_phase(4);
  const TicketStatus transfer_status = PackTransfer(slot, topology_output);
  finish_phase(5);
  if (transfer_status != TicketStatus::kReady) {
    const auto worker_nanoseconds = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start)
            .count());
    PublishTerminal(slot, transfer_status, worker_nanoseconds, 5,
                    transfer_status == TicketStatus::kOversize ? 2 : 1,
                    nullptr);
    return;
  }
  const auto worker_nanoseconds = static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now() - start)
          .count());
  PublishTerminal(slot, TicketStatus::kReady, worker_nanoseconds, 0, 0,
                  &topology_output);
}

void PersistentPlannerService::PublishTerminal(
    Slot* slot, TicketStatus status, std::uint64_t worker_nanoseconds,
    std::uint32_t error_domain, std::uint32_t error_code,
    const choice_frontier::RerootableTopologyOutput* output) {
  const auto publish_start = slot->diagnostics_enabled ? planner_diagnostics::Now() : 0;
  if (slot->diagnostics_enabled)
    slot->diagnostics.stamps[planner_diagnostics::kWorkerEnd] = publish_start;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (slot->diagnostics_enabled)
      slot->diagnostics.ns[planner_diagnostics::kPublishLock] += planner_diagnostics::Now() - publish_start;
    slot->worker_nanoseconds = worker_nanoseconds;
    slot->terminal_monotonic_nanoseconds = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
    slot->error_domain = error_domain;
    slot->error_code = error_code;
    if (output != nullptr && !slot->topology_ready.load(std::memory_order_relaxed))
      slot->topology_output = *output;
    if (slot->cancel_requested.load(std::memory_order_acquire))
      status = TicketStatus::kCanceled;
    if (slot->diagnostics_enabled)
      slot->diagnostics.stamps[planner_diagnostics::kTerminal] = slot->terminal_monotonic_nanoseconds;
    slot->status.store(status, std::memory_order_release);
  }
  state_changed_.notify_all();
}

void PersistentPlannerService::WorkerMain() {
  for (;;) {
    Slot* selected = nullptr;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      work_ready_.wait(lock, [&] {
        if (closed_.load(std::memory_order_acquire)) return true;
        for (std::size_t index = 0; index < capacities_.ring_capacity; ++index)
          if (slots_[index]->status.load(std::memory_order_acquire) ==
              TicketStatus::kArmed)
            return true;
        return false;
      });
      for (std::size_t index = 0; index < capacities_.ring_capacity; ++index) {
        if (slots_[index]->status.load(std::memory_order_acquire) ==
            TicketStatus::kArmed) {
          selected = slots_[index].get();
          selected->status.store(TicketStatus::kRunning,
                                 std::memory_order_release);
          break;
        }
      }
      if (selected == nullptr && closed_.load(std::memory_order_acquire)) break;
    }
    if (selected != nullptr) {
      try { RunTicket(selected); }
      catch (const std::bad_alloc&) {
        PublishTerminal(selected, TicketStatus::kOversize, 0, 8, 1, nullptr);
      }
      catch (const std::overflow_error&) {
        PublishTerminal(selected, TicketStatus::kOversize, 0, 8, 2, nullptr);
      }
      catch (const std::exception&) {
        PublishTerminal(selected, TicketStatus::kError, 0, 8, 3, nullptr);
      }
    }
  }
}

void PersistentPlannerService::Close() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (closed_.load(std::memory_order_acquire)) return;
    closed_.store(true, std::memory_order_release);
    for (std::size_t index = 0; index < capacities_.ring_capacity; ++index) {
      Slot& slot = *slots_[index];
      const TicketStatus status = slot.status.load(std::memory_order_acquire);
      if (status == TicketStatus::kReserved || status == TicketStatus::kArmed) {
        slot.cancel_requested.store(true, std::memory_order_release);
        slot.status.store(TicketStatus::kClosed, std::memory_order_release);
      } else if (status == TicketStatus::kRunning) {
        slot.cancel_requested.store(true, std::memory_order_release);
      }
    }
  }
  work_ready_.notify_all();
  state_changed_.notify_all();
  if (worker_.joinable()) worker_.join();
}

std::size_t PersistentPlannerService::slot_resident_bytes() const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (capacities_.ring_capacity == 0) return 0;
  const Slot& slot = *slots_[0];
  return Bytes(slot.registry_specs) + Bytes(slot.registry_masks) +
         Bytes(slot.registry_parents) + Bytes(slot.registry_depths) +
         Bytes(slot.ticket_registry_input_specs) +
         Bytes(slot.ticket_registry_input_masks) +
         Bytes(slot.ticket_registry_input_parents) +
         Bytes(slot.ticket_registry_input_depths) +
         Bytes(slot.scratch_specs) + Bytes(slot.scratch_masks) +
         Bytes(slot.scratch_parents) + Bytes(slot.scratch_depths) +
         Bytes(slot.resolver_hash_indices) + Bytes(slot.resolver_hash_stamps) +
         Bytes(slot.effect_resolutions) + Bytes(slot.continuation_resolutions) + Bytes(slot.bound_effect_templates) +
         Bytes(slot.row_recipe_memos) + Bytes(slot.row_recipes) + Bytes(slot.union_pair_stamps) + Bytes(slot.sampling_runs) +
         Bytes(slot.parallel_edges) + Bytes(slot.parallel_runs) + Bytes(slot.parallel_core_group_offsets) + Bytes(slot.parallel_effect_offsets) + Bytes(slot.parallel_effect_targets) + Bytes(slot.parallel_effect_needed) + Bytes(slot.parallel_effect_rows) + Bytes(slot.gpu_edges) + Bytes(slot.gpu_results) + Bytes(slot.semantic_core_max_events) + Bytes(slot.semantic_core_plans) +
         Bytes(slot.parallel_sort_scratch) + Bytes(slot.union_chunk_stamps) +
         Bytes(slot.row_resolutions) + Bytes(slot.transition_resolutions) + Bytes(slot.schema_core_row_offsets) +
         Bytes(slot.state_batch_storage) + Bytes(slot.state_batch_queries) +
         Bytes(slot.frontier_effects) + Bytes(slot.frontier_programs) +
         Bytes(slot.frontier_effect_row) + Bytes(slot.frontier_hashes) +
         Bytes(slot.frontier_counts) + Bytes(slot.frontier_widths) + Bytes(slot.following_stamps) +
         Bytes(slot.reachable_words) + Bytes(slot.frontier_words) +
         Bytes(slot.following_words) + Bytes(slot.compact_reachable) +
         Bytes(slot.compact_productive) + Bytes(slot.frontier_order) +
         Bytes(slot.following_order) + Bytes(slot.next_order) +
         Bytes(slot.group_representatives) + Bytes(slot.group_heads) +
         Bytes(slot.group_tails) + Bytes(slot.next_group_source) +
         Bytes(slot.target_stamps) + Bytes(slot.plain_targets) +
         Bytes(slot.choice_targets) + Bytes(slot.touched_rows) +
         Bytes(slot.touched_row_stamps) + Bytes(slot.group_hash_groups) +
         Bytes(slot.group_hash_stamps) + Bytes(slot.registry_hash_indices) +
         Bytes(slot.registry_hash_stamps) +
         Bytes(slot.dynamic_registry_hash_buckets) + Bytes(slot.active_rows) +
         Bytes(slot.frontier_cells) + Bytes(slot.active_codes) +
         Bytes(slot.edge_label_ids) + Bytes(slot.public_group_edges) + Bytes(slot.active_global_labels) + Bytes(slot.group_label_lengths) +
         Bytes(slot.sampling_group_offsets) +
         Bytes(slot.default_labels) + Bytes(slot.override_labels) +
         Bytes(slot.classifier_group_offsets) +
         Bytes(slot.classifier_group_ids) + Bytes(slot.classifier_group_weights) + Bytes(slot.label_counts) +
         Bytes(slot.label_cursors) + Bytes(slot.token_ids) +
         Bytes(slot.special_token_ids) + Bytes(slot.class_packed_rows) +
         Bytes(slot.token_class_ids) +
         Bytes(slot.classifier_base_row) +
         Bytes(slot.classifier_base_group_counts) +
         Bytes(slot.classifier_group_deltas) +
         Bytes(slot.classifier_group_delta_stamps) +
         Bytes(slot.classifier_touched_groups) +
         Bytes(slot.classifier_event_deltas) + Bytes(slot.classifier_event_stamps) +
         Bytes(slot.classifier_touched_events) +
         Bytes(slot.class_relocation) + Bytes(slot.class_hash_slots) + Bytes(slot.class_hashes) +
         Bytes(slot.projected_event_pairs) + Bytes(slot.previous_label_counts) +
         Bytes(slot.previous_touched_labels) +
         Bytes(slot.signature_slots) + Bytes(slot.signature_offsets) + Bytes(slot.signature_lengths) +
         Bytes(slot.signature_keys) + Bytes(slot.projected_event_keys) + Bytes(slot.signature_pairs) +
         Bytes(slot.signature_pair_arena) +
         Bytes(slot.classifier_ordinary_output_indices) +
         Bytes(slot.cell_environments) + Bytes(slot.active_row_lookup) + Bytes(slot.cell_word_ranks) +
         Bytes(slot.core_offsets) +
         Bytes(slot.replay_edge_application_offsets) + Bytes(slot.replay_edge_groups) +
         Bytes(slot.core_active_row_offsets) + Bytes(slot.active_row_cell_offsets) +
         Bytes(slot.active_cores) +
         Bytes(slot.application_sources) + Bytes(slot.application_targets) + Bytes(slot.application_runs) + Bytes(slot.application_ranges) +
         Bytes(slot.application_groups) +
         Bytes(slot.device_application_groups) +
         Bytes(slot.device_group_original_ids) + Bytes(slot.device_group_predicate_ids) + Bytes(slot.terminal_cells) +
         Bytes(slot.global_label_to_compact) + Bytes(slot.global_label_stamps) +
         Bytes(slot.global_label_last_group) + Bytes(slot.global_label_words) +
         Bytes(slot.global_label_word_stamps) + Bytes(slot.touched_label_words) +
         Bytes(slot.following_widths) + Bytes(slot.reachable_stamps) +
         Bytes(slot.union_sources) + Bytes(slot.union_plain) + Bytes(slot.union_choices);
}

}  // namespace fa_decode::planner_service
