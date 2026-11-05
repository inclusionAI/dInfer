#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include "schema_selector_extract.hpp"
#include "cold_byte_memo.hpp"
#include "symbolic_choice_core.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <deque>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {
using dconstrain::symbolic_choice::ChoiceOp;
using dconstrain::symbolic_choice::SymbolicAtom;
using dconstrain::symbolic_choice::SymbolicPair;
using dconstrain::symbolic_choice::IntersectChoicePrefix;
using dconstrain::symbolic_choice::CanonicalizePendingSelections;
using dconstrain::symbolic_choice::SymbolicPendingCanApply;
using dconstrain::symbolic_choice::CanonicalizeSymbolicReady;


constexpr const char* kCapsuleName =
    "dconstrain._core.NativeLocalEffectCompiler";

struct Buffer {
  Py_buffer value{};
  bool acquired = false;

  Buffer() = default;
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() {
    if (acquired) {
      PyBuffer_Release(&value);
    }
  }
};

bool AcquireBuffer(PyObject* object, Py_ssize_t item_size, const char* name,
                   Buffer* output) {
  if (PyObject_GetBuffer(object, &output->value, PyBUF_CONTIG_RO) < 0) {
    return false;
  }
  output->acquired = true;
  if (output->value.len % item_size != 0) {
    PyErr_Format(PyExc_ValueError, "%s has an invalid packed width", name);
    return false;
  }
  if (output->value.len > 0 && item_size > 1 &&
      reinterpret_cast<std::uintptr_t>(output->value.buf) % item_size != 0) {
    PyErr_Format(PyExc_ValueError, "%s is not naturally aligned", name);
    return false;
  }
  return true;
}

template <typename T>
const T* Data(const Buffer& buffer) {
  return static_cast<const T*>(buffer.value.buf);
}

template <typename T>
std::size_t Size(const Buffer& buffer) {
  return static_cast<std::size_t>(buffer.value.len) / sizeof(T);
}

bool OrderedOffsets(const std::uint32_t* values, std::size_t count,
                    std::uint32_t terminal) {
  if (count == 0 || values[0] != 0 || values[count - 1] != terminal) {
    return false;
  }
  for (std::size_t index = 1; index < count; ++index) {
    if (values[index] < values[index - 1]) {
      return false;
    }
  }
  return true;
}



struct ThreadIdentity {
  std::uint32_t pc = 0;
  std::vector<std::uint32_t> return_pcs;
  std::int32_t net_delta = 0;
  std::vector<ChoiceOp> choice_ops;
  std::uint32_t total_pushes = 0;
  std::uint32_t peak_excursion = 0;

  auto Key() const {
    return std::tie(pc, return_pcs, net_delta, choice_ops, total_pushes,
                    peak_excursion);
  }
  bool operator<(const ThreadIdentity& other) const {
    return Key() < other.Key();
  }
  bool operator==(const ThreadIdentity& other) const {
    return Key() == other.Key();
  }
};

struct Thread {
  ThreadIdentity identity;
  std::int32_t minimum_delta = 0;

  bool operator<(const Thread& other) const {
    if (identity < other.identity) {
      return true;
    }
    if (other.identity < identity) {
      return false;
    }
    return minimum_delta < other.minimum_delta;
  }
  bool operator==(const Thread& other) const {
    return identity == other.identity && minimum_delta == other.minimum_delta;
  }
};

struct ResidualIdentity {
  std::uint32_t bytes_consumed = 0;
  std::int32_t net_delta = 0;
  std::vector<ChoiceOp> choice_ops;
  std::uint32_t total_pushes = 0;
  std::uint32_t peak_excursion = 0;

  auto Key() const {
    return std::tie(bytes_consumed, net_delta, choice_ops, total_pushes,
                    peak_excursion);
  }
  bool operator<(const ResidualIdentity& other) const {
    return Key() < other.Key();
  }
  bool operator==(const ResidualIdentity& other) const {
    return Key() == other.Key();
  }
};

struct Residual {
  ResidualIdentity identity;
  std::int32_t minimum_delta = 0;

  bool operator<(const Residual& other) const {
    return std::tie(identity.bytes_consumed, identity.net_delta, minimum_delta,
                    identity.choice_ops, identity.total_pushes,
                    identity.peak_excursion) <
           std::tie(other.identity.bytes_consumed, other.identity.net_delta,
                    other.minimum_delta, other.identity.choice_ops,
                    other.identity.total_pushes,
                    other.identity.peak_excursion);
  }
  bool operator==(const Residual& other) const {
    return identity == other.identity && minimum_delta == other.minimum_delta;
  }
};

struct KernelResidualIdentity {
  std::int32_t net_delta = 0;
  std::vector<ChoiceOp> choice_ops;
  std::uint32_t total_pushes = 0;
  std::uint32_t peak_excursion = 0;

  auto Key() const {
    return std::tie(net_delta, choice_ops, total_pushes, peak_excursion);
  }
  bool operator<(const KernelResidualIdentity& other) const {
    return Key() < other.Key();
  }
};

struct KernelResidual {
  KernelResidualIdentity identity;
  std::int32_t minimum_delta = 0;

  bool operator<(const KernelResidual& other) const {
    return std::tie(identity.net_delta, minimum_delta, identity.choice_ops,
                    identity.total_pushes, identity.peak_excursion) <
           std::tie(other.identity.net_delta, other.minimum_delta,
                    other.identity.choice_ops, other.identity.total_pushes,
                    other.identity.peak_excursion);
  }
};

struct TransitionKernel {
  std::uint32_t target_state = 0;
  std::vector<KernelResidual> residuals;
};

// Residual prefixes are immutable within one vocabulary traversal. Most byte
// steps add nothing: retain the same owner instead of copying nested choice-op
// vectors into Advance, every retained LCP slot and the effect lookup key.
using ResidualRows = std::shared_ptr<const std::vector<Residual>>;
const std::vector<Residual>& ResidualValues(const ResidualRows& rows) {
  static const std::vector<Residual> empty;
  return rows ? *rows : empty;
}

struct EffectKey {
  bool empty_piece = false;
  std::uint32_t state_id = 0;
  ResidualRows residuals;
  // CompileSpans owns this map only while its bound vocabulary buffers live.
  // Published Effect records still own their representative strings.
  std::string_view residual_piece;

  bool operator<(const EffectKey& other) const {
    if (empty_piece != other.empty_piece) return empty_piece < other.empty_piece;
    if (state_id != other.state_id) return state_id < other.state_id;
    if (residuals != other.residuals) {
      const auto& left = ResidualValues(residuals);
      const auto& right = ResidualValues(other.residuals);
      if (left < right) return true;
      if (right < left) return false;
    }
    return residual_piece < other.residual_piece;
  }
};

struct Effect {
  std::string representative_piece;
  std::vector<Thread> continuations;
  std::vector<Residual> residuals;
  bool empty_piece = false;
};

struct Span {
  std::uint32_t start = 0;
  std::uint32_t end = 0;
  std::uint32_t effect = 0;
};

struct CompileResult {
  std::vector<Span> spans;
  std::vector<Effect> effects;
};

struct Program {
  std::uint32_t state_count = 0;
  std::vector<std::uint32_t> byte_pc_offsets;
  std::vector<std::uint8_t> byte_values;
  std::vector<std::uint32_t> byte_edge_offsets;
  std::vector<std::uint32_t> byte_targets;
  std::vector<std::int32_t> byte_deltas;
  std::vector<std::uint32_t> epsilon_offsets;
  std::vector<std::uint32_t> epsilon_targets;
  std::vector<std::uint32_t> call_offsets;
  std::vector<std::uint32_t> call_targets;
  std::vector<std::uint32_t> call_returns;
  std::vector<std::uint32_t> choice_offsets;
  std::vector<std::uint32_t> choice_targets;
  std::vector<ChoiceOp> choice_ops;
  std::vector<std::uint8_t> accepts;
  std::vector<std::uint8_t> closed_root_sources;
  std::int32_t complete_pc = -1;
  std::uint32_t max_closure_threads = 0;
  std::uint64_t resident_bytes = sizeof(Program);

  void AccountStorage() {
    resident_bytes += sizeof(std::uint32_t) *
                      (byte_pc_offsets.capacity() +
                       byte_edge_offsets.capacity() + byte_targets.capacity() +
                       epsilon_offsets.capacity() +
                       epsilon_targets.capacity() + call_offsets.capacity() +
                       call_targets.capacity() + call_returns.capacity() +
                       choice_offsets.capacity() + choice_targets.capacity());
    resident_bytes += sizeof(std::int32_t) * byte_deltas.capacity();
    resident_bytes += sizeof(std::uint8_t) *
                      (byte_values.capacity() + accepts.capacity() + closed_root_sources.capacity());
    resident_bytes += sizeof(ChoiceOp) * choice_ops.capacity();
  }
};

class Compiler {
 public:
  std::mutex mutex;
  std::shared_ptr<const Program> program;

  std::map<std::vector<Thread>, std::uint32_t> active_state_ids;
  std::vector<const std::vector<Thread>*> active_states;
  std::vector<std::unique_ptr<std::array<std::int32_t, 256>>>
      transition_rows;
  std::vector<TransitionKernel> kernels;
  std::uint64_t resident_bytes = sizeof(Compiler);

  explicit Compiler(std::shared_ptr<const Program> source_program)
      : program(std::move(source_program)) {
    if (!program) {
      throw std::invalid_argument("local-effect compiler requires a program");
    }
    const auto empty = active_state_ids.emplace(std::vector<Thread>(), 0).first;
    active_states.push_back(&empty->first);
    transition_rows.push_back(nullptr);
    resident_bytes += sizeof(decltype(active_state_ids)::value_type) +
                      3 * sizeof(void*) +
                      active_states.capacity() *
                          sizeof(decltype(active_states)::value_type) +
                      transition_rows.capacity() *
                          sizeof(decltype(transition_rows)::value_type);
  }

  static std::uint64_t ThreadPayloadBytes(
      const std::vector<Thread>& threads) {
    std::uint64_t total = sizeof(Thread) * threads.capacity();
    for (const auto& thread : threads) {
      total += sizeof(std::uint32_t) *
               thread.identity.return_pcs.capacity();
      total += sizeof(ChoiceOp) * thread.identity.choice_ops.capacity();
    }
    return total;
  }

  std::uint32_t InternActiveState(std::vector<Thread> threads) {
    const auto known = active_state_ids.lower_bound(threads);
    if (known != active_state_ids.end() && !(threads < known->first)) {
      return known->second;
    }
    if (active_states.size() >= std::numeric_limits<std::uint32_t>::max()) {
      throw std::overflow_error("local-effect states exceed uint32 IDs");
    }
    const auto state_id = static_cast<std::uint32_t>(active_states.size());
    const auto inserted =
        active_state_ids.emplace_hint(known, std::move(threads), state_id);
    const auto prior_active_capacity = active_states.capacity();
    const auto prior_row_capacity = transition_rows.capacity();
    active_states.push_back(&inserted->first);
    transition_rows.push_back(nullptr);
    resident_bytes += sizeof(decltype(active_state_ids)::value_type) +
                      3 * sizeof(void*) + ThreadPayloadBytes(inserted->first) +
                      (active_states.capacity() - prior_active_capacity) *
                          sizeof(decltype(active_states)::value_type) +
                      (transition_rows.capacity() - prior_row_capacity) *
                          sizeof(decltype(transition_rows)::value_type);
    return state_id;
  }

  std::uint32_t Start(std::int32_t source_pc) {
    if (source_pc == program->complete_pc) {
      return 0;
    }
    if (source_pc < 0 ||
        static_cast<std::uint32_t>(source_pc) >= program->state_count) {
      throw std::invalid_argument("source PC is outside the local RTN");
    }
    Thread thread;
    thread.identity.pc = static_cast<std::uint32_t>(source_pc);
    return InternActiveState({std::move(thread)});
  }

  std::pair<std::uint32_t, std::uint32_t> ByteRange(
      std::uint32_t pc, std::uint8_t byte) const {
    const auto begin = program->byte_pc_offsets[pc];
    const auto end = program->byte_pc_offsets[pc + 1];
    const auto first = program->byte_values.begin() + begin;
    const auto last = program->byte_values.begin() + end;
    const auto found = std::lower_bound(first, last, byte);
    if (found == last || *found != byte) {
      return {0, 0};
    }
    const auto group =
        static_cast<std::uint32_t>(found - program->byte_values.begin());
    return {program->byte_edge_offsets[group],
            program->byte_edge_offsets[group + 1]};
  }

  bool PcHasBytes(std::uint32_t pc) const {
    return program->byte_pc_offsets[pc] != program->byte_pc_offsets[pc + 1];
  }

  TransitionKernel BuildKernel(std::uint32_t source_state,
                               std::uint8_t byte) {
    std::deque<Thread> queue;
    std::map<ThreadIdentity, std::int32_t> best_minimum;
    std::map<ThreadIdentity, std::int32_t> ready;
    std::map<KernelResidualIdentity, std::int32_t> residual_best;
    auto enqueue = [&](Thread thread) {
      auto [known, inserted] =
          best_minimum.try_emplace(thread.identity, thread.minimum_delta);
      if (!inserted) {
        if (known->second >= thread.minimum_delta) return;
        known->second = thread.minimum_delta;
      }
      queue.push_back(std::move(thread));
    };
    for (const auto& thread : *active_states[source_state]) {
      const auto [begin, end] = ByteRange(thread.identity.pc, byte);
      for (std::uint32_t edge = begin; edge < end; ++edge) {
        Thread seed = thread;
        seed.identity.pc = program->byte_targets[edge];
        seed.identity.net_delta += program->byte_deltas[edge];
        seed.minimum_delta =
            std::min(seed.minimum_delta, seed.identity.net_delta);
        seed.identity.total_pushes +=
            program->byte_deltas[edge] > 0 ? 1 : 0;
        seed.identity.peak_excursion = std::max<std::uint32_t>(
            seed.identity.peak_excursion,
            static_cast<std::uint32_t>(std::max(0, seed.identity.net_delta)));
        enqueue(std::move(seed));
      }
    }

    std::uint32_t visits = 0;
    while (!queue.empty()) {
      Thread thread = std::move(queue.front());
      queue.pop_front();
      if (best_minimum.at(thread.identity) != thread.minimum_delta) {
        continue;
      }
      if (++visits > program->max_closure_threads) {
        throw std::runtime_error(
            "local token-effect closure exceeded max_local_threads");
      }
      const auto pc = thread.identity.pc;
      for (std::uint32_t edge = program->epsilon_offsets[pc];
           edge < program->epsilon_offsets[pc + 1]; ++edge) {
        Thread target = thread;
        target.identity.pc = program->epsilon_targets[edge];
        enqueue(std::move(target));
      }
      for (std::uint32_t edge = program->call_offsets[pc];
           edge < program->call_offsets[pc + 1]; ++edge) {
        Thread target = thread;
        target.identity.pc = program->call_targets[edge];
        target.identity.return_pcs.push_back(program->call_returns[edge]);
        enqueue(std::move(target));
      }
      for (std::uint32_t edge = program->choice_offsets[pc];
           edge < program->choice_offsets[pc + 1]; ++edge) {
        Thread target = thread;
        target.identity.pc = program->choice_targets[edge];
        target.identity.choice_ops.push_back(program->choice_ops[edge]);
        enqueue(std::move(target));
      }
      if (program->accepts[pc] != 0) {
        if (!thread.identity.return_pcs.empty()) {
          Thread target = thread;
          target.identity.pc = target.identity.return_pcs.back();
          target.identity.return_pcs.pop_back();
          enqueue(std::move(target));
        } else {
          KernelResidualIdentity identity{
              thread.identity.net_delta, thread.identity.choice_ops,
              thread.identity.total_pushes,
              thread.identity.peak_excursion};
          auto [known, inserted] =
              residual_best.try_emplace(std::move(identity), thread.minimum_delta);
          if (!inserted) known->second = std::max(known->second, thread.minimum_delta);
        }
      }
      if (PcHasBytes(pc)) {
        auto [known, inserted] = ready.try_emplace(thread.identity, thread.minimum_delta);
        if (!inserted) known->second = std::max(known->second, thread.minimum_delta);
      }
    }

    std::vector<Thread> active;
    active.reserve(ready.size());
    for (const auto& [identity, minimum] : ready) {
      active.push_back(Thread{identity, minimum});
    }
    std::vector<KernelResidual> residuals;
    residuals.reserve(residual_best.size());
    for (const auto& [identity, minimum] : residual_best) {
      residuals.push_back(KernelResidual{identity, minimum});
    }
    std::sort(residuals.begin(), residuals.end());
    return TransitionKernel{InternActiveState(std::move(active)),
                            std::move(residuals)};
  }

  std::pair<std::uint32_t, ResidualRows> Advance(
      std::uint32_t source_state, const ResidualRows& residuals,
      std::uint32_t bytes_consumed, std::uint8_t byte, bool closed_root = false) {
    // A residual describes an earlier accepted prefix, not a live local RTN
    // thread. With no active threads, no byte can produce another residual or
    // state: avoid constructing empty transition kernels for suffix bytes.
    if (active_states[source_state]->empty()) {
      return {0, closed_root ? ResidualRows{} : residuals};
    }
    if (!transition_rows[source_state]) {
      transition_rows[source_state] =
          std::make_unique<std::array<std::int32_t, 256>>();
      transition_rows[source_state]->fill(-1);
      resident_bytes += sizeof(std::array<std::int32_t, 256>);
    }
    auto kernel_id = (*transition_rows[source_state])[byte];
    if (kernel_id < 0) {
      if (kernels.size() >=
          static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("local transition kernels exceed int32 IDs");
      }
      kernel_id = static_cast<std::int32_t>(kernels.size());
      auto kernel = BuildKernel(source_state, byte);
      std::uint64_t residual_bytes =
          sizeof(KernelResidual) * kernel.residuals.capacity();
      for (const auto& residual : kernel.residuals) {
        residual_bytes += sizeof(ChoiceOp) *
                          residual.identity.choice_ops.capacity();
      }
      const auto prior_kernel_capacity = kernels.capacity();
      kernels.push_back(std::move(kernel));
      resident_bytes +=
          (kernels.capacity() - prior_kernel_capacity) *
              sizeof(decltype(kernels)::value_type) +
          residual_bytes;
      (*transition_rows[source_state])[byte] = kernel_id;
    }
    const auto& kernel = kernels[kernel_id];
    if (kernel.residuals.empty()) {
      return {kernel.target_state, closed_root ? ResidualRows{} : residuals};
    }
    // Retained residuals end at an earlier byte of this same LCP path.
    // Kernel residuals are already unique and canonically sorted by every
    // remaining field. Their new, strictly greater bytes_consumed prefix
    // makes concatenation the exact sorted union: no map/re-sort is needed.
    auto updated = std::make_shared<std::vector<Residual>>();
    const auto& previous = ResidualValues(closed_root ? ResidualRows{} : residuals);
    updated->reserve(previous.size() + kernel.residuals.size());
    updated->insert(updated->end(), previous.begin(), previous.end());
    for (const auto& residual : kernel.residuals) {
      updated->push_back(Residual{ResidualIdentity{
          bytes_consumed + 1, residual.identity.net_delta,
          residual.identity.choice_ops, residual.identity.total_pushes,
          residual.identity.peak_excursion}, residual.minimum_delta});
    }
    return {kernel.target_state, std::move(updated)};
  }

  CompileResult CompileSpans(std::int32_t source_pc,
                             const std::uint32_t* piece_offsets,
                             std::size_t entry_count,
                             const std::uint8_t* piece_bytes,
                             const std::uint32_t* lcp_lengths,
                             const std::uint64_t* prefix_offsets,
                             const std::uint32_t* prefix_ends) {
    // A proven root-only source has no opaque caller. Completion of an
    // earlier token prefix cannot consume any subsequent byte. Keep only
    // returns at the current end; preserve exact replay for those tokens.
    const bool closed_root = source_pc >= 0 && !program->closed_root_sources.empty()
        && program->closed_root_sources.at(source_pc) != 0;
    const auto initial_state = Start(source_pc);
    std::vector<std::uint32_t> path_states{initial_state};
    std::vector<ResidualRows> path_residuals(1);
    std::vector<std::uint32_t> path_bytes_consumed{0};
    std::vector<std::uint8_t> path_dead{
        static_cast<std::uint8_t>(active_states[initial_state]->empty())};
    std::size_t path_length = 1;
    bool reset_lcp = true;
    std::size_t entry = 0;
    std::map<EffectKey, std::uint32_t> effect_ids;
    std::unordered_map<std::uint32_t, std::uint32_t> effects_by_state;
    std::uint32_t empty_effect = std::numeric_limits<std::uint32_t>::max();
    CompileResult result;
    std::uint32_t pending_start = 0;
    std::uint32_t pending_end = 0;
    std::uint32_t pending_effect = 0;
    bool has_pending = false;

    while (entry < entry_count) {
      const auto piece_begin = piece_offsets[entry];
      const auto piece_end = piece_offsets[entry + 1];
      const auto piece_length = piece_end - piece_begin;
      const auto lcp = reset_lcp ? 0 : lcp_lengths[entry];
      reset_lcp = false;
      if (lcp >= path_length || lcp > piece_length) {
        throw std::invalid_argument("vocabulary LCP exceeds retained path");
      }
      path_length = lcp + 1;
      auto state_id = path_states[lcp];
      auto residuals = path_residuals[lcp];
      auto bytes_consumed = path_bytes_consumed[lcp];
      bool dead = path_dead[lcp] != 0;
      std::size_t collapse_end = entry + 1;
      bool collapsed = false;
      for (std::uint32_t offset = lcp; offset < piece_length; ++offset) {
        if (!dead || bytes_consumed == 0) {
          auto advanced = Advance(state_id, residuals, bytes_consumed,
                                  piece_bytes[piece_begin + offset], closed_root);
          state_id = advanced.first;
          residuals = std::move(advanced.second);
          ++bytes_consumed;
          dead = active_states[state_id]->empty() && !residuals;
        }
        if (path_length == path_states.size()) {
          path_states.push_back(state_id);
          path_residuals.push_back(residuals);
          path_bytes_consumed.push_back(bytes_consumed);
          path_dead.push_back(dead);
        } else {
          path_states[path_length] = state_id;
          path_residuals[path_length] = residuals;
          path_bytes_consumed[path_length] = bytes_consumed;
          path_dead[path_length] = dead;
        }
        ++path_length;
        if (dead && bytes_consumed > 0) {
          collapse_end = prefix_ends[prefix_offsets[entry] + offset];
          collapsed = true;
          break;
        }
      }

      const bool empty_piece = piece_length == 0;
      auto append_effect = [&]() {
        if (result.effects.size() >=
            std::numeric_limits<std::uint32_t>::max()) {
          throw std::overflow_error("local token effects exceed uint32 IDs");
        }
        const auto effect_id = static_cast<std::uint32_t>(result.effects.size());
        Effect effect;
        effect.continuations = *active_states[state_id];
        effect.residuals = ResidualValues(residuals);
        effect.empty_piece = empty_piece;
        effect.representative_piece.assign(
            reinterpret_cast<const char*>(piece_bytes + piece_begin),
            bytes_consumed);
        result.effects.push_back(std::move(effect));
        return effect_id;
      };
      std::uint32_t effect_id;
      if (empty_piece) {
        if (empty_effect == std::numeric_limits<std::uint32_t>::max())
          empty_effect = append_effect();
        effect_id = empty_effect;
      } else if (!residuals) {
        // Exact integer identity, as in the scalar span reference. Retain
        // sparse storage: state IDs may come from previous source-PC rows.
        const auto known = effects_by_state.find(state_id);
        if (known != effects_by_state.end()) {
          effect_id = known->second;
        } else {
          effect_id = append_effect();
          effects_by_state.emplace(state_id, effect_id);
        }
      } else {
        EffectKey key;
        key.state_id = state_id;
        key.residuals = residuals;
        key.residual_piece = std::string_view(
            reinterpret_cast<const char*>(piece_bytes + piece_begin), piece_length);
        auto known = effect_ids.lower_bound(key);
        if (known == effect_ids.end() || key < known->first) {
          effect_id = append_effect();
          effect_ids.emplace_hint(known, std::move(key), effect_id);
        } else {
          effect_id = known->second;
        }
      }

      const auto current_start = static_cast<std::uint32_t>(entry);
      const auto current_end = static_cast<std::uint32_t>(collapse_end);
      if (has_pending && pending_effect == effect_id &&
          pending_end == current_start) {
        pending_end = current_end;
      } else {
        if (has_pending) {
          result.spans.push_back(
              Span{pending_start, pending_end, pending_effect});
        }
        pending_start = current_start;
        pending_end = current_end;
        pending_effect = effect_id;
        has_pending = true;
      }

      if (collapsed) {
        entry = collapse_end;
        reset_lcp = true;
        path_length = 1;
      } else {
        ++entry;
      }
    }
    if (has_pending) {
      result.spans.push_back(Span{pending_start, pending_end, pending_effect});
    }
    return result;
  }
};

struct BoundLocalVocabulary {
  std::array<Buffer, 5> buffers;
  PyObject* owners = nullptr;
  ~BoundLocalVocabulary() { Py_XDECREF(owners); }
  bool Matches(PyObject* tables) const {
    if (!owners) return false;
    for (Py_ssize_t i = 0; i < 5; ++i)
      if (PyTuple_GET_ITEM(owners, i) != PySequence_Fast_GET_ITEM(tables, i)) return false;
    return true;
  }
};

class CompilerPool {
 public:
  // GIL-protected binding of immutable SERVICE tables; in-flight compiles
  // retain their own shared owner when another vocabulary replaces this slot.
  std::shared_ptr<BoundLocalVocabulary> vocabulary_binding;
  std::shared_ptr<const Program> program;
  std::vector<std::unique_ptr<Compiler>> shards;

  CompilerPool(std::shared_ptr<const Program> source_program,
               std::uint32_t shard_count)
      : program(std::move(source_program)) {
    if (!program || shard_count == 0) {
      throw std::invalid_argument(
          "local-effect compiler pool requires a program and positive shards");
    }
    shards.reserve(shard_count);
    for (std::uint32_t shard = 0; shard < shard_count; ++shard) {
      shards.push_back(std::make_unique<Compiler>(program));
    }
  }

  Compiler& ForSource(std::int32_t source_pc) {
    const auto shard = source_pc < 0
                           ? std::size_t{0}
                           : static_cast<std::size_t>(source_pc) % shards.size();
    return *shards[shard];
  }

  std::uint64_t ResidentBytes() const {
    std::uint64_t total = sizeof(CompilerPool) + program->resident_bytes +
                          shards.capacity() * sizeof(decltype(shards)::value_type);
    // Payload buffers belong to SERVICE, not to this schema's RTN compiler.
    if (vocabulary_binding) total += sizeof(BoundLocalVocabulary) + sizeof(PyTupleObject) + 5 * sizeof(PyObject*);
    for (const auto& shard : shards) {
      std::lock_guard<std::mutex> lock(shard->mutex);
      total += shard->resident_bytes;
    }
    return total;
  }
};

template <typename T>
std::vector<T> Copy(const Buffer& buffer) {
  const auto size = Size<T>(buffer);
  if (size == 0) {
    return {};
  }
  const auto* values = Data<T>(buffer);
  return std::vector<T>(values, values + size);
}

void DeleteCompiler(PyObject* capsule) {
  auto* compiler = static_cast<CompilerPool*>(
      PyCapsule_GetPointer(capsule, kCapsuleName));
  delete compiler;
}

PyObject* CreateCompiler(PyObject*, PyObject* args) {
  PyObject* tables_object;
  int complete_pc;
  unsigned int max_closure_threads;
  unsigned int shard_count = 1;
  PyObject* closed_sources_object = Py_None;
  if (!PyArg_ParseTuple(args, "OiI|IO", &tables_object, &complete_pc,
                        &max_closure_threads, &shard_count, &closed_sources_object)) {
    return nullptr;
  }
  if (shard_count == 0) {
    PyErr_SetString(PyExc_ValueError,
                    "local-effect compiler shard count must be positive");
    return nullptr;
  }
  PyObject* tables =
      PySequence_Fast(tables_object, "local RTN tables must be a sequence");
  if (tables == nullptr) {
    return nullptr;
  }
  if (PySequence_Fast_GET_SIZE(tables) != 16) {
    Py_DECREF(tables);
    PyErr_SetString(PyExc_ValueError, "local RTN requires 16 packed tables");
    return nullptr;
  }
  std::array<Buffer, 16> buffers;
  const std::array<Py_ssize_t, 16> widths = {4, 1, 4, 4, 4, 4, 4, 4,
                                             4, 4, 4, 4, 1, 4, 4, 1};
  const std::array<const char*, 16> names = {
      "byte PC offsets", "byte values", "byte edge offsets", "byte targets",
      "byte deltas", "epsilon offsets", "epsilon targets", "call offsets",
      "call targets", "call returns", "choice offsets", "choice targets",
      "choice kinds", "choice specs", "choice fields", "rule accepts"};
  for (std::size_t index = 0; index < buffers.size(); ++index) {
    if (!AcquireBuffer(PySequence_Fast_GET_ITEM(tables, index), widths[index],
                       names[index], &buffers[index])) {
      Py_DECREF(tables);
      return nullptr;
    }
  }
  Py_DECREF(tables);

  const auto state_count = Size<std::uint8_t>(buffers[15]);
  const auto byte_group_count = Size<std::uint8_t>(buffers[1]);
  const auto byte_edge_count = Size<std::uint32_t>(buffers[3]);
  const auto epsilon_edge_count = Size<std::uint32_t>(buffers[6]);
  const auto call_edge_count = Size<std::uint32_t>(buffers[8]);
  const auto choice_edge_count = Size<std::uint32_t>(buffers[11]);
  if (state_count == 0 || state_count > std::numeric_limits<std::uint32_t>::max() ||
      max_closure_threads == 0 ||
      Size<std::uint32_t>(buffers[0]) != state_count + 1 ||
      Size<std::uint32_t>(buffers[2]) != byte_group_count + 1 ||
      Size<std::int32_t>(buffers[4]) != byte_edge_count ||
      Size<std::uint32_t>(buffers[5]) != state_count + 1 ||
      Size<std::uint32_t>(buffers[7]) != state_count + 1 ||
      Size<std::uint32_t>(buffers[9]) != call_edge_count ||
      Size<std::uint32_t>(buffers[10]) != state_count + 1 ||
      Size<std::uint8_t>(buffers[12]) != choice_edge_count ||
      Size<std::uint32_t>(buffers[13]) != choice_edge_count ||
      Size<std::int32_t>(buffers[14]) != choice_edge_count ||
      !OrderedOffsets(Data<std::uint32_t>(buffers[0]), state_count + 1,
                      static_cast<std::uint32_t>(byte_group_count)) ||
      !OrderedOffsets(Data<std::uint32_t>(buffers[2]), byte_group_count + 1,
                      static_cast<std::uint32_t>(byte_edge_count)) ||
      !OrderedOffsets(Data<std::uint32_t>(buffers[5]), state_count + 1,
                      static_cast<std::uint32_t>(epsilon_edge_count)) ||
      !OrderedOffsets(Data<std::uint32_t>(buffers[7]), state_count + 1,
                      static_cast<std::uint32_t>(call_edge_count)) ||
      !OrderedOffsets(Data<std::uint32_t>(buffers[10]), state_count + 1,
                      static_cast<std::uint32_t>(choice_edge_count))) {
    PyErr_SetString(PyExc_ValueError, "packed local RTN shapes are inconsistent");
    return nullptr;
  }
  const auto* pc_offsets = Data<std::uint32_t>(buffers[0]);
  const auto* byte_values = Data<std::uint8_t>(buffers[1]);
  for (std::size_t pc = 0; pc < state_count; ++pc) {
    if (!std::is_sorted(byte_values + pc_offsets[pc],
                        byte_values + pc_offsets[pc + 1]) ||
        std::adjacent_find(byte_values + pc_offsets[pc],
                           byte_values + pc_offsets[pc + 1]) !=
            byte_values + pc_offsets[pc + 1]) {
      PyErr_SetString(PyExc_ValueError,
                      "byte groups must be strictly ordered within each PC");
      return nullptr;
    }
  }

  auto program = std::make_shared<Program>();
  program->state_count = static_cast<std::uint32_t>(state_count);
  program->byte_pc_offsets = Copy<std::uint32_t>(buffers[0]);
  program->byte_values = Copy<std::uint8_t>(buffers[1]);
  program->byte_edge_offsets = Copy<std::uint32_t>(buffers[2]);
  program->byte_targets = Copy<std::uint32_t>(buffers[3]);
  program->byte_deltas = Copy<std::int32_t>(buffers[4]);
  program->epsilon_offsets = Copy<std::uint32_t>(buffers[5]);
  program->epsilon_targets = Copy<std::uint32_t>(buffers[6]);
  program->call_offsets = Copy<std::uint32_t>(buffers[7]);
  program->call_targets = Copy<std::uint32_t>(buffers[8]);
  program->call_returns = Copy<std::uint32_t>(buffers[9]);
  program->choice_offsets = Copy<std::uint32_t>(buffers[10]);
  program->choice_targets = Copy<std::uint32_t>(buffers[11]);
  const auto kinds = Copy<std::uint8_t>(buffers[12]);
  const auto specs = Copy<std::uint32_t>(buffers[13]);
  const auto fields = Copy<std::int32_t>(buffers[14]);
  program->choice_ops.reserve(choice_edge_count);
  for (std::size_t edge = 0; edge < choice_edge_count; ++edge) {
    if (kinds[edge] > 4) {
      PyErr_SetString(PyExc_ValueError, "unknown packed choice operation");
      return nullptr;
    }
    program->choice_ops.push_back(
        ChoiceOp{kinds[edge], specs[edge], fields[edge]});
  }
  program->accepts = Copy<std::uint8_t>(buffers[15]);
  program->complete_pc = complete_pc;
  program->max_closure_threads = max_closure_threads;
  if (closed_sources_object != Py_None) {
    Buffer closed;
    if (!AcquireBuffer(closed_sources_object, 1, "closed root sources", &closed)) return nullptr;
    if (Size<std::uint8_t>(closed) != state_count) {
      PyErr_SetString(PyExc_ValueError, "closed root sources must align with RTN states");
      return nullptr;
    }
    program->closed_root_sources = Copy<std::uint8_t>(closed);
  }
  program->AccountStorage();

  auto validate_targets = [&](const std::vector<std::uint32_t>& values,
                              const char* name) -> bool {
    if (std::any_of(values.begin(), values.end(), [&](std::uint32_t value) {
          return value >= state_count;
        })) {
      PyErr_Format(PyExc_ValueError, "%s references a PC outside the RTN", name);
      return false;
    }
    return true;
  };
  if (!validate_targets(program->byte_targets, "byte edge") ||
      !validate_targets(program->epsilon_targets, "epsilon edge") ||
      !validate_targets(program->call_targets, "call edge") ||
      !validate_targets(program->call_returns, "call return") ||
      !validate_targets(program->choice_targets, "choice edge")) {
    return nullptr;
  }
  auto compiler = std::make_unique<CompilerPool>(program, shard_count);
  return PyCapsule_New(compiler.release(), kCapsuleName, DeleteCompiler);
}

// The resolver retains numeric routing coordinates natively. These are not
// five-field Python dataclass intermediates; only authoritative program and
// effect owners cross the language boundary.
struct NativeSelectorPlan {
  PyObject_HEAD
  std::uint32_t tool, target;
  PyObject *program, *choice, *semantic;
};
PyTypeObject kNativeSelectorPlanType = {PyVarObject_HEAD_INIT(nullptr, 0)};
void DeleteNativeSelectorPlan(PyObject* object) {
  auto* self = reinterpret_cast<NativeSelectorPlan*>(object);
  Py_XDECREF(self->program); Py_XDECREF(self->choice); Py_XDECREF(self->semantic);
  Py_TYPE(object)->tp_free(object);
}
PyObject* MakeNativeSelectorPlan(std::uint32_t tool, std::uint32_t target,
                                PyObject* program, PyObject* choice, PyObject* semantic) {
  auto* self = PyObject_New(NativeSelectorPlan, &kNativeSelectorPlanType);
  if (!self) return nullptr;
  self->tool = tool; self->target = target;
  self->program = Py_NewRef(program); self->choice = Py_NewRef(choice); self->semantic = Py_NewRef(semantic);
  return reinterpret_cast<PyObject*>(self);
}
PyObject* NewNativeSelectorPlan(PyTypeObject*, PyObject* args, PyObject* kwargs) {
  unsigned long long tool, target;
  PyObject *program, *choice, *semantic;
  const char* names[] = {"tool_index", "target_core_id", "local_program", "choice_effect", "semantic_alternatives", nullptr};
  if (!PyArg_ParseTupleAndKeywords(args, kwargs, "KKOOO", const_cast<char**>(names),
                                   &tool, &target, &program, &choice, &semantic)) return nullptr;
  if (tool > UINT32_MAX || target > UINT32_MAX) {
    PyErr_SetString(PyExc_ValueError, "selector coordinate exceeds uint32"); return nullptr;
  }
  return MakeNativeSelectorPlan(tool, target, program, choice, semantic);
}
PyObject* NativeSelectorField(PyObject* object, void* field) {
  auto* self = reinterpret_cast<NativeSelectorPlan*>(object);
  switch (reinterpret_cast<std::uintptr_t>(field)) {
    case 0: return PyLong_FromUnsignedLong(self->tool);
    case 1: return PyLong_FromUnsignedLong(self->target);
    case 2: return Py_NewRef(self->program);
    case 3: return Py_NewRef(self->choice);
    default: return Py_NewRef(self->semantic);
  }
}
PyGetSetDef kSelectorFields[] = {
  {const_cast<char*>("tool_index"), NativeSelectorField, nullptr, nullptr, reinterpret_cast<void*>(0)},
  {const_cast<char*>("target_core_id"), NativeSelectorField, nullptr, nullptr, reinterpret_cast<void*>(1)},
  {const_cast<char*>("local_program"), NativeSelectorField, nullptr, nullptr, reinterpret_cast<void*>(2)},
  {const_cast<char*>("choice_effect"), NativeSelectorField, nullptr, nullptr, reinterpret_cast<void*>(3)},
  {const_cast<char*>("semantic_alternatives"), NativeSelectorField, nullptr, nullptr, reinterpret_cast<void*>(4)},
  {nullptr, nullptr, nullptr, nullptr, nullptr}
};
PyObject* ReduceNativeSelectorPlan(PyObject* object, PyObject*) {
  const auto* self = reinterpret_cast<NativeSelectorPlan*>(object);
  return Py_BuildValue("O(IIOOO)", Py_TYPE(object), self->tool, self->target,
                       self->program, self->choice, self->semantic);
}
PyMethodDef kSelectorMethods[] = {
  {"__reduce__", ReduceNativeSelectorPlan, METH_NOARGS, "Serialize authoritative selector fields."},
  {nullptr, nullptr, 0, nullptr}
};

bool IsCompilerRecordType(PyObject* value) {
  if (value == reinterpret_cast<PyObject*>(&kNativeSelectorPlanType)) return true;
  if (!PyType_Check(value)) return false;
  auto* type = reinterpret_cast<PyTypeObject*>(value);
  // Generic allocation is for our fixed-layout Python record classes, never
  // builtin/variable-sized types with their own initialization protocol.
  if (type == &PyBaseObject_Type) return false;
  // typing.Generic is a pure-Python fixed-layout base of the descriptor
  // dataclasses. Accept that hierarchy, but never a builtin layout or a
  // custom native allocation protocol hidden behind a heap subclass.
  for (; type != &PyBaseObject_Type; type = type->tp_base) {
    if (!type || !(type->tp_flags & Py_TPFLAGS_HEAPTYPE) || type->tp_itemsize ||
        type->tp_new != PyBaseObject_Type.tp_new) return false;
  }
  return true;
}

struct ColdPyOwner {
  PyObject* value;
  explicit ColdPyOwner(PyObject* value) : value(value) {}
  ~ColdPyOwner() { Py_XDECREF(value); }
  ColdPyOwner(const ColdPyOwner&) = delete;
  ColdPyOwner& operator=(const ColdPyOwner&) = delete;
};

// Batch-local attribute names. Repeated publication must not allocate/intern
// the same Unicode name per field per row. No process-global Python owners.
template <std::size_t N>
struct PublicationNames {
  std::array<PyObject*, N> keys{};
  explicit PublicationNames(const std::array<const char*, N>& names) {
    for (std::size_t i = 0; i < N; ++i) {
      keys[i] = PyUnicode_InternFromString(names[i]);
      if (!keys[i]) return;
    }
  }
  ~PublicationNames() { for (auto* key : keys) Py_XDECREF(key); }
  PublicationNames(const PublicationNames&) = delete;
  PublicationNames& operator=(const PublicationNames&) = delete;
  bool valid() const { return keys[N-1] != nullptr; }
  PyObject* operator[](std::size_t i) const { return keys[i]; }
};

struct PublishedObject {
  PyObject* value = nullptr;
  explicit PublishedObject(PyObject* type) : value(PyType_GenericAlloc(reinterpret_cast<PyTypeObject*>(type), 0)) {}
  ~PublishedObject() { Py_XDECREF(value); }
  void Set(PyObject* name, PyObject* field) {
    if (!value || !field) { Py_XDECREF(field); Py_CLEAR(value); return; }
    const bool ok = name && PyObject_GenericSetAttr(value, name, field) == 0;
    Py_DECREF(field);
    if (!ok) Py_CLEAR(value);
  }
  void Set(const char* name, PyObject* field) {
    if (!value || !field) { Py_XDECREF(field); Py_CLEAR(value); return; }
    auto* key = PyUnicode_InternFromString(name);
    Set(key, field);
    Py_XDECREF(key);
  }
  PyObject* Take() { auto* result = value; value = nullptr; return result; }
};
PyObject* PublishChoiceOps(const std::vector<ChoiceOp>& ops, PyObject* type) {
  static const char* kinds[] = {"close", "push", "select_first", "select_next", "semantic"};
  auto* result = PyTuple_New(ops.size());
  if (!result) return nullptr;
  for (std::size_t i = 0; i < ops.size(); ++i) {
    PublishedObject op(type);
    op.Set("kind", PyUnicode_InternFromString(kinds[ops[i].kind]));
    op.Set("spec_id", PyLong_FromUnsignedLong(ops[i].spec));
    op.Set("field_index", PyLong_FromLong(ops[i].field));
    auto* value = op.Take();
    if (!value) { Py_DECREF(result); return nullptr; }
    PyTuple_SET_ITEM(result, i, value);
  }
  return result;
}
PyObject* PublishSplitPrograms(const std::vector<ChoiceOp>& common, PyObject* ordered,
                               PyObject* choice_type, PyObject* semantic_type) {
  const auto choice_count = std::count_if(common.begin(), common.end(), [](const auto& op) { return op.kind != 4; });
  auto* choices = PyTuple_New(choice_count);
  auto* semantics = PyTuple_New(common.size() - choice_count);
  if (!choices || !semantics) { Py_XDECREF(choices); Py_XDECREF(semantics); return nullptr; }
  Py_ssize_t ci = 0, si = 0;
  for (std::size_t k = 0; k < common.size(); ++k) {
    auto* op = Py_NewRef(PyTuple_GET_ITEM(ordered, k));
    if (common[k].kind == 4) PyTuple_SET_ITEM(semantics, si++, op);
    else PyTuple_SET_ITEM(choices, ci++, op);
  }
  PublishedObject choice(choice_type), semantic(semantic_type);
  choice.Set("ops", choices); semantic.Set("ops", semantics);
  auto* a = choice.Take(); auto* b = semantic.Take();
  if (!a || !b) { Py_XDECREF(a); Py_XDECREF(b); return nullptr; }
  return Py_BuildValue("NN", a, b);
}
PyObject* PublishEffect(const Effect& effect, PyObject* context, std::int32_t source_pc) {
  auto* op_type = PyTuple_GET_ITEM(context, 0);
  auto* continuation_type = PyTuple_GET_ITEM(context, 1);
  auto* residual_type = PyTuple_GET_ITEM(context, 2);
  const auto count = effect.empty_piece ? std::size_t{1} : effect.continuations.size();
  auto* continuations = PyTuple_New(count);
  if (!continuations) return nullptr;
  for (std::size_t i = 0; i < count; ++i) {
    const Thread identity{{static_cast<std::uint32_t>(source_pc), {}, 0, {}, 0, 0}, 0};
    const auto& thread = effect.empty_piece ? identity : effect.continuations[i];
    const auto& t = thread.identity;
    auto* returns = PyTuple_New(t.return_pcs.size());
    if (!returns) { Py_DECREF(continuations); return nullptr; }
    for (std::size_t j = 0; j < t.return_pcs.size(); ++j) {
      auto* pc = PyLong_FromUnsignedLong(t.return_pcs[j]);
      if (!pc) { Py_DECREF(returns); Py_DECREF(continuations); return nullptr; }
      PyTuple_SET_ITEM(returns, j, pc);
    }
    PublishedObject c(continuation_type);
    c.Set("target_pc", PyLong_FromLong(effect.empty_piece ? source_pc : static_cast<std::int32_t>(t.pc)));
    c.Set("local_return_pcs", returns);
    c.Set("net_container_delta", PyLong_FromLong(t.net_delta));
    c.Set("minimum_prefix_container_delta", PyLong_FromLong(thread.minimum_delta));
    c.Set("choice_ops", PublishChoiceOps(t.choice_ops, op_type));
    c.Set("semantic_total_pushes", PyLong_FromUnsignedLong(t.total_pushes));
    c.Set("semantic_peak_excursion", PyLong_FromUnsignedLong(t.peak_excursion));
    auto* value = c.Take();
    if (!value) { Py_DECREF(continuations); return nullptr; }
    PyTuple_SET_ITEM(continuations, i, value);
  }
  auto* residuals = PyTuple_New(effect.residuals.size());
  if (!residuals) { Py_DECREF(continuations); return nullptr; }
  for (std::size_t i = 0; i < effect.residuals.size(); ++i) {
    const auto& residual = effect.residuals[i]; const auto& r = residual.identity;
    PublishedObject c(residual_type);
    c.Set("bytes_consumed", PyLong_FromUnsignedLong(r.bytes_consumed));
    c.Set("net_container_delta", PyLong_FromLong(r.net_delta));
    c.Set("minimum_prefix_container_delta", PyLong_FromLong(residual.minimum_delta));
    c.Set("choice_ops", PublishChoiceOps(r.choice_ops, op_type));
    c.Set("semantic_total_pushes", PyLong_FromUnsignedLong(r.total_pushes));
    c.Set("semantic_peak_excursion", PyLong_FromUnsignedLong(r.peak_excursion));
    auto* value = c.Take();
    if (!value) { Py_DECREF(continuations); Py_DECREF(residuals); return nullptr; }
    PyTuple_SET_ITEM(residuals, i, value);
  }
  PublishedObject key(PyTuple_GET_ITEM(context, 3));
  key.Set("program_fingerprint", Py_NewRef(PyTuple_GET_ITEM(context, 5)));
  key.Set("source_pc", PyLong_FromLong(source_pc));
  key.Set("token_bytes", PyBytes_FromStringAndSize(effect.representative_piece.data(), effect.representative_piece.size()));
  PublishedObject output(PyTuple_GET_ITEM(context, 4));
  output.Set("key", key.Take());
  output.Set("continuations", continuations);
  output.Set("residuals", residuals);
  return output.Take();
}

PyObject* CompileSpans(PyObject*, PyObject* args) {
  PyObject* capsule;
  int source_pc;
  PyObject* vocabulary_object;
  int packed = 0;
  PyObject* publication;
  if (!PyArg_ParseTuple(args, "OiOpO", &capsule, &source_pc,
                        &vocabulary_object, &packed, &publication)) {
    return nullptr;
  }
  if (!PyTuple_Check(publication) ||
      (PyTuple_GET_SIZE(publication) != 6 && PyTuple_GET_SIZE(publication) != 7) ||
      !PyUnicode_Check(PyTuple_GET_ITEM(publication, 5))) {
    PyErr_SetString(PyExc_TypeError, "invalid effect publication context"); return nullptr;
  }
  for (Py_ssize_t i = 0; i < 5; ++i) if (!IsCompilerRecordType(PyTuple_GET_ITEM(publication, i))) {
    PyErr_SetString(PyExc_TypeError, "effect publication requires fixed-layout record types"); return nullptr;
  }
  auto* compiler_pool = static_cast<CompilerPool*>(
      PyCapsule_GetPointer(capsule, kCapsuleName));
  if (compiler_pool == nullptr) {
    return nullptr;
  }
  // Relocate only transaction-owned final effects, never the interned compiler
  // states. The component's injective map preserves effect/span IDs; only the
  // final continuation ordering changes to portable-PC lexical order.
  std::unordered_map<std::uint32_t, std::uint32_t> relocation;
  const bool relocate = publication != Py_None && PyTuple_GET_SIZE(publication) == 7;
  std::int32_t published_source = source_pc;
  if (relocate) {
    ColdPyOwner pcs(PySequence_Fast(PyTuple_GET_ITEM(publication, 6), "component PCs must be a sequence"));
    if (!pcs.value) return nullptr;
    const auto count = PySequence_Fast_GET_SIZE(pcs.value);
    if (count <= 0 || count > INT32_MAX) {
      PyErr_SetString(PyExc_ValueError, "invalid component PC count"); return nullptr;
    }
    try {
      relocation.reserve(count);
      for (Py_ssize_t i = 0; i < count; ++i) {
        auto* item = PySequence_Fast_GET_ITEM(pcs.value, i);
        if (!PyLong_Check(item) || PyBool_Check(item)) {
          PyErr_SetString(PyExc_TypeError, "component PCs must be integers"); return nullptr;
        }
        const auto pc = PyLong_AsUnsignedLong(item);
        if (PyErr_Occurred()) return nullptr;
        if (pc >= compiler_pool->program->state_count ||
            !relocation.emplace(static_cast<std::uint32_t>(pc), static_cast<std::uint32_t>(i)).second) {
          PyErr_SetString(PyExc_ValueError, "component PCs must be unique RTN coordinates"); return nullptr;
        }
      }
    } catch (const std::bad_alloc&) { return PyErr_NoMemory(); }
    const auto source = relocation.find(static_cast<std::uint32_t>(source_pc));
    if (source == relocation.end()) {
      PyErr_SetString(PyExc_ValueError, "component omits source PC"); return nullptr;
    }
    published_source = static_cast<std::int32_t>(source->second);
  }
  PyObject* vocabulary = PySequence_Fast(
      vocabulary_object, "packed vocabulary must be a sequence");
  if (vocabulary == nullptr) {
    return nullptr;
  }
  if (PySequence_Fast_GET_SIZE(vocabulary) != 5) {
    Py_DECREF(vocabulary);
    PyErr_SetString(PyExc_ValueError, "packed vocabulary requires five tables");
    return nullptr;
  }
  auto binding = compiler_pool->vocabulary_binding;
  const bool bound = binding && binding->Matches(vocabulary);
  if (!bound) {
    try { binding = std::make_shared<BoundLocalVocabulary>(); }
    catch (const std::bad_alloc&) { Py_DECREF(vocabulary); return PyErr_NoMemory(); }
  }
  auto& buffers = binding->buffers;
  const std::array<Py_ssize_t, 5> widths = {4, 1, 4, 8, 4};
  const std::array<const char*, 5> names = {
      "piece offsets", "piece bytes", "LCP lengths", "prefix offsets",
      "prefix ends"};
  bool immutable = true;
  for (std::size_t index = 0; !bound && index < buffers.size(); ++index) {
    if (!AcquireBuffer(PySequence_Fast_GET_ITEM(vocabulary, index),
                       widths[index], names[index], &buffers[index])) {
      Py_DECREF(vocabulary);
      return nullptr;
    }
    auto* source = PySequence_Fast_GET_ITEM(vocabulary, index);
    immutable = immutable && (PyBytes_CheckExact(source) ||
        (PyMemoryView_Check(source) && PyMemoryView_GET_BUFFER(source)->readonly &&
         PyMemoryView_GET_BASE(source) && PyBytes_CheckExact(PyMemoryView_GET_BASE(source))));
  }
  if (!bound && immutable) binding->owners = PySequence_Tuple(vocabulary);
  Py_DECREF(vocabulary);
  if (!bound && immutable && !binding->owners) return nullptr;
  const auto piece_offset_count = Size<std::uint32_t>(buffers[0]);
  const auto entry_count = Size<std::uint32_t>(buffers[2]);
  const auto piece_byte_count = Size<std::uint8_t>(buffers[1]);
  const auto prefix_offset_count = Size<std::uint64_t>(buffers[3]);
  const auto prefix_end_count = Size<std::uint32_t>(buffers[4]);
  if (!bound && (entry_count > std::numeric_limits<std::uint32_t>::max() ||
      piece_byte_count > std::numeric_limits<std::uint32_t>::max() ||
      piece_offset_count != entry_count + 1 ||
      prefix_offset_count != entry_count + 1 ||
      !OrderedOffsets(Data<std::uint32_t>(buffers[0]), piece_offset_count,
                      static_cast<std::uint32_t>(piece_byte_count)) ||
      Data<std::uint64_t>(buffers[3])[0] != 0 ||
      Data<std::uint64_t>(buffers[3])[entry_count] != prefix_end_count)) {
    PyErr_SetString(PyExc_ValueError,
                    "packed vocabulary shapes are inconsistent");
    return nullptr;
  }
  for (std::size_t index = 1; !bound && index < prefix_offset_count; ++index) {
    if (Data<std::uint64_t>(buffers[3])[index] <
        Data<std::uint64_t>(buffers[3])[index - 1]) {
      PyErr_SetString(PyExc_ValueError, "prefix offsets are not ordered");
      return nullptr;
    }
  }
  if (!bound && immutable) compiler_pool->vocabulary_binding = binding;

  CompileResult result;
  std::string failure;
  auto& compiler = compiler_pool->ForSource(source_pc);
  Py_BEGIN_ALLOW_THREADS
  try {
    std::lock_guard<std::mutex> lock(compiler.mutex);
    result = compiler.CompileSpans(
        source_pc, Data<std::uint32_t>(buffers[0]), entry_count,
        Data<std::uint8_t>(buffers[1]), Data<std::uint32_t>(buffers[2]),
        Data<std::uint64_t>(buffers[3]), Data<std::uint32_t>(buffers[4]));
    if (relocate) {
      const auto mapped = [&](std::uint32_t pc) {
        const auto found = relocation.find(pc);
        if (found == relocation.end())
          throw std::runtime_error("relocatable effect references an external PC");
        return found->second;
      };
      for (auto& effect : result.effects) {
        for (auto& thread : effect.continuations) {
          auto& t = thread.identity;
          if (!t.choice_ops.empty())
            throw std::runtime_error("relocatable effect contains choice operations");
          t.pc = mapped(t.pc);
          for (auto& pc : t.return_pcs) pc = mapped(pc);
        }
        for (const auto& residual : effect.residuals)
          if (!residual.identity.choice_ops.empty())
            throw std::runtime_error("relocatable effect contains choice residuals");
        std::sort(effect.continuations.begin(), effect.continuations.end(),
            [](const Thread& a, const Thread& b) {
              const auto& x = a.identity; const auto& y = b.identity;
              return std::tie(x.pc, x.return_pcs, x.net_delta, a.minimum_delta,
                              x.choice_ops, x.total_pushes, x.peak_excursion) <
                     std::tie(y.pc, y.return_pcs, y.net_delta, b.minimum_delta,
                              y.choice_ops, y.total_pushes, y.peak_excursion);
            });
      }
    }
  } catch (const std::exception& error) {
    failure = error.what();
  }
  Py_END_ALLOW_THREADS
  if (!failure.empty()) {
    PyErr_SetString(PyExc_RuntimeError, failure.c_str());
    return nullptr;
  }

  static_assert(sizeof(Span) == 3 * sizeof(std::uint32_t), "packed span layout");
  if (result.spans.size() > static_cast<std::size_t>(PY_SSIZE_T_MAX) / sizeof(Span))
    return PyErr_NoMemory();
  PyObject* spans = packed
      ? PyBytes_FromStringAndSize(reinterpret_cast<const char*>(result.spans.data()),
          static_cast<Py_ssize_t>(result.spans.size() * sizeof(Span)))
      : PyTuple_New(static_cast<Py_ssize_t>(result.spans.size()));
  PyObject* effects =
      PyTuple_New(static_cast<Py_ssize_t>(result.effects.size()));
  if (spans == nullptr || effects == nullptr) {
    Py_XDECREF(spans);
    Py_XDECREF(effects);
    return nullptr;
  }
  for (std::size_t index = 0; !packed && index < result.spans.size(); ++index) {
    const auto& span = result.spans[index];
    PyObject* value = Py_BuildValue("III", span.start, span.end, span.effect);
    if (value == nullptr) {
      Py_DECREF(spans);
      Py_DECREF(effects);
      return nullptr;
    }
    PyTuple_SET_ITEM(spans, static_cast<Py_ssize_t>(index), value);
  }
  for (std::size_t index = 0; index < result.effects.size(); ++index) {
    const auto& effect = result.effects[index];
    auto* value = PublishEffect(effect, publication, published_source);
    if (!value) { Py_DECREF(spans); Py_DECREF(effects); return nullptr; }
    PyTuple_SET_ITEM(effects, index, value);
  }
  PyObject* output = PyTuple_Pack(2, spans, effects);
  Py_DECREF(spans);
  Py_DECREF(effects);
  return output;
}

PyObject* ResidentBytes(PyObject*, PyObject* args) {
  PyObject* capsule;
  if (!PyArg_ParseTuple(args, "O", &capsule)) {
    return nullptr;
  }
  auto* compiler = static_cast<CompilerPool*>(
      PyCapsule_GetPointer(capsule, kCapsuleName));
  if (compiler == nullptr) {
    return nullptr;
  }
  return PyLong_FromUnsignedLongLong(compiler->ResidentBytes());
}

PyObject* CompilerCapsuleBytes(PyObject*, PyObject* capsule) {
  if (!PyCapsule_IsValid(capsule, kCapsuleName)) Py_RETURN_NONE;
  auto* compiler = static_cast<CompilerPool*>(PyCapsule_GetPointer(capsule, kCapsuleName));
  return PyLong_FromUnsignedLongLong(compiler->ResidentBytes());
}

PyObject* ShardCount(PyObject*, PyObject* args) {
  PyObject* capsule;
  if (!PyArg_ParseTuple(args, "O", &capsule)) {
    return nullptr;
  }
  auto* compiler = static_cast<CompilerPool*>(
      PyCapsule_GetPointer(capsule, kCapsuleName));
  if (compiler == nullptr) {
    return nullptr;
  }
  return PyLong_FromSize_t(compiler->shards.size());
}

struct TransformationHash {
  std::size_t operator()(const std::vector<std::uint32_t>& values) const {
    std::size_t result = 1469598103934665603ULL;
    for (auto value : values) result = (result ^ value) * 1099511628211ULL;
    return result;
  }
};

PyObject* CompileFiniteTransformations(PyObject*, PyObject* args) {
  PyObject *state_object, *table_object, *offset_object, *byte_object, *lcp_object, *limit_object;
  if (!PyArg_ParseTuple(args, "OOOOOO", &state_object, &table_object, &offset_object,
                        &byte_object, &lcp_object, &limit_object)) return nullptr;
  if (!PyLong_Check(state_object) || PyBool_Check(state_object) ||
      !PyLong_Check(limit_object) || PyBool_Check(limit_object)) {
    PyErr_SetString(PyExc_TypeError, "finite state count and limit must be integers"); return nullptr;
  }
  const auto state_value = PyLong_AsUnsignedLongLong(state_object);
  if (PyErr_Occurred()) return nullptr;
  const auto limit = PyLong_AsUnsignedLongLong(limit_object);
  if (PyErr_Occurred()) return nullptr;
  if (state_value > UINT32_MAX - 2) {
    PyErr_SetString(PyExc_ValueError, "finite state count exceeds uint32"); return nullptr;
  }
  const auto states = static_cast<std::uint32_t>(state_value);
  Buffer table, offsets, bytes, lcps;
  if (!AcquireBuffer(table_object, 4, "table", &table) ||
      !AcquireBuffer(offset_object, 4, "offsets", &offsets) ||
      !AcquireBuffer(byte_object, 1, "bytes", &bytes) ||
      !AcquireBuffer(lcp_object, 4, "lcps", &lcps)) return nullptr;
  if (!table.value.readonly || !offsets.value.readonly ||
      !bytes.value.readonly || !lcps.value.readonly) {
    PyErr_SetString(PyExc_ValueError, "finite transformation inputs must be read-only");
    return nullptr;
  }
  const auto token_count = static_cast<std::size_t>(lcps.value.len / 4);
  const std::uint64_t cells = (static_cast<std::uint64_t>(states) + 2) * 256;
  if (states > UINT32_MAX - 2 || cells > 8388608 ||
      cells != static_cast<std::uint64_t>(table.value.len / 4) ||
      static_cast<std::size_t>(offsets.value.len / 4) != token_count + 1) {
    PyErr_SetString(PyExc_ValueError, "invalid finite transformation dimensions");
    return nullptr;
  }
  std::vector<std::uint32_t> token_ids, result_rows;
  PyThreadState* saved = PyEval_SaveThread();
  try {
    const auto* transitions = Data<std::uint32_t>(table);
    const auto* starts = Data<std::uint32_t>(offsets);
    const auto* lcp = Data<std::uint32_t>(lcps);
    const auto* characters = Data<std::uint8_t>(bytes);
    if (starts[0] != 0 || starts[token_count] != static_cast<std::size_t>(bytes.value.len))
      throw std::invalid_argument("invalid vocabulary offsets");
    for (std::uint64_t i = 0; i < cells; ++i)
      if (transitions[i] > states + 1) throw std::invalid_argument("invalid finite target");
    for (unsigned int b = 0; b < 256; ++b) {
      if (transitions[static_cast<std::size_t>(states) * 256 + b] != states ||
          transitions[(static_cast<std::size_t>(states) + 1) * 256 + b] != states + 1)
        throw std::invalid_argument("finite terminal rows must be absorbing");
    }
    std::vector<std::uint32_t> identity(states);
    for (std::uint32_t i = 0; i < states; ++i) identity[i] = i;
    std::vector<std::vector<std::uint32_t>> values{identity};
    std::unordered_map<std::vector<std::uint32_t>, std::uint32_t, TransformationHash> ids;
    ids.emplace(identity, 0);
    std::vector<bool> active{states != 0};
    std::unordered_map<std::uint64_t, std::uint32_t> kernel;
    std::unordered_map<std::uint32_t, std::uint32_t> public_ids;
    std::vector<std::uint32_t> path{0};
    token_ids.reserve(token_count);
    for (std::size_t t = 0; t < token_count; ++t) {
      const auto begin = starts[t], end = starts[t + 1];
      if (begin > end || end > static_cast<std::size_t>(bytes.value.len) ||
          lcp[t] > end - begin || lcp[t] >= path.size() ||
          (t == 0 && lcp[t] != 0) ||
          (t > 0 && (lcp[t] > starts[t] - starts[t-1] ||
           std::memcmp(characters + begin, characters + starts[t-1], lcp[t]) != 0)))
        throw std::invalid_argument("invalid vocabulary LCP/offsets");
      path.resize(static_cast<std::size_t>(lcp[t]) + 1);
      auto current = path.back();
      for (std::size_t p = static_cast<std::size_t>(begin) + lcp[t]; p < end; ++p) {
        if (!active[current]) { path.insert(path.end(), end - p, current); break; }
        const auto b = characters[p];
        const std::uint64_t key = (static_cast<std::uint64_t>(current) << 8) | b;
        auto found = kernel.find(key);
        std::uint32_t next;
        if (found != kernel.end()) next = found->second;
        else {
          std::vector<std::uint32_t> transformed(states);
          bool has_active = false;
          for (std::uint32_t s = 0; s < states; ++s) {
            transformed[s] = transitions[static_cast<std::size_t>(values[current][s]) * 256 + b];
            has_active = has_active || transformed[s] < states;
          }
          auto known = ids.find(transformed);
          if (known != ids.end()) next = known->second;
          else {
            if (values.size() >= UINT32_MAX) throw std::overflow_error("finite workspace uint32 overflow");
            next = static_cast<std::uint32_t>(values.size());
            ids.emplace(transformed, next);
            values.push_back(std::move(transformed));
            active.push_back(has_active);
          }
          kernel.emplace(key, next);
        }
        current = next;
        path.push_back(current);
      }
      auto known = public_ids.find(current);
      std::uint32_t public_id;
      if (known != public_ids.end()) public_id = known->second;
      else {
        if (public_ids.size() >= UINT32_MAX || (limit != 0 && public_ids.size() >= limit))
          throw std::overflow_error("finite token transformations exceeded configured limit");
        public_id = static_cast<std::uint32_t>(public_ids.size());
        public_ids.emplace(current, public_id);
        result_rows.insert(result_rows.end(), values[current].begin(), values[current].end());
      }
      token_ids.push_back(public_id);
    }
  } catch (const std::bad_alloc&) {
    PyEval_RestoreThread(saved); return PyErr_NoMemory();
  } catch (const std::invalid_argument& error) {
    PyEval_RestoreThread(saved); PyErr_SetString(PyExc_ValueError, error.what()); return nullptr;
  } catch (const std::exception& error) {
    PyEval_RestoreThread(saved); PyErr_SetString(PyExc_RuntimeError, error.what()); return nullptr;
  }
  PyEval_RestoreThread(saved);
  if (token_ids.size() > static_cast<std::size_t>(PY_SSIZE_T_MAX) / 4 ||
      result_rows.size() > static_cast<std::size_t>(PY_SSIZE_T_MAX) / 4) {
    PyErr_SetString(PyExc_OverflowError, "finite output byte length overflow"); return nullptr;
  }
  PyObject* packed_ids = PyBytes_FromStringAndSize(reinterpret_cast<const char*>(token_ids.data()), token_ids.size() * 4);
  if (!packed_ids) return nullptr;
  PyObject* packed_rows = PyBytes_FromStringAndSize(reinterpret_cast<const char*>(result_rows.data()), result_rows.size() * 4);
  if (!packed_rows) { Py_DECREF(packed_ids); return nullptr; }
  PyObject* output = PyTuple_Pack(2, packed_ids, packed_rows);
  Py_DECREF(packed_ids); Py_DECREF(packed_rows);
  return output;
}

// Remap suffix-entry spans without Python rows or separate NumPy gather/change
// arrays. Public effects retain first occurrence in source vocabulary order.
PyObject* RemapPackedEffectSpans(PyObject*, PyObject* args) {
  PyObject *rows_object, *indices_object;
  unsigned long suffix_count, effect_count;
  if (!PyArg_ParseTuple(args, "OOkk", &rows_object, &indices_object,
                        &suffix_count, &effect_count)) return nullptr;
  Buffer rows, indices;
  if (!AcquireBuffer(rows_object, 4, "effect spans", &rows) ||
      !AcquireBuffer(indices_object, sizeof(Py_ssize_t), "suffix indices", &indices)) return nullptr;
  const auto cells = Size<std::uint32_t>(rows), count = Size<Py_ssize_t>(indices);
  if (cells % 3 || suffix_count > UINT32_MAX || effect_count > UINT32_MAX || count > UINT32_MAX) {
    PyErr_SetString(PyExc_ValueError, "invalid suffix span dimensions"); return nullptr;
  }
  std::vector<std::uint32_t> output, order;
  const auto* spans = Data<std::uint32_t>(rows);
  const auto* source = Data<Py_ssize_t>(indices);
  auto* saved = PyEval_SaveThread();
  try {
    std::vector<std::uint32_t> suffix(suffix_count), public_ids(effect_count, UINT32_MAX);
    std::uint32_t covered = 0;
    for (std::size_t i = 0; i < cells; i += 3) {
      if (spans[i] != covered || spans[i + 1] <= covered || spans[i + 1] > suffix_count ||
          spans[i + 2] >= effect_count) throw std::invalid_argument("invalid suffix effect span");
      std::fill(suffix.begin() + covered, suffix.begin() + spans[i + 1], spans[i + 2]);
      covered = spans[i + 1];
    }
    if (covered != suffix_count) throw std::invalid_argument("suffix spans do not cover vocabulary");
    for (std::size_t i = 0; i < count; ++i) {
      if (source[i] < 0 || static_cast<std::size_t>(source[i]) >= suffix.size())
        throw std::invalid_argument("suffix entry index out of range");
      const auto original = suffix[source[i]];
      auto& id = public_ids[original];
      if (id == UINT32_MAX) { id = static_cast<std::uint32_t>(order.size()); order.push_back(original); }
      if (!output.empty() && output.back() == id) output[output.size() - 2] = static_cast<std::uint32_t>(i + 1);
      else {
        output.push_back(static_cast<std::uint32_t>(i));
        output.push_back(static_cast<std::uint32_t>(i + 1));
        output.push_back(id);
      }
    }
  } catch (const std::bad_alloc&) { PyEval_RestoreThread(saved); return PyErr_NoMemory();
  } catch (const std::exception& e) { PyEval_RestoreThread(saved); PyErr_SetString(PyExc_ValueError, e.what()); return nullptr; }
  PyEval_RestoreThread(saved);
  if (output.size() > static_cast<std::size_t>(PY_SSIZE_T_MAX) / 4) return PyErr_NoMemory();
  auto* packed = PyBytes_FromStringAndSize(reinterpret_cast<const char*>(output.data()), output.size() * 4);
  if (!packed) return nullptr;
  auto* ids = PyTuple_New(order.size());
  if (!ids) { Py_DECREF(packed); return nullptr; }
  for (std::size_t i = 0; i < order.size(); ++i) {
    auto* id = PyLong_FromUnsignedLong(order[i]);
    if (!id) { Py_DECREF(packed); Py_DECREF(ids); return nullptr; }
    PyTuple_SET_ITEM(ids, i, id);
  }
  return Py_BuildValue("NN", packed, ids);
}

// Complete the local row using distinct-effect semantics supplied once by the
// adapter. Span counting, default selection and sparse token fill stay native.
PyObject* BuildSparseEffectRow(PyObject*, PyObject* args) {
  PyObject *spans_object, *mapping_object, *flags_object;
  unsigned long token_count;
  if (!PyArg_ParseTuple(args, "OOOk", &spans_object, &mapping_object,
                        &flags_object, &token_count)) return nullptr;
  Buffer spans, mapping, flags;
  if (!AcquireBuffer(spans_object, 4, "spans", &spans) ||
      !AcquireBuffer(mapping_object, 4, "signature mapping", &mapping) ||
      !AcquireBuffer(flags_object, 4, "signature flags", &flags)) return nullptr;
  const auto span_cells = Size<std::uint32_t>(spans);
  const auto effect_count = Size<std::uint32_t>(mapping);
  const auto signature_count = Size<std::uint32_t>(flags);
  if (span_cells % 3 || !signature_count || token_count > UINT32_MAX ||
      signature_count > UINT32_MAX) {
    PyErr_SetString(PyExc_ValueError, "invalid packed effect dimensions");
    return nullptr;
  }
  const auto* rows = Data<std::uint32_t>(spans);
  const auto* ids = Data<std::uint32_t>(mapping);
  const auto* properties = Data<std::uint32_t>(flags);
  std::vector<std::uint32_t> entries, signatures;
  std::uint32_t default_id = UINT32_MAX;
  std::uint64_t context_count = 0;
  std::string failure;
  Py_BEGIN_ALLOW_THREADS
  try {
    std::vector<std::uint64_t> counts(signature_count, 0);
    std::uint32_t covered = 0;
    for (std::size_t i = 0; i < span_cells; i += 3) {
      if (rows[i] != covered || rows[i + 1] <= covered || rows[i + 1] > token_count ||
          rows[i + 2] >= effect_count || ids[rows[i + 2]] >= signature_count)
        throw std::invalid_argument("invalid packed effect span");
      counts[ids[rows[i + 2]]] += rows[i + 1] - covered;
      covered = rows[i + 1];
    }
    if (covered != token_count) throw std::invalid_argument("effect spans do not cover vocabulary");
    for (std::size_t s = 0; s < signature_count; ++s) {
      if (properties[s] & ~3U) throw std::invalid_argument("invalid signature flags");
      if (properties[s] & 2U) context_count += counts[s];
      if ((properties[s] & 1U) && (default_id == UINT32_MAX || counts[s] > counts[default_id]))
        default_id = static_cast<std::uint32_t>(s);
    }
    {
      const auto count = token_count - (default_id == UINT32_MAX ? 0 : counts[default_id]);
      if (count > static_cast<std::size_t>(PY_SSIZE_T_MAX) / 4) throw std::bad_alloc();
      entries.resize(count);
      signatures.resize(count);
      std::size_t cursor = 0;
      for (std::size_t i = 0; i < span_cells; i += 3) {
        const auto signature = ids[rows[i + 2]];
        if (signature == default_id) continue;
        for (auto entry = rows[i]; entry < rows[i + 1]; ++entry) {
          entries[cursor] = entry;
          signatures[cursor++] = signature;
        }
      }
    }
  } catch (const std::exception& error) { failure = error.what(); }
  Py_END_ALLOW_THREADS
  if (!failure.empty()) { PyErr_SetString(PyExc_ValueError, failure.c_str()); return nullptr; }
  PyObject* entry_bytes = PyBytes_FromStringAndSize(reinterpret_cast<const char*>(entries.data()), entries.size() * 4);
  PyObject* signature_bytes = PyBytes_FromStringAndSize(reinterpret_cast<const char*>(signatures.data()), signatures.size() * 4);
  if (!entry_bytes || !signature_bytes) { Py_XDECREF(entry_bytes); Py_XDECREF(signature_bytes); return nullptr; }
  return Py_BuildValue("INNK", default_id, entry_bytes, signature_bytes,
                       static_cast<unsigned long long>(context_count));
}

// The symbolic compiler shares the local-effect operation ordering above. Its
// transaction contains no Python objects/callbacks: adapters publish immutable
// inputs once, and only final canonical atoms/stack programs cross the boundary.





struct SymbolicPush {
  std::uint32_t source = 0;
  std::vector<std::uint32_t> returns;
  auto Key() const { return std::tie(source, returns); }
  bool operator<(const SymbolicPush& other) const { return Key() < other.Key(); }
  bool operator==(const SymbolicPush& other) const { return Key() == other.Key(); }
};
struct SymbolicContinuation {
  std::int32_t pc = 0, delta = 0, minimum = 0;
  std::vector<std::uint32_t> returns;
  std::vector<ChoiceOp> ops;
};
struct SymbolicInput {
  bool atoms = false, empty = false, residual = false;
  std::vector<SymbolicAtom> core;
  std::vector<SymbolicContinuation> continuations;
};
constexpr const char* kSymbolicInputName = "dconstrain._core.ColdSymbolicInput";
constexpr const char* kSymbolicRelocationName = "dconstrain._core.ColdSymbolicRelocation";

void DeleteSymbolicInput(PyObject* capsule) {
  delete static_cast<SymbolicInput*>(PyCapsule_GetPointer(capsule, kSymbolicInputName));
}
struct SymbolicAttribute {
  PyObject* value;
  SymbolicAttribute(PyObject* object, const char* name, PyObject* key = nullptr)
      : value(key ? PyObject_GetAttr(object, key) : PyObject_GetAttrString(object, name)) {
    if (!value) throw std::invalid_argument("missing symbolic record field");
  }
  ~SymbolicAttribute() { Py_DECREF(value); }
  SymbolicAttribute(const SymbolicAttribute&) = delete;
  SymbolicAttribute& operator=(const SymbolicAttribute&) = delete;
};
std::int64_t SymbolicInteger(PyObject* value, std::int64_t minimum, std::int64_t maximum) {
  if (!PyLong_CheckExact(value)) throw std::invalid_argument("symbolic field must be an integer");
  auto n = PyLong_AsLongLong(value);
  if (PyErr_Occurred()) throw std::invalid_argument("symbolic integer overflow");
  if (n < minimum || n > maximum) throw std::invalid_argument("symbolic integer outside bounds");
  return n;
}
std::int64_t SymbolicAttributeInteger(PyObject* object, const char* name,
                                      std::int64_t minimum, std::int64_t maximum) {
  SymbolicAttribute field(object, name);
  return SymbolicInteger(field.value, minimum, maximum);
}
std::int32_t SymbolicIntAttribute(PyObject* object, const char* name) {
  return static_cast<std::int32_t>(SymbolicAttributeInteger(object, name, INT32_MIN, INT32_MAX));
}
Py_ssize_t SymbolicTupleSize(PyObject* value) {
  if (!PyTuple_CheckExact(value)) throw std::invalid_argument("symbolic rows must be immutable tuples");
  auto n = PyTuple_GET_SIZE(value);
  if (static_cast<std::uint64_t>(n) > UINT32_MAX) throw std::invalid_argument("symbolic row count overflow");
  return n;
}
void DeleteSymbolicRelocation(PyObject* capsule) {
  delete static_cast<std::vector<std::int32_t>*>(PyCapsule_GetPointer(capsule, kSymbolicRelocationName));
}
PyObject* CreateSymbolicRelocation(PyObject*, PyObject* rows) {
  try {
    auto pcs = std::make_unique<std::vector<std::int32_t>>();
    const auto n = SymbolicTupleSize(rows);
    pcs->reserve(n);
    for (Py_ssize_t i = 0; i < n; ++i)
      pcs->push_back(static_cast<std::int32_t>(SymbolicInteger(PyTuple_GET_ITEM(rows, i), 0, INT32_MAX)));
    auto* result = PyCapsule_New(pcs.get(), kSymbolicRelocationName, DeleteSymbolicRelocation);
    if (result) pcs.release();
    return result;
  } catch (const std::bad_alloc&) { return PyErr_NoMemory();
  } catch (const std::exception& e) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); return nullptr; }
}
std::vector<ChoiceOp> SymbolicRecordOps(PyObject* object, const char* name) {
  SymbolicAttribute field(object, name);
  const auto n = SymbolicTupleSize(field.value);
  std::vector<ChoiceOp> result;
  result.reserve(n);
  static const char* kinds[] = {"close", "push", "select_first", "select_next", "semantic"};
  for (Py_ssize_t i = 0; i < n; ++i) {
    auto* op = PyTuple_GET_ITEM(field.value, i);
    SymbolicAttribute kind(op, "kind"), spec(op, "spec_id"), index(op, "field_index");
    if (!PyUnicode_CheckExact(kind.value)) throw std::invalid_argument("invalid symbolic operation kind");
    std::uint8_t id = 0;
    for (; id < 5; ++id) if (PyUnicode_CompareWithASCIIString(kind.value, kinds[id]) == 0) break;
    if (id == 5) throw std::invalid_argument("invalid symbolic operation kind");
    result.push_back({id, static_cast<std::uint32_t>(SymbolicInteger(spec.value, 0, UINT32_MAX)),
                     static_cast<std::int32_t>(SymbolicInteger(index.value, INT32_MIN, INT32_MAX))});
  }
  return result;
}
// Convert the final immutable compiler records once, directly to owned native
// inputs. No Python integer array, tobytes, or second binary parser is involved.
// Object reads require the GIL; the later compile transaction still releases it.
PyObject* CreateSymbolicRecordInput(PyObject*, PyObject* args) {
  PyObject* rows;
  PyObject* relocation_object = Py_None;
  int atoms, empty = 0, residual = 0;
  if (!PyArg_ParseTuple(args, "Op|ppO", &rows, &atoms, &empty, &residual, &relocation_object)) return nullptr;
  const std::vector<std::int32_t>* relocation = nullptr;
  if (relocation_object != Py_None) {
    relocation = static_cast<std::vector<std::int32_t>*>(PyCapsule_GetPointer(relocation_object, kSymbolicRelocationName));
    if (!relocation) return nullptr;
    if (atoms) { PyErr_SetString(PyExc_ValueError, "only portable effects may be relocated"); return nullptr; }
  }
  std::unique_ptr<SymbolicInput> input;
  try {
    const auto n = SymbolicTupleSize(rows);
    input = std::make_unique<SymbolicInput>();
    input->atoms = atoms; input->empty = empty; input->residual = residual;
    if (atoms) {
      input->core.reserve(n);
      for (Py_ssize_t i = 0; i < n; ++i) {
        auto* row = PyTuple_GET_ITEM(rows, i);
        SymbolicAtom atom{SymbolicIntAttribute(row, "pc"), SymbolicIntAttribute(row, "container_depth"),
                          SymbolicRecordOps(row, "pending_choice_ops")};
        if (atom.depth < 0) throw std::invalid_argument("negative symbolic depth");
        input->core.push_back(std::move(atom));
      }
      if (!std::is_sorted(input->core.begin(), input->core.end()) ||
          std::adjacent_find(input->core.begin(), input->core.end(),
            [](const auto& a, const auto& b) { return !(a < b) && !(b < a); }) != input->core.end())
        throw std::invalid_argument("symbolic atoms must be canonical");
    } else {
      input->continuations.reserve(n);
      for (Py_ssize_t i = 0; i < n; ++i) {
        auto* row = PyTuple_GET_ITEM(rows, i);
        SymbolicContinuation c;
        c.pc = SymbolicIntAttribute(row, "target_pc");
        c.delta = SymbolicIntAttribute(row, "net_container_delta");
        c.minimum = SymbolicIntAttribute(row, "minimum_prefix_container_delta");
        if (c.minimum > 0 || c.minimum > c.delta) throw std::invalid_argument("invalid effect depth summary");
        SymbolicAttribute returns(row, "local_return_pcs");
        const auto nr = SymbolicTupleSize(returns.value);
        c.returns.reserve(nr);
        for (Py_ssize_t j = 0; j < nr; ++j)
          c.returns.push_back(static_cast<std::uint32_t>(SymbolicInteger(PyTuple_GET_ITEM(returns.value, j), 0, UINT32_MAX)));
        c.ops = SymbolicRecordOps(row, "choice_ops");
        if (relocation) {
          if (!c.ops.empty()) throw std::invalid_argument("portable component contains a choice effect");
          auto map_pc = [&](std::int64_t pc) {
            if (pc < 0 || static_cast<std::size_t>(pc) >= relocation->size())
              throw std::invalid_argument("portable effect PC outside component");
            return (*relocation)[pc];
          };
          c.pc = map_pc(c.pc);
          for (auto& pc : c.returns) pc = static_cast<std::uint32_t>(map_pc(pc));
        }
        input->continuations.push_back(std::move(c));
      }
    }
  } catch (const std::bad_alloc&) { return PyErr_NoMemory();
  } catch (const std::exception& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
  auto* result = PyCapsule_New(input.get(), kSymbolicInputName, DeleteSymbolicInput);
  if (result) input.release();
  return result;
}
template <typename T>
PyObject* SymbolicBytes(const std::vector<T>& rows) {
  static_assert(std::is_integral<T>::value, "native columns must have integral elements");
  if (rows.size() > static_cast<std::size_t>(PY_SSIZE_T_MAX) / sizeof(T)) {
    PyErr_SetString(PyExc_OverflowError, "symbolic result byte length overflow"); return nullptr;
  }
  return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(rows.data()), rows.size() * sizeof(T));
}

PyObject* PackSymbolicOrdinaryDfa(PyObject*, PyObject* args) {
  PyObject* transitions;
  Py_ssize_t n;
  if (!PyArg_ParseTuple(args, "On", &transitions, &n)) return nullptr;
  if (!PyDict_CheckExact(transitions) && Py_TYPE(transitions) != &PyDictProxy_Type) {
    PyErr_SetString(PyExc_TypeError, "ordinary transitions must be a dict or immutable dict view"); return nullptr;
  }
  if (n < 1 || n > INT32_MAX || n > PY_SSIZE_T_MAX / (256 * 4)) {
    PyErr_SetString(PyExc_ValueError, "ordinary DFA exceeds native table bounds"); return nullptr;
  }
  try {
    std::vector<std::int32_t> table(static_cast<std::size_t>(n) * 256, -1);
    auto write = [&](PyObject* key, PyObject* value) {
      if (SymbolicTupleSize(key) != 2) throw std::invalid_argument("ordinary transition key must be (state, byte)");
      const auto state = SymbolicInteger(PyTuple_GET_ITEM(key, 0), 0, n - 1);
      const auto byte = SymbolicInteger(PyTuple_GET_ITEM(key, 1), 0, 255);
      table[state * 256 + byte] = SymbolicInteger(value, -1, n - 1);
    };
    if (PyDict_CheckExact(transitions)) {
      PyObject *key, *value;
      Py_ssize_t pos = 0;
      while (PyDict_Next(transitions, &pos, &key, &value)) write(key, value);
    } else {
      // ByteDFA exposes a mappingproxy. Borrow its existing keys one at a time;
      // PyMapping_Items would allocate another full list of transition tuples.
      struct Owner { PyObject* value; ~Owner() { Py_XDECREF(value); } };
      Owner iterator{PyObject_GetIter(transitions)};
      if (!iterator.value) return nullptr;
      while (auto* next = PyIter_Next(iterator.value)) {
        Owner key{next}, value{PyObject_GetItem(transitions, next)};
        if (!value.value) return nullptr;
        write(key.value, value.value);
      }
      if (PyErr_Occurred()) return nullptr;
    }
    return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(table.data()), table.size() * 4);
  } catch (const std::bad_alloc&) { return PyErr_NoMemory();
  } catch (const std::exception& e) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); return nullptr; }
}
PyObject* PublishSymbolicLocalProgram(PyObject* context, PyObject* core, PyObject* pushes,
                                      PyObject* ops, PyObject* split) {
  // The context was checked before native compilation. Preserve the existing
  // interner and per-program cache; publish only the compiler's final record.
  ColdPyOwner value(nullptr);
  if (core) {
    ColdPyOwner core_id(PyObject_CallOneArg(PyTuple_GET_ITEM(context, 4), core));
    if (!core_id.value) return nullptr;
    PublishedObject program(PyTuple_GET_ITEM(context, 5));
    program.Set("source_core_id", Py_NewRef(PyTuple_GET_ITEM(context, 0)));
    program.Set("target_core_id", Py_NewRef(core_id.value));
    program.Set("stack_pushes_by_target_atom", Py_NewRef(pushes));
    program.Set("choice_program", Py_NewRef(PyTuple_GET_ITEM(split, 0)));
    program.Set("semantic_program", Py_NewRef(PyTuple_GET_ITEM(split, 1)));
    program.Set("ordered_ops", Py_NewRef(ops));
    program.Set("effect_refs", Py_NewRef(PyTuple_GET_ITEM(context, 1)));
    value.value = program.Take();
    if (!value.value) return nullptr;
  } else value.value = Py_NewRef(Py_None);
  ColdPyOwner record(PyTuple_Pack(2, PyTuple_GET_ITEM(context, 1), value.value));
  if (!record.value || PyDict_SetItem(PyTuple_GET_ITEM(context, 2),
                                     PyTuple_GET_ITEM(context, 3), record.value) < 0) return nullptr;
  return Py_NewRef(value.value);
}

PyObject* CompileSymbolicLocal(PyObject*, PyObject* args) {
  PyObject *core_object, *effects_object, *productive_object;
  PyObject* publication;
  PyObject* source_pcs;
  PyObject* program_context = Py_None;
  int complete;
  if (!PyArg_ParseTuple(args, "OOOiOO|O", &core_object, &effects_object, &productive_object, &complete,
                       &publication, &source_pcs, &program_context)) return nullptr;
  if (program_context != Py_None && (
      !PyTuple_CheckExact(program_context) || PyTuple_GET_SIZE(program_context) != 6 ||
      !PyLong_CheckExact(PyTuple_GET_ITEM(program_context, 0)) ||
      !PyTuple_CheckExact(PyTuple_GET_ITEM(program_context, 1)) ||
      !PyDict_CheckExact(PyTuple_GET_ITEM(program_context, 2)) ||
      !PyCallable_Check(PyTuple_GET_ITEM(program_context, 4)) ||
      !IsCompilerRecordType(PyTuple_GET_ITEM(program_context, 5)) ||
      !PyTuple_CheckExact(publication) || PyTuple_GET_SIZE(publication) != 6)) {
    PyErr_SetString(PyExc_TypeError, "invalid local program publication context"); return nullptr;
  }
  if (!PyTuple_Check(publication) || PyTuple_GET_SIZE(publication) != 6) {
    PyErr_SetString(PyExc_TypeError, "invalid local transition publication types"); return nullptr;
  }
  for (Py_ssize_t i = 0; i < 6; ++i) if (!IsCompilerRecordType(PyTuple_GET_ITEM(publication, i))) {
    PyErr_SetString(PyExc_TypeError, "local transition publication requires fixed-layout records"); return nullptr;
  }
  auto* core = static_cast<SymbolicInput*>(PyCapsule_GetPointer(core_object, kSymbolicInputName));
  if (!core) return nullptr;
  if (!core->atoms) { PyErr_SetString(PyExc_ValueError, "expected symbolic core"); return nullptr; }
  // A tuple owns every borrowed capsule throughout the GIL-free transaction.
  std::vector<std::int32_t> pcs;
  {
    try {
      const auto n = SymbolicTupleSize(source_pcs);
      if (!PyTuple_Check(effects_object) || PyTuple_GET_SIZE(effects_object) != n)
        throw std::invalid_argument("ordered effect columns differ in length");
      pcs.reserve(n);
      for (Py_ssize_t i = 0; i < n; ++i) {
        const auto pc = static_cast<std::int32_t>(SymbolicInteger(PyTuple_GET_ITEM(source_pcs, i), 0, INT32_MAX));
        if (!pcs.empty() && pc <= pcs.back())
          throw std::invalid_argument("ordered effect PCs must be unique and increasing");
        pcs.push_back(pc);
      }
    } catch (const std::bad_alloc&) { return PyErr_NoMemory();
    } catch (const std::exception& e) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); return nullptr; }
  }
  Buffer productive;
  if (!AcquireBuffer(productive_object, 1, "productivity", &productive)) return nullptr;
  if (!productive.value.readonly) { PyErr_SetString(PyExc_ValueError, "productivity must be immutable"); return nullptr; }
  std::vector<const SymbolicInput*> effects;
  try { effects.reserve(core->core.size()); } catch (const std::bad_alloc&) { return PyErr_NoMemory(); }
  std::size_t source_index = 0;
  for (std::size_t i = 0; i < core->core.size(); ++i) {
    if (core->core[i].pc == complete) { effects.push_back(nullptr); continue; }
    {
      // Both columns are canonical at admission; repeated atoms at one PC
      // share this cursor rather than performing a binary search per atom.
      while (source_index < pcs.size() && pcs[source_index] < core->core[i].pc) ++source_index;
      if (source_index == pcs.size() || pcs[source_index] != core->core[i].pc) {
        PyErr_SetString(PyExc_ValueError, "ordered effects omit a source atom"); return nullptr;
      }
    }
    auto* object = PyTuple_GET_ITEM(effects_object, source_index);
    auto* effect = static_cast<SymbolicInput*>(PyCapsule_GetPointer(object, kSymbolicInputName));
    if (!effect) return nullptr;
    if (effect->atoms) { PyErr_SetString(PyExc_ValueError, "expected symbolic effect"); return nullptr; }
    effects.push_back(effect);
  }
  // One contiguous candidate stream replaces a tree node for every target
  // and push. Sorting by the same (atom, push) key preserves the old map/set
  // canonical order and the resulting core/continuation numbering.
  std::vector<std::pair<SymbolicAtom, SymbolicPush>> targets;
  std::vector<std::size_t> target_offsets;
  std::vector<ChoiceOp> common;
  bool rejected = false;
  auto* saved = PyEval_SaveThread();
  try {
    const auto* live = Data<std::uint8_t>(productive);
    const auto count = Size<std::uint8_t>(productive);
    auto is_live = [&](std::int32_t pc) {
      if (pc == complete) return true;
      if (pc < 0 || static_cast<std::size_t>(pc) >= count) throw std::invalid_argument("symbolic PC outside program");
      return live[pc] != 0;
    };
    bool all_empty = true;
    std::size_t candidate_capacity = 0;
    for (std::size_t i = 0; i < core->core.size(); ++i) {
      const auto* effect = effects[i];
      if (!effect) continue;
      is_live(core->core[i].pc);
      if (effect->residual) { rejected = true; break; }
      all_empty = all_empty && effect->empty;
      const auto additional = effect->empty ? 1 : effect->continuations.size();
      if (additional > targets.max_size() - candidate_capacity)
        throw std::overflow_error("symbolic candidate capacity overflow");
      candidate_capacity += additional;
    }
    if (!rejected) targets.reserve(all_empty ? core->core.size() : candidate_capacity);
    // Empty effects preserve the entire core, including COMPLETE atoms. Do
    // not first construct partial targets and then discard/rebuild them.
    if (!rejected && all_empty) {
      for (std::size_t i = 0; i < core->core.size(); ++i)
        targets.emplace_back(core->core[i], SymbolicPush{static_cast<std::uint32_t>(i), {}});
    }
    for (std::size_t i = 0; !rejected && !all_empty && i < core->core.size(); ++i) {
      const auto& source = core->core[i];
      const auto* effect = effects[i];
      if (!effect) continue;
      if (effect->empty) {
        targets.emplace_back(source, SymbolicPush{static_cast<std::uint32_t>(i), {}});
        continue;
      }
      for (const auto& c : effect->continuations) {
        const std::int64_t depth = static_cast<std::int64_t>(source.depth) + c.delta;
        if (static_cast<std::int64_t>(source.depth) + c.minimum < 0 || depth < 0) continue;
        if (depth > INT32_MAX) throw std::overflow_error("symbolic depth overflow");
        if (!is_live(c.pc)) continue;
        bool productive_returns = true;
        for (auto pc : c.returns) { if (!is_live(pc)) { productive_returns = false; break; } }
        if (!productive_returns) continue;
        SymbolicAtom target{c.pc, static_cast<std::int32_t>(depth), {}};
        target.ops.reserve(source.ops.size() + c.ops.size());
        target.ops.insert(target.ops.end(), source.ops.begin(), source.ops.end());
        target.ops.insert(target.ops.end(), c.ops.begin(), c.ops.end());
        targets.emplace_back(std::move(target), SymbolicPush{static_cast<std::uint32_t>(i), c.returns});
      }
    }
    if (!rejected && !all_empty && !targets.empty()) {
      // Commit operations shared by every raw branch before inspecting future
      // branch selections. Otherwise seen-field subsets leak into local cores.
      common = targets.front().first.ops;
      for (const auto& target : targets) IntersectChoicePrefix(common, target.first.ops);
      rejected = !SymbolicPendingCanApply(common);
      if (!rejected) {
        const bool semantic_prefix = std::any_of(common.begin(), common.end(),
            [](const ChoiceOp& op) { return op.kind == 4; });
        std::size_t kept = 0;
        for (std::size_t i = 0; i < targets.size(); ++i) {
          auto& ops = targets[i].first.ops;
          ops.erase(ops.begin(), ops.begin() + common.size());
          if (!SymbolicPendingCanApply(ops)) continue;
          if (!semantic_prefix) CanonicalizePendingSelections(ops);
          if (kept != i) targets[kept] = std::move(targets[i]);
          ++kept;
        }
        targets.resize(kept);
      }
    }
    if (!rejected) {
      // Identity inputs are already sorted and unique, one push per core.
      if (!all_empty) {
        std::sort(targets.begin(), targets.end());
        targets.erase(std::unique(targets.begin(), targets.end()), targets.end());
      }
      for (std::size_t i = 0; i < targets.size(); ++i)
        if (!i || !(targets[i-1].first == targets[i].first)) target_offsets.push_back(i);
      target_offsets.push_back(targets.size());
    }
    if (!rejected && !all_empty && !targets.empty()) {
      auto suffix = targets.front().first.ops;
      for (std::size_t group = 1; group + 1 < target_offsets.size() && !suffix.empty(); ++group)
        IntersectChoicePrefix(suffix, targets[target_offsets[group]].first.ops);
      // Removing one common prefix is injective and order-preserving on the
      // canonical atoms. No second map, push-set union or sort is necessary;
      // only the representative atom of each published group is consumed.
      if (!suffix.empty()) for (std::size_t group = 0; group + 1 < target_offsets.size(); ++group) {
        auto& ops = targets[target_offsets[group]].first.ops;
        ops.erase(ops.begin(), ops.begin() + suffix.size());
      }
      common.insert(common.end(), suffix.begin(), suffix.end());
      if (!suffix.empty() && !SymbolicPendingCanApply(common)) rejected = true;
    }
    rejected = rejected || (!all_empty && targets.empty());
  } catch (const std::bad_alloc&) { PyEval_RestoreThread(saved); return PyErr_NoMemory();
  } catch (const std::exception& e) { PyEval_RestoreThread(saved); PyErr_SetString(PyExc_ValueError, e.what()); return nullptr; }
  PyEval_RestoreThread(saved);
  if (rejected) {
    if (program_context != Py_None) return PublishSymbolicLocalProgram(program_context, nullptr, nullptr, nullptr, nullptr);
    Py_RETURN_NONE;
  }
  {
    auto* atom_rows = PyTuple_New(target_offsets.size() - 1);
    auto* push_rows = PyTuple_New(target_offsets.size() - 1);
    if (!atom_rows || !push_rows) { Py_XDECREF(atom_rows); Py_XDECREF(push_rows); return nullptr; }
    std::size_t i = 0;
    for (std::size_t group = 0; group + 1 < target_offsets.size(); ++group) {
      const auto begin = target_offsets[group], end = target_offsets[group+1];
      const auto& target = targets[begin].first;
      PublishedObject atom(PyTuple_GET_ITEM(publication, 1));
      atom.Set("pc", PyLong_FromLong(target.pc));
      atom.Set("container_depth", PyLong_FromLong(target.depth));
      atom.Set("pending_choice_ops", PublishChoiceOps(target.ops, PyTuple_GET_ITEM(publication, 0)));
      auto* row = atom.Take();
      if (!row) { Py_DECREF(atom_rows); Py_DECREF(push_rows); return nullptr; }
      PyTuple_SET_ITEM(atom_rows, i, row);
      auto* programs = PyTuple_New(end - begin);
      if (!programs) { Py_DECREF(atom_rows); Py_DECREF(push_rows); return nullptr; }
      PyTuple_SET_ITEM(push_rows, i++, programs);
      std::size_t j = 0;
      for (auto source_row = begin; source_row < end; ++source_row) {
        const auto& source = targets[source_row].second;
        auto* returns = PyTuple_New(source.returns.size());
        if (!returns) { Py_DECREF(atom_rows); Py_DECREF(push_rows); return nullptr; }
        for (std::size_t k = 0; k < source.returns.size(); ++k) {
          auto* value = PyLong_FromUnsignedLong(source.returns[k]);
          if (!value) { Py_DECREF(returns); Py_DECREF(atom_rows); Py_DECREF(push_rows); return nullptr; }
          PyTuple_SET_ITEM(returns, k, value);
        }
        PublishedObject push(PyTuple_GET_ITEM(publication, 3));
        push.Set("source_atom_index", PyLong_FromUnsignedLong(source.source));
        push.Set("return_pcs", returns);
        auto* value = push.Take();
        if (!value) { Py_DECREF(atom_rows); Py_DECREF(push_rows); return nullptr; }
        PyTuple_SET_ITEM(programs, j++, value);
      }
    }
    PublishedObject core_record(PyTuple_GET_ITEM(publication, 2));
    core_record.Set("atoms", atom_rows);
    auto* value = core_record.Take();
    auto* ops = PublishChoiceOps(common, PyTuple_GET_ITEM(publication, 0));
    if (!value || !ops) { Py_XDECREF(value); Py_XDECREF(ops); Py_DECREF(push_rows); return nullptr; }
    {
      auto* programs = PublishSplitPrograms(common, ops, PyTuple_GET_ITEM(publication, 4), PyTuple_GET_ITEM(publication, 5));
      auto* result = programs ? (program_context == Py_None ? PyTuple_Pack(5, value, push_rows, ops,
          PyTuple_GET_ITEM(programs, 0), PyTuple_GET_ITEM(programs, 1)) :
          PublishSymbolicLocalProgram(program_context, value, push_rows, ops, programs)) : nullptr;
      Py_XDECREF(programs); Py_DECREF(value); Py_DECREF(push_rows); Py_DECREF(ops);
      return result;
    }
  }
}



// The closure is already canonical by (atom, stack). Publish it as the final
// coordinate, rather than asking Python to hash/group/sort the same pairs again.
PyObject* PublishSymbolicCoordinate(const std::set<SymbolicPair>& ready, PyObject* types) {
  if (ready.empty()) return Py_NewRef(Py_None);
  std::size_t count = 0;
  const SymbolicAtom* previous = nullptr;
  for (const auto& pair : ready) {
    if (!previous || *previous < pair.atom) { ++count; previous = &pair.atom; }
  }
  auto* atoms = PyTuple_New(count);
  auto* relation = PyTuple_New(count);
  if (!atoms || !relation) { Py_XDECREF(atoms); Py_XDECREF(relation); return nullptr; }
  std::size_t index = 0;
  for (auto it = ready.begin(); it != ready.end();) {
    auto end = std::next(it);
    while (end != ready.end() && !(it->atom < end->atom)) ++end;
    PublishedObject atom(PyTuple_GET_ITEM(types, 1));
    atom.Set("pc", PyLong_FromLong(it->atom.pc));
    atom.Set("container_depth", PyLong_FromLong(it->atom.depth));
    atom.Set("pending_choice_ops", PublishChoiceOps(it->atom.ops, PyTuple_GET_ITEM(types, 0)));
    auto* value = atom.Take();
    if (!value) { Py_DECREF(atoms); Py_DECREF(relation); return nullptr; }
    PyTuple_SET_ITEM(atoms, index, value);
    auto* stacks = PyTuple_New(std::distance(it, end));
    if (!stacks) { Py_DECREF(atoms); Py_DECREF(relation); return nullptr; }
    Py_ssize_t j = 0;
    for (; it != end; ++it) {
      auto* stack = PyLong_FromUnsignedLong(it->stack);
      if (!stack) { Py_DECREF(stacks); Py_DECREF(atoms); Py_DECREF(relation); return nullptr; }
      PyTuple_SET_ITEM(stacks, j++, stack);
    }
    PyTuple_SET_ITEM(relation, index++, stacks);
  }
  PublishedObject core(PyTuple_GET_ITEM(types, 2));
  core.Set("atoms", atoms);
  auto* value = core.Take();
  if (!value) { Py_DECREF(relation); return nullptr; }
  auto* result = PyTuple_Pack(2, value, relation);
  Py_DECREF(value); Py_DECREF(relation);
  return result;
}
struct SymbolicStack {
  std::uint32_t pc = 0, parent = 0, depth = 0;
  bool productive = true;
};
struct SymbolicClosure {
  std::set<SymbolicPair> ready;
  std::size_t visits = 0;
};
struct SymbolicByteResult {
  std::set<SymbolicPair> ready;
  std::vector<ChoiceOp> common;
};
template <class Range>
std::size_t ColdPairsHash(const Range& input) {
  std::size_t hash = 1469598103934665603ULL;
  const auto add = [&](std::uint32_t value) { hash = (hash ^ value) * 1099511628211ULL; };
  for (const auto& pair : input) {
    add(static_cast<std::uint32_t>(pair.atom.pc));
    add(static_cast<std::uint32_t>(pair.atom.depth));
    add(pair.stack);
    add(static_cast<std::uint32_t>(pair.atom.ops.size()));
    for (const auto& op : pair.atom.ops) {
      add(op.kind); add(op.spec); add(static_cast<std::uint32_t>(op.field));
    }
  }
  return hash;
}

struct SymbolicStackOwner {
  std::shared_ptr<const Program> program;
  std::vector<std::uint8_t> productive;
  std::recursive_mutex mutex;
  std::size_t committed_size = 1;
  bool writing = false;
  std::vector<SymbolicStack> stacks{{}};
  std::map<std::pair<std::uint32_t, std::uint32_t>, std::uint32_t> stack_ids;
  bool LivePc(std::int32_t pc) const {
    if (pc == program->complete_pc) return true;
    if (pc < 0 || static_cast<std::size_t>(pc) >= productive.size())
      throw std::invalid_argument("symbolic PC outside program");
    return productive[pc] != 0;
  }
  std::uint32_t Push(std::uint32_t parent, std::uint32_t pc) {
    if (parent >= stacks.size() || pc >= program->state_count)
      throw std::invalid_argument("invalid symbolic stack reference");
    const auto key = std::make_pair(pc, parent);
    auto known = stack_ids.find(key);
    if (known != stack_ids.end()) return known->second;
    if (stacks.size() >= UINT32_MAX || stacks[parent].depth == UINT32_MAX)
      throw std::overflow_error("symbolic stack overflow");
    auto id = static_cast<std::uint32_t>(stacks.size());
    const SymbolicStack node{pc, parent, stacks[parent].depth + 1,
                             stacks[parent].productive && LivePc(pc)};
    const auto inserted = stack_ids.emplace(key, id);
    try { stacks.push_back(node); }
    catch (...) { stack_ids.erase(inserted.first); throw; }
    return id;
  }
  void Rollback(std::size_t before) noexcept {
    while (stacks.size() > before) {
      const auto& node = stacks.back();
      stack_ids.erase({node.pc, node.parent});
      stacks.pop_back();
    }
  }
};
// Never wait for a GIL-free compiler while holding the GIL. The lock remains
// held through result publication. Recursive acquisition permits allocation/GC
// callbacks to inspect the committed prefix, never a partially published suffix.
struct SymbolicStackLock {
  std::unique_lock<std::recursive_mutex> lock;
  explicit SymbolicStackLock(SymbolicStackOwner& owner) : lock(owner.mutex, std::defer_lock) {
    if (lock.try_lock()) return;
    auto* saved = PyEval_SaveThread();
    try { lock.lock(); }
    catch (...) { PyEval_RestoreThread(saved); throw; }
    PyEval_RestoreThread(saved);
  }
};
class SymbolicSchemaEngine {
 public:
  explicit SymbolicSchemaEngine(std::shared_ptr<SymbolicStackOwner> owner, std::uint32_t limit)
      : stack_owner(std::move(owner)), program(stack_owner->program),
        stacks(stack_owner->stacks), max_threads(limit) {}
  std::shared_ptr<SymbolicStackOwner> stack_owner;
  const std::shared_ptr<const Program>& program;
  const std::vector<SymbolicStack>& stacks;
  std::uint32_t max_threads;
  std::map<std::tuple<std::int32_t, std::int32_t, std::uint32_t>, SymbolicClosure> closures;
  // Same cold-only lifetime as closures; never a persisted/runtime exact asset.
  ColdByteMemo<SymbolicPair, SymbolicByteResult> byte_results;
  bool LivePc(std::int32_t pc) const { return stack_owner->LivePc(pc); }
  std::uint32_t Push(std::uint32_t parent, std::uint32_t pc) { return stack_owner->Push(parent, pc); }
  SymbolicClosure CloseUnion(const std::vector<SymbolicPair>& seeds) {
    SymbolicClosure result;
    std::deque<SymbolicPair> queue(seeds.begin(), seeds.end());
    std::set<SymbolicPair> visited;
    const auto& p = *program;
    while (!queue.empty()) {
      auto pair = std::move(queue.front()); queue.pop_front();
      if (!visited.insert(pair).second) continue;
      if (visited.size() > max_threads)
        throw std::overflow_error("parametric closure exceeded max_epsilon_threads");
      const auto& a = pair.atom;
      if (pair.stack >= stacks.size()) throw std::invalid_argument("unknown symbolic stack");
      if (!LivePc(a.pc) || (a.pc != p.complete_pc && !stacks[pair.stack].productive)) continue;
      if (a.pc == p.complete_pc) { result.ready.insert(pair); continue; }
      auto enqueue = [&](std::uint32_t pc, std::uint32_t stack, const ChoiceOp* op) {
        SymbolicPair next{{static_cast<std::int32_t>(pc), a.depth, a.ops}, stack};
        if (op) next.atom.ops.push_back(*op);
        queue.push_back(std::move(next));
      };
      for (auto e = p.epsilon_offsets[a.pc]; e < p.epsilon_offsets[a.pc + 1]; ++e)
        enqueue(p.epsilon_targets[e], pair.stack, nullptr);
      for (auto e = p.call_offsets[a.pc]; e < p.call_offsets[a.pc + 1]; ++e)
        enqueue(p.call_targets[e], Push(pair.stack, p.call_returns[e]), nullptr);
      for (auto e = p.choice_offsets[a.pc]; e < p.choice_offsets[a.pc + 1]; ++e)
        enqueue(p.choice_targets[e], pair.stack, &p.choice_ops[e]);
      if (p.accepts[a.pc]) {
        if (pair.stack) {
          const auto stack = stacks[pair.stack];
          enqueue(stack.pc, stack.parent, nullptr);
        } else if (a.depth == 0) {
          queue.push_back({{p.complete_pc, 0, a.ops}, 0});
        }
      }
      if (p.byte_pc_offsets[a.pc] != p.byte_pc_offsets[a.pc + 1]) result.ready.insert(pair);
    }
    result.visits = visited.size();
    return result;
  }
  std::set<SymbolicPair> Close(const std::vector<SymbolicPair>& seeds) {
    std::set<SymbolicPair> result;
    std::size_t visits = 0;
    for (const auto& seed : seeds) {
      auto key = std::make_tuple(seed.atom.pc, seed.atom.depth, seed.stack);
      auto known = closures.find(key);
      if (known == closures.end()) {
        auto closed = CloseUnion({{{seed.atom.pc, seed.atom.depth, {}}, seed.stack}});
        known = closures.emplace(key, std::move(closed)).first;
      }
      visits += known->second.visits;
      for (const auto& pair : known->second.ready) {
        SymbolicPair weighted{pair};
        weighted.atom.ops.insert(weighted.atom.ops.begin(), seed.atom.ops.begin(), seed.atom.ops.end());
        result.insert(std::move(weighted));
      }
    }
    if (visits > max_threads) return CloseUnion(seeds).ready;
    return result;
  }
  template <class PairRange>
  std::vector<SymbolicPair> ByteSeeds(const PairRange& input, unsigned int byte) {
    const auto& p = *program;
    std::vector<SymbolicPair> seeds;
    seeds.reserve(input.size());
    for (const auto& pair : input) {
      const auto& a = pair.atom;
      LivePc(a.pc);
      if (a.pc == p.complete_pc) continue;
      auto begin = p.byte_values.begin() + p.byte_pc_offsets[a.pc];
      auto end = p.byte_values.begin() + p.byte_pc_offsets[a.pc + 1];
      auto group = std::lower_bound(begin, end, byte);
      if (group == end || *group != byte) continue;
      auto index = static_cast<std::size_t>(group - p.byte_values.begin());
      for (auto e = p.byte_edge_offsets[index]; e < p.byte_edge_offsets[index + 1]; ++e) {
        const std::int64_t depth = static_cast<std::int64_t>(a.depth) + p.byte_deltas[e];
        if (depth < 0) continue;
        if (depth > INT32_MAX) throw std::overflow_error("symbolic depth overflow");
        seeds.push_back({{static_cast<std::int32_t>(p.byte_targets[e]), static_cast<std::int32_t>(depth), a.ops}, pair.stack});
      }
    }
    std::sort(seeds.begin(), seeds.end());
    seeds.erase(std::unique(seeds.begin(), seeds.end()), seeds.end());
    return seeds;
  }
  template <class PairRange>
  const SymbolicByteResult& Transition(const PairRange& input, unsigned int byte) {
    return byte_results.get(input, byte, ColdPairsHash(input), [&] {
      SymbolicByteResult result;
      result.ready = Close(ByteSeeds(input, byte));
      result.common = CanonicalizeSymbolicReady(result.ready);
      return result;
    });
  }
};
// A failed compute or Python allocation must retire every memoized reference
// to rolled-back IDs before the shared stack store becomes visible again.
struct SymbolicStackTransaction : SymbolicStackLock {
  SymbolicSchemaEngine& engine;
  std::size_t before;
  bool admitted, committed = false;
  explicit SymbolicStackTransaction(SymbolicSchemaEngine& value)
      : SymbolicStackLock(*value.stack_owner), engine(value), before(value.stacks.size()),
        admitted(!value.stack_owner->writing) {
    if (admitted) engine.stack_owner->writing = true;
    else PyErr_SetString(PyExc_RuntimeError, "reentrant symbolic stack mutation");
  }
  ~SymbolicStackTransaction() {
    if (!admitted) return;
    if (!committed) {
      engine.byte_results.clear();
      engine.closures.clear();
      engine.stack_owner->Rollback(before);
    }
    engine.stack_owner->writing = false;
  }
  PyObject* Publish(PyObject* result) {
    if ((committed = result != nullptr)) engine.stack_owner->committed_size = engine.stacks.size();
    return result;
  }
};
constexpr const char* kSymbolicStackOwnerName = "dconstrain._core.SymbolicStackOwner";
using SymbolicStackOwnerRef = std::shared_ptr<SymbolicStackOwner>;
void DeleteSymbolicStackOwner(PyObject* capsule) {
  delete static_cast<SymbolicStackOwnerRef*>(PyCapsule_GetPointer(capsule, kSymbolicStackOwnerName));
}
SymbolicStackOwnerRef* GetSymbolicStackOwner(PyObject* capsule) {
  return static_cast<SymbolicStackOwnerRef*>(PyCapsule_GetPointer(capsule, kSymbolicStackOwnerName));
}
PyObject* CreateSymbolicStackOwner(PyObject*, PyObject* args) {
  PyObject *pool_object, *productive_object, *nodes, *existing = Py_None;
  if (!PyArg_ParseTuple(args, "OOO|O", &pool_object, &productive_object, &nodes, &existing)) return nullptr;
  auto* pool = static_cast<CompilerPool*>(PyCapsule_GetPointer(pool_object, kCapsuleName));
  if (!pool) return nullptr;
  Buffer productive;
  if (!AcquireBuffer(productive_object, 1, "productivity", &productive)) return nullptr;
  if (!productive.value.readonly || Size<std::uint8_t>(productive) != pool->program->state_count) {
    PyErr_SetString(PyExc_ValueError, "invalid symbolic productivity admission"); return nullptr;
  }
  if (existing != Py_None) {
    auto* owner = GetSymbolicStackOwner(existing);
    if (!owner) return nullptr;
    if ((*owner)->program != pool->program ||
        !std::equal((*owner)->productive.begin(), (*owner)->productive.end(), Data<std::uint8_t>(productive))) {
      PyErr_SetString(PyExc_ValueError, "return-stack owner belongs to a different RTN/productivity"); return nullptr;
    }
    return Py_NewRef(existing);
  }
  if (!PyList_CheckExact(nodes) || PyList_GET_SIZE(nodes) < 1 || PyList_GET_ITEM(nodes, 0) != Py_None) {
    PyErr_SetString(PyExc_ValueError, "invalid symbolic stack admission"); return nullptr;
  }
  try {
    ColdPyOwner source(PyList_AsTuple(nodes));
    if (!source.value) return nullptr;
    auto owner = std::make_unique<SymbolicStackOwnerRef>(std::make_shared<SymbolicStackOwner>());
    (*owner)->program = pool->program;
    (*owner)->productive = Copy<std::uint8_t>(productive);
    for (Py_ssize_t i = 1; i < PyTuple_GET_SIZE(source.value); ++i) {
      auto* node = PyTuple_GET_ITEM(source.value, i);
      const auto pc = SymbolicAttributeInteger(node, "return_pc", 0, UINT32_MAX);
      const auto parent = SymbolicAttributeInteger(node, "parent_id", 0, i - 1);
      if ((*owner)->Push(parent, pc) != static_cast<std::uint64_t>(i) ||
          SymbolicAttributeInteger(node, "depth", 1, UINT32_MAX) != (*owner)->stacks[i].depth)
        throw std::invalid_argument("noncanonical symbolic stack admission");
    }
    (*owner)->committed_size = (*owner)->stacks.size();
    auto* result = PyCapsule_New(owner.get(), kSymbolicStackOwnerName, DeleteSymbolicStackOwner);
    if (result) owner.release();
    return result;
  } catch (const std::bad_alloc&) { return PyErr_NoMemory();
  } catch (const std::exception& e) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); return nullptr; }
}
PyObject* SymbolicStackCount(PyObject*, PyObject* capsule) {
  auto* owner = GetSymbolicStackOwner(capsule);
  if (!owner) return nullptr;
  SymbolicStackLock lock(**owner);
  return PyLong_FromSize_t((*owner)->committed_size);
}
PyObject* SymbolicStackNode(PyObject*, PyObject* args) {
  PyObject* capsule;
  Py_ssize_t id;
  if (!PyArg_ParseTuple(args, "On", &capsule, &id)) return nullptr;
  auto* owner = GetSymbolicStackOwner(capsule);
  if (!owner) return nullptr;
  SymbolicStackLock lock(**owner);
  if (id <= 0 || static_cast<std::size_t>(id) >= (*owner)->committed_size) {
    PyErr_SetString(PyExc_IndexError, "unknown non-empty return stack"); return nullptr;
  }
  const auto& node = (*owner)->stacks[id];
  return Py_BuildValue("III", node.pc, node.parent, node.depth);
}
PyObject* SymbolicStackPush(PyObject*, PyObject* args) {
  PyObject *capsule, *pc_object;
  Py_ssize_t parent;
  if (!PyArg_ParseTuple(args, "OnO", &capsule, &parent, &pc_object)) return nullptr;
  auto* owner = GetSymbolicStackOwner(capsule);
  if (!owner) return nullptr;
  SymbolicStackLock lock(**owner);
  if ((*owner)->writing) {
    PyErr_SetString(PyExc_RuntimeError, "reentrant symbolic stack mutation"); return nullptr;
  }
  if (parent < 0 || static_cast<std::size_t>(parent) >= (*owner)->committed_size) {
    PyErr_SetString(PyExc_IndexError, "unknown parent return stack"); return nullptr;
  }
  const auto before = (*owner)->stacks.size();
  try {
    const auto pc = SymbolicInteger(pc_object, 0, UINT32_MAX);
    auto* result = PyLong_FromUnsignedLong((*owner)->Push(parent, pc));
    if (!result) (*owner)->Rollback(before);
    else (*owner)->committed_size = (*owner)->stacks.size();
    return result;
  } catch (const std::bad_alloc&) { return PyErr_NoMemory();
  } catch (const std::overflow_error& e) { PyErr_SetString(PyExc_OverflowError, e.what()); return nullptr;
  } catch (const std::exception& e) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); return nullptr; }
}
PyObject* SymbolicStackKey(PyObject*, PyObject* args) {
  PyObject* capsule;
  Py_ssize_t id;
  if (!PyArg_ParseTuple(args, "On", &capsule, &id)) return nullptr;
  auto* owner = GetSymbolicStackOwner(capsule);
  if (!owner) return nullptr;
  SymbolicStackLock lock(**owner);
  if (id < 0 || static_cast<std::size_t>(id) >= (*owner)->committed_size) {
    PyErr_SetString(PyExc_IndexError, "unknown return stack"); return nullptr;
  }
  auto* result = PyTuple_New((*owner)->stacks[id].depth);
  if (!result) return nullptr;
  for (Py_ssize_t i = 0; id; ++i) {
    const auto& node = (*owner)->stacks[id];
    auto* pc = PyLong_FromUnsignedLong(node.pc);
    if (!pc) { Py_DECREF(result); return nullptr; }
    PyTuple_SET_ITEM(result, i, pc);
    id = node.parent;
  }
  return result;
}
// Immutable source coordinates borrow the authoritative owner. No int64 wire
// is encoded, decoded, or allocated again for each byte closure/replay call.
struct SymbolicPairs {
  SymbolicStackOwnerRef owner;
  std::vector<SymbolicPair> rows;
};
constexpr const char* kSymbolicPairsName = "dconstrain._core.SymbolicPairs";
void DeleteSymbolicPairs(PyObject* capsule) {
  delete static_cast<SymbolicPairs*>(PyCapsule_GetPointer(capsule, kSymbolicPairsName));
}
PyObject* CreateSymbolicPairs(PyObject*, PyObject* args) {
  PyObject *owner_object, *atoms, *relation = Py_None;
  if (!PyArg_ParseTuple(args, "OO|O", &owner_object, &atoms, &relation)) return nullptr;
  auto* owner = GetSymbolicStackOwner(owner_object);
  if (!owner) return nullptr;
  try {
    auto input = std::make_unique<SymbolicPairs>();
    input->owner = *owner;
    SymbolicStackLock lock(**owner);
    // Attribute descriptors may run Python and mutate the caller's list.
    // Snapshot ownership before borrowing any atom/pair across those calls.
    ColdPyOwner source(PySequence_Tuple(atoms));
    if (!source.value) return nullptr;
    const auto count = PyTuple_GET_SIZE(source.value);
    if (relation != Py_None && SymbolicTupleSize(relation) != count)
      throw std::invalid_argument("state relation does not align with core");
    auto append = [&](const SymbolicAtom& atom, PyObject* stack) {
      const auto id = SymbolicInteger(stack, 0, UINT32_MAX);
      if (static_cast<std::uint64_t>(id) >= (*owner)->committed_size)
        throw std::invalid_argument("unknown committed source return stack");
      input->rows.push_back({atom, static_cast<std::uint32_t>(id)});
    };
    for (Py_ssize_t i = 0; i < count; ++i) {
      auto* value = PyTuple_GET_ITEM(source.value, i);
      if (relation == Py_None && SymbolicTupleSize(value) != 2)
        throw std::invalid_argument("symbolic source pair must contain atom and stack");
      auto* record = relation == Py_None ? PyTuple_GET_ITEM(value, 0) : value;
      SymbolicAtom atom{
          static_cast<std::int32_t>(SymbolicAttributeInteger(record, "pc", INT32_MIN, INT32_MAX)),
          static_cast<std::int32_t>(SymbolicAttributeInteger(record, "container_depth", 0, INT32_MAX)),
          SymbolicRecordOps(record, "pending_choice_ops")};
      (*owner)->LivePc(atom.pc);
      if (relation == Py_None) append(atom, PyTuple_GET_ITEM(value, 1));
      else {
        auto* row = PyTuple_GET_ITEM(relation, i);
        const auto n = SymbolicTupleSize(row);
        if (!n) throw std::invalid_argument("empty source continuation");
        for (Py_ssize_t j = 0; j < n; ++j) append(atom, PyTuple_GET_ITEM(row, j));
      }
    }
    auto* result = PyCapsule_New(input.get(), kSymbolicPairsName, DeleteSymbolicPairs);
    if (result) input.release();
    return result;
  } catch (const std::bad_alloc&) { return PyErr_NoMemory();
  } catch (const std::exception& e) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); return nullptr; }
}
SymbolicPairs* GetSymbolicPairs(PyObject* capsule, const SymbolicSchemaEngine& engine) {
  auto* input = static_cast<SymbolicPairs*>(PyCapsule_GetPointer(capsule, kSymbolicPairsName));
  if (input && input->owner != engine.stack_owner) {
    PyErr_SetString(PyExc_ValueError, "symbolic source belongs to a different stack owner"); return nullptr;
  }
  return input;
}
constexpr const char* kSymbolicEngineName = "dconstrain._core.ColdSymbolicSchemaEngine";
// Cold component relocation shares the immutable RTN already used by token
// compilation. BFS numbering and canonical wire emission are one transaction;
// no Python dictionaries/JSON tree or callback occurs inside the traversal.
PyObject* RelocatableComponent(PyObject*, PyObject* args) {
  PyObject* handle;
  unsigned int root, cap;
  if (!PyArg_ParseTuple(args, "OII", &handle, &root, &cap)) return nullptr;
  auto* pool = static_cast<CompilerPool*>(PyCapsule_GetPointer(handle, kCapsuleName));
  if (!pool) return nullptr;
  const auto& p = *pool->program;
  if (root >= p.state_count || cap == 0) {
    PyErr_SetString(PyExc_ValueError, "invalid relocatable component root/cap"); return nullptr;
  }
  std::vector<std::uint32_t> pcs;
  std::string wire;
  bool admissible = true;
  auto* saved = PyEval_SaveThread();
  try {
    std::unordered_map<std::uint32_t, std::uint32_t> ids;
    ids.reserve(std::min<std::size_t>(cap, p.state_count));
    pcs.push_back(root); ids.emplace(root, 0);
    std::vector<std::uint32_t> targets;
    for (std::size_t cursor = 0; cursor < pcs.size() && admissible; ++cursor) {
      const auto pc = pcs[cursor];
      if (p.choice_offsets[pc] != p.choice_offsets[pc + 1]) { admissible = false; break; }
      targets.clear();
      for (auto b = p.byte_pc_offsets[pc]; b < p.byte_pc_offsets[pc + 1]; ++b)
        for (auto e = p.byte_edge_offsets[b]; e < p.byte_edge_offsets[b + 1]; ++e)
          targets.push_back(p.byte_targets[e]);
      for (auto e = p.epsilon_offsets[pc]; e < p.epsilon_offsets[pc + 1]; ++e)
        targets.push_back(p.epsilon_targets[e]);
      for (auto e = p.call_offsets[pc]; e < p.call_offsets[pc + 1]; ++e) {
        targets.push_back(p.call_targets[e]); targets.push_back(p.call_returns[e]);
      }
      std::sort(targets.begin(), targets.end());
      targets.erase(std::unique(targets.begin(), targets.end()), targets.end());
      for (auto target : targets) {
        if (ids.find(target) != ids.end()) continue;
        if (pcs.size() == cap) { admissible = false; break; }
        ids.emplace(target, static_cast<std::uint32_t>(pcs.size())); pcs.push_back(target);
      }
    }
    if (admissible) {
      // Same sort_keys/separators spelling as the existing component identity.
      // This is not a second digest or a new persistent representation.
      const auto number = [&](auto value) { wire += std::to_string(value); };
      wire = "{\"byte_edges\":[";
      for (std::size_t i = 0; i < pcs.size(); ++i) {
        if (i) wire += ',';
        const auto pc = pcs[i]; wire += '[';
        for (auto b = p.byte_pc_offsets[pc]; b < p.byte_pc_offsets[pc + 1]; ++b) {
          if (b != p.byte_pc_offsets[pc]) wire += ',';
          wire += '['; number(p.byte_values[b]); wire += ",[";
          for (auto e = p.byte_edge_offsets[b]; e < p.byte_edge_offsets[b + 1]; ++e) {
            if (e != p.byte_edge_offsets[b]) wire += ',';
            wire += '['; number(ids.at(p.byte_targets[e])); wire += ',';
            number(p.byte_deltas[e]); wire += ']';
          }
          wire += "]]";
        }
        wire += ']';
      }
      wire += "],\"call_edges\":[";
      for (std::size_t i = 0; i < pcs.size(); ++i) {
        if (i) wire += ',';
        const auto pc = pcs[i]; wire += '[';
        for (auto e = p.call_offsets[pc]; e < p.call_offsets[pc + 1]; ++e) {
          if (e != p.call_offsets[pc]) wire += ',';
          wire += '['; number(ids.at(p.call_targets[e])); wire += ',';
          number(ids.at(p.call_returns[e])); wire += ']';
        }
        wire += ']';
      }
      wire += "],\"epsilon_edges\":[";
      for (std::size_t i = 0; i < pcs.size(); ++i) {
        if (i) wire += ',';
        const auto pc = pcs[i]; wire += '[';
        for (auto e = p.epsilon_offsets[pc]; e < p.epsilon_offsets[pc + 1]; ++e) {
          if (e != p.epsilon_offsets[pc]) wire += ',';
          number(ids.at(p.epsilon_targets[e]));
        }
        wire += ']';
      }
      wire += "],\"rule_accepts\":[";
      bool first = true;
      for (std::size_t i = 0; i < pcs.size(); ++i) if (p.accepts[pcs[i]]) {
        if (!first) wire += ',';
        first = false; number(i);
      }
      wire += "],\"start\":0}";
    }
  } catch (const std::bad_alloc&) { PyEval_RestoreThread(saved); return PyErr_NoMemory();
  } catch (const std::exception& e) { PyEval_RestoreThread(saved); PyErr_SetString(PyExc_ValueError, e.what()); return nullptr; }
  PyEval_RestoreThread(saved);
  if (!admissible) Py_RETURN_NONE;
  auto* rows = PyTuple_New(static_cast<Py_ssize_t>(pcs.size()));
  if (!rows) return nullptr;
  for (std::size_t i = 0; i < pcs.size(); ++i) {
    auto* value = PyLong_FromUnsignedLong(pcs[i]);
    if (!value) { Py_DECREF(rows); return nullptr; }
    PyTuple_SET_ITEM(rows, i, value);
  }
  auto* encoded = PyBytes_FromStringAndSize(wire.data(), static_cast<Py_ssize_t>(wire.size()));
  if (!encoded) { Py_DECREF(rows); return nullptr; }
  auto* result = PyTuple_Pack(2, rows, encoded);
  Py_DECREF(rows); Py_DECREF(encoded); return result;
}
void DeleteSymbolicEngine(PyObject* capsule) {
  delete static_cast<SymbolicSchemaEngine*>(PyCapsule_GetPointer(capsule, kSymbolicEngineName));
}
PyObject* CreateSymbolicEngine(PyObject*, PyObject* args) {
  PyObject* owner_object;
  unsigned int max_threads;
  if (!PyArg_ParseTuple(args, "OI", &owner_object, &max_threads)) return nullptr;
  auto* owner = GetSymbolicStackOwner(owner_object);
  if (!owner) return nullptr;
  if (!max_threads) { PyErr_SetString(PyExc_ValueError, "invalid symbolic schema dimensions"); return nullptr; }
  try {
    auto engine = std::make_unique<SymbolicSchemaEngine>(*owner, max_threads);
    auto* result = PyCapsule_New(engine.get(), kSymbolicEngineName, DeleteSymbolicEngine);
    if (result) engine.release();
    return result;
  } catch (const std::bad_alloc&) { return PyErr_NoMemory(); }
}
// Reject only operation words that fail for every possible input environment.
// Ambiguous alternatives may defer their different guards; retaining a word
// that selects the same field twice otherwise creates unbounded cold states.
// Do not alter surviving words: semantic provenance and effect order remain exact.



PyObject* CloseSymbolicSchema(PyObject*, PyObject* args) {
  PyObject *engine_object, *pairs_object;
  PyObject* publication;
  int byte;
  if (!PyArg_ParseTuple(args, "OOiO", &engine_object, &pairs_object, &byte, &publication)) return nullptr;
  if (!PyTuple_Check(publication) || PyTuple_GET_SIZE(publication) != 5) {
    PyErr_SetString(PyExc_TypeError, "invalid coordinate publication types"); return nullptr;
  }
  for (Py_ssize_t i = 0; i < 5; ++i) if (!IsCompilerRecordType(PyTuple_GET_ITEM(publication, i))) {
    PyErr_SetString(PyExc_TypeError, "coordinate publication requires fixed-layout record types"); return nullptr;
  }
  auto* engine = static_cast<SymbolicSchemaEngine*>(PyCapsule_GetPointer(engine_object, kSymbolicEngineName));
  if (!engine) return nullptr;
  const auto* source = GetSymbolicPairs(pairs_object, *engine);
  if (!source) return nullptr;
  if (byte < -1 || byte > 255) {
    PyErr_SetString(PyExc_ValueError, "invalid symbolic byte"); return nullptr;
  }
  std::vector<ChoiceOp> common;
  std::set<SymbolicPair> ready;
  SymbolicStackTransaction transaction(*engine);
  if (!transaction.admitted) return nullptr;
  auto* saved = PyEval_SaveThread();
  try {
    const auto& input = source->rows;
    if (byte >= 0) {
      const auto& result = engine->Transition(input, byte);
      ready = result.ready; common = result.common;
    } else {
      ready = engine->Close(input); common = CanonicalizeSymbolicReady(ready);
    }
  } catch (const std::bad_alloc&) { PyEval_RestoreThread(saved); return PyErr_NoMemory();
  } catch (const std::overflow_error& e) { PyEval_RestoreThread(saved); PyErr_SetString(PyExc_OverflowError, e.what()); return nullptr;
  } catch (const std::exception& e) { PyEval_RestoreThread(saved); PyErr_SetString(PyExc_ValueError, e.what()); return nullptr; }
  PyEval_RestoreThread(saved);
  auto* a = PublishSymbolicCoordinate(ready, publication);
  if (!a) return nullptr;
  PyObject* o = nullptr;
  {
    auto* ops = PublishChoiceOps(common, PyTuple_GET_ITEM(publication, 0));
    if (ops) {
      auto* programs = PublishSplitPrograms(common, ops, PyTuple_GET_ITEM(publication, 3), PyTuple_GET_ITEM(publication, 4));
      if (programs) o = PyTuple_Pack(3, ops, PyTuple_GET_ITEM(programs, 0), PyTuple_GET_ITEM(programs, 1));
      Py_XDECREF(programs); Py_DECREF(ops);
    }
  }
  if (!o) { Py_DECREF(a); return nullptr; }
  auto* result = PyTuple_Pack(2, a, o);
  Py_DECREF(a); Py_DECREF(o);
  return transaction.Publish(result);
}

struct SymbolicStackProgram {
  std::vector<std::vector<SymbolicPush>> rows;
  bool identity = true;
  // Optional compiler-record admission. Numeric stack application never
  // touches these Python owners while the GIL is released.
  PyObject *owner = nullptr, *choice = nullptr, *semantic = nullptr, *ordered = nullptr;
  std::uint32_t source_core = 0, target_core = 0;
  PyObject* continuation_registry = nullptr;
  std::unordered_map<std::uint32_t, std::uint32_t> continuation_results;
  ~SymbolicStackProgram() {
    Py_XDECREF(owner); Py_XDECREF(choice); Py_XDECREF(semantic); Py_XDECREF(ordered);
    Py_XDECREF(continuation_registry);
  }
};
constexpr const char* kSymbolicStackProgramName = "dconstrain._core.ColdSymbolicStackProgram";
void DeleteSymbolicStackProgram(PyObject* capsule) {
  delete static_cast<SymbolicStackProgram*>(PyCapsule_GetPointer(capsule, kSymbolicStackProgramName));
}
std::unique_ptr<SymbolicStackProgram> LowerSymbolicStackProgram(PyObject* rows) {
    auto n = SymbolicTupleSize(rows);
    auto result = std::make_unique<SymbolicStackProgram>();
    result->rows.resize(n);
    for (Py_ssize_t i = 0; i < n; ++i) {
      auto* programs = PyTuple_GET_ITEM(rows, i);
      const auto count = SymbolicTupleSize(programs);
      if (!count) throw std::invalid_argument("empty target stack program");
      result->rows[i].reserve(count);
      for (Py_ssize_t j = 0; j < count; ++j) {
        auto* program = PyTuple_GET_ITEM(programs, j);
        SymbolicAttribute source(program, "source_atom_index"), returns(program, "return_pcs");
        SymbolicPush push;
        push.source = static_cast<std::uint32_t>(SymbolicInteger(source.value, 0, UINT32_MAX));
        const auto nr = SymbolicTupleSize(returns.value);
        push.returns.reserve(nr);
        for (Py_ssize_t k = 0; k < nr; ++k)
          push.returns.push_back(static_cast<std::uint32_t>(SymbolicInteger(PyTuple_GET_ITEM(returns.value, k), 0, UINT32_MAX)));
        result->identity = result->identity && count == 1 && push.source == static_cast<std::uint32_t>(i) && nr == 0;
        result->rows[i].push_back(std::move(push));
      }
    }
    return result;
}

PyObject* PublishSymbolicStackProgram(std::unique_ptr<SymbolicStackProgram> program) {
  auto* capsule = PyCapsule_New(program.get(), kSymbolicStackProgramName, DeleteSymbolicStackProgram);
  if (!capsule) return nullptr;
  const bool identity = program->identity;
  program.release();
  return Py_BuildValue("NN", capsule, PyBool_FromLong(identity));
}

PyObject* CreateSymbolicStackProgram(PyObject*, PyObject* rows) {
  try {
    return PublishSymbolicStackProgram(LowerSymbolicStackProgram(rows));
  } catch (const std::bad_alloc&) { return PyErr_NoMemory();
  } catch (const std::exception& e) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); return nullptr; }
}
PyObject* ApplySymbolicStackProgram(PyObject*, PyObject* args) {
  PyObject *engine_object, *program_object, *source;
  if (!PyArg_ParseTuple(args, "OOO", &engine_object, &program_object, &source)) return nullptr;
  auto* engine = static_cast<SymbolicSchemaEngine*>(PyCapsule_GetPointer(engine_object, kSymbolicEngineName));
  if (!engine) return nullptr;
  auto* program = static_cast<SymbolicStackProgram*>(PyCapsule_GetPointer(program_object, kSymbolicStackProgramName));
  if (!program) return nullptr;
  std::vector<std::vector<std::uint32_t>> input, output;
  try {
    const auto n = SymbolicTupleSize(source);
    input.resize(n);
    for (Py_ssize_t i = 0; i < n; ++i) {
      auto* row = PyTuple_GET_ITEM(source, i);
      const auto count = SymbolicTupleSize(row);
      if (!count) throw std::invalid_argument("empty source continuation");
      input[i].reserve(count);
      for (Py_ssize_t j = 0; j < count; ++j)
        input[i].push_back(static_cast<std::uint32_t>(SymbolicInteger(PyTuple_GET_ITEM(row, j), 0, UINT32_MAX)));
    }
  } catch (const std::bad_alloc&) { return PyErr_NoMemory();
  } catch (const std::exception& e) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); return nullptr; }
  SymbolicStackTransaction transaction(*engine);
  if (!transaction.admitted) return nullptr;
  auto* saved = PyEval_SaveThread();
  try {
    const auto before = engine->stacks.size();
    output.reserve(program->rows.size());
    for (const auto& row : program->rows) {
      std::set<std::uint32_t> targets;
      for (const auto& push : row) {
        if (push.source >= input.size()) throw std::invalid_argument("stack program source outside relation");
        for (auto stack : input[push.source]) {
          if (stack >= before) throw std::invalid_argument("unknown source return stack");
          for (auto pc : push.returns) stack = engine->Push(stack, pc);
          targets.insert(stack);
        }
      }
      output.emplace_back(targets.begin(), targets.end());
    }

  } catch (const std::bad_alloc&) { PyEval_RestoreThread(saved); return PyErr_NoMemory();
  } catch (const std::exception& e) { PyEval_RestoreThread(saved); PyErr_SetString(PyExc_ValueError, e.what()); return nullptr; }
  PyEval_RestoreThread(saved);
  auto* relation = PyTuple_New(output.size());
  if (!relation) return nullptr;
  for (std::size_t i = 0; i < output.size(); ++i) {
    auto* row = PyTuple_New(output[i].size());
    if (!row) { Py_DECREF(relation); return nullptr; }
    PyTuple_SET_ITEM(relation, i, row);
    for (std::size_t j = 0; j < output[i].size(); ++j) {
      auto* value = PyLong_FromUnsignedLong(output[i][j]);
      if (!value) { Py_DECREF(relation); return nullptr; }
      PyTuple_SET_ITEM(row, j, value);
    }
  }
  return transaction.Publish(relation);
}

// Admit immutable operation metadata once per local program, rather than
// splitting/validating it again for every continuation-specific transition.
void AdmitSymbolicTransition(SymbolicStackProgram& prepared, PyObject* program) {
  if (prepared.owner == program) return;
  if (prepared.owner) throw std::invalid_argument("local stack program ownership changed");
  SymbolicAttribute choice(program, "choice_program"), semantic(program, "semantic_program"), ordered(program, "ordered_ops");
  SymbolicAttribute choice_ops(choice.value, "ops"), semantic_ops(semantic.value, "ops");
  const auto nc = SymbolicTupleSize(choice_ops.value), ns = SymbolicTupleSize(semantic_ops.value);
  auto* ops = SymbolicTupleSize(ordered.value) ? Py_NewRef(ordered.value) : PySequence_Concat(choice_ops.value, semantic_ops.value);
  if (!ops) throw std::bad_alloc();
  try {
    Py_ssize_t ci = 0, si = 0;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(ops); ++i) {
      auto* op = PyTuple_GET_ITEM(ops, i);
      SymbolicAttribute kind(op, "kind");
      if (!PyUnicode_CheckExact(kind.value)) throw std::invalid_argument("invalid ordered operation kind");
      const bool is_semantic = PyUnicode_CompareWithASCIIString(kind.value, "semantic") == 0;
      auto& index = is_semantic ? si : ci;
      const auto count = is_semantic ? ns : nc;
      auto* expected = is_semantic ? semantic_ops.value : choice_ops.value;
      if (index >= count || PyObject_RichCompareBool(op, PyTuple_GET_ITEM(expected, index++), Py_EQ) != 1)
        throw std::invalid_argument("ordered operations disagree with local transition program");
    }
    if (ci != nc || si != ns) throw std::invalid_argument("ordered operations disagree with local transition program");
    const auto source = SymbolicAttributeInteger(program, "source_core_id", 0, UINT32_MAX);
    const auto target = SymbolicAttributeInteger(program, "target_core_id", 0, UINT32_MAX);
    prepared.source_core = source; prepared.target_core = target;
    prepared.owner = Py_NewRef(program); prepared.choice = Py_NewRef(choice.value);
    prepared.semantic = Py_NewRef(semantic.value); prepared.ordered = ops;
  } catch (...) { Py_DECREF(ops); throw; }
}

PyObject* ApplySymbolicLocalTransitionImpl(PyObject* programs, PyObject* registry,
    PyObject* targets, PyObject* apply_relation, PyObject* types,
    PyObject* state, PyObject* program, bool continuation_only) {
  if (!PyDict_CheckExact(programs) || !PyDict_CheckExact(targets) || !PyCallable_Check(apply_relation) ||
      !PyTuple_CheckExact(types) || PyTuple_GET_SIZE(types) != 2 ||
      !IsCompilerRecordType(PyTuple_GET_ITEM(types, 0)) || !IsCompilerRecordType(PyTuple_GET_ITEM(types, 1))) {
    PyErr_SetString(PyExc_TypeError, "invalid native local transition inputs"); return nullptr;
  }
  PyObject *owner_id = nullptr, *cache_key = nullptr, *relation = nullptr;
  try {
    const auto source_core = SymbolicAttributeInteger(state, "local_core_id", 0, UINT32_MAX);
    const auto continuation = SymbolicAttributeInteger(state, "continuation_id", 0, UINT32_MAX);
    if (source_core != SymbolicAttributeInteger(program, "source_core_id", 0, UINT32_MAX))
      throw std::invalid_argument("local transition program has the wrong source core");
    owner_id = PyLong_FromVoidPtr(program);
    if (!owner_id) throw std::bad_alloc();
    if (!continuation_only) {
      cache_key = Py_BuildValue("OK", owner_id, static_cast<unsigned long long>(continuation));
      if (!cache_key) throw std::bad_alloc();
    }
    auto* cached = continuation_only ? nullptr : PyDict_GetItemWithError(targets, cache_key);
    if (cached) {
      if (SymbolicTupleSize(cached) != 2 || PyTuple_GET_ITEM(cached, 0) != program)
        throw std::invalid_argument("local transition target ownership changed");
      auto* result = Py_NewRef(PyTuple_GET_ITEM(cached, 1));
      Py_DECREF(cache_key); Py_DECREF(owner_id); return result;
    }
    if (PyErr_Occurred()) throw std::invalid_argument("local transition target lookup failed");
    auto* owned = PyDict_GetItemWithError(programs, owner_id);
    if (!owned) {
      if (PyErr_Occurred()) throw std::invalid_argument("local stack program lookup failed");
      SymbolicAttribute pushes(program, "stack_pushes_by_target_atom");
      auto prepared = LowerSymbolicStackProgram(pushes.value);
      AdmitSymbolicTransition(*prepared, program);
      auto* instruction = PublishSymbolicStackProgram(std::move(prepared));
      if (!instruction) throw std::bad_alloc();
      auto* entry = PyTuple_Pack(2, program, instruction); Py_DECREF(instruction);
      if (!entry) throw std::bad_alloc();
      const auto status = PyDict_SetItem(programs, owner_id, entry); Py_DECREF(entry);
      if (status < 0) throw std::bad_alloc();
      owned = PyDict_GetItemWithError(programs, owner_id);
    }
    if (!owned || SymbolicTupleSize(owned) != 2 || PyTuple_GET_ITEM(owned, 0) != program)
      throw std::invalid_argument("local stack program ownership changed");
    auto* instruction = PyTuple_GET_ITEM(owned, 1);
    if (SymbolicTupleSize(instruction) != 2) throw std::invalid_argument("invalid local stack program entry");
    auto* prepared = static_cast<SymbolicStackProgram*>(PyCapsule_GetPointer(PyTuple_GET_ITEM(instruction, 0), kSymbolicStackProgramName));
    if (!prepared) throw std::invalid_argument("invalid local stack program owner");
    AdmitSymbolicTransition(*prepared, program);
    if (continuation_only) {
      if (prepared->continuation_registry && prepared->continuation_registry != registry)
        throw std::invalid_argument("continuation registry ownership changed");
      if (!prepared->continuation_registry) prepared->continuation_registry = Py_NewRef(registry);
      auto known = prepared->continuation_results.find(continuation);
      if (known != prepared->continuation_results.end()) {
        Py_DECREF(owner_id);
        return PyLong_FromUnsignedLong(known->second);
      }
    }
    SymbolicAttribute relations(registry, "continuations_by_core"), ids(registry, "_continuation_ids_by_core"), cores(registry, "cores");
    if (!PyList_CheckExact(relations.value) || !PyList_CheckExact(ids.value) || !PyList_CheckExact(cores.value) ||
        source_core >= PyList_GET_SIZE(relations.value) || prepared->target_core >= PyList_GET_SIZE(relations.value) ||
        prepared->target_core >= PyList_GET_SIZE(ids.value) || prepared->target_core >= PyList_GET_SIZE(cores.value))
      throw std::invalid_argument("local transition core outside registry");
    auto* source_rows = PyList_GET_ITEM(relations.value, source_core);
    if (!PyList_CheckExact(source_rows) || continuation >= PyList_GET_SIZE(source_rows))
      throw std::invalid_argument("local continuation outside registry");
    auto* source_relation = PyList_GET_ITEM(source_rows, continuation);
    if (prepared->identity && static_cast<std::size_t>(SymbolicTupleSize(source_relation)) == prepared->rows.size())
      relation = Py_NewRef(source_relation);
    else relation = PyObject_CallFunctionObjArgs(apply_relation, source_relation, program, nullptr);
    if (!relation) throw std::invalid_argument("native continuation application failed");
    if (relation == Py_None) {
      Py_XDECREF(cache_key); Py_DECREF(owner_id); return relation;
    }
    SymbolicAttribute atoms(PyList_GET_ITEM(cores.value, prepared->target_core), "atoms");
    if (SymbolicTupleSize(relation) != SymbolicTupleSize(atoms.value))
      throw std::invalid_argument("continuation relation does not align with core");
    auto* continuation_ids = PyList_GET_ITEM(ids.value, prepared->target_core);
    auto* target_rows = PyList_GET_ITEM(relations.value, prepared->target_core);
    if (!PyDict_CheckExact(continuation_ids) || !PyList_CheckExact(target_rows))
      throw std::invalid_argument("invalid continuation registry storage");
    auto* known = PyDict_GetItemWithError(continuation_ids, relation);
    if (!known && PyErr_Occurred()) throw std::invalid_argument("continuation lookup failed");
    PyObject* target_id = known ? Py_NewRef(known) : PyLong_FromSsize_t(PyList_GET_SIZE(target_rows));
    if (!target_id) throw std::bad_alloc();
    if (!known) {
      if (PyList_Append(target_rows, relation) < 0) { Py_DECREF(target_id); throw std::bad_alloc(); }
      if (PyDict_SetItem(continuation_ids, relation, target_id) < 0) {
        PySequence_DelItem(target_rows, PyList_GET_SIZE(target_rows)-1);
        Py_DECREF(target_id); throw std::bad_alloc();
      }
    }
    if (continuation_only) {
      const auto id = PyLong_AsUnsignedLong(target_id);
      if (PyErr_Occurred()) { Py_DECREF(target_id); throw std::invalid_argument("invalid target continuation"); }
      try { prepared->continuation_results.emplace(continuation, static_cast<std::uint32_t>(id)); }
      catch (...) { Py_DECREF(target_id); throw; }
      Py_DECREF(relation); Py_DECREF(owner_id);
      return target_id;
    }
    PublishedObject target(PyTuple_GET_ITEM(types, 0));
    target.Set("local_core_id", PyLong_FromUnsignedLong(prepared->target_core));
    target.Set("continuation_id", target_id);
    PublishedObject transition(PyTuple_GET_ITEM(types, 1));
    transition.Set("target", target.Take());
    transition.Set("choice_program", Py_NewRef(prepared->choice));
    transition.Set("semantic_program", Py_NewRef(prepared->semantic));
    transition.Set("ordered_ops", Py_NewRef(prepared->ordered));
    auto* result = transition.Take();
    if (!result) throw std::bad_alloc();
    auto* entry = PyTuple_Pack(2, program, result);
    if (!entry) { Py_DECREF(result); throw std::bad_alloc(); }
    const auto status = PyDict_SetItem(targets, cache_key, entry); Py_DECREF(entry);
    if (status < 0) { Py_DECREF(result); throw std::bad_alloc(); }
    Py_DECREF(relation); Py_DECREF(cache_key); Py_DECREF(owner_id); return result;
  } catch (const std::bad_alloc&) { if (!PyErr_Occurred()) PyErr_NoMemory();
  } catch (const std::exception& e) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); }
  Py_XDECREF(relation); Py_XDECREF(cache_key); Py_XDECREF(owner_id); return nullptr;
}
PyObject* ApplySymbolicLocalTransitionCore(PyObject* args, bool continuation_only) {
  PyObject *state, *program, *programs, *registry, *targets, *apply_relation, *types;
  if (!PyArg_ParseTuple(args, "OOOOOOO", &programs, &registry, &targets, &apply_relation, &types, &state, &program)) return nullptr;
  return ApplySymbolicLocalTransitionImpl(programs, registry, targets, apply_relation,
                                          types, state, program, continuation_only);
}
PyObject* ApplySymbolicLocalTransition(PyObject*, PyObject* args) {
  return ApplySymbolicLocalTransitionCore(args, false);
}
PyObject* ApplySymbolicLocalContinuation(PyObject*, PyObject* args) {
  return ApplySymbolicLocalTransitionCore(args, true);
}

struct SchemaReplayState {
  // 0: schema, 1: leading whitespace, 2: trailing whitespace.
  int phase = 0, ordinary = 0;
  // Borrow immutable engine byte-result nodes, or the transaction-owned
  // initial set. Both outlive replay publication. Only phase/ordinary vary
  // for whitespace edges; there is no reason to clone nested atom/op trees.
  const std::set<SymbolicPair>* pairs = nullptr;
  bool operator<(const SchemaReplayState& b) const {
    if (phase != b.phase) return phase < b.phase;
    if (ordinary != b.ordinary) return ordinary < b.ordinary;
    return *pairs < *b.pairs;
  }
  bool operator==(const SchemaReplayState& b) const {
    return phase == b.phase && ordinary == b.ordinary && (pairs == b.pairs || *pairs == *b.pairs);
  }
};
// A transient lookup index, not an identity/digest. Every candidate collision
// is resolved by exact state equality and IDs still follow discovery order.
std::size_t ReplayPairsHash(const std::set<SymbolicPair>& pairs) {
  std::size_t hash = pairs.size();
  auto add = [&](std::uint64_t value) { hash = (hash ^ value) * 1099511628211ULL; };
  for (const auto& pair : pairs) {
    add(static_cast<std::uint32_t>(pair.atom.pc)); add(pair.atom.depth);
    add(pair.stack); add(pair.atom.ops.size());
    for (const auto& op : pair.atom.ops) { add(op.kind); add(op.spec); add(static_cast<std::uint32_t>(op.field)); }
  }
  return hash;
}
struct SchemaReplayEffect {
  bool commit = true;
  std::vector<std::vector<ChoiceOp>> programs;
  bool operator<(const SchemaReplayEffect& other) const {
    return std::tie(commit, programs) < std::tie(other.commit, other.programs);
  }
};
struct SchemaReplayStep {
  std::int64_t target = -1;
  std::vector<SchemaReplayEffect> effects;
  std::vector<std::array<std::uint32_t, 3>> semantic;
};
struct SchemaReplayPath {
  std::int64_t target = -1;
  std::size_t history = 0;
};
struct SchemaReplayHistory {
  std::size_t parent = 0;
  const SchemaReplayStep* step = nullptr;
};
bool SchemaReplayWhitespace(std::uint8_t byte) {
  return byte == ' ' || byte == '\t' || byte == '\r' || byte == '\n';
}
std::uint32_t RemappedSymbolicSpec(std::uint32_t spec, std::uint32_t offset) {
  if (spec > UINT32_MAX - offset) throw std::overflow_error("symbolic spec remapping overflow");
  return spec + offset;
}
PyObject* PublishReplayEffect(const std::vector<SchemaReplayEffect>& effects, PyObject* types) {
  auto* steps = PyTuple_New(effects.size());
  if (!steps) return nullptr;
  for (std::size_t i = 0; i < effects.size(); ++i) {
    const auto& effect = effects[i];
    auto* programs = PyTuple_New(effect.programs.size());
    if (!programs) { Py_DECREF(steps); return nullptr; }
    for (std::size_t j = 0; j < effect.programs.size(); ++j) {
      PublishedObject program(PyTuple_GET_ITEM(types, 3));
      program.Set("ops", PublishChoiceOps(effect.programs[j], PyTuple_GET_ITEM(types, 0)));
      auto* value = program.Take();
      if (!value) { Py_DECREF(programs); Py_DECREF(steps); return nullptr; }
      PyTuple_SET_ITEM(programs, j, value);
    }
    PublishedObject step(PyTuple_GET_ITEM(types, 4));
    step.Set("programs", programs); step.Set("commit", PyBool_FromLong(effect.commit));
    auto* value = step.Take();
    if (!value) { Py_DECREF(steps); return nullptr; }
    PyTuple_SET_ITEM(steps, i, value);
  }
  PublishedObject result(PyTuple_GET_ITEM(types, 5));
  result.Set("steps", steps); return result.Take();
}
PyObject* PublishReplaySemantic(const std::vector<std::array<std::uint32_t, 3>>& rows, PyObject* type) {
  auto* result = PyTuple_New(rows.size());
  if (!result) return nullptr;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    PublishedObject value(type);
    value.Set("choice_id", PyLong_FromUnsignedLong(rows[i][0]));
    value.Set("alternative_id", PyLong_FromUnsignedLong(rows[i][1]));
    value.Set("occurrence_id", PyLong_FromUnsignedLong(rows[i][2]));
    auto* object = value.Take();
    if (!object) { Py_DECREF(result); return nullptr; }
    PyTuple_SET_ITEM(result, i, object);
  }
  return result;
}
void CheckSymbolicNamespace(PyObject* item, PyObject* expected,
                            PyObject* fp_name = nullptr, PyObject* id_name = nullptr) {
  if (!PyTuple_CheckExact(expected) || PyTuple_GET_SIZE(expected) != 2)
    throw std::invalid_argument("invalid selector namespace");
  SymbolicAttribute fingerprint(item, "component_fingerprint", fp_name),
      local_id(item, "component_local_state_id", id_name);
  const int same_fp = PyObject_RichCompareBool(fingerprint.value, PyTuple_GET_ITEM(expected, 0), Py_EQ);
  const int same_id = same_fp == 1 ? PyObject_RichCompareBool(local_id.value, PyTuple_GET_ITEM(expected, 1), Py_EQ) : 0;
  if (same_fp != 1 || same_id != 1) throw std::invalid_argument("resolution descriptor namespace changed");
}
PyObject* PublishEffectDescriptors(PyObject*, PyObject* args) {
  PyObject *matrix, *tables, *record_type;
  if (!PyArg_ParseTuple(args, "OOO", &matrix, &tables, &record_type)) return nullptr;
  if (!IsCompilerRecordType(record_type)) {
    PyErr_SetString(PyExc_TypeError, "descriptor publication requires a fixed-layout record"); return nullptr;
  }
  Buffer rows;
  if (!AcquireBuffer(matrix, 4, "descriptor IDs", &rows)) return nullptr;
  if (!rows.value.readonly || rows.value.ndim != 2 || rows.value.itemsize != 4) {
    PyErr_SetString(PyExc_ValueError, "descriptor IDs must be immutable uint32 matrix"); return nullptr;
  }
  PyObject* result = nullptr;
  try {
    const auto width = SymbolicTupleSize(tables);
    if (rows.value.shape[1] != width) throw std::invalid_argument("descriptor width differs from namespace table");
    const auto count = rows.value.shape[0];
    const auto* indices = Data<std::uint32_t>(rows);
    const bool absent_default = count &&
        std::find(indices, indices + width, UINT32_MAX) != indices + width;
    PublicationNames<4> names({"effects", "replay_token_id", "component_fingerprint", "component_local_state_id"});
    if (!names.valid()) return nullptr;
    // The namespace is invariant over a whole component's effect table. Prove
    // it once per distinct effect, rather than construct/hash/sort namespaces
    // for every projected descriptor row.
    PyObject* previous = nullptr;
    std::vector<PyObject*> namespaces;
    struct Namespaces { std::vector<PyObject*>& rows; ~Namespaces() { for (auto* p : rows) Py_DECREF(p); } } owners{namespaces};
    namespaces.reserve(width);
    for (Py_ssize_t column = 0; column < width; ++column) {
      auto* table = PyTuple_GET_ITEM(tables, column);
      const auto length = SymbolicTupleSize(table);
      if (!length) {
        if (count == 1 && absent_default) continue;
        throw std::invalid_argument("descriptor namespace has no effects");
      }
      SymbolicAttribute fp(PyTuple_GET_ITEM(table, 0), "component_fingerprint", names[2]);
      SymbolicAttribute id(PyTuple_GET_ITEM(table, 0), "component_local_state_id", names[3]);
      auto* ns = PyTuple_Pack(2, fp.value, id.value);
      if (!ns) throw std::bad_alloc();
      namespaces.push_back(ns);
      if (previous && PyObject_RichCompareBool(previous, ns, Py_LT) != 1)
        throw std::invalid_argument("descriptor namespaces must be sorted and unique");
      previous = ns;
      for (Py_ssize_t i = 0; i < length; ++i)
        CheckSymbolicNamespace(PyTuple_GET_ITEM(table, i), ns, names[2], names[3]);
    }
    result = PyTuple_New(count);
    if (!result) throw std::bad_alloc();
    for (Py_ssize_t row = 0; row < count; ++row) {
      const auto effect_width = row == 0 && absent_default ? 0 : width;
      auto* effects = PyTuple_New(effect_width);
      if (!effects) throw std::bad_alloc();
      PublishedObject descriptor(record_type);
      descriptor.Set(names[0], effects);
      descriptor.Set(names[1], Py_NewRef(Py_None));
      auto* value = descriptor.Take();
      if (!value) { Py_DECREF(result); return nullptr; }
      PyTuple_SET_ITEM(result, row, value);
      for (Py_ssize_t column = 0; column < effect_width; ++column) {
        const auto index = indices[row * width + column];
        auto* table = PyTuple_GET_ITEM(tables, column);
        if (index >= static_cast<std::size_t>(PyTuple_GET_SIZE(table)))
          throw std::invalid_argument("descriptor effect ID outside namespace table");
        PyTuple_SET_ITEM(effects, column, Py_NewRef(PyTuple_GET_ITEM(table, index)));
      }
    }
    return result;
  } catch (const std::bad_alloc&) { Py_XDECREF(result); return PyErr_NoMemory();
  } catch (const std::exception& e) { Py_XDECREF(result); if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); return nullptr; }
}
PyObject* CollectEffectNamespaces(PyObject*, PyObject* args) {
  PyObject *descriptors, *descriptor_type, *effect_type;
  if (!PyArg_ParseTuple(args, "OOO", &descriptors, &descriptor_type, &effect_type)) return nullptr;
  if (!PyTuple_CheckExact(descriptors) || !PyType_Check(descriptor_type) || !PyType_Check(effect_type))
    Py_RETURN_NONE;
  PublicationNames<3> names({"effects", "component_fingerprint", "component_local_state_id"});
  if (!names.valid()) return nullptr;
  PyObject* namespaces = PySet_New(nullptr);
  if (!namespaces) return nullptr;
  PyObject* ordered = nullptr;
  try {
    // Each immutable effect can occur in many descriptor rows. Inspect its
    // namespace only once; do not recreate a tuple/property call per cell.
    std::unordered_set<PyObject*> seen;
    for (Py_ssize_t row = 0; row < PyTuple_GET_SIZE(descriptors); ++row) {
      auto* descriptor = PyTuple_GET_ITEM(descriptors, row);
      if (Py_TYPE(descriptor) != reinterpret_cast<PyTypeObject*>(descriptor_type)) {
        Py_DECREF(namespaces); Py_RETURN_NONE;
      }
      SymbolicAttribute effects(descriptor, "effects", names[0]);
      if (!PyTuple_CheckExact(effects.value)) { Py_DECREF(namespaces); Py_RETURN_NONE; }
      for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(effects.value); ++i) {
        auto* effect = PyTuple_GET_ITEM(effects.value, i);
        if (Py_TYPE(effect) != reinterpret_cast<PyTypeObject*>(effect_type)) {
          Py_DECREF(namespaces); Py_RETURN_NONE;
        }
        if (!seen.insert(effect).second) continue;
        SymbolicAttribute fp(effect, "component_fingerprint", names[1]);
        SymbolicAttribute id(effect, "component_local_state_id", names[2]);
        auto* key = PyTuple_Pack(2, fp.value, id.value);
        if (!key) throw std::bad_alloc();
        const auto status = PySet_Add(namespaces, key);
        Py_DECREF(key);
        if (status < 0) throw std::invalid_argument("invalid effect namespace");
      }
    }
    ordered = PySequence_List(namespaces);
    if (!ordered) throw std::bad_alloc();
    if (PyList_Sort(ordered) < 0) throw std::invalid_argument("incomparable effect namespaces");
    auto* result = PyList_AsTuple(ordered);
    Py_DECREF(ordered); Py_DECREF(namespaces);
    return result;
  } catch (const std::bad_alloc&) {
    Py_XDECREF(ordered); Py_DECREF(namespaces); return PyErr_NoMemory();
  } catch (const std::exception& error) {
    Py_XDECREF(ordered); Py_DECREF(namespaces);
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, error.what());
    return nullptr;
  }
}

PyObject* ExtractSchemaSelectors(PyObject*, PyObject* args) {
  PyObject *descriptors, *namespaces, *slots, *finite_type, *schema_type, *rejected, *residual, *residual_error;
  PyObject* stable_type = nullptr;
  Py_ssize_t ordinary_slot;
  if (!PyArg_ParseTuple(args, "OOOnOOOOO|O", &descriptors, &namespaces, &slots, &ordinary_slot,
                       &finite_type, &schema_type, &rejected, &residual, &residual_error, &stable_type)) return nullptr;
  if (!PyType_Check(finite_type) || !PyType_Check(schema_type) || !PyExceptionClass_Check(residual_error)) {
    PyErr_SetString(PyExc_TypeError, "invalid selector record types"); return nullptr;
  }
  PyObject* result = nullptr;
  try {
    const auto n = SymbolicTupleSize(descriptors), namespace_count = SymbolicTupleSize(namespaces);
    const auto schema_count = SymbolicTupleSize(slots);
    PublicationNames<5> names({"effects", "effect", "outcome", "component_fingerprint", "component_local_state_id"});
    if (!names.valid()) return nullptr;
    if (ordinary_slot < 0 || ordinary_slot >= namespace_count)
      throw std::invalid_argument("ordinary selector slot outside namespace");
    if (stable_type && !PyType_Check(stable_type)) throw std::invalid_argument("invalid stable effect type");
    std::vector<std::pair<Py_ssize_t, PyObject*>> coordinates;
    coordinates.reserve(schema_count);
    for (Py_ssize_t j = 0; j < schema_count; ++j) {
      auto* coordinate = PyTuple_GET_ITEM(slots, j);
      if (SymbolicTupleSize(coordinate) != 3) throw std::invalid_argument("invalid schema selector coordinate");
      coordinates.emplace_back(SymbolicInteger(PyTuple_GET_ITEM(coordinate, 1), 0, namespace_count - 1),
                               PyTuple_GET_ITEM(coordinate, 2));
    }
    // StableLocalEffect is an immutable shared cell, not one new cell per
    // descriptor. Validate it once per column in this transaction; retain the
    // general attribute/protocol path for foreign record types.
    std::vector<std::unordered_set<PyObject*>> checked(schema_count + 1);
    std::vector<schema_selector::Owned> checked_owners;
    auto check = [&](PyObject* item, PyObject* expected, std::size_t column) {
      if (stable_type && Py_TYPE(item) == reinterpret_cast<PyTypeObject*>(stable_type)) {
        if (!checked[column].insert(item).second) return;
        // Foreign descriptors may return temporary effects tuples. The memo
        // must own each cell so a reused address cannot skip validation.
        schema_selector::Owned owner(Py_NewRef(item));
        checked_owners.push_back(std::move(owner));
      }
      CheckSymbolicNamespace(item, expected, names[3], names[4]);
    };
    result = PyTuple_New(n);
    if (!result) return nullptr;
    for (Py_ssize_t i = 0; i < n; ++i) {
      SymbolicAttribute effects(PyTuple_GET_ITEM(descriptors, i), "effects", names[0]);
      if (SymbolicTupleSize(effects.value) != namespace_count)
        throw std::invalid_argument("resolution descriptor namespace cardinality changed");
      auto* ordinary = PyTuple_GET_ITEM(effects.value, ordinary_slot);
      check(ordinary, PyTuple_GET_ITEM(namespaces, ordinary_slot), schema_count);
      SymbolicAttribute finite(ordinary, "effect", names[1]);
      if (!PyObject_TypeCheck(finite.value, reinterpret_cast<PyTypeObject*>(finite_type))) {
        PyErr_SetString(PyExc_TypeError, "finite component received a non-finite effect"); throw std::invalid_argument("finite type");
      }
      SymbolicAttribute target(finite.value, "outcome", names[2]);
      if (target.value == rejected) { PyTuple_SET_ITEM(result, i, Py_NewRef(Py_None)); continue; }
      if (target.value == residual) {
        PyErr_SetString(residual_error, "token crosses a Kimi protocol-component boundary");
        throw std::invalid_argument("finite residual");
      }
      SymbolicInteger(target.value, 0, UINT32_MAX);
      auto* row = PyTuple_New(2);
      if (!row) throw std::bad_alloc();
      PyTuple_SET_ITEM(result, i, row);
      PyTuple_SET_ITEM(row, 0, Py_NewRef(target.value));
      auto* refs = PyTuple_New(schema_count);
      if (!refs) throw std::bad_alloc();
      PyTuple_SET_ITEM(row, 1, refs);
      for (Py_ssize_t j = 0; j < schema_count; ++j) {
        const auto index = coordinates[j].first;
        auto* item = PyTuple_GET_ITEM(effects.value, index);
        check(item, coordinates[j].second, j);
        SymbolicAttribute effect(item, "effect", names[1]);
        if (!PyObject_TypeCheck(effect.value, reinterpret_cast<PyTypeObject*>(schema_type))) {
          PyErr_SetString(PyExc_TypeError, "schema component received a non-schema effect"); throw std::invalid_argument("schema type");
        }
        PyTuple_SET_ITEM(refs, j, Py_NewRef(effect.value));
      }
    }
    return result;
  } catch (const std::bad_alloc&) { Py_XDECREF(result); return PyErr_NoMemory();
  } catch (const std::exception& e) { Py_XDECREF(result); if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); return nullptr; }
}

struct SemanticPublicationMemo {
  std::unordered_map<PyObject*, PyObject*> rows;
  std::vector<std::array<std::uint32_t, 3>> alternatives;
  std::unordered_map<std::uint32_t, std::uint32_t> occurrences;
  ~SemanticPublicationMemo() {
    for (const auto& row : rows) { Py_DECREF(row.first); Py_DECREF(row.second); }
  }
  PyObject* Normalize(PyObject* semantic, PyObject* type) {
    const auto known = rows.find(semantic);
    if (known != rows.end()) return Py_NewRef(known->second);
    const auto count = SymbolicTupleSize(semantic);
    if (static_cast<std::uint64_t>(count) > UINT32_MAX)
      throw std::overflow_error("too many semantic occurrences");
    alternatives.clear(); alternatives.reserve(count); occurrences.clear();
    bool canonical = true;
    for (Py_ssize_t j = 0; j < count; ++j) {
      auto* item = PyTuple_GET_ITEM(semantic, j);
      SymbolicAttribute choice(item, "choice_id"), alternative(item, "alternative_id");
      const auto id = static_cast<std::uint32_t>(SymbolicInteger(choice.value, 0, UINT32_MAX));
      const auto occurrence = count == 1 ? 0 : occurrences[id]++;
      alternatives.push_back({id, static_cast<std::uint32_t>(SymbolicInteger(alternative.value, 0, UINT32_MAX)), occurrence});
      if (Py_TYPE(item) != reinterpret_cast<PyTypeObject*>(type)) canonical = false;
      else {
        SymbolicAttribute current(item, "occurrence_id");
        int overflow = 0;
        if (!PyLong_CheckExact(current.value) ||
            PyLong_AsLongLongAndOverflow(current.value, &overflow) != occurrence || overflow)
          canonical = false;
      }
    }
    auto* value = canonical ? Py_NewRef(semantic) : PublishReplaySemantic(alternatives, type);
    if (!value) return nullptr;
    try { rows.emplace(semantic, value); Py_INCREF(semantic); }
    catch (...) { Py_DECREF(value); throw; }
    return Py_NewRef(value);
  }
};

// Construction-workspace labels only: kind/index is immutable and independent
// of source state. Own once instead of allocating a record for every edge.
struct TransitionLabelOwner {
  PyObject* type;
  PyObject* kinds[2];
  std::vector<PyObject*> ordinary;
  std::unordered_map<std::int64_t, PyObject*> special;
  explicit TransitionLabelOwner(PyObject* label_type) : type(Py_NewRef(label_type)),
      kinds{PyUnicode_InternFromString("ordinary"), PyUnicode_InternFromString("special")} {}
  ~TransitionLabelOwner() {
    for (auto* value : ordinary) Py_XDECREF(value);
    for (const auto& row : special) Py_DECREF(row.second);
    Py_DECREF(type); Py_XDECREF(kinds[0]); Py_XDECREF(kinds[1]);
  }
  PyObject* Get(bool atomic, std::int64_t index) {
    if (index < 0) throw std::invalid_argument("negative transition label");
    if (atomic) {
      const auto it = special.find(index);
      if (it != special.end()) return it->second;
    } else {
      if (static_cast<std::uint64_t>(index) >= ordinary.max_size())
        throw std::overflow_error("too many ordinary labels");
      if (static_cast<std::size_t>(index) >= ordinary.size()) ordinary.resize(index + 1, nullptr);
      if (ordinary[index]) return ordinary[index];
    }
    PublishedObject label(type);
    label.Set("kind", Py_NewRef(kinds[atomic])); label.Set("value", PyLong_FromLongLong(index));
    auto* value = label.Take();
    if (!value) throw std::bad_alloc();
    if (atomic) {
      try { special.emplace(index, value); } catch (...) { Py_DECREF(value); throw; }
    } else ordinary[index] = value;
    return value;
  }
};
constexpr const char* kTransitionLabelOwner = "dconstrain._core.cold_transition_labels";
PyObject* CreateTransitionLabelOwner(PyObject*, PyObject* type) {
  if (!IsCompilerRecordType(type)) {
    PyErr_SetString(PyExc_TypeError, "labels require fixed-layout records"); return nullptr;
  }
  try {
    auto owner = std::make_unique<TransitionLabelOwner>(type);
    if (!owner->kinds[0] || !owner->kinds[1]) return nullptr;
    auto* capsule = PyCapsule_New(owner.get(), kTransitionLabelOwner, [](PyObject* object) {
      delete static_cast<TransitionLabelOwner*>(PyCapsule_GetPointer(object, kTransitionLabelOwner));
    });
    if (capsule) owner.release();
    return capsule;
  } catch (const std::bad_alloc&) { return PyErr_NoMemory(); }
}

PyObject* PublishTokenTransition(PyObject* kind, PyObject* label, PyObject* target,
                                PyObject* effect, PyObject* semantic,
                                PyObject* label_type, PyObject* semantic_type,
                                SemanticPublicationMemo& memo, PyObject* shared_label = nullptr) {
  auto* semantic_value = memo.Normalize(semantic, semantic_type);
  if (!semantic_value) return nullptr;
  PyObject* label_value;
  if (shared_label) label_value = Py_NewRef(shared_label);
  else {
    PublishedObject published_label(label_type);
    published_label.Set("kind", Py_NewRef(kind)); published_label.Set("value", Py_NewRef(label));
    label_value = published_label.Take();
  }
  if (!label_value || !semantic_value) {
    Py_XDECREF(label_value); Py_XDECREF(semantic_value); return nullptr;
  }
  auto* value = PyTuple_Pack(4, label_value, target, effect, semantic_value);
  Py_DECREF(label_value); Py_DECREF(semantic_value); return value;
}
PyObject* PublishTokenTransitions(PyObject*, PyObject* args) {
  PyObject *rows_object, *label_type, *semantic_type;
  if (!PyArg_ParseTuple(args, "OOO", &rows_object, &label_type, &semantic_type)) return nullptr;
  if (!IsCompilerRecordType(label_type) || !IsCompilerRecordType(semantic_type)) {
    PyErr_SetString(PyExc_TypeError, "transition publication requires fixed-layout records"); return nullptr;
  }
  if (!PyList_CheckExact(rows_object) && !PyTuple_CheckExact(rows_object)) {
    PyErr_SetString(PyExc_TypeError, "transition rows must be a list or tuple"); return nullptr;
  }
  const auto n = PySequence_Size(rows_object);
  auto* result = PyTuple_New(n);
  if (!result) return nullptr;
  try {
    SemanticPublicationMemo memo;
    for (Py_ssize_t i = 0; i < n; ++i) {
      auto* row = PyList_CheckExact(rows_object) ? PyList_GET_ITEM(rows_object, i) : PyTuple_GET_ITEM(rows_object, i);
      if (!PyTuple_CheckExact(row) || PyTuple_GET_SIZE(row) != 4)
        throw std::invalid_argument("invalid transition record");
      auto* label = PyTuple_GET_ITEM(row, 0);
      if (!PyTuple_CheckExact(label) || PyTuple_GET_SIZE(label) != 2)
        throw std::invalid_argument("invalid transition label");
      auto* kind = PyTuple_GET_ITEM(label, 0);
      if (!PyUnicode_CheckExact(kind) || (PyUnicode_CompareWithASCIIString(kind, "ordinary") != 0 &&
                                        PyUnicode_CompareWithASCIIString(kind, "special") != 0))
        throw std::invalid_argument("invalid transition label kind");
      SymbolicInteger(PyTuple_GET_ITEM(label, 1), 0, INT64_MAX);
      auto* value = PublishTokenTransition(kind, PyTuple_GET_ITEM(label, 1), PyTuple_GET_ITEM(row, 1),
          PyTuple_GET_ITEM(row, 2), PyTuple_GET_ITEM(row, 3), label_type, semantic_type, memo);
      if (!value) { Py_DECREF(result); return nullptr; }
      PyTuple_SET_ITEM(result, i, value);
    }
  } catch (const std::bad_alloc&) { Py_DECREF(result); return PyErr_NoMemory();
  } catch (const std::exception& e) { Py_DECREF(result); if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); return nullptr; }
  return result;
}

PyObject* PublishResolvedTransitions(PyObject*, PyObject* args) {
  PyObject *ordinary, *replay_ids, *replayed, *special, *label_type, *semantic_type, *owner_object = Py_None;
  if (!PyArg_ParseTuple(args, "OOOOOO|O", &ordinary, &replay_ids, &replayed, &special, &label_type, &semantic_type, &owner_object)) return nullptr;
  if (!IsCompilerRecordType(label_type) || !IsCompilerRecordType(semantic_type) || !PyDict_CheckExact(replayed)) {
    PyErr_SetString(PyExc_TypeError, "invalid resolved transition publication inputs"); return nullptr;
  }
  auto* owner = owner_object == Py_None ? nullptr : static_cast<TransitionLabelOwner*>(
      PyCapsule_GetPointer(owner_object, kTransitionLabelOwner));
  if (owner_object != Py_None && !owner) return nullptr;
  if (owner && owner->type != label_type) {
    PyErr_SetString(PyExc_ValueError, "transition label owner type differs"); return nullptr;
  }
  PyObject *result = nullptr, *ordinary_kind = nullptr, *special_kind = nullptr;
  Buffer packed_replay;
  const bool packed = PyMemoryView_Check(replay_ids);
  const auto* replay_view = packed ? PyMemoryView_GET_BUFFER(replay_ids) : nullptr;
  // PyBUF_CONTIG_RO intentionally omits format metadata from the acquired
  // export. Check the memoryview's original format, not that export's null
  // format pointer, before retaining its contiguous data owner.
  if (packed && (replay_view->ndim != 1 || replay_view->itemsize != 4 ||
                 !replay_view->format || std::strcmp(replay_view->format, "I") != 0 ||
                 !AcquireBuffer(replay_ids, 4, "replay IDs", &packed_replay))) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "replay IDs must be contiguous uint32");
    return nullptr;
  }
  try {
    SemanticPublicationMemo memo;
    const auto n = SymbolicTupleSize(ordinary), r = packed ? static_cast<Py_ssize_t>(Size<std::uint32_t>(packed_replay)) : SymbolicTupleSize(replay_ids), s = SymbolicTupleSize(special);
    std::vector<std::pair<Py_ssize_t, PyObject*>> outcomes;
    Py_ssize_t count = s;
    for (Py_ssize_t i = 0; i < n; ++i) count += PyTuple_GET_ITEM(ordinary, i) != Py_None;
    for (Py_ssize_t i = 0; i < r; ++i) {
      auto* token = packed ? PyLong_FromUnsignedLong(Data<std::uint32_t>(packed_replay)[i]) : Py_NewRef(PyTuple_GET_ITEM(replay_ids, i));
      if (!token) throw std::bad_alloc();
      auto* outcome = PyDict_GetItemWithError(replayed, token);
      Py_DECREF(token);
      if (!outcome) throw std::invalid_argument("replay outcome is missing");
      if (outcome != Py_None) { outcomes.emplace_back(n+i, outcome); ++count; }
    }
    result = PyTuple_New(count);
    ordinary_kind = PyUnicode_InternFromString("ordinary"); special_kind = PyUnicode_InternFromString("special");
    if (!result || !ordinary_kind || !special_kind) throw std::bad_alloc();
    Py_ssize_t position = 0;
    auto emit = [&](PyObject* kind, Py_ssize_t index, PyObject* transition) {
      if (transition == Py_None) return;
      SymbolicAttribute target(transition, "target"), effect(transition, "choice_effect"), semantic(transition, "semantic_alternatives");
      auto* shared_label = owner ? owner->Get(false, index) : nullptr;
      auto* label = shared_label ? Py_NewRef(Py_None) : PyLong_FromSsize_t(index);
      if (!label) throw std::bad_alloc();
      PyObject* value;
      try { value = PublishTokenTransition(kind, label, target.value, effect.value, semantic.value, label_type, semantic_type, memo, shared_label); }
      catch (...) { Py_DECREF(label); throw; }
      Py_DECREF(label);
      if (!value) throw std::bad_alloc();
      PyTuple_SET_ITEM(result, position++, value);
    };
    for (Py_ssize_t i = 0; i < n; ++i) emit(ordinary_kind, i, PyTuple_GET_ITEM(ordinary, i));
    for (const auto& outcome : outcomes) emit(ordinary_kind, outcome.first, outcome.second);
    for (Py_ssize_t i = 0; i < s; ++i) {
      auto* row = PyTuple_GET_ITEM(special, i);
      if (SymbolicTupleSize(row) != 4) throw std::invalid_argument("invalid special transition");
      auto* label = PyTuple_GET_ITEM(row, 0);
      const auto label_index = SymbolicInteger(label, 0, INT64_MAX);
      auto* shared_label = owner ? owner->Get(true, label_index) : nullptr;
      auto* value = PublishTokenTransition(special_kind, label, PyTuple_GET_ITEM(row, 1),
          PyTuple_GET_ITEM(row, 2), PyTuple_GET_ITEM(row, 3), label_type, semantic_type, memo, shared_label);
      if (!value) throw std::bad_alloc();
      PyTuple_SET_ITEM(result, position++, value);
    }
    Py_DECREF(ordinary_kind); Py_DECREF(special_kind); return result;
  } catch (const std::bad_alloc&) { if (!PyErr_Occurred()) PyErr_NoMemory();
  } catch (const std::exception& e) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); }
  Py_XDECREF(result); Py_XDECREF(ordinary_kind); Py_XDECREF(special_kind); return nullptr;
}

PyObject* UniqueFrontierTargets(PyObject*, PyObject* args) {
  PyObject *rows, *state_type;
  if (!PyArg_ParseTuple(args, "OO", &rows, &state_type)) return nullptr;
  if (!PyTuple_CheckExact(rows)) {
    PyErr_SetString(PyExc_TypeError, "frontier requires final transition tuple"); return nullptr;
  }
  struct CanonicalObjects {
    PyObject* values = PyDict_New();
    std::unordered_map<PyObject*, std::uint32_t> by_identity;
    ~CanonicalObjects() { Py_XDECREF(values); }
    std::uint32_t Index(PyObject* value) {
      const auto known = by_identity.find(value);
      if (known != by_identity.end()) return known->second;
      auto* item = PyDict_GetItemWithError(values, value);
      std::uint32_t index;
      if (item) index = static_cast<std::uint32_t>(PyLong_AsUnsignedLong(item));
      else {
        if (PyErr_Occurred()) throw std::invalid_argument("frontier identity lookup failed");
        const auto size = PyDict_Size(values);
        if (static_cast<std::uint64_t>(size) >= UINT32_MAX) throw std::overflow_error("too many frontier identities");
        index = static_cast<std::uint32_t>(size);
        auto* ordinal = PyLong_FromUnsignedLong(index);
        if (!ordinal) throw std::bad_alloc();
        const auto rc = PyDict_SetItem(values, value, ordinal);
        Py_DECREF(ordinal);
        if (rc < 0) throw std::invalid_argument("frontier identity insertion failed");
      }
      by_identity.emplace(value, index); return index;
    }
  } effects;
  if (!effects.values) return nullptr;
  try {
    std::unordered_map<std::uint64_t, std::uint32_t> targets;
    std::unordered_map<PyObject*, std::uint32_t> target_identity;
    std::unordered_set<std::uint64_t> seen;
    std::vector<std::pair<PyObject*, PyObject*>> unique;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(rows); ++i) {
      auto* row = PyTuple_GET_ITEM(rows, i);
      if (SymbolicTupleSize(row) != 4) throw std::invalid_argument("invalid frontier transition");
      auto* target = PyTuple_GET_ITEM(row, 1);
      auto* effect = PyTuple_GET_ITEM(row, 2);
      if (reinterpret_cast<PyObject*>(Py_TYPE(target)) != state_type) Py_RETURN_NONE;
      std::uint32_t target_id;
      const auto known_target = target_identity.find(target);
      if (known_target != target_identity.end()) target_id = known_target->second;
      else {
        SymbolicAttribute core(target, "local_core_id"), continuation(target, "continuation_id");
        const auto coordinate = (static_cast<std::uint64_t>(SymbolicInteger(core.value, 0, UINT32_MAX)) << 32)
            | static_cast<std::uint32_t>(SymbolicInteger(continuation.value, 0, UINT32_MAX));
        if (targets.size() >= UINT32_MAX) throw std::overflow_error("too many frontier coordinates");
        target_id = targets.emplace(coordinate, targets.size()).first->second;
        target_identity.emplace(target, target_id);
      }
      std::uint32_t effect_id;
      const auto known = effects.by_identity.find(effect);
      if (known != effects.by_identity.end()) effect_id = known->second;
      else {
        SymbolicAttribute steps(effect, "steps");
        if (SymbolicTupleSize(steps.value)) effect_id = effects.Index(effect);
        else { effect_id = UINT32_MAX; effects.by_identity.emplace(effect, effect_id); }
      }
      if (seen.insert((static_cast<std::uint64_t>(target_id) << 32) | effect_id).second)
        unique.emplace_back(target, effect);
    }
    auto* result = PyTuple_New(unique.size());
    if (!result) return nullptr;
    for (std::size_t i = 0; i < unique.size(); ++i) {
      auto* row = PyTuple_Pack(2, unique[i].first, unique[i].second);
      if (!row) { Py_DECREF(result); return nullptr; }
      PyTuple_SET_ITEM(result, i, row);
    }
    return result;
  } catch (const std::bad_alloc&) { return PyErr_NoMemory();
  } catch (const std::exception& e) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); return nullptr; }
}

// One residual membership, one GIL-free transaction. The shared symbolic
// engine is the authority: this is not a second schema parser or a callback
// trampoline. Ordinary DFA, whitespace phases, completion guards and semantic
// occurrence numbering run here along with the byte-prefix walk.
struct SchemaReplayPieces {
  struct Piece { const char* data; std::size_t size, lcp; };
  std::vector<Piece> pieces;
  PyObject* owner = nullptr;
  ~SchemaReplayPieces() { Py_XDECREF(owner); }
};
constexpr const char* kSchemaReplayPiecesName = "dconstrain._core.SchemaReplayPieces";
void ReadSchemaReplayPieces(PyObject* entries, PyObject* lcps, SchemaReplayPieces& result) {
  if (!PyTuple_CheckExact(entries) || !PyTuple_CheckExact(lcps) ||
      PyTuple_GET_SIZE(entries) != PyTuple_GET_SIZE(lcps))
    throw std::invalid_argument("invalid replay plan columns");
  auto& pieces = result.pieces;
  pieces.reserve(PyTuple_GET_SIZE(entries));
  for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(entries); ++i) {
    auto* entry = PyTuple_GET_ITEM(entries, i);
    if (!PyTuple_CheckExact(entry) || PyTuple_GET_SIZE(entry) != 2 ||
        !PyBytes_CheckExact(PyTuple_GET_ITEM(entry, 0))) throw std::invalid_argument("invalid replay token entry");
    auto* bytes = PyTuple_GET_ITEM(entry, 0);
    const auto lcp = SymbolicInteger(PyTuple_GET_ITEM(lcps, i), 0, PY_SSIZE_T_MAX);
    const auto size = static_cast<std::size_t>(PyBytes_GET_SIZE(bytes));
    if (static_cast<std::uint64_t>(lcp) > size || (i == 0 && lcp) ||
        (i && (static_cast<std::uint64_t>(lcp) > pieces.back().size ||
         std::memcmp(pieces.back().data, PyBytes_AS_STRING(bytes), lcp))))
      throw std::invalid_argument("invalid replay common prefix");
    pieces.push_back({PyBytes_AS_STRING(bytes), size, static_cast<std::size_t>(lcp)});
  }
  result.owner = Py_NewRef(entries);
}
void DeleteSchemaReplayPieces(PyObject* capsule) {
  delete static_cast<SchemaReplayPieces*>(PyCapsule_GetPointer(capsule, kSchemaReplayPiecesName));
}
PyObject* CreateSchemaReplayPieces(PyObject*, PyObject* args) {
  PyObject *entries, *lcps;
  if (!PyArg_ParseTuple(args, "OO", &entries, &lcps)) return nullptr;
  try {
    auto input = std::make_unique<SchemaReplayPieces>();
    ReadSchemaReplayPieces(entries, lcps, *input);
    auto* capsule = PyCapsule_New(input.get(), kSchemaReplayPiecesName, DeleteSchemaReplayPieces);
    if (capsule) input.release();
    return capsule;
  } catch (const std::bad_alloc&) { return PyErr_NoMemory();
  } catch (const std::exception& e) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); return nullptr; }
}

PyObject* ReplaySymbolicSchema(PyObject*, PyObject* args) {
  PyObject *engine_object, *pairs_object, *ordinary_object, *entries, *lcps, *types;
  unsigned int spec_offset, semantic_offset;
  int ordinary_start, phase;
  if (!PyArg_ParseTuple(args, "OOOiiIIOOO", &engine_object, &pairs_object, &ordinary_object, &ordinary_start, &phase, &spec_offset, &semantic_offset,
      &entries, &lcps, &types)) return nullptr;
  auto* engine = static_cast<SymbolicSchemaEngine*>(PyCapsule_GetPointer(engine_object, kSymbolicEngineName));
  if (!engine) return nullptr;
  const auto* source = GetSymbolicPairs(pairs_object, *engine);
  if (!source) return nullptr;
  Buffer ordinary;
  if (!AcquireBuffer(ordinary_object, 4, "ordinary DFA", &ordinary)) return nullptr;
  if (!ordinary.value.readonly ||
      phase < 0 || phase > 2 || Size<std::int32_t>(ordinary) % 256 || ordinary_start < 0 ||
      static_cast<std::size_t>(ordinary_start) >= Size<std::int32_t>(ordinary) / 256 ||
      !PyTuple_CheckExact(types) || PyTuple_GET_SIZE(types) != 7) {
    PyErr_SetString(PyExc_ValueError, "invalid native schema replay inputs"); return nullptr;
  }
  for (Py_ssize_t i = 0; i < 7; ++i) if (!IsCompilerRecordType(PyTuple_GET_ITEM(types, i))) {
    PyErr_SetString(PyExc_TypeError, "replay publication requires fixed-layout records"); return nullptr;
  }
  SchemaReplayPieces temporary;
  const SchemaReplayPieces* prepared = &temporary;
  try {
    if (PyCapsule_CheckExact(lcps)) {
      prepared = static_cast<SchemaReplayPieces*>(PyCapsule_GetPointer(lcps, kSchemaReplayPiecesName));
      if (!prepared) return nullptr;
      if (prepared->owner != entries) throw std::invalid_argument("prepared replay plan belongs to different token entries");
    } else ReadSchemaReplayPieces(entries, lcps, temporary);
  } catch (const std::bad_alloc&) { return PyErr_NoMemory();
  } catch (const std::exception& e) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); return nullptr; }
  const auto& pieces = prepared->pieces;
  std::set<SymbolicPair> initial_pairs;
  std::vector<SchemaReplayState> states;
  std::vector<std::size_t> state_pair_hashes;
  std::vector<SchemaReplayPath> outcomes;
  std::vector<SchemaReplayStep> final_histories;
  std::vector<std::size_t> outcome_history_ids;
  // Unordered-map nodes stay stable across rehash until final publication; prefix histories borrow
  // their effects, instead of copying the full accumulated program per byte.
  std::unordered_map<std::uint64_t, SchemaReplayStep> edges;
  std::vector<SchemaReplayHistory> histories(1);
  SymbolicStackTransaction transaction(*engine);
  if (!transaction.admitted) return nullptr;
  auto* saved = PyEval_SaveThread();
  try {
    initial_pairs.insert(source->rows.begin(), source->rows.end());
    if (initial_pairs.empty()) throw std::invalid_argument("empty replay source");
    SchemaReplayState initial{phase, ordinary_start, &initial_pairs};
    std::unordered_map<std::size_t, std::vector<std::int64_t>> state_ids;
    std::unordered_map<const std::set<SymbolicPair>*, std::size_t> pair_hashes;
    auto intern = [&](SchemaReplayState target) {
      auto known_hash = pair_hashes.find(target.pairs);
      const auto pair_hash = known_hash == pair_hashes.end() ?
          pair_hashes.emplace(target.pairs, ReplayPairsHash(*target.pairs)).first->second : known_hash->second;
      const auto hash = ((pair_hash ^ target.phase) * 1099511628211ULL) ^ target.ordinary;
      auto& candidates = state_ids[hash];
      for (auto id : candidates) if (states[id] == target) return id;
      if (states.size() > (UINT64_MAX >> 8)) throw std::overflow_error("too many replay states");
      const auto id = static_cast<std::int64_t>(states.size());
      states.push_back(std::move(target)); state_pair_hashes.push_back(pair_hash);
      candidates.push_back(id); return id;
    };
    intern(std::move(initial));
    const auto* dfa = Data<std::int32_t>(ordinary);
    const auto dfa_states = Size<std::int32_t>(ordinary) / 256;
    auto step = [&](std::int64_t source, std::uint8_t byte) -> const SchemaReplayStep& {
      const auto key = (static_cast<std::uint64_t>(source) << 8) | byte;
      auto known = edges.find(key);
      if (known != edges.end()) return known->second;
      SchemaReplayStep result;
      const auto& source_state = states[source];
      if (source_state.phase == 2 && !SchemaReplayWhitespace(byte)) return edges.emplace(key, result).first->second;
      const auto next = dfa[static_cast<std::size_t>(source_state.ordinary) * 256 + byte];
      if (next == -1) return edges.emplace(key, result).first->second;
      if (next < 0 || static_cast<std::size_t>(next) >= dfa_states) throw std::invalid_argument("ordinary DFA target outside table");
      // Copy only scalar state and an immutable ready-set reference before
      // interning: vector growth must not invalidate the source reference.
      auto target = source_state;
      target.ordinary = next;
      if (target.phase == 0 || (target.phase == 1 && !SchemaReplayWhitespace(byte))) {
        const auto& transition = engine->Transition(*target.pairs, byte);
        if (!transition.ready.empty()) {
          target.pairs = &transition.ready; target.phase = 0;
          std::vector<ChoiceOp> ops;
          std::map<std::uint32_t, std::uint32_t> occurrences;
          for (auto op : transition.common) {
            if (op.kind == 4) {
              if (op.field < 0) throw std::invalid_argument("negative semantic alternative");
              result.semantic.push_back({RemappedSymbolicSpec(op.spec, semantic_offset),
                  static_cast<std::uint32_t>(op.field), occurrences[op.spec]++});
            } else { op.spec = RemappedSymbolicSpec(op.spec, spec_offset); ops.push_back(op); }
          }
          if (!ops.empty()) result.effects.push_back({true, {std::move(ops)}});
        } else if (target.phase == 0 && SchemaReplayWhitespace(byte)) { target.phase = 2;
        } else return edges.emplace(key, result).first->second;
      }
      if (target.phase == 2) {
        std::set<std::vector<ChoiceOp>> guards;
        for (const auto& pair : *target.pairs) if (pair.atom.pc == engine->program->complete_pc) {
          std::vector<ChoiceOp> ops;
          for (auto op : pair.atom.ops) if (op.kind != 4) {
            op.spec = RemappedSymbolicSpec(op.spec, spec_offset); ops.push_back(op);
          }
          guards.insert(std::move(ops));
        }
        if (guards.empty()) return edges.emplace(key, result).first->second;
        if (!guards.begin()->empty()) result.effects.push_back({false, {guards.begin(), guards.end()}});
      }
      result.target = intern(std::move(target));
      return edges.emplace(key, std::move(result)).first->second;
    };
    std::vector<SchemaReplayPath> path(1); path[0].target = 0;
    outcomes.reserve(pieces.size());
    for (const auto& piece : pieces) {
      if (piece.lcp >= path.size()) throw std::invalid_argument("invalid replay path prefix");
      path.resize(piece.lcp + 1);
      for (std::size_t b = piece.lcp; b < piece.size; ++b) {
        SchemaReplayPath current = path.back();
        if (current.target >= 0) {
          const auto& next = step(current.target, static_cast<std::uint8_t>(piece.data[b]));
          current.target = next.target;
          if (next.target < 0) current.history = 0;
          else if (!next.effects.empty() || !next.semantic.empty()) {
            histories.push_back({current.history, &next});
            current.history = histories.size() - 1;
          }
        }
        path.push_back(std::move(current));
      }
      outcomes.push_back(path.back());
    }
    std::unordered_map<std::size_t, std::size_t> final_history_ids;
    outcome_history_ids.reserve(outcomes.size());
    std::vector<const SchemaReplayStep*> history;
    for (const auto& outcome : outcomes) {
      if (outcome.target < 0) { outcome_history_ids.push_back(0); continue; }
      const auto inserted = final_history_ids.emplace(outcome.history, final_histories.size());
      outcome_history_ids.push_back(inserted.first->second);
      if (!inserted.second) continue;
      SchemaReplayStep result;
      history.clear();
      std::size_t effect_count = 0, semantic_count = 0;
      for (auto h = outcome.history; h; h = histories[h].parent) {
        const auto* step = histories[h].step; history.push_back(step);
        if (step->effects.size() > result.effects.max_size() - effect_count ||
            step->semantic.size() > result.semantic.max_size() - semantic_count)
          throw std::overflow_error("replay history capacity exceeded");
        effect_count += step->effects.size(); semantic_count += step->semantic.size();
      }
      result.effects.reserve(effect_count); result.semantic.reserve(semantic_count);
      for (auto it = history.rbegin(); it != history.rend(); ++it) {
        result.effects.insert(result.effects.end(), (*it)->effects.begin(), (*it)->effects.end());
        result.semantic.insert(result.semantic.end(), (*it)->semantic.begin(), (*it)->semantic.end());
      }
      final_histories.push_back(std::move(result));
    }

  } catch (const std::bad_alloc&) { PyEval_RestoreThread(saved); return PyErr_NoMemory();
  } catch (const std::overflow_error& e) { PyEval_RestoreThread(saved); PyErr_SetString(PyExc_OverflowError, e.what()); return nullptr;
  } catch (const std::exception& e) { PyEval_RestoreThread(saved); PyErr_SetString(PyExc_ValueError, e.what()); return nullptr; }
  PyEval_RestoreThread(saved);
  PyObject *published_states = nullptr, *published_outcomes = nullptr, *published_histories = nullptr;
  try {
    published_states = PyTuple_New(states.size());
    published_outcomes = PyTuple_New(outcomes.size());
    published_histories = PyTuple_New(final_histories.size());
    if (!published_states || !published_outcomes || !published_histories) throw std::bad_alloc();
    std::unordered_map<std::size_t, std::vector<std::size_t>> coordinate_rows;
    for (std::size_t i = 0; i < states.size(); ++i) {
      auto& candidates = coordinate_rows[state_pair_hashes[i]];
      PyObject* coordinate = nullptr;
      for (auto id : candidates) if (states[id].pairs == states[i].pairs || *states[id].pairs == *states[i].pairs) {
        coordinate = Py_NewRef(PyTuple_GET_ITEM(PyTuple_GET_ITEM(published_states, id), 2)); break;
      }
      if (!coordinate) {
        // Reserve the index entry before creating a Python owner.
        candidates.push_back(i);
        coordinate = PublishSymbolicCoordinate(*states[i].pairs, types);
      }
      auto* value = coordinate ? Py_BuildValue("iiN", states[i].phase, states[i].ordinary, coordinate) : nullptr;
      if (!value) throw std::bad_alloc();
      PyTuple_SET_ITEM(published_states, i, value);
    }
    for (std::size_t i = 0; i < final_histories.size(); ++i) {
      const auto& row = final_histories[i];
      auto* effect = PublishReplayEffect(row.effects, types);
      auto* semantic = PublishReplaySemantic(row.semantic, PyTuple_GET_ITEM(types, 6));
      if (!effect || !semantic) { Py_XDECREF(effect); Py_XDECREF(semantic); throw std::bad_alloc(); }
      auto* value = Py_BuildValue("NN", effect, semantic);
      if (!value) throw std::bad_alloc();
      PyTuple_SET_ITEM(published_histories, i, value);
    }
    struct OutcomeKey {
      std::int64_t target;
      std::size_t history;
      bool operator==(const OutcomeKey& other) const {
        return target == other.target && history == other.history;
      }
    };
    struct OutcomeHash {
      std::size_t operator()(const OutcomeKey& key) const {
        return std::hash<std::int64_t>{}(key.target) ^
            (std::hash<std::size_t>{}(key.history) + 0x9e3779b9U);
      }
    };
    // Compiler-transaction owners only. The result tuple owns each shared
    // immutable row; identical token outcomes need no repeated boxing.
    std::unordered_map<OutcomeKey, PyObject*, OutcomeHash> published_by_outcome;
    for (std::size_t i = 0; i < outcomes.size(); ++i) {
      if (outcomes[i].target < 0) { PyTuple_SET_ITEM(published_outcomes, i, Py_NewRef(Py_None)); continue; }
      const OutcomeKey key{outcomes[i].target, outcome_history_ids[i]};
      const auto inserted = published_by_outcome.try_emplace(key, nullptr);
      if (!inserted.second) {
        PyTuple_SET_ITEM(published_outcomes, i, Py_NewRef(inserted.first->second));
        continue;
      }
      auto* history = PyTuple_GET_ITEM(published_histories, outcome_history_ids[i]);
      auto* value = Py_BuildValue("LOO", static_cast<long long>(outcomes[i].target),
                                PyTuple_GET_ITEM(history, 0), PyTuple_GET_ITEM(history, 1));
      if (!value) throw std::bad_alloc();
      PyTuple_SET_ITEM(published_outcomes, i, value);
      inserted.first->second = value;
    }
    Py_DECREF(published_histories);
    return transaction.Publish(Py_BuildValue("NN", published_states, published_outcomes));
  } catch (const std::bad_alloc&) { if (!PyErr_Occurred()) PyErr_NoMemory();
  } catch (const std::exception& e) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); }
  Py_XDECREF(published_states); Py_XDECREF(published_outcomes); Py_XDECREF(published_histories);
  return nullptr;
}

struct ColdContinuation {
  // Matches lexicographic kind order: constant, identity, table.
  std::uint32_t kind = 1, source_count = 0;
  std::int64_t constant = -1;
  std::vector<std::uint32_t> guard;
  std::vector<std::int64_t> table;
  bool operator<(const ColdContinuation& other) const {
    if (kind != other.kind) return kind < other.kind;
    if (source_count != other.source_count) return source_count < other.source_count;
    if (guard != other.guard) return std::lexicographical_compare(
      guard.rbegin(), guard.rend(), other.guard.rbegin(), other.guard.rend());
    return std::tie(constant, table) < std::tie(other.constant, other.table);
  }
};
struct ColdEdgeKey {
  std::uint32_t target = 0, effect = 0, semantic = 0;
  const ColdContinuation* continuation = nullptr;
  bool operator<(const ColdEdgeKey& other) const {
    if (target != other.target) return target < other.target;
    if (continuation != other.continuation) {
      if (*continuation < *other.continuation) return true;
      if (*other.continuation < *continuation) return false;
    }
    return std::tie(effect, semantic) < std::tie(other.effect, other.semantic);
  }
  bool operator==(const ColdEdgeKey& other) const {
    // Both owners have already been interned by exact continuation content.
    return target == other.target && continuation == other.continuation &&
           effect == other.effect && semantic == other.semantic;
  }
};
struct ColdEntryInputs {
  std::vector<std::uint32_t> records, semantic_offsets, semantic_rows, effect_metrics, counts;
  bool owns_counts = false;
};
// Compiler-transaction scratch only. Effects often share immutable steps and
// programs; parse those Python records once, not once per enclosing effect.
struct ColdEntryProgramMemo {
  std::unordered_map<PyObject*, std::vector<ChoiceOp>> programs;
  std::unordered_map<PyObject*, SchemaReplayEffect> steps;
  ~ColdEntryProgramMemo() {
    for (const auto& item : programs) Py_DECREF(item.first);
    for (const auto& item : steps) Py_DECREF(item.first);
  }
  const std::vector<ChoiceOp>& Program(PyObject* object) {
    const auto known = programs.find(object);
    if (known != programs.end()) return known->second;
    auto parsed = SymbolicRecordOps(object, "ops");
    const auto inserted = programs.emplace(object, std::move(parsed));
    Py_INCREF(object);
    return inserted.first->second;
  }
  const SchemaReplayEffect& Step(PyObject* object) {
    const auto known = steps.find(object);
    if (known != steps.end()) return known->second;
    SymbolicAttribute commit(object, "commit"), inputs(object, "programs");
    if (!PyBool_Check(commit.value)) throw std::invalid_argument("choice commit must be Boolean");
    SchemaReplayEffect parsed; parsed.commit = commit.value == Py_True;
    const auto n = SymbolicTupleSize(inputs.value);
    parsed.programs.reserve(n);
    for (Py_ssize_t i = 0; i < n; ++i)
      parsed.programs.push_back(Program(PyTuple_GET_ITEM(inputs.value, i)));
    const auto inserted = steps.emplace(object, std::move(parsed));
    Py_INCREF(object);
    return inserted.first->second;
  }
};
constexpr const char* kColdEntryInputsName = "dconstrain._core.ColdEntryInputs";
void DeleteColdEntryInputs(PyObject* capsule) {
  delete static_cast<ColdEntryInputs*>(PyCapsule_GetPointer(capsule, kColdEntryInputsName));
}
PyObject* LowerSymbolicEntryRecords(PyObject*, PyObject* args) {
  PyObject *active, *states, *resolved;
  Py_ssize_t core_count = -1;
  if (!PyArg_ParseTuple(args, "OOO|n", &active, &states, &resolved, &core_count)) return nullptr;
  if (core_count < -1 || static_cast<std::uint64_t>(std::max<Py_ssize_t>(core_count, 0)) > UINT32_MAX) {
    PyErr_SetString(PyExc_ValueError, "invalid cold entry core count"); return nullptr;
  }
  if (!PyList_CheckExact(states) || !PyDict_CheckExact(resolved)) {
    PyErr_SetString(PyExc_TypeError, "entry lowering requires final compiler state containers"); return nullptr;
  }
  using Effect = std::vector<SchemaReplayEffect>;
  using Semantic = std::vector<std::array<std::uint32_t, 3>>;
  PyObject* effect_table = nullptr;
  try {
    auto output = std::make_unique<ColdEntryInputs>();
    if (core_count >= 0) {
      output->owns_counts = true;
      output->counts.assign(static_cast<std::size_t>(core_count), 1);
    }
    ColdEntryProgramMemo program_memo;
    std::map<Effect, std::uint32_t> effect_ids;
    std::map<Semantic, std::uint32_t> semantic_ids;
    std::unordered_map<PyObject*, std::uint32_t> effect_identity, semantic_identity;
    std::vector<PyObject*> effect_objects;
    std::unordered_map<PyObject*, std::array<std::uint32_t, 2>> coordinates;
    std::unordered_map<PyObject*, std::array<std::uint32_t, 2>> labels;
    PublicationNames<4> names({"local_core_id", "continuation_id", "kind", "value"});
    if (!names.valid()) return nullptr;
    auto coordinate = [&](PyObject* state) {
      auto known = coordinates.find(state);
      if (known != coordinates.end()) return known->second;
      SymbolicAttribute core(state, "local_core_id", names[0]), continuation(state, "continuation_id", names[1]);
      std::array<std::uint32_t, 2> value{
        static_cast<std::uint32_t>(SymbolicInteger(core.value, 0, UINT32_MAX)),
        static_cast<std::uint32_t>(SymbolicInteger(continuation.value, 0, UINT32_MAX))};
      coordinates.emplace(state, value); return value;
    };
    auto label_coordinate = [&](PyObject* label) {
      const auto known = labels.find(label);
      if (known != labels.end()) return known->second;
      SymbolicAttribute kind(label, "kind", names[2]), index(label, "value", names[3]);
      std::uint32_t label_kind;
      if (PyUnicode_CheckExact(kind.value) && PyUnicode_CompareWithASCIIString(kind.value, "ordinary") == 0) label_kind = 0;
      else if (PyUnicode_CheckExact(kind.value) && PyUnicode_CompareWithASCIIString(kind.value, "special") == 0) label_kind = 1;
      else throw std::invalid_argument("unknown parametric token label kind");
      const std::array<std::uint32_t, 2> value{
          label_kind, static_cast<std::uint32_t>(SymbolicInteger(index.value, 0, UINT32_MAX))};
      labels.emplace(label, value); return value;
    };
    const auto n = SymbolicTupleSize(active);
    for (Py_ssize_t i = 0; i < n; ++i) {
      const auto id = SymbolicInteger(PyTuple_GET_ITEM(active, i), 0, PyList_GET_SIZE(states) - 1);
      auto* source = PyList_GET_ITEM(states, id);
      const auto source_coordinate = coordinate(source);
      if (output->owns_counts) {
        if (source_coordinate[0] >= output->counts.size() || source_coordinate[1] == UINT32_MAX)
          throw std::invalid_argument("cold active state exceeds continuation domain");
        auto& count = output->counts[source_coordinate[0]];
        count = std::max(count, source_coordinate[1] + 1);
      }
      auto* rows = PyDict_GetItemWithError(resolved, source);
      if (!rows) { if (PyErr_Occurred()) throw std::invalid_argument("entry source lookup failed"); continue; }
      const auto nr = SymbolicTupleSize(rows);
      for (Py_ssize_t j = 0; j < nr; ++j) {
        auto* row = PyTuple_GET_ITEM(rows, j);
        if (SymbolicTupleSize(row) != 4) throw std::invalid_argument("invalid resolved transition");
        auto* effect = PyTuple_GET_ITEM(row, 2);
        auto found = effect_identity.find(effect);
        std::uint32_t eid;
        if (found != effect_identity.end()) eid = found->second;
        else {
          Effect key;
          SymbolicAttribute steps(effect, "steps");
          const auto ns = SymbolicTupleSize(steps.value);
          key.reserve(ns);
          for (Py_ssize_t s = 0; s < ns; ++s)
            key.push_back(program_memo.Step(PyTuple_GET_ITEM(steps.value, s)));
          if (effect_ids.size() >= UINT32_MAX) throw std::overflow_error("too many choice effects");
          auto inserted = effect_ids.emplace(std::move(key), effect_ids.size());
          eid = inserted.first->second;
          if (inserted.second) effect_objects.push_back(effect);
          effect_identity.emplace(effect, eid);
        }
        auto* semantic = PyTuple_GET_ITEM(row, 3);
        auto sem_found = semantic_identity.find(semantic);
        std::uint32_t sid;
        if (sem_found != semantic_identity.end()) sid = sem_found->second;
        else {
          Semantic key;
          const auto ns = SymbolicTupleSize(semantic); key.reserve(ns);
          for (Py_ssize_t s = 0; s < ns; ++s) {
            auto* item = PyTuple_GET_ITEM(semantic, s);
            SymbolicAttribute choice(item, "choice_id"), alternative(item, "alternative_id"), occurrence(item, "occurrence_id");
            key.push_back({static_cast<std::uint32_t>(SymbolicInteger(choice.value, 0, UINT32_MAX)),
                           static_cast<std::uint32_t>(SymbolicInteger(alternative.value, 0, UINT32_MAX)),
                           static_cast<std::uint32_t>(SymbolicInteger(occurrence.value, 0, UINT32_MAX))});
          }
          if (semantic_ids.size() >= UINT32_MAX) throw std::overflow_error("too many semantic effects");
          sid = semantic_ids.emplace(std::move(key), semantic_ids.size()).first->second;
          semantic_identity.emplace(semantic, sid);
        }
        const auto label = label_coordinate(PyTuple_GET_ITEM(row, 0));
        const auto target = coordinate(PyTuple_GET_ITEM(row, 1));
        output->records.insert(output->records.end(), {source_coordinate[0], source_coordinate[1], label[0],
            label[1], target[0], target[1], eid, sid});
      }
    }
    effect_table = PyTuple_New(effect_ids.size());
    if (!effect_table) throw std::bad_alloc();
    std::vector<std::uint32_t> effect_ranks(effect_ids.size()), semantic_ranks(semantic_ids.size());
    if (effect_ids.size() > output->effect_metrics.max_size() / 3)
      throw std::overflow_error("choice metrics capacity exceeded");
    output->effect_metrics.reserve(effect_ids.size() * 3);
    output->semantic_offsets.reserve(semantic_ids.size() + 1);
    std::uint32_t rank = 0;
    for (const auto& entry : effect_ids) {
      effect_ranks[entry.second] = rank;
      PyTuple_SET_ITEM(effect_table, rank++, Py_NewRef(effect_objects[entry.second]));
      std::size_t programs = 0, ops = 0;
      for (const auto& step : entry.first) {
        programs += step.programs.size();
        for (const auto& program : step.programs) ops += program.size();
      }
      if (programs > UINT32_MAX || ops > UINT32_MAX) throw std::overflow_error("choice metrics exceed uint32");
      output->effect_metrics.insert(output->effect_metrics.end(), {
          static_cast<std::uint32_t>(entry.first.size()), static_cast<std::uint32_t>(programs), static_cast<std::uint32_t>(ops)});
    }
    output->semantic_offsets.push_back(0); rank = 0;
    for (const auto& entry : semantic_ids) {
      semantic_ranks[entry.second] = rank++;
      for (const auto& item : entry.first) output->semantic_rows.insert(output->semantic_rows.end(), item.begin(), item.end());
      if (output->semantic_rows.size() / 3 > UINT32_MAX) throw std::overflow_error("semantic rows exceed uint32");
      output->semantic_offsets.push_back(output->semantic_rows.size() / 3);
    }
    for (std::size_t i = 0; i < output->records.size(); i += 8) {
      output->records[i+6] = effect_ranks[output->records[i+6]];
      output->records[i+7] = semantic_ranks[output->records[i+7]];
    }
    const auto record_count = output->records.size() / 8;
    auto* capsule = PyCapsule_New(output.get(), kColdEntryInputsName, DeleteColdEntryInputs);
    if (!capsule) { Py_DECREF(effect_table); return nullptr; }
    output.release();
    return Py_BuildValue("NNK", capsule, effect_table, static_cast<unsigned long long>(record_count));
  } catch (const std::bad_alloc&) { Py_XDECREF(effect_table); return PyErr_NoMemory();
  } catch (const std::exception& e) { Py_XDECREF(effect_table); if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); return nullptr; }
}

PyObject* AssembleSymbolicEntries(PyObject*, PyObject* args) {
  PyObject *records_object, *counts_object, *program_type;
  if (!PyArg_ParseTuple(args, "OOO", &records_object, &counts_object, &program_type)) return nullptr;
  if (!IsCompilerRecordType(program_type)) {
    PyErr_SetString(PyExc_TypeError, "continuation publication requires a fixed-layout record"); return nullptr;
  }
  auto* lowered = static_cast<ColdEntryInputs*>(PyCapsule_GetPointer(records_object, kColdEntryInputsName));
  if (!lowered) return nullptr;
  Buffer records, counts, semantic_offsets, semantic_rows, effect_metrics;
  auto borrow = [](Buffer& buffer, const std::vector<std::uint32_t>& values) {
    if (values.size() > static_cast<std::size_t>(PY_SSIZE_T_MAX) / sizeof(std::uint32_t)) {
      PyErr_SetString(PyExc_OverflowError, "cold entry column exceeds Python buffer limit"); return false;
    }
    buffer.value.buf = const_cast<std::uint32_t*>(values.data());
    buffer.value.len = values.size() * sizeof(std::uint32_t); buffer.value.readonly = 1;
    return true;
  };
  if (!borrow(records, lowered->records) || !borrow(semantic_offsets, lowered->semantic_offsets) ||
      !borrow(semantic_rows, lowered->semantic_rows) || !borrow(effect_metrics, lowered->effect_metrics)) return nullptr;
  if (counts_object == Py_None) {
    if (!lowered->owns_counts) {
      PyErr_SetString(PyExc_ValueError, "cold entry capsule has no continuation counts"); return nullptr;
    }
    if (!borrow(counts, lowered->counts)) return nullptr;
  } else if (!AcquireBuffer(counts_object, 4, "cold continuation counts", &counts)) return nullptr;
  if (!records.value.readonly || !counts.value.readonly || !semantic_offsets.value.readonly ||
      !semantic_rows.value.readonly || !effect_metrics.value.readonly ||
      Size<std::uint32_t>(records) % 8 || Size<std::uint32_t>(semantic_rows) % 3 || Size<std::uint32_t>(effect_metrics) % 3) {
    PyErr_SetString(PyExc_ValueError, "invalid cold transition columns"); return nullptr;
  }
  std::array<std::vector<std::uint32_t>, 12> columns;
  std::vector<std::uint8_t> label_kinds;
  std::vector<std::int64_t> metrics;
  // Stable transaction-owned nodes: edges, the ID index and final publication
  // reference one canonical guard/table owner instead of copying each payload.
  std::vector<std::unique_ptr<ColdContinuation>> continuations;
  std::vector<std::pair<std::uint32_t, const ColdContinuation*>> published_programs;
  std::vector<std::uint32_t> choice_ranks;
  auto* saved = PyEval_SaveThread();
  try {
    metrics.resize(7, 0);
    const auto* row = Data<std::uint32_t>(records);
    const auto* source_counts = Data<std::uint32_t>(counts);
    const auto cores = Size<std::uint32_t>(counts);
    const auto* sem_offsets = Data<std::uint32_t>(semantic_offsets);
    const auto* sem_rows = Data<std::uint32_t>(semantic_rows);
    const auto* effect_stats = Data<std::uint32_t>(effect_metrics);
    if (!OrderedOffsets(sem_offsets, Size<std::uint32_t>(semantic_offsets),
                        Size<std::uint32_t>(semantic_rows) / 3))
      throw std::invalid_argument("invalid cold semantic offsets");
    // (source core, label kind/value, target core, effect rank, semantic rank)
    using GroupKey = std::array<std::uint32_t, 6>;
    struct GroupRecord {
      GroupKey key;
      std::pair<std::uint32_t, std::uint32_t> mapping;
      bool operator<(const GroupRecord& other) const {
        return std::tie(key, mapping) < std::tie(other.key, other.mapping);
      }
    };
    // One contiguous sort replaces a tree node and an independently grown
    // mapping vector per group. Canonical key/mapping order is identical.
    std::vector<GroupRecord> groups;
    groups.reserve(Size<std::uint32_t>(records) / 8);
    for (std::size_t i = 0; i < Size<std::uint32_t>(records); i += 8) {
      auto source = row[i], continuation = row[i+1], target = row[i+4];
      if (source >= cores || target >= cores || !source_counts[source] ||
          continuation >= source_counts[source] || row[i+2] > 1 ||
          row[i+6] >= Size<std::uint32_t>(effect_metrics) / 3 ||
          row[i+7] >= Size<std::uint32_t>(semantic_offsets) - 1)
        throw std::invalid_argument("cold transition references invalid coordinates");
      groups.push_back({{source, row[i+2], row[i+3], target, row[i+6], row[i+7]}, {continuation, row[i+5]}});
    }
    std::sort(groups.begin(), groups.end());
    struct EdgeRecord {
      std::uint32_t source;
      ColdEdgeKey key;
      std::pair<std::uint32_t, std::uint32_t> label;
      bool operator<(const EdgeRecord& other) const {
        if (source != other.source) return source < other.source;
        if (key < other.key) return true;
        if (other.key < key) return false;
        return label < other.label;
      }
    };
    std::vector<EdgeRecord> edges;
    struct MappingOwner {
      std::size_t begin, end, next;
      std::uint32_t source_count;
      const ColdContinuation* owner;
    };
    constexpr auto no_mapping = std::numeric_limits<std::size_t>::max();
    std::unordered_map<std::uint64_t, std::size_t> mapping_buckets;
    std::vector<MappingOwner> mapping_owners;
    for (std::size_t begin = 0; begin < groups.size();) {
      const auto& key = groups[begin].key;
      auto end = begin + 1;
      while (end < groups.size() && groups[end].key == key) ++end;
      const auto source_count = source_counts[key[0]];
      bool identity = true, constant = true;
      const auto first = groups[begin].mapping.second;
      std::int64_t previous = -1;
      std::uint64_t hash = source_count;
      for (auto i = begin; i < end; ++i) {
        const auto& pair = groups[i].mapping;
        if (pair.first <= previous) throw std::invalid_argument("cold continuation mapping is not functional");
        previous = pair.first;
        const auto value = (std::uint64_t(pair.first) << 32) | pair.second;
        hash ^= value + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
        identity = identity && pair.first == pair.second;
        constant = constant && first == pair.second;
      }
      auto& head = mapping_buckets.try_emplace(hash, no_mapping).first->second;
      const ColdContinuation* owner = nullptr;
      for (auto candidate = head; candidate != no_mapping; candidate = mapping_owners[candidate].next) {
        const auto& known = mapping_owners[candidate];
        if (known.source_count != source_count || known.end - known.begin != end - begin) continue;
        bool same = true;
        for (std::size_t i = 0; i < end - begin; ++i) {
          if (groups[begin + i].mapping != groups[known.begin + i].mapping) { same = false; break; }
        }
        if (same) { owner = known.owner; break; }
      }
      if (!owner) {
        auto cp = std::make_unique<ColdContinuation>();
        cp->source_count = source_count;
        cp->guard.resize((static_cast<std::size_t>(source_count) + 31) / 32, 0);
        if (identity) cp->kind = 1;
        else if (constant) { cp->kind = 0; cp->constant = first; }
        else { cp->kind = 2; cp->table.resize(source_count, -1); }
        for (auto i = begin; i < end; ++i) {
          const auto& pair = groups[i].mapping;
          cp->guard[pair.first / 32] |= std::uint32_t{1} << (pair.first % 32);
          if (cp->kind == 2) cp->table[pair.first] = pair.second;
        }
        owner = cp.get();
        continuations.push_back(std::move(cp));
        mapping_owners.push_back({begin, end, head, source_count, owner});
        head = mapping_owners.size() - 1;
      }
      edges.push_back({key[0], {key[3], key[4], key[5], owner}, {key[1], key[2]}});
      begin = end;
    }
    // One flat sort/scan replaces a tree and label-vector allocation per edge.
    // Exact continuation order precedes choice/semantic ranks, as before.
    std::sort(edges.begin(), edges.end());
    // Final column order (label kinds are the sole separate uint8 column):
    // partitions [filled by caller], counts, edge offsets, targets, continuation
    // IDs, choice IDs, label offsets, label values, semantic offsets and 3 rows.
    columns[2].push_back(0); columns[6].push_back(0); columns[8].push_back(0);
    using ProgramKey = std::pair<std::uint32_t, const ColdContinuation*>;
    struct ProgramOwnerLess {
      bool operator()(const ProgramKey& a, const ProgramKey& b) const {
        return a.first != b.first ? a.first < b.first :
            std::less<const ColdContinuation*>{}(a.second, b.second);
      }
    };
    std::map<ProgramKey, std::uint32_t, ProgramOwnerLess> program_ids;
    std::vector<std::uint32_t> choice_ids(Size<std::uint32_t>(effect_metrics) / 3, UINT32_MAX);
    columns[1].reserve(cores); columns[2].reserve(cores + 1);
    label_kinds.reserve(edges.size()); columns[7].reserve(edges.size());
    auto u32_size = [](std::size_t n) {
      if (n > UINT32_MAX) throw std::overflow_error("cold packed column exceeds uint32");
      return static_cast<std::uint32_t>(n);
    };
    std::size_t edge_begin = 0;
    for (std::size_t core = 0; core < cores; ++core) {
      if (!source_counts[core]) throw std::invalid_argument("empty cold continuation domain");
      columns[1].push_back(source_counts[core]);
      while (edge_begin < edges.size() && edges[edge_begin].source == core) {
        const auto& key = edges[edge_begin].key; const auto& cp = *key.continuation;
        auto edge_end = edge_begin + 1;
        while (edge_end < edges.size() && edges[edge_end].source == core &&
               edges[edge_end].key == key) ++edge_end;
        columns[3].push_back(key.target);
        const ProgramKey pk{key.target, key.continuation};
        auto found = program_ids.lower_bound(pk);
        std::uint32_t id;
        if (found == program_ids.end() || ProgramOwnerLess{}(pk, found->first)) {
          id = u32_size(program_ids.size());
          program_ids.emplace_hint(found, pk, id);
          published_programs.emplace_back(pk);
        } else id = found->second;
        columns[4].push_back(id);
        auto& choice = choice_ids[key.effect];
        if (choice == UINT32_MAX) {
          choice = u32_size(choice_ranks.size());
          choice_ranks.push_back(key.effect);
        }
        columns[5].push_back(choice);
        // Labels are already consecutive and sorted in the shared edge array.
        for (auto i = edge_begin; i < edge_end; ++i) {
          const auto& label = edges[i].label;
          label_kinds.push_back(static_cast<std::uint8_t>(label.first));
          columns[7].push_back(label.second);
        }
        columns[6].push_back(u32_size(label_kinds.size()));
        for (auto s = sem_offsets[key.semantic]; s < sem_offsets[key.semantic + 1]; ++s) {
          for (std::size_t c = 0; c < 3; ++c) columns[9+c].push_back(sem_rows[static_cast<std::size_t>(s)*3+c]);
        }
        columns[8].push_back(u32_size(columns[9].size()));
        metrics[2] += cp.table.size();
        metrics[3] += sem_offsets[key.semantic+1] - sem_offsets[key.semantic];
        for (std::size_t m = 0; m < 3; ++m) metrics[4+m] += effect_stats[static_cast<std::size_t>(key.effect)*3+m];
        edge_begin = edge_end;
      }
      columns[2].push_back(u32_size(columns[3].size()));
    }
    metrics[0] = columns[3].size(); metrics[1] = label_kinds.size();
  } catch (const std::bad_alloc&) { PyEval_RestoreThread(saved); return PyErr_NoMemory();
  } catch (const std::exception& e) { PyEval_RestoreThread(saved); PyErr_SetString(PyExc_ValueError, e.what()); return nullptr; }
  PyEval_RestoreThread(saved);
  auto* result = PyTuple_New(16);
  if (!result) return nullptr;
  for (std::size_t i = 0; i < 13; ++i) {
    const auto index = i < 7 ? i : i-1;
    const char* data = i == 7 ? reinterpret_cast<const char*>(label_kinds.data())
                              : reinterpret_cast<const char*>(columns[index].data());
    const auto bytes = i == 7 ? label_kinds.size() : columns[index].size() * sizeof(std::uint32_t);
    if (bytes > static_cast<std::size_t>(PY_SSIZE_T_MAX)) {
      Py_DECREF(result); PyErr_SetString(PyExc_OverflowError, "cold entry bytes overflow"); return nullptr;
    }
    auto* value = PyBytes_FromStringAndSize(data, bytes);
    if (!value) { Py_DECREF(result); return nullptr; }
    PyTuple_SET_ITEM(result, i, value);
  }
  auto* p = PyTuple_New(published_programs.size());
  if (!p) { Py_DECREF(result); return nullptr; }
  const char* names[] = {"constant", "identity", "table"};
  for (std::size_t i = 0; i < published_programs.size(); ++i) {
    const auto& cp = *published_programs[i].second;
    // Guard words are low-word first independently of the host byte order.
#if PY_LITTLE_ENDIAN
    // The canonical native guard is already the little-endian integer input.
    // Do not allocate/copy a temporary PyBytes then decode it immediately.
    auto* guard = _PyLong_FromByteArray(
        reinterpret_cast<const unsigned char*>(cp.guard.data()), cp.guard.size()*4, 1, 0);
#else
    auto* guard_bytes = PyBytes_FromStringAndSize(nullptr, cp.guard.size()*4);
    if (!guard_bytes) { Py_DECREF(p); Py_DECREF(result); return nullptr; }
    auto* raw = reinterpret_cast<unsigned char*>(PyBytes_AS_STRING(guard_bytes));
    for (std::size_t j = 0; j < cp.guard.size(); ++j)
      for (unsigned k = 0; k < 4; ++k) raw[j*4+k] = cp.guard[j] >> (k*8);
    auto* guard = _PyLong_FromByteArray(raw, cp.guard.size()*4, 1, 0);
    Py_DECREF(guard_bytes);
#endif
    auto* table = PyTuple_New(cp.table.size());
    if (!guard || !table) { Py_XDECREF(guard); Py_XDECREF(table); Py_DECREF(p); Py_DECREF(result); return nullptr; }
    for (std::size_t j = 0; j < cp.table.size(); ++j) {
      auto* value = PyLong_FromLongLong(cp.table[j]);
      if (!value) { Py_DECREF(guard); Py_DECREF(table); Py_DECREF(p); Py_DECREF(result); return nullptr; }
      PyTuple_SET_ITEM(table, j, value);
    }
    PublishedObject record(program_type);
    record.Set("target_core_id", PyLong_FromUnsignedLong(published_programs[i].first));
    record.Set("kind", PyUnicode_InternFromString(names[cp.kind]));
    record.Set("source_count", PyLong_FromUnsignedLong(cp.source_count));
    record.Set("source_guard_bits", guard);
    record.Set("target_constant", PyLong_FromLongLong(cp.constant)); record.Set("target_table", table);
    auto* value = record.Take();
    if (!value) { Py_DECREF(p); Py_DECREF(result); return nullptr; }
    PyTuple_SET_ITEM(p, i, value);
  }
  PyTuple_SET_ITEM(result, 13, p);
  auto* c = PyBytes_FromStringAndSize(reinterpret_cast<const char*>(choice_ranks.data()), choice_ranks.size()*4);
  if (!c) { Py_DECREF(result); return nullptr; }
  PyTuple_SET_ITEM(result, 14, c);
  auto* m = SymbolicBytes(metrics);
  if (!m) { Py_DECREF(result); return nullptr; }
  PyTuple_SET_ITEM(result, 15, m);
  return result;
}

PyObject* PublishProjectionGroups(PyObject* values, PyObject* offsets, PyObject* identities,
    PyObject* certificate, PyObject* segment_type, PyObject* rope_type, PyObject* group_type) {
  if (!IsCompilerRecordType(segment_type) || !IsCompilerRecordType(rope_type) ||
      !IsCompilerRecordType(group_type)) {
    PyErr_SetString(PyExc_TypeError, "projection publication requires fixed-layout records");
    return nullptr;
  }
  PyObject* result = nullptr;
  try {
    if (!PyMemoryView_Check(values) || !PyMemoryView_Check(offsets))
      throw std::invalid_argument("projection CSR requires memoryviews");
    auto* vb = PyMemoryView_GET_BUFFER(values);
    auto* ob = PyMemoryView_GET_BUFFER(offsets);
    for (auto* view : {vb, ob}) {
      if (view->ndim != 1 || !view->readonly || view->itemsize != 4 ||
          !view->format || std::strcmp(view->format, "I") != 0 || !PyBuffer_IsContiguous(view, 'C'))
        throw std::invalid_argument("projection CSR requires readonly contiguous uint32");
    }
    if (ob->len < 4) throw std::invalid_argument("projection CSR offsets are empty");
    const auto count = ob->len / 4 - 1;
    if (identities && SymbolicTupleSize(identities) != count)
      throw std::invalid_argument("projection CSR row identities misaligned");
    const auto* bounds = static_cast<const std::uint32_t*>(ob->buf);
    if (bounds[0] || bounds[count] != static_cast<std::uint64_t>(vb->len / 4))
      throw std::invalid_argument("projection CSR bounds do not cover values");
    PublicationNames<7> names({"values", "identity", "_segments", "_certificate", "_length", "outcome", "token_ids"});
    if (!names.valid()) return nullptr;
    result = PyTuple_New(count);
    if (!result) throw std::bad_alloc();
    for (Py_ssize_t row = 0; row < count; ++row) {
      const auto begin = bounds[row], end = bounds[row+1];
      if (begin >= end || end > vb->len / 4) throw std::invalid_argument("projection CSR row is empty or out of range");
      PublishedObject segment(segment_type);
      segment.Set(names[0], PySequence_GetSlice(values, begin, end));
      segment.Set(names[1], identities ? Py_NewRef(PyTuple_GET_ITEM(identities, row))
                                         : PyType_GenericAlloc(&PyBaseObject_Type, 0));
      auto* seg = segment.Take();
      if (!seg) { Py_DECREF(result); return nullptr; }
      auto* segments = PyTuple_Pack(1, seg);
      Py_DECREF(seg);
      PublishedObject rope(rope_type);
      rope.Set(names[2], segments);
      rope.Set(names[3], Py_NewRef(certificate));
      rope.Set(names[4], PyLong_FromUnsignedLong(end - begin));
      PublishedObject group(group_type);
      group.Set(names[5], PyLong_FromSsize_t(row + 1));
      group.Set(names[6], rope.Take());
      auto* value = group.Take();
      if (!value) { Py_DECREF(result); return nullptr; }
      PyTuple_SET_ITEM(result, row, value);
    }
    return result;
  } catch (const std::bad_alloc&) { Py_XDECREF(result); return PyErr_NoMemory();
  } catch (const std::exception& e) { Py_XDECREF(result); if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); return nullptr; }
}

PyObject* PublishCertifiedProjectionGroups(PyObject*, PyObject* args) {
  PyObject *table, *segment_type, *rope_type, *group_type;
  if (!PyArg_ParseTuple(args, "OOOO", &table, &segment_type, &rope_type, &group_type)) return nullptr;
  try {
    SymbolicAttribute values(table, "values"), offsets(table, "offsets"),
        identities(table, "_row_identities"), certificate(table, "_certificate");
    return PublishProjectionGroups(values.value, offsets.value, identities.value,
        certificate.value, segment_type, rope_type, group_type);
  } catch (const std::exception& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); return nullptr;
  }
}

// Exact row identity needs only cheap bounds for its bucket. Row contents are
// compared below when a bucket collides, never hashed or copied for identity.
const Py_buffer* ImmutableNativeU32View(PyObject* value) {
  if (!PyMemoryView_Check(value) || !PyMemoryView_GET_BASE(value) ||
      !PyBytes_CheckExact(PyMemoryView_GET_BASE(value))) return nullptr;
  const auto* view = PyMemoryView_GET_BUFFER(value);
  return view->ndim == 1 && view->readonly && view->itemsize == 4 &&
         view->format && std::strcmp(view->format, "I") == 0 &&
         PyBuffer_IsContiguous(view, 'C') ? view : nullptr;
}
PyObject* MembershipRowsEqual(PyObject*, PyObject* args) {
  PyObject *left, *right;
  if (!PyArg_ParseTuple(args, "OO", &left, &right)) return nullptr;
  const auto* a = ImmutableNativeU32View(left);
  const auto* b = ImmutableNativeU32View(right);
  if (!a || !b) Py_RETURN_NONE;  // Generic tuples/ropes keep numeric equality.
  if (a->len != b->len) Py_RETURN_FALSE;
  bool same;
  if (a->len > 4096) {
    // A caller may explicitly release a memoryview from another thread.
    // Keep the immutable byte owners and copy the span before dropping GIL.
    auto* left_owner = Py_NewRef(PyMemoryView_GET_BASE(left));
    auto* right_owner = Py_NewRef(PyMemoryView_GET_BASE(right));
    const auto *left_data = a->buf, *right_data = b->buf;
    const auto size = a->len;
    auto* saved = PyEval_SaveThread();
    same = std::memcmp(left_data, right_data, size) == 0;
    PyEval_RestoreThread(saved);
    Py_DECREF(left_owner); Py_DECREF(right_owner);
  } else same = !a->len || std::memcmp(a->buf, b->buf, a->len) == 0;
  return PyBool_FromLong(same);
}
PyObject* PartitionMembershipKeys(PyObject*, PyObject* args) {
  PyObject *groups, *residual, *key_type, *rope_type;
  if (!PyArg_ParseTuple(args, "OOOO", &groups, &residual, &key_type, &rope_type)) return nullptr;
  if (!IsCompilerRecordType(key_type) || !IsCompilerRecordType(rope_type) || !PyTuple_CheckExact(groups)) {
    PyErr_SetString(PyExc_TypeError, "partition keys require fixed compiler records"); return nullptr;
  }
  PyObject* keys = nullptr;
  PyObject* tail = nullptr;
  try {
    struct Row { PyObject* source; Py_ssize_t count; std::uint32_t first, last; };
    std::vector<Row> rows;
    rows.reserve(PyTuple_GET_SIZE(groups) + 1);
    // Borrow each immutable source while groups/residual hold their owners.
    auto add = [&](PyObject* source) {
      if (PyTuple_CheckExact(source) && !PyTuple_GET_SIZE(source)) {
        rows.push_back({source, 0, 0, 0}); return true;
      }
      if (Py_TYPE(source) != reinterpret_cast<PyTypeObject*>(rope_type)) return false;
      SymbolicAttribute segments(source, "_segments"), length(source, "_length");
      if (SymbolicTupleSize(segments.value) != 1) return false;
      SymbolicAttribute values(PyTuple_GET_ITEM(segments.value, 0), "values");
      const auto* view = ImmutableNativeU32View(values.value);
      if (!view) return false;
      const auto count = PyLong_AsSsize_t(length.value);
      if (PyErr_Occurred()) throw std::invalid_argument("invalid compiler membership size");
      if (!count || count != view->len / 4) throw std::invalid_argument("compiler membership bounds disagree");
      std::uint32_t first, last;
      std::memcpy(&first, view->buf, 4);
      std::memcpy(&last, static_cast<const char*>(view->buf) + view->len - 4, 4);
      rows.push_back({source, count, first, last}); return true;
    };
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(groups); ++i) {
      SymbolicAttribute source(PyTuple_GET_ITEM(groups, i), "token_ids");
      if (!add(source.value)) Py_RETURN_NONE;
    }
    if (!add(residual)) Py_RETURN_NONE;
    keys = PyTuple_New(PyTuple_GET_SIZE(groups));
    if (!keys) throw std::bad_alloc();
    for (std::size_t i = 0; i < rows.size(); ++i) {
      const auto& row = rows[i];
      PublishedObject key(key_type);
      key.Set("token_ids", Py_NewRef(row.source));
      key.Set("_shape", Py_BuildValue("nLL", row.count,
          row.count ? static_cast<long long>(row.first) : -1LL,
          row.count ? static_cast<long long>(row.last) : -1LL));
      auto* value = key.Take();
      if (!value) { Py_DECREF(keys); return nullptr; }
      if (i + 1 == rows.size()) tail = value;
      else PyTuple_SET_ITEM(keys, i, value);
    }
    return Py_BuildValue("NN", keys, tail);
  } catch (const std::bad_alloc&) { Py_XDECREF(keys); Py_XDECREF(tail); return PyErr_NoMemory();
  } catch (const std::exception& e) { Py_XDECREF(keys); Py_XDECREF(tail); if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); return nullptr; }
}

PyObject* RetainPackedIdentityRows(PyObject*, PyObject* args) {
  PyObject *keys, *rows, *key_type, *rope_type, *frombuffer;
  if (!PyArg_ParseTuple(args, "OOOOO", &keys, &rows, &key_type, &rope_type, &frombuffer)) return nullptr;
  if (!PyTuple_CheckExact(keys) || !PyTuple_CheckExact(rows) ||
      PyTuple_GET_SIZE(keys) != PyTuple_GET_SIZE(rows) ||
      !IsCompilerRecordType(key_type) || !IsCompilerRecordType(rope_type)) {
    PyErr_SetString(PyExc_TypeError, "packed identity requires matching compiler rows"); return nullptr;
  }
  try {
    PublicationNames<3> names({"token_ids", "_shape", "uint32_be"});
    if (!names.valid()) throw std::bad_alloc();
    // Values remain strongly owned by keys after publication, including when
    // several keys share one packed row. No source CSR or certificate is pinned.
    std::unordered_map<PyObject*, std::pair<PyObject*, PyObject*>> materialized;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(keys); ++i) {
      auto* key = PyTuple_GET_ITEM(keys, i);
      if (Py_TYPE(key) != reinterpret_cast<PyTypeObject*>(key_type))
        throw std::invalid_argument("packed identity requires exact compiler keys");
      SymbolicAttribute source(key, "token_ids", names[0]);
      if (Py_TYPE(source.value) != reinterpret_cast<PyTypeObject*>(rope_type)) continue;
      SymbolicAttribute shape(key, "_shape", names[1]);
      if (SymbolicTupleSize(shape.value) != 3) throw std::invalid_argument("invalid membership shape");
      const auto count = SymbolicInteger(PyTuple_GET_ITEM(shape.value, 0), 0, UINT32_MAX);
      ColdPyOwner numeric(nullptr);
      auto* row = PyTuple_GET_ITEM(rows, i);
      if (count <= 2) {
        numeric.value = PyTuple_GetSlice(shape.value, 1, count + 1);
      } else {
        const auto known = materialized.find(row);
        if (known != materialized.end()) {
          if (PyObject_RichCompareBool(shape.value, known->second.second, Py_EQ) != 1)
            throw std::invalid_argument("packed identity row metadata differs");
          numeric.value = Py_NewRef(known->second.first);
        }
        else {
          SymbolicAttribute raw(row, "uint32_be", names[2]);
          if (!PyBytes_CheckExact(raw.value) || PyBytes_GET_SIZE(raw.value) != 4 * count)
            throw std::invalid_argument("packed identity row metadata differs");
          const auto* p = reinterpret_cast<const unsigned char*>(PyBytes_AS_STRING(raw.value));
          const auto read = [](const unsigned char* v) -> std::uint32_t {
            return (std::uint32_t(v[0]) << 24) | (std::uint32_t(v[1]) << 16) |
                   (std::uint32_t(v[2]) << 8) | v[3];
          };
          if (read(p) != SymbolicInteger(PyTuple_GET_ITEM(shape.value, 1), 0, UINT32_MAX) ||
              read(p + 4 * (count - 1)) != SymbolicInteger(PyTuple_GET_ITEM(shape.value, 2), 0, UINT32_MAX))
            throw std::invalid_argument("packed identity row metadata differs");
          numeric.value = PyObject_CallFunction(frombuffer, "Os", raw.value, ">u4");
        }
      }
      if (!numeric.value) throw std::bad_alloc();
      // Storage-only update: numeric content and the hash-bearing shape are
      // unchanged. Bypass frozen record setattr only on this private path.
      if (PyObject_GenericSetAttr(key, names[0], numeric.value) < 0) return nullptr;
      if (count > 2) materialized.emplace(row, std::make_pair(numeric.value, shape.value));
    }
    Py_RETURN_NONE;
  } catch (const std::bad_alloc&) { return PyErr_NoMemory();
  } catch (const std::exception& e) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); return nullptr; }
}

PyObject* PublishCompilerProjection(PyObject*, PyObject* args) {
  PyObject *values, *offsets, *universe, *key, *descriptors, *namespaces, *types;
  Py_ssize_t replay;
  if (!PyArg_ParseTuple(args, "OOOOOOnO", &values, &offsets, &universe,
                       &key, &descriptors, &namespaces, &replay, &types)) return nullptr;
  // This entry point accepts the exact compiler's final CSR, not external
  // untrusted memberships. Public Python constructors retain full validation.
  for (auto* view : {values, offsets}) {
    if (!PyMemoryView_Check(view) || !PyMemoryView_GET_BASE(view) ||
        !PyBytes_Check(PyMemoryView_GET_BASE(view))) {
      PyErr_SetString(PyExc_ValueError, "compiler projection CSR must own immutable bytes"); return nullptr;
    }
  }
  if (!PyTuple_CheckExact(types) || PyTuple_GET_SIZE(types) != 8 ||
      !PyTuple_CheckExact(descriptors) || !PyTuple_CheckExact(namespaces)) {
    PyErr_SetString(PyExc_TypeError, "compiler projection publication requires fixed records"); return nullptr;
  }
  for (Py_ssize_t i = 0; i < 8; ++i) if (!IsCompilerRecordType(PyTuple_GET_ITEM(types, i))) {
    PyErr_SetString(PyExc_TypeError, "compiler projection publication requires fixed-layout record types"); return nullptr;
  }
  PyObject* groups = nullptr;
  try {
    SymbolicAttribute tokens(universe, "token_ids"), fingerprint(universe, "fingerprint_sha256");
    const auto ordinary_count = SymbolicTupleSize(tokens.value);
    PublishedObject certificate(PyTuple_GET_ITEM(types, 0));
    certificate.Set("ordinary_token_universe", Py_NewRef(universe));
    certificate.Set("provenance", PyType_GenericAlloc(&PyBaseObject_Type, 0));
    if (!certificate.value) return nullptr;
    const auto* vb = ImmutableNativeU32View(values);
    const auto* ob = ImmutableNativeU32View(offsets);
    if (!vb || !ob || ob->len < 4)
      throw std::invalid_argument("compiler projection requires immutable uint32 CSR");
    const auto count = ob->len / 4 - 1;
    const auto* checked_bounds = static_cast<const std::uint32_t*>(ob->buf);
    if (checked_bounds[0] || checked_bounds[count] != vb->len / 4)
      throw std::invalid_argument("compiler projection CSR bounds disagree");
    for (Py_ssize_t row = 0; row < count; ++row)
      if (checked_bounds[row] >= checked_bounds[row + 1])
        throw std::invalid_argument("compiler projection CSR has an empty or reversed row");
    PublishedObject csr(PyTuple_GET_ITEM(types, 7));
    csr.Set("values", Py_NewRef(values));
    csr.Set("offsets", Py_NewRef(offsets));
    csr.Set("_certificate", certificate.Take());
    csr.Set("_identity", PyType_GenericAlloc(&PyBaseObject_Type, 0));
    groups = csr.Take();
    if (!groups) return nullptr;
    const auto explicit_count = PyMemoryView_GET_BUFFER(values)->len / 4;
    if (explicit_count > ordinary_count || replay < 0 || replay > count ||
        PyTuple_GET_SIZE(descriptors) != count + 1 - replay)
      throw std::invalid_argument("compiler projection cardinalities disagree");
    {
      SymbolicAttribute first_effects(PyTuple_GET_ITEM(descriptors, 0), "effects");
      if (!SymbolicTupleSize(first_effects.value) && explicit_count != ordinary_count)
        throw std::invalid_argument("empty default descriptor has implicit members");
    }
    const auto* bounds = static_cast<const std::uint32_t*>(PyMemoryView_GET_BUFFER(offsets)->buf);
    if (bounds[count - replay] != explicit_count - replay)
      throw std::invalid_argument("compiler projection replay suffix must contain singleton rows");
    PublishedObject shape(PyTuple_GET_ITEM(types, 4));
    shape.Set("ordinary_token_count", PyLong_FromSsize_t(ordinary_count));
    shape.Set("default_token_count", PyLong_FromSsize_t(ordinary_count - explicit_count));
    shape.Set("override_group_count", PyLong_FromSsize_t(count));
    shape.Set("override_token_count", PyLong_FromSsize_t(explicit_count));
    shape.Set("residual_token_count", PyLong_FromLong(0));
    shape.Set("explicit_outcome_count", PyLong_FromSsize_t(count + 1));
    PublishedObject partition(PyTuple_GET_ITEM(types, 5));
    partition.Set("tokenizer_fingerprint", Py_NewRef(fingerprint.value));
    partition.Set("ordinary_token_ids", Py_NewRef(tokens.value));
    partition.Set("default_outcome", PyLong_FromLong(0));
    partition.Set("override_groups", groups); groups = nullptr;
    partition.Set("residual_token_ids", PyTuple_New(0));
    partition.Set("semantic_cache_key", Py_NewRef(key));
    partition.Set("shape", shape.Take());
    partition.Set("_artifact_fingerprint_cache", Py_NewRef(Py_None));
    partition.Set("_ordinary_token_universe", Py_NewRef(universe));
    partition.Set("_override_by_token", Py_NewRef(Py_None));
    PublishedObject projection(PyTuple_GET_ITEM(types, 6));
    projection.Set("selector_partition", partition.Take());
    projection.Set("selector_effects", Py_NewRef(descriptors));
    projection.Set("exact_replay_selector_count", PyLong_FromSsize_t(replay));
    projection.Set("namespace_certificate", Py_NewRef(namespaces));
    projection.Set("packed_replay_token_ids", PySequence_GetSlice(values, explicit_count - replay, explicit_count));
    projection.Set("_compiler_payload_bytes", Py_NewRef(Py_None));
    return projection.Take();
  } catch (const std::bad_alloc&) { Py_XDECREF(groups); return PyErr_NoMemory();
  } catch (const std::exception& e) { Py_XDECREF(groups); if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); return nullptr; }
}

PyObject* PrepareActiveLabelGeometry(PyObject*, PyObject* args) {
  PyObject *edges_object, *offsets_object, *kinds_object, *values_object,
           *partitions_object, *active_object;
  if (!PyArg_ParseTuple(args, "OOOOOO", &edges_object, &offsets_object,
      &kinds_object, &values_object, &partitions_object, &active_object)) return nullptr;
  std::array<Buffer, 6> input;
  PyObject* objects[] = {edges_object, offsets_object, kinds_object, values_object,
                        partitions_object, active_object};
  for (std::size_t i = 0; i < input.size(); ++i)
    if (!AcquireBuffer(objects[i], i == 2 ? 1 : (i == 5 ? 8 : 4),
                       "packed label column", &input[i])) return nullptr;
  const auto cores = Size<std::uint32_t>(input[4]);
  const auto offset_count = Size<std::uint32_t>(input[1]);
  const auto labels = Size<std::uint32_t>(input[3]);
  const auto active_count = Size<std::int64_t>(input[5]);
  if (Size<std::uint32_t>(input[0]) != cores + 1 || !offset_count ||
      offset_count - 1 > UINT32_MAX || labels > UINT32_MAX ||
      Size<std::uint8_t>(input[2]) != labels) {
    PyErr_SetString(PyExc_ValueError, "packed label columns have inconsistent shapes"); return nullptr;
  }
  const auto* edges = Data<std::uint32_t>(input[0]);
  const auto* offsets = Data<std::uint32_t>(input[1]);
  const auto* kinds = Data<std::uint8_t>(input[2]);
  const auto* values = Data<std::uint32_t>(input[3]);
  const auto* partitions = Data<std::uint32_t>(input[4]);
  const auto* active = Data<std::int64_t>(input[5]);
  // Five final columns; no expanded label->edge->core join or Python IDs.
  std::array<std::vector<std::uint64_t>, 5> output;
  auto& ordinary = output[0]; auto& special = output[1];
  auto& label_ids = output[2]; auto& core_edges = output[3];
  auto& label_offsets = output[4];
  std::string failure;
  Py_BEGIN_ALLOW_THREADS
  try {
    if (!OrderedOffsets(edges, cores + 1, offset_count - 1) ||
        !OrderedOffsets(offsets, offset_count, labels))
      throw std::invalid_argument("packed label CSR offsets are invalid");
    core_edges.reserve(active_count + 1); core_edges.push_back(0);
    label_offsets.push_back(0);
    for (std::size_t i = 0; i < active_count; ++i) {
      if (active[i] < 0 || static_cast<std::uint64_t>(active[i]) >= cores ||
          (i && active[i] <= active[i-1]))
        throw std::invalid_argument("active label cores must be sorted unique valid IDs");
      const auto core = active[i];
      const auto prefix = static_cast<std::uint64_t>(partitions[core]) << 32;
      for (auto e = edges[core]; e < edges[core+1]; ++e) {
        for (auto l = offsets[e]; l < offsets[e+1]; ++l) {
          if (kinds[l] == 0) ordinary.push_back(prefix | values[l]);
          else if (kinds[l] == 1) special.push_back(values[l]);
          else throw std::invalid_argument("unknown packed label kind");
        }
        label_offsets.push_back(label_offsets.back() + offsets[e+1] - offsets[e]);
      }
      core_edges.push_back(core_edges.back() + edges[core+1] - edges[core]);
    }
    for (std::size_t i = 0; i < 2; ++i) {
      auto& column = output[i];
      std::sort(column.begin(), column.end());
      column.erase(std::unique(column.begin(), column.end()), column.end());
    }
    label_ids.reserve(label_offsets.back());
    for (std::size_t i = 0; i < active_count; ++i) {
      const auto core = active[i];
      const auto prefix = static_cast<std::uint64_t>(partitions[core]) << 32;
      for (auto l = offsets[edges[core]]; l < offsets[edges[core+1]]; ++l) {
        label_ids.push_back(kinds[l] == 0
            ? std::lower_bound(ordinary.begin(), ordinary.end(), prefix | values[l]) - ordinary.begin()
            : ordinary.size() + std::size_t(std::lower_bound(special.begin(), special.end(), values[l]) - special.begin()));
      }
    }
  } catch (const std::exception& error) { failure = error.what(); }
  Py_END_ALLOW_THREADS
  if (!failure.empty()) { PyErr_SetString(PyExc_ValueError, failure.c_str()); return nullptr; }
  auto* result = PyTuple_New(output.size());
  if (!result) return nullptr;
  for (std::size_t i = 0; i < output.size(); ++i) {
    if (output[i].size() > static_cast<std::size_t>(PY_SSIZE_T_MAX) / 8) {
      Py_DECREF(result); return PyErr_NoMemory();
    }
    auto* column = PyBytes_FromStringAndSize(reinterpret_cast<const char*>(output[i].data()), output[i].size() * 8);
    if (!column) { Py_DECREF(result); return nullptr; }
    PyTuple_SET_ITEM(result, i, column);
  }
  return result;
}

PyObject* PrepareSchemaSemanticColumns(PyObject*, PyObject* args) {
  PyObject *edges_object, *offsets_object, *choices_object, *alternatives_object,
           *occurrences_object, *depths_object, *counts_object;
  if (!PyArg_ParseTuple(args, "OOOOOOO", &edges_object, &offsets_object, &choices_object,
      &alternatives_object, &occurrences_object, &depths_object, &counts_object)) return nullptr;
  std::array<Buffer, 7> input;
  PyObject* objects[] = {edges_object, offsets_object, choices_object, alternatives_object,
                        occurrences_object, depths_object, counts_object};
  for (std::size_t i = 0; i < input.size(); ++i)
    if (!AcquireBuffer(objects[i], i >= 5 ? 8 : 4, "schema semantic column", &input[i])) return nullptr;
  const auto cores_plus_one = Size<std::uint32_t>(input[0]);
  const auto edges_plus_one = Size<std::uint32_t>(input[1]);
  const auto events = Size<std::uint32_t>(input[2]);
  const auto specs = Size<std::int64_t>(input[5]);
  if (!cores_plus_one || !edges_plus_one || events > UINT32_MAX || edges_plus_one - 1 > UINT32_MAX ||
      Size<std::uint32_t>(input[3]) != events || Size<std::uint32_t>(input[4]) != events ||
      Size<std::int64_t>(input[6]) != specs) {
    PyErr_SetString(PyExc_ValueError, "schema semantic columns have inconsistent shapes"); return nullptr;
  }
  const auto* edges = Data<std::uint32_t>(input[0]);
  const auto* offsets = Data<std::uint32_t>(input[1]);
  const auto* choices = Data<std::uint32_t>(input[2]);
  const auto* alternatives = Data<std::uint32_t>(input[3]);
  const auto* occurrences = Data<std::uint32_t>(input[4]);
  const auto* depths = Data<std::int64_t>(input[5]);
  const auto* counts = Data<std::int64_t>(input[6]);
  std::array<std::vector<std::int64_t>, 6> output;
  std::string failure;
  Py_BEGIN_ALLOW_THREADS
  try {
    if (!OrderedOffsets(edges, cores_plus_one, edges_plus_one - 1) ||
        !OrderedOffsets(offsets, edges_plus_one, events))
      throw std::invalid_argument("schema semantic CSR offsets are invalid");
    output[0].resize(cores_plus_one - 1);
    output[1].assign(offsets, offsets + edges_plus_one);
    for (std::size_t i = 2; i < output.size(); ++i) output[i].resize(events);
    std::vector<std::uint64_t> keys, edge_keys;
    for (std::size_t core = 0; core + 1 < cores_plus_one; ++core) {
      const auto first = offsets[edges[core]], last = offsets[edges[core+1]];
      keys.clear();
      keys.reserve(last - first);
      for (auto e = first; e < last; ++e)
        keys.push_back((static_cast<std::uint64_t>(choices[e]) << 32) | occurrences[e]);
      std::sort(keys.begin(), keys.end());
      keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
      output[0][core] = keys.size();
      for (auto edge = edges[core]; edge < edges[core+1]; ++edge) {
        edge_keys.clear();
        for (auto e = offsets[edge]; e < offsets[edge+1]; ++e) {
          const auto choice = choices[e];
          if (choice >= specs) throw std::invalid_argument("semantic choice id is outside its schema spec table");
          if (counts[choice] <= 0 || alternatives[e] >= static_cast<std::uint64_t>(counts[choice]))
            throw std::invalid_argument("semantic alternative id is outside its schema spec");
          const auto key = (static_cast<std::uint64_t>(choice) << 32) | occurrences[e];
          edge_keys.push_back(key);
          output[2][e] = std::lower_bound(keys.begin(), keys.end(), key) - keys.begin();
          output[3][e] = alternatives[e];
          output[4][e] = depths[choice];
          output[5][e] = counts[choice];
        }
        if (edge_keys.size() > 1) {
          std::sort(edge_keys.begin(), edge_keys.end());
          if (std::adjacent_find(edge_keys.begin(), edge_keys.end()) != edge_keys.end())
            throw std::invalid_argument("one edge crosses the same semantic occurrence twice");
        }
      }
    }
  } catch (const std::exception& error) { failure = error.what(); }
  Py_END_ALLOW_THREADS
  if (!failure.empty()) { PyErr_SetString(PyExc_ValueError, failure.c_str()); return nullptr; }
  auto* result = PyTuple_New(output.size());
  if (!result) return nullptr;
  for (std::size_t i = 0; i < output.size(); ++i) {
    if (output[i].size() > static_cast<std::size_t>(PY_SSIZE_T_MAX) / 8) { Py_DECREF(result); return PyErr_NoMemory(); }
    auto* column = PyBytes_FromStringAndSize(reinterpret_cast<const char*>(output[i].data()), output[i].size() * 8);
    if (!column) { Py_DECREF(result); return nullptr; }
    PyTuple_SET_ITEM(result, i, column);
  }
  return result;
}

// Classifier publication uses the same compiler-owned decoded memberships as
// reduction. Discover each immutable row once, retain its owner, and copy each
// required occurrence directly to the final bytes allocation without a Python
// per-row loop or a bytearray -> bytes full-payload copy.
PyObject* ClassifierColumnBytes(const std::vector<std::uint32_t>& rows) {
#if PY_LITTLE_ENDIAN
  return SymbolicBytes(rows);
#else
  if (rows.size() > static_cast<std::size_t>(PY_SSIZE_T_MAX) / 4) {
    PyErr_SetString(PyExc_OverflowError, "classifier column length overflow"); return nullptr;
  }
  auto* result = PyBytes_FromStringAndSize(nullptr, rows.size() * 4);
  if (!result) return nullptr;
  auto* data = reinterpret_cast<unsigned char*>(PyBytes_AS_STRING(result));
  for (auto value : rows) for (unsigned shift = 0; shift < 32; shift += 8)
    *data++ = static_cast<unsigned char>(value >> shift);
  return result;
#endif
}

// A compiler CSR is borrowed as two immutable columns. Legacy tuples keep
// their public/reference contract, without forcing the native path to box
// an outcome, rope, identity and membership for every occurrence.
struct PackedPartitionGroups {
  PyObject* groups;
  ColdPyOwner csr{nullptr};
  const char* data = nullptr;
  const std::uint32_t* offsets = nullptr;
  Py_ssize_t count = 0;
  explicit PackedPartitionGroups(PyObject* value) : groups(value) {
    if (PyTuple_CheckExact(value)) { count = PyTuple_GET_SIZE(value); return; }
    csr.value = PyObject_GetAttrString(value, "_packed_csr");
    if (!csr.value || !PyTuple_CheckExact(csr.value) || PyTuple_GET_SIZE(csr.value) != 2)
      throw std::invalid_argument("packed partition requires a tuple or immutable CSR");
    auto* raw = PyTuple_GET_ITEM(csr.value, 0);
    const auto* bounds = ImmutableNativeU32View(PyTuple_GET_ITEM(csr.value, 1));
    if (!PyBytes_CheckExact(raw) || PyBytes_GET_SIZE(raw) % 4 || !bounds || bounds->len < 4)
      throw std::invalid_argument("invalid packed CSR columns");
    data = PyBytes_AS_STRING(raw);
    offsets = static_cast<const std::uint32_t*>(bounds->buf);
    count = bounds->len / 4 - 1;
    if (count >= UINT32_MAX || offsets[0] || offsets[count] != PyBytes_GET_SIZE(raw) / 4)
      throw std::invalid_argument("packed CSR bounds differ");
    for (Py_ssize_t i = 0; i < count; ++i)
      if (offsets[i] >= offsets[i + 1]) throw std::invalid_argument("invalid packed CSR row");
  }
  std::uint32_t Size(Py_ssize_t row) const { return offsets[row + 1] - offsets[row]; }
  const char* Data(Py_ssize_t row) const { return data + 4ULL * offsets[row]; }
};

// Exact native row interning. Bucket metadata is O(1), not a content digest;
// collisions always compare the complete immutable row. Only distinct rows
// are published as Python bytes, never every partition occurrence.
struct ColdRowIndex {
  struct Row { const char* data; std::size_t size; std::uint32_t next; };
  std::vector<Row> rows;
  std::unordered_map<std::uint64_t, std::uint32_t> buckets;
  std::pair<std::uint32_t, bool> Intern(const char* data, std::size_t size) {
    std::uint32_t first = 0, last = 0;
    if (size) { std::memcpy(&first, data, 4); std::memcpy(&last, data + size - 4, 4); }
    auto key = (std::uint64_t(first) << 32) | last;
    key ^= std::uint64_t(size) * 0x9e3779b97f4a7c15ULL;
    key ^= key >> 30; key *= 0xbf58476d1ce4e5b9ULL; key ^= key >> 27;
    auto& head = buckets.try_emplace(key, UINT32_MAX).first->second;
    for (auto id = head; id != UINT32_MAX; id = rows[id].next)
      if (rows[id].size == size && (!size || !std::memcmp(rows[id].data, data, size))) return {id, false};
    if (rows.size() >= UINT32_MAX) throw std::overflow_error("too many membership rows");
    const auto id = static_cast<std::uint32_t>(rows.size());
    rows.push_back({data, size, head}); head = id;
    return {id, true};
  }
};

PyObject* BuildCanonicalClassifierColumns(PyObject*, PyObject* args) {
  PyObject* partitions;
  int shared_rows = 0;
  if (!PyArg_ParseTuple(args, "O|p", &partitions, &shared_rows)) return nullptr;
  try {
    const auto count = SymbolicTupleSize(partitions);
    PublicationNames<5> names({"default_outcome", "override_groups", "artifact_fingerprint",
                               "count", "uint32_be"});
    ColdPyOwner owners(PyList_New(0)), fingerprints(PyTuple_New(count));
    if (!names.valid() || !owners.value || !fingerprints.value) throw std::bad_alloc();
    std::vector<std::uint32_t> defaults, partition_offsets{0}, outcomes, membership_offsets{0};
    defaults.reserve(count); partition_offsets.reserve(count + 1);
    struct Row { const char* data; std::size_t size, encoded_size; std::uint32_t id = 0; };
    std::unordered_map<PyObject*, Row> materialized;
    ColdRowIndex numeric_rows;
    std::vector<std::uint32_t> numeric_ids;
    std::vector<Row> occurrences;
    std::vector<std::uint32_t> row_ids;
    std::size_t total_bytes = 0;
    std::uint64_t encoded_bytes = 0;
    const auto integer = [](PyObject* value) {
      ColdPyOwner number(PyNumber_Long(value));
      if (!number.value) throw std::invalid_argument("invalid classifier integer");
      return static_cast<std::uint32_t>(SymbolicInteger(number.value, 0, UINT32_MAX));
    };
    for (Py_ssize_t p = 0; p < count; ++p) {
      auto* partition = PyTuple_GET_ITEM(partitions, p);
      SymbolicAttribute def(partition, "default_outcome", names[0]);
      SymbolicAttribute groups(partition, "override_groups", names[1]);
      SymbolicAttribute fingerprint(partition, "artifact_fingerprint", names[2]);
      defaults.push_back(integer(def.value));
      Py_INCREF(fingerprint.value); PyTuple_SET_ITEM(fingerprints.value, p, fingerprint.value);
      PackedPartitionGroups source(groups.value);
      // A public getter may return a temporary CSR. Keep its immutable bytes
      // alive through interning and the final GIL-free copy, not just this row.
      if (source.csr.value && PyList_Append(owners.value, source.csr.value) < 0) throw std::bad_alloc();
      const auto size = source.count;
      for (Py_ssize_t g = 0; g < size; ++g) {
        auto* group = source.data ? nullptr : PyTuple_GET_ITEM(groups.value, g);
        if (group && SymbolicTupleSize(group) != 2) throw std::invalid_argument("invalid classifier override group");
        auto* membership = group ? PyTuple_GET_ITEM(group, 1) : nullptr;
        auto found = materialized.find(membership);
        bool new_row = found == materialized.end();
        Row row;
        if (source.data) {
          const auto bytes = 4ULL * source.Size(g);
          const auto known = numeric_rows.Intern(source.Data(g), bytes);
          if (known.second) numeric_ids.push_back(static_cast<std::uint32_t>(occurrences.size()));
          row = {source.Data(g), bytes, bytes, numeric_ids[known.first]};
          new_row = known.second;
        } else if (found != materialized.end()) row = found->second;
        else {
          SymbolicAttribute cardinality(membership, "count", names[3]);
          SymbolicAttribute raw(membership, "uint32_be", names[4]);
          const auto n = SymbolicInteger(cardinality.value, 0, UINT32_MAX);
          if (!PyBytes_CheckExact(raw.value) || static_cast<std::uint64_t>(PyBytes_GET_SIZE(raw.value)) != 4 * static_cast<std::uint64_t>(n))
            throw std::invalid_argument("canonical classifier membership length changed");
          row = {PyBytes_AS_STRING(raw.value), static_cast<std::size_t>(PyBytes_GET_SIZE(raw.value)), 0};
          row.encoded_size = row.size;
          if (PyList_Append(owners.value, raw.value) < 0 || PyList_Append(owners.value, membership) < 0) throw std::bad_alloc();
          row.id = static_cast<std::uint32_t>(occurrences.size());
          materialized.emplace(membership, row);
        }
        if (row.size > static_cast<std::size_t>(PY_SSIZE_T_MAX) - total_bytes ||
            row.size / 4 > UINT32_MAX - total_bytes / 4 || outcomes.size() >= UINT32_MAX ||
            row.encoded_size > UINT64_MAX - encoded_bytes)
          throw std::overflow_error("canonical classifier column capacity exceeded");
        encoded_bytes += row.encoded_size;
        if (!shared_rows || new_row) {
          total_bytes += row.size;
          occurrences.push_back(row);
          membership_offsets.push_back(static_cast<std::uint32_t>(total_bytes / 4));
        }
        row_ids.push_back(row.id);
        outcomes.push_back(source.data ? static_cast<std::uint32_t>(g + 1) : integer(PyTuple_GET_ITEM(group, 0)));
      }
      partition_offsets.push_back(static_cast<std::uint32_t>(outcomes.size()));
    }
    ColdPyOwner payload(PyBytes_FromStringAndSize(nullptr, total_bytes));
    if (!payload.value) throw std::bad_alloc();
    auto* destination = PyBytes_AS_STRING(payload.value);
    // Only immutable owned bytes and native descriptors are touched without
    // the GIL. No Python getter, allocator, or publication in this copy phase.
    auto* saved = PyEval_SaveThread();
    for (const auto& row : occurrences) {
      if (row.size) std::memcpy(destination, row.data, row.size);
      destination += row.size;
    }
    PyEval_RestoreThread(saved);
    ColdPyOwner a(ClassifierColumnBytes(defaults)), b(ClassifierColumnBytes(partition_offsets)),
                c(ClassifierColumnBytes(outcomes)), d(ClassifierColumnBytes(membership_offsets));
    if (!a.value || !b.value || !c.value || !d.value) throw std::bad_alloc();
    if (shared_rows) {
      ColdPyOwner ids(ClassifierColumnBytes(row_ids));
      if (!ids.value) throw std::bad_alloc();
      return Py_BuildValue("OOOOOKOO", a.value, b.value, c.value, d.value,
          payload.value, static_cast<unsigned long long>(encoded_bytes), fingerprints.value, ids.value);
    }
    return Py_BuildValue("OOOOOKO", a.value, b.value, c.value, d.value,
                         payload.value, static_cast<unsigned long long>(encoded_bytes), fingerprints.value);
  } catch (const std::bad_alloc&) { return PyErr_NoMemory();
  } catch (const std::exception& e) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); return nullptr; }
}

// Construction-only native union storage. No member identity, NumPy gather,
// full member/ordinal publication, or per-union vocabulary allocation.
struct CompactUnionData {
  std::string encoding;
  std::vector<std::uint8_t> payload;
  std::uint32_t count = 0, universe = 0;
};
struct NativeCompactUnion {
  PyObject_HEAD
  std::shared_ptr<const CompactUnionData>* data;
};
PyTypeObject kNativeCompactUnionType = {PyVarObject_HEAD_INIT(nullptr, 0)};
void DeleteNativeCompactUnion(PyObject* self) {
  delete reinterpret_cast<NativeCompactUnion*>(self)->data;
  Py_TYPE(self)->tp_free(self);
}
PyObject* CompactUnionField(PyObject* self, void* closure) {
  const auto& row = **reinterpret_cast<NativeCompactUnion*>(self)->data;
  switch (reinterpret_cast<std::uintptr_t>(closure)) {
    case 0: return PyUnicode_FromString(row.encoding.c_str());
    case 1: return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(row.payload.data()), row.payload.size());
    case 2: return PyLong_FromUnsignedLong(row.count);
    case 3: return PyLong_FromUnsignedLong(row.universe);
    default: return PyLong_FromSize_t(sizeof(row) + row.payload.capacity());
  }
}
PyGetSetDef kCompactUnionFields[] = {
  {const_cast<char*>("encoding"), CompactUnionField, nullptr, nullptr, reinterpret_cast<void*>(0)},
  {const_cast<char*>("payload"), CompactUnionField, nullptr, nullptr, reinterpret_cast<void*>(1)},
  {const_cast<char*>("count"), CompactUnionField, nullptr, nullptr, reinterpret_cast<void*>(2)},
  {const_cast<char*>("universe_count"), CompactUnionField, nullptr, nullptr, reinterpret_cast<void*>(3)},
  {const_cast<char*>("resident_bytes"), CompactUnionField, nullptr, nullptr, reinterpret_cast<void*>(4)},
  {nullptr, nullptr, nullptr, nullptr, nullptr}
};
struct CompactUnionWorkspace {
  std::mutex mutex;
  std::vector<std::uint32_t> ordinary;
  std::vector<std::int32_t> inverse;
  std::vector<std::uint64_t> bits;
  std::vector<std::uint32_t> touched, ordinals;
  std::unordered_map<std::string, std::shared_ptr<const CompactUnionData>> rows;
  std::size_t row_bytes = 0;
  // Borrow the immutable input column, not a newly boxed membership key.
  // Entries and their Python byte owners are managed only with the GIL.
  struct Input { PyObject* owner; std::shared_ptr<const CompactUnionData> row; };
  std::unordered_multimap<Py_hash_t, Input> inputs;
  std::size_t input_bytes = 0;
  void ClearInputs() {
    for (const auto& entry : inputs) Py_DECREF(entry.second.owner);
    inputs.clear(); input_bytes = 0;
  }
  ~CompactUnionWorkspace() { ClearInputs(); }
};
constexpr const char* kCompactUnionWorkspaceName = "dconstrain._core.ColdCompactUnionWorkspace";
void DeleteCompactUnionWorkspace(PyObject* object) {
  delete static_cast<CompactUnionWorkspace*>(PyCapsule_GetPointer(object, kCompactUnionWorkspaceName));
}
PyObject* CreateCompactUnionWorkspace(PyObject*, PyObject* ordinary) {
  Buffer source;
  if (!AcquireBuffer(ordinary, 4, "ordinary universe", &source)) return nullptr;
  try {
    auto value = std::make_unique<CompactUnionWorkspace>();
    const auto n = Size<std::uint32_t>(source);
    if (n > INT32_MAX) throw std::invalid_argument("compact union universe exceeds int32");
    const auto* input = Data<std::uint32_t>(source);
    value->ordinary.assign(input, input + n);
    for (std::size_t i = 1; i < n; ++i)
      if (input[i] <= input[i-1]) throw std::invalid_argument("ordinary universe is not sorted unique");
    if (n && input[n-1] < std::min<std::size_t>(4 * 1024 * 1024, std::max<std::size_t>(4096, 8*n))) {
      value->inverse.assign(static_cast<std::size_t>(input[n-1]) + 1, -1);
      for (std::size_t i = 0; i < n; ++i) value->inverse[input[i]] = static_cast<std::int32_t>(i);
    }
    value->bits.assign((n + 63) / 64, 0);
    auto* capsule = PyCapsule_New(value.get(), kCompactUnionWorkspaceName, DeleteCompactUnionWorkspace);
    if (capsule) value.release();
    return capsule;
  } catch (const std::bad_alloc&) { return PyErr_NoMemory();
  } catch (const std::exception& e) { PyErr_SetString(PyExc_ValueError, e.what()); return nullptr; }
}
PyObject* BuildCompactMembershipUnion(PyObject*, PyObject* args) {
  PyObject *owner, *payloads;
  if (!PyArg_ParseTuple(args, "OO", &owner, &payloads)) return nullptr;
  auto* work = static_cast<CompactUnionWorkspace*>(PyCapsule_GetPointer(owner, kCompactUnionWorkspaceName));
  if (!work) return nullptr;
  std::vector<std::pair<const std::uint8_t*, std::size_t>> inputs;
  try {
    const auto n = SymbolicTupleSize(payloads);
    inputs.reserve(n);
    for (Py_ssize_t i = 0; i < n; ++i) {
      auto* raw = PyTuple_GET_ITEM(payloads, i);
      if (!PyBytes_CheckExact(raw) || PyBytes_GET_SIZE(raw) % 4)
        throw std::invalid_argument("compact union requires immutable uint32 membership bytes");
      inputs.emplace_back(reinterpret_cast<const std::uint8_t*>(PyBytes_AS_STRING(raw)), PyBytes_GET_SIZE(raw) / 4);
    }
  } catch (const std::bad_alloc&) { return PyErr_NoMemory();
  } catch (const std::exception& e) { PyErr_SetString(PyExc_ValueError, e.what()); return nullptr; }
  std::shared_ptr<const CompactUnionData> result;
  Py_hash_t input_hash = 0;
  PyObject* input_owner = nullptr;
  if (inputs.size() == 1) {
    input_owner = PyTuple_GET_ITEM(payloads, 0);
    input_hash = PyObject_Hash(input_owner);  // cached bytes-table bucket, never a SHA
    if (input_hash == -1 && PyErr_Occurred()) return nullptr;
    const auto range = work->inputs.equal_range(input_hash);
    for (auto i = range.first; i != range.second; ++i) {
      auto* previous = i->second.owner;
      if (previous == input_owner ||
          (PyBytes_GET_SIZE(previous) == PyBytes_GET_SIZE(input_owner) &&
           std::memcmp(PyBytes_AS_STRING(previous), PyBytes_AS_STRING(input_owner), PyBytes_GET_SIZE(previous)) == 0)) {
        result = i->second.row; break;
      }
    }
  }
  std::exception_ptr error;
  if (!result) {
    auto* saved = PyEval_SaveThread();
    try {
    std::lock_guard<std::mutex> lock(work->mutex);
    struct ClearTouched {
      CompactUnionWorkspace& w;
      ~ClearTouched() { for (auto word : w.touched) w.bits[word] = 0; w.touched.clear(); w.ordinals.clear(); }
    } clear{*work};
    for (const auto& input : inputs) {
      for (std::size_t i = 0; i < input.second; ++i) {
        const auto* p = input.first + 4*i;
        const std::uint32_t token = (std::uint32_t(p[0]) << 24) | (std::uint32_t(p[1]) << 16) |
                                   (std::uint32_t(p[2]) << 8) | p[3];
        std::size_t ordinal;
        if (!work->inverse.empty()) {
          if (token >= work->inverse.size() || work->inverse[token] < 0)
            throw std::invalid_argument("compact union token outside ordinary universe");
          ordinal = work->inverse[token];
        } else {
          auto found = std::lower_bound(work->ordinary.begin(), work->ordinary.end(), token);
          if (found == work->ordinary.end() || *found != token)
            throw std::invalid_argument("compact union token outside ordinary universe");
          ordinal = static_cast<std::size_t>(found - work->ordinary.begin());
        }
        auto& word = work->bits[ordinal / 64];
        const auto bit = std::uint64_t(1) << (ordinal % 64);
        if (word & bit) throw std::invalid_argument("packed CSR memberships are not disjoint");
        if (!word) work->touched.push_back(static_cast<std::uint32_t>(ordinal / 64));
        word |= bit;
      }
    }
    std::sort(work->touched.begin(), work->touched.end());
    for (auto index : work->touched) {
      auto bits = work->bits[index];
      while (bits) {
        const auto bit = static_cast<unsigned>(__builtin_ctzll(bits));
        work->ordinals.push_back(64 * index + bit);
        bits &= bits - 1;
      }
    }
    const auto count = work->ordinals.size(), universe = work->ordinary.size();
    std::size_t runs = 0, complement_runs = 0, previous = 0;
    for (std::size_t i = 0; i < count; ++i) {
      auto ordinal = work->ordinals[i];
      if (!i || ordinal != previous + 1) ++runs;
      if (ordinal > (i ? previous + 1 : 0)) ++complement_runs;
      previous = ordinal;
    }
    if ((!count && universe) || (count && previous + 1 < universe)) ++complement_runs;
    auto selected = std::min({std::make_pair(4*count, std::string("sparse")),
        std::make_pair(4*(universe-count), std::string("complement_sparse")),
        std::make_pair((universe+7)/8, std::string("bitmap")),
        std::make_pair(8*runs, std::string("ranges")),
        std::make_pair(8*complement_runs, std::string("complement_ranges"))});
    auto value = std::make_shared<CompactUnionData>();
    value->encoding = selected.second; value->count = count; value->universe = universe;
    value->payload.reserve(selected.first);
    const auto append = [&](std::uint32_t x) {
      const auto* bytes = reinterpret_cast<const std::uint8_t*>(&x);
      value->payload.insert(value->payload.end(), bytes, bytes + 4);
    };
    if (selected.second == "bitmap") {
      value->payload.resize(selected.first, 0);
      for (auto index : work->touched) {
        auto word = work->bits[index];
        for (unsigned byte = 0; byte < 8 && 8*index + byte < value->payload.size(); ++byte)
          value->payload[8*index + byte] = static_cast<std::uint8_t>(word >> (8*byte));
      }
    } else if (selected.second == "sparse") {
      for (auto ordinal : work->ordinals) append(work->ordinary[ordinal]);
    } else if (selected.second == "ranges") {
      for (std::size_t i = 0; i < count;) {
        const auto begin = work->ordinals[i++];
        auto end = begin + 1;
        while (i < count && work->ordinals[i] == end) { ++i; ++end; }
        append(begin); append(end);
      }
    } else {
      std::uint32_t begin = 0;
      const auto gap = [&](std::uint32_t end) {
        if (begin == end) return;
        if (selected.second == "complement_ranges") { append(begin); append(end); }
        else for (auto ordinal = begin; ordinal < end; ++ordinal) append(work->ordinary[ordinal]);
      };
      for (auto ordinal : work->ordinals) { gap(ordinal); begin = ordinal + 1; }
      gap(static_cast<std::uint32_t>(universe));
    }
    // The compact spelling is an exact native key; no full member identity
    // or cross-schema cache is produced. Bound construction memo residency.
    std::string key = value->encoding;
    key.push_back('\0');
    if (!value->payload.empty())
      key.append(reinterpret_cast<const char*>(value->payload.data()), value->payload.size());
    auto known = work->rows.find(key);
    if (known != work->rows.end()) result = known->second;
    else {
      if (work->rows.size() >= 256 || work->row_bytes + 2*key.size() > (8U << 20)) {
        work->rows.clear(); work->row_bytes = 0;
      }
      result = value;
      if (2*key.size() <= (8U << 20)) {
        work->row_bytes += 2*key.size();
        work->rows.emplace(std::move(key), result);
      }
    }
    } catch (...) { error = std::current_exception(); }
    PyEval_RestoreThread(saved);
    if (!error && input_owner && PyBytes_GET_SIZE(input_owner) <= (8U << 20)) {
      try {
        const auto bytes = static_cast<std::size_t>(PyBytes_GET_SIZE(input_owner));
        if (work->inputs.size() >= 256 || work->input_bytes + bytes > (8U << 20)) work->ClearInputs();
        work->inputs.emplace(input_hash, CompactUnionWorkspace::Input{input_owner, result});
        Py_INCREF(input_owner); work->input_bytes += bytes;
      } catch (...) { error = std::current_exception(); }
    }
  }
  if (error) {
    try { std::rethrow_exception(error); }
    catch (const std::bad_alloc&) { return PyErr_NoMemory(); }
    catch (const std::exception& e) { PyErr_SetString(PyExc_ValueError, e.what()); return nullptr; }
  }
  auto* output = PyObject_New(NativeCompactUnion, &kNativeCompactUnionType);
  if (!output) return nullptr;
  output->data = nullptr;
  try { output->data = new std::shared_ptr<const CompactUnionData>(std::move(result)); }
  catch (const std::bad_alloc&) { Py_DECREF(output); return PyErr_NoMemory(); }
  return reinterpret_cast<PyObject*>(output);
}

PyObject* MaterializeCompactTokenSet(PyObject*, PyObject* args) {
  const char* encoding;
  PyObject *payload, *ordinary;
  Py_ssize_t count, universe_count;
  int complement, big_endian = 0;
  if (!PyArg_ParseTuple(args, "sOOnnp|p", &encoding, &payload, &ordinary,
                        &count, &universe_count, &complement, &big_endian)) return nullptr;
  try {
    if (count < 0 || count > universe_count || universe_count < 0)
      throw std::invalid_argument("invalid compact token-set cardinality");
    if (!PyBytes_CheckExact(payload)) throw std::invalid_argument("compact token-set payload must be immutable bytes");
    Buffer universe;
    if (PyObject_GetBuffer(ordinary, &universe.value, PyBUF_FORMAT | PyBUF_C_CONTIGUOUS) < 0) return nullptr;
    universe.acquired = true;
    const auto width = universe.value.itemsize;
    const std::string_view format(universe.value.format ? universe.value.format : "");
    if (universe.value.ndim != 1 || (width != 4 && width != 8) ||
        universe.value.len / width != universe_count ||
        (format != "i" && format != "I" && format != "l" && format != "L" && format != "q" && format != "Q"))
      throw std::invalid_argument("compact token set requires its native integer universe");
    std::string_view mode(encoding);
    bool stored_complement = false;
    if (mode.substr(0, 11) == "complement_") { stored_complement = true; mode.remove_prefix(11); }
    const bool invert = stored_complement != bool(complement);
    const auto expected = complement ? universe_count - count : count;
    const auto size = PyBytes_GET_SIZE(payload);
    const auto* input = reinterpret_cast<const unsigned char*>(PyBytes_AS_STRING(payload));
    const auto read_u32 = [](const unsigned char* p) { std::uint32_t v; std::memcpy(&v, p, 4); return v; };
    if (mode == "sparse") {
      if (size % 4) throw std::invalid_argument("compact sparse token-set width mismatch");
      if (!invert) {
        if (size / 4 != expected) throw std::invalid_argument("compact token-set materialization changed cardinality");
        if (!big_endian || !PY_LITTLE_ENDIAN) {
          Py_INCREF(payload); return payload;  // Already the final immutable column.
        }
      }
    } else if (mode == "bitmap") {
      if (size != universe_count / 8 + (universe_count % 8 != 0))
        throw std::invalid_argument("compact token-set bitmap width mismatch");
    } else if (mode == "ranges") {
      if (size % 8) throw std::invalid_argument("compact token-set range payload is malformed");
    } else throw std::invalid_argument("unknown compact token-set encoding");
    if (expected > PY_SSIZE_T_MAX / 4) throw std::overflow_error("compact token-set result size overflow");
    ColdPyOwner output(PyBytes_FromStringAndSize(nullptr, expected * 4));
    if (!output.value) throw std::bad_alloc();
    auto* data = reinterpret_cast<unsigned char*>(PyBytes_AS_STRING(output.value));
    const auto* source = static_cast<const unsigned char*>(universe.value.buf);
    const bool is_signed = format == "i" || format == "l" || format == "q";
    const auto token = [&](Py_ssize_t ordinal) {
      std::uint64_t value = 0;
      if (width == 4) { std::uint32_t v; std::memcpy(&v, source + ordinal * 4, 4); value = v;
        if (is_signed && v > INT32_MAX) throw std::invalid_argument("negative ordinary token");
      } else { std::memcpy(&value, source + ordinal * 8, 8); }
      if (value > UINT32_MAX) throw std::overflow_error("ordinary token exceeds uint32");
      return static_cast<std::uint32_t>(value);
    };
    Py_ssize_t written = 0;
    const auto append = [&](std::uint32_t value) {
      if (written >= expected) throw std::invalid_argument("compact token-set materialization changed cardinality");
      auto* target = data + written * 4;
      if (big_endian) {
        target[0] = static_cast<unsigned char>(value >> 24);
        target[1] = static_cast<unsigned char>(value >> 16);
        target[2] = static_cast<unsigned char>(value >> 8);
        target[3] = static_cast<unsigned char>(value);
      } else std::memcpy(target, &value, 4);
      ++written;
    };
    const auto emit_range = [&](Py_ssize_t begin, Py_ssize_t end) {
      const auto length = end - begin;
      if (length > expected - written) throw std::invalid_argument("compact token-set materialization changed cardinality");
      if (!length) return;
      if (width == 4 && !is_signed) {
        const auto* first = source + begin * 4;
        auto* target = data + written * 4;
        if (big_endian && PY_LITTLE_ENDIAN) {
          // One span bound check, then a vectorizable endian conversion. The
          // source universe is already uint32, so no per-token range check.
          for (Py_ssize_t i = 0; i < length; ++i) {
            auto value = read_u32(first + i * 4);
            value = (value >> 24) | ((value >> 8) & 0xff00u) |
                    ((value << 8) & 0xff0000u) | (value << 24);
            std::memcpy(target + i * 4, &value, 4);
          }
        } else if (length) std::memcpy(target, first, length * 4);
        written += length;
      } else for (auto ordinal = begin; ordinal < end; ++ordinal) append(token(ordinal));
    };
    // The caller owns the validated immutable schema universe. Expand directly
    // into the result: no whole-universe Boolean mask, ordinal array or gather.
    auto* saved = PyEval_SaveThread();
    try {
      if (mode == "bitmap") {
        // Enumerate set bits in 64-bit words. Testing every vocabulary bit
        // individually makes irregular dense rows branch-misprediction bound.
        for (Py_ssize_t base = 0; base < universe_count; base += 64) {
          const auto valid = std::min<Py_ssize_t>(64, universe_count - base);
          std::uint64_t bits = 0;
#if PY_LITTLE_ENDIAN
          std::memcpy(&bits, input + base / 8, (valid + 7) / 8);
#else
          for (Py_ssize_t byte = 0; byte < (valid + 7) / 8; ++byte)
            bits |= std::uint64_t(input[base / 8 + byte]) << (8 * byte);
#endif
          if (invert) bits = ~bits;
          if (valid != 64) bits &= (std::uint64_t(1) << valid) - 1;
          if (width == 4 && !is_signed) {
            if (__builtin_popcountll(bits) > expected - written)
              throw std::invalid_argument("compact token-set materialization changed cardinality");
            const auto emit_word = [&](auto swap) {
              while (bits) {
                const auto bit = __builtin_ctzll(bits);
                auto value = read_u32(source + (base + bit) * 4);
                if constexpr (decltype(swap)::value)
                  value = (value >> 24) | ((value >> 8) & 0xff00u) |
                          ((value << 8) & 0xff0000u) | (value << 24);
                std::memcpy(data + written * 4, &value, 4); ++written;
                bits &= bits - 1;
              }
            };
            if (big_endian && PY_LITTLE_ENDIAN) emit_word(std::true_type{});
            else emit_word(std::false_type{});
          } else while (bits) {
              const auto bit = __builtin_ctzll(bits);
              append(token(base + bit));
              bits &= bits - 1;
            }
        }
      } else if (mode == "ranges") {
        Py_ssize_t cursor = 0;
        for (Py_ssize_t offset = 0; offset < size; offset += 8) {
          const Py_ssize_t begin = read_u32(input + offset), end = read_u32(input + offset + 4);
          if (begin < cursor || end < begin || end > universe_count)
            throw std::invalid_argument("compact token-set ranges are not ordered disjoint ordinals");
          emit_range(invert ? cursor : begin, invert ? begin : end);
          cursor = end;
        }
        if (invert) emit_range(cursor, universe_count);
      } else if (!invert) {
        for (Py_ssize_t offset = 0; offset < size; offset += 4) append(read_u32(input + offset));
      } else {
        // Locate excluded tokens, then copy each retained span in bulk. Sparse
        // exclusions use binary lookup; dense exclusions use a linear merge.
        Py_ssize_t cursor = 0;
        for (Py_ssize_t stored = 0; stored < size / 4; ++stored) {
          const auto excluded = read_u32(input + stored * 4);
          auto ordinal = cursor;
          if (size / 4 < universe_count / 16) {
            auto end = universe_count;
            while (ordinal < end) {
              const auto mid = ordinal + (end - ordinal) / 2;
              if (token(mid) < excluded) ordinal = mid + 1; else end = mid;
            }
          } else while (ordinal < universe_count && token(ordinal) < excluded) ++ordinal;
          if (ordinal == universe_count || token(ordinal) != excluded)
            throw std::invalid_argument("compact sparse tokens do not belong to the universe");
          emit_range(cursor, ordinal); cursor = ordinal + 1;
        }
        emit_range(cursor, universe_count);
      }
      if (written != expected) throw std::invalid_argument("compact token-set materialization changed cardinality");
    } catch (...) { PyEval_RestoreThread(saved); throw; }
    PyEval_RestoreThread(saved);
    Py_INCREF(output.value); return output.value;
  } catch (const std::bad_alloc&) { return PyErr_NoMemory();
  } catch (const std::exception& e) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); return nullptr; }
}

struct ColdReductionMemberships {
  std::uint32_t ordinary_count = 0;
  std::vector<std::uint32_t> explicit_counts, offsets{0}, row_ids;
  std::size_t unique_count = 0;
};
constexpr const char* kColdReductionMembershipsName = "dconstrain._core.ColdReductionMemberships";
void DeleteColdReductionMemberships(PyObject* capsule) {
  delete static_cast<ColdReductionMemberships*>(PyCapsule_GetPointer(capsule, kColdReductionMembershipsName));
}

PyObject* PrepareReductionMemberships(PyObject*, PyObject* args) {
  PyObject* partitions;
  unsigned int ordinary_count;
  if (!PyArg_ParseTuple(args, "OI", &partitions, &ordinary_count)) return nullptr;
  if (!ordinary_count) { PyErr_SetString(PyExc_ValueError, "empty ordinary universe"); return nullptr; }
  PyObject* unique = PyList_New(0);
  PyObject* by_bytes = PyDict_New();
  if (!unique || !by_bytes) { Py_XDECREF(unique); Py_XDECREF(by_bytes); return nullptr; }
  try {
    const auto count = SymbolicTupleSize(partitions);
    auto inputs = std::make_unique<ColdReductionMemberships>();
    ColdPyOwner input_owners(PyList_New(0));
    if (!input_owners.value) throw std::bad_alloc();
    inputs->ordinary_count = ordinary_count;
    inputs->explicit_counts.reserve(count); inputs->offsets.reserve(count + 1);
    // These objects remain owned by partitions for the entire transaction.
    // A compact row's uint32_be property may decompress; read it once per
    // source object, not once per partition occurrence or interning layer.
    std::unordered_map<PyObject*, std::pair<std::uint32_t, std::uint32_t>> by_object;
    ColdRowIndex numeric_rows;
    std::vector<std::uint32_t> numeric_ids;
    for (Py_ssize_t p = 0; p < count; ++p) {
      auto* partition = PyTuple_GET_ITEM(partitions, p);
      SymbolicAttribute residual(partition, "residual_token_ids"), groups(partition, "override_groups");
      if (SymbolicTupleSize(residual.value) != 0)
        throw std::invalid_argument("runtime layout requires fully resolved partitions");
      PackedPartitionGroups source(groups.value);
      if (PyList_Append(input_owners.value, source.csr.value ? source.csr.value : groups.value) < 0)
        throw std::bad_alloc();
      const auto ng = source.count;
      std::uint64_t explicit_count = 0;
      for (Py_ssize_t g = 0; g < ng; ++g) {
        if (source.data) {
          const auto size = source.Size(g);
          explicit_count += size;
          if (explicit_count > ordinary_count || inputs->row_ids.size() >= UINT32_MAX)
            throw std::invalid_argument("packed CSR exceeds the ordinary universe or row capacity");
          const auto known = numeric_rows.Intern(source.Data(g), 4ULL * size);
          if (known.second) {
            if (PyList_GET_SIZE(unique) >= UINT32_MAX) throw std::overflow_error("too many membership rows");
            numeric_ids.push_back(static_cast<std::uint32_t>(PyList_GET_SIZE(unique)));
            ColdPyOwner raw(PyBytes_FromStringAndSize(source.Data(g), 4ULL * size));
            if (!raw.value || PyList_Append(unique, raw.value) < 0) throw std::bad_alloc();
          }
          inputs->row_ids.push_back(numeric_ids[known.first]);
          continue;
        }
        auto* group = PyTuple_GET_ITEM(groups.value, g);
        if (SymbolicTupleSize(group) != 2) throw std::invalid_argument("invalid packed override group");
        auto* membership = PyTuple_GET_ITEM(group, 1);
        auto known = by_object.find(membership);
        std::pair<std::uint32_t, std::uint32_t> row;
        if (known != by_object.end()) row = known->second;
        else {
          const auto size = SymbolicAttributeInteger(membership, "count", 1, UINT32_MAX);
          SymbolicAttribute encoded(membership, "uint32_be");
          if (!PyBytes_CheckExact(encoded.value) || static_cast<std::uint64_t>(PyBytes_GET_SIZE(encoded.value)) != 4 * static_cast<std::uint64_t>(size))
            throw std::invalid_argument("packed kernel token membership length mismatch");
          auto* existing = PyDict_GetItemWithError(by_bytes, encoded.value);
          std::uint32_t id;
          if (existing) id = static_cast<std::uint32_t>(PyLong_AsUnsignedLong(existing));
          else {
            if (PyErr_Occurred()) throw std::invalid_argument("membership lookup failed");
            if (PyList_GET_SIZE(unique) >= UINT32_MAX) throw std::overflow_error("too many membership rows");
            id = static_cast<std::uint32_t>(PyList_GET_SIZE(unique));
            auto* value = PyLong_FromUnsignedLong(id);
            if (!value) throw std::bad_alloc();
            const auto inserted = PyDict_SetItem(by_bytes, encoded.value, value);
            Py_DECREF(value);
            if (inserted < 0 || PyList_Append(unique, encoded.value) < 0) throw std::bad_alloc();
          }
          row = {id, static_cast<std::uint32_t>(size)};
          by_object.emplace(membership, row);
        }
        explicit_count += row.second;
        if (explicit_count > ordinary_count) throw std::invalid_argument("packed overrides exceed the ordinary universe");
        if (inputs->row_ids.size() >= UINT32_MAX) throw std::overflow_error("membership references exceed uint32");
        inputs->row_ids.push_back(row.first);
      }
      inputs->explicit_counts.push_back(static_cast<std::uint32_t>(explicit_count));
      inputs->offsets.push_back(static_cast<std::uint32_t>(inputs->row_ids.size()));
    }
    inputs->unique_count = PyList_GET_SIZE(unique);
    auto* rows = PyList_AsTuple(unique);
    if (!rows) throw std::bad_alloc();
    auto* capsule = PyCapsule_New(inputs.get(), kColdReductionMembershipsName, DeleteColdReductionMemberships);
    if (!capsule) { Py_DECREF(rows); throw std::bad_alloc(); }
    inputs.release(); Py_DECREF(unique); Py_DECREF(by_bytes);
    return Py_BuildValue("NN", capsule, rows);
  } catch (const std::bad_alloc&) { Py_DECREF(unique); Py_DECREF(by_bytes); return PyErr_NoMemory();
  } catch (const std::exception& e) { Py_DECREF(unique); Py_DECREF(by_bytes); if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); return nullptr; }
}

PyObject* PublishReductionGeometry(PyObject*, PyObject* args) {
  PyObject *capsule, *identities, *remap, *row_type;
  if (!PyArg_ParseTuple(args, "OOOO", &capsule, &identities, &remap, &row_type)) return nullptr;
  auto* inputs = static_cast<ColdReductionMemberships*>(PyCapsule_GetPointer(capsule, kColdReductionMembershipsName));
  if (!inputs) return nullptr;
  if (!IsCompilerRecordType(row_type)) { PyErr_SetString(PyExc_TypeError, "geometry publication requires fixed-layout record"); return nullptr; }
  PyObject* rows = nullptr;
  try {
    if (static_cast<std::size_t>(SymbolicTupleSize(identities)) != inputs->unique_count ||
        (remap != Py_None && static_cast<std::size_t>(SymbolicTupleSize(remap)) != inputs->unique_count))
      throw std::invalid_argument("membership geometry remap is misaligned");
    if (remap != Py_None) for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(remap); ++i)
      SymbolicInteger(PyTuple_GET_ITEM(remap, i), 0, UINT32_MAX);
    rows = PyTuple_New(inputs->explicit_counts.size());
    if (!rows) throw std::bad_alloc();
    for (std::size_t p = 0; p < inputs->explicit_counts.size(); ++p) {
      const auto begin = inputs->offsets[p], end = inputs->offsets[p+1];
      auto* refs = PyTuple_New(end - begin);
      auto* marginal_ids = PyTuple_New(remap == Py_None ? 0 : end - begin);
      if (!refs || !marginal_ids) { Py_XDECREF(refs); Py_XDECREF(marginal_ids); throw std::bad_alloc(); }
      for (auto i = begin; i < end; ++i) {
        const auto id = inputs->row_ids[i];
        PyTuple_SET_ITEM(refs, i-begin, Py_NewRef(PyTuple_GET_ITEM(identities, id)));
        if (remap != Py_None) PyTuple_SET_ITEM(marginal_ids, i-begin, Py_NewRef(PyTuple_GET_ITEM(remap, id)));
      }
      PublishedObject row(row_type);
      row.Set("explicit_count", PyLong_FromUnsignedLong(inputs->explicit_counts[p]));
      row.Set("default_count", PyLong_FromUnsignedLong(inputs->ordinary_count - inputs->explicit_counts[p]));
      row.Set("marginal_membership_ids", marginal_ids);
      row.Set("override_membership_identities", refs);
      auto* value = row.Take();
      if (!value) { Py_DECREF(rows); return nullptr; }
      PyTuple_SET_ITEM(rows, p, value);
    }
    return rows;
  } catch (const std::bad_alloc&) { Py_XDECREF(rows); return PyErr_NoMemory();
  } catch (const std::exception& e) { Py_XDECREF(rows); if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); return nullptr; }
}

std::vector<std::int64_t> ReadReductionControlIds(PyObject* object, std::int64_t minimum = 0) {
  if (PyObject_CheckBuffer(object)) {
    Buffer buffer;
    if (PyObject_GetBuffer(object, &buffer.value, PyBUF_FORMAT | PyBUF_C_CONTIGUOUS) < 0)
      throw std::invalid_argument("reduction control columns must be contiguous int64");
    buffer.acquired = true;
    const auto& view = buffer.value;
    const char* format = view.format;
    if (format && (*format == '@' || *format == '=')) ++format;
    if (view.ndim != 1 || view.itemsize != 8 || view.len % 8 || !format ||
        !(std::strcmp(format, "q") == 0 || (sizeof(long) == 8 && std::strcmp(format, "l") == 0)) ||
        (view.len && reinterpret_cast<std::uintptr_t>(view.buf) % alignof(std::int64_t)))
      throw std::invalid_argument("reduction control columns must be native aligned int64 vectors");
    std::vector<std::int64_t> ids(view.len / 8);
    if (view.len) std::memcpy(ids.data(), view.buf, view.len);
    for (auto id : ids) if (id < minimum) throw std::invalid_argument("reduction control ID is out of range");
    return ids;
  }
  auto* sequence = PySequence_Fast(object, "reduction control IDs must be a sequence");
  if (!sequence) throw std::invalid_argument("invalid reduction control sequence");
  struct Owner { PyObject* p; ~Owner() { Py_DECREF(p); } } owner{sequence};
  std::vector<std::int64_t> ids;
  ids.reserve(PySequence_Fast_GET_SIZE(sequence));
  for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(sequence); ++i)
    ids.push_back(SymbolicInteger(PySequence_Fast_GET_ITEM(sequence, i), minimum, INT64_MAX));
  return ids;
}

PyObject* PublishReductionControlIds(const std::vector<std::int64_t>& ids) {
  auto* result = PyTuple_New(ids.size());
  if (!result) return nullptr;
  for (std::size_t i = 0; i < ids.size(); ++i) {
    auto* value = PyLong_FromLongLong(ids[i]);
    if (!value) { Py_DECREF(result); return nullptr; }
    PyTuple_SET_ITEM(result, i, value);
  }
  return result;
}

PyObject* PreparePackedReductionRecipe(PyObject*, PyObject* args) {
  PyObject *partitions, *geometry, *label_map, *ordinary, *explicit_sets, *identity_type, *reject_type;
  int include_marginals, include_probability_sums;
  if (!PyArg_ParseTuple(args, "OOOOOppOO", &partitions, &geometry, &label_map, &ordinary,
                        &explicit_sets, &include_marginals, &include_probability_sums,
                        &identity_type, &reject_type)) return nullptr;
  if (!PyDict_CheckExact(label_map) || !PyDict_CheckExact(explicit_sets) || !PyType_Check(reject_type) ||
      !PyType_Check(identity_type)) {
    PyErr_SetString(PyExc_TypeError, "native reduction recipe requires fixed compiler inputs"); return nullptr;
  }
  try {
    const auto n = SymbolicTupleSize(partitions), labels = PyDict_Size(label_map);
    if (SymbolicTupleSize(geometry) != n) throw std::invalid_argument("packed geometry partition count changed");
    PublicationNames<11> names({"default_outcome", "override_groups", "explicit_count", "default_count",
                                "marginal_membership_ids", "override_membership_identities", "count", "encoded",
                                "encoding", "payload", "universe_count"});
    ColdPyOwner reducers(PyTuple_New(n)), exclusions(PyTuple_New(n)), interned(PyList_New(0)), by_bytes(PyDict_New());
    if (!names.valid() || !reducers.value || !exclusions.value || !interned.value || !by_bytes.value) throw std::bad_alloc();
    const auto failure = [](const char* message) {
      PyErr_SetString(PyExc_RuntimeError, message); throw std::invalid_argument(message);
    };
    const auto outcome_id = [](PyObject* value) {
      if (PyBool_Check(value) || !PyLong_Check(value)) {
        PyErr_SetString(PyExc_TypeError, "active packed partition outcomes must be integer selectors");
        throw std::invalid_argument("invalid reduction outcome");
      }
      const auto result = PyLong_AsLongLong(value);
      if (PyErr_Occurred()) throw std::invalid_argument("reduction outcome overflow");
      return static_cast<std::int64_t>(result);
    };
    std::vector<std::unordered_map<std::int64_t, std::int64_t>> lookup(n);
    std::vector<std::int64_t> source_index(labels, -1), group_labels, defaults, cancellation;
    PyObject *key, *value;
    Py_ssize_t position = 0;
    while (PyDict_Next(label_map, &position, &key, &value)) {
      if (SymbolicTupleSize(key) != 2) throw std::invalid_argument("invalid reduction label key");
      const auto p = SymbolicInteger(PyTuple_GET_ITEM(key, 0), 0, n - 1);
      lookup[p].emplace(outcome_id(PyTuple_GET_ITEM(key, 1)), SymbolicInteger(value, 0, labels - 1));
    }
    std::map<std::int64_t, std::vector<std::array<std::int64_t, 2>>> marginal_terms;
    // Geometry owns these immutable identity objects for this transaction.
    // The map is construction scratch, not a retained schema/sample cache.
    std::unordered_map<PyObject*, std::pair<std::int64_t, std::int64_t>> by_identity;
    const auto intern = [&](PyObject* identity, std::int64_t count, bool borrowed) {
      if (borrowed) {
        auto known = by_identity.find(identity);
        if (known != by_identity.end()) {
          if (known->second.second != count) failure("packed runtime membership identity length mismatch");
          return known->second.first;
        }
      }
      SymbolicAttribute row(identity, "encoded", names[7]), cardinality(identity, "count", names[6]);
      if (!PyBytes_CheckExact(row.value) || count <= 0 || count > PY_SSIZE_T_MAX / 4 ||
          PyBytes_GET_SIZE(row.value) != count * 4 || SymbolicInteger(cardinality.value, 1, UINT32_MAX) != count)
        throw std::invalid_argument("packed runtime membership identity length mismatch");
      auto* previous = PyDict_GetItemWithError(by_bytes.value, row.value);
      std::int64_t id;
      if (previous) {
        id = PyLong_AsLongLong(previous);
        auto* prior_identity = PyTuple_GET_ITEM(PyList_GET_ITEM(interned.value, id), 1);
        const auto equal = prior_identity == identity ? 1 : PyObject_RichCompareBool(prior_identity, identity, Py_EQ);
        if (equal < 0) throw std::invalid_argument("membership identity comparison failed");
        if (!equal) failure("packed runtime membership identity mismatch");
      } else {
        if (PyErr_Occurred()) throw std::invalid_argument("membership lookup failed");
        id = PyList_GET_SIZE(interned.value);
        ColdPyOwner number(PyLong_FromLongLong(id)), pair(PyTuple_Pack(2, row.value, identity));
        if (!number.value || !pair.value || PyDict_SetItem(by_bytes.value, row.value, number.value) < 0 ||
            PyList_Append(interned.value, pair.value) < 0) throw std::bad_alloc();
      }
      if (borrowed) by_identity.emplace(identity, std::make_pair(id, count));
      return id;
    };
    const auto materialize = [&](PyObject* set, bool complement) {
      SymbolicAttribute encoding(set, "encoding", names[8]), payload(set, "payload", names[9]),
                        count(set, "count", names[6]), universe(set, "universe_count", names[10]);
      ColdPyOwner call_args(PyTuple_Pack(7, encoding.value, payload.value, ordinary,
                                        count.value, universe.value, complement ? Py_True : Py_False, Py_True));
      if (!call_args.value) throw std::bad_alloc();
      auto* result = MaterializeCompactTokenSet(nullptr, call_args.value);
      if (!result) throw std::invalid_argument("compact reduction materialization failed");
      return result;
    };
    std::int64_t maximum_exclusions = 0;
    for (Py_ssize_t p = 0; p < n; ++p) {
      auto* partition = PyTuple_GET_ITEM(partitions, p);
      auto* static_row = PyTuple_GET_ITEM(geometry, p);
      SymbolicAttribute def(partition, "default_outcome", names[0]), groups(partition, "override_groups", names[1]),
                        explicit_count_field(static_row, "explicit_count", names[2]),
                        default_count_field(static_row, "default_count", names[3]);
      const auto explicit_count = SymbolicInteger(explicit_count_field.value, 0, UINT32_MAX);
      const auto default_count = SymbolicInteger(default_count_field.value, 0, UINT32_MAX);
      PackedPartitionGroups source(groups.value);
      const auto ng = source.count;
      const auto label_for = [&](PyObject* outcome) -> std::int64_t {
        if (PyObject_TypeCheck(outcome, reinterpret_cast<PyTypeObject*>(reject_type))) return -1;
        auto found = lookup[p].find(outcome_id(outcome));
        return found == lookup[p].end() ? -1 : found->second;
      };
      const auto default_label = label_for(def.value);
      if (default_label >= 0) defaults.push_back(default_label);
      SymbolicAttribute marginal_ids(static_row, "marginal_membership_ids", names[4]),
                        identities(static_row, "override_membership_identities", names[5]);
      if (include_marginals && SymbolicTupleSize(marginal_ids.value) != ng)
        throw std::invalid_argument("marginal membership columns differ");
      const bool active = !lookup[p].empty();
      if (active && SymbolicTupleSize(identities.value) != ng)
        throw std::invalid_argument("override membership identities differ");
      std::vector<std::int64_t> membership_ids;
      bool has_default = false;
      Py_INCREF(Py_None); PyTuple_SET_ITEM(exclusions.value, p, Py_None);
      const auto add_label = [&](std::int64_t label) {
        if (source_index[label] >= 0) failure("packed partition repeats an active outcome");
        source_index[label] = group_labels.size(); group_labels.push_back(label);
      };
      if (active) {
        ColdPyOwner partition_id(PyLong_FromSsize_t(p));
        if (!partition_id.value) throw std::bad_alloc();
        auto* set = PyDict_GetItemWithError(explicit_sets, partition_id.value);
        if (!set) failure("active packed partition has no override union");
        // Compact materialization may release the GIL; retain its source even
        // if a general caller mutates the input dictionary in another thread.
        ColdPyOwner set_owner(Py_NewRef(set));
        SymbolicAttribute set_count(set, "count", names[6]);
        if (SymbolicInteger(set_count.value, 0, UINT32_MAX) != explicit_count)
          failure("packed override union changed cardinality");
        if (default_count > 0 && default_label >= 0) {
          has_default = true; add_label(default_label);
          if (default_count <= explicit_count) {
            ColdPyOwner raw(materialize(set, true)), count(PyLong_FromLongLong(default_count));
            if (!count.value) throw std::bad_alloc();
            ColdPyOwner identity(PyObject_CallFunctionObjArgs(identity_type, count.value, raw.value, nullptr));
            if (!identity.value) throw std::invalid_argument("default membership publication failed");
            membership_ids.push_back(intern(identity.value, default_count, false));
          } else {
            membership_ids.push_back(-1);
            if (explicit_count) {
              auto* raw = materialize(set, false);
              Py_DECREF(PyTuple_GET_ITEM(exclusions.value, p)); PyTuple_SET_ITEM(exclusions.value, p, raw);
              maximum_exclusions = std::max(maximum_exclusions, explicit_count);
              if (include_probability_sums) cancellation.push_back(p);
            }
          }
        }
      }
      if (include_marginals || active) for (Py_ssize_t g = 0; g < ng; ++g) {
        auto* group = source.data ? nullptr : PyTuple_GET_ITEM(groups.value, g);
        if (group && SymbolicTupleSize(group) != 2) throw std::invalid_argument("invalid reduction override group");
        const auto found = source.data ? lookup[p].find(g + 1) : lookup[p].end();
        const auto label = source.data ? (found == lookup[p].end() ? -1 : found->second)
                                      : label_for(PyTuple_GET_ITEM(group, 0));
        if (include_marginals && label != default_label) {
          const auto membership = SymbolicInteger(PyTuple_GET_ITEM(marginal_ids.value, g), 0, INT64_MAX);
          marginal_terms[membership].push_back({label, default_label});
        }
        if (active && label >= 0) {
          add_label(label);
          if (source.data) membership_ids.push_back(intern(PyTuple_GET_ITEM(identities.value, g), source.Size(g), true));
          else {
            SymbolicAttribute count(PyTuple_GET_ITEM(group, 1), "count", names[6]);
            membership_ids.push_back(intern(PyTuple_GET_ITEM(identities.value, g),
                                           SymbolicInteger(count.value, 1, UINT32_MAX), true));
          }
        }
      }
      if (!active) { Py_INCREF(Py_None); PyTuple_SET_ITEM(reducers.value, p, Py_None); continue; }
      if (membership_ids.empty()) failure("active packed partition retained no outcomes");
      ColdPyOwner ids(PyTuple_New(membership_ids.size()));
      if (!ids.value) throw std::bad_alloc();
      for (std::size_t i = 0; i < membership_ids.size(); ++i) {
        auto* id = membership_ids[i] < 0 ? Py_NewRef(Py_None) : PyLong_FromLongLong(membership_ids[i]);
        if (!id) throw std::bad_alloc();
        PyTuple_SET_ITEM(ids.value, i, id);
      }
      ColdPyOwner default_index(has_default ? PyLong_FromLong(0) : Py_NewRef(Py_None));
      auto* recipe = default_index.value ? Py_BuildValue("OOL", ids.value, default_index.value,
                                                       static_cast<long long>(explicit_count)) : nullptr;
      if (!recipe) throw std::bad_alloc();
      PyTuple_SET_ITEM(reducers.value, p, recipe);
    }
    if (group_labels.size() != static_cast<std::size_t>(labels) ||
        std::find(source_index.begin(), source_index.end(), -1) != source_index.end())
      failure("packed reducer groups do not form a label permutation");
    ColdPyOwner terms(PyTuple_New(marginal_terms.size()));
    if (!terms.value) throw std::bad_alloc();
    Py_ssize_t t = 0;
    for (const auto& item : marginal_terms) {
      ColdPyOwner pairs(PyTuple_New(item.second.size()));
      if (!pairs.value) throw std::bad_alloc();
      for (std::size_t i = 0; i < item.second.size(); ++i) {
        auto* pair = Py_BuildValue("LL", static_cast<long long>(item.second[i][0]), static_cast<long long>(item.second[i][1]));
        if (!pair) throw std::bad_alloc();
        PyTuple_SET_ITEM(pairs.value, i, pair);
      }
      auto* term = Py_BuildValue("LO", static_cast<long long>(item.first), pairs.value);
      if (!term) throw std::bad_alloc();
      PyTuple_SET_ITEM(terms.value, t++, term);
    }
    ColdPyOwner default_ids(PublishReductionControlIds(defaults)), cancellations(PublishReductionControlIds(cancellation)),
                group_ids(PublishReductionControlIds(group_labels)), sources(PublishReductionControlIds(source_index)),
                rows(PyList_AsTuple(interned.value));
    if (!default_ids.value || !cancellations.value || !group_ids.value || !sources.value || !rows.value) throw std::bad_alloc();
    return Py_BuildValue("OOOOOLOOO", reducers.value, exclusions.value, default_ids.value, terms.value,
                         cancellations.value, static_cast<long long>(maximum_exclusions), group_ids.value, sources.value, rows.value);
  } catch (const std::bad_alloc&) { return PyErr_NoMemory();
  } catch (const std::exception& e) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); return nullptr; }
}

PyObject* PublishPackedReductionLabelMaps(PyObject*, PyObject* args) {
  PyObject* codes_object;
  Py_ssize_t partition_count;
  if (!PyArg_ParseTuple(args, "On", &codes_object, &partition_count)) return nullptr;
  Buffer codes;
  if (!AcquireBuffer(codes_object, sizeof(std::uint64_t), "ordinary label codes", &codes)) return nullptr;
  const auto count = codes.value.len / sizeof(std::uint64_t);
  const auto* values = Data<std::uint64_t>(codes);
  ColdPyOwner labels(PyDict_New()), groups(PyDict_New());
  if (!labels.value || !groups.value) return nullptr;
  for (Py_ssize_t i = 0; i < count; ++i) {
    const auto p = values[i] >> 32, selector = values[i] & UINT32_MAX;
    if (partition_count < 0 || p >= static_cast<std::uint64_t>(partition_count) ||
        (i && values[i] <= values[i - 1])) {
      PyErr_SetString(PyExc_ValueError, "packed label codes must be sorted unique valid partitions"); return nullptr;
    }
    ColdPyOwner partition(PyLong_FromUnsignedLongLong(p)), outcome(PyLong_FromUnsignedLongLong(selector)),
                label(PyLong_FromSsize_t(i));
    if (!partition.value || !outcome.value || !label.value) return nullptr;
    ColdPyOwner key(PyTuple_Pack(2, partition.value, outcome.value));
    if (!key.value || PyDict_SetItem(labels.value, key.value, label.value) < 0) return nullptr;
    auto* set = PyDict_GetItemWithError(groups.value, partition.value);
    if (!set) {
      if (PyErr_Occurred()) return nullptr;
      ColdPyOwner created(PySet_New(nullptr));
      if (!created.value || PyDict_SetItem(groups.value, partition.value, created.value) < 0) return nullptr;
      set = created.value;
    }
    if (PySet_Add(set, outcome.value) < 0) return nullptr;
  }
  return PyTuple_Pack(2, labels.value, groups.value);
}

PyObject* AssembleSelectorContext(PyObject*, PyObject* args) {
  PyObject *handles, *schema_handles, *namespace_for, *component_for, *base_handle, *ordinary, *context_type;
  if (!PyArg_ParseTuple(args, "OOOOOOO", &handles, &schema_handles, &namespace_for,
                        &component_for, &base_handle, &ordinary, &context_type)) return nullptr;
  try {
    const auto n = SymbolicTupleSize(handles), ns = SymbolicTupleSize(schema_handles);
    ColdPyOwner pairs(PyTuple_New(n)), by_handle(PyDict_New()), unique(PySet_New(nullptr));
    if (!pairs.value || !by_handle.value || !unique.value) throw std::bad_alloc();
    for (Py_ssize_t i = 0; i < n; ++i) {
      auto* handle = PyTuple_GET_ITEM(handles, i);
      ColdPyOwner space(PyObject_CallOneArg(namespace_for, handle));
      if (!space.value) return nullptr;
      auto* pair = PyTuple_Pack(2, handle, space.value);
      if (!pair) throw std::bad_alloc();
      PyTuple_SET_ITEM(pairs.value, i, pair);
      if (PyDict_SetItem(by_handle.value, handle, space.value) < 0 || PySet_Add(unique.value, space.value) < 0) return nullptr;
    }
    ColdPyOwner ordered(PySequence_List(unique.value)), slots_by_namespace(PyDict_New());
    if (!ordered.value || !slots_by_namespace.value) throw std::bad_alloc();
    if (PyList_Sort(ordered.value) < 0) return nullptr;
    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(ordered.value); ++i) {
      ColdPyOwner index(PyLong_FromSsize_t(i));
      if (!index.value || PyDict_SetItem(slots_by_namespace.value, PyList_GET_ITEM(ordered.value, i), index.value) < 0) return nullptr;
    }
    const auto lookup = [](PyObject* table, PyObject* key) {
      auto* value = PyDict_GetItemWithError(table, key);
      if (!value) { if (!PyErr_Occurred()) PyErr_SetObject(PyExc_KeyError, key); throw std::invalid_argument("selector handle is not live"); }
      return value;
    };
    ColdPyOwner components(PyTuple_New(ns)), slots(PyList_New(ns));
    if (!components.value || !slots.value) throw std::bad_alloc();
    for (Py_ssize_t i = 0; i < ns; ++i) {
      auto* handle = PyTuple_GET_ITEM(schema_handles, i);
      ColdPyOwner source(base_handle == Py_None ? Py_NewRef(handle) : PyObject_CallOneArg(base_handle, handle));
      if (!source.value) return nullptr;
      ColdPyOwner pc(PyObject_CallOneArg(component_for, source.value));
      if (!pc.value) return nullptr;
      auto* space = lookup(by_handle.value, handle);
      auto* index = lookup(slots_by_namespace.value, space);
      auto* pair = PyTuple_Pack(2, handle, pc.value);
      if (!pair) throw std::bad_alloc();
      PyTuple_SET_ITEM(components.value, i, pair);
      auto* slot = PyTuple_Pack(3, pc.value, index, space);
      if (!slot) throw std::bad_alloc();
      PyList_SET_ITEM(slots.value, i, slot);
    }
    if (PyList_Sort(slots.value) < 0) return nullptr;
    ColdPyOwner pcs(PyTuple_New(ns)), slot_tuple(PyList_AsTuple(slots.value)), spaces(PyList_AsTuple(ordered.value));
    if (!pcs.value || !slot_tuple.value || !spaces.value) throw std::bad_alloc();
    for (Py_ssize_t i = 0; i < ns; ++i)
      PyTuple_SET_ITEM(pcs.value, i, Py_NewRef(PyTuple_GET_ITEM(PyList_GET_ITEM(slots.value, i), 0)));
    ColdPyOwner ordinary_slot(ordinary == Py_None ? PyLong_FromLong(-1) :
        Py_NewRef(lookup(slots_by_namespace.value, lookup(by_handle.value, ordinary))));
    if (!ordinary_slot.value) throw std::bad_alloc();
    return PyObject_CallFunctionObjArgs(context_type, handles, pairs.value, spaces.value,
        components.value, slot_tuple.value, ordinary_slot.value, pcs.value, nullptr);
  } catch (const std::bad_alloc&) { return PyErr_NoMemory();
  } catch (const std::exception& e) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); return nullptr; }
}

PyObject* FinalizeReductionRecipe(PyObject*, PyObject* args) {
  PyObject *recipes, *raw_exclusions, *remap, *exclusion_remap, *cancel, *labels,
      *source_indices, *marginal_defaults, *marginal_terms, *partition_marginals;
  Py_ssize_t label_count;
  if (!PyArg_ParseTuple(args, "OOOOOOnOOOO", &recipes, &raw_exclusions, &remap, &exclusion_remap,
                        &cancel, &labels, &label_count, &source_indices, &marginal_defaults,
                        &marginal_terms, &partition_marginals)) return nullptr;
  try {
    const auto n = SymbolicTupleSize(recipes), nr = SymbolicTupleSize(remap), ne = SymbolicTupleSize(exclusion_remap);
    if (label_count < 0 || SymbolicTupleSize(raw_exclusions) != n || SymbolicTupleSize(labels) != label_count ||
        SymbolicTupleSize(partition_marginals) != n)
      throw std::invalid_argument("packed reducer publication dimensions differ");
    // Publish the canonical numeric bank directly. No persistent reducer or
    // marginal-pair objects are created and then unpacked by the next boundary.
    std::array<std::vector<std::int64_t>, 15> columns;
    columns[0].push_back(0);
    columns[5] = ReadReductionControlIds(source_indices);
    columns[6].assign(label_count, -2);
    columns[7] = ReadReductionControlIds(marginal_defaults);
    columns[9].push_back(0);
    columns[12].push_back(0);
    if (columns[5].size() != static_cast<std::size_t>(label_count))
      throw std::invalid_argument("packed reducer source indices are misaligned");
    for (auto label : columns[7]) if (label >= label_count)
      throw std::invalid_argument("packed marginal default label is out of range");
    Py_ssize_t source = 0, exclusion = 0;
    for (Py_ssize_t p = 0; p < n; ++p) {
      std::int64_t exclusion_id = -1;
      if (PyTuple_GET_ITEM(raw_exclusions, p) != Py_None) {
        if (exclusion >= ne) throw std::invalid_argument("packed exclusion remap is incomplete");
        exclusion_id = SymbolicInteger(PyTuple_GET_ITEM(exclusion_remap, exclusion++), 0, INT64_MAX);
      }
      columns[3].push_back(exclusion_id);
      const auto partition_terms = ReadReductionControlIds(PyTuple_GET_ITEM(partition_marginals, p));
      columns[13].insert(columns[13].end(), partition_terms.begin(), partition_terms.end());
      columns[12].push_back(columns[13].size());
      auto* recipe = PyTuple_GET_ITEM(recipes, p);
      if (recipe == Py_None) {
        columns[1].push_back(-2); columns[4].push_back(0); columns[0].push_back(source);
        continue;
      }
      if (SymbolicTupleSize(recipe) != 3) throw std::invalid_argument("invalid packed reducer recipe");
      auto* ids = PyTuple_GET_ITEM(recipe, 0);
      const auto count = SymbolicTupleSize(ids);
      if (!count) throw std::invalid_argument("active packed reducer has no groups");
      auto* default_index = PyTuple_GET_ITEM(recipe, 1);
      const auto default_group = default_index == Py_None ? -1 : SymbolicInteger(default_index, 0, count - 1);
      columns[1].push_back(default_group);
      columns[4].push_back(SymbolicInteger(PyTuple_GET_ITEM(recipe, 2), 0, INT64_MAX));
      for (Py_ssize_t i = 0; i < count; ++i) {
        if (source >= label_count) throw std::invalid_argument("packed reducer membership rows are misaligned");
        auto* id = PyTuple_GET_ITEM(ids, i);
        const auto canonical = id == Py_None ? -1 :
            SymbolicInteger(PyTuple_GET_ITEM(remap, SymbolicInteger(id, 0, nr - 1)), 0, INT64_MAX);
        if (canonical < 0 && i != default_group)
          throw std::invalid_argument("only a packed default group may lack membership");
        const auto label = SymbolicInteger(PyTuple_GET_ITEM(labels, source), 0, label_count - 1);
        if (columns[6][label] != -2 || columns[5][label] != source)
          throw std::invalid_argument("packed reducer source indices do not invert the label permutation");
        columns[2].push_back(canonical); columns[6][label] = canonical; ++source;
      }
      columns[0].push_back(source);
    }
    if (source != label_count || exclusion != ne)
      throw std::invalid_argument("packed reducer remap columns are misaligned");
    for (Py_ssize_t t = 0; t < SymbolicTupleSize(marginal_terms); ++t) {
      auto* term = PyTuple_GET_ITEM(marginal_terms, t);
      if (SymbolicTupleSize(term) != 2) throw std::invalid_argument("invalid marginal term");
      columns[8].push_back(SymbolicInteger(PyTuple_GET_ITEM(term, 0), 0, INT64_MAX));
      auto* pairs = PyTuple_GET_ITEM(term, 1);
      for (Py_ssize_t i = 0; i < SymbolicTupleSize(pairs); ++i) {
        auto* pair = PyTuple_GET_ITEM(pairs, i);
        if (SymbolicTupleSize(pair) != 2) throw std::invalid_argument("invalid marginal label pair");
        columns[10].push_back(SymbolicInteger(PyTuple_GET_ITEM(pair, 0), -1, label_count - 1));
        columns[11].push_back(SymbolicInteger(PyTuple_GET_ITEM(pair, 1), -1, label_count - 1));
      }
      columns[9].push_back(columns[10].size());
    }
    for (Py_ssize_t i = 0; i < SymbolicTupleSize(cancel); ++i) {
      const auto p = SymbolicInteger(PyTuple_GET_ITEM(cancel, i), 0, n - 1);
      if (columns[3][p] < 0) throw std::invalid_argument("cancellation partition lost its exclusion membership");
      columns[14].push_back(p); columns[14].push_back(columns[3][p]);
    }
    const char* names[] = {
      "reducer_offsets", "reducer_defaults", "reducer_memberships", "reducer_exclusion_membership_ids",
      "reducer_override_token_counts", "reduction_label_source_index", "reduction_label_membership_ids",
      "marginal_default_labels", "marginal_term_membership_ids", "marginal_term_offsets",
      "marginal_term_override_labels", "marginal_term_default_labels",
      "partition_override_marginal_offsets", "partition_override_marginal_values", "cancellation_memberships"
    };
    ColdPyOwner result(PyDict_New());
    if (!result.value) throw std::bad_alloc();
    for (std::size_t i = 0; i < columns.size(); ++i) {
      ColdPyOwner values(SymbolicBytes(columns[i]));
      if (!values.value || PyDict_SetItemString(result.value, names[i], values.value) < 0) throw std::bad_alloc();
    }
    return Py_NewRef(result.value);
  } catch (const std::bad_alloc&) { return PyErr_NoMemory();
  } catch (const std::exception& e) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, e.what()); return nullptr; }
}

PyObject* ValidateReductionLabelMaps(PyObject*, PyObject* args) {
  PyObject *labels, *groups;
  Py_ssize_t partitions;
  if (!PyArg_ParseTuple(args, "OOn", &labels, &groups, &partitions)) return nullptr;
  // General Mapping/iterable semantics remain in the reference boundary.
  if (!PyDict_CheckExact(labels) || !PyDict_CheckExact(groups)) Py_RETURN_FALSE;
  PyObject *key, *value;
  Py_ssize_t cursor = 0;
  while (PyDict_Next(groups, &cursor, &key, &value)) if (!PySet_CheckExact(value)) Py_RETURN_FALSE;
  try {
    const auto count = PyDict_Size(labels);
    std::vector<std::uint8_t> seen(count, 0);
    cursor = 0;
    while (PyDict_Next(labels, &cursor, &key, &value)) {
      if (SymbolicTupleSize(key) != 2) throw std::invalid_argument("invalid packed label key");
      SymbolicInteger(PyTuple_GET_ITEM(key, 0), 0, partitions - 1);
      auto* outcome = PyTuple_GET_ITEM(key, 1);
      if (PyBool_Check(outcome) || !PyLong_Check(outcome)) {
        PyErr_SetString(PyExc_TypeError, "active packed partition outcomes must be integer selectors"); return nullptr;
      }
      if (PyBool_Check(value) || !PyLong_Check(value)) {
        PyErr_SetString(PyExc_TypeError, "packed partition label IDs must be integers"); return nullptr;
      }
      const auto label = SymbolicInteger(value, 0, count - 1);
      if (seen[label]++) throw std::invalid_argument("packed partition label IDs must be unique");
      auto* members = PyDict_GetItemWithError(groups, PyTuple_GET_ITEM(key, 0));
      if (!members || PySet_Contains(members, outcome) != 1) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "packed labels_by_partition disagrees with label_by_key");
        return nullptr;
      }
    }
    cursor = 0;
    Py_ssize_t remaining = count;
    while (PyDict_Next(groups, &cursor, &key, &value)) {
      const auto size = PySet_Size(value);
      if (!size || size > remaining) throw std::invalid_argument("packed labels_by_partition disagrees with label_by_key");
      ColdPyOwner iterator(PyObject_GetIter(value));
      if (!iterator.value) return nullptr;
      while (auto* item = PyIter_Next(iterator.value)) {
        ColdPyOwner outcome(item);
        if (PyBool_Check(item) || !PyLong_Check(item)) {
          PyErr_SetString(PyExc_TypeError, "active packed partition outcomes must be integer selectors"); return nullptr;
        }
      }
      if (PyErr_Occurred()) return nullptr;
      remaining -= size;
    }
    if (remaining) throw std::invalid_argument("packed labels_by_partition disagrees with label_by_key");
    Py_RETURN_TRUE;
  } catch (const std::bad_alloc&) { return PyErr_NoMemory();
  } catch (const std::exception& e) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); return nullptr; }
}

PyObject* PrepareReductionControls(PyObject*, PyObject* plan) {
  // Both cold publication and active projection pack this canonical column
  // bank into the existing 15-vector execution ABI.
  std::array<std::vector<std::int64_t>, 15> vectors;
  std::array<std::vector<std::int64_t>, 3> active, lengths;
  std::array<std::vector<std::array<std::int64_t, 3>>, 3> buckets;
  std::vector<std::int64_t> default_partitions;
  std::vector<double> errors;
  std::int64_t maximum_terms = 0;
  PyObject* result = nullptr;
  try {
    const auto read = [&](const char* name, std::int64_t minimum = 0) {
      SymbolicAttribute column(plan, name);
      return ReadReductionControlIds(column.value, minimum);
    };
    const auto reducer_offsets = read("reducer_offsets"), defaults = read("reducer_defaults", -2),
        memberships = read("reducer_memberships", -1), exclusions = read("reducer_exclusion_membership_ids", -1),
        overrides = read("reducer_override_token_counts"), term_offsets = read("marginal_term_offsets"),
        partition_offsets = read("partition_override_marginal_offsets"),
        partition_terms = read("partition_override_marginal_values");
    const auto validate_offsets = [](const std::vector<std::int64_t>& values, std::size_t rows, std::size_t count) {
      if (values.size() != rows + 1 || values.front() != 0 || values.back() != static_cast<std::int64_t>(count) ||
          !std::is_sorted(values.begin(), values.end()))
        throw std::invalid_argument("packed reduction offsets are misaligned");
    };
    const auto partitions = defaults.size();
    validate_offsets(reducer_offsets, partitions, memberships.size());
    validate_offsets(partition_offsets, partitions, partition_terms.size());
    if (exclusions.size() != partitions || overrides.size() != partitions)
      throw std::invalid_argument("packed reduction partition columns differ");
    vectors[0] = read("reduction_label_source_index");
    vectors[1] = read("marginal_default_labels");
    vectors[2] = read("marginal_term_membership_ids");
    vectors[3] = read("marginal_term_override_labels", -1);
    vectors[4] = read("marginal_term_default_labels", -1);
    if (vectors[0].size() != memberships.size() || vectors[3].size() != vectors[4].size())
      throw std::invalid_argument("packed reduction label columns differ");
    validate_offsets(term_offsets, vectors[2].size(), vectors[3].size());
    for (std::size_t t = 0; t < vectors[2].size(); ++t)
      vectors[5].push_back(term_offsets[t + 1] - term_offsets[t]);
    for (auto* labels : {&vectors[3], &vectors[4]}) for (auto& label : *labels) {
      if (label == INT64_MAX) throw std::overflow_error("marginal label exceeds int64");
      ++label;
    }
    active[2] = vectors[2];
    active[2].insert(active[2].end(), partition_terms.begin(), partition_terms.end());
    for (auto id : exclusions) if (id >= 0) active[1].push_back(id);
    const auto membership_lengths = [](PyObject* collection) {
      ColdPyOwner raw_offsets(PyObject_GetAttrString(collection, "control_offsets"));
      if (raw_offsets.value) {
        auto values = ReadReductionControlIds(raw_offsets.value);
        if (values.empty() || values.front() != 0 || !std::is_sorted(values.begin(), values.end()))
          throw std::invalid_argument("membership control offsets are misaligned");
        for (std::size_t i = 0; i + 1 < values.size(); ++i) values[i] = values[i + 1] - values[i];
        values.pop_back();
        return values;
      }
      if (!PyErr_ExceptionMatches(PyExc_AttributeError)) throw std::invalid_argument("membership offsets lookup failed");
      PyErr_Clear();
      SymbolicAttribute sizes(collection, "lengths");
      return ReadReductionControlIds(sizes.value);
    };
    SymbolicAttribute ordinary(plan, "ordinary_memberships");
    std::int64_t ordinary_count = 0;
    for (auto n : membership_lengths(ordinary.value)) {
      if (n > INT64_MAX - ordinary_count) throw std::overflow_error("ordinary cardinality overflow");
      ordinary_count += n;
    }
    const char* collections[] = {"reduction_memberships", "exclusion_memberships", "marginal_memberships"};
    for (std::size_t i = 0; i < 3; ++i) {
      SymbolicAttribute collection(plan, collections[i]);
      lengths[i] = membership_lengths(collection.value);
    }
    vectors[11].push_back(0);
    for (std::size_t p = 0; p < partitions; ++p) {
      const auto begin = reducer_offsets[p], end = reducer_offsets[p + 1], count = end - begin;
      if ((defaults[p] == -2 && count) || (defaults[p] != -2 && !count) || defaults[p] >= count)
        throw std::invalid_argument("packed reducer default is out of range");
      for (auto source = begin; source < end; ++source) {
        const auto id = memberships[source];
        if (id >= 0) {
          vectors[6].push_back(source); vectors[7].push_back(id); active[0].push_back(id);
        } else {
          if (source - begin != defaults[p]) throw std::runtime_error("only a packed default group may lack membership");
          vectors[8].push_back(source); default_partitions.push_back(p); vectors[9].push_back(exclusions[p]);
          double multiplier = 0;
          if (exclusions[p] >= 0) {
            if (ordinary_count > INT64_MAX - 4 || overrides[p] > INT64_MAX - 4 - ordinary_count)
              throw std::overflow_error("reduction error multiplier overflow");
            multiplier = static_cast<double>(ordinary_count + overrides[p] + 4);
            const auto first = partition_offsets[p], last = partition_offsets[p + 1];
            vectors[10].insert(vectors[10].end(), partition_terms.begin() + first, partition_terms.begin() + last);
            maximum_terms = std::max(maximum_terms, last - first);
          }
          errors.push_back(multiplier); vectors[11].push_back(vectors[10].size());
        }
      }
    }

    // All following work owns native columns; bucket sorting and final packing
    // neither hold the GIL nor touch Python containers, CUDA or a cache.
    std::array<std::array<std::int64_t, 2>, 15> offsets{};
    std::size_t total = 0;
    std::string failure;
    Py_BEGIN_ALLOW_THREADS
    try {
      for (std::size_t kind = 0; kind < 3; ++kind) {
        auto& ids = active[kind];
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        std::vector<std::pair<std::int64_t, std::int64_t>> selected;
        selected.reserve(ids.size());
        for (auto id : ids) {
          if (id < 0 || static_cast<std::uint64_t>(id) >= lengths[kind].size())
            throw std::invalid_argument("packed membership ID is out of range");
          const auto length = lengths[kind][id];
          if (length <= 0) throw std::invalid_argument("packed membership rows must be non-empty");
          std::int64_t block = 1;
          while (block < length) {
            if (block > INT64_MAX / 2) throw std::overflow_error("membership bucket exceeds int64");
            block *= 2;
          }
          selected.emplace_back(block, id);
        }
        std::sort(selected.begin(), selected.end());
        auto& output = vectors[12 + kind];
        for (const auto& row : selected) {
          if (buckets[kind].empty() || buckets[kind].back()[0] != row.first)
            buckets[kind].push_back({row.first, static_cast<std::int64_t>(output.size()), 0});
          output.push_back(row.second);
          buckets[kind].back()[2] = output.size();
        }
      }
      for (std::size_t i = 0; i < vectors.size(); ++i) {
        if (vectors[i].size() > static_cast<std::size_t>(PY_SSIZE_T_MAX) / 8 - total)
          throw std::overflow_error("packed reduction control size overflow");
        offsets[i] = {static_cast<std::int64_t>(total), static_cast<std::int64_t>(total + vectors[i].size())};
        total += vectors[i].size();
      }
    } catch (const std::exception& e) { failure = e.what(); }
    Py_END_ALLOW_THREADS
    if (!failure.empty()) throw std::invalid_argument(failure);
    result = PyTuple_New(9);
    if (!result) throw std::bad_alloc();
    const auto put = [&](Py_ssize_t i, PyObject* value) {
      if (!value) throw std::bad_alloc();
      PyTuple_SET_ITEM(result, i, value);
    };
    auto* packed = PyBytes_FromStringAndSize(nullptr, total * 8);
    put(0, packed);
    auto* destination = PyBytes_AS_STRING(packed);
    Py_BEGIN_ALLOW_THREADS
    for (std::size_t i = 0; i < vectors.size(); ++i)
      if (!vectors[i].empty()) std::memcpy(destination + offsets[i][0] * 8,
                                          vectors[i].data(), vectors[i].size() * 8);
    Py_END_ALLOW_THREADS
    auto* positions = PyTuple_New(offsets.size());
    put(1, positions);
    for (std::size_t i = 0; i < offsets.size(); ++i) {
      auto* pair = Py_BuildValue("LL", static_cast<long long>(offsets[i][0]), static_cast<long long>(offsets[i][1]));
      if (!pair) throw std::bad_alloc();
      PyTuple_SET_ITEM(positions, i, pair);
    }
    put(2, PublishReductionControlIds(vectors[8]));
    put(3, PublishReductionControlIds(default_partitions));
    put(4, PyBytes_FromStringAndSize(reinterpret_cast<const char*>(errors.data()), errors.size() * sizeof(double)));
    put(5, PyLong_FromLongLong(maximum_terms));
    for (std::size_t kind = 0; kind < 3; ++kind) {
      auto* rows = PyTuple_New(buckets[kind].size());
      put(6 + kind, rows);
      for (std::size_t i = 0; i < buckets[kind].size(); ++i) {
        const auto& b = buckets[kind][i];
        auto* row = Py_BuildValue("LLL", static_cast<long long>(b[0]), static_cast<long long>(b[1]), static_cast<long long>(b[2]));
        if (!row) throw std::bad_alloc();
        PyTuple_SET_ITEM(rows, i, row);
      }
    }
    return result;
  } catch (const std::bad_alloc&) { Py_XDECREF(result); return PyErr_NoMemory();
  } catch (const std::invalid_argument& e) { Py_XDECREF(result); if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); return nullptr;
  } catch (const std::exception& e) { Py_XDECREF(result); if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, e.what()); return nullptr; }
}

PyObject* SchemaPersistentId(PyObject* context, PyObject* object) {
  // Pickle itself is the existing C codec. Keep its per-object SERVICE lookup
  // in C as well: integers/bytes/strings no longer re-enter a Python frame.
  if (PyTuple_GET_ITEM(context, 8) == Py_False || object == Py_None ||
      PyBool_Check(object) || PyLong_CheckExact(object) || PyFloat_CheckExact(object) ||
      PyUnicode_CheckExact(object) || PyBytes_CheckExact(object)) Py_RETURN_NONE;
  auto* key = PyLong_FromVoidPtr(object);
  if (!key) return nullptr;
  auto* external = PyDict_GetItemWithError(PyTuple_GET_ITEM(context, 0), key);
  Py_DECREF(key);
  if (external) return Py_NewRef(external);
  if (PyErr_Occurred()) return nullptr;
  if (object == PyTuple_GET_ITEM(context, 1)) return Py_NewRef(PyTuple_GET_ITEM(context, 6));
  if (object == PyTuple_GET_ITEM(context, 2)) return Py_NewRef(PyTuple_GET_ITEM(context, 7));
  const auto vocabulary = PyObject_IsInstance(object, PyTuple_GET_ITEM(context, 3));
  if (vocabulary < 0) return nullptr;
  if (vocabulary) {
    PyErr_SetString(PyTuple_GET_ITEM(context, 5), "schema bundles may reference only their injected vocabulary");
    return nullptr;
  }
  const auto assets = PyObject_IsInstance(object, PyTuple_GET_ITEM(context, 4));
  if (assets < 0) return nullptr;
  if (assets) {
    PyErr_SetString(PyTuple_GET_ITEM(context, 5), "schema bundles may reference only their injected tokenizer assets");
    return nullptr;
  }
  Py_RETURN_NONE;
}
PyMethodDef kSchemaPersistentIdMethod = {
  "schema_persistent_id", SchemaPersistentId, METH_O,
  "Existing portable codec SERVICE ownership check without a per-scalar Python callback."
};
PyObject* CreateSchemaPersistentId(PyObject*, PyObject* args) {
  if (PyTuple_GET_SIZE(args) != 9 || !PyDict_CheckExact(PyTuple_GET_ITEM(args, 0)) ||
      !PyType_Check(PyTuple_GET_ITEM(args, 3)) || !PyType_Check(PyTuple_GET_ITEM(args, 4)) ||
      !PyExceptionClass_Check(PyTuple_GET_ITEM(args, 5)) || !PyBool_Check(PyTuple_GET_ITEM(args, 8))) {
    PyErr_SetString(PyExc_TypeError, "invalid schema persistent owner context"); return nullptr;
  }
  return PyCFunction_NewEx(&kSchemaPersistentIdMethod, args, nullptr);
}

// Capacity accounting is a graph walk, not a second content validation pass.
// Keep sys.getsizeof as the authority (including extension-owned payloads),
// but eliminate Python recursion, generator frames and repeated dataclass
// field discovery. The borrowed Python graph requires the GIL throughout.
struct ResidentGraphWalker {
  PyObject *getsizeof, *mapping_type, *fields, *is_dataclass;
  PyObject* ndarray_type;
  PyObject* capsule_size;
  std::unordered_set<PyObject*> seen;
  std::unordered_map<PyObject*, PyObject*> field_names;
  std::unordered_set<std::uint64_t> shared_native;
  unsigned int depth = 0;
  ~ResidentGraphWalker() { for (auto& entry : field_names) Py_DECREF(entry.second); }
  bool Add(std::uint64_t& sum, std::uint64_t value) {
    if (value > UINT64_MAX - sum) {
      PyErr_SetString(PyExc_OverflowError, "resident byte accounting overflow"); return false;
    }
    sum += value; return true;
  }
  bool Visit(PyObject* object, std::uint64_t& sum) {
    if (!seen.insert(object).second) return true;
    if (depth >= static_cast<unsigned int>(std::min(1024, Py_GetRecursionLimit()))) {
      PyErr_SetString(PyExc_RecursionError, "resident graph nesting exceeds the native traversal bound"); return false;
    }
    if (Py_EnterRecursiveCall(" in resident graph accounting")) return false;
    ++depth;
    struct RecursionScope {
      unsigned int& depth;
      ~RecursionScope() { --depth; Py_LeaveRecursiveCall(); }
    } recursion{depth};
    return VisitBody(object, sum);
  }
  bool Iterate(PyObject* object, std::uint64_t& sum, bool pairs = false) {
    PyObject* iterator = PyObject_GetIter(object);
    if (!iterator) return false;
    bool ok = true;
    while (auto* item = PyIter_Next(iterator)) {
      if (pairs) {
        if (!PyTuple_Check(item) || PyTuple_GET_SIZE(item) != 2) {
          PyErr_SetString(PyExc_TypeError, "mapping items must contain key/value pairs"); ok = false;
        } else ok = Visit(PyTuple_GET_ITEM(item, 0), sum) && Visit(PyTuple_GET_ITEM(item, 1), sum);
      } else ok = Visit(item, sum);
      Py_DECREF(item);
      if (!ok) break;
    }
    Py_DECREF(iterator);
    return ok && !PyErr_Occurred();
  }
  bool VisitBody(PyObject* object, std::uint64_t& sum) {
    PyObject* size = PyObject_CallOneArg(getsizeof, object);
    if (!size) return false;
    const auto bytes = PyLong_AsUnsignedLongLong(size);
    Py_DECREF(size);
    if (PyErr_Occurred() || !Add(sum, bytes)) return false;
    if (PyCapsule_IsValid(object, kCapsuleName)) {
      auto* compiler = static_cast<CompilerPool*>(PyCapsule_GetPointer(object, kCapsuleName));
      return Add(sum, compiler->ResidentBytes());
    }
    if (PyCapsule_CheckExact(object) && capsule_size != Py_None) {
      auto* extra = PyObject_CallOneArg(capsule_size, object);
      if (!extra) return false;
      if (PyTuple_Check(extra) && PyTuple_GET_SIZE(extra) == 3) {
        const auto owned = PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(extra, 0));
        const auto identity = PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(extra, 1));
        const auto shared = PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(extra, 2));
        Py_DECREF(extra);
        if (PyErr_Occurred() || !Add(sum, owned)) return false;
        return !shared_native.insert(identity).second || Add(sum, shared);
      }
      const auto owned = extra == Py_None ? 0 : PyLong_AsUnsignedLongLong(extra);
      Py_DECREF(extra); return !PyErr_Occurred() && Add(sum, owned);
    }
    if (object == Py_None || PyLong_Check(object) || PyFloat_Check(object) || PyComplex_Check(object) ||
        PyUnicode_Check(object) || PyBytes_Check(object) || PyByteArray_Check(object)) return true;
    if (PyMemoryView_Check(object)) {
      auto* owner = PyObject_GetAttrString(object, "obj");
      if (!owner) return false;
      const bool ok = Visit(owner, sum); Py_DECREF(owner); return ok;
    }
    if (ndarray_type != Py_None) {
      const auto array = PyObject_IsInstance(object, ndarray_type);
      if (array < 0) return false;
      if (array) {
        auto* dtype = PyObject_GetAttrString(object, "dtype");
        if (!dtype) return false;
        auto* flag = PyObject_GetAttrString(dtype, "hasobject"); Py_DECREF(dtype);
        if (!flag) return false;
        const int hasobject = PyObject_IsTrue(flag); Py_DECREF(flag);
        if (hasobject < 0) return false;
        if (hasobject) {
          PyErr_SetString(PyExc_TypeError, "resident accounting requires numeric array columns"); return false;
        }
        auto* base = PyObject_GetAttrString(object, "base");
        if (!base) return false;
        const bool ok = base == Py_None || Visit(base, sum); Py_DECREF(base); return ok;
      }
    }
    if (PyDict_CheckExact(object)) {
      Py_ssize_t position = 0; PyObject *key, *value;
      while (PyDict_Next(object, &position, &key, &value))
        if (!Visit(key, sum) || !Visit(value, sum)) return false;
      return true;
    }
    if (PyTuple_CheckExact(object)) {
      for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(object); ++i)
        if (!Visit(PyTuple_GET_ITEM(object, i), sum)) return false;
      return true;
    }
    if (PyList_CheckExact(object)) {
      for (Py_ssize_t i = 0; i < PyList_GET_SIZE(object); ++i)
        if (!Visit(PyList_GET_ITEM(object, i), sum)) return false;
      return true;
    }
    const auto mapping = PyObject_IsInstance(object, mapping_type);
    if (mapping < 0) return false;
    if (mapping) {
      auto* items = PyObject_CallMethod(object, "items", nullptr);
      if (!items) return false;
      const bool ok = Iterate(items, sum, true); Py_DECREF(items); return ok;
    }
    if (PyTuple_Check(object) || PyList_Check(object) || PyAnySet_Check(object)) return Iterate(object, sum);
    auto* type = Py_TYPE(object);
    auto* field_owner = PyType_Check(object) ? object : reinterpret_cast<PyObject*>(type);
    auto known = field_names.find(field_owner);
    if (known == field_names.end()) {
      auto* flag = PyObject_CallOneArg(is_dataclass, object);
      if (!flag) return false;
      const auto yes = PyObject_IsTrue(flag); Py_DECREF(flag);
      if (yes < 0) return false;
      PyObject* names = Py_NewRef(Py_None);
      if (yes) {
        Py_DECREF(names);
        auto* definitions = PyObject_CallOneArg(fields, object);
        if (!definitions) return false;
        if (!PyTuple_CheckExact(definitions)) {
          Py_DECREF(definitions); PyErr_SetString(PyExc_TypeError, "dataclass fields must be a tuple"); return false;
        }
        names = PyTuple_New(PyTuple_GET_SIZE(definitions));
        if (!names) { Py_DECREF(definitions); return false; }
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(definitions); ++i) {
          auto* name = PyObject_GetAttrString(PyTuple_GET_ITEM(definitions, i), "name");
          if (!name) { Py_DECREF(names); Py_DECREF(definitions); return false; }
          PyTuple_SET_ITEM(names, i, name);
        }
        Py_DECREF(definitions);
      }
      try { known = field_names.emplace(field_owner, names).first; }
      catch (...) { Py_DECREF(names); throw; }
    }
    if (known->second != Py_None) {
      if (!PyType_Check(object)) {
        auto* ns = PyObject_GetAttrString(object, "__dict__");
        if (!ns && !PyErr_ExceptionMatches(PyExc_AttributeError)) return false;
        if (!ns) PyErr_Clear();
        if (ns) {
          const bool ok = !PyDict_Check(ns) || Visit(ns, sum);
          Py_DECREF(ns); if (!ok) return false;
        }
      }
      auto* names = known->second;
      for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(names); ++i) {
        auto* child = PyObject_GetAttr(object, PyTuple_GET_ITEM(names, i));
        if (!child) return false;
        const bool ok = Visit(child, sum); Py_DECREF(child);
        if (!ok) return false;
      }
      if (PyType_Check(object)) return true;
    }
    auto* ns = PyObject_GetAttrString(object, "__dict__");
    if (!ns && !PyErr_ExceptionMatches(PyExc_AttributeError)) return false;
    if (!ns) PyErr_Clear();
    if (ns && PyDict_Check(ns)) {
      if (!Visit(ns, sum)) { Py_DECREF(ns); return false; }
    }
    Py_XDECREF(ns);
    auto* mro = type->tp_mro;
    for (Py_ssize_t i = 0; mro && i < PyTuple_GET_SIZE(mro); ++i) {
      auto* base = reinterpret_cast<PyTypeObject*>(PyTuple_GET_ITEM(mro, i));
      Py_ssize_t pos = 0; PyObject *key, *descriptor;
      while (base->tp_dict && PyDict_Next(base->tp_dict, &pos, &key, &descriptor)) {
        if (!Py_IS_TYPE(descriptor, &PyMemberDescr_Type)) continue;
        auto* child = Py_TYPE(descriptor)->tp_descr_get(descriptor, object, reinterpret_cast<PyObject*>(type));
        if (!child && PyErr_ExceptionMatches(PyExc_AttributeError)) { PyErr_Clear(); continue; }
        if (!child) return false;
        const bool ok = Visit(child, sum); Py_DECREF(child);
        if (!ok) return false;
      }
    }
    return true;
  }
};
PyObject* EstimateResidentGraph(PyObject*, PyObject* args) {
  PyObject *object, *getsizeof, *mapping, *fields, *is_dataclass;
  PyObject* ndarray_type = Py_None;
  PyObject* capsule_size = Py_None;
  PyObject* shared_roots = nullptr;
  if (!PyArg_ParseTuple(args, "OOOOO|OOO", &object, &getsizeof, &mapping, &fields, &is_dataclass,
                       &ndarray_type, &capsule_size, &shared_roots)) return nullptr;
  if (shared_roots && !PyTuple_Check(shared_roots)) {
    PyErr_SetString(PyExc_TypeError, "shared_roots must be a tuple of retained SERVICE owners");
    return nullptr;
  }
  try {
    ResidentGraphWalker walker{getsizeof, mapping, fields, is_dataclass, ndarray_type, capsule_size, {}, {}, {}};
    std::uint64_t shared = 0;
    for (Py_ssize_t i = 0; shared_roots && i < PyTuple_GET_SIZE(shared_roots); ++i)
      if (!walker.Visit(PyTuple_GET_ITEM(shared_roots, i), shared)) return nullptr;
    std::uint64_t sum = 0;
    if (!walker.Visit(object, sum)) return nullptr;
    const bool incremental = shared_roots && PyTuple_GET_SIZE(shared_roots) > 0;
    return PyLong_FromUnsignedLongLong(std::max<std::uint64_t>(incremental ? 0 : 1, sum));
  } catch (const std::bad_alloc&) { return PyErr_NoMemory(); }
}

PyObject* BuildResidualOrder(PyObject*, PyObject* args) {
  PyObject *ids, *pieces;
  if (!PyArg_ParseTuple(args, "OO", &ids, &pieces)) return nullptr;
  struct Entry { std::string_view piece; std::uint32_t id; PyObject* owner; };
  std::vector<Entry> rows;
  struct Owners { std::vector<Entry>& rows; ~Owners() { for (const auto& row : rows) Py_DECREF(row.owner); } } owners{rows};
  PyObject *entries = nullptr, *lcps = nullptr;
  try {
    const auto n = SymbolicTupleSize(ids);
    if (!n) throw std::invalid_argument("residual token IDs must be non-empty");
    rows.reserve(n);
    std::int64_t previous = -1;
    for (Py_ssize_t i = 0; i < n; ++i) {
      auto* key = PyTuple_GET_ITEM(ids, i);
      const auto id = SymbolicInteger(key, 0, UINT32_MAX);
      if (id <= previous) throw std::invalid_argument("residual token IDs must be sorted and unique");
      previous = id;
      auto* piece = PyObject_GetItem(pieces, key);
      if (!piece) {
        if (PyErr_ExceptionMatches(PyExc_KeyError)) {
          PyErr_Clear(); PyErr_Format(PyExc_ValueError, "residual token ID %lld is outside the ordinary vocabulary", static_cast<long long>(id));
        }
        throw std::invalid_argument("residual vocabulary lookup failed");
      }
      if (!PyBytes_CheckExact(piece)) { Py_DECREF(piece); throw std::invalid_argument("residual token piece must be immutable bytes"); }
      rows.push_back({std::string_view(PyBytes_AS_STRING(piece), PyBytes_GET_SIZE(piece)), static_cast<std::uint32_t>(id), piece});
    }
    std::vector<std::size_t> prefix(n);
    Py_BEGIN_ALLOW_THREADS
    std::sort(rows.begin(), rows.end(), [](const Entry& a, const Entry& b) {
      return a.piece != b.piece ? a.piece < b.piece : a.id < b.id;
    });
    for (std::size_t i = 1; i < rows.size(); ++i) {
      const auto limit = std::min(rows[i-1].piece.size(), rows[i].piece.size());
      std::size_t j = 0;
      while (j < limit && rows[i-1].piece[j] == rows[i].piece[j]) ++j;
      prefix[i] = j;
    }
    Py_END_ALLOW_THREADS
    entries = PyTuple_New(n); lcps = PyTuple_New(n);
    if (!entries || !lcps) throw std::bad_alloc();
    for (Py_ssize_t i = 0; i < n; ++i) {
      auto* value = Py_BuildValue("OI", rows[i].owner, rows[i].id);
      auto* prefix_value = PyLong_FromSize_t(prefix[i]);
      if (!value || !prefix_value) { Py_XDECREF(value); Py_XDECREF(prefix_value); throw std::bad_alloc(); }
      PyTuple_SET_ITEM(entries, i, value); PyTuple_SET_ITEM(lcps, i, prefix_value);
    }
    return Py_BuildValue("NN", entries, lcps);
  } catch (const std::bad_alloc&) { if (!PyErr_Occurred()) PyErr_NoMemory();
  } catch (const std::exception& e) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); }
  Py_XDECREF(entries); Py_XDECREF(lcps); return nullptr;
}

// Shared columns for both public row packing and cold-base publication. The
// latter emits CSR only; compatibility rows are never created during cold
// publication or normal native warm consumption.
struct ColdGraphColumns {
  std::vector<std::uint32_t> offsets{0}, targets, cores, continuations;
  std::vector<std::int32_t> effects, productive_effects;
  std::vector<std::uint8_t> modes;
  bool row_only = true;
  explicit ColdGraphColumns(std::size_t n) {
    offsets.reserve(n+1); cores.reserve(n); continuations.reserve(n);
    modes.reserve(n); productive_effects.reserve(n);
  }
  PyObject* Publish() const {
    auto* result = PyTuple_New(8);
    if (!result) throw std::bad_alloc();
    try {
      auto publish = [&](int index, const auto& column) {
        using Value = typename std::decay_t<decltype(column)>::value_type;
        if (column.size() > static_cast<std::size_t>(PY_SSIZE_T_MAX) / sizeof(Value))
          throw std::overflow_error("rerootable column exceeds buffer limit");
        auto* value = PyBytes_FromStringAndSize(reinterpret_cast<const char*>(column.data()), column.size()*sizeof(Value));
        if (!value) throw std::bad_alloc();
        PyTuple_SET_ITEM(result, index, value);
      };
      publish(0, offsets); publish(1, targets); publish(2, effects); publish(3, modes);
      publish(4, productive_effects); publish(5, cores); publish(6, continuations);
      PyTuple_SET_ITEM(result, 7, PyBool_FromLong(row_only));
      return result;
    } catch (...) { Py_DECREF(result); throw; }
  }
};

int ColdProductivityMode(PyObject* mode) {
  if (PyUnicode_CheckExact(mode)) {
    const char* names[] = {"none", "environment_zero", "identity", "choice_guard"};
    for (int k = 0; k != 4; ++k)
      if (PyUnicode_CompareWithASCIIString(mode, names[k]) == 0) return k;
  }
  throw std::invalid_argument("unknown rerootable productivity mode");
}

PyObject* PackRerootableGraph(PyObject*, PyObject* args) {
  PyObject *rows, *productivity;
  if (!PyArg_ParseTuple(args, "OO", &rows, &productivity)) return nullptr;
  PyObject* result = nullptr;
  try {
    const auto n = SymbolicTupleSize(rows);
    if (SymbolicTupleSize(productivity) != n || static_cast<std::size_t>(n) > UINT32_MAX)
      throw std::invalid_argument("rerootable productivity IDs differ from rows");
    ColdGraphColumns columns(n);
    for (Py_ssize_t i = 0; i < n; ++i) {
      auto* row = PyTuple_GET_ITEM(rows, i);
      SymbolicAttribute target(row, "transition_target_rows"), effect(row, "transition_choice_effect_ids");
      SymbolicAttribute core(row, "local_core_id"), continuation(row, "continuation_id"), mode(row, "productivity_mode");
      const auto count = SymbolicTupleSize(target.value);
      if (SymbolicTupleSize(effect.value) != count) throw std::invalid_argument("rerootable transition targets and effects differ");
      if (static_cast<std::size_t>(count) > UINT32_MAX - columns.targets.size()) throw std::overflow_error("rerootable CSR exceeds uint32");
      for (Py_ssize_t j = 0; j < count; ++j) {
        columns.targets.push_back(SymbolicInteger(PyTuple_GET_ITEM(target.value, j), 0, n-1));
        const auto eid = SymbolicInteger(PyTuple_GET_ITEM(effect.value, j), -1, INT32_MAX);
        columns.effects.push_back(eid); columns.row_only &= eid < 0;
      }
      columns.offsets.push_back(columns.targets.size());
      columns.cores.push_back(SymbolicInteger(core.value, 0, UINT32_MAX));
      columns.continuations.push_back(SymbolicInteger(continuation.value, 0, UINT32_MAX));
      columns.productive_effects.push_back(SymbolicInteger(PyTuple_GET_ITEM(productivity, i), -1, INT32_MAX));
      const auto mode_id = ColdProductivityMode(mode.value);
      columns.modes.push_back(mode_id); columns.row_only &= mode_id != 3;
    }
    result = columns.Publish();
    return result;
  } catch (const std::bad_alloc&) { if (!PyErr_Occurred()) PyErr_NoMemory();
  } catch (const std::exception& e) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); }
  Py_XDECREF(result); return nullptr;
}

// The parser callbacks remain authoritative. Only scheduling/target collection
// is native: source order and first state/effect ID assignment stay unchanged.
PyObject* ExpandColdFrontier(PyObject*, PyObject* args) {
  PyObject *states, *prepare, *expand, *limit_error;
  Py_ssize_t start, max_states, max_transitions;
  if (!PyArg_ParseTuple(args, "OnOOnnO", &states, &start, &prepare, &expand,
      &max_states, &max_transitions, &limit_error)) return nullptr;
  if (!PyList_CheckExact(states) || !PyCallable_Check(prepare) || !PyCallable_Check(expand) ||
      !PyExceptionClass_Check(limit_error) || start < 0 || start >= PyList_GET_SIZE(states) ||
      max_states <= 0 || max_transitions <= 0) {
    PyErr_SetString(PyExc_ValueError, "invalid cold frontier inputs"); return nullptr;
  }
  PyObject *batch = nullptr, *transitions = nullptr, *active = nullptr;
  try {
    std::vector<std::uint8_t> seen(PyList_GET_SIZE(states), 0);
    std::vector<Py_ssize_t> frontier{start}, following;
    seen[start] = 1;
    Py_ssize_t layers = 0, maximum = 1, count = 0, active_count = 1;
    while (!frontier.empty()) {
      ++layers; maximum = std::max(maximum, static_cast<Py_ssize_t>(frontier.size()));
      batch = PyTuple_New(frontier.size());
      if (!batch) throw std::bad_alloc();
      for (std::size_t i = 0; i < frontier.size(); ++i) {
        if (frontier[i] >= PyList_GET_SIZE(states)) throw std::invalid_argument("cold state table shrank");
        PyTuple_SET_ITEM(batch, i, Py_NewRef(PyList_GET_ITEM(states, frontier[i])));
      }
      auto* prepared = PyObject_CallOneArg(prepare, batch);
      Py_CLEAR(batch);
      if (!prepared) throw std::invalid_argument("cold projection preparation failed");
      Py_DECREF(prepared);
      following.clear();
      for (auto source : frontier) {
        auto* id = PyLong_FromSsize_t(source);
        if (!id) throw std::bad_alloc();
        transitions = PyObject_CallOneArg(expand, id); Py_DECREF(id);
        if (!transitions) throw std::invalid_argument("cold expansion failed");
        const auto n = SymbolicTupleSize(transitions);
        if (n > PY_SSIZE_T_MAX-count) throw std::overflow_error("cold transition count overflow");
        count += n;
        if (count > max_transitions) {
          PyErr_Format(limit_error, "rerootable grammar transition limit exceeded: %zd>%zd", count, max_transitions);
          throw std::invalid_argument("cold transition limit");
        }
        const auto state_count = PyList_GET_SIZE(states);
        if (static_cast<std::size_t>(state_count) < seen.size()) throw std::invalid_argument("cold state table shrank");
        seen.resize(state_count, 0);
        for (Py_ssize_t j = 0; j < n; ++j) {
          auto* edge = PyTuple_GET_ITEM(transitions, j);
          if (SymbolicTupleSize(edge) != 2) throw std::invalid_argument("invalid cold frontier edge");
          const auto target = SymbolicInteger(PyTuple_GET_ITEM(edge, 0), 0, state_count-1);
          if (!seen[target]) { seen[target] = 1; following.push_back(target); ++active_count; }
        }
        Py_CLEAR(transitions);
        if (state_count > max_states) {
          PyErr_Format(limit_error, "rerootable grammar state limit exceeded: %zd>%zd", state_count, max_states);
          throw std::invalid_argument("cold state limit");
        }
      }
      std::sort(following.begin(), following.end()); frontier.swap(following);
    }
    active = PyTuple_New(active_count);
    if (!active) throw std::bad_alloc();
    Py_ssize_t index = 0;
    for (std::size_t i = 0; i < seen.size(); ++i) if (seen[i]) {
      auto* value = PyLong_FromSize_t(i);
      if (!value) throw std::bad_alloc();
      PyTuple_SET_ITEM(active, index++, value);
    }
    return Py_BuildValue("Nnnn", active, layers, maximum, count);
  } catch (const std::bad_alloc&) { if (!PyErr_Occurred()) PyErr_NoMemory();
  } catch (const std::exception& e) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); }
  Py_XDECREF(batch); Py_XDECREF(transitions); Py_XDECREF(active); return nullptr;
}

PyObject* AssembleColdBase(PyObject*, PyObject* args) {
  PyObject *states, *active, *edges, *productivity, *effect_id;
  if (!PyArg_ParseTuple(args, "OOOOO", &states, &active, &edges, &productivity, &effect_id)) return nullptr;
  if (!PyList_CheckExact(states) || !PyDict_CheckExact(edges) || !PyCallable_Check(productivity) ||
      !PyCallable_Check(effect_id)) {
    PyErr_SetString(PyExc_TypeError, "invalid cold base publication inputs"); return nullptr;
  }
  PyObject* productive = nullptr;
  try {
    const auto n = SymbolicTupleSize(active);
    struct State { Py_ssize_t id; std::uint32_t core, continuation; };
    std::vector<State> order; order.reserve(n);
    std::vector<Py_ssize_t> row_by_id(PyList_GET_SIZE(states), -1);
    for (Py_ssize_t i = 0; i < n; ++i) {
      const auto id = SymbolicInteger(PyTuple_GET_ITEM(active, i), 0, PyList_GET_SIZE(states)-1);
      if (row_by_id[id] != -1) throw std::invalid_argument("duplicate cold active state");
      row_by_id[id] = i;
      auto* state = PyList_GET_ITEM(states, id);
      order.push_back({id, static_cast<std::uint32_t>(SymbolicAttributeInteger(state, "local_core_id", 0, UINT32_MAX)),
                          static_cast<std::uint32_t>(SymbolicAttributeInteger(state, "continuation_id", 0, UINT32_MAX))});
    }
    std::sort(order.begin(), order.end(), [](const State& a, const State& b) {
      return std::tie(a.core, a.continuation, a.id) < std::tie(b.core, b.continuation, b.id);
    });
    for (std::size_t i = 1; i < order.size(); ++i)
      if (order[i].core == order[i-1].core && order[i].continuation == order[i-1].continuation)
        throw std::invalid_argument("duplicate cold state coordinate");
    for (Py_ssize_t i = 0; i < n; ++i) row_by_id[order[i].id] = i;
    ColdGraphColumns columns(n);
    for (Py_ssize_t i = 0; i < n; ++i) {
      const auto& state = order[i];
      productive = PyObject_CallOneArg(productivity, PyList_GET_ITEM(states, state.id));
      if (!productive) throw std::invalid_argument("cold productivity failed");
      if (SymbolicTupleSize(productive) != 2) throw std::invalid_argument("invalid cold productivity result");
      auto* mode = PyTuple_GET_ITEM(productive, 0);
      auto* guard = PyTuple_GET_ITEM(productive, 1);
      const auto mode_id = ColdProductivityMode(mode);
      if ((mode_id == 3) != (guard != Py_None)) throw std::invalid_argument("rerootable productivity guard is inconsistent");
      auto* key = PyLong_FromSsize_t(state.id);
      if (!key) throw std::bad_alloc();
      auto* transitions = PyDict_GetItemWithError(edges, key); Py_DECREF(key);
      if (!transitions) throw std::invalid_argument("cold active state has no prepared transitions");
      const auto count = SymbolicTupleSize(transitions);
      if (static_cast<std::size_t>(count) > UINT32_MAX-columns.targets.size()) throw std::overflow_error("rerootable CSR exceeds uint32");
      for (Py_ssize_t j = 0; j < count; ++j) {
        auto* edge = PyTuple_GET_ITEM(transitions, j);
        if (SymbolicTupleSize(edge) != 2) throw std::invalid_argument("invalid cold frontier edge");
        const auto target = SymbolicInteger(PyTuple_GET_ITEM(edge, 0), 0, row_by_id.size()-1);
        if (row_by_id[target] < 0) throw std::invalid_argument("cold transition target is not active");
        const auto eid = SymbolicInteger(PyTuple_GET_ITEM(edge, 1), -1, INT32_MAX);
        columns.targets.push_back(row_by_id[target]); columns.effects.push_back(eid);
        columns.row_only &= eid < 0;
      }
      std::int64_t pid = -1;
      if (guard != Py_None) {
        auto* id = PyObject_CallOneArg(effect_id, guard);
        if (!id) throw std::invalid_argument("cold productivity effect failed");
        try { pid = SymbolicInteger(id, -1, INT32_MAX); }
        catch (...) { Py_DECREF(id); throw; }
        Py_DECREF(id);
      }
      Py_CLEAR(productive);
      columns.offsets.push_back(columns.targets.size());
      columns.cores.push_back(state.core); columns.continuations.push_back(state.continuation);
      columns.productive_effects.push_back(pid); columns.modes.push_back(mode_id);
      columns.row_only &= mode_id != 3;
    }
    return columns.Publish();
  } catch (const std::bad_alloc&) { if (!PyErr_Occurred()) PyErr_NoMemory();
  } catch (const std::exception& e) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); }
  Py_XDECREF(productive); return nullptr;
}

PyObject* BuildSymbolicLocalProgramKey(PyObject* core, PyObject* pcs, PyObject* effects, PyObject* memo);
PyObject* PrepareSymbolicLocalInputs(PyObject*, PyObject* args);
PyObject* RemapSymbolicPlanEffectsCore(PyObject* choice, PyObject* semantic,
    unsigned int choice_offset, unsigned int semantic_offset, PyObject* types);

PyObject* CompileSchemaSelectorPlan(PyObject* inputs, PyObject* context, PyObject* tool,
    PyObject* plan_type, PyObject* rejected, PyObject* needs_fallback,
    PyObject* phase, PyObject* keywords, unsigned int choice_offset, unsigned int semantic_offset) {
  if (SymbolicTupleSize(inputs) != 2) throw std::invalid_argument("invalid lowered selector input");
  auto* ordinary = PyTuple_GET_ITEM(inputs, 0);
  auto* effects = PyTuple_GET_ITEM(inputs, 1);
  const auto count = SymbolicTupleSize(effects);
  if (!count) return Py_NewRef(needs_fallback);
  auto* source = PyTuple_GET_ITEM(context, 0);
  auto* pcs = PyTuple_GET_ITEM(context, 1);
  auto* programs = PyTuple_GET_ITEM(context, 2);
  ColdPyOwner lookup(BuildSymbolicLocalProgramKey(source, pcs, effects, programs));
  if (!lookup.value) return nullptr;
  auto* key = PyTuple_GET_ITEM(lookup.value, 0);
  auto* known = PyTuple_GET_ITEM(lookup.value, 1);
  bool residual = PyTuple_GET_ITEM(lookup.value, 2) == Py_True;
  ColdPyOwner program(nullptr);
  if (known != Py_None) {
    if (SymbolicTupleSize(known) != 2) throw std::invalid_argument("invalid local program memo record");
    program.value = Py_NewRef(PyTuple_GET_ITEM(known, 1));
  } else if (residual) {
    ColdPyOwner record(PyTuple_Pack(2, effects, Py_None));
    if (!record.value || PyDict_SetItem(programs, key, record.value) < 0) return nullptr;
    program.value = Py_NewRef(Py_None);
  } else {
    auto* miss = PyTuple_GET_ITEM(context, 3);
    if (PyTuple_CheckExact(miss)) {
      // Reuse both existing native transactions. Preserve effects-before-core
      // binding and compiler interning order; no new compiler or memo tier.
      auto* cores = PyTuple_GET_ITEM(miss, 0);
      auto* core = PyList_GET_ITEM(cores, SymbolicInteger(source, 0, PyList_GET_SIZE(cores) - 1));
      ColdPyOwner bindings(PyTuple_Pack(7, core, pcs, effects, PyTuple_GET_ITEM(miss, 1),
          PyTuple_GET_ITEM(miss, 2), PyTuple_GET_ITEM(miss, 3), PyTuple_GET_ITEM(miss, 4)));
      if (!bindings.value) return nullptr;
      ColdPyOwner prepared(PrepareSymbolicLocalInputs(nullptr, bindings.value));
      if (!prepared.value) return nullptr;
      ColdPyOwner publication(PyTuple_Pack(6, source, effects, programs, key,
          PyTuple_GET_ITEM(miss, 8), PyTuple_GET_ITEM(miss, 9)));
      if (!publication.value) return nullptr;
      ColdPyOwner call(PyTuple_Pack(7, PyTuple_GET_ITEM(prepared.value, 0), PyTuple_GET_ITEM(prepared.value, 1),
          PyTuple_GET_ITEM(miss, 5), PyTuple_GET_ITEM(miss, 6), PyTuple_GET_ITEM(miss, 7), pcs, publication.value));
      if (!call.value) return nullptr;
      program.value = CompileSymbolicLocal(nullptr, call.value);
    } else {
      // Custom/reference compiler callbacks keep the authoritative miss path.
      PyObject* values[] = {source, pcs, effects, key};
      program.value = PyObject_Vectorcall(miss, values, 4, nullptr);
    }
    if (!program.value) return nullptr;
  }
  if (program.value == Py_None) {
    // A cached rejection intentionally carries no residual flag. Inspect only
    // this negative-result case, just as the authoritative resolver does.
    for (Py_ssize_t i = 0; !residual && i < count; ++i) {
      SymbolicAttribute rows(PyTuple_GET_ITEM(effects, i), "residuals");
      residual = SymbolicTupleSize(rows.value) != 0;
    }
    return Py_NewRef(residual ? needs_fallback : rejected);
  }
  ColdPyOwner plan_key(Py_BuildValue("OON", tool, ordinary, PyLong_FromVoidPtr(program.value)));
  if (!plan_key.value) return nullptr;
  auto* plans = PyTuple_GET_ITEM(context, 4);
  known = PyDict_GetItemWithError(plans, plan_key.value);
  if (!known && PyErr_Occurred()) return nullptr;
  if (known && known != Py_None) {
    ColdPyOwner cached(Py_NewRef(known));
    SymbolicAttribute owner(cached.value, "local_program");
    if (owner.value != program.value) {
      PyErr_SetString(PyExc_RuntimeError, "local program identity collision"); return nullptr;
    }
    return Py_NewRef(cached.value);
  }
  PublishedObject coordinate(PyTuple_GET_ITEM(context, 6));
  coordinate.Set("local_core_id", PyObject_GetAttrString(program.value, "target_core_id"));
  coordinate.Set("continuation_id", PyLong_FromLong(0));
  ColdPyOwner schema_state(coordinate.Take());
  if (!schema_state.value) return nullptr;
  PyObject* values[] = {phase, ordinary, tool, schema_state.value};
  ColdPyOwner target(PyObject_Vectorcall(PyTuple_GET_ITEM(context, 5), values, 1, keywords));
  if (!target.value) return nullptr;
  SymbolicAttribute choice(program.value, "choice_program"), semantic(program.value, "semantic_program");
  ColdPyOwner remapped(RemapSymbolicPlanEffectsCore(choice.value, semantic.value,
      choice_offset, semantic_offset, PyTuple_GET_ITEM(context, 9)));
  if (!remapped.value) return nullptr;
  ColdPyOwner result(nullptr);
  if (plan_type == reinterpret_cast<PyObject*>(&kNativeSelectorPlanType)) {
    result.value = MakeNativeSelectorPlan(SymbolicInteger(tool, 0, UINT32_MAX),
        SymbolicAttributeInteger(target.value, "local_core_id", 0, UINT32_MAX),
        program.value, PyTuple_GET_ITEM(remapped.value, 0), PyTuple_GET_ITEM(remapped.value, 1));
  } else {
    // Public test/custom record adapters retain their requested result type.
    PublishedObject plan(plan_type);
    plan.Set("tool_index", Py_NewRef(tool));
    plan.Set("target_core_id", PyObject_GetAttrString(target.value, "local_core_id"));
    plan.Set("local_program", Py_NewRef(program.value));
    plan.Set("choice_effect", Py_NewRef(PyTuple_GET_ITEM(remapped.value, 0)));
    plan.Set("semantic_alternatives", Py_NewRef(PyTuple_GET_ITEM(remapped.value, 1)));
    result.value = plan.Take();
  }
  if (!result.value || PyDict_SetItem(plans, plan_key.value, result.value) < 0) return nullptr;
  return Py_NewRef(result.value);
}

PyObject* ApplyKnownSelectorPlans(PyObject*, PyObject* args) {
  PyObject *state, *schema_state, *descriptors, *plans, *apply_program,
           *fallback, *types, *rejected, *needs_fallback;
  PyObject *cold = Py_None, *plan_context = Py_None;
  Py_ssize_t tool_index;
  if (!PyArg_ParseTuple(args, "OOnOOOOOOO|OO", &state, &schema_state, &tool_index, &descriptors,
      &plans, &apply_program, &fallback, &types, &rejected, &needs_fallback, &cold, &plan_context)) return nullptr;
  if (!PyTuple_CheckExact(types) || PyTuple_GET_SIZE(types) != 5 || tool_index < 0 ||
      !PyCallable_Check(apply_program) || !PyCallable_Check(fallback)) {
    PyErr_SetString(PyExc_TypeError, "invalid selector batch publication inputs"); return nullptr;
  }
  for (Py_ssize_t i = 0; i < 5; ++i) if (!IsCompilerRecordType(PyTuple_GET_ITEM(types, i))) {
    PyErr_SetString(PyExc_TypeError, "selector batch requires fixed-layout records"); return nullptr;
  }
  PyObject* result = nullptr;
  try {
    ColdPyOwner continuation_apply(PyObject_GetAttrString(apply_program, "_native_continuation"));
    if (!continuation_apply.value) {
      if (!PyErr_ExceptionMatches(PyExc_AttributeError)) return nullptr;
      PyErr_Clear();
    } else if (!PyCallable_Check(continuation_apply.value))
      throw std::invalid_argument("invalid native continuation binding");
    ColdPyOwner direct_continuation(nullptr);
    if (continuation_apply.value) {
      ColdPyOwner function(PyObject_GetAttrString(continuation_apply.value, "func"));
      if (!function.value) {
        if (!PyErr_ExceptionMatches(PyExc_AttributeError)) return nullptr;
        PyErr_Clear();
      } else if (PyCFunction_Check(function.value) &&
                 PyCFunction_GET_FUNCTION(function.value) == ApplySymbolicLocalContinuation) {
        direct_continuation.value = PyObject_GetAttrString(continuation_apply.value, "args");
        if (!direct_continuation.value || SymbolicTupleSize(direct_continuation.value) != 5)
          throw std::invalid_argument("native continuation binding has wrong arity");
      }
    }
    PublicationNames<6> fields({"tool_index", "target_core_id", "local_program",
                                "continuation_id", "choice_effect", "semantic_alternatives"});
    if (!fields.valid()) return nullptr;
    ColdPyOwner schema_keywords(nullptr), schema_phase(nullptr), tool(nullptr);
    unsigned int choice_offset = 0, semantic_offset = 0;
    if (plan_context != Py_None) {
      if (cold == Py_None || SymbolicTupleSize(plan_context) != 11 ||
          !PyDict_CheckExact(PyTuple_GET_ITEM(plan_context, 2)) ||
          !(PyCallable_Check(PyTuple_GET_ITEM(plan_context, 3)) || PyTuple_CheckExact(PyTuple_GET_ITEM(plan_context, 3))) ||
          !PyDict_CheckExact(PyTuple_GET_ITEM(plan_context, 4)) ||
          !PyCallable_Check(PyTuple_GET_ITEM(plan_context, 5)) ||
          !IsCompilerRecordType(PyTuple_GET_ITEM(plan_context, 6)))
        throw std::invalid_argument("invalid native selector plan context");
      auto* miss = PyTuple_GET_ITEM(plan_context, 3);
      if (PyTuple_CheckExact(miss) && (SymbolicTupleSize(miss) != 10 || !PyList_CheckExact(PyTuple_GET_ITEM(miss, 0))))
        throw std::invalid_argument("invalid native selector miss binding");
      auto* remap_types = PyTuple_GET_ITEM(plan_context, 9);
      if (SymbolicTupleSize(remap_types) != 5) throw std::invalid_argument("invalid selector remap types");
      for (Py_ssize_t i = 0; i < 5; ++i) if (!IsCompilerRecordType(PyTuple_GET_ITEM(remap_types, i)))
        throw std::invalid_argument("selector remap requires fixed-layout records");
      choice_offset = SymbolicInteger(PyTuple_GET_ITEM(plan_context, 7), 0, UINT32_MAX);
      semantic_offset = SymbolicInteger(PyTuple_GET_ITEM(plan_context, 8), 0, UINT32_MAX);
      auto* phase = PyTuple_GET_ITEM(plan_context, 10);
      if (!PyUnicode_Check(phase) || PyUnicode_CompareWithASCIIString(phase, "schema") != 0)
        throw std::invalid_argument("native selector plan requires schema phase");
      schema_keywords.value = Py_BuildValue("(sss)", "ordinary_state", "tool_index", "schema_state");
      // Keep the compiler's shared phase owner. Recreating this constant for
      // every batch would be retained by new cores and duplicated in pickle.
      schema_phase.value = Py_NewRef(phase);
      tool.value = PyLong_FromSsize_t(tool_index);
      if (!schema_keywords.value || !schema_phase.value || !tool.value) throw std::bad_alloc();
    }
    const auto count = SymbolicTupleSize(descriptors);
    ColdPyOwner owned_plans(cold == Py_None ? nullptr : PyTuple_New(count));
    ColdPyOwner keys(cold == Py_None ? nullptr : PyTuple_New(count));
    ColdPyOwner missing(cold == Py_None ? nullptr : PyList_New(0));
    ColdPyOwner lowered(nullptr), compile_keywords(nullptr);
    PyObject *cache = nullptr, *compile = nullptr, *schema_context = nullptr;
    if (cold != Py_None) {
      if (!owned_plans.value || !keys.value || !missing.value) throw std::bad_alloc();
      if (SymbolicTupleSize(cold) != 6 || plans != Py_None ||
          !PyDict_CheckExact(PyTuple_GET_ITEM(cold, 0)))
        throw std::invalid_argument("invalid cold selector compilation context");
      cache = PyTuple_GET_ITEM(cold, 0);
      auto* core = PyTuple_GET_ITEM(cold, 1);
      compile = PyTuple_GET_ITEM(cold, 2);
      auto* extract = PyTuple_GET_ITEM(cold, 3);
      schema_context = PyTuple_GET_ITEM(cold, 5);
      if (!PyLong_CheckExact(core) || !PyCallable_Check(compile) || !PyCallable_Check(extract))
        throw std::invalid_argument("invalid cold selector callbacks");
      for (Py_ssize_t i = 0; i < count; ++i) {
        auto* descriptor = PyTuple_GET_ITEM(descriptors, i);
        auto* key = Py_BuildValue("ON", core, PyLong_FromVoidPtr(descriptor));
        if (!key) throw std::bad_alloc();
        PyTuple_SET_ITEM(keys.value, i, key);
        auto* known = PyDict_GetItemWithError(cache, key);
        if (!known && PyErr_Occurred()) return nullptr;
        if (known && (SymbolicTupleSize(known) != 2 || PyTuple_GET_ITEM(known, 0) != descriptor)) {
          PyErr_SetString(PyExc_RuntimeError, "descriptor identity collision"); return nullptr;
        }
        if (known && PyTuple_GET_ITEM(known, 1) == Py_None)
          throw std::invalid_argument("cold selector cache contains a missing plan");
        PyTuple_SET_ITEM(owned_plans.value, i, Py_NewRef(known ? PyTuple_GET_ITEM(known, 1) : Py_None));
        if (!known && PyList_Append(missing.value, descriptor) < 0) return nullptr;
      }
      if (PyList_GET_SIZE(missing.value)) {
        ColdPyOwner inputs(PyList_AsTuple(missing.value));
        if (!inputs.value) throw std::bad_alloc();
        lowered.value = PyObject_CallFunctionObjArgs(extract, PyTuple_GET_ITEM(cold, 4), inputs.value, nullptr);
        if (!lowered.value) return nullptr;
        // Unsupported lowering has not compiled/applied or mutated the cache.
        if (lowered.value == Py_None) Py_RETURN_NONE;
        if (SymbolicTupleSize(lowered.value) != PyList_GET_SIZE(missing.value))
          throw std::invalid_argument("cold selector input cardinality differs");
        compile_keywords.value = Py_BuildValue("(ss)", "_schema_inputs", "_schema_context");
        if (!compile_keywords.value) throw std::bad_alloc();
      }
      plans = owned_plans.value;
    } else if (SymbolicTupleSize(plans) != count)
      throw std::invalid_argument("selector batch cardinality differs");
    SymbolicAttribute source_continuation(state, "continuation_id");
    result = PyTuple_New(count);
    if (!result) throw std::bad_alloc();
    auto* static_type = reinterpret_cast<PyTypeObject*>(PyTuple_GET_ITEM(types, 0));
    auto* identity_type = reinterpret_cast<PyTypeObject*>(PyTuple_GET_ITEM(types, 1));
    auto* schema_type = reinterpret_cast<PyTypeObject*>(PyTuple_GET_ITEM(types, 2));
    Py_ssize_t input_index = 0;
    for (Py_ssize_t i = 0; i < count; ++i) {
      auto* plan = PyTuple_GET_ITEM(plans, i);
      if (cold != Py_None && plan == Py_None) {
        if (!lowered.value || input_index >= PyTuple_GET_SIZE(lowered.value))
          throw std::invalid_argument("cold selector cache contains a missing plan");
        auto* inputs = PyTuple_GET_ITEM(lowered.value, input_index++);
        PyObject* values[] = {state, PyTuple_GET_ITEM(descriptors, i), inputs, schema_context};
        ColdPyOwner compiled(inputs == Py_None ? Py_NewRef(rejected) :
            plan_context == Py_None ? PyObject_Vectorcall(compile, values, 2, compile_keywords.value) :
            CompileSchemaSelectorPlan(inputs, plan_context, tool.value, PyTuple_GET_ITEM(types, 2),
                rejected, needs_fallback, schema_phase.value, schema_keywords.value,
                choice_offset, semantic_offset));
        if (!compiled.value) { Py_DECREF(result); return nullptr; }
        ColdPyOwner record(PyTuple_Pack(2, PyTuple_GET_ITEM(descriptors, i), compiled.value));
        if (!record.value || PyDict_SetItem(cache, PyTuple_GET_ITEM(keys.value, i), record.value) < 0) {
          Py_DECREF(result); return nullptr;
        }
        Py_DECREF(plan);
        PyTuple_SET_ITEM(plans, i, Py_NewRef(compiled.value));
        plan = compiled.value;
      }
      PyObject* value = nullptr;
      if (plan == rejected) value = Py_NewRef(Py_None);
      else if (Py_TYPE(plan) == static_type) value = PyObject_GetAttrString(plan, "transition");
      else {
        bool schema = Py_TYPE(plan) == schema_type;
        bool ordinary = Py_TYPE(plan) == identity_type;
        auto* native_plan = Py_TYPE(plan) == &kNativeSelectorPlanType ? reinterpret_cast<NativeSelectorPlan*>(plan) : nullptr;
        if (schema) {
          if (native_plan) schema = native_plan->tool == tool_index;
          else {
            SymbolicAttribute tool(plan, "tool_index", fields[0]);
            schema = SymbolicInteger(tool.value, 0, INT64_MAX) == tool_index;
          }
        }
        if (plan == needs_fallback || (!schema && !ordinary)) {
          // Context-dependent plans retain the authoritative resolver. No
          // speculative application or reordering across this boundary.
          value = PyObject_CallFunctionObjArgs(fallback, state, PyTuple_GET_ITEM(descriptors, i), plan, nullptr);
        } else {
          PyObject* continuation = nullptr;
          if (ordinary) continuation = Py_NewRef(source_continuation.value);
          else {
            ColdPyOwner program(native_plan ? Py_NewRef(native_plan->program) : PyObject_GetAttr(plan, fields[2]));
            if (!program.value) { Py_DECREF(result); return nullptr; }
            if (direct_continuation.value) {
              auto* bindings = direct_continuation.value;
              continuation = ApplySymbolicLocalTransitionImpl(
                  PyTuple_GET_ITEM(bindings, 0), PyTuple_GET_ITEM(bindings, 1),
                  PyTuple_GET_ITEM(bindings, 2), PyTuple_GET_ITEM(bindings, 3),
                  PyTuple_GET_ITEM(bindings, 4), schema_state, program.value, true);
            } else if (continuation_apply.value) {
              continuation = PyObject_CallFunctionObjArgs(continuation_apply.value, schema_state, program.value, nullptr);
            } else {
              auto* applied = PyObject_CallFunctionObjArgs(apply_program, schema_state, program.value, nullptr);
              if (!applied) { Py_DECREF(result); return nullptr; }
              auto* applied_target = PyObject_GetAttrString(applied, "target");
              Py_DECREF(applied);
              if (!applied_target) { Py_DECREF(result); return nullptr; }
              continuation = PyObject_GetAttrString(applied_target, "continuation_id");
              Py_DECREF(applied_target);
            }
            if (!continuation || continuation == Py_None) {
              Py_XDECREF(continuation);
              if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "native selector has no target continuation");
              Py_DECREF(result); return nullptr;
            }
          }
          PublishedObject target(PyTuple_GET_ITEM(types, 3));
          target.Set(fields[3], continuation);
          target.Set("local_core_id", native_plan ? PyLong_FromUnsignedLong(native_plan->target) : PyObject_GetAttr(plan, fields[1]));
          PublishedObject transition(PyTuple_GET_ITEM(types, 4));
          transition.Set("target", target.Take());
          transition.Set(fields[4], native_plan ? Py_NewRef(native_plan->choice) : PyObject_GetAttr(plan, fields[4]));
          transition.Set(fields[5], native_plan ? Py_NewRef(native_plan->semantic) : PyObject_GetAttr(plan, fields[5]));
          value = transition.Take();
        }
      }
      if (!value) { Py_DECREF(result); return nullptr; }
      PyTuple_SET_ITEM(result, i, value);
    }
    if (cold != Py_None) {
      auto* published = PyTuple_Pack(2, plans, result);
      Py_DECREF(result);
      return published;
    }
    return result;
  } catch (const std::bad_alloc&) { if (!PyErr_Occurred()) PyErr_NoMemory();
  } catch (const std::exception& e) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); }
  Py_XDECREF(result); return nullptr;
}

struct ColdRecursionScope {
  bool entered;
  ColdRecursionScope() : entered(Py_EnterRecursiveCall(" in cold identity metadata") == 0) {}
  ~ColdRecursionScope() { if (entered) Py_LeaveRecursiveCall(); }
};

PyObject* InterpretLocalSignatures(PyObject*, PyObject* args) {
  PyObject *signatures, *replay_flags, *requires_replay;
  if (!PyArg_ParseTuple(args, "OOO", &signatures, &replay_flags, &requires_replay)) return nullptr;
  if (!PyCallable_Check(requires_replay)) {
    PyErr_SetString(PyExc_TypeError, "invalid local signature interpreter"); return nullptr;
  }
  try {
    const auto count = SymbolicTupleSize(signatures);
    if (SymbolicTupleSize(replay_flags) != count)
      throw std::invalid_argument("local signature input cardinality differs");
    ColdPyOwner ids(PyTuple_New(count));
    ColdPyOwner canonical(PyDict_New());
    ColdPyOwner effects(PyList_New(0));
    if (!ids.value || !canonical.value || !effects.value) throw std::bad_alloc();
    for (Py_ssize_t i = 0; i < count; ++i) {
      auto* effect = PyTuple_GET_ITEM(signatures, i);
      auto reject = PyObject_IsTrue(PyTuple_GET_ITEM(replay_flags, i));
      if (reject < 0) throw std::invalid_argument("invalid exact replay flag");
      if (!reject) {
        ColdPyOwner replay(PyObject_CallOneArg(requires_replay, effect));
        if (!replay.value) throw std::invalid_argument("symbolic replay policy failed");
        reject = PyObject_IsTrue(replay.value);
        if (reject < 0) throw std::invalid_argument("invalid symbolic replay flag");
      }
      if (reject) { PyTuple_SET_ITEM(ids.value, i, Py_NewRef(Py_None)); continue; }
      auto* known = PyDict_GetItemWithError(canonical.value, effect);
      if (!known) {
        if (PyErr_Occurred()) throw std::invalid_argument("effect identity lookup failed");
        ColdPyOwner ordinal(PyLong_FromSsize_t(PyList_GET_SIZE(effects.value)));
        ColdPyOwner source(PyLong_FromSsize_t(i));
        if (!ordinal.value || !source.value) throw std::bad_alloc();
        if (PyDict_SetItem(canonical.value, effect, ordinal.value) < 0 ||
            PyList_Append(effects.value, source.value) < 0)
          throw std::invalid_argument("effect publication failed");
        PyTuple_SET_ITEM(ids.value, i, Py_NewRef(ordinal.value));
      } else PyTuple_SET_ITEM(ids.value, i, Py_NewRef(known));
    }
    ColdPyOwner published_effects(PyList_AsTuple(effects.value));
    if (!published_effects.value) throw std::bad_alloc();
    return PyTuple_Pack(2, ids.value, published_effects.value);
  } catch (const std::bad_alloc&) { if (!PyErr_Occurred()) PyErr_NoMemory();
  } catch (const std::exception& e) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); }
  return nullptr;
}

PyObject* PublishInterpretedSignatures(PyObject*, PyObject* args) {
  PyObject *namespace_object, *signatures, *sources, *effect_type;
  if (!PyArg_ParseTuple(args, "OOOO", &namespace_object, &signatures, &sources, &effect_type)) return nullptr;
  if (!IsCompilerRecordType(effect_type)) {
    PyErr_SetString(PyExc_TypeError, "invalid stable effect record type"); return nullptr;
  }
  try {
    const auto count = SymbolicTupleSize(sources), inputs = SymbolicTupleSize(signatures);
    if (SymbolicTupleSize(namespace_object) != 2)
      throw std::invalid_argument("invalid local signature namespace");
    auto* fingerprint = PyTuple_GET_ITEM(namespace_object, 0);
    auto* local_state = PyTuple_GET_ITEM(namespace_object, 1);
    if (!PyUnicode_Check(fingerprint) || PyUnicode_GET_LENGTH(fingerprint) == 0 ||
        !PyLong_Check(local_state) || PyBool_Check(local_state))
      throw std::invalid_argument("invalid local signature namespace");
    ColdPyOwner result(PyTuple_New(count));
    if (!result.value) throw std::bad_alloc();
    PublicationNames<3> names({"component_fingerprint", "component_local_state_id", "effect"});
    if (!names.valid()) return nullptr;
    for (Py_ssize_t i = 0; i < count; ++i) {
      const auto source = SymbolicInteger(PyTuple_GET_ITEM(sources, i), 0, inputs - 1);
      PublishedObject stable(effect_type);
      stable.Set(names[0], Py_NewRef(fingerprint));
      stable.Set(names[1], Py_NewRef(local_state));
      stable.Set(names[2], Py_NewRef(PyTuple_GET_ITEM(signatures, source)));
      auto* value = stable.Take();
      if (!value) throw std::bad_alloc();
      PyTuple_SET_ITEM(result.value, i, value);
    }
    return Py_NewRef(result.value);
  } catch (const std::bad_alloc&) { if (!PyErr_Occurred()) PyErr_NoMemory();
  } catch (const std::exception& e) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); }
  return nullptr;
}

void AppendColdLength(std::string& output, std::uint64_t length) {
  for (int shift = 56; shift >= 0; shift -= 8) output += static_cast<char>(length >> shift);
}
bool EncodeColdOutcome(PyObject* value, PyObject* reject_type, PyObject* fallback, std::string& output) {
  ColdRecursionScope scope;
  if (!scope.entered) throw std::invalid_argument("cold outcome recursion");
  if (Py_TYPE(value) == reinterpret_cast<PyTypeObject*>(reject_type)) { output += 'R'; return true; }
  if (value == Py_None) { output += 'N'; return true; }
  if (PyBool_Check(value)) { output += value == Py_True ? "B1" : "B0"; return true; }
  if (PyLong_CheckExact(value)) {
    int overflow = 0;
    const auto number = PyLong_AsLongLongAndOverflow(value, &overflow);
    if (PyErr_Occurred()) throw std::invalid_argument("invalid cold integer outcome");
    if (!overflow) {
      char buffer[32]; const auto converted = std::to_chars(buffer, buffer + sizeof(buffer), number);
      output += 'I'; output.append(buffer, converted.ptr); output += ';'; return true;
    }
  } else if (PyBytes_CheckExact(value) || PyUnicode_CheckExact(value)) {
    Py_ssize_t length;
    const char* data;
    const bool text = PyUnicode_CheckExact(value);
    if (text) {
      data = PyUnicode_AsUTF8AndSize(value, &length);
      if (!data) throw std::invalid_argument("invalid UTF-8 outcome");
    } else { data = PyBytes_AS_STRING(value); length = PyBytes_GET_SIZE(value); }
    output += text ? 'S' : 'Y'; AppendColdLength(output, length); output.append(data, length); return true;
  } else if (PyTuple_CheckExact(value)) {
    output += 'T'; AppendColdLength(output, PyTuple_GET_SIZE(value));
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(value); ++i) {
      std::string item;
      if (!EncodeColdOutcome(PyTuple_GET_ITEM(value, i), reject_type, fallback, item)) return false;
      AppendColdLength(output, item.size()); output += item;
    }
    return true;
  } else if (PyFrozenSet_CheckExact(value)) {
    std::vector<std::string> items;
    items.reserve(PySet_GET_SIZE(value));
    ColdPyOwner iterator(PyObject_GetIter(value));
    if (!iterator.value) throw std::invalid_argument("invalid frozen outcome set");
    while (auto* next = PyIter_Next(iterator.value)) {
      ColdPyOwner item(next);
      items.emplace_back();
      if (!EncodeColdOutcome(item.value, reject_type, fallback, items.back())) return false;
    }
    if (PyErr_Occurred()) throw std::invalid_argument("outcome set iteration failed");
    std::sort(items.begin(), items.end());
    output += 'Z'; AppendColdLength(output, items.size());
    for (const auto& item : items) { AppendColdLength(output, item.size()); output += item; }
    return true;
  }
  // Arbitrary precision integers, float.hex and custom subclasses keep their
  // exact public encoding; common compiler integer/tuple targets stay native.
  ColdPyOwner encoded(PyObject_CallOneArg(fallback, value));
  if (!encoded.value) throw std::invalid_argument("cold outcome encoding failed");
  if (encoded.value == Py_None) return false;
  if (!PyBytes_Check(encoded.value)) throw std::invalid_argument("invalid outcome encoding result");
  output.append(PyBytes_AS_STRING(encoded.value), PyBytes_GET_SIZE(encoded.value)); return true;
}
PyObject* PreparePartitionIdentityRows(PyObject*, PyObject* args) {
  PyObject *groups, *memberships, *default_outcome, *reject_type, *fallback;
  if (!PyArg_ParseTuple(args, "OOOOO", &groups, &memberships, &default_outcome, &reject_type, &fallback)) return nullptr;
  if (!PyType_Check(reject_type) || !PyCallable_Check(fallback)) {
    PyErr_SetString(PyExc_TypeError, "invalid partition identity encoder"); return nullptr;
  }
  PyObject *rows = nullptr, *default_bytes = nullptr;
  try {
    const auto count = SymbolicTupleSize(groups);
    if (SymbolicTupleSize(memberships) != count) throw std::invalid_argument("partition identity cardinality differs");
    std::string encoded;
    if (!EncodeColdOutcome(default_outcome, reject_type, fallback, encoded)) Py_RETURN_NONE;
    std::vector<std::pair<std::string, Py_ssize_t>> ordered;
    ordered.reserve(count);
    for (Py_ssize_t i = 0; i < count; ++i) {
      SymbolicAttribute outcome(PyTuple_GET_ITEM(groups, i), "outcome");
      ordered.emplace_back(std::string(), i);
      if (!EncodeColdOutcome(outcome.value, reject_type, fallback, ordered.back().first)) Py_RETURN_NONE;
    }
    std::stable_sort(ordered.begin(), ordered.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    rows = PyTuple_New(count);
    default_bytes = PyBytes_FromStringAndSize(encoded.data(), encoded.size());
    if (!rows || !default_bytes) throw std::bad_alloc();
    for (Py_ssize_t i = 0; i < count; ++i) {
      auto* label = PyBytes_FromStringAndSize(ordered[i].first.data(), ordered[i].first.size());
      if (!label) throw std::bad_alloc();
      auto* row = PyTuple_Pack(2, label, PyTuple_GET_ITEM(memberships, ordered[i].second)); Py_DECREF(label);
      if (!row) throw std::bad_alloc();
      PyTuple_SET_ITEM(rows, i, row);
    }
    return Py_BuildValue("NN", default_bytes, rows);
  } catch (const std::bad_alloc&) { if (!PyErr_Occurred()) PyErr_NoMemory();
  } catch (const std::exception& e) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); }
  Py_XDECREF(rows); Py_XDECREF(default_bytes); return nullptr;
}

PyObject* ColdStructuralHint(PyObject* value, PyObject* arrays, PyObject* keys, PyObject* fallback, PyObject* tags) {
  ColdRecursionScope scope;
  if (!scope.entered) return nullptr;
  if (PyTuple_CheckExact(value)) {
    ColdPyOwner children(PyTuple_New(PyTuple_GET_SIZE(value)));
    if (!children.value) return nullptr;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(value); ++i) {
      auto* child = ColdStructuralHint(PyTuple_GET_ITEM(value, i), arrays, keys, fallback, tags);
      if (!child) return nullptr;
      PyTuple_SET_ITEM(children.value, i, child);
    }
    return PyTuple_Pack(2, PyTuple_GET_ITEM(tags, 0), children.value);
  }
  if (PyBytes_CheckExact(value)) {
    const auto n = PyBytes_GET_SIZE(value), edge = std::min<Py_ssize_t>(n, 8);
    ColdPyOwner length(PyLong_FromSsize_t(n));
    ColdPyOwner first(PyBytes_FromStringAndSize(PyBytes_AS_STRING(value), edge));
    ColdPyOwner last(PyBytes_FromStringAndSize(PyBytes_AS_STRING(value) + n - edge, edge));
    if (!length.value || !first.value || !last.value) return nullptr;
    return PyTuple_Pack(4, PyTuple_GET_ITEM(tags, 1), length.value, first.value, last.value);
  }
  if (Py_TYPE(value) == reinterpret_cast<PyTypeObject*>(arrays)) {
    SymbolicAttribute dtype(value, "dtype"), shape(value, "shape"), name(dtype.value, "str");
    return PyTuple_Pack(3, PyTuple_GET_ITEM(tags, 2), name.value, shape.value);
  }
  if (PyMemoryView_Check(value)) {
    SymbolicAttribute format(value, "format"), shape(value, "shape");
    return PyTuple_Pack(3, PyTuple_GET_ITEM(tags, 3), format.value, shape.value);
  }
  if (Py_TYPE(value) == reinterpret_cast<PyTypeObject*>(keys)) {
    SymbolicAttribute bucket(value, "_bucket");
    return PyTuple_Pack(2, PyTuple_GET_ITEM(tags, 4), bucket.value);
  }
  if (value == Py_None || PyBool_Check(value) || PyLong_CheckExact(value) || PyFloat_CheckExact(value) || PyUnicode_CheckExact(value))
    return PyTuple_Pack(2, reinterpret_cast<PyObject*>(Py_TYPE(value)), value);
  // Ordinary opaque keys (notably exact membership owners) use only type and
  // value. Keep that default in native code too: calling _hint for every row
  // repeated five Python isinstance checks and rebuilt the same tiny tuple.
  // Custom __class__ and structural subclasses must retain the public path.
  PyObject* structural_types[] = {arrays, reinterpret_cast<PyObject*>(&PyBytes_Type),
      reinterpret_cast<PyObject*>(&PyMemoryView_Type), reinterpret_cast<PyObject*>(&PyTuple_Type), keys};
  for (auto* type : structural_types) {
    const auto matches = PyObject_IsInstance(value, type);
    if (matches < 0) return nullptr;
    if (matches) return PyObject_CallOneArg(fallback, value);
  }
  return PyTuple_Pack(2, reinterpret_cast<PyObject*>(Py_TYPE(value)), value);
}
PyObject* ColdStructuralBucket(PyObject*, PyObject* args) {
  PyObject *parts, *arrays, *keys, *fallback;
  if (!PyArg_ParseTuple(args, "OOOO", &parts, &arrays, &keys, &fallback)) return nullptr;
  if (!PyType_Check(arrays) || !PyType_Check(keys) || !PyCallable_Check(fallback)) {
    PyErr_SetString(PyExc_TypeError, "invalid structural hint types"); return nullptr;
  }
  if (!PyTuple_CheckExact(parts)) Py_RETURN_NONE;
  try {
    ColdPyOwner tags(Py_BuildValue("(sssss)", "tuple", "buffer", "array", "view", "key"));
    ColdPyOwner hints(PyTuple_New(PyTuple_GET_SIZE(parts)));
    if (!tags.value || !hints.value) throw std::bad_alloc();
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(parts); ++i) {
      auto* hint = ColdStructuralHint(PyTuple_GET_ITEM(parts, i), arrays, keys, fallback, tags.value);
      if (!hint) throw std::invalid_argument("structural hint construction failed");
      PyTuple_SET_ITEM(hints.value, i, hint);
    }
    const auto bucket = PyObject_Hash(hints.value);
    if (bucket == -1 && PyErr_Occurred()) throw std::invalid_argument("structural hint hash failed");
    return PyLong_FromSsize_t(bucket);
  } catch (const std::bad_alloc&) { if (!PyErr_Occurred()) PyErr_NoMemory();
  } catch (const std::exception& e) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); }
  return nullptr;
}

PyObject* BuildSymbolicLocalProgramKey(PyObject* core, PyObject* pcs, PyObject* effects, PyObject* memo) {
  if (memo != Py_None && !PyDict_CheckExact(memo)) {
    PyErr_SetString(PyExc_TypeError, "local program memo must be a dictionary"); return nullptr;
  }
  PyObject* key = nullptr;
  try {
    const auto n = SymbolicTupleSize(pcs);
    if (SymbolicTupleSize(effects) != n) throw std::invalid_argument("local program source/effect cardinality differs");
    if (n > (PY_SSIZE_T_MAX / 8 - 1) / 2) throw std::overflow_error("local program key exceeds buffer limit");
    const auto core_id = SymbolicInteger(core, 0, INT64_MAX);
    key = PyBytes_FromStringAndSize(nullptr, (1+2*n)*8);
    if (!key) return nullptr;
    auto* data = PyBytes_AS_STRING(key);
    const auto core_word = static_cast<std::uint64_t>(core_id);
    std::memcpy(data, &core_word, 8);
    std::int64_t previous = INT64_MIN;
    for (Py_ssize_t i = 0; i < n; ++i) {
      const auto pc = SymbolicInteger(PyTuple_GET_ITEM(pcs, i), INT32_MIN, INT32_MAX);
      if (pc <= previous) throw std::invalid_argument("local program source PCs must be sorted and unique");
      previous = pc;
      auto* effect = PyTuple_GET_ITEM(effects, i);
      const std::uint64_t words[] = {static_cast<std::uint64_t>(pc), static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(effect))};
      std::memcpy(data+(1+2*i)*8, words, 16);
    }
    // This key is process-local construction metadata. The existing memo
    // value owns all effect objects, so addresses cannot be reused while live.
    if (memo != Py_None) {
      auto* known = PyDict_GetItemWithError(memo, key);
      if (!known && PyErr_Occurred()) throw std::invalid_argument("local program lookup failed");
      // A stored rejection is a tuple whose second item is None, not a miss.
      // Immutable effects need no repeated residual-field scan on either hit.
      if (known) return Py_BuildValue("NOO", key, known, Py_False);
    }
    bool residual = false;
    for (Py_ssize_t i = 0; i < n; ++i) {
      SymbolicAttribute rows(PyTuple_GET_ITEM(effects, i), "residuals");
      residual |= SymbolicTupleSize(rows.value) != 0;
    }
    if (memo != Py_None) return Py_BuildValue("NOO", key, Py_None, residual ? Py_True : Py_False);
    return Py_BuildValue("NO", key, residual ? Py_True : Py_False);
  } catch (const std::bad_alloc&) { if (!PyErr_Occurred()) PyErr_NoMemory();
  } catch (const std::exception& e) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); }
  Py_XDECREF(key); return nullptr;
}

PyObject* SymbolicLocalProgramKey(PyObject*, PyObject* args) {
  PyObject *core, *pcs, *effects, *memo = Py_None;
  if (!PyArg_ParseTuple(args, "OOO|O", &core, &pcs, &effects, &memo)) return nullptr;
  return BuildSymbolicLocalProgramKey(core, pcs, effects, memo);
}

PyObject* RemapSymbolicPlanEffectsCore(PyObject* choice, PyObject* semantic,
    unsigned int choice_offset, unsigned int semantic_offset, PyObject* types) {
  PyObject *effect_value = nullptr;
  try {
    auto ops = SymbolicRecordOps(choice, "ops");
    for (auto& op : ops) {
      if (op.kind == 4 || op.spec > UINT32_MAX-choice_offset) throw std::invalid_argument("invalid executable choice program");
      op.spec += choice_offset;
    }
    auto provenance = SymbolicRecordOps(semantic, "ops");
    std::vector<std::array<std::uint32_t, 3>> alternatives;
    std::map<std::uint32_t, std::uint32_t> occurrences;
    alternatives.reserve(provenance.size());
    for (const auto& op : provenance) {
      if (op.kind != 4 || op.field < 0 || op.spec > UINT32_MAX-semantic_offset)
        throw std::invalid_argument("invalid semantic choice program");
      alternatives.push_back({op.spec+semantic_offset, static_cast<std::uint32_t>(op.field), occurrences[op.spec]++});
    }
    PublishedObject effect(PyTuple_GET_ITEM(types, 3));
    if (ops.empty()) effect.Set("steps", PyTuple_New(0));
    else {
      PyObject* program_value;
      if (!choice_offset) program_value = Py_NewRef(choice);
      else {
        PublishedObject program(PyTuple_GET_ITEM(types, 1));
        program.Set("ops", PublishChoiceOps(ops, PyTuple_GET_ITEM(types, 0))); program_value = program.Take();
      }
      if (!program_value) return nullptr;
      PublishedObject step(PyTuple_GET_ITEM(types, 2));
      step.Set("programs", PyTuple_Pack(1, program_value)); Py_DECREF(program_value);
      step.Set("commit", Py_NewRef(Py_True));
      auto* step_value = step.Take();
      if (!step_value) return nullptr;
      effect.Set("steps", PyTuple_Pack(1, step_value)); Py_DECREF(step_value);
    }
    effect_value = effect.Take();
    if (!effect_value) return nullptr;
    auto* semantic_value = PublishReplaySemantic(alternatives, PyTuple_GET_ITEM(types, 4));
    if (!semantic_value) { Py_DECREF(effect_value); return nullptr; }
    return Py_BuildValue("NN", effect_value, semantic_value);
  } catch (const std::bad_alloc&) { if (!PyErr_Occurred()) PyErr_NoMemory();
  } catch (const std::exception& e) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); }
  Py_XDECREF(effect_value); return nullptr;
}

PyObject* RemapSymbolicPlanEffects(PyObject*, PyObject* args) {
  PyObject *choice, *semantic, *types;
  unsigned int choice_offset, semantic_offset;
  if (!PyArg_ParseTuple(args, "OOIIO", &choice, &semantic, &choice_offset, &semantic_offset, &types)) return nullptr;
  if (!PyTuple_CheckExact(types) || PyTuple_GET_SIZE(types) != 5) {
    PyErr_SetString(PyExc_TypeError, "invalid plan effect publication types"); return nullptr;
  }
  for (Py_ssize_t i = 0; i < 5; ++i) if (!IsCompilerRecordType(PyTuple_GET_ITEM(types, i))) {
    PyErr_SetString(PyExc_TypeError, "plan effects require fixed-layout records"); return nullptr;
  }
  return RemapSymbolicPlanEffectsCore(choice, semantic, choice_offset, semantic_offset, types);
}

PyObject* ReadProtectedCacheRun(PyObject*, PyObject* args) {
  PyObject *resident, *keys, *output;
  Py_ssize_t position;
  if (!PyArg_ParseTuple(args, "OOnO", &resident, &keys, &position, &output)) return nullptr;
  if (Py_TYPE(resident) != &PyODict_Type || !PyTuple_CheckExact(keys) || !PyList_CheckExact(output)) {
    PyErr_SetString(PyExc_TypeError, "resident run requires OrderedDict, tuple and list"); return nullptr;
  }
  if (position < 0 || position > PyTuple_GET_SIZE(keys)) {
    PyErr_SetString(PyExc_ValueError, "resident run position outside keys"); return nullptr;
  }
  // Caller holds its existing LRU lock. This primitive handles protected hits
  // only; it never builds, waits, promotes, evicts or creates another store.
  ColdPyOwner move(PyObject_GetAttrString(resident, "move_to_end"));
  if (!move.value) return nullptr;
  PublicationNames<1> names({"value"});
  if (!names.valid()) return nullptr;
  try {
    for (; position < PyTuple_GET_SIZE(keys); ++position) {
      auto* key = PyTuple_GET_ITEM(keys, position);
      auto* found = PyDict_GetItemWithError(resident, key);
      if (!found) {
        if (PyErr_Occurred()) return nullptr;
        break;
      }
      // Own the record across arbitrary key hash/equality calls in the LRU
      // move, matching the Python lookup's local reference lifetime.
      ColdPyOwner record(Py_NewRef(found));
      ColdPyOwner moved(PyObject_CallOneArg(move.value, key));
      if (!moved.value) return nullptr;
      SymbolicAttribute value(record.value, "value", names[0]);
      if (PyList_Append(output, value.value) < 0) return nullptr;
    }
    return PyLong_FromSsize_t(position);
  } catch (const std::bad_alloc&) { if (!PyErr_Occurred()) PyErr_NoMemory();
  } catch (const std::exception& e) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); }
  return nullptr;
}

PyObject* PrepareMembershipCacheKeys(PyObject*, PyObject* args) {
  PyObject *fingerprint, *memberships, *type;
  int precompute_bucket = 0;
  if (!PyArg_ParseTuple(args, "OOO|p", &fingerprint, &memberships, &type, &precompute_bucket)) return nullptr;
  if (!IsCompilerRecordType(type)) {
    PyErr_SetString(PyExc_TypeError, "membership cache keys require a fixed-layout record"); return nullptr;
  }
  try {
    const auto n = SymbolicTupleSize(memberships);
    PublicationNames<4> names({"tokenizer_fingerprint", precompute_bucket ? "_bucket" : "count",
                               "membership", "token_count"});
    if (!names.valid()) return nullptr;
    ColdPyOwner output(PyTuple_New(n));
    if (!output.value) throw std::bad_alloc();
    for (Py_ssize_t i = 0; i < n; ++i) {
      auto* membership = PyTuple_GET_ITEM(memberships, i);
      SymbolicAttribute count(membership, "token_count", names[3]);
      PublishedObject key(type);
      key.Set(names[0], Py_NewRef(fingerprint));
      if (precompute_bucket) {
        // Same metadata-only bucket as PackedMembershipKey.__init__. The
        // membership equality still compares complete rows on collisions.
        ColdPyOwner parts(PyTuple_Pack(3, fingerprint, count.value, membership));
        if (!parts.value) throw std::bad_alloc();
        const auto bucket = PyObject_Hash(parts.value);
        if (bucket == -1 && PyErr_Occurred()) return nullptr;
        key.Set(names[1], PyLong_FromSsize_t(bucket));
      } else key.Set(names[1], Py_NewRef(count.value));
      key.Set(names[2], Py_NewRef(membership));
      auto* value = key.Take();
      if (!value) throw std::bad_alloc();
      PyTuple_SET_ITEM(output.value, i, value);
    }
    return Py_NewRef(output.value);
  } catch (const std::bad_alloc&) { if (!PyErr_Occurred()) PyErr_NoMemory();
  } catch (const std::exception& e) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); }
  return nullptr;
}

PyObject* PublishSymbolicReplay(PyObject*, PyObject* args) {
  PyObject *rows, *outcomes, *entries, *source, *tool, *registry, *compiler, *phases, *core_type, *transition_type;
  int reuse_coordinates = 0;
  int reuse_outcomes = 0;
  if (!PyArg_ParseTuple(args, "OOOOOOOOOO|pp", &rows, &outcomes, &entries, &source, &tool,
      &registry, &compiler, &phases, &core_type, &transition_type, &reuse_coordinates, &reuse_outcomes)) return nullptr;
  if (!IsCompilerRecordType(core_type) || !IsCompilerRecordType(transition_type)) {
    PyErr_SetString(PyExc_TypeError, "replay publication requires fixed-layout records"); return nullptr;
  }
  try {
    const auto n = SymbolicTupleSize(rows), count = SymbolicTupleSize(outcomes);
    if (!n || SymbolicTupleSize(entries) != count || SymbolicTupleSize(phases) != 3)
      throw std::invalid_argument("invalid replay publication cardinality");
    SymbolicAttribute intern_core(registry, "intern_core"), intern_relation(registry, "_intern_compiled_relation");
    SymbolicAttribute states(compiler, "states"), schema_state(compiler, "schema_state");
    SymbolicAttribute intern(states.value, "intern");
    ColdPyOwner keywords(Py_BuildValue("(sss)", "ordinary_state", "tool_index", "schema_state"));
    ColdPyOwner targets(PyTuple_New(n)), coordinates(PyList_New(0)), result(PyDict_New());
    if (!keywords.value || !targets.value || !coordinates.value || !result.value) throw std::bad_alloc();
    PyTuple_SET_ITEM(targets.value, 0, Py_NewRef(source));
    // Native replay already shares coordinate tuples for identical ready sets.
    // Reuse their interned coordinate only within this owned publication batch;
    // do not rehash the same nested atom/relation tuples for whitespace states.
    std::unordered_map<PyObject*, Py_ssize_t> coordinate_ids;
    for (Py_ssize_t i = 1; i < n; ++i) {
      auto* row = PyTuple_GET_ITEM(rows, i);
      if (SymbolicTupleSize(row) != 3) throw std::invalid_argument("invalid replay state row");
      const auto phase = SymbolicInteger(PyTuple_GET_ITEM(row, 0), 0, 2);
      auto* ordinary = PyTuple_GET_ITEM(row, 1);
      PyObject* target = nullptr;
      if (phase == 1) {
        PublishedObject core(core_type);
        core.Set("phase", Py_NewRef(PyTuple_GET_ITEM(phases, phase)));
        core.Set("ordinary_state", Py_NewRef(ordinary));
        core.Set("function_trie_state", Py_NewRef(Py_None));
        core.Set("tool_index", Py_NewRef(tool));
        core.Set("schema_local_core_id", Py_NewRef(Py_None));
        ColdPyOwner value(core.Take());
        if (!value.value) throw std::bad_alloc();
        target = PyObject_CallOneArg(intern.value, value.value);
      } else {
        auto* coordinate = PyTuple_GET_ITEM(row, 2);
        if (SymbolicTupleSize(coordinate) != 2) throw std::invalid_argument("invalid replay coordinate");
        auto known = reuse_coordinates ? coordinate_ids.find(coordinate) : coordinate_ids.end();
        Py_ssize_t index;
        if (known == coordinate_ids.end()) {
          ColdPyOwner core(PyObject_CallOneArg(intern_core.value, PyTuple_GET_ITEM(coordinate, 0)));
          if (!core.value) return nullptr;
          ColdPyOwner state(PyObject_CallFunctionObjArgs(intern_relation.value, core.value,
                                                        PyTuple_GET_ITEM(coordinate, 1), nullptr));
          if (!state.value) return nullptr;
          index = PyList_GET_SIZE(coordinates.value);
          if (PyList_Append(coordinates.value, state.value) < 0) return nullptr;
          if (reuse_coordinates) coordinate_ids.emplace(coordinate, index);
        } else index = known->second;
        PyObject* values[] = {PyTuple_GET_ITEM(phases, phase), ordinary, tool,
                              PyList_GET_ITEM(coordinates.value, index)};
        // Retain the existing compiler's authoritative schema-state method,
        // including any override; this is not a second registry implementation.
        target = PyObject_Vectorcall(schema_state.value, values, 1, keywords.value);
      }
      if (!target) return nullptr;
      PyTuple_SET_ITEM(targets.value, i, target);
    }
    // Opt-in only for immutable compiler rows. Generic callers retain one
    // publication per token, including custom record setter behavior.
    std::unordered_map<PyObject*, PyObject*> transitions_by_outcome;
    struct TransitionOwners {
      std::unordered_map<PyObject*, PyObject*>& values;
      ~TransitionOwners() { for (const auto& item : values) Py_DECREF(item.second); }
    } transition_owners{transitions_by_outcome};
    for (Py_ssize_t i = 0; i < count; ++i) {
      auto* entry = PyTuple_GET_ITEM(entries, i);
      if (SymbolicTupleSize(entry) != 2) throw std::invalid_argument("invalid replay token entry");
      auto* outcome = PyTuple_GET_ITEM(outcomes, i);
      auto* token = PyTuple_GET_ITEM(entry, 1);
      if (outcome == Py_None) {
        if (PyDict_SetItem(result.value, token, Py_None) < 0) return nullptr;
        continue;
      }
      if (reuse_outcomes) {
        const auto known = transitions_by_outcome.find(outcome);
        if (known != transitions_by_outcome.end()) {
          if (PyDict_SetItem(result.value, token, known->second) < 0) return nullptr;
          continue;
        }
      }
      if (SymbolicTupleSize(outcome) != 3) throw std::invalid_argument("invalid replay outcome row");
      const auto index = SymbolicInteger(PyTuple_GET_ITEM(outcome, 0), 0, n - 1);
      PublishedObject transition(transition_type);
      transition.Set("target", Py_NewRef(PyTuple_GET_ITEM(targets.value, index)));
      transition.Set("choice_effect", Py_NewRef(PyTuple_GET_ITEM(outcome, 1)));
      transition.Set("semantic_alternatives", Py_NewRef(PyTuple_GET_ITEM(outcome, 2)));
      ColdPyOwner value(transition.Take());
      if (!value.value) throw std::bad_alloc();
      if (PyDict_SetItem(result.value, token, value.value) < 0) return nullptr;
      if (reuse_outcomes) {
        transitions_by_outcome.emplace(outcome, value.value);
        Py_INCREF(value.value);
      }
    }
    return Py_NewRef(result.value);
  } catch (const std::bad_alloc&) { if (!PyErr_Occurred()) PyErr_NoMemory();
  } catch (const std::exception& e) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); }
  return nullptr;
}

PyObject* PrepareSymbolicLocalInputs(PyObject*, PyObject* args) {
  PyObject *core, *pcs, *effects, *core_cache, *effect_cache, *prepare_core, *prepare_effect;
  if (!PyArg_ParseTuple(args, "OOOOOOO", &core, &pcs, &effects, &core_cache, &effect_cache,
                       &prepare_core, &prepare_effect)) return nullptr;
  if (!PyDict_CheckExact(core_cache) || !PyDict_CheckExact(effect_cache) ||
      !PyCallable_Check(prepare_core) || !PyCallable_Check(prepare_effect)) {
    PyErr_SetString(PyExc_TypeError, "invalid local input binding context"); return nullptr;
  }
  try {
    const auto n = SymbolicTupleSize(pcs);
    if (SymbolicTupleSize(effects) != n) throw std::invalid_argument("local input columns differ");
    ColdPyOwner inputs(PyTuple_New(n));
    if (!inputs.value) throw std::bad_alloc();
    // Keep source order, including miss callbacks, before preparing the core.
    // Hits borrow only immutable capsules admitted by the same compiler.
    for (Py_ssize_t i = 0; i < n; ++i) {
      auto* pc = PyTuple_GET_ITEM(pcs, i);
      auto* effect = PyTuple_GET_ITEM(effects, i);
      ColdPyOwner key(Py_BuildValue("ON", pc, PyLong_FromVoidPtr(effect)));
      if (!key.value) throw std::bad_alloc();
      auto* known = PyDict_GetItemWithError(effect_cache, key.value);
      if (!known && PyErr_Occurred()) return nullptr;
      if (known && SymbolicTupleSize(known) != 2) throw std::invalid_argument("invalid local effect binding");
      auto* value = known && PyTuple_GET_ITEM(known, 0) == effect ?
          Py_NewRef(PyTuple_GET_ITEM(known, 1)) :
          PyObject_CallFunctionObjArgs(prepare_effect, pc, effect, nullptr);
      if (!value) return nullptr;
      PyTuple_SET_ITEM(inputs.value, i, value);
    }
    ColdPyOwner key(PyLong_FromVoidPtr(core));
    if (!key.value) throw std::bad_alloc();
    auto* known = PyDict_GetItemWithError(core_cache, key.value);
    if (!known && PyErr_Occurred()) return nullptr;
    if (known && SymbolicTupleSize(known) != 2) throw std::invalid_argument("invalid local core binding");
    ColdPyOwner value(known && PyTuple_GET_ITEM(known, 0) == core ?
        Py_NewRef(PyTuple_GET_ITEM(known, 1)) : PyObject_CallOneArg(prepare_core, core));
    if (!value.value) return nullptr;
    return PyTuple_Pack(2, value.value, inputs.value);
  } catch (const std::bad_alloc&) { if (!PyErr_Occurred()) PyErr_NoMemory();
  } catch (const std::exception& e) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what()); }
  return nullptr;
}

PyMethodDef kMethods[] = {
    {"extract_schema_only_selectors", schema_selector::Extract, METH_VARARGS,
     "Validate and lower schema-only selectors without a synthetic protocol gate."},
    {"create_compact_union_workspace", CreateCompactUnionWorkspace, METH_O, "Own compiler-local native union scratch."},
    {"build_compact_membership_union", BuildCompactMembershipUnion, METH_VARARGS, "Build disjoint membership union directly in compact native storage."},
    {"prepare_symbolic_local_inputs", PrepareSymbolicLocalInputs, METH_VARARGS, "Bind admitted local effect/core capsules in source order, calling Python only for missing inputs."},
    {"compile_symbolic_local_program", CompileSymbolicLocal, METH_VARARGS, "Shared local compiler with direct final program publication into the existing compiler registry."},
    {"publish_symbolic_replay", PublishSymbolicReplay, METH_VARARGS, "Publish replay results around existing registry methods without per-token Python loops."},
    {"read_protected_cache_run", ReadProtectedCacheRun, METH_VARARGS, "Consume protected LRU hits under the caller's lock; stop before shared miss admission."},
    {"prepare_membership_cache_keys", PrepareMembershipCacheKeys, METH_VARARGS, "Publish row cache keys from existing exact membership identities without rereading token rows."},
    {"apply_known_selector_plans", ApplyKnownSelectorPlans, METH_VARARGS, "Apply known selectors in original order and publish final immutable transitions without per-selector Python dispatch."},
    {"partition_membership_keys", PartitionMembershipKeys, METH_VARARGS, "Publish one exact identity per compiler-owned membership row."},
    {"retain_packed_identity_rows", RetainPackedIdentityRows, METH_VARARGS, "Retain packed numeric identity instead of construction CSR owners."},
    {"membership_rows_equal", MembershipRowsEqual, METH_VARARGS, "Compare immutable native uint32 row views without NumPy view/reduction allocation."},
    {"build_canonical_classifier_columns", BuildCanonicalClassifierColumns, METH_VARARGS, "Publish classifier columns directly from compiler-owned memberships."},
    {"materialize_compact_token_set", MaterializeCompactTokenSet, METH_VARARGS, "Expand compact schema token sets directly into a native column."},
    {"prepare_reduction_memberships", PrepareReductionMemberships, METH_VARARGS, "Collect unique cold membership rows and retain numeric partition references."},
    {"prepare_packed_reduction_recipe", PreparePackedReductionRecipe, METH_VARARGS, "Build label, marginal and membership recipes in one native transaction."},
    {"publish_packed_reduction_label_maps", PublishPackedReductionLabelMaps, METH_VARARGS, "Publish both label maps from packed native codes in one pass."},
    {"assemble_selector_context", AssembleSelectorContext, METH_VARARGS, "Assemble selector namespaces and source slots through shared resolution callbacks."},
    {"finalize_reduction_recipe", FinalizeReductionRecipe, METH_VARARGS, "Remap and publish final reducer and label columns in one pass."},
    {"validate_reduction_label_maps", ValidateReductionLabelMaps, METH_VARARGS, "Validate exact label dictionaries without rebuilding their contents."},
    {"prepare_active_label_geometry", PrepareActiveLabelGeometry, METH_VARARGS, "Build label geometry directly from packed core/edge/label CSR."},
    {"prepare_schema_semantic_columns", PrepareSchemaSemanticColumns, METH_VARARGS, "Build schema-universal semantic recipes directly from packed entry CSR."},
    {"prepare_reduction_controls", PrepareReductionControls, METH_O, "Pack nonprojected reduction controls from immutable recipes in one native transaction."},
    {"publish_certified_projection_groups", PublishCertifiedProjectionGroups, METH_VARARGS, "Publish all certified CSR rows as shared projection memberships."},
    {"publish_compiler_projection", PublishCompilerProjection, METH_VARARGS, "Publish final compiler-owned CSR partition and projection without Python regrouping."},
    {"publish_reduction_geometry", PublishReductionGeometry, METH_VARARGS, "Publish final cold partition geometry from canonical row remapping."},
    {"create_symbolic_pairs", CreateSymbolicPairs, METH_VARARGS, "Admit immutable source coordinates bound to one authoritative stack owner."},
    {"pack_symbolic_ordinary_dfa", PackSymbolicOrdinaryDfa, METH_VARARGS, "Prepare cold replay DFA columns without Python dense-table filling."},
    {"assemble_symbolic_entry_objects", AssembleSymbolicEntries, METH_VARARGS, "Shared entry transaction with direct continuation-record publication."},
    {"symbolic_local_program_key", SymbolicLocalProgramKey, METH_VARARGS, "Pack a construction-only local program identity key without per-atom Python tuples."},
    {"remap_symbolic_plan_effects", RemapSymbolicPlanEffects, METH_VARARGS, "Remap executable and semantic effects into the final schema selector plan."},
    {"build_residual_order", BuildResidualOrder, METH_VARARGS, "Borrow immutable pieces and build residual lexical order/LCP in one native transaction."},
    {"pack_rerootable_graph", PackRerootableGraph, METH_VARARGS, "Pack final schema row records directly into readonly CSR columns."},
    {"expand_cold_frontier", ExpandColdFrontier, METH_VARARGS, "Collect cold state frontiers around authoritative parser callbacks."},
    {"assemble_cold_base", AssembleColdBase, METH_VARARGS, "Publish cold graph CSR without Python state/edge records."},
    {"publish_resolved_transitions", PublishResolvedTransitions, METH_VARARGS, "Publish selector and replay outcomes without intermediate per-token Python rows."},
    {"create_transition_label_owner", CreateTransitionLabelOwner, METH_O, "Own immutable labels only within one compiler construction workspace."},
    {"unique_frontier_targets", UniqueFrontierTargets, METH_VARARGS, "Deduplicate final transition targets/effects before Python state interning."},
    {"lower_symbolic_entry_records", LowerSymbolicEntryRecords, METH_VARARGS, "Lower final transitions to a compiler-owned typed input without Python repacking or NumPy gathers."},
    {"create_symbolic_relocation", CreateSymbolicRelocation, METH_O, "Retain one cold component's local-to-raw PC map without materializing effect objects."},
    {"publish_effect_descriptors", PublishEffectDescriptors, METH_VARARGS, "Publish final descriptor rows directly from native semantic selector IDs."},
    {"collect_effect_namespaces", CollectEffectNamespaces, METH_VARARGS, "Collect immutable effect namespaces once per shared effect, not descriptor cell."},
    {"extract_schema_selectors", ExtractSchemaSelectors, METH_VARARGS, "Lower one core's selector namespace to ordered effect references without intermediate dictionaries."},
    {"estimate_resident_graph", EstimateResidentGraph, METH_VARARGS, "Account an immutable retained graph with identity de-duplication in native code."},
    {"compile_local_effect_objects", CompileSpans, METH_VARARGS, "Publish final compiler-proven effects without raw tuple round trips."},
    {"create_schema_persistent_id", CreateSchemaPersistentId, METH_VARARGS, "Bind the existing schema-only pickle ownership policy in C."},
    {"create_symbolic_stack_owner", CreateSymbolicStackOwner, METH_VARARGS, "Admit one authoritative return-stack registry for a native compiler."},
    {"symbolic_stack_count", SymbolicStackCount, METH_O, "Read the committed return-stack cardinality."},
    {"symbolic_stack_node", SymbolicStackNode, METH_VARARGS, "Read one committed return-stack node."},
    {"symbolic_stack_push", SymbolicStackPush, METH_VARARGS, "Intern a return stack in its authoritative owner."},
    {"symbolic_stack_key", SymbolicStackKey, METH_VARARGS, "Read the exact committed return continuation."},
    {"create_symbolic_schema", CreateSymbolicEngine, METH_VARARGS, "Share the immutable RTN with an exact symbolic closure engine."},
    {"relocatable_component", RelocatableComponent, METH_VARARGS, "Traverse and canonically encode one bounded RTN component without Python callbacks."},
    {"close_symbolic_schema_coordinate", CloseSymbolicSchema, METH_VARARGS, "Publish the canonical coordinate from the shared closure transaction."},
    {"compile_symbolic_local_coordinate", CompileSymbolicLocal, METH_VARARGS, "Publish final local transition coordinates without intermediate byte serialization."},
    {"create_symbolic_record_input", CreateSymbolicRecordInput, METH_VARARGS, "Read immutable compiler records directly into an owned symbolic input."},
    {"create_symbolic_replay_plan", CreateSchemaReplayPieces, METH_VARARGS, "Bind immutable token-prefix rows once for repeated native replay."},
    {"replay_symbolic_schema", ReplaySymbolicSchema, METH_VARARGS, "Replay a residual membership through schema and ordinary control without Python byte callbacks."},
    {"create_symbolic_stack_program", CreateSymbolicStackProgram, METH_O, "Prepare owned fixed stack-push instructions from a canonical local program."},
    {"apply_symbolic_stack_program", ApplySymbolicStackProgram, METH_VARARGS, "Apply fixed stack-push instructions using the shared native return-stack registry."},
    {"apply_symbolic_local_transition", ApplySymbolicLocalTransition, METH_VARARGS, "Apply and publish one continuation-specialized local transition."},
    {"apply_symbolic_local_continuation", ApplySymbolicLocalContinuation, METH_VARARGS, "Apply a local program directly to a native continuation ID without transient schema transitions."},
    {"prepare_partition_identity_rows", PreparePartitionIdentityRows, METH_VARARGS, "Encode and order partition outcome metadata without rescanning memberships."},
    {"cold_structural_bucket", ColdStructuralBucket, METH_VARARGS, "Build the existing structural metadata hint without Python tuple recursion."},
    {"interpret_local_signatures", InterpretLocalSignatures, METH_VARARGS, "Interpret immutable local signatures without retaining source membership arrays."},
    {"publish_interpreted_signatures", PublishInterpretedSignatures, METH_VARARGS, "Publish current-source effect wrappers from numeric interpretation metadata."},
    {"publish_token_transitions", PublishTokenTransitions, METH_VARARGS, "Publish a complete state's labels and normalized semantic occurrences in one boundary call."},
    {"remap_packed_effect_spans", RemapPackedEffectSpans, METH_VARARGS, "Remap suffix entries and retain packed effect spans."},
    {"build_sparse_effect_row", BuildSparseEffectRow, METH_VARARGS,
     "Count packed spans, select the exact default and emit sparse token columns."},
    {"compile_finite_transformations", CompileFiniteTransformations, METH_VARARGS,
     "Exact GIL-free all-state token transformations over immutable packed inputs."},
    {"create_local_effect_compiler", CreateCompiler, METH_VARARGS,
     "Create one persistent native compiler from packed local RTN tables."},
    {"local_effect_compiler_resident_bytes", ResidentBytes, METH_VARARGS,
     "Return the compiler-owned resident-byte estimate."},
    {"compiler_capsule_owned_bytes", CompilerCapsuleBytes, METH_O,
     "Return the existing native compiler allocation estimate, or None for other owners."},
    {"local_effect_compiler_shard_count", ShardCount, METH_VARARGS,
     "Return the compiler transition-workspace shard count."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef kModule = {
    PyModuleDef_HEAD_INIT,
    "_local_effect",
    "Exact typed native local RTN/token-effect compiler.",
    -1,
    kMethods,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

}  // namespace

PyMODINIT_FUNC PyInit__local_effect() {
  kNativeSelectorPlanType.tp_name = "dconstrain._core.native._local_effect.SchemaResolutionPlan";
  kNativeSelectorPlanType.tp_basicsize = sizeof(NativeSelectorPlan);
  kNativeSelectorPlanType.tp_flags = Py_TPFLAGS_DEFAULT;
  kNativeSelectorPlanType.tp_dealloc = DeleteNativeSelectorPlan;
  kNativeSelectorPlanType.tp_getset = kSelectorFields;
  kNativeSelectorPlanType.tp_methods = kSelectorMethods;
  kNativeSelectorPlanType.tp_new = NewNativeSelectorPlan;
  if (PyType_Ready(&kNativeSelectorPlanType) < 0) return nullptr;
  kNativeCompactUnionType.tp_name = "dconstrain._core.native._local_effect.CompactMembershipUnion";
  kNativeCompactUnionType.tp_basicsize = sizeof(NativeCompactUnion);
  kNativeCompactUnionType.tp_flags = Py_TPFLAGS_DEFAULT;
  kNativeCompactUnionType.tp_dealloc = DeleteNativeCompactUnion;
  kNativeCompactUnionType.tp_getset = kCompactUnionFields;
  if (PyType_Ready(&kNativeCompactUnionType) < 0) return nullptr;
  auto* module = PyModule_Create(&kModule);
  if (module && PyModule_AddObjectRef(module, "SchemaResolutionPlan",
                                     reinterpret_cast<PyObject*>(&kNativeSelectorPlanType)) < 0) {
    Py_DECREF(module); return nullptr;
  }
  if (module && PyModule_AddIntConstant(module, "SELECTOR_PLAN_CONTEXT_VERSION", 1) < 0) {
    Py_DECREF(module); return nullptr;
  }
  if (module && PyModule_AddIntConstant(module, "SELECTOR_DIRECT_MISS_VERSION", 1) < 0) {
    Py_DECREF(module); return nullptr;
  }
  if (module && PyModule_AddIntConstant(module, "MEMBERSHIP_KEY_BUCKET_VERSION", 1) < 0) {
    Py_DECREF(module); return nullptr;
  }
  if (module && PyModule_AddIntConstant(module, "COMPILER_RECORD_ABI_VERSION", 1) < 0) {
    Py_DECREF(module); return nullptr;
  }
  if (module && PyModule_AddIntConstant(module, "SYMBOLIC_STACK_OWNER_VERSION", 1) < 0) {
    Py_DECREF(module); return nullptr;
  }
  if (module && PyModule_AddIntConstant(module, "REPLAY_OUTCOME_REUSE_VERSION", 1) < 0) {
    Py_DECREF(module); return nullptr;
  }
  return module;
}
