#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <structmember.h>

#include <algorithm>
#include <array>
#include <chrono>
#ifdef FA_DECODE_PROFILE_SCHEMA_SNAPSHOT
#include <cstdio>
#endif
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <map>
#include <new>
#include <numeric>
#include <unordered_map>
#include <utility>
#include <vector>

#include "planner_core.hpp"
#include "planner_dma.hpp"
#include "planner_dma_bridge.h"
#include "planner_host_snapshot.h"
#include "planner_service.hpp"
#include "schema_snapshot_columns.hpp"

namespace {

struct ContiguousBuffer {
  Py_buffer view{};
  bool acquired = false;

  ~ContiguousBuffer() {
    if (acquired) PyBuffer_Release(&view);
  }

  bool Load(PyObject* object, const char* name, std::size_t item_size) {
    if (PyObject_GetBuffer(object, &view, PyBUF_CONTIG_RO) != 0) return false;
    acquired = true;
    if (view.len < 0 || static_cast<std::size_t>(view.len) % item_size != 0) {
      PyErr_Format(PyExc_ValueError, "%s has an invalid byte length", name);
      return false;
    }
    return true;
  }

  template <typename T>
  const T* data() const {
    return static_cast<const T*>(view.buf);
  }

  template <typename T>
  std::size_t size() const {
    return static_cast<std::size_t>(view.len) / sizeof(T);
  }
};

struct WritableContiguousBuffer {
  Py_buffer view{};
  bool acquired = false;

  ~WritableContiguousBuffer() {
    if (acquired) PyBuffer_Release(&view);
  }

  bool Load(PyObject* object, const char* name) {
    if (PyObject_GetBuffer(object, &view, PyBUF_CONTIG | PyBUF_WRITABLE) != 0)
      return false;
    acquired = true;
    if (view.len < 0) {
      PyErr_Format(PyExc_ValueError, "%s has an invalid byte length", name);
      return false;
    }
    return true;
  }

  template <typename T>
  T* data() const {
    return static_cast<T*>(view.buf);
  }

  template <typename T>
  std::size_t size() const {
    return static_cast<std::size_t>(view.len) / sizeof(T);
  }
};


struct ClassifierSchemaSnapshot {
  std::vector<std::uint32_t> ordinary_token_ids;
  std::vector<std::uint32_t> partition_defaults;
  std::vector<std::uint32_t> partition_override_offsets;
  std::vector<std::uint32_t> override_outcomes;
  std::vector<std::uint32_t> membership_offsets;
  std::vector<std::uint32_t> membership_row_ids;
  std::size_t max_labels_per_partition = 0;

  fa_decode::planner::ClassifierSchemaSnapshotView View() const {
    return {
        {ordinary_token_ids.data(), ordinary_token_ids.size()},
        {partition_defaults.data(), partition_defaults.size()},
        {partition_override_offsets.data(), partition_override_offsets.size()},
        {override_outcomes.data(), override_outcomes.size()},
        {membership_offsets.data(), membership_offsets.size()},
        {},
        {}, {}, {}, {}, {}, {}, {}, {},
        max_labels_per_partition,
        {membership_row_ids.data(), membership_row_ids.size()},
    };
  }


};



constexpr const char* kRerootableSchemaSnapshotCapsuleName =
    "dconstrain._core.rerootable_schema_snapshot.v1";
constexpr const char* kPersistentPlannerServiceCapsuleName =
    "dconstrain._core.persistent_planner_service.v1";
constexpr const char* kPersistentPlannerDmaServiceCapsuleName =
    "dconstrain._core.persistent_planner_dma_service.v1";

struct RerootableSchemaSnapshotCapsule {
  std::shared_ptr<fa_decode::planner_service::RerootableSchemaSnapshot> value;
  std::size_t discarded_column_capacity_bytes = 0;
};

struct PersistentPlannerServiceCapsule {
  std::shared_ptr<fa_decode::planner_service::PersistentPlannerService> value;
};

struct PersistentPlannerDmaServiceCapsule {
  std::shared_ptr<fa_decode::planner_dma::PersistentPlannerDmaService> value;
};

struct PlannerDmaBooleanBridge {
  FaDecodePlannerDmaBridgeV1 abi{};
  std::shared_ptr<fa_decode::planner_dma::PersistentPlannerDmaService> service;
  fa_decode::planner_service::TicketKey key;
};

int WaitPlannerDmaBooleanBridge(void* context, std::uintptr_t stream,
                                FaDecodePlannerDeviceViewV1* view,
                                FaDecodePlannerBindApplicationsV1 bind) {
  if (context == nullptr || view == nullptr)
    return static_cast<int>(fa_decode::planner_dma::DmaStatus::kError);
  auto* bridge = static_cast<PlannerDmaBooleanBridge*>(context);
  fa_decode::planner_dma::NativeDeviceExecutorDescriptor descriptor;
  const auto status =
      bridge->service->WaitOnModelStream(bridge->key, stream, &descriptor);
  if (status != fa_decode::planner_dma::DmaStatus::kConsumed)
    return static_cast<int>(status);
  const auto& layout = descriptor.layout;
  *view = {
      reinterpret_cast<std::uint64_t>(descriptor.device_data),
      reinterpret_cast<std::uint64_t>(descriptor.pinned_viability),
      layout.logical_bytes,
      layout.input_bytes,
      layout.packed_rows_offset,
      layout.token_ids_offset,
      layout.token_class_ids_offset,
      layout.application_sources_offset,
      layout.application_targets_offset,
      layout.application_groups_offset,
      layout.terminal_offset,
      layout.viability_target_offset,
      layout.viability_source_offset,
      layout.group_support_offset,
      layout.packed_row_byte_count,
      layout.packed_class_count,
      layout.token_id_count,
      layout.application_count,
      layout.cell_count,
      layout.group_support_count,
      layout.group_count,
      layout.horizon,
      layout.start_cell,
      layout.sampling_group_offsets,
      layout.sampling_group_labels_offset,
      layout.sampling_global_labels_offset,
      layout.sampling_group_origins_offset,
      layout.sampling_public_group_count,
      layout.sampling_edge_label_count,
      layout.sampling_label_count,
      layout.group_predicate_ids_offset,
      layout.predicate_count,
      layout.sampling_index_bytes,
      layout.application_ranges_offset,
      layout.application_range_count,
      layout.semantic,
  };
  if (!layout.application_range_count) return static_cast<int>(status);
  const auto bound = bridge->service->BindApplications(bridge->key, stream, *view, bind);
  if (bound != fa_decode::planner_dma::DmaStatus::kConsumed)
    bridge->service->AbortConsumption(bridge->key, stream);
  return static_cast<int>(bound);
}

int SamplingSchemaPlannerDmaBridge(void* context, FaDecodePlannerSamplingSchemaV1* view) {
  if (context == nullptr || view == nullptr)
    return static_cast<int>(fa_decode::planner_dma::DmaStatus::kError);
  *view = {};
  auto* bridge = static_cast<PlannerDmaBooleanBridge*>(context);
  fa_decode::planner::OrderedSamplingLabels labels;
  const auto status = bridge->service->SamplingSchema(bridge->key, &labels);
  if (status != fa_decode::planner_dma::DmaStatus::kConsumed) return static_cast<int>(status);
  view->identity = reinterpret_cast<std::uint64_t>(labels.member_offsets.data);
  view->exclusion_identity = labels.exclusion_identity;
  const void* addresses[] = {labels.ordinary_tokens.data, labels.member_tokens.data,
      labels.exclusion_positions.data, labels.special_tokens.data, labels.member_offsets.data,
      labels.label_membership_ids.data, labels.exclusion_offsets.data, labels.label_exclusion_ids.data};
  const std::size_t counts[] = {labels.ordinary_tokens.size, labels.member_tokens.size,
      labels.exclusion_positions.size, labels.special_tokens.size, labels.member_offsets.size,
      labels.label_membership_ids.size, labels.exclusion_offsets.size, labels.label_exclusion_ids.size};
  for (std::size_t i = 0; i < 8; ++i) {
    view->addresses[i] = reinterpret_cast<std::uint64_t>(addresses[i]);
    view->counts[i] = counts[i];
  }
  return static_cast<int>(status);
}

int WeightedMetadataPlannerDmaBridge(void* context, FaDecodePlannerWeightedMetadataV1* metadata) {
  if (context == nullptr || metadata == nullptr)
    return static_cast<int>(fa_decode::planner_dma::DmaStatus::kError);
  auto* bridge = static_cast<PlannerDmaBooleanBridge*>(context);
  return static_cast<int>(bridge->service->WeightedMetadata(bridge->key, metadata));
}

int RecordPlannerDmaBooleanBridge(void* context, std::uintptr_t stream) {
  if (context == nullptr)
    return static_cast<int>(fa_decode::planner_dma::DmaStatus::kError);
  auto* bridge = static_cast<PlannerDmaBooleanBridge*>(context);
  return static_cast<int>(
      bridge->service->RecordConsumptionComplete(bridge->key, stream));
}

int AbortPlannerDmaBooleanBridge(void* context, std::uintptr_t stream) {
  if (context == nullptr)
    return static_cast<int>(fa_decode::planner_dma::DmaStatus::kError);
  auto* bridge = static_cast<PlannerDmaBooleanBridge*>(context);
  return static_cast<int>(
      bridge->service->AbortConsumption(bridge->key, stream));
}

void DestroyPlannerDmaBooleanBridge(PyObject* capsule) {
  void* pointer =
      PyCapsule_GetPointer(capsule, FA_DECODE_PLANNER_DMA_BRIDGE_CAPSULE);
  if (pointer == nullptr) {
    PyErr_Clear();
    return;
  }
  auto* abi = static_cast<FaDecodePlannerDmaBridgeV1*>(pointer);
  auto* bridge = static_cast<PlannerDmaBooleanBridge*>(abi->context);
  bridge->service->Cancel(bridge->key);
  delete bridge;
}

void DestroyRerootableSchemaSnapshot(PyObject* capsule) {
  void* pointer =
      PyCapsule_GetPointer(capsule, kRerootableSchemaSnapshotCapsuleName);
  if (pointer != nullptr)
    delete static_cast<RerootableSchemaSnapshotCapsule*>(pointer);
}

void DestroyPersistentPlannerService(PyObject* capsule) {
  void* pointer =
      PyCapsule_GetPointer(capsule, kPersistentPlannerServiceCapsuleName);
  if (pointer != nullptr)
    delete static_cast<PersistentPlannerServiceCapsule*>(pointer);
}

void DestroyPersistentPlannerDmaService(PyObject* capsule) {
  void* pointer =
      PyCapsule_GetPointer(capsule, kPersistentPlannerDmaServiceCapsuleName);
  if (pointer != nullptr)
    delete static_cast<PersistentPlannerDmaServiceCapsule*>(pointer);
}

RerootableSchemaSnapshotCapsule* GetRerootableSchemaSnapshot(
    PyObject* object) {
  return static_cast<RerootableSchemaSnapshotCapsule*>(PyCapsule_GetPointer(
      object, kRerootableSchemaSnapshotCapsuleName));
}

PersistentPlannerServiceCapsule* GetPersistentPlannerService(
    PyObject* object) {
  return static_cast<PersistentPlannerServiceCapsule*>(PyCapsule_GetPointer(
      object, kPersistentPlannerServiceCapsuleName));
}

PersistentPlannerDmaServiceCapsule* GetPersistentPlannerDmaService(
    PyObject* object) {
  return static_cast<PersistentPlannerDmaServiceCapsule*>(
      PyCapsule_GetPointer(object, kPersistentPlannerDmaServiceCapsuleName));
}




template <typename Function>
bool RunWithoutGil(Function&& function, const char* fallback_error) {
  std::exception_ptr error;
  PyThreadState* thread_state = PyEval_SaveThread();
  try {
    function();
  } catch (...) {
    error = std::current_exception();
  }
  PyEval_RestoreThread(thread_state);
  if (error == nullptr) {
    return true;
  }
  try {
    std::rethrow_exception(error);
  } catch (const std::bad_alloc&) {
    PyErr_NoMemory();
  } catch (const std::exception& caught) {
    PyErr_SetString(PyExc_RuntimeError, caught.what());
  } catch (...) {
    PyErr_SetString(PyExc_RuntimeError, fallback_error);
  }
  return false;
}

std::uint64_t HashRow(const std::uint32_t* row, Py_ssize_t columns) {
  std::uint64_t hash = 1469598103934665603ULL;
  for (Py_ssize_t column = 0; column < columns; ++column) {
    std::uint32_t value = row[column];
    for (int shift = 0; shift < 32; shift += 8) {
      hash ^= static_cast<std::uint8_t>(value >> shift);
      hash *= 1099511628211ULL;
    }
  }
  return hash;
}

struct CanonicalRows {
  std::vector<std::uint32_t> first_rows;
  std::vector<std::uint32_t> group_by_row;
};

std::uint64_t SparsePairMix(std::uint32_t column, std::uint32_t signature) {
  std::uint64_t pair = (std::uint64_t(column) << 32) | signature;
  pair ^= pair >> 30;
  pair *= 0xbf58476d1ce4e5b9ULL;
  pair ^= pair >> 27;
  pair *= 0x94d049bb133111ebULL;
  pair ^= pair >> 31;
  return pair;
}

std::uint64_t AppendMixedSparseHash(std::uint64_t hash, std::uint64_t pair) {
  hash ^= pair;
  hash = (hash << 27) | (hash >> 37);
  return hash * 5 + 0x52dce729;
}

std::uint64_t AppendSparseHash(std::uint64_t hash, std::uint32_t column,
                              std::uint32_t signature) {
  return AppendMixedSparseHash(hash, SparsePairMix(column, signature));
}

std::uint64_t HashSparseRow(const std::uint32_t* columns,
                            const std::uint32_t* signatures,
                            std::size_t count) {
  std::uint64_t hash = 1469598103934665603ULL;
  for (std::size_t index = 0; index < count; ++index) {
    // Bucket selection only: exact sparse-row equality still resolves every
    // collision and lexical comparison still determines canonical group IDs.
    // Mix one pair instead of eight serial byte-at-a-time FNV multiplies.
    hash = AppendSparseHash(hash, columns[index], signatures[index]);
  }
  return hash;
}

bool SparseRowsEqual(const std::vector<std::size_t>& offsets,
                     const std::vector<std::uint32_t>& columns,
                     const std::vector<std::uint32_t>& signatures,
                     std::uint32_t left, std::uint32_t right) {
  const std::size_t left_start = offsets[left];
  const std::size_t left_stop = offsets[left + 1];
  const std::size_t right_start = offsets[right];
  const std::size_t right_stop = offsets[right + 1];
  const std::size_t left_count = left_stop - left_start;
  if (left_count != right_stop - right_start) {
    return false;
  }
  const std::size_t bytes = left_count * sizeof(std::uint32_t);
  return std::memcmp(columns.data() + left_start,
                     columns.data() + right_start, bytes) == 0 &&
         std::memcmp(signatures.data() + left_start,
                     signatures.data() + right_start, bytes) == 0;
}

std::uint32_t SparseRowValue(
    const std::uint32_t* defaults, const std::vector<std::size_t>& offsets,
    const std::vector<std::uint32_t>& columns,
    const std::vector<std::uint32_t>& signatures, std::uint32_t row,
    std::uint32_t column, std::size_t* cursor) {
  const std::size_t stop = offsets[row + 1];
  if (*cursor < stop && columns[*cursor] == column) {
    return signatures[(*cursor)++];
  }
  return defaults[column];
}

CanonicalRows CanonicalizeSparseRows(
    const std::uint32_t* defaults, const std::vector<std::size_t>& offsets,
    const std::vector<std::uint32_t>& columns,
    const std::vector<std::uint32_t>& signatures, std::size_t rows,
    std::uint32_t column_count, const std::uint64_t* row_hashes = nullptr) {
  std::vector<std::uint32_t> first_rows;
  std::vector<std::uint32_t> group_by_row(rows);
  std::unordered_map<std::uint64_t, std::uint32_t> hash_buckets;
  std::vector<std::uint32_t> next_collision;
  // Most vocabulary rows repeat a small number of signatures. Grow by actual
  // distinct hashes instead of reserving a bucket per token up front.
  hash_buckets.reserve(std::min<std::size_t>(rows, 256));

  std::uint64_t previous_hash = 0;
  for (std::uint32_t row = 0; row < rows; ++row) {
    const std::size_t start = offsets[row];
    const std::size_t count = offsets[row + 1] - start;
    const std::uint64_t hash = row_hashes ? row_hashes[row] : HashSparseRow(
        columns.data() + start, signatures.data() + start, count);
    // Vocabulary-order spans often repeat the immediately preceding row.
    // Equality is still exact; skip only the redundant bucket lookup, never
    // infer equality from the mixed value. First-row/lexical IDs are unchanged.
    if (row && hash == previous_hash &&
        SparseRowsEqual(offsets, columns, signatures, row, row - 1)) {
      group_by_row[row] = group_by_row[row - 1];
      continue;
    }
    previous_hash = hash;
    const auto inserted = hash_buckets.try_emplace(
        hash, std::numeric_limits<std::uint32_t>::max());
    auto& head = inserted.first->second;
    std::uint32_t group = std::numeric_limits<std::uint32_t>::max();
    for (std::uint32_t candidate = head;
         candidate != std::numeric_limits<std::uint32_t>::max();
         candidate = next_collision[candidate]) {
      if (SparseRowsEqual(offsets, columns, signatures, row,
                          first_rows[candidate])) {
        group = candidate;
        break;
      }
    }
    if (group == std::numeric_limits<std::uint32_t>::max()) {
      group = static_cast<std::uint32_t>(first_rows.size());
      first_rows.push_back(row);
      next_collision.push_back(head);
      head = group;
    }
    group_by_row[row] = group;
  }

  std::vector<std::uint32_t> lexical_groups(first_rows.size());
  std::iota(lexical_groups.begin(), lexical_groups.end(), 0);
  std::sort(
      lexical_groups.begin(), lexical_groups.end(),
      [defaults, &offsets, &columns, &signatures, &first_rows,
       column_count](std::uint32_t left_group, std::uint32_t right_group) {
        const std::uint32_t left = first_rows[left_group];
        const std::uint32_t right = first_rows[right_group];
        std::size_t left_cursor = offsets[left];
        std::size_t right_cursor = offsets[right];
        // Equal default-only spans cannot determine lexical order. Merge the
        // two sparse change streams rather than visiting every schema column
        // on every comparison. Exact value comparison still determines IDs.
        const auto left_stop = offsets[left + 1];
        const auto right_stop = offsets[right + 1];
        while (left_cursor < left_stop || right_cursor < right_stop) {
          const auto left_column = left_cursor < left_stop ? columns[left_cursor] : column_count;
          const auto right_column = right_cursor < right_stop ? columns[right_cursor] : column_count;
          const auto column = std::min(left_column, right_column);
          const std::uint32_t left_value = SparseRowValue(
              defaults, offsets, columns, signatures, left, column,
              &left_cursor);
          const std::uint32_t right_value = SparseRowValue(
              defaults, offsets, columns, signatures, right, column,
              &right_cursor);
          if (left_value != right_value) {
            return left_value < right_value;
          }
        }
        return false;
      });
  std::vector<std::uint32_t> lexical_id(first_rows.size());
  std::vector<std::uint32_t> lexical_first_rows(first_rows.size());
  for (std::uint32_t index = 0; index < lexical_groups.size(); ++index) {
    const std::uint32_t original = lexical_groups[index];
    lexical_id[original] = index;
    lexical_first_rows[index] = first_rows[original];
  }
  for (std::uint32_t& group : group_by_row) {
    group = lexical_id[group];
  }
  return {std::move(lexical_first_rows), std::move(group_by_row)};
}

CanonicalRows CanonicalizeRows(const std::uint32_t* values, Py_ssize_t rows,
                               Py_ssize_t columns,
                               std::size_t scalar_domain = 0) {
  if (columns == 1) {
    // The scalar itself is the exact identity. No row digest, collision chain
    // or per-token vector comparison is needed. Assign final lexical IDs only
    // after observing all values, preserving the matrix API's numbering.
    CanonicalRows result;
    result.group_by_row.resize(static_cast<std::size_t>(rows));
    if (scalar_domain && scalar_domain <= 65536) {
      // Projected signatures already belong to a bounded numeric alphabet.
      // Index it directly rather than hashing each vocabulary occurrence.
      // Ascending alphabet order is exactly the original lexical numbering.
      std::vector<std::uint32_t> first_or_group(scalar_domain, UINT32_MAX);
      for (Py_ssize_t row = 0; row < rows; ++row) {
        const auto value = values[row];
        if (value >= scalar_domain)
          throw std::invalid_argument("unknown signature in projection");
        if (first_or_group[value] == UINT32_MAX)
          first_or_group[value] = static_cast<std::uint32_t>(row);
      }
      for (auto& first : first_or_group) {
        if (first == UINT32_MAX) continue;
        result.first_rows.push_back(first);
        first = static_cast<std::uint32_t>(result.first_rows.size() - 1);
      }
      for (Py_ssize_t row = 0; row < rows; ++row)
        result.group_by_row[row] = first_or_group[values[row]];
      return result;
    }
    std::unordered_map<std::uint32_t, std::uint32_t> first_by_value;
    first_by_value.reserve(std::min<Py_ssize_t>(rows, 256));
    for (Py_ssize_t row = 0; row < rows; ++row) {
      if (row && values[row] == values[row - 1]) continue;
      if (first_by_value.emplace(values[row], static_cast<std::uint32_t>(row)).second)
        result.first_rows.push_back(static_cast<std::uint32_t>(row));
    }
    std::sort(result.first_rows.begin(), result.first_rows.end(),
        [values](auto a, auto b) { return values[a] < values[b]; });
    for (std::uint32_t group = 0; group < result.first_rows.size(); ++group)
      first_by_value.at(values[result.first_rows[group]]) = group;
    for (Py_ssize_t row = 0; row < rows; ++row)
      result.group_by_row[row] = row && values[row] == values[row - 1]
          ? result.group_by_row[row - 1] : first_by_value.at(values[row]);
    return result;
  }
  std::vector<std::uint32_t> first_rows;
  std::vector<std::uint32_t> group_by_row(static_cast<std::size_t>(rows));
  std::unordered_map<std::uint64_t, std::uint32_t> hash_buckets;
  std::vector<std::uint32_t> next_collision;
  hash_buckets.reserve(std::min<std::size_t>(rows, 256));

  const std::size_t row_bytes = static_cast<std::size_t>(columns) * 4;
  for (Py_ssize_t row_index = 0; row_index < rows; ++row_index) {
    const auto* row = values + row_index * columns;
    const std::uint64_t hash = HashRow(row, columns);
    const auto inserted = hash_buckets.try_emplace(
        hash, std::numeric_limits<std::uint32_t>::max());
    auto& head = inserted.first->second;
    std::uint32_t group = std::numeric_limits<std::uint32_t>::max();
    for (std::uint32_t candidate = head;
         candidate != std::numeric_limits<std::uint32_t>::max();
         candidate = next_collision[candidate]) {
      const auto* first = values + first_rows[candidate] * columns;
      if (std::memcmp(row, first, row_bytes) == 0) {
        group = candidate;
        break;
      }
    }
    if (group == std::numeric_limits<std::uint32_t>::max()) {
      group = static_cast<std::uint32_t>(first_rows.size());
      first_rows.push_back(static_cast<std::uint32_t>(row_index));
      next_collision.push_back(head);
      head = group;
    }
    group_by_row[static_cast<std::size_t>(row_index)] = group;
  }

  std::vector<std::uint32_t> lexical_groups(first_rows.size());
  std::iota(lexical_groups.begin(), lexical_groups.end(), 0);
  std::sort(
      lexical_groups.begin(), lexical_groups.end(),
      [values, columns, &first_rows](std::uint32_t left_group,
                                     std::uint32_t right_group) {
        const auto* left = values + first_rows[left_group] * columns;
        const auto* right = values + first_rows[right_group] * columns;
        for (Py_ssize_t column = 0; column < columns; ++column) {
          if (left[column] != right[column]) {
            return left[column] < right[column];
          }
        }
        return false;
      });
  std::vector<std::uint32_t> lexical_id(first_rows.size());
  std::vector<std::uint32_t> lexical_first_rows(first_rows.size());
  for (std::uint32_t index = 0; index < lexical_groups.size(); ++index) {
    const std::uint32_t original = lexical_groups[index];
    lexical_id[original] = index;
    lexical_first_rows[index] = first_rows[original];
  }
  for (std::uint32_t& group : group_by_row) {
    group = lexical_id[group];
  }
  return {std::move(lexical_first_rows), std::move(group_by_row)};
}

bool GetU32Buffer(PyObject* source, Py_buffer* buffer, const char* name) {
  if (PyObject_GetBuffer(source, buffer, PyBUF_CONTIG_RO) < 0) {
    return false;
  }
  if (buffer->len % 4 != 0 ||
      reinterpret_cast<std::uintptr_t>(buffer->buf) % alignof(std::uint32_t) !=
          0) {
    PyBuffer_Release(buffer);
    PyErr_Format(PyExc_ValueError, "%s must be an aligned uint32 buffer", name);
    return false;
  }
  return true;
}

PyObject* BytesFromU32(const std::vector<std::uint32_t>& values) {
  return PyBytes_FromStringAndSize(
      reinterpret_cast<const char*>(values.data()),
      static_cast<Py_ssize_t>(values.size() * 4));
}

PyObject* CanonicalizeU32Rows(PyObject*, PyObject* args) {
  PyObject* source = nullptr;
  Py_ssize_t rows = 0;
  Py_ssize_t columns = 0;
  if (!PyArg_ParseTuple(args, "Onn", &source, &rows, &columns)) {
    return nullptr;
  }
  if (rows < 0 || columns <= 0) {
    PyErr_SetString(
        PyExc_ValueError,
        "rows must be non-negative and columns must be positive");
    return nullptr;
  }
  if (static_cast<unsigned long long>(rows) >
          std::numeric_limits<std::uint32_t>::max() ||
      static_cast<unsigned long long>(columns) >
          std::numeric_limits<std::uint32_t>::max()) {
    PyErr_SetString(PyExc_OverflowError, "row matrix exceeds uint32 limits");
    return nullptr;
  }
  if (rows != 0 && columns > PY_SSIZE_T_MAX / rows / 4) {
    PyErr_SetString(PyExc_OverflowError, "row matrix byte size overflows");
    return nullptr;
  }

  Py_buffer buffer{};
  if (PyObject_GetBuffer(source, &buffer, PyBUF_CONTIG_RO) < 0) {
    return nullptr;
  }
  const Py_ssize_t expected_bytes = rows * columns * 4;
  if (buffer.len != expected_bytes) {
    PyBuffer_Release(&buffer);
    PyErr_SetString(
        PyExc_ValueError,
        "packed row buffer length does not match rows * columns * 4");
    return nullptr;
  }
  if (reinterpret_cast<std::uintptr_t>(buffer.buf) % alignof(std::uint32_t) !=
      0) {
    PyBuffer_Release(&buffer);
    PyErr_SetString(PyExc_ValueError, "packed row buffer is not uint32-aligned");
    return nullptr;
  }

  const auto* values = static_cast<const std::uint32_t*>(buffer.buf);
  CanonicalRows canonical;
  if (!RunWithoutGil(
          [&] { canonical = CanonicalizeRows(values, rows, columns); },
          "packed row canonicalization failed")) {
    PyBuffer_Release(&buffer);
    return nullptr;
  }

  PyObject* first_bytes = BytesFromU32(canonical.first_rows);
  PyObject* inverse_bytes = BytesFromU32(canonical.group_by_row);
  PyBuffer_Release(&buffer);
  if (first_bytes == nullptr || inverse_bytes == nullptr) {
    Py_XDECREF(first_bytes);
    Py_XDECREF(inverse_bytes);
    return nullptr;
  }
  PyObject* result = PyTuple_Pack(2, first_bytes, inverse_bytes);
  Py_DECREF(first_bytes);
  Py_DECREF(inverse_bytes);
  return result;
}

// Shared typed projection for both the public matrix adapter and the cold
// sparse-CSR transaction. No Python objects or callbacks cross this boundary.
std::vector<std::uint32_t> DefaultEffectRow(
    const std::uint32_t* defaults, std::size_t columns,
    const std::uint32_t* offsets, const std::uint32_t* effects,
    std::size_t effect_count) {
  if (offsets[0] != 0 || offsets[columns] != effect_count)
    throw std::invalid_argument("invalid effect table offsets");
  std::vector<std::uint32_t> row(columns);
  for (std::size_t c = 0; c < columns; ++c) {
    if (offsets[c] >= offsets[c + 1] || offsets[c + 1] > effect_count)
      throw std::invalid_argument("invalid effect table");
    if (defaults[c] == UINT32_MAX) { row[c] = UINT32_MAX; continue; }
    if (defaults[c] >= offsets[c + 1] - offsets[c])
      throw std::invalid_argument("invalid default signature/table");
    row[c] = effects[offsets[c] + defaults[c]];
    if (row[c] == UINT32_MAX)
      throw std::invalid_argument("default effect requires replay");
  }
  return row;
}

template <class FillRow>
void ProjectEffectRows(const std::vector<std::uint32_t>& default_row,
                       std::size_t row_count, FillRow fill_row,
                       std::vector<std::uint32_t>& selectors,
                       std::vector<std::uint32_t>& unique_rows) {
  const auto columns = default_row.size();
  std::vector<std::uint32_t> row(columns);
  unique_rows = default_row;
  std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> buckets;
  buckets[HashRow(default_row.data(), columns)].push_back(0);
  selectors.resize(row_count);
  for (std::size_t r = 0; r < row_count; ++r) {
    fill_row(r, row);
    if (std::find(row.begin(), row.end(), UINT32_MAX) != row.end()) {
      selectors[r] = UINT32_MAX;
      continue;
    }
    auto& candidates = buckets[HashRow(row.data(), columns)];
    std::uint32_t id = UINT32_MAX;
    for (auto candidate : candidates) {
      if (std::memcmp(row.data(), unique_rows.data() + candidate * columns,
                      columns * sizeof(std::uint32_t)) == 0) {
        id = candidate;
        break;
      }
    }
    if (id == UINT32_MAX) {
      if (unique_rows.size() / columns >= UINT32_MAX)
        throw std::overflow_error("too many projected descriptors");
      id = static_cast<std::uint32_t>(unique_rows.size() / columns);
      unique_rows.insert(unique_rows.end(), row.begin(), row.end());
      candidates.push_back(id);
    }
    selectors[r] = id;
  }
}

// Sparse signatures may map to identical effects, default effects, or replay.
// Intern only nondefault (column,effect) pairs; expand a dense descriptor only
// on its first occurrence. Signature lexical order remains the ID authority.
void ProjectSparseEffectRows(
    const std::vector<std::uint32_t>& default_row,
    const CanonicalRows& canonical, const std::vector<std::size_t>& offsets,
    const std::vector<std::uint32_t>& columns,
    const std::vector<std::uint32_t>& signatures,
    const std::uint32_t* table_offsets, const std::uint32_t* effects,
    std::vector<std::uint32_t>& selectors,
    std::vector<std::uint32_t>& unique_rows) {
  constexpr std::uint64_t seed = 1469598103934665603ULL;
  const auto width = default_row.size();
  unique_rows = default_row;
  selectors.resize(canonical.first_rows.size());
  std::vector<std::uint64_t> row, stored_pairs;
  std::vector<std::size_t> stored_offsets{0, 0};
  std::vector<std::uint32_t> next_collision{UINT32_MAX};
  std::unordered_map<std::uint64_t, std::uint32_t> buckets;
  buckets.reserve(std::min<std::size_t>(canonical.first_rows.size() + 1, 256));
  buckets.emplace(seed, 0);
  for (std::size_t group = 0; group < canonical.first_rows.size(); ++group) {
    row.clear();
    auto hash = seed;
    bool replay = false;
    const auto source = canonical.first_rows[group];
    for (auto i = offsets[source]; i < offsets[source + 1]; ++i) {
      const auto column = columns[i];
      const auto signature = signatures[i];
      if (signature >= table_offsets[column + 1] - table_offsets[column])
        throw std::invalid_argument("unknown signature in projection");
      const auto effect = effects[table_offsets[column] + signature];
      replay |= effect == UINT32_MAX;
      if (effect != default_row[column]) {
        row.push_back((std::uint64_t(column) << 32) | effect);
        hash = AppendSparseHash(hash, column, effect);
      }
    }
    if (replay) { selectors[group] = UINT32_MAX; continue; }
    auto& head = buckets.try_emplace(hash, UINT32_MAX).first->second;
    auto id = head;
    for (; id != UINT32_MAX; id = next_collision[id]) {
      const auto begin = stored_offsets[id];
      if (stored_offsets[id + 1] - begin == row.size() &&
          (row.empty() || std::memcmp(row.data(), stored_pairs.data() + begin,
                                      row.size() * sizeof(std::uint64_t)) == 0)) break;
    }
    if (id == UINT32_MAX) {
      if (next_collision.size() >= UINT32_MAX ||
          width > (unique_rows.max_size() - unique_rows.size()))
        throw std::overflow_error("too many projected descriptors");
      id = static_cast<std::uint32_t>(next_collision.size());
      next_collision.push_back(head);
      head = id;
      stored_pairs.insert(stored_pairs.end(), row.begin(), row.end());
      stored_offsets.push_back(stored_pairs.size());
      const auto target = unique_rows.size();
      unique_rows.insert(unique_rows.end(), default_row.begin(), default_row.end());
      for (auto pair : row)
        unique_rows[target + (pair >> 32)] = static_cast<std::uint32_t>(pair);
    }
    selectors[group] = id;
  }
}

bool ReadProjectionTables(PyObject* object, std::vector<std::uint32_t>& offsets,
                          std::vector<std::uint32_t>& effects) {
  PyObject* tables = PySequence_Fast(object, "effect tables must be a sequence");
  if (!tables) return false;
  try {
    offsets.push_back(0);
    const auto count = PySequence_Fast_GET_SIZE(tables);
    for (Py_ssize_t column = 0; column < count && !PyErr_Occurred(); ++column) {
      PyObject* table = PySequence_Fast(PySequence_Fast_GET_ITEM(tables, column),
                                      "effect table must be a sequence");
      if (!table) break;
      const auto size = PySequence_Fast_GET_SIZE(table);
      if (!size || static_cast<std::uint64_t>(size) >= UINT32_MAX - effects.size()) {
        Py_DECREF(table);
        PyErr_SetString(PyExc_ValueError, "invalid effect table size");
        break;
      }
      // Resize before borrowing table items; no Python generator/NumPy staging.
      const auto start = effects.size();
      try { effects.resize(start + size); }
      catch (...) { Py_DECREF(table); throw; }
      for (Py_ssize_t i = 0; i < size; ++i) {
        auto* value = PySequence_Fast_GET_ITEM(table, i);
        PyObject* index = value == Py_None ? nullptr : PyNumber_Index(value);
        if (value != Py_None && !index) break;
        const auto number = index ? PyLong_AsUnsignedLong(index) : UINT32_MAX;
        Py_XDECREF(index);
        if (PyErr_Occurred()) break;
        if (number > UINT32_MAX) {
          PyErr_SetString(PyExc_OverflowError, "effect ID exceeds uint32");
          break;
        }
        effects[start + i] = static_cast<std::uint32_t>(number);
      }
      Py_DECREF(table);
      offsets.push_back(static_cast<std::uint32_t>(effects.size()));
    }
  } catch (const std::bad_alloc&) { PyErr_NoMemory(); }
  catch (const std::exception& error) { PyErr_SetString(PyExc_RuntimeError, error.what()); }
  Py_DECREF(tables);
  return !PyErr_Occurred();
}

PyObject* PackProjectionTables(PyObject*, PyObject* object) {
  std::vector<std::uint32_t> offsets, effects;
  if (!ReadProjectionTables(object, offsets, effects)) return nullptr;
  PyObject* offset_bytes = BytesFromU32(offsets);
  PyObject* effect_bytes = BytesFromU32(effects);
  PyObject* result = nullptr;
  if (offset_bytes && effect_bytes) result = PyTuple_Pack(2, offset_bytes, effect_bytes);
  Py_XDECREF(offset_bytes);
  Py_XDECREF(effect_bytes);
  return result;
}

PyObject* ProjectSignatureRows(PyObject*, PyObject* args) {
  PyObject *matrix_object, *defaults_object, *offsets_object, *effects_object;
  if (!PyArg_ParseTuple(args, "OOOO", &matrix_object, &defaults_object,
                        &offsets_object, &effects_object)) return nullptr;
  Py_buffer buffers[4]{};
  PyObject* objects[] = {matrix_object, defaults_object, offsets_object, effects_object};
  int acquired = 0;
  for (; acquired < 4; ++acquired) {
    if (!GetU32Buffer(objects[acquired], &buffers[acquired], "projection input")) break;
  }
  auto release = [&] {
    for (int i = 0; i < acquired; ++i) PyBuffer_Release(&buffers[i]);
  };
  if (acquired != 4) { release(); return nullptr; }
  const auto columns = static_cast<std::size_t>(buffers[1].len / 4);
  const auto cells = static_cast<std::size_t>(buffers[0].len / 4);
  const auto effect_count = static_cast<std::size_t>(buffers[3].len / 4);
  constexpr auto replay = std::numeric_limits<std::uint32_t>::max();
  if (!columns || cells % columns || columns >= replay ||
      cells / columns >= replay || effect_count >= replay ||
      static_cast<std::size_t>(buffers[2].len / 4) != columns + 1) {
    release();
    PyErr_SetString(PyExc_ValueError, "invalid projection dimensions");
    return nullptr;
  }
  const auto* matrix = static_cast<const std::uint32_t*>(buffers[0].buf);
  const auto* defaults = static_cast<const std::uint32_t*>(buffers[1].buf);
  const auto* offsets = static_cast<const std::uint32_t*>(buffers[2].buf);
  const auto* effects = static_cast<const std::uint32_t*>(buffers[3].buf);
  std::vector<std::uint32_t> selectors, unique_rows;
  const bool built = RunWithoutGil([&] {
    const auto default_row = DefaultEffectRow(defaults, columns, offsets, effects, effect_count);
    ProjectEffectRows(default_row, cells / columns, [&](std::size_t r, auto& row) {
      for (std::size_t c = 0; c < columns; ++c) {
        const auto signature = matrix[r * columns + c];
        if (signature >= offsets[c + 1] - offsets[c])
          throw std::invalid_argument("unknown signature in projection");
        row[c] = effects[offsets[c] + signature];
      }
    }, selectors, unique_rows);
  }, "signature effect projection failed");
  release();
  if (!built) return nullptr;
  PyObject* selector_bytes = BytesFromU32(selectors);
  PyObject* row_bytes = BytesFromU32(unique_rows);
  PyObject* result = nullptr;
  if (selector_bytes && row_bytes) result = PyTuple_Pack(2, selector_bytes, row_bytes);
  Py_XDECREF(selector_bytes);
  Py_XDECREF(row_bytes);
  return result;
}

// Vocabulary IDs are integers, not lexical byte-entry indices. Large default
// groups formerly paid O(n log n) comparison sorting on every projection.
// A byte radix pass preserves exact ascending uint32 order; small groups retain
// std::sort and all groups share one transaction-owned scratch allocation.
void SortTokenGroup(std::uint32_t* values, std::size_t size,
                    std::vector<std::uint32_t>& scratch) {
  if (size < 512) {
    if (size > 1) std::sort(values, values + size);
    return;
  }
  scratch.resize(size);
  std::uint32_t used_bits = 0;
  for (std::size_t i = 0; i < size; ++i) used_bits |= values[i];
  auto* source = values;
  auto* target = scratch.data();
  for (unsigned shift = 0; shift < 32 && (used_bits >> shift); shift += 8) {
    std::array<std::size_t, 256> offsets{};
    for (std::size_t i = 0; i < size; ++i) ++offsets[(source[i] >> shift) & 255];
    std::size_t total = 0;
    for (auto& offset : offsets) {
      const auto count = offset;
      offset = total;
      total += count;
    }
    for (std::size_t i = 0; i < size; ++i) {
      const auto value = source[i];
      target[offsets[(value >> shift) & 255]++] = value;
    }
    std::swap(source, target);
  }
  if (source != values) std::copy(source, source + size, values);
}

PyObject* BuildSignatureCsr(PyObject*, PyObject* args) {
  PyObject* defaults_object = nullptr;
  PyObject* entry_sequence_object = nullptr;
  PyObject* signature_sequence_object = nullptr;
  PyObject* token_ids_object = nullptr;
  Py_ssize_t token_count = 0;
  Py_ssize_t max_cells = 0;
  PyObject *effect_offsets_object = nullptr, *effects_object = nullptr;
  if (!PyArg_ParseTuple(args, "OOOOnn|OO", &defaults_object,
                        &entry_sequence_object, &signature_sequence_object,
                        &token_ids_object, &token_count, &max_cells,
                        &effect_offsets_object, &effects_object)) {
    return nullptr;
  }
  const bool project = effect_offsets_object != nullptr;
  ContiguousBuffer effect_offsets, effects;
  std::vector<std::uint32_t> owned_effect_offsets, owned_effects;
  const std::uint32_t *table_offsets = nullptr, *table_effects = nullptr;
  std::size_t table_offset_count = 0, table_effect_count = 0;
  if (project) {
    if (effects_object) {
      if (!effect_offsets.Load(effect_offsets_object, "effect offsets", 4) ||
          !effects.Load(effects_object, "effect IDs", 4)) return nullptr;
      table_offsets = effect_offsets.data<std::uint32_t>();
      table_effects = effects.data<std::uint32_t>();
      table_offset_count = effect_offsets.size<std::uint32_t>();
      table_effect_count = effects.size<std::uint32_t>();
    } else {
      // Cold fused caller: parse its tables once and retain native ownership
      // through CSR construction. No intermediate bytes/NumPy/buffer roundtrip.
      if (!ReadProjectionTables(effect_offsets_object, owned_effect_offsets, owned_effects))
        return nullptr;
      table_offsets = owned_effect_offsets.data();
      table_effects = owned_effects.data();
      table_offset_count = owned_effect_offsets.size();
      table_effect_count = owned_effects.size();
    }
  }
  if (token_count <= 0 || max_cells <= 0 ||
      static_cast<std::uint64_t>(token_count) >
          std::numeric_limits<std::uint32_t>::max()) {
    PyErr_SetString(PyExc_ValueError,
                    "token_count and max_cells must be positive");
    return nullptr;
  }

  Py_buffer defaults{};
  Py_buffer token_ids{};
  if (!GetU32Buffer(defaults_object, &defaults, "defaults")) {
    return nullptr;
  }
  if (!GetU32Buffer(token_ids_object, &token_ids, "token_ids")) {
    PyBuffer_Release(&defaults);
    return nullptr;
  }
  const Py_ssize_t columns = defaults.len / 4;
  if (columns <= 0 || token_ids.len != token_count * 4 ||
      (project && (table_offset_count != static_cast<std::size_t>(columns) + 1 ||
                   table_effect_count >= UINT32_MAX))) {
    PyBuffer_Release(&defaults);
    PyBuffer_Release(&token_ids);
    PyErr_SetString(PyExc_ValueError,
                    "signature width or token ID buffer length is invalid");
    return nullptr;
  }

  PyObject* entry_sequence =
      PySequence_Fast(entry_sequence_object, "entries must be a sequence");
  PyObject* signature_sequence = PySequence_Fast(
      signature_sequence_object, "signatures must be a sequence");
  if (entry_sequence == nullptr || signature_sequence == nullptr) {
    Py_XDECREF(entry_sequence);
    Py_XDECREF(signature_sequence);
    PyBuffer_Release(&defaults);
    PyBuffer_Release(&token_ids);
    return nullptr;
  }
  if (PySequence_Fast_GET_SIZE(entry_sequence) != columns ||
      PySequence_Fast_GET_SIZE(signature_sequence) != columns) {
    Py_DECREF(entry_sequence);
    Py_DECREF(signature_sequence);
    PyBuffer_Release(&defaults);
    PyBuffer_Release(&token_ids);
    PyErr_SetString(PyExc_ValueError,
                    "one exception entry/signature stream is required per column");
    return nullptr;
  }

  std::vector<Py_buffer> entry_buffers(static_cast<std::size_t>(columns));
  std::vector<Py_buffer> signature_buffers(static_cast<std::size_t>(columns));
  Py_ssize_t acquired = 0;
  bool valid = true;
  for (; acquired < columns; ++acquired) {
    if (!GetU32Buffer(PySequence_Fast_GET_ITEM(entry_sequence, acquired),
                      &entry_buffers[acquired], "exception entries")) {
      valid = false;
      break;
    }
    if (!GetU32Buffer(PySequence_Fast_GET_ITEM(signature_sequence, acquired),
                      &signature_buffers[acquired], "exception signatures")) {
      PyBuffer_Release(&entry_buffers[acquired]);
      valid = false;
      break;
    }
    if (entry_buffers[acquired].len != signature_buffers[acquired].len) {
      PyErr_SetString(PyExc_ValueError,
                      "exception entry/signature lengths differ");
      valid = false;
      ++acquired;
      break;
    }
  }
  Py_DECREF(entry_sequence);
  Py_DECREF(signature_sequence);
  if (!valid) {
    for (Py_ssize_t index = 0; index < acquired; ++index) {
      PyBuffer_Release(&entry_buffers[index]);
      PyBuffer_Release(&signature_buffers[index]);
    }
    PyBuffer_Release(&defaults);
    PyBuffer_Release(&token_ids);
    return nullptr;
  }

  const auto* default_values =
      static_cast<const std::uint32_t*>(defaults.buf);
  // Count changes while validating. The same buffer becomes entry -> row
  // below, replacing the separate presence/map buffers and counting pass.
  std::vector<std::uint32_t> row_by_entry;
  // Very sparse projections must not allocate/clear/scan the whole vocabulary.
  // Dense projections retain contiguous indexing; neither path retains state
  // across transactions, and both emit ascending entry order.
  std::size_t exception_count = 0;
  Py_ssize_t changing_columns = 0;
  Py_ssize_t scalar_column = 0;
  for (Py_ssize_t column = 0; column < columns; ++column) {
    if (entry_buffers[column].len) {
      ++changing_columns;
      scalar_column = column;
    }
    exception_count = std::min<std::size_t>(token_count,
        exception_count + static_cast<std::size_t>(entry_buffers[column].len / 4));
  }
  // A product with one changing stream is scalar even when its schema has
  // many constant columns. Keep its full output width, but do not construct
  // an entry map/change CSR/hash table for the repeated constant coordinates.
  const bool scalar_product = changing_columns <= 1;
  const bool sparse_entries = exception_count <= static_cast<std::size_t>(token_count) / 32;
  std::unordered_map<std::uint32_t, std::uint32_t> sparse_row_by_entry;
  auto entry_slot = [&](std::uint32_t entry) -> std::uint32_t& {
    return sparse_entries ? sparse_row_by_entry[entry] : row_by_entry[entry];
  };
  std::size_t union_count = 0;
  const bool counted = RunWithoutGil([&] {
  if (!scalar_product) {
    if (sparse_entries) sparse_row_by_entry.reserve(exception_count);
    else row_by_entry.assign(static_cast<std::size_t>(token_count), 0);
  }
  for (Py_ssize_t column = 0; column < columns; ++column) {
    const auto* entries =
        static_cast<const std::uint32_t*>(entry_buffers[column].buf);
    const auto* signatures =
        static_cast<const std::uint32_t*>(signature_buffers[column].buf);
    const Py_ssize_t count = entry_buffers[column].len / 4;
    if (default_values[column] == UINT32_MAX && count != token_count) {
      valid = false; break;
    }
    std::uint32_t previous = 0;
    for (Py_ssize_t index = 0; index < count; ++index) {
      const std::uint32_t entry = entries[index];
      if (entry >= static_cast<std::uint32_t>(token_count) ||
          (index > 0 && entry <= previous) ||
          signatures[index] == UINT32_MAX ||
          signatures[index] == default_values[column]) {
        valid = false;
        break;
      }
      previous = entry;
      if (scalar_product) {
        // Sorted unique entries already are the union, in final source order.
        ++union_count;
        continue;
      }
      auto& slot = entry_slot(entry);
      if (!slot) {
        ++union_count;
      }
      if (slot == std::numeric_limits<std::uint32_t>::max()) {
        valid = false;
        break;
      }
      ++slot;
    }
    if (!valid) {
      break;
    }
  }
  }, "signature CSR validation failed");
  if (!counted) valid = false;
  if (!valid && counted) {
    PyErr_SetString(PyExc_ValueError,
                    "invalid sparse signature exception stream");
  }

  PyObject* result = nullptr;
  if (valid && ((union_count == 0 && !project) ||
                union_count > static_cast<std::size_t>(max_cells) /
                                  static_cast<std::size_t>(columns))) {
    Py_INCREF(Py_None);
    result = Py_None;
  } else if (valid) {
    std::vector<std::uint32_t> vectors;
    std::vector<std::uint32_t> offsets;
    std::vector<std::uint32_t> grouped_tokens;
    std::size_t replay_count = 0;
    const bool built = RunWithoutGil(
        [&] {
          std::vector<std::uint32_t> union_entries;
          CanonicalRows canonical;
          std::vector<std::size_t> change_offsets;
          std::vector<std::uint32_t> change_columns, change_signatures;
          const auto* single_signatures =
              static_cast<const std::uint32_t*>(signature_buffers[scalar_column].buf);
          if (scalar_product) {
            canonical = CanonicalizeRows(single_signatures, union_count, 1,
                project ? table_offsets[scalar_column + 1] - table_offsets[scalar_column] : 0);
          } else {
            union_entries.reserve(union_count);
            if (sparse_entries) {
              for (const auto& item : sparse_row_by_entry) union_entries.push_back(item.first);
              std::sort(union_entries.begin(), union_entries.end());
            } else {
              for (Py_ssize_t entry = 0; entry < token_count; ++entry)
                if (row_by_entry[entry]) union_entries.push_back(static_cast<std::uint32_t>(entry));
            }
            for (auto entry : union_entries) entry_slot(entry) = 0;
            // Prefix IDs encode exact sparse signatures, not a digest. Fold
            // each stream into these IDs before allocating any per-row CSR.
            // Thousands of repeated vocabulary rows then share one native
            // prefix and only distinct terminal signatures are expanded.
            struct Prefix { std::uint32_t parent, column, signature; };
            std::vector<Prefix> prefixes{{0, 0, 0}};
            std::unordered_map<std::uint64_t, std::uint32_t> children;
            children.reserve(256);
            for (Py_ssize_t column = 0; column < columns; ++column) {
              children.clear();
              const auto* entries = static_cast<const std::uint32_t*>(entry_buffers[column].buf);
              const auto* signatures = static_cast<const std::uint32_t*>(signature_buffers[column].buf);
              const auto count = entry_buffers[column].len / 4;
              std::uint64_t last_key = UINT64_MAX;
              std::uint32_t last_id = 0;
              for (Py_ssize_t i = 0; i < count; ++i) {
                auto& prefix = entry_slot(entries[i]);
                const auto key = (std::uint64_t(prefix) << 32) | signatures[i];
                if (key != last_key) {
                  auto inserted = children.try_emplace(key, static_cast<std::uint32_t>(prefixes.size()));
                  if (inserted.second) {
                    if (prefixes.size() >= UINT32_MAX)
                      throw std::overflow_error("too many signature prefixes");
                    prefixes.push_back({prefix, static_cast<std::uint32_t>(column), signatures[i]});
                  }
                  last_key = key; last_id = inserted.first->second;
                }
                prefix = last_id;
              }
            }
            std::vector<std::uint32_t> compact_id(prefixes.size(), UINT32_MAX);
            std::vector<std::uint32_t> row_ids(union_count), chain;
            change_offsets.push_back(0);
            for (std::size_t row = 0; row < union_count; ++row) {
              const auto prefix = entry_slot(union_entries[row]);
              auto& id = compact_id[prefix];
              if (id == UINT32_MAX) {
                id = static_cast<std::uint32_t>(change_offsets.size() - 1);
                chain.clear();
                for (auto cursor = prefix; cursor; cursor = prefixes[cursor].parent) chain.push_back(cursor);
                for (auto i = chain.rbegin(); i != chain.rend(); ++i) {
                  change_columns.push_back(prefixes[*i].column);
                  change_signatures.push_back(prefixes[*i].signature);
                }
                change_offsets.push_back(change_columns.size());
              }
              row_ids[row] = id;
            }
            canonical = CanonicalizeSparseRows(default_values, change_offsets,
                change_columns, change_signatures, change_offsets.size() - 1,
                static_cast<std::uint32_t>(columns));
            for (auto& row : row_ids) row = canonical.group_by_row[row];
            canonical.group_by_row = std::move(row_ids);
          }
          std::size_t group_count = canonical.first_rows.size();
          std::vector<std::uint32_t> selectors;
          if (project) {
            const auto default_row = DefaultEffectRow(default_values, columns,
                table_offsets, table_effects, table_effect_count);
            // Preserve numeric signature ordering (and therefore descriptor
            // IDs), but never materialize the dense signature group matrix.
            if (scalar_product) {
              ProjectEffectRows(default_row, canonical.first_rows.size(),
                  [&](std::size_t group, auto& row) {
                    const auto signature = single_signatures[canonical.first_rows[group]];
                    if (signature >= table_offsets[scalar_column + 1] - table_offsets[scalar_column])
                      throw std::invalid_argument("unknown signature in projection");
                    std::copy(default_row.begin(), default_row.end(), row.begin());
                    row[scalar_column] = table_effects[table_offsets[scalar_column] + signature];
                  }, selectors, vectors);
            } else {
              ProjectSparseEffectRows(default_row, canonical, change_offsets,
                  change_columns, change_signatures, table_offsets, table_effects,
                  selectors, vectors);
            }
            const auto descriptor_count = vectors.size() / columns;
            // Map to semantic buckets in the counting pass below, without a
            // separate full group-ID rewrite and reread. Zero is the default;
            // the final bucket is replay.
            group_count = descriptor_count + 1;
          } else {
            vectors.resize(canonical.first_rows.size() *
                           static_cast<std::size_t>(columns));
            for (std::size_t group = 0; group < canonical.first_rows.size();
                 ++group) {
              const std::uint32_t row = canonical.first_rows[group];
              const std::size_t target = group * columns;
              std::copy(default_values, default_values + columns,
                        vectors.begin() + target);
              if (scalar_product) {
                vectors[target + scalar_column] = single_signatures[row];
                continue;
              }
              for (std::size_t cursor = change_offsets[row];
                   cursor < change_offsets[row + 1]; ++cursor) {
                vectors[target + change_columns[cursor]] =
                    change_signatures[cursor];
              }
            }
          }

          const auto* token_values =
              static_cast<const std::uint32_t*>(token_ids.buf);
          const auto* union_values = scalar_product
              ? static_cast<const std::uint32_t*>(entry_buffers[scalar_column].buf)
              : union_entries.data();
          offsets.assign(group_count + 1, 0);
          std::uint32_t minimum_token = std::numeric_limits<std::uint32_t>::max();
          std::uint32_t maximum_token = 0;
          bool tokens_ordered = true;
          std::uint32_t previous_token = 0;
          std::size_t retained_count = 0;
          for (std::size_t row = 0; row < union_count; ++row) {
            auto& group = canonical.group_by_row[row];
            if (project) {
              const auto selector = selectors[group];
              group = selector == UINT32_MAX ? static_cast<std::uint32_t>(group_count - 1) : selector;
            }
            // Default-effect exceptions disappear from the final partition.
            // Do not scatter/sort them and then shift the whole output left.
            if (project && group == 0) continue;
            ++offsets[group + 1];
            const auto token = token_values[union_values[row]];
            if (retained_count++ && token < previous_token) tokens_ordered = false;
            previous_token = token;
            minimum_token = std::min(minimum_token, token);
            maximum_token = std::max(maximum_token, token);
          }
          std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
          std::vector<std::uint32_t> cursors(offsets.begin(),
                                             offsets.end() - 1);
          grouped_tokens.resize(retained_count);
          const std::uint64_t range = retained_count ? std::uint64_t(maximum_token) - minimum_token + 1 : 0;
          bool numeric_scatter = !tokens_ordered && retained_count >= 4096 && range <= 4 * retained_count &&
                                 range <= (16U << 20) / sizeof(std::uint32_t);
          if (numeric_scatter) {
            // Dense token-ID domain: scatter once in numeric order, replacing
            // per-group radix passes. This workspace is transaction-local.
            constexpr auto absent = std::numeric_limits<std::uint32_t>::max();
            std::vector<std::uint32_t> group_by_token(range, absent);
            for (std::size_t row = 0; row < union_count; ++row) {
              if (project && canonical.group_by_row[row] == 0) continue;
              auto& slot = group_by_token[token_values[union_values[row]] - minimum_token];
              if (slot != absent) { numeric_scatter = false; break; }
              slot = canonical.group_by_row[row];
            }
            if (numeric_scatter) {
              for (std::size_t index = 0; index < range; ++index) {
                const auto group = group_by_token[index];
                if (group != absent)
                  grouped_tokens[cursors[group]++] = minimum_token + index;
              }
            }
          }
          if (!numeric_scatter) {
            // Ordered input yields ordered per-group subsequences directly,
            // including duplicate IDs; no numeric table or sorting is needed.
            // Other sparse/high/duplicate inputs retain exact group sorting.
            for (std::size_t row = 0; row < union_count; ++row) {
              const std::uint32_t group = canonical.group_by_row[row];
              if (project && group == 0) continue;
              grouped_tokens[cursors[group]++] = token_values[union_values[row]];
            }
            if (!tokens_ordered) {
              std::vector<std::uint32_t> sort_scratch;
              for (std::size_t group = 0; group < group_count; ++group)
                if (offsets[group + 1] - offsets[group] > 1)
                  SortTokenGroup(grouped_tokens.data() + offsets[group],
                                 offsets[group + 1] - offsets[group], sort_scratch);
            }
          }
          if (project) {
            const auto descriptor_count = vectors.size() / columns;
            replay_count = offsets.back() - offsets[descriptor_count];
            std::vector<std::uint32_t> final_offsets;
            final_offsets.reserve(descriptor_count + replay_count);
            final_offsets.push_back(0);
            for (std::size_t selector = 1; selector < descriptor_count; ++selector) {
              if (offsets[selector] == offsets[selector + 1])
                throw std::logic_error("projected descriptor has no token rows");
              final_offsets.push_back(offsets[selector + 1]);
            }
            for (std::size_t i = 0; i < replay_count; ++i)
              final_offsets.push_back(final_offsets.back() + 1);
            offsets = std::move(final_offsets);
          }
        },
        "signature CSR build failed");
    if (!built) {
      for (Py_ssize_t index = 0; index < columns; ++index) {
        PyBuffer_Release(&entry_buffers[index]);
        PyBuffer_Release(&signature_buffers[index]);
      }
      PyBuffer_Release(&defaults);
      PyBuffer_Release(&token_ids);
      return nullptr;
    }

    PyObject* vector_bytes = BytesFromU32(vectors);
    PyObject* offset_bytes = BytesFromU32(offsets);
    PyObject* token_bytes = BytesFromU32(grouped_tokens);
    if (vector_bytes != nullptr && offset_bytes != nullptr &&
        token_bytes != nullptr) {
      if (project) {
        PyObject* replay_size = PyLong_FromSize_t(replay_count);
        if (replay_size) result = PyTuple_Pack(4, vector_bytes, offset_bytes, token_bytes, replay_size);
        Py_XDECREF(replay_size);
      } else {
        result = PyTuple_Pack(3, vector_bytes, offset_bytes, token_bytes);
      }
    }
    Py_XDECREF(vector_bytes);
    Py_XDECREF(offset_bytes);
    Py_XDECREF(token_bytes);
  }

  for (Py_ssize_t index = 0; index < columns; ++index) {
    PyBuffer_Release(&entry_buffers[index]);
    PyBuffer_Release(&signature_buffers[index]);
  }
  PyBuffer_Release(&defaults);
  PyBuffer_Release(&token_ids);
  return result;
}








PyObject* BuildClassifierBlockPlan(PyObject*, PyObject* args) {
  PyObject *active_codes_object, *defaults_object, *partition_offsets_object;
  PyObject *override_outcomes_object, *edge_label_ids_object;
  PyObject* group_lengths_object;
  Py_ssize_t total_label_count_raw = 0;
  if (!PyArg_ParseTuple(args, "OOOOOOn", &active_codes_object,
                        &defaults_object, &partition_offsets_object,
                        &override_outcomes_object, &edge_label_ids_object,
                        &group_lengths_object, &total_label_count_raw))
    return nullptr;
  ContiguousBuffer active_codes, defaults, partition_offsets, override_outcomes;
  ContiguousBuffer edge_label_ids, group_lengths;
  if (!active_codes.Load(active_codes_object, "active_codes", 8) ||
      !defaults.Load(defaults_object, "defaults", 4) ||
      !partition_offsets.Load(partition_offsets_object, "partition_offsets", 4) ||
      !override_outcomes.Load(override_outcomes_object, "override_outcomes", 4) ||
      !edge_label_ids.Load(edge_label_ids_object, "edge_label_ids", 8) ||
      !group_lengths.Load(group_lengths_object, "group_lengths", 8))
    return nullptr;
  if (total_label_count_raw < 0) {
    PyErr_SetString(PyExc_ValueError, "total_label_count must be nonnegative");
    return nullptr;
  }
  const std::size_t label_count = active_codes.size<std::uint64_t>();
  const std::size_t total_label_count =
      static_cast<std::size_t>(total_label_count_raw);
  const std::size_t partition_count = defaults.size<std::uint32_t>();
  const std::size_t override_count = override_outcomes.size<std::uint32_t>();
  const std::size_t group_count = group_lengths.size<std::int64_t>();
  const auto* starts = partition_offsets.data<std::uint32_t>();
  if (partition_offsets.size<std::uint32_t>() != partition_count + 1 ||
      starts[partition_count] != override_count ||
      label_count > total_label_count) {
    PyErr_SetString(PyExc_ValueError, "classifier block-plan shape mismatch");
    return nullptr;
  }
  const auto* codes = active_codes.data<std::uint64_t>();
  if (!std::is_sorted(codes, codes + label_count)) {
    PyErr_SetString(PyExc_ValueError, "active label codes must be sorted");
    return nullptr;
  }
  const auto* label_ids = edge_label_ids.data<std::int64_t>();
  const auto* lengths = group_lengths.data<std::int64_t>();
  std::size_t covered = 0;
  for (std::size_t group = 0; group < group_count; ++group) {
    if (lengths[group] < 0 ||
        static_cast<std::uint64_t>(lengths[group]) >
            std::numeric_limits<std::size_t>::max() - covered) {
      PyErr_SetString(PyExc_ValueError, "invalid edge group length");
      return nullptr;
    }
    covered += static_cast<std::size_t>(lengths[group]);
  }
  if (covered != edge_label_ids.size<std::int64_t>()) {
    PyErr_SetString(PyExc_ValueError,
                    "edge group lengths do not cover label IDs");
    return nullptr;
  }
  for (std::size_t index = 0; index < covered; ++index) {
    if (label_ids[index] < 0 ||
        static_cast<std::size_t>(label_ids[index]) >= total_label_count) {
      PyErr_SetString(PyExc_ValueError, "edge group label is out of range");
      return nullptr;
    }
  }
  if (partition_count > static_cast<std::size_t>(PY_SSIZE_T_MAX) / 4 ||
      override_count > static_cast<std::size_t>(PY_SSIZE_T_MAX) / 4 ||
      total_label_count + 1 > static_cast<std::size_t>(PY_SSIZE_T_MAX) / 8 ||
      covered > static_cast<std::size_t>(PY_SSIZE_T_MAX) / 4) {
    return PyErr_NoMemory();
  }
  PyObject* default_bytes = PyBytes_FromStringAndSize(
      nullptr, static_cast<Py_ssize_t>(partition_count * 4));
  PyObject* override_bytes = PyBytes_FromStringAndSize(
      nullptr, static_cast<Py_ssize_t>(override_count * 4));
  PyObject* group_offset_bytes = PyBytes_FromStringAndSize(
      nullptr, static_cast<Py_ssize_t>((total_label_count + 1) * 8));
  PyObject* group_id_bytes = PyBytes_FromStringAndSize(
      nullptr, static_cast<Py_ssize_t>(covered * 4));
  if (default_bytes == nullptr || override_bytes == nullptr ||
      group_offset_bytes == nullptr || group_id_bytes == nullptr) {
    Py_XDECREF(default_bytes);
    Py_XDECREF(override_bytes);
    Py_XDECREF(group_offset_bytes);
    Py_XDECREF(group_id_bytes);
    return nullptr;
  }
  auto* default_labels =
      reinterpret_cast<std::int32_t*>(PyBytes_AS_STRING(default_bytes));
  auto* override_labels =
      reinterpret_cast<std::int32_t*>(PyBytes_AS_STRING(override_bytes));
  auto* group_offsets =
      reinterpret_cast<std::int64_t*>(PyBytes_AS_STRING(group_offset_bytes));
  auto* group_ids =
      reinterpret_cast<std::int32_t*>(PyBytes_AS_STRING(group_id_bytes));
  std::vector<std::uint64_t> counts;
  std::vector<std::int64_t> cursors;
  try {
    counts.resize(total_label_count);
    cursors.resize(total_label_count);
  } catch (const std::bad_alloc&) {
    Py_DECREF(default_bytes);
    Py_DECREF(override_bytes);
    Py_DECREF(group_offset_bytes);
    Py_DECREF(group_id_bytes);
    return PyErr_NoMemory();
  }
  const fa_decode::planner::ClassifierSchemaSnapshotView snapshot{
      {}, {defaults.data<std::uint32_t>(), partition_count},
      {partition_offsets.data<std::uint32_t>(), partition_count + 1},
      {override_outcomes.data<std::uint32_t>(), override_count}, {}, {}};
  const fa_decode::planner::ClassifierPlanInput input{
      0, 0, 1, 0, {codes, label_count}, {label_ids, covered},
      {lengths, group_count}, total_label_count};
  fa_decode::planner::ClassifierPlanOutput output{
      {default_labels, partition_count}, {override_labels, override_count},
      {group_offsets, total_label_count + 1}, {group_ids, covered},
      {counts.data(), counts.size()}, {cursors.data(), cursors.size()}};
  fa_decode::planner::Status status = fa_decode::planner::Status::kInvalidInput;
  bool completed = RunWithoutGil(
      [&] { status = fa_decode::planner::BuildClassifierPlan(snapshot, input, &output); },
      "native classifier block-plan construction failed");
  if (!completed || status != fa_decode::planner::Status::kOk) {
    Py_DECREF(default_bytes);
    Py_DECREF(override_bytes);
    Py_DECREF(group_offset_bytes);
    Py_DECREF(group_id_bytes);
    if (completed)
      PyErr_Format(PyExc_ValueError,
                   "native classifier plan rejected input with status %u",
                   static_cast<unsigned>(status));
    return nullptr;
  }
  return Py_BuildValue("NNNN", default_bytes, override_bytes,
                       group_offset_bytes, group_id_bytes);
}

PyObject* ClassifyPackedGroupRows(PyObject*, PyObject* args) {
  PyObject *tokens_object, *ordinary_tokens_object, *special_tokens_object;
  PyObject *defaults_object, *partition_offsets_object, *override_outcomes_object;
  PyObject *membership_offsets_object, *membership_tokens_object;
  PyObject *default_labels_object, *override_labels_object;
  PyObject *group_offsets_object, *group_ids_object;
  PyObject* row_ids_object = Py_None;
  Py_ssize_t ordinary_label_count_raw = 0;
  Py_ssize_t group_count_raw = 0;
  if (!PyArg_ParseTuple(
          args, "OOOOOOOOOOOOnn|O", &tokens_object, &ordinary_tokens_object,
          &special_tokens_object, &defaults_object, &partition_offsets_object,
          &override_outcomes_object, &membership_offsets_object,
          &membership_tokens_object, &default_labels_object,
          &override_labels_object, &group_offsets_object, &group_ids_object,
          &ordinary_label_count_raw, &group_count_raw, &row_ids_object))
    return nullptr;
  ContiguousBuffer tokens, ordinary_tokens, special_tokens, defaults;
  ContiguousBuffer partition_offsets, override_outcomes, membership_offsets;
  ContiguousBuffer membership_tokens, default_labels, override_labels;
  ContiguousBuffer group_offsets, group_ids;
  ContiguousBuffer row_ids;
  if (row_ids_object != Py_None && !row_ids.Load(row_ids_object, "membership_row_ids", 4)) return nullptr;
  if (!tokens.Load(tokens_object, "tokens", 4) ||
      !ordinary_tokens.Load(ordinary_tokens_object, "ordinary_tokens", 4) ||
      !special_tokens.Load(special_tokens_object, "special_tokens", 4) ||
      !defaults.Load(defaults_object, "defaults", 4) ||
      !partition_offsets.Load(partition_offsets_object, "partition_offsets", 4) ||
      !override_outcomes.Load(override_outcomes_object, "override_outcomes", 4) ||
      !membership_offsets.Load(membership_offsets_object, "membership_offsets", 4) ||
      !membership_tokens.Load(membership_tokens_object, "membership_tokens", 4) ||
      !default_labels.Load(default_labels_object, "default_labels", 4) ||
      !override_labels.Load(override_labels_object, "override_labels", 4) ||
      !group_offsets.Load(group_offsets_object, "group_offsets", 8) ||
      !group_ids.Load(group_ids_object, "group_ids", 4))
    return nullptr;
  if (ordinary_label_count_raw < 0 || group_count_raw <= 0) {
    PyErr_SetString(PyExc_ValueError, "label and group counts are invalid");
    return nullptr;
  }
  const std::size_t token_count = tokens.size<std::uint32_t>();
  const std::size_t partition_count = defaults.size<std::uint32_t>();
  const std::size_t override_count = override_outcomes.size<std::uint32_t>();
  const std::size_t special_count = special_tokens.size<std::uint32_t>();
  const std::size_t ordinary_label_count =
      static_cast<std::size_t>(ordinary_label_count_raw);
  const std::size_t total_label_count = ordinary_label_count + special_count;
  const std::size_t group_count = static_cast<std::size_t>(group_count_raw);
  const std::size_t row_bytes = (group_count + 7) / 8;
  const auto* starts = partition_offsets.data<std::uint32_t>();
  const auto* membership_starts = membership_offsets.data<std::uint32_t>();
  const auto* group_starts = group_offsets.data<std::int64_t>();
  if (partition_offsets.size<std::uint32_t>() != partition_count + 1 ||
      starts[partition_count] != override_count ||
      membership_offsets.size<std::uint32_t>() == 0 ||
      membership_starts[membership_offsets.size<std::uint32_t>() - 1] !=
          membership_tokens.size<std::uint32_t>() ||
      default_labels.size<std::int32_t>() != partition_count ||
      override_labels.size<std::int32_t>() != override_count ||
      group_offsets.size<std::int64_t>() != total_label_count + 1 ||
      group_starts[0] != 0 || group_starts[total_label_count] < 0 ||
      static_cast<std::size_t>(group_starts[total_label_count]) !=
          group_ids.size<std::int32_t>()) {
    PyErr_SetString(PyExc_ValueError, "packed group-row shape mismatch");
    return nullptr;
  }
  if (token_count > static_cast<std::size_t>(PY_SSIZE_T_MAX) / row_bytes) {
    return PyErr_NoMemory();
  }
  PyObject* result = PyBytes_FromStringAndSize(
      nullptr, static_cast<Py_ssize_t>(token_count * row_bytes));
  if (result == nullptr) return nullptr;
  auto* rows = reinterpret_cast<std::uint8_t*>(PyBytes_AS_STRING(result));
  std::vector<std::uint8_t> base_row;
  std::vector<std::uint32_t> base_group_counts;
  std::vector<std::int32_t> group_deltas;
  std::vector<std::uint32_t> group_delta_stamps;
  std::vector<std::uint32_t> touched_groups;
  try {
    base_row.resize(row_bytes);
    base_group_counts.resize(group_count);
    group_deltas.resize(group_count);
    group_delta_stamps.resize(group_count);
    touched_groups.resize(group_count);
  } catch (const std::bad_alloc&) {
    Py_DECREF(result);
    return PyErr_NoMemory();
  }
  fa_decode::planner::ClassifierSchemaSnapshotView snapshot{
      {ordinary_tokens.data<std::uint32_t>(),
       ordinary_tokens.size<std::uint32_t>()},
      {defaults.data<std::uint32_t>(), partition_count},
      {partition_offsets.data<std::uint32_t>(), partition_count + 1},
      {override_outcomes.data<std::uint32_t>(), override_count},
      {membership_offsets.data<std::uint32_t>(), membership_offsets.size<std::uint32_t>()},
      {membership_tokens.data<std::uint8_t>(),
       membership_tokens.size<std::uint8_t>()}};
  if (row_ids_object != Py_None)
    snapshot.membership_row_ids = {row_ids.data<std::uint32_t>(), row_ids.size<std::uint32_t>()};
  const fa_decode::planner::ClassifierRowsInput input{
      {tokens.data<std::uint32_t>(), token_count},
      {special_tokens.data<std::uint32_t>(), special_count},
      {default_labels.data<std::int32_t>(), partition_count},
      {override_labels.data<std::int32_t>(), override_count},
      {group_offsets.data<std::int64_t>(), total_label_count + 1},
      {group_ids.data<std::int32_t>(), group_ids.size<std::int32_t>()},
      ordinary_label_count, group_count};
  fa_decode::planner::ClassifierRowsOutput output{
      {rows, token_count * row_bytes},
      {base_row.data(), base_row.size()},
      {base_group_counts.data(), base_group_counts.size()},
      {group_deltas.data(), group_deltas.size()},
      {group_delta_stamps.data(), group_delta_stamps.size()},
      {touched_groups.data(), touched_groups.size()}};
  fa_decode::planner::Status status = fa_decode::planner::Status::kInvalidInput;
  const bool completed = RunWithoutGil(
      [&] {
        status = fa_decode::planner::ClassifyPackedGroupRows(snapshot, input, &output);
      },
      "native packed group-row classification failed");
  if (!completed || status != fa_decode::planner::Status::kOk) {
    Py_DECREF(result);
    if (completed)
      PyErr_Format(PyExc_ValueError,
                   "native classifier rows rejected input with status %u",
                   static_cast<unsigned>(status));
    return nullptr;
  }
  return result;
}

template <typename T>
void CopyBuffer(const ContiguousBuffer& source, std::vector<T>* target) {
  if (source.size<T>() == 0) {
    target->clear();
  } else {
    target->assign(source.data<T>(), source.data<T>() + source.size<T>());
  }
}

PyObject* CreateRerootableSchemaSnapshot(PyObject*, PyObject* args) {
  PyObject* topology_object = nullptr;
  PyObject* classifier_object = nullptr;
  PyObject* program_object = nullptr;
  PyObject* reduction_object = nullptr;
  PyObject* weighted_object = nullptr;
  PyObject* runtime_object = nullptr;
  PyObject* kernel_object = nullptr;
  PyObject* execution_object = nullptr;
  if (!PyArg_ParseTuple(args, "OOOO|OOOO", &topology_object, &classifier_object,
                        &program_object, &reduction_object, &weighted_object, &runtime_object, &kernel_object, &execution_object))
    return nullptr;
  if (!PyTuple_Check(topology_object) || PyTuple_GET_SIZE(topology_object) != 18) {
    PyErr_SetString(PyExc_ValueError,
                    "rerootable topology must contain exactly 18 columns");
    return nullptr;
  }
  // The cold compiler can pass its immutable membership bytes directly.
  // Only small metadata columns are copied; the argument tuple owns the bytes
  // until this synchronous transaction (including GIL release) has completed.
  ClassifierSchemaSnapshot borrowed_classifier;
  std::array<ContiguousBuffer, 5> classifier_columns;
  ContiguousBuffer classifier_row_ids;
  const std::uint8_t* borrowed_memberships = nullptr;
  std::size_t borrowed_membership_bytes = 0;
  if (PyTuple_Check(classifier_object)) {
    if ((PyTuple_GET_SIZE(classifier_object) != 6 && PyTuple_GET_SIZE(classifier_object) != 7) ||
        !PyBytes_Check(PyTuple_GET_ITEM(classifier_object, 5))) {
      PyErr_SetString(PyExc_ValueError, "classifier columns require immutable membership bytes");
      return nullptr;
    }
    for (std::size_t i = 0; i < classifier_columns.size(); ++i)
      if (!classifier_columns[i].Load(PyTuple_GET_ITEM(classifier_object, i),
                                      "classifier column", 4)) return nullptr;
    const bool has_row_ids = PyTuple_GET_SIZE(classifier_object) == 7 &&
        PyTuple_GET_ITEM(classifier_object, 6) != Py_None;
    if (has_row_ids && !classifier_row_ids.Load(PyTuple_GET_ITEM(classifier_object, 6),
                                               "membership_row_ids", 4)) return nullptr;
    try {
      CopyBuffer(classifier_columns[0], &borrowed_classifier.ordinary_token_ids);
      CopyBuffer(classifier_columns[1], &borrowed_classifier.partition_defaults);
      CopyBuffer(classifier_columns[2], &borrowed_classifier.partition_override_offsets);
      CopyBuffer(classifier_columns[3], &borrowed_classifier.override_outcomes);
      CopyBuffer(classifier_columns[4], &borrowed_classifier.membership_offsets);
      if (has_row_ids) CopyBuffer(classifier_row_ids, &borrowed_classifier.membership_row_ids);
    } catch (const std::bad_alloc&) { return PyErr_NoMemory(); }
    auto* payload = PyTuple_GET_ITEM(classifier_object, 5);
    borrowed_memberships = reinterpret_cast<const std::uint8_t*>(PyBytes_AS_STRING(payload));
    borrowed_membership_bytes = static_cast<std::size_t>(PyBytes_GET_SIZE(payload));
    auto view = borrowed_classifier.View();
    view.membership_tokens_u32be = {borrowed_memberships, borrowed_membership_bytes};
    bool valid = false;
    if (!RunWithoutGil([&] {
          valid = fa_decode::planner::ValidateSnapshot(view) == fa_decode::planner::Status::kOk;
          if (valid) borrowed_classifier.max_labels_per_partition =
              fa_decode::planner::MaxClassifierLabelsPerPartition(view);
        }, "classifier input validation failed")) return nullptr;
    if (!valid) {
      PyErr_SetString(PyExc_ValueError, "invalid classifier schema snapshot");
      return nullptr;
    }
  } else {
    PyErr_SetString(PyExc_TypeError, "classifier snapshot must be an immutable column tuple");
    return nullptr;
  }
  constexpr std::array<std::size_t, 18> widths{
      4, 4, 4, 1, 4, 4, 4, 4, 4, 4, 4, 4, 4, 1, 4, 1, 4, 4};
  constexpr std::array<const char*, 18> names{
      "row_offsets",          "transition_targets",
      "transition_effects",  "productivity_modes",
      "productivity_effects", "spec_field_counts",
      "spec_required_masks", "registry_specs",
      "registry_masks",      "registry_parents",
      "registry_depths",     "effect_step_offsets",
      "step_program_offsets", "step_commits",
      "program_op_offsets",  "op_kinds",
      "op_specs",            "op_fields"};
  std::array<ContiguousBuffer, 18> columns;
  for (std::size_t index = 0; index < columns.size(); ++index) {
    if (!columns[index].Load(PyTuple_GET_ITEM(topology_object, index),
                             names[index], widths[index]))
      return nullptr;
  }
  if (!PyTuple_Check(program_object) ||
      (PyTuple_GET_SIZE(program_object) != 0 &&
       PyTuple_GET_SIZE(program_object) != 20)) {
    PyErr_SetString(PyExc_ValueError,
                    "rerootable packed program must contain 0 or 20 columns");
    return nullptr;
  }
  constexpr std::array<std::size_t, 20> program_widths{
      4, 4, 4, 4, 4, 4, 1, 8, 8, 8, 8, 8, 8, 4, 1, 4, 4, 1, 1, 1};
  constexpr std::array<const char*, 20> program_names{
      "state_core_ids", "state_continuation_ids", "edge_offsets",
      "edge_target_core_ids", "edge_continuation_program_ids",
      "edge_choice_effect_ids", "continuation_kinds",
      "continuation_source_counts", "continuation_guard_offsets",
      "continuation_guard_words", "continuation_constants",
      "continuation_table_offsets", "continuation_table",
      "choice_op_offsets", "choice_op_kind", "choice_op_spec",
      "choice_op_field", "choice_op_alternative_end", "choice_op_step_end",
      "choice_op_step_commit"};
  std::array<ContiguousBuffer, 20> program_columns;
  if (PyTuple_GET_SIZE(program_object) != 0) {
    for (std::size_t index = 0; index < program_columns.size(); ++index) {
      if (!program_columns[index].Load(PyTuple_GET_ITEM(program_object, index),
                                       program_names[index],
                                       program_widths[index]))
        return nullptr;
    }
  }
  if (!PyTuple_Check(reduction_object) ||
      (PyTuple_GET_SIZE(reduction_object) != 0 &&
       PyTuple_GET_SIZE(reduction_object) != 4 && PyTuple_GET_SIZE(reduction_object) != 10)) {
    PyErr_SetString(PyExc_ValueError,
                    "rerootable reduction base must contain 0, 4 or 10 columns");
    return nullptr;
  }
  constexpr std::array<std::size_t, 10> reduction_widths{8, 4, 8, 4, 8, 4, 8, 8, 4, 8};
  constexpr std::array<const char*, 10> reduction_names{
      "ordinary_label_codes", "all_edge_label_offsets",
      "all_edge_label_ids", "special_token_ids", "sampling_member_offsets", "sampling_member_tokens",
      "sampling_label_membership_ids", "sampling_exclusion_offsets", "sampling_exclusion_positions",
      "sampling_label_exclusion_ids"};
  std::array<ContiguousBuffer, 10> reduction_columns;
  if (PyTuple_GET_SIZE(reduction_object) != 0) {
    for (Py_ssize_t index = 0; index < PyTuple_GET_SIZE(reduction_object); ++index) {
      if (!reduction_columns[index].Load(
              PyTuple_GET_ITEM(reduction_object, index),
              reduction_names[index], reduction_widths[index]))
        return nullptr;
    }
  }
  std::array<ContiguousBuffer, FA_DECODE_WEIGHTED_SCHEMA_COLUMNS> weighted_columns;
  const bool weighted_present = weighted_object != nullptr && weighted_object != Py_None;
  if (weighted_present) {
    if (!PyTuple_Check(weighted_object) || PyTuple_GET_SIZE(weighted_object) != FA_DECODE_WEIGHTED_SCHEMA_COLUMNS) {
      PyErr_SetString(PyExc_ValueError, "weighted universal schema requires 14 columns");
      return nullptr;
    }
    for (std::size_t i = 0; i < weighted_columns.size(); ++i)
      if (!weighted_columns[i].Load(PyTuple_GET_ITEM(weighted_object, i), "weighted schema", 8)) return nullptr;
  }
  std::array<ContiguousBuffer, 6> runtime_columns;
  const bool runtime_present = runtime_object != nullptr && runtime_object != Py_None;
  bool replay_present = false;
  if (runtime_present) {
    if (!PyTuple_Check(runtime_object) || (PyTuple_GET_SIZE(runtime_object) != 4 && PyTuple_GET_SIZE(runtime_object) != 6)) {
      PyErr_SetString(PyExc_ValueError, "runtime schema requires metadata and semantic columns");
      return nullptr;
    }
    replay_present = PyTuple_GET_SIZE(runtime_object) == 6;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(runtime_object); ++i)
      if (!runtime_columns[i].Load(PyTuple_GET_ITEM(runtime_object, i), "runtime metadata", i == 3 ? 1 : 4)) return nullptr;
  }
  std::array<ContiguousBuffer, 11> kernel_columns;
  const bool kernel_present = kernel_object && kernel_object != Py_None;
  if (kernel_present) {
    if (!PyTuple_Check(kernel_object) || PyTuple_GET_SIZE(kernel_object) != 11) {
      PyErr_SetString(PyExc_ValueError, "native kernel recipe requires eleven columns"); return nullptr;
    }
    for (std::size_t i = 0; i < 11; ++i)
      if (!kernel_columns[i].Load(PyTuple_GET_ITEM(kernel_object, i), "kernel recipe", i < 9 ? 4 : 1)) return nullptr;
  }
  auto capsule = std::make_unique<RerootableSchemaSnapshotCapsule>();
#ifdef FA_DECODE_PROFILE_SCHEMA_SNAPSHOT
  auto schema_time = std::chrono::steady_clock::now();
  auto schema_mark = [&](const char* phase) {
    const auto now = std::chrono::steady_clock::now();
    std::fprintf(stderr, "SCHEMA_SNAPSHOT %s %.6f ms\n", phase,
        std::chrono::duration<double, std::milli>(now - schema_time).count());
    schema_time = now;
  };
#else
  const auto schema_mark = [](const char*) {};
#endif
  std::array<ContiguousBuffer, 40> execution_columns;
  const bool execution_present = execution_object && execution_object != Py_None;
  if (execution_present) {
    if (!PyTuple_Check(execution_object) || PyTuple_GET_SIZE(execution_object) != 40) {
      PyErr_SetString(PyExc_ValueError, "native execution schema requires 40 columns"); return nullptr;
    }
    for (std::size_t i = 0; i < execution_columns.size(); ++i) {
      const std::size_t width = i == 20 || i == 32 || i == 34 || i == 35 ? 4 :
          i == 33 || (i >= 36 && i <= 38) ? 1 : 8;
      if (!execution_columns[i].Load(PyTuple_GET_ITEM(execution_object, i), "execution schema", width)) return nullptr;
    }
    if (execution_columns[31].size<std::int64_t>() != 8) {
      PyErr_SetString(PyExc_ValueError, "native execution scalar layout changed"); return nullptr;
    }
  }
  bool classifier_inverse_valid = true;
  try {
    capsule->value =
        std::make_shared<fa_decode::planner_service::RerootableSchemaSnapshot>();
    auto& value = *capsule->value;
    if (execution_present && !RunWithoutGil([&] {
      for (std::size_t i = 0; i < execution_columns.size(); ++i)
        CopyBuffer(execution_columns[i], &value.execution_columns[i]);
    }, "native execution schema publication failed")) return nullptr;
    if (kernel_present) {
      if (!RunWithoutGil([&] {
        for (std::size_t i = 0; i < 9; ++i) CopyBuffer(kernel_columns[i], &value.kernel_columns[i]);
        CopyBuffer(kernel_columns[9], &value.kernel_label_kinds);
        CopyBuffer(kernel_columns[10], &value.semantic_text);
      }, "native kernel recipe publication failed")) return nullptr;
    }
    value.has_weighted_metadata = weighted_present;
    if (weighted_present)
      for (std::size_t i = 0; i < weighted_columns.size(); ++i)
        CopyBuffer(weighted_columns[i], &value.weighted_columns[i]);
    CopyBuffer(columns[0], &value.row_offsets);
    CopyBuffer(columns[1], &value.transition_targets);
    CopyBuffer(columns[2], &value.transition_effects);
    CopyBuffer(columns[3], &value.productivity_modes);
    CopyBuffer(columns[4], &value.productivity_effects);
    CopyBuffer(columns[5], &value.spec_field_counts);
    CopyBuffer(columns[6], &value.spec_required_masks);
    CopyBuffer(columns[7], &value.registry_specs);
    CopyBuffer(columns[8], &value.registry_masks);
    CopyBuffer(columns[9], &value.registry_parents);
    CopyBuffer(columns[10], &value.registry_depths);
    CopyBuffer(columns[11], &value.effect_step_offsets);
    CopyBuffer(columns[12], &value.step_program_offsets);
    CopyBuffer(columns[13], &value.step_commits);
    CopyBuffer(columns[14], &value.program_op_offsets);
    CopyBuffer(columns[15], &value.op_kinds);
    CopyBuffer(columns[16], &value.op_specs);
    CopyBuffer(columns[17], &value.op_fields);
    // Transfer the validated, transaction-owned metadata to its final owner.
    value.ordinary_token_ids = std::move(borrowed_classifier.ordinary_token_ids);
    value.partition_defaults = std::move(borrowed_classifier.partition_defaults);
    value.partition_override_offsets = std::move(borrowed_classifier.partition_override_offsets);
    value.override_outcomes = std::move(borrowed_classifier.override_outcomes);
    // The argument tuple owns the immutable membership bytes through the GIL
    // release below. They are construction input, not retained class storage.
    const auto& membership_offsets = borrowed_classifier.membership_offsets;
    const auto& membership_row_ids = borrowed_classifier.membership_row_ids;
    const auto* membership_tokens = borrowed_memberships;
    value.max_labels_per_partition = borrowed_classifier.max_labels_per_partition;
    schema_mark("column_copies");
    // All classifier inputs are owned immutable C++ vectors. The large
    // universal index construction must not monopolize Python's GIL; no
    // PyObject, input Py_buffer or CUDA access occurs inside this section.
    const bool indexed = RunWithoutGil([&] {
    // A tokenizer universe is normally a dense bounded integer domain.
    // Memberships can repeat the same tokens across thousands of partitions;
    // binary-searching the ordinary universe for every occurrence dominates
    // admission. Build one SCHEMA-construction scratch inverse, not a cached
    // per-request table. Sparse/unbounded token domains keep exact lookup.
    constexpr std::uint32_t kMissingToken = UINT32_MAX;
    constexpr std::size_t kTokenIndexMaxEntries = 4 * 1024 * 1024;
    std::vector<std::uint32_t> token_positions;
    if (!value.ordinary_token_ids.empty() &&
        value.ordinary_token_ids.back() < kTokenIndexMaxEntries &&
        static_cast<std::size_t>(value.ordinary_token_ids.back()) / 8 <=
            value.ordinary_token_ids.size()) {
      token_positions.assign(
          static_cast<std::size_t>(value.ordinary_token_ids.back()) + 1,
          kMissingToken);
      for (std::size_t i = 0; i < value.ordinary_token_ids.size(); ++i)
        token_positions[value.ordinary_token_ids[i]] = static_cast<std::uint32_t>(i);
    }
    const auto token_position = [&](std::uint32_t token) -> std::size_t {
      if (!token_positions.empty())
        return token < token_positions.size() ? token_positions[token] : kMissingToken;
      const auto found = std::lower_bound(value.ordinary_token_ids.begin(),
                                          value.ordinary_token_ids.end(), token);
      return found != value.ordinary_token_ids.end() && *found == token
          ? static_cast<std::size_t>(found - value.ordinary_token_ids.begin())
          : kMissingToken;
    };
    value.override_partition_ids.resize(value.override_outcomes.size());
    for (std::size_t partition = 0;
         partition < value.partition_defaults.size(); ++partition) {
      for (std::uint32_t override_index =
               value.partition_override_offsets[partition];
           override_index < value.partition_override_offsets[partition + 1];
           ++override_index) {
        value.override_partition_ids[override_index] =
            static_cast<std::uint32_t>(partition);
      }
    }
    // Build shared signature prefixes directly from the partition memberships.
    // No expanded token->override CSR, count pass, or vector-key tree lookup.
    // Node zero is the default signature. Each (prefix, override) is interned
    // once; nodes encode exact sequences, not probabilistic fingerprints.
    struct SignatureNode {
      std::uint32_t parent, override_id;
      // Prefix IDs are already dense. A generation-stamped child slot avoids
      // rebuilding a hash table (and allocating its nodes) for each override.
      std::uint32_t child_override = UINT32_MAX, child_id = 0;
    };
    // Repeated membership rows describe the same token subsets regardless of
    // which partition uses them. Split tokens by unique row incidence once,
    // then interpret overrides on these equivalence classes. This avoids
    // expanding a shared 100K-token row again for every parser state.
    std::vector<std::uint32_t> equivalence_by_token;
    std::vector<std::vector<std::uint32_t>> classes_by_row;
    std::size_t working_count = value.ordinary_token_ids.size();
    if (!membership_row_ids.empty() &&
        value.override_outcomes.size() > 2 * membership_offsets.size()) {
      const auto row_count = membership_offsets.size() - 1;
      std::vector<std::uint8_t> used(row_count, 0);
      for (auto row : membership_row_ids) used[row] = 1;
      std::vector<SignatureNode> row_nodes{{0, 0}};
      std::vector<std::uint32_t> token_rows(working_count, 0), last_row(working_count, UINT32_MAX);
      for (std::size_t row = 0; row < row_count; ++row) {
        if (!used[row]) continue;
        for (auto member = membership_offsets[row]; member < membership_offsets[row + 1]; ++member) {
          const auto token = fa_decode::planner::ReadBigEndianU32(membership_tokens + 4 * member);
          const auto ordinal = token_position(token);
          if (ordinal == kMissingToken) { classifier_inverse_valid = false; return; }
          if (last_row[ordinal] == row) continue;
          last_row[ordinal] = static_cast<std::uint32_t>(row);
          auto prefix = token_rows[ordinal];
          if (row_nodes[prefix].child_override != row) {
            if (row_nodes.size() >= UINT32_MAX) throw std::overflow_error("too many classifier row prefixes");
            row_nodes[prefix].child_override = static_cast<std::uint32_t>(row);
            row_nodes[prefix].child_id = static_cast<std::uint32_t>(row_nodes.size());
            row_nodes.push_back({prefix, static_cast<std::uint32_t>(row)});
          }
          token_rows[ordinal] = row_nodes[prefix].child_id;
        }
      }
      std::vector<std::uint32_t> row_classes(row_nodes.size(), UINT32_MAX);
      equivalence_by_token.resize(working_count);
      classes_by_row.resize(row_count);
      working_count = 0;
      for (std::size_t token = 0; token < token_rows.size(); ++token) {
        auto node = token_rows[token];
        auto& id = row_classes[node];
        if (id == UINT32_MAX) {
          id = static_cast<std::uint32_t>(working_count++);
          for (auto cursor = node; cursor; cursor = row_nodes[cursor].parent)
            classes_by_row[row_nodes[cursor].override_id].push_back(id);
        }
        equivalence_by_token[token] = id;
      }
    }
    std::vector<SignatureNode> nodes{{0, 0}};
    std::vector<std::uint32_t> token_nodes(working_count, 0);
    std::vector<std::uint32_t> last_partition(working_count, UINT32_MAX);
    for (std::size_t override_index = 0;
         override_index < value.override_outcomes.size(); ++override_index) {
      const auto partition = value.override_partition_ids[override_index];
      const auto row = membership_row_ids.empty() ? override_index : membership_row_ids[override_index];
      const bool grouped = !classes_by_row.empty();
      const auto begin = grouped ? 0 : membership_offsets[row];
      const auto end = grouped ? classes_by_row[row].size() : membership_offsets[row + 1];
      for (std::size_t member = begin; member < end; ++member) {
        const auto token_index = grouped ? classes_by_row[row][member] :
            token_position(fa_decode::planner::ReadBigEndianU32(membership_tokens + 4 * member));
        if (token_index == kMissingToken) { classifier_inverse_valid = false; break; }
        if (last_partition[token_index] == partition) continue; // exact first-wins
        last_partition[token_index] = partition;
        const auto prefix = token_nodes[token_index];
        if (nodes[prefix].child_override != override_index) {
          if (nodes.size() >= UINT32_MAX) { classifier_inverse_valid = false; break; }
          const auto id = static_cast<std::uint32_t>(nodes.size());
          nodes[prefix].child_override = static_cast<std::uint32_t>(override_index);
          nodes[prefix].child_id = id;
          nodes.push_back({prefix, static_cast<std::uint32_t>(override_index)});
        }
        token_nodes[token_index] = nodes[prefix].child_id;
      }
      if (!classifier_inverse_valid) break;
    }
    if (classifier_inverse_valid) {
      std::vector<std::uint32_t> node_classes(nodes.size(), 0);
      node_classes[0] = 1;
      std::uint32_t class_count = 1;
      value.class_override_offsets.assign(3, 0);
      value.ordinary_class_ids.resize(value.ordinary_token_ids.size());
      std::vector<std::uint32_t> signature;
      for (std::size_t token_index = 0; token_index < value.ordinary_class_ids.size(); ++token_index) {
        const auto node = token_nodes[equivalence_by_token.empty() ? token_index : equivalence_by_token[token_index]];
        auto& class_id = node_classes[node];
        if (class_id == 0) {
          signature.clear();
          for (auto cursor = node; cursor != 0; cursor = nodes[cursor].parent)
            signature.push_back(nodes[cursor].override_id);
          if (class_count >= UINT32_MAX - 1 ||
              signature.size() > UINT32_MAX - value.class_override_ids.size()) {
            classifier_inverse_valid = false;
            break;
          }
          class_id = ++class_count; // same first-token encounter IDs as before
          value.class_override_ids.insert(value.class_override_ids.end(),
                                           signature.rbegin(), signature.rend());
          value.class_override_offsets.push_back(
              static_cast<std::uint32_t>(value.class_override_ids.size()));
        }
        value.ordinary_class_ids[token_index] = class_id;
      }
      if (classifier_inverse_valid) {
        value.class_token_offsets.assign(static_cast<std::size_t>(class_count) + 2, 0);
        for (auto class_id : value.ordinary_class_ids)
          ++value.class_token_offsets[class_id + 1];
        std::partial_sum(value.class_token_offsets.begin(), value.class_token_offsets.end(),
                         value.class_token_offsets.begin());
        value.class_token_indices.resize(value.ordinary_class_ids.size());
        auto cursors = value.class_token_offsets;
        for (std::size_t i = 0; i < value.ordinary_class_ids.size(); ++i)
          value.class_token_indices[cursors[value.ordinary_class_ids[i]]++] =
              static_cast<std::uint32_t>(i);
      }
    }
    }, "native schema signature construction failed");
    if (!indexed) return nullptr;
    if (PyTuple_GET_SIZE(program_object) != 0) {
      schema_mark("class_token_index");
      CopyBuffer(program_columns[0], &value.state_core_ids);
      CopyBuffer(program_columns[1], &value.state_continuation_ids);
      CopyBuffer(program_columns[2], &value.edge_offsets);
      CopyBuffer(program_columns[3], &value.edge_target_core_ids);
      CopyBuffer(program_columns[4], &value.edge_continuation_program_ids);
      CopyBuffer(program_columns[5], &value.edge_choice_effect_ids);
      CopyBuffer(program_columns[6], &value.continuation_kinds);
      CopyBuffer(program_columns[7], &value.continuation_source_counts);
      CopyBuffer(program_columns[8], &value.continuation_guard_offsets);
      CopyBuffer(program_columns[9], &value.continuation_guard_words);
      CopyBuffer(program_columns[10], &value.continuation_constants);
      CopyBuffer(program_columns[11], &value.continuation_table_offsets);
      CopyBuffer(program_columns[12], &value.continuation_table);
      std::vector<std::uint8_t> choice_op_kinds;
      std::vector<std::uint32_t> choice_op_specs;
      std::vector<std::int32_t> choice_op_fields;
      // Boundary columns are read once while holding the GIL and their buffer
      // exports. Only normalized output survives this transaction.
      const auto* choice_op_offsets = program_columns[13].data<std::uint32_t>();
      const auto choice_offset_count = program_columns[13].size<std::uint32_t>();
      const auto* alternative_ends = program_columns[17].data<std::uint8_t>();
      const auto* step_ends = program_columns[18].data<std::uint8_t>();
      const auto* step_commits = program_columns[19].data<std::uint8_t>();
      CopyBuffer(program_columns[14], &choice_op_kinds);
      CopyBuffer(program_columns[15], &choice_op_specs);
      CopyBuffer(program_columns[16], &choice_op_fields);
      const std::size_t op_count = choice_op_kinds.size();
      bool packed_choice_valid =
          choice_offset_count != 0 && choice_op_offsets[0] == 0 &&
          choice_op_offsets[choice_offset_count - 1] == op_count &&
          choice_op_specs.size() == op_count &&
          choice_op_fields.size() == op_count &&
          program_columns[17].size<std::uint8_t>() == op_count &&
          program_columns[18].size<std::uint8_t>() == op_count &&
          program_columns[19].size<std::uint8_t>() == op_count &&
          std::is_sorted(choice_op_offsets, choice_op_offsets + choice_offset_count);
      value.packed_choice_effect_step_offsets.assign(1, 0);
      value.packed_choice_step_program_offsets.assign(1, 0);
      value.packed_choice_program_op_offsets.assign(1, 0);
      value.packed_choice_op_kinds = std::move(choice_op_kinds);
      value.packed_choice_op_specs = std::move(choice_op_specs);
      value.packed_choice_op_fields = std::move(choice_op_fields);
      for (std::size_t effect = 0;
           packed_choice_valid && effect + 1 < choice_offset_count;
           ++effect) {
        const std::uint32_t begin = choice_op_offsets[effect];
        const std::uint32_t end = choice_op_offsets[effect + 1];
        for (std::uint32_t op = begin; op < end; ++op) {
          const bool alternative_end = alternative_ends[op] != 0;
          const bool step_end = step_ends[op] != 0;
          const bool step_commit = step_commits[op] != 0;
          if (step_end && !alternative_end) packed_choice_valid = false;
          if (step_commit && !step_end) packed_choice_valid = false;
          if (alternative_end) {
            value.packed_choice_program_op_offsets.push_back(op + 1);
          }
          if (step_end) {
            value.packed_choice_step_program_offsets.push_back(
                static_cast<std::uint32_t>(
                    value.packed_choice_program_op_offsets.size() - 1));
            value.packed_choice_step_commits.push_back(step_commit ? 1 : 0);
          }
        }
        if (begin != end &&
            (alternative_ends[end - 1] == 0 || step_ends[end - 1] == 0))
          packed_choice_valid = false;
        value.packed_choice_effect_step_offsets.push_back(
            static_cast<std::uint32_t>(
                value.packed_choice_step_commits.size()));
      }
      if (!packed_choice_valid) {
        PyErr_SetString(PyExc_ValueError,
                        "invalid packed choice-program boundary columns");
        return nullptr;
      }
    }
    if (PyTuple_GET_SIZE(reduction_object) != 0) {
      CopyBuffer(reduction_columns[0], &value.ordinary_label_codes);
      CopyBuffer(reduction_columns[1], &value.all_edge_label_offsets);
      CopyBuffer(reduction_columns[2], &value.all_edge_label_ids);
      CopyBuffer(reduction_columns[3], &value.special_token_ids);
      if (PyTuple_GET_SIZE(reduction_object) == 10) {
        CopyBuffer(reduction_columns[4], &value.sampling_member_offsets);
        CopyBuffer(reduction_columns[5], &value.sampling_member_tokens);
        CopyBuffer(reduction_columns[6], &value.sampling_label_membership_ids);
        CopyBuffer(reduction_columns[7], &value.sampling_exclusion_offsets);
        CopyBuffer(reduction_columns[8], &value.sampling_exclusion_positions);
        CopyBuffer(reduction_columns[9], &value.sampling_label_exclusion_ids);
        value.has_sampling_labels = true;
      }
    }
  } catch (const std::bad_alloc&) {
    return PyErr_NoMemory();
  }
  if (runtime_present) {
    bool valid = true;
    if (!RunWithoutGil([&] {
      auto& v = *capsule->value;
      CopyBuffer(runtime_columns[0], &v.runtime_metadata);
      if (replay_present) {
        CopyBuffer(runtime_columns[1], &v.replay_semantics[0]);
        CopyBuffer(runtime_columns[2], &v.replay_semantics[1]);
        CopyBuffer(runtime_columns[4], &v.replay_semantics[2]);
        CopyBuffer(runtime_columns[5], &v.replay_semantics[3]);
        CopyBuffer(runtime_columns[3], &v.semantic_enum_flags);
      }
      const auto offsets = runtime_columns[1].data<std::uint32_t>();
      const auto ids = runtime_columns[2].data<std::uint32_t>();
      const auto enums = runtime_columns[3].data<std::uint8_t>();
      const auto offset_count = runtime_columns[1].size<std::uint32_t>();
      const auto event_count = runtime_columns[2].size<std::uint32_t>();
      const auto choice_count = runtime_columns[3].size<std::uint8_t>();
      if (v.edge_offsets.empty() || v.runtime_metadata.size() != v.edge_offsets.size() + 3 ||
          offset_count != v.edge_target_core_ids.size() + 1 || offsets[0] != 0 ||
          offsets[offset_count - 1] != event_count || !std::is_sorted(offsets, offsets + offset_count)) {
        valid = false; return;
      }
      for (std::size_t i = 0; i < choice_count; ++i) if (enums[i] > 1) { valid = false; return; }
      for (std::size_t i = 0; i < event_count; ++i) if (ids[i] >= choice_count) { valid = false; return; }
      v.scalar_edge_flags.resize(2 * v.edge_target_core_ids.size());
      for (std::size_t core = 0; core + 1 < v.edge_offsets.size(); ++core) {
        const auto end = v.edge_offsets[core + 1];
        if (end > v.edge_target_core_ids.size() || end < v.edge_offsets[core]) { valid = false; return; }
        for (auto edge = v.edge_offsets[core]; edge < end; ++edge) {
          v.scalar_edge_flags[2 * edge] = (v.runtime_metadata[4 + core] & 2) != 0;
          bool has_enum = false;
          for (auto event = offsets[edge]; event < offsets[edge + 1]; ++event) has_enum |= enums[ids[event]] != 0;
          v.scalar_edge_flags[2 * edge + 1] = has_enum;
        }
      }
    }, "native runtime metadata preparation failed")) return nullptr;
    if (!valid) { PyErr_SetString(PyExc_ValueError, "invalid runtime semantic metadata"); return nullptr; }
  }
  if (!classifier_inverse_valid) {
    PyErr_SetString(PyExc_ValueError,
                    "classifier membership exceeds ordinary token universe");
    return nullptr;
  }
  schema_mark("remaining_columns");
  // Validate the final class-only representation, not the temporary inverse
  // CSR that no consumer will receive. Bounds/universe checks on source
  // memberships already ran at classifier construction and index creation.
  capsule->discarded_column_capacity_bytes =
      4 * (capsule->value->token_override_offsets.capacity() +
           capsule->value->token_override_ids.capacity());
  std::vector<std::uint32_t>().swap(capsule->value->token_override_offsets);
  std::vector<std::uint32_t>().swap(capsule->value->token_override_ids);
  bool snapshot_valid = false;
  if (!RunWithoutGil([&] {
        snapshot_valid = capsule->value->Validate();
        if (snapshot_valid) {
          capsule->value->ShareExclusions(capsule->value);
          capsule->value->BuildSupportPredicates();
          capsule->value->BuildApplicationTemplates();
          capsule->value->BuildCoreLabelIndex();
        }
      },
                     "native schema validation failed")) return nullptr;
  if (!snapshot_valid) {
    PyErr_SetString(PyExc_ValueError,
                    "invalid unified rerootable schema snapshot");
    return nullptr;
  }
  schema_mark("validate");
  PyObject* result = PyCapsule_New(capsule.get(),
                                   kRerootableSchemaSnapshotCapsuleName,
                                   DestroyRerootableSchemaSnapshot);
  if (result != nullptr) capsule.release();
  return result;
}

PyObject* RerootableSchemaSnapshotInfo(PyObject*, PyObject* args) {
  PyObject* object = nullptr;
  if (!PyArg_ParseTuple(args, "O", &object)) return nullptr;
  auto* capsule = GetRerootableSchemaSnapshot(object);
  if (capsule == nullptr) return nullptr;
  const auto& value = *capsule->value;
  return Py_BuildValue("{s:n,s:n,s:n,s:n,s:n,s:n,s:n,s:n,s:n,s:n,s:K,s:n,s:n,s:n,s:n,s:n,s:n,s:n,s:n,s:n,s:d,s:n,s:d,s:n,s:d}", "row_count",
                       static_cast<Py_ssize_t>(value.row_offsets.size() - 1),
                       "transition_count",
                       static_cast<Py_ssize_t>(value.transition_targets.size()),
                       "initial_registry_count",
                       static_cast<Py_ssize_t>(value.registry_specs.size()),
                       "partition_count",
                       static_cast<Py_ssize_t>(value.partition_defaults.size()),
                       "signature_class_count",
                       static_cast<Py_ssize_t>(
                           value.class_override_offsets.empty()
                               ? 0
                               : value.class_override_offsets.size() - 1),
                       "signature_override_event_count",
                       static_cast<Py_ssize_t>(value.class_override_ids.size()),
                       "max_partition_label_count",
                       static_cast<Py_ssize_t>(value.max_labels_per_partition),
                       "resident_bytes",
                       static_cast<Py_ssize_t>(value.ResidentBytes()),
                       "allocated_column_bytes",
                       static_cast<Py_ssize_t>(value.ResidentBytes(true)),
                       "discarded_column_capacity_bytes",
                       static_cast<Py_ssize_t>(capsule->discarded_column_capacity_bytes),
                       "exclusion_dictionary_identity",
                       static_cast<unsigned long long>(value.exclusion_dictionary ? value.exclusion_dictionary->identity : 0),
                       "shared_exclusion_bytes",
                       static_cast<Py_ssize_t>(value.exclusion_dictionary ? value.exclusion_dictionary->ResidentBytes(true) : 0),
                       "shared_exclusion_payload_bytes",
                       static_cast<Py_ssize_t>(value.ExclusionPositions().size() * 4),
                       "support_predicate_count", static_cast<Py_ssize_t>(value.HasSupportPredicates() ? value.support_geometry[1] : 0),
                       "support_predicate_bytes", static_cast<Py_ssize_t>(value.support_rows.size()),
                       "support_edge_map_bytes", static_cast<Py_ssize_t>(value.edge_predicate_ids.size() * 4),
                       "support_class_map_bytes", static_cast<Py_ssize_t>(value.support_class_ids.size() * 4),
                       "support_class_count", static_cast<Py_ssize_t>(value.HasSupportPredicates() ? value.support_geometry[0] : 0),
                       "application_template_entries", static_cast<Py_ssize_t>(value.application_template_targets.size()),
                       "application_template_bytes", static_cast<Py_ssize_t>(value.application_template_targets.size() * 4 +
                           value.application_core_rows.size() * 4 + value.application_template_offsets.size() * 8),
                       "application_template_build_ms", value.application_template_build_ns / 1e6,
                       "core_label_index_bytes", static_cast<Py_ssize_t>(value.core_label_word_offsets.size() * 8 +
                           value.core_label_word_indices.size() * 4 + value.core_label_word_bits.size() * 8),
                       "core_label_index_build_ms", value.core_label_index_build_ns / 1e6,
                       "application_effect_index_bytes", static_cast<Py_ssize_t>((value.application_effect_offsets.capacity() +
                           value.application_effect_ids.capacity()) * sizeof(std::uint32_t)),
                       "application_effect_index_build_ms", value.application_effect_index_build_ns / 1e6);
}

bool UniversalRegistry(const fa_decode::planner_service::RerootableSchemaSnapshot& v) {
  return v.registry_specs.size() == 1 && v.registry_masks.size() == 1 &&
      v.registry_parents.size() == 1 && v.registry_depths.size() == 1 &&
      v.registry_specs[0] == 0 && v.registry_masks[0] == 0 &&
      v.registry_parents[0] == 0 && v.registry_depths[0] == 0;
}

PyObject* SchemaSnapshotOwnedBytes(PyObject*, PyObject* object) {
  if (!PyCapsule_IsValid(object, kRerootableSchemaSnapshotCapsuleName)) Py_RETURN_NONE;
  const auto* capsule = GetRerootableSchemaSnapshot(object);
  const auto& value = *capsule->value;
  // Requested owned allocation sizes, excluding allocator/control-block
  // bookkeeping. ResidentBytes already includes the max-label scalar.
  return PyLong_FromSize_t(sizeof(*capsule) + sizeof(value) +
      value.ResidentBytes(true) - sizeof(value.max_labels_per_partition) +
      (value.exclusion_dictionary ? value.exclusion_dictionary->ResidentBytes(true) : 0));
}

// For graph accounting, expose physical shared allocation identity separately
// from the snapshot's exclusive allocation. Do not hide SERVICE memory merely
// by subtracting it from each schema's bill.
PyObject* SchemaSnapshotAllocationParts(PyObject*, PyObject* object) {
  if (!PyCapsule_IsValid(object, kRerootableSchemaSnapshotCapsuleName)) Py_RETURN_NONE;
  const auto* capsule = GetRerootableSchemaSnapshot(object);
  const auto& v = *capsule->value;
  const auto owned = sizeof(*capsule) + sizeof(v) + v.ResidentBytes(true) - sizeof(v.max_labels_per_partition);
  return Py_BuildValue("(nKn)", static_cast<Py_ssize_t>(owned),
      static_cast<unsigned long long>(v.exclusion_dictionary ? v.exclusion_dictionary->identity : 0),
      static_cast<Py_ssize_t>(v.exclusion_dictionary ? v.exclusion_dictionary->ResidentBytes(true) : 0));
}

// Read-only compatibility view of native-owned columns. Holding the capsule
// keeps the immutable vector alive; Python owns no second data allocation.
// Expose the owner to the existing resident walker so shared bytes count once.
struct SchemaColumnOwner {
  PyObject_HEAD
  PyObject* owner;
  void* data;
  Py_ssize_t size;
};

int SchemaColumnGetBuffer(PyObject* object, Py_buffer* view, int flags) {
  auto* column = reinterpret_cast<SchemaColumnOwner*>(object);
  return PyBuffer_FillInfo(view, object, column->data, column->size, 1, flags);
}

void SchemaColumnDealloc(PyObject* object) {
  auto* column = reinterpret_cast<SchemaColumnOwner*>(object);
  Py_XDECREF(column->owner);
  auto* type = Py_TYPE(object);
  type->tp_free(object);
  Py_DECREF(type);
}

PyMemberDef kSchemaColumnMembers[] = {
    {"_schema_owner", T_OBJECT_EX, offsetof(SchemaColumnOwner, owner), READONLY,
     "Immutable native owner retained by this zero-copy view."},
    {nullptr, 0, 0, 0, nullptr},
};

PyType_Slot kSchemaColumnSlots[] = {
    {Py_tp_dealloc, reinterpret_cast<void*>(SchemaColumnDealloc)},
    {Py_tp_members, kSchemaColumnMembers},
    {Py_bf_getbuffer, reinterpret_cast<void*>(SchemaColumnGetBuffer)},
    {0, nullptr},
};
PyType_Spec kSchemaColumnSpec = {
    "dconstrain._core.native._packed_rows._SchemaColumnOwner", sizeof(SchemaColumnOwner), 0,
    Py_TPFLAGS_DEFAULT | Py_TPFLAGS_DISALLOW_INSTANTIATION, kSchemaColumnSlots,
};

template <typename T>
PyObject* BorrowSchemaColumn(PyObject* module, PyObject* object, const std::vector<T>& values) {
  if (values.size() > static_cast<std::size_t>(PY_SSIZE_T_MAX) / sizeof(T)) {
    PyErr_SetString(PyExc_OverflowError, "native schema column exceeds buffer size");
    return nullptr;
  }
  PyObject* type = PyObject_GetAttrString(module, "_SchemaColumnOwner");
  if (type == nullptr) return nullptr;
  if (!PyType_Check(type) ||
      reinterpret_cast<PyTypeObject*>(type)->tp_dealloc != SchemaColumnDealloc) {
    Py_DECREF(type);
    PyErr_SetString(PyExc_TypeError, "native schema column type changed");
    return nullptr;
  }
  auto* view = reinterpret_cast<SchemaColumnOwner*>(
      PyType_GenericAlloc(reinterpret_cast<PyTypeObject*>(type), 0));
  Py_DECREF(type);
  if (view == nullptr) return nullptr;
  view->owner = Py_NewRef(object);
  // A non-null zero-length exporter prevents NumPy inventing an owning empty
  // allocation and dropping the schema lifetime dependency.
  static std::uint8_t empty_column = 0;
  view->data = values.empty() ? static_cast<void*>(&empty_column)
                              : static_cast<void*>(const_cast<T*>(values.data()));
  view->size = static_cast<Py_ssize_t>(values.size() * sizeof(T));
  return reinterpret_cast<PyObject*>(view);
}

// The schema owns only environment zero. All appended finite-choice frames
// belong to this request and are never installed in the compiler or snapshot.
using SchemaOwner = std::shared_ptr<const fa_decode::planner_service::RerootableSchemaSnapshot>;
struct RequestRegistryColumns {
  std::array<std::vector<std::uint32_t>, 4> columns;
};
struct SchemaRequest {
  SchemaOwner schema;
  std::shared_ptr<const RequestRegistryColumns> registry;
};
constexpr const char* kSchemaRequest = "dconstrain._core.schema_request.v1";
constexpr const char* kRegistryVersion = "dconstrain._core.request_registry_version.v1";

void DestroySchemaRequest(PyObject* object) {
  delete static_cast<SchemaRequest*>(PyCapsule_GetPointer(object, kSchemaRequest));
}
void DestroyRegistryVersion(PyObject* object) {
  delete static_cast<std::shared_ptr<const RequestRegistryColumns>*>(
      PyCapsule_GetPointer(object, kRegistryVersion));
}
SchemaRequest* GetSchemaRequest(PyObject* object) {
  return static_cast<SchemaRequest*>(PyCapsule_GetPointer(object, kSchemaRequest));
}
PyObject* CreateSchemaRequest(PyObject*, PyObject* object) {
  auto* snapshot = GetRerootableSchemaSnapshot(object);
  if (!snapshot) return nullptr;
  try {
    auto request = std::make_unique<SchemaRequest>();
    request->schema = snapshot->value;
    auto registry = std::make_shared<RequestRegistryColumns>();
    registry->columns = {snapshot->value->registry_specs, snapshot->value->registry_masks,
                         snapshot->value->registry_parents, snapshot->value->registry_depths};
    request->registry = std::move(registry);
    auto* result = PyCapsule_New(request.get(), kSchemaRequest, DestroySchemaRequest);
    if (result) request.release();
    return result;
  } catch (const std::bad_alloc&) { return PyErr_NoMemory(); }
}
PyObject* SchemaExecutionColumns(PyObject* module, PyObject* object) {
  auto* capsule = GetRerootableSchemaSnapshot(object);
  if (!capsule) return nullptr;
  const auto& v = *capsule->value;
  if (v.execution_columns[31].empty()) Py_RETURN_NONE;
  auto* result = PyDict_New();
  if (!result) return nullptr;
  bool ok = true;
  const auto put = [&](const char* name, const auto& column) {
    if (!ok) return;
    auto* view = BorrowSchemaColumn(module, object, column);
    if (!view) { ok = false; return; }
    ok = PyDict_SetItemString(result, name, view) == 0;
    Py_DECREF(view);
  };
  constexpr const char* names[] = {"ordinary_label_source_indices", "source_global_label_ids", "ordinary_label_membership_ids", "default_global_label_by_partition", "partition_override_marginal_offsets", "partition_override_marginal_values", "reducer_exclusion_membership_ids_array", "reducer_override_token_counts", "reduction_membership_blocks_by_id", "exclusion_membership_blocks_by_id", "marginal_membership_blocks_by_id", "semantic_edge_counts_by_core", "semantic_event_counts_by_core", "semantic_maximum_events_by_core", "semantic_occurrence_counts_by_core", "semantic_alternative_counts_by_core", "reducer_offsets", "reducer_defaults", "reducer_memberships", "exclusion_offsets", "exclusion_tokens", "marginal_term_offsets", "cancellation_pairs", "controls", "control_offsets", "control_default_groups", "control_default_partitions", "control_error_bits", "reduction_buckets", "exclusion_buckets", "marginal_buckets", "scalars", "choice_op_offsets", "choice_op_kind", "choice_op_spec", "choice_op_field", "choice_op_alternative_end", "choice_op_step_end", "choice_op_step_commit", "ordinary_offsets"};
  for (std::size_t i = 0; i < v.execution_columns.size(); ++i) put(names[i], v.execution_columns[i]);
  put("ordinary_label_codes", v.ordinary_label_codes); put("all_edge_label_ids", v.all_edge_label_ids);
  put("special_token_ids_host", v.special_token_ids);
  put("ordinary_label_exclusion_membership_ids_array", v.sampling_label_exclusion_ids);
  put("ordinary_exclusion_membership_offsets", v.ExclusionOffsets());
  put("ordinary_exclusion_membership_values", v.ExclusionPositions());
  put("exclusion_row_ids", v.execution_exclusion_rows);
  put("ordinary_token_ids", v.ordinary_token_ids); put("ordinary_tokens", v.ordinary_token_ids);
  put("reduction_offsets", v.sampling_member_offsets); put("reduction_tokens", v.sampling_member_tokens);
  put("marginal_offsets", v.weighted_columns[5]); put("marginal_tokens", v.weighted_columns[6]);
  put("marginal_default_labels", v.weighted_columns[0]);
  put("marginal_term_override_global_ids", v.weighted_columns[1]);
  put("marginal_term_default_global_ids", v.weighted_columns[2]);
  put("marginal_term_row_ids", v.weighted_columns[3]); put("marginal_term_membership_ids", v.weighted_columns[4]);
  put("partition_defaults", v.partition_defaults);
  put("partition_override_offsets", v.partition_override_offsets); put("override_outcomes", v.override_outcomes);
  put("continuation_kind", v.continuation_kinds); put("continuation_source_count", v.continuation_source_counts);
  put("continuation_guard_offsets", v.continuation_guard_offsets); put("continuation_guard_words", v.continuation_guard_words);
  put("continuation_constant", v.continuation_constants); put("continuation_table_offsets", v.continuation_table_offsets);
  put("continuation_table", v.continuation_table);
  if (!ok) { Py_DECREF(result); return nullptr; }
  return result;
}

PyObject* ClassifySchemaGroupRows(PyObject*, PyObject* args) {
  PyObject *object, *tokens_obj, *special_obj, *default_obj, *override_obj, *offset_obj, *ids_obj;
  Py_ssize_t labels, groups;
  if (!PyArg_ParseTuple(args, "OOOOOOOnn", &object, &tokens_obj, &special_obj,
                       &default_obj, &override_obj, &offset_obj, &ids_obj, &labels, &groups)) return nullptr;
  auto* capsule = GetRerootableSchemaSnapshot(object);
  if (!capsule) return nullptr;
  ContiguousBuffer tokens, special, defaults, overrides, offsets, ids;
  if (!tokens.Load(tokens_obj, "tokens", 4) || !special.Load(special_obj, "special", 4) ||
      !defaults.Load(default_obj, "defaults", 4) || !overrides.Load(override_obj, "overrides", 4) ||
      !offsets.Load(offset_obj, "offsets", 8) || !ids.Load(ids_obj, "groups", 4)) return nullptr;
  if (groups <= 0 || labels < 0) { PyErr_SetString(PyExc_ValueError, "invalid classifier geometry"); return nullptr; }
  const auto width = (static_cast<std::size_t>(groups) + 7) / 8;
  if (tokens.size<std::uint32_t>() > static_cast<std::size_t>(PY_SSIZE_T_MAX) / width) return PyErr_NoMemory();
  auto* result = PyBytes_FromStringAndSize(nullptr, tokens.size<std::uint32_t>() * width);
  if (!result) return nullptr;
  auto* result_data = reinterpret_cast<std::uint8_t*>(PyBytes_AS_STRING(result));
  const auto owner = capsule->value;
  using namespace fa_decode::planner;
  Status status = Status::kInvalidInput;
  const bool ran = RunWithoutGil([&] {
    std::vector<std::uint8_t> base(width);
    std::vector<std::uint32_t> counts(groups), stamps(groups), touched(groups);
    std::vector<std::int32_t> deltas(groups);
    const ClassifierRowsInput input{
      {tokens.data<std::uint32_t>(), tokens.size<std::uint32_t>()},
      {special.data<std::uint32_t>(), special.size<std::uint32_t>()},
      {defaults.data<std::int32_t>(), defaults.size<std::int32_t>()},
      {overrides.data<std::int32_t>(), overrides.size<std::int32_t>()},
      {offsets.data<std::int64_t>(), offsets.size<std::int64_t>()},
      {ids.data<std::int32_t>(), ids.size<std::int32_t>()},
      static_cast<std::size_t>(labels), static_cast<std::size_t>(groups)};
    ClassifierRowsOutput output{
      {result_data, tokens.size<std::uint32_t>() * width},
      {base.data(), base.size()}, {counts.data(), counts.size()}, {deltas.data(), deltas.size()},
      {stamps.data(), stamps.size()}, {touched.data(), touched.size()}};
    status = ClassifyPackedGroupRowsTrusted(owner->ClassifierView(), input, &output);
  }, "native schema classifier failed");
  if (!ran || status != Status::kOk) {
    Py_DECREF(result);
    if (ran) PyErr_SetString(PyExc_ValueError, "native classifier geometry rejected");
    return nullptr;
  }
  return result;
}

PyObject* SchemaRequestColumns(PyObject* module, PyObject* object) {
  auto* request = GetSchemaRequest(object);
  if (!request) return nullptr;
  auto* pointer = new (std::nothrow) std::shared_ptr<const RequestRegistryColumns>(request->registry);
  if (!pointer) return PyErr_NoMemory();
  auto* owner = PyCapsule_New(pointer, kRegistryVersion, DestroyRegistryVersion);
  if (!owner) { delete pointer; return nullptr; }
  auto* result = PyTuple_New(4);
  if (!result) { Py_DECREF(owner); return nullptr; }
  for (std::size_t i = 0; i < 4; ++i) {
    auto* column = BorrowSchemaColumn(module, owner, (*pointer)->columns[i]);
    if (!column) { Py_DECREF(result); Py_DECREF(owner); return nullptr; }
    PyTuple_SET_ITEM(result, i, column);
  }
  Py_DECREF(owner);
  return result;
}

struct NativeCancellationColumns {
  std::vector<std::int64_t> union_ordinals;
  std::vector<std::uint8_t> core_mask, default_on_union;
};
constexpr const char* kCancellationColumns = "dconstrain._core.cancellation_columns.v1";
void DestroyCancellationColumns(PyObject* object) {
  delete static_cast<NativeCancellationColumns*>(PyCapsule_GetPointer(object, kCancellationColumns));
}

PyObject* SchemaExclusionTokens(PyObject*, PyObject* args) {
  PyObject* object;
  Py_ssize_t requested;
  if (!PyArg_ParseTuple(args, "On", &object, &requested)) return nullptr;
  auto* capsule = GetRerootableSchemaSnapshot(object);
  if (!capsule) return nullptr;
  const auto& v = *capsule->value;
  if (!v.exclusion_dictionary || requested < -1 ||
      (requested >= 0 && static_cast<std::size_t>(requested) >= v.execution_exclusion_rows.size())) {
    PyErr_SetString(PyExc_IndexError, "native exclusion row is outside schema"); return nullptr;
  }
  const std::size_t first = requested < 0 ? 0 : requested;
  const std::size_t last = requested < 0 ? v.execution_exclusion_rows.size() : first + 1;
  const auto& offsets = v.ExclusionOffsets();
  const auto& positions = v.ExclusionPositions();
  std::size_t size = 0;
  for (auto row = first; row < last; ++row) {
    const auto id = v.execution_exclusion_rows[row];
    const auto n = static_cast<std::size_t>(offsets[id + 1] - offsets[id]);
    if (n > static_cast<std::size_t>(PY_SSIZE_T_MAX) / 4 - size) return PyErr_NoMemory();
    size += n;
  }
  auto* result = PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(size * 4));
  if (!result) return nullptr;
  auto* output = PyBytes_AS_STRING(result);
  if (!RunWithoutGil([&] {
    for (auto row = first; row < last; ++row) {
      const auto id = v.execution_exclusion_rows[row];
      for (auto i = offsets[id]; i < offsets[id + 1]; ++i) {
        const auto token = v.ordinary_token_ids[positions[i]];
        std::memcpy(output, &token, 4); output += 4;
      }
    }
  }, "native exclusion token view failed")) { Py_DECREF(result); return nullptr; }
  return result;
}

// Exact subtraction repair is a request-local fallback. Do not restore rich
// membership keys or install the dense repair matrix in a CPU schema cache.
PyObject* SchemaCancellationColumns(PyObject* module, PyObject* args) {
  PyObject* object;
  Py_ssize_t limit;
  if (!PyArg_ParseTuple(args, "On", &object, &limit)) return nullptr;
  auto* capsule = GetRerootableSchemaSnapshot(object);
  if (!capsule) return nullptr;
  const auto schema = capsule->value;
  if (schema->execution_columns[31].empty() || limit <= 0) {
    PyErr_SetString(PyExc_ValueError, "native cancellation requires execution schema and positive limit");
    return nullptr;
  }
  const auto& offsets = schema->ExclusionOffsets();
  const auto& positions = schema->ExclusionPositions();
  const auto& row_ids = schema->execution_exclusion_rows;
  const auto rows = row_ids.size();
  if (!rows) Py_RETURN_NONE;
  std::unique_ptr<NativeCancellationColumns> columns;
  bool oversized = false;
  const bool ran = RunWithoutGil([&] {
    // Scratch has the same bound as the published request matrix. No Python
    // bytes, tuples, content keys or arrays are constructed in this region.
    columns = std::make_unique<NativeCancellationColumns>();
    const auto ordinary_count = schema->ordinary_token_ids.size();
    if (ordinary_count > static_cast<std::size_t>(limit) / 5) { oversized = true; return; }
    columns->core_mask.assign(ordinary_count, 1);
    for (const auto id : row_ids)
      for (auto i = offsets[id]; i < offsets[id + 1]; ++i) columns->core_mask[positions[i]] = 0;
    const auto width = static_cast<std::size_t>(std::count(columns->core_mask.begin(), columns->core_mask.end(), 0));
    if (rows > static_cast<std::size_t>(limit) / 72 ||
        width > static_cast<std::size_t>(limit) / (rows + 8) ||
        ordinary_count > static_cast<std::size_t>(limit) ||
        ordinary_count * 5 + rows * 72 + width * (rows + 8) > static_cast<std::size_t>(limit)) {
      oversized = true; return;
    }
    columns->union_ordinals.resize(width);
    columns->default_on_union.assign(rows * width, 1);
    std::vector<std::uint32_t> union_index(ordinary_count);
    std::size_t out = 0;
    for (std::size_t ordinal = 0; ordinal < ordinary_count; ++ordinal) {
      if (columns->core_mask[ordinal]) continue;
      union_index[ordinal] = static_cast<std::uint32_t>(out);
      columns->union_ordinals[out++] = ordinal;
    }
    for (std::size_t row = 0; row < rows; ++row) {
      const auto id = row_ids[row];
      for (auto i = offsets[id]; i < offsets[id + 1]; ++i)
        columns->default_on_union[row * width + union_index[positions[i]]] = 0;
    }
  }, "native cancellation materialization failed");
  if (!ran) return nullptr;
  if (oversized) {
    PyErr_SetString(PyExc_ValueError, "native cancellation plan exceeds byte limit");
    return nullptr;
  }
  auto* owner = PyCapsule_New(columns.get(), kCancellationColumns, DestroyCancellationColumns);
  if (!owner) return nullptr;
  auto* value = columns.release();
  auto* first = BorrowSchemaColumn(module, owner, value->union_ordinals);
  auto* second = BorrowSchemaColumn(module, owner, value->core_mask);
  auto* third = BorrowSchemaColumn(module, owner, value->default_on_union);
  Py_DECREF(owner);
  if (!first || !second || !third) { Py_XDECREF(first); Py_XDECREF(second); Py_XDECREF(third); return nullptr; }
  auto* result = PyTuple_Pack(3, first, second, third);
  Py_DECREF(first); Py_DECREF(second); Py_DECREF(third);
  return result;
}
PyObject* ForkSchemaRequest(PyObject*, PyObject* object) {
  auto* request = GetSchemaRequest(object);
  if (!request) return nullptr;
  auto* copy = new (std::nothrow) SchemaRequest(*request);
  if (!copy) return PyErr_NoMemory();
  auto* result = PyCapsule_New(copy, kSchemaRequest, DestroySchemaRequest);
  if (!result) delete copy;
  return result;
}
PyObject* SchemaChoiceSpecs(PyObject* module, PyObject* object) {
  auto* snapshot = GetRerootableSchemaSnapshot(object);
  if (!snapshot) return nullptr;
  auto* fields = BorrowSchemaColumn(module, object, snapshot->value->spec_field_counts);
  if (!fields) return nullptr;
  auto* masks = BorrowSchemaColumn(module, object, snapshot->value->spec_required_masks);
  if (!masks) { Py_DECREF(fields); return nullptr; }
  return Py_BuildValue("(NN)", fields, masks);
}
PyObject* InternSchemaRequest(PyObject*, PyObject* args) {
  PyObject* object;
  unsigned int spec, mask, parent;
  if (!PyArg_ParseTuple(args, "OIII", &object, &spec, &mask, &parent)) return nullptr;
  auto* request = GetSchemaRequest(object);
  if (!request) return nullptr;
  const auto previous = request->registry;
  const auto& s = *request->schema;
  if (spec >= s.spec_field_counts.size() || parent >= previous->columns[0].size() ||
      (s.spec_field_counts[spec] < 32 && mask >= (1ULL << s.spec_field_counts[spec]))) {
    PyErr_SetString(PyExc_ValueError, "invalid request choice frame"); return nullptr;
  }
  try {
    for (std::size_t i = 1; i < previous->columns[0].size(); ++i)
      if (previous->columns[0][i] == spec && previous->columns[1][i] == mask && previous->columns[2][i] == parent)
        return PyLong_FromSize_t(i);
    const auto id = previous->columns[0].size();
    if (id >= UINT32_MAX || previous->columns[3][parent] == UINT32_MAX) {
      PyErr_SetString(PyExc_OverflowError, "native request registry exceeds uint32"); return nullptr;
    }
    auto next = std::make_shared<RequestRegistryColumns>(*previous);
    next->columns[0].push_back(spec); next->columns[1].push_back(mask);
    next->columns[2].push_back(parent); next->columns[3].push_back(previous->columns[3][parent] + 1);
    auto* result = PyLong_FromSize_t(id);
    if (result) request->registry = std::move(next);
    return result;
  } catch (const std::bad_alloc&) { return PyErr_NoMemory(); }
}
PyObject* AdoptSchemaRequest(PyObject*, PyObject* args) {
  PyObject *object, *snapshot_object, *suffix_object;
  int append = 0;
  if (!PyArg_ParseTuple(args, "OOO|p", &object, &snapshot_object, &suffix_object, &append)) return nullptr;
  auto* request = GetSchemaRequest(object);
  auto* snapshot = GetRerootableSchemaSnapshot(snapshot_object);
  if (!request || !snapshot) return nullptr;
  if (request->schema.get() != snapshot->value.get()) {
    PyErr_SetString(PyExc_ValueError, "request registry belongs to another schema"); return nullptr;
  }
  if (!PyTuple_Check(suffix_object) || PyTuple_GET_SIZE(suffix_object) != 4) {
    PyErr_SetString(PyExc_ValueError, "request registry suffix requires four columns"); return nullptr;
  }
  std::array<ContiguousBuffer, 4> suffix;
  for (std::size_t i = 0; i < 4; ++i)
    if (!suffix[i].Load(PyTuple_GET_ITEM(suffix_object, i), "registry suffix", 4)) return nullptr;
  const auto previous = request->registry;
  const auto schema = request->schema;
  std::shared_ptr<RequestRegistryColumns> next;
  int error = 0;
  if (!RunWithoutGil([&] {
    const auto prefix = append ? previous->columns[0].size() : schema->registry_specs.size();
    const auto added = suffix[0].size<std::uint32_t>();
    if (added > UINT32_MAX - prefix) { error = 1; return; }
    for (const auto& column : suffix)
      if (column.size<std::uint32_t>() != added) { error = 1; return; }
    const auto total = prefix + added;
    for (std::size_t i = 0; i < added; ++i) {
      const auto spec = suffix[0].data<std::uint32_t>()[i];
      const auto mask = suffix[1].data<std::uint32_t>()[i];
      const auto parent = suffix[2].data<std::uint32_t>()[i];
      const auto depth = suffix[3].data<std::uint32_t>()[i];
      if (spec >= schema->spec_field_counts.size() || parent >= prefix + i ||
          (schema->spec_field_counts[spec] < 32 && mask >= (1ULL << schema->spec_field_counts[spec]))) {
        error = 1; return;
      }
      const auto parent_depth = parent < prefix ? previous->columns[3][parent]
          : suffix[3].data<std::uint32_t>()[parent - prefix];
      if (parent_depth == UINT32_MAX || depth != parent_depth + 1) { error = 1; return; }
    }
    const auto overlap = std::min(total, previous->columns[0].size()) - prefix;
    for (std::size_t i = 0; i < 4; ++i)
      if (overlap && !std::equal(previous->columns[i].begin() + prefix,
                                previous->columns[i].begin() + prefix + overlap,
                                suffix[i].data<std::uint32_t>())) { error = 2; return; }
    if (total <= previous->columns[0].size()) return;
    next = std::make_shared<RequestRegistryColumns>(*previous);
    for (std::size_t i = 0; i < 4; ++i) {
      next->columns[i].resize(prefix);
      if (added) next->columns[i].insert(next->columns[i].end(),
          suffix[i].data<std::uint32_t>(), suffix[i].data<std::uint32_t>() + added);
    }
  }, "native request registry adoption failed")) return nullptr;
  if (error || request->registry != previous) {
    PyErr_SetString(error == 1 ? PyExc_ValueError : PyExc_RuntimeError,
        error == 1 ? "invalid native registry suffix" : "native request registry conflict or stale adoption");
    return nullptr;
  }
  auto* result = PyLong_FromSize_t(next ? next->columns[0].size() : previous->columns[0].size());
  if (result && next) request->registry = std::move(next);
  return result;
}

bool RequestApplyEffect(const fa_decode::choice_frontier::RerootableTopologyView& topology,
                        RequestRegistryColumns* registry, std::uint32_t source,
                        std::int32_t effect, std::uint32_t* target) {
  using namespace fa_decode::choice_frontier;
  const auto original_count = registry->columns[0].size();
  std::size_t capacity = std::max<std::size_t>(16, original_count);
  for (;;) {
    for (auto& column : registry->columns) column.resize(capacity);
    std::size_t count = original_count;
    bool valid = false;
    const auto status = AppendChoiceEffectTrusted(topology,
        {registry->columns[0].data(), capacity}, {registry->columns[1].data(), capacity},
        {registry->columns[2].data(), capacity}, {registry->columns[3].data(), capacity},
        &count, source, effect, &valid, target);
    if (status == Status::kInsufficientOutput) {
      if (capacity > UINT32_MAX / 2) throw std::overflow_error("request choice registry exceeds uint32");
      capacity *= 2;
      continue;
    }
    if (status != Status::kOk) throw std::runtime_error("native request choice effect failed");
    for (auto& column : registry->columns) column.resize(count);
    return valid;
  }
}

std::size_t SchemaStateRow(const fa_decode::planner_service::RerootableSchemaSnapshot& s,
                           std::uint32_t core, std::uint32_t continuation) {
  std::size_t lo = 0, hi = s.state_core_ids.size();
  while (lo < hi) {
    const auto mid = lo + (hi - lo) / 2;
    if (s.state_core_ids[mid] < core ||
        (s.state_core_ids[mid] == core && s.state_continuation_ids[mid] < continuation)) lo = mid + 1;
    else hi = mid;
  }
  if (lo == s.state_core_ids.size() || s.state_core_ids[lo] != core ||
      s.state_continuation_ids[lo] != continuation)
    throw std::invalid_argument("replay state is outside native schema");
  return lo;
}

// The rank optimizer needs only topology reachability, not Python edge,
// continuation, label or choice objects. Identity (DELETE) edges make these
// rows monotone, so visit each source once at its shortest distance rather
// than re-evaluating every previously reachable source at every position.
PyObject* SchemaPrefixRankRows(PyObject*, PyObject* args) {
  PyObject *object, *snapshot_object, *coordinate_object;
  Py_ssize_t start, length, max_bytes;
  if (!PyArg_ParseTuple(args, "OOOnnn", &object, &snapshot_object,
                        &coordinate_object, &start, &length, &max_bytes)) return nullptr;
  auto* request = GetSchemaRequest(object);
  auto* snapshot = GetRerootableSchemaSnapshot(snapshot_object);
  if (!request || !snapshot) return nullptr;
  ContiguousBuffer coordinates;
  if (!coordinates.Load(coordinate_object, "rank coordinates", 8)) return nullptr;
  const auto count = coordinates.size<std::int64_t>() / 3;
  if (request->schema.get() != snapshot->value.get() ||
      coordinates.size<std::int64_t>() % 3 || start < 0 ||
      static_cast<std::size_t>(start) >= count || length <= 0 || max_bytes < 0) {
    PyErr_SetString(PyExc_ValueError, "rank topology owner, coordinates or bounds changed");
    return nullptr;
  }
  const auto schema = request->schema;
  const auto previous = request->registry;
  std::vector<std::int64_t> offsets{0}, output;
  if (!RunWithoutGil([&] {
    using Coordinate = std::array<std::uint32_t, 3>;
    struct Hash {
      std::size_t operator()(const Coordinate& c) const {
        std::uint64_t h = c[0];
        for (auto v : {c[1], c[2]}) h ^= v + UINT64_C(0x9e3779b97f4a7c15) + (h << 6) + (h >> 2);
        return static_cast<std::size_t>(h);
      }
    };
    const auto& s = *schema;
    if (s.all_edge_label_offsets.size() != s.edge_target_core_ids.size() + 1)
      throw std::invalid_argument("rank schema has no packed edge labels");
    std::unordered_map<Coordinate, std::size_t, Hash> index;
    index.reserve(count);
    const auto* data = coordinates.data<std::int64_t>();
    for (std::size_t i = 0; i < count; ++i) {
      Coordinate key;
      for (std::size_t j = 0; j < 3; ++j) {
        if (data[3*i+j] < 0 || static_cast<std::uint64_t>(data[3*i+j]) > UINT32_MAX)
          throw std::invalid_argument("rank coordinate is outside uint32");
        key[j] = static_cast<std::uint32_t>(data[3*i+j]);
      }
      SchemaStateRow(s, key[0], key[1]);
      if (key[2] >= previous->columns[0].size() || !index.emplace(key, i).second)
        throw std::invalid_argument("rank coordinate is duplicated or outside registry");
    }
    // Scratch only: effects may need transient intermediate frames before
    // closing into an existing environment. Never publish them into request.
    auto registry = *previous;
    const auto effects = s.PackedChoiceProgramView();
    std::unordered_map<std::uint64_t, std::int64_t> effect_targets;
    std::vector<std::uint8_t> reached(count, 0);
    std::vector<std::size_t> frontier{static_cast<std::size_t>(start)}, next;
    reached[start] = 1;
    std::size_t reached_count = 1;
    const auto budget = static_cast<std::size_t>(max_bytes) / sizeof(std::int64_t);
    for (Py_ssize_t position = 0; position < length; ++position) {
      next.clear();
      for (auto source : frontier) {
        const auto core = static_cast<std::uint32_t>(data[3*source]);
        const auto continuation = static_cast<std::uint32_t>(data[3*source+1]);
        const auto environment = static_cast<std::uint32_t>(data[3*source+2]);
        for (auto edge = s.edge_offsets[core]; edge < s.edge_offsets[core+1]; ++edge) {
          if (s.all_edge_label_offsets[edge] == s.all_edge_label_offsets[edge+1]) continue;
          const auto p = s.edge_continuation_program_ids[edge];
          if (continuation >= s.continuation_source_counts[p]) continue;
          const auto guard = s.continuation_guard_offsets[p] + continuation / 64;
          if (guard >= s.continuation_guard_offsets[p+1] ||
              !(static_cast<std::uint64_t>(s.continuation_guard_words[guard]) & (UINT64_C(1) << (continuation % 64)))) continue;
          std::int64_t target = continuation;
          if (s.continuation_kinds[p] == 1) target = s.continuation_constants[p];
          else if (s.continuation_kinds[p] == 2) {
            const auto i = s.continuation_table_offsets[p] + continuation;
            if (i >= s.continuation_table_offsets[p+1]) continue;
            target = s.continuation_table[i];
          }
          if (target < 0 || target > UINT32_MAX) continue;
          const auto effect = s.edge_choice_effect_ids[edge];
          const auto key = (static_cast<std::uint64_t>(environment) << 32) | static_cast<std::uint32_t>(effect);
          auto found = effect_targets.find(key);
          if (found == effect_targets.end()) {
            std::uint32_t env = 0;
            const bool valid = RequestApplyEffect(effects, &registry, environment, effect, &env);
            found = effect_targets.emplace(key, valid ? static_cast<std::int64_t>(env) : -1).first;
          }
          if (found->second < 0) continue;
          const auto cell = index.find({s.edge_target_core_ids[edge], static_cast<std::uint32_t>(target),
                                        static_cast<std::uint32_t>(found->second)});
          if (cell != index.end() && !reached[cell->second]) {
            reached[cell->second] = 1; ++reached_count; next.push_back(cell->second);
          }
        }
      }
      if (reached_count > budget - output.size()) break;
      for (std::size_t i = 0; i < count; ++i) if (reached[i]) output.push_back(i);
      offsets.push_back(static_cast<std::int64_t>(output.size()));
      frontier.swap(next);
    }
  }, "native rank reachability failed")) return nullptr;
  if (request->registry != previous) {
    PyErr_SetString(PyExc_RuntimeError, "rank request registry changed during preparation");
    return nullptr;
  }
  auto* rows = PyBytes_FromStringAndSize(reinterpret_cast<const char*>(output.data()), output.size()*8);
  if (!rows) return nullptr;
  auto* starts = PyBytes_FromStringAndSize(reinterpret_cast<const char*>(offsets.data()), offsets.size()*8);
  if (!starts) { Py_DECREF(rows); return nullptr; }
  return Py_BuildValue("NN", starts, rows);
}

bool SchemaEdgeAccepts(const fa_decode::planner_service::RerootableSchemaSnapshot& s,
                       std::size_t edge, std::uint32_t token, std::size_t token_index) {
  if (s.HasSupportPredicates()) {
    auto special = std::lower_bound(s.special_token_ids.begin(), s.special_token_ids.end(), token);
    const auto cls = special != s.special_token_ids.end() && *special == token
        ? s.class_override_offsets.size() - 1 + (special - s.special_token_ids.begin())
        : token_index < s.ordinary_class_ids.size() ? s.ordinary_class_ids[token_index] : SIZE_MAX;
    if (cls == SIZE_MAX) return false;
    const auto predicate = s.edge_predicate_ids[edge];
    const auto width = (static_cast<std::size_t>(s.support_geometry[1]) + 7) / 8;
    return (s.support_rows[s.support_class_ids[cls] * width + predicate / 8] >> (predicate % 8)) & 1U;
  }
  for (auto p = s.all_edge_label_offsets[edge]; p < s.all_edge_label_offsets[edge + 1]; ++p) {
    const auto label = static_cast<std::size_t>(s.all_edge_label_ids[p]);
    if (label >= s.ordinary_label_codes.size()) {
      if (s.special_token_ids[label - s.ordinary_label_codes.size()] == token) return true;
      continue;
    }
    if (token_index == s.ordinary_token_ids.size()) continue;
    const auto code = s.ordinary_label_codes[label];
    const auto partition = static_cast<std::uint32_t>(code >> 32);
    auto outcome = s.partition_defaults[partition];
    const auto class_id = s.ordinary_class_ids.at(token_index);
    for (auto j = s.class_override_offsets.at(class_id); j < s.class_override_offsets.at(class_id + 1); ++j) {
      const auto override_id = s.class_override_ids.at(j);
      if (s.override_partition_ids.at(override_id) == partition) {
        outcome = s.override_outcomes.at(override_id); break;
      }
    }
    if (outcome == static_cast<std::uint32_t>(code)) return true;
  }
  return false;
}

// CPU exact fallback walks the same immutable packed token/choice programs
// as the GPU planner. It neither calls a Python parser nor materializes an H
// lattice. Output trace contains only request-local source/edge IDs.
PyObject* ReplaySchemaRequest(PyObject*, PyObject* args) {
  PyObject *object, *token_object, *ignored_object;
  unsigned int core, continuation, environment;
  long long pad, eos;
  int final_block, prefix;
  if (!PyArg_ParseTuple(args, "OOOIIILLpp", &object, &token_object, &ignored_object,
                        &core, &continuation, &environment, &pad, &eos, &final_block, &prefix)) return nullptr;
  auto* request = GetSchemaRequest(object);
  if (!request) return nullptr;
  ContiguousBuffer tokens, ignored;
  if (!tokens.Load(token_object, "replay tokens", 8) ||
      !ignored.Load(ignored_object, "non-emitting tokens", 8)) return nullptr;
  const auto schema = request->schema;
  const auto previous = request->registry;
  if (schema->runtime_metadata.empty() || schema->all_edge_label_offsets.empty() ||
      environment >= previous->columns[0].size()) {
    PyErr_SetString(PyExc_ValueError, "native replay metadata or start environment is unavailable"); return nullptr;
  }
  std::shared_ptr<RequestRegistryColumns> next;
  std::vector<std::array<std::uint32_t, 5>> trace; // position, source core/cont/env, edge or UINT32_MAX
  std::size_t consumed = 0;
  int reason = 0; // end, hole, padding, eos, token/guard, unproductive
  bool ended = false, accepted = false;
  if (!RunWithoutGil([&] {
    const auto& s = *schema;
    auto row = SchemaStateRow(s, core, continuation);
    next = std::make_shared<RequestRegistryColumns>(*previous);
    const auto effect_program = s.PackedChoiceProgramView();
    const auto topology = s.TopologyView();
    auto is_padding = [&] { return core == s.runtime_metadata[2] && continuation == s.runtime_metadata[3]; };
    for (std::size_t position = 0; position < tokens.size<std::int64_t>(); ++position) {
      const auto token = tokens.data<std::int64_t>()[position];
      bool skip = false;
      for (std::size_t i = 0; i < ignored.size<std::int64_t>(); ++i) skip |= token == ignored.data<std::int64_t>()[i];
      if (skip) {
        if (prefix) { reason = 1; break; }
        ++consumed; continue;
      }
      const std::array<std::uint32_t, 5> source = {static_cast<std::uint32_t>(position), core, continuation, environment, UINT32_MAX};
      if (is_padding()) {
        if (token != pad) { reason = 2; break; }
        if (prefix) trace.push_back(source);
        ++consumed; continue;
      }
      if (token == eos) {
        if (environment || !(s.runtime_metadata[4 + core] & 4)) { reason = 3; break; }
        core = s.runtime_metadata[2]; continuation = s.runtime_metadata[3];
        row = SchemaStateRow(s, core, continuation);
        if (prefix) trace.push_back(source);
        ++consumed; continue;
      }
      if (token < 0 || static_cast<std::uint64_t>(token) > UINT32_MAX) { reason = 4; break; }
      const auto found = std::lower_bound(s.ordinary_token_ids.begin(), s.ordinary_token_ids.end(), token);
      const auto token_index = found != s.ordinary_token_ids.end() && *found == token
          ? static_cast<std::size_t>(found - s.ordinary_token_ids.begin()) : s.ordinary_token_ids.size();
      std::size_t selected = SIZE_MAX;
      bool choice_rejected = false;
      std::uint32_t target_core = 0, target_continuation = 0, target_environment = 0;
      for (auto edge = s.edge_offsets[core]; edge < s.edge_offsets[core + 1]; ++edge) {
        if (!SchemaEdgeAccepts(s, edge, token, token_index)) continue;
        const auto program = s.edge_continuation_program_ids[edge];
        if (continuation >= s.continuation_source_counts[program]) continue;
        const auto guard = s.continuation_guard_offsets[program] + continuation / 64;
        if (guard >= s.continuation_guard_offsets[program + 1] ||
            !(static_cast<std::uint64_t>(s.continuation_guard_words[guard]) & (1ULL << (continuation % 64)))) continue;
        std::int64_t target = continuation;
        if (s.continuation_kinds[program] == 1) target = s.continuation_constants[program];
        else if (s.continuation_kinds[program] == 2) {
          const auto index = s.continuation_table_offsets[program] + continuation;
          if (index >= s.continuation_table_offsets[program + 1]) continue;
          target = s.continuation_table[index];
        }
        if (target < 0 || target > UINT32_MAX) continue;
        std::uint32_t env = 0;
        if (!RequestApplyEffect(effect_program, next.get(), environment, s.edge_choice_effect_ids[edge], &env)) {
          choice_rejected = true; continue;
        }
        if (selected != SIZE_MAX) throw std::runtime_error("native schema replay has multiple applicable edges");
        selected = edge; target_core = s.edge_target_core_ids[edge];
        target_continuation = static_cast<std::uint32_t>(target); target_environment = env;
      }
      if (selected == SIZE_MAX) { reason = choice_rejected ? 6 : 4; break; }
      if (prefix) { auto record = source; record[4] = static_cast<std::uint32_t>(selected); trace.push_back(record); }
      core = target_core; continuation = target_continuation; environment = target_environment;
      row = SchemaStateRow(s, core, continuation);
      ++consumed;
    }
    ended = is_padding();
    accepted = reason == 0;
    if (!prefix && accepted && !ended) {
      if (final_block) accepted = false;
      else if (s.productivity_modes[row] == 0) accepted = false;
      else if (s.productivity_modes[row] == 1) accepted = environment == 0;
      else if (s.productivity_modes[row] == 3) {
        std::uint32_t target = 0;
        // Productivity is a query. Its temporary interned frames are not
        // published into the request's accepted replay registry.
        auto scratch = *next;
        accepted = RequestApplyEffect(topology, &scratch, environment, s.productivity_effects[row], &target);
        if (accepted && target != environment) throw std::runtime_error("productivity changed choice environment");
      }
      if (!accepted) reason = 5;
    }
  }, "native schema replay failed")) return nullptr;
  if (request->registry != previous) { PyErr_SetString(PyExc_RuntimeError, "stale native replay transaction"); return nullptr; }
  if (!prefix && !accepted) Py_RETURN_NONE;
  // Allocate all Python result wrappers before publishing the native state.
  auto* records = PyBytes_FromStringAndSize(reinterpret_cast<const char*>(trace.data()), trace.size() * sizeof(trace[0]));
  if (!records) return nullptr;
  auto* result = Py_BuildValue("(IIIniiN)", core, continuation, environment,
                              static_cast<Py_ssize_t>(consumed), static_cast<int>(ended), reason, records);
  if (result) request->registry = std::move(next);
  return result;
}

PyObject* SchemaSnapshotExclusionBuffer(PyObject* module, PyObject* object) {
  const auto* capsule = GetRerootableSchemaSnapshot(object);
  if (capsule == nullptr) return nullptr;
  return BorrowSchemaColumn(module, object, capsule->value->ExclusionPositions());
}

PyObject* SchemaSnapshotGraphBuffers(PyObject* module, PyObject* object) {
  const auto* capsule = GetRerootableSchemaSnapshot(object);
  if (capsule == nullptr) return nullptr;
  const auto& v = *capsule->value;
  if (v.state_core_ids.size() != v.productivity_modes.size()) {
    PyErr_SetString(PyExc_ValueError, "schema snapshot has no executable state columns");
    return nullptr;
  }
  auto* result = PyTuple_New(7);
  if (!result) return nullptr;
  int index = 0;
  bool valid = true;
  const auto add = [&](const auto& column) {
    if (!valid) return;
    auto* value = BorrowSchemaColumn(module, object, column);
    if (!value) { valid = false; return; }
    PyTuple_SET_ITEM(result, index++, value);
  };
  add(v.row_offsets); add(v.transition_targets); add(v.transition_effects);
  add(v.productivity_modes); add(v.productivity_effects);
  add(v.state_core_ids); add(v.state_continuation_ids);
  if (!valid) { Py_DECREF(result); return nullptr; }
  return result;
}

PyObject* SchemaSnapshotProtocolCoordinates(PyObject*, PyObject* object) {
  const auto* capsule = GetRerootableSchemaSnapshot(object);
  if (!capsule) return nullptr;
  const auto& v = capsule->value->runtime_metadata;
  if (v.empty()) Py_RETURN_NONE;
  return Py_BuildValue("(IIII)", v[0], v[1], v[2], v[3]);
}

PyObject* SchemaSnapshotCoreFlags(PyObject*, PyObject* args) {
  PyObject *object, *index;
  if (!PyArg_ParseTuple(args, "OO", &object, &index)) return nullptr;
  const auto core = PyLong_AsUnsignedLongLong(index);
  if (PyErr_Occurred()) return nullptr;
  const auto* capsule = GetRerootableSchemaSnapshot(object);
  if (!capsule) return nullptr;
  const auto& v = capsule->value->runtime_metadata;
  if (v.size() < 4 || core >= v.size() - 4) {
    PyErr_SetString(PyExc_ValueError, "core is outside native runtime metadata"); return nullptr;
  }
  return PyLong_FromUnsignedLong(v[4 + core]);
}

PyObject* SchemaSnapshotScalarFlags(PyObject* module, PyObject* object) {
  const auto* capsule = GetRerootableSchemaSnapshot(object);
  if (!capsule) return nullptr;
  if (capsule->value->runtime_metadata.empty()) {
    PyErr_SetString(PyExc_ValueError, "schema has no native scalar metadata"); return nullptr;
  }
  return BorrowSchemaColumn(module, object, capsule->value->scalar_edge_flags);
}

PyObject* SchemaSnapshotReplaySemantics(PyObject* module, PyObject* object) {
  auto* snapshot = GetRerootableSchemaSnapshot(object);
  if (!snapshot) return nullptr;
  if (snapshot->value->replay_semantics[0].empty()) Py_RETURN_NONE;
  auto* result = PyTuple_New(5);
  if (!result) return nullptr;
  for (std::size_t i = 0; i < 5; ++i) {
    auto* column = i == 4 ? BorrowSchemaColumn(module, object, snapshot->value->semantic_enum_flags)
                          : BorrowSchemaColumn(module, object, snapshot->value->replay_semantics[i]);
    if (!column) { Py_DECREF(result); return nullptr; }
    PyTuple_SET_ITEM(result, i, column);
  }
  return result;
}

PyObject* SchemaSnapshotKernelColumns(PyObject* module, PyObject* object) {
  auto* capsule = GetRerootableSchemaSnapshot(object);
  if (!capsule) return nullptr;
  const auto& v = *capsule->value;
  if (v.kernel_columns[0].empty()) Py_RETURN_NONE;
  auto* result = PyDict_New();
  if (!result) return nullptr;
  bool ok = true;
  auto put = [&](const char* name, const auto& column) {
    if (!ok) return;
    auto* view = BorrowSchemaColumn(module, object, column);
    if (!view) { ok = false; return; }
    ok = PyDict_SetItemString(result, name, view) == 0;
    Py_DECREF(view);
  };
  const char* names[] = {"partition_ids", "source_continuation_counts", "label_values", "spec_counts",
      "spec_depths", "spec_terminal_offsets", "spec_terminals", "spec_text_offsets", "continuation_targets"};
  for (std::size_t i = 0; i < 9; ++i) put(names[i], v.kernel_columns[i]);
  put("label_kinds", v.kernel_label_kinds); put("spec_text", v.semantic_text);
  put("semantic_offsets", v.replay_semantics[0]); put("semantic_choice_ids", v.replay_semantics[1]);
  put("semantic_alternative_ids", v.replay_semantics[2]); put("semantic_occurrence_ids", v.replay_semantics[3]);
  put("label_offsets", v.all_edge_label_offsets);
#define BORROW_KERNEL_COLUMN(name) put(#name, v.name);
  BORROW_KERNEL_COLUMN(edge_offsets) BORROW_KERNEL_COLUMN(edge_target_core_ids)
  BORROW_KERNEL_COLUMN(edge_continuation_program_ids) BORROW_KERNEL_COLUMN(edge_choice_effect_ids)
  BORROW_KERNEL_COLUMN(continuation_kinds) BORROW_KERNEL_COLUMN(continuation_source_counts)
  BORROW_KERNEL_COLUMN(continuation_guard_offsets) BORROW_KERNEL_COLUMN(continuation_guard_words)
  BORROW_KERNEL_COLUMN(continuation_constants) BORROW_KERNEL_COLUMN(continuation_table_offsets)
  BORROW_KERNEL_COLUMN(continuation_table) BORROW_KERNEL_COLUMN(packed_choice_effect_step_offsets)
  BORROW_KERNEL_COLUMN(packed_choice_step_program_offsets) BORROW_KERNEL_COLUMN(packed_choice_step_commits)
  BORROW_KERNEL_COLUMN(packed_choice_program_op_offsets) BORROW_KERNEL_COLUMN(packed_choice_op_kinds)
  BORROW_KERNEL_COLUMN(packed_choice_op_specs) BORROW_KERNEL_COLUMN(packed_choice_op_fields)
  BORROW_KERNEL_COLUMN(ordinary_token_ids) BORROW_KERNEL_COLUMN(partition_defaults)
  BORROW_KERNEL_COLUMN(spec_field_counts) BORROW_KERNEL_COLUMN(spec_required_masks)
  BORROW_KERNEL_COLUMN(effect_step_offsets) BORROW_KERNEL_COLUMN(step_program_offsets)
  BORROW_KERNEL_COLUMN(step_commits) BORROW_KERNEL_COLUMN(program_op_offsets)
  BORROW_KERNEL_COLUMN(op_kinds) BORROW_KERNEL_COLUMN(op_specs) BORROW_KERNEL_COLUMN(op_fields)
#undef BORROW_KERNEL_COLUMN
  if (!ok) { Py_DECREF(result); return nullptr; }
  return result;
}

PyObject* SchemaPartitionMembers(PyObject*, PyObject* args) {
  PyObject* object;
  unsigned int partition;
  if (!PyArg_ParseTuple(args, "OI", &object, &partition)) return nullptr;
  auto* capsule = GetRerootableSchemaSnapshot(object);
  if (!capsule) return nullptr;
  const auto snapshot = capsule->value;
  if (partition >= snapshot->partition_defaults.size()) {
    PyErr_SetString(PyExc_IndexError, "native partition out of range"); return nullptr;
  }
  const auto begin = snapshot->partition_override_offsets[partition];
  const auto end = snapshot->partition_override_offsets[partition + 1];
  std::vector<std::vector<std::uint32_t>> members;
  if (!RunWithoutGil([&] {
    const auto& s = *snapshot;
    members.resize(end - begin);
    for (std::size_t cl = 0; cl + 1 < s.class_override_offsets.size(); ++cl) {
      for (auto j = s.class_override_offsets[cl]; j < s.class_override_offsets[cl + 1]; ++j) {
        const auto ov = s.class_override_ids[j];
        if (ov < begin || ov >= end) continue;
        auto& row = members[ov - begin];
        for (auto k = s.class_token_offsets[cl]; k < s.class_token_offsets[cl + 1]; ++k)
          row.push_back(s.ordinary_token_ids[s.class_token_indices[k]]);
      }
    }
    for (auto& row : members) std::sort(row.begin(), row.end());
  }, "native partition membership projection failed")) return nullptr;
  auto* result = PyTuple_New(members.size());
  if (!result) return nullptr;
  for (std::size_t i = 0; i < members.size(); ++i) {
    const auto& row = members[i];
    auto* payload = PyBytes_FromStringAndSize(nullptr, row.size() * 4);
    if (!payload) { Py_DECREF(result); return nullptr; }
    auto* p = reinterpret_cast<std::uint8_t*>(PyBytes_AS_STRING(payload));
    for (auto token : row) { *p++ = token >> 24; *p++ = token >> 16; *p++ = token >> 8; *p++ = token; }
    auto* item = Py_BuildValue("(IN)", snapshot->override_outcomes[begin + i], payload);
    if (!item) { Py_DECREF(result); return nullptr; }
    PyTuple_SET_ITEM(result, i, item);
  }
  return result;
}

PyObject* SchemaSnapshotRuntimeGeometry(PyObject*, PyObject* object) {
  const auto* capsule = GetRerootableSchemaSnapshot(object);
  if (capsule == nullptr) return nullptr;
  const auto& v = *capsule->value;
  if (v.state_core_ids.empty() || v.edge_offsets.empty() || v.all_edge_label_offsets.empty()) {
    PyErr_SetString(PyExc_ValueError, "schema snapshot has no executable program geometry");
    return nullptr;
  }
  // Constant-time sizes from the authoritative owner, not Python base/entry
  // iteration, decoding, or a fresh resident-byte traversal.
  return Py_BuildValue("(nnnnnn)", static_cast<Py_ssize_t>(v.state_core_ids.size()),
      static_cast<Py_ssize_t>(v.edge_target_core_ids.size()),
      static_cast<Py_ssize_t>(v.all_edge_label_ids.size()),
      static_cast<Py_ssize_t>(v.ordinary_label_codes.size()),
      static_cast<Py_ssize_t>(v.special_token_ids.size()),
      static_cast<Py_ssize_t>(v.ordinary_token_ids.size()));
}

PyObject* SchemaSnapshotStateRow(PyObject*, PyObject* args) {
  PyObject *object, *core_object, *continuation_object;
  if (!PyArg_ParseTuple(args, "OOO", &object, &core_object, &continuation_object)) return nullptr;
  const auto core = PyLong_AsUnsignedLongLong(core_object);
  if (PyErr_Occurred()) return nullptr;
  const auto continuation = PyLong_AsUnsignedLongLong(continuation_object);
  if (PyErr_Occurred()) return nullptr;
  const auto* capsule = GetRerootableSchemaSnapshot(object);
  if (capsule == nullptr) return nullptr;
  const auto& v = *capsule->value;
  if (core > UINT32_MAX || continuation > UINT32_MAX) {
    PyErr_SetString(PyExc_ValueError, "start state is outside the native schema");
    return nullptr;
  }
  std::size_t lo = 0, hi = v.state_core_ids.size();
  while (lo < hi) {
    const auto mid = lo + (hi - lo) / 2;
    if (v.state_core_ids[mid] < core ||
        (v.state_core_ids[mid] == core && v.state_continuation_ids[mid] < continuation)) lo = mid + 1;
    else hi = mid;
  }
  if (lo == v.state_core_ids.size() || v.state_core_ids[lo] != core ||
      v.state_continuation_ids[lo] != continuation) {
    PyErr_SetString(PyExc_ValueError, "start state is outside the native schema");
    return nullptr;
  }
  return PyLong_FromSize_t(lo);
}

constexpr std::uint64_t kSchemaWireMagic = 0x31484353414e4146ULL; // FANASCH1
bool SchemaLittleEndian() {
  const std::uint32_t one = 1;
  return *reinterpret_cast<const std::uint8_t*>(&one) == 1;
}

PyObject* SerializeRerootableSchemaSnapshot(PyObject*, PyObject* args) {
  PyObject* object = nullptr;
  if (!PyArg_ParseTuple(args, "O", &object)) return nullptr;
  auto* capsule = GetRerootableSchemaSnapshot(object);
  if (capsule == nullptr) return nullptr;
  const auto& v = *capsule->value;
  if (!SchemaLittleEndian() || !UniversalRegistry(v) ||
      !v.membership_offsets.empty() || !v.membership_tokens_u32be.empty() ||
      !v.token_override_offsets.empty() || !v.token_override_ids.empty()) {
    PyErr_SetString(PyExc_ValueError, "snapshot is not a portable universal schema");
    return nullptr;
  }
  std::size_t total = 4 * sizeof(std::uint64_t);
  bool fits = true;
  const auto size_column = [&](const auto& col) {
    const auto bytes = col.size() * sizeof(col[0]);
    if (total > static_cast<std::size_t>(PY_SSIZE_T_MAX) - 8 ||
        bytes > static_cast<std::size_t>(PY_SSIZE_T_MAX) - total - 8) fits = false;
    else total += 8 + bytes;
  };
#define SIZE_COLUMN(name) size_column(v.WireColumn(v.name));
  FA_SCHEMA_COLUMNS(SIZE_COLUMN)
#undef SIZE_COLUMN
  for (const auto& col : v.weighted_columns) size_column(col);
  size_column(v.runtime_metadata); size_column(v.scalar_edge_flags);
  for (const auto& col : v.replay_semantics) size_column(col);
  size_column(v.semantic_enum_flags);
  for (const auto& col : v.kernel_columns) size_column(col);
  size_column(v.kernel_label_kinds); size_column(v.semantic_text);
  for (const auto& col : v.execution_columns) size_column(col);
  size_column(v.execution_exclusion_rows);
  size_column(v.support_geometry); size_column(v.edge_predicate_ids); size_column(v.support_rows);
  size_column(v.support_class_ids);
  if (!fits) return PyErr_NoMemory();
  PyObject* result = PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(total));
  if (result == nullptr) return nullptr;
  auto* cursor = reinterpret_cast<std::uint8_t*>(PyBytes_AS_STRING(result));
  const bool copied = RunWithoutGil([&] {
    const auto put_u64 = [&](std::uint64_t n) { std::memcpy(cursor, &n, 8); cursor += 8; };
    put_u64(kSchemaWireMagic); put_u64(6); put_u64(v.max_labels_per_partition);
    put_u64((v.has_sampling_labels ? 1 : 0) | (v.has_weighted_metadata ? 2 : 0));
    const auto put_column = [&](const auto& col) {
      put_u64(col.size());
      const auto bytes = col.size() * sizeof(col[0]);
      if (bytes) std::memcpy(cursor, col.data(), bytes);
      cursor += bytes;
    };
#define PUT_COLUMN(name) put_column(v.WireColumn(v.name));
    FA_SCHEMA_COLUMNS(PUT_COLUMN)
#undef PUT_COLUMN
    for (const auto& col : v.weighted_columns) put_column(col);
    put_column(v.runtime_metadata); put_column(v.scalar_edge_flags);
    for (const auto& col : v.replay_semantics) put_column(col);
    put_column(v.semantic_enum_flags);
    for (const auto& col : v.kernel_columns) put_column(col);
    put_column(v.kernel_label_kinds); put_column(v.semantic_text);
    for (const auto& col : v.execution_columns) put_column(col);
    put_column(v.execution_exclusion_rows);
    put_column(v.support_geometry); put_column(v.edge_predicate_ids); put_column(v.support_rows);
    put_column(v.support_class_ids);
  }, "native schema serialization failed");
  if (!copied) { Py_DECREF(result); return nullptr; }
  return result;
}

PyObject* DeserializeRerootableSchemaSnapshot(PyObject*, PyObject* args) {
  PyObject* payload = nullptr;
  if (!PyArg_ParseTuple(args, "O", &payload)) return nullptr;
  if (!PyBytes_Check(payload) || !SchemaLittleEndian()) {
    PyErr_SetString(PyExc_ValueError, "native schema requires immutable little-endian bytes");
    return nullptr;
  }
  const auto* cursor = reinterpret_cast<const std::uint8_t*>(PyBytes_AS_STRING(payload));
  std::size_t remaining = static_cast<std::size_t>(PyBytes_GET_SIZE(payload));
  auto capsule = std::make_unique<RerootableSchemaSnapshotCapsule>();
  bool valid = false;
  const bool loaded = RunWithoutGil([&] {
    auto get_u64 = [&](std::uint64_t* n) {
      if (remaining < 8) return false;
      std::memcpy(n, cursor, 8); cursor += 8; remaining -= 8; return true;
    };
    std::uint64_t magic, version, maximum, flags;
    if (!get_u64(&magic) || !get_u64(&version) || !get_u64(&maximum) || !get_u64(&flags) ||
        magic != kSchemaWireMagic || (version < 1 || version > 6) || flags > 3 || maximum > UINT32_MAX) return;
    capsule->value = std::make_shared<fa_decode::planner_service::RerootableSchemaSnapshot>();
    auto& v = *capsule->value;
    v.max_labels_per_partition = static_cast<std::size_t>(maximum);
    v.has_sampling_labels = (flags & 1) != 0;
    v.has_weighted_metadata = (flags & 2) != 0;
    const auto get_column = [&](auto& col) {
      std::uint64_t count;
      if (!get_u64(&count) || count > remaining / sizeof(col[0]) || count > col.max_size()) return false;
      col.resize(static_cast<std::size_t>(count));
      const auto bytes = col.size() * sizeof(col[0]);
      if (bytes) std::memcpy(col.data(), cursor, bytes);
      cursor += bytes; remaining -= bytes; return true;
    };
#define GET_COLUMN(name) if (!get_column(v.name)) return;
    FA_SCHEMA_COLUMNS(GET_COLUMN)
#undef GET_COLUMN
    for (auto& col : v.weighted_columns) if (!get_column(col)) return;
    if (version >= 2 && (!get_column(v.runtime_metadata) || !get_column(v.scalar_edge_flags))) return;
    if (version >= 3) {
      for (auto& col : v.replay_semantics) if (!get_column(col)) return;
      if (!get_column(v.semantic_enum_flags)) return;
      for (auto& col : v.kernel_columns) if (!get_column(col)) return;
      if (!get_column(v.kernel_label_kinds) || !get_column(v.semantic_text)) return;
    }
    if (version >= 4)
      for (auto& col : v.execution_columns) if (!get_column(col)) return;
    if (version >= 5 && !get_column(v.execution_exclusion_rows)) return;
    if (version >= 6 && (!get_column(v.support_geometry) || !get_column(v.edge_predicate_ids) ||
                         !get_column(v.support_rows) || !get_column(v.support_class_ids))) return;
    if (version == 4 && !v.execution_columns[20].empty()) {
      auto& old = v.execution_columns[20];
      if (old.size() % 8) return;
      std::vector<std::uint8_t> narrowed(old.size() / 2);
      for (std::size_t i = 0; i < old.size() / 8; ++i) {
        std::int64_t token; std::memcpy(&token, old.data() + i * 8, 8);
        if (token < 0 || token > UINT32_MAX) return;
        const auto small = static_cast<std::uint32_t>(token);
        std::memcpy(narrowed.data() + i * 4, &small, 4);
      }
      old = std::move(narrowed);
    }
    if (remaining != 0 || !UniversalRegistry(v)) return;
    v.ShareExclusions(capsule->value);
    valid = remaining == 0 && UniversalRegistry(v) && v.Validate();
    if (valid && version < 6) v.BuildSupportPredicates();
    // Derived universal acceleration index; old wire payloads remain valid.
    // Restoration finishes this before the native-ready schema is published.
    if (valid) { v.BuildApplicationTemplates(); v.BuildCoreLabelIndex(); }
  }, "native schema restoration failed");
  if (!loaded) return nullptr;
  if (!valid) {
    PyErr_SetString(PyExc_ValueError, "invalid native schema payload");
    return nullptr;
  }
  PyObject* result = PyCapsule_New(capsule.get(), kRerootableSchemaSnapshotCapsuleName,
                                  DestroyRerootableSchemaSnapshot);
  if (result != nullptr) capsule.release();
  return result;
}

PyObject* CreatePersistentPlannerService(PyObject*, PyObject* args) {
  PyObject* snapshot_object = nullptr;
  unsigned long long ring = 0, environments = 0, horizon = 0;
  unsigned long long active = 0, edges = 0, groups = 0, labels = 0;
  unsigned long long tokens = 0, special_tokens = 0, cells = 0, applications = 0;
  int diagnostics = 0, elastic_topology = 0;
  if (!PyArg_ParseTuple(args, "OKKKKKKKKKKK|pp", &snapshot_object, &ring,
                        &environments, &horizon, &active, &edges, &groups,
                        &labels, &tokens, &special_tokens, &cells,
                        &applications, &diagnostics, &elastic_topology))
    return nullptr;
  auto* snapshot = GetRerootableSchemaSnapshot(snapshot_object);
  if (snapshot == nullptr) return nullptr;
  auto capsule = std::make_unique<PersistentPlannerServiceCapsule>();
  try {
    capsule->value =
        fa_decode::planner_service::PersistentPlannerService::FromAdmittedSnapshot(
            snapshot->value,
            fa_decode::planner_service::ServiceCapacities{
                static_cast<std::size_t>(ring),
                static_cast<std::size_t>(environments),
                static_cast<std::size_t>(horizon),
                static_cast<std::size_t>(active),
                static_cast<std::size_t>(edges),
                static_cast<std::size_t>(groups),
                static_cast<std::size_t>(labels),
                static_cast<std::size_t>(tokens),
                static_cast<std::size_t>(special_tokens),
                static_cast<std::size_t>(cells),
                static_cast<std::size_t>(applications), elastic_topology != 0}, diagnostics != 0);
  } catch (const std::bad_alloc&) {
    return PyErr_NoMemory();
  } catch (const std::exception& error) {
    PyErr_SetString(PyExc_ValueError, error.what());
    return nullptr;
  }
  PyObject* result = PyCapsule_New(capsule.get(),
                                   kPersistentPlannerServiceCapsuleName,
                                   DestroyPersistentPlannerService);
  if (result != nullptr) capsule.release();
  return result;
}

PyObject* PersistentPlannerServiceInfo(PyObject*, PyObject* args) {
  PyObject* object = nullptr;
  if (!PyArg_ParseTuple(args, "O", &object)) return nullptr;
  auto* capsule = GetPersistentPlannerService(object);
  if (capsule == nullptr) return nullptr;
  const auto& c = capsule->value->capacities();
  return Py_BuildValue(
      "{s:n,s:n,s:n,s:n,s:n,s:n,s:n,s:n,s:n,s:n,s:n,s:n,s:O}", "ring_capacity",
      static_cast<Py_ssize_t>(c.ring_capacity), "environment_capacity",
      static_cast<Py_ssize_t>(c.environment_capacity), "horizon_capacity",
      static_cast<Py_ssize_t>(c.horizon_capacity), "active_code_capacity",
      static_cast<Py_ssize_t>(c.active_code_capacity), "edge_label_capacity",
      static_cast<Py_ssize_t>(c.edge_label_capacity), "group_capacity",
      static_cast<Py_ssize_t>(c.group_capacity), "total_label_capacity",
      static_cast<Py_ssize_t>(c.total_label_capacity), "slot_resident_bytes",
      static_cast<Py_ssize_t>(capsule->value->slot_resident_bytes()),
      "token_capacity", static_cast<Py_ssize_t>(c.token_capacity),
      "special_token_capacity",
      static_cast<Py_ssize_t>(c.special_token_capacity),
      "parallel_team_width", static_cast<Py_ssize_t>(capsule->value->parallel_team_width()),
      "parallel_threads_upper_bound", static_cast<Py_ssize_t>(fa_decode::planner_parallel::Team::kMaxThreads),
      "closed",
      capsule->value->closed() ? Py_True : Py_False);
}

fa_decode::planner_service::TicketKey ParseTicketKey(unsigned int slot,
                                                     unsigned long long request,
                                                     unsigned long long generation) {
  return {slot, static_cast<std::uint64_t>(request),
          static_cast<std::uint64_t>(generation)};
}

PyObject* TicketDescriptorObject(
    const fa_decode::planner_service::TicketDescriptor& descriptor) {
  PyObject* result = Py_BuildValue(
      "{s:I,s:K,s:K,s:K,s:K,s:I,s:I,s:I,s:I,s:I,s:I,s:I,s:I,s:I,s:I,s:I,s:I,s:I,s:I,s:I,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K}", "status",
      static_cast<unsigned>(descriptor.status), "request_identity",
      static_cast<unsigned long long>(descriptor.request_identity),
      "generation", static_cast<unsigned long long>(descriptor.generation),
      "worker_nanoseconds",
      static_cast<unsigned long long>(descriptor.worker_nanoseconds),
      "terminal_monotonic_nanoseconds",
      static_cast<unsigned long long>(
          descriptor.terminal_monotonic_nanoseconds),
      "active_count", descriptor.active_count, "registry_count",
      descriptor.registry_count, "word_stride", descriptor.word_stride,
      "frontier_count", descriptor.frontier_count, "group_id_count",
      descriptor.classifier_group_id_count, "total_label_count",
      descriptor.classifier_total_label_count, "group_count",
      descriptor.classifier_group_count, "packed_token_count",
      descriptor.packed_token_count, "packed_class_count",
      descriptor.packed_class_count, "packed_row_bytes",
      descriptor.packed_row_bytes, "cell_count", descriptor.cell_count,
      "application_count", descriptor.application_count, "start_cell",
      descriptor.start_cell, "error_domain", descriptor.error_domain,
      "error_code", descriptor.error_code,
      "candidate_application_count", static_cast<unsigned long long>(descriptor.candidate_application_count),
      "visited_application_count", static_cast<unsigned long long>(descriptor.visited_application_count),
      "topology_nanoseconds", static_cast<unsigned long long>(descriptor.phase_nanoseconds[0]),
      "executor_nanoseconds", static_cast<unsigned long long>(descriptor.phase_nanoseconds[1]),
      "classifier_nanoseconds", static_cast<unsigned long long>(descriptor.phase_nanoseconds[2] + descriptor.phase_nanoseconds[3] + descriptor.phase_nanoseconds[4]),
      "pack_nanoseconds", static_cast<unsigned long long>(descriptor.phase_nanoseconds[5]),
      "classifier_derive_nanoseconds", static_cast<unsigned long long>(descriptor.phase_nanoseconds[2]),
      "classifier_plan_nanoseconds", static_cast<unsigned long long>(descriptor.phase_nanoseconds[3]),
      "classifier_rows_nanoseconds", static_cast<unsigned long long>(descriptor.phase_nanoseconds[4]));
  if (!result) return nullptr;
  auto* predicates = PyLong_FromUnsignedLong(descriptor.predicate_count);
  if (!predicates || PyDict_SetItemString(result, "predicate_count", predicates) != 0) {
    Py_XDECREF(predicates); Py_DECREF(result); return nullptr;
  }
  Py_DECREF(predicates);
  if (!descriptor.diagnostics_enabled) return result;
  const auto put_array = [&](const char* key, const auto& values) {
    PyObject* array = PyTuple_New(values.size());
    if (!array) return false;
    for (std::size_t i = 0; i < values.size(); ++i) {
      PyObject* value;
      if constexpr (std::is_convertible_v<typename std::decay_t<decltype(values)>::value_type, const char*>)
        value = PyUnicode_FromString(values[i]);
      else value = PyLong_FromUnsignedLongLong(values[i]);
      if (!value) { Py_DECREF(array); return false; }
      PyTuple_SET_ITEM(array, i, value);
    }
    const bool ok = PyDict_SetItemString(result, key, array) == 0;
    Py_DECREF(array);
    return ok;
  };
  if (!put_array("diagnostic_phase_ns", descriptor.diagnostics.ns) ||
      !put_array("diagnostic_counts", descriptor.diagnostics.counts) ||
      !put_array("diagnostic_stamps_ns", descriptor.diagnostics.stamps) ||
      !put_array("diagnostic_phase_names", fa_decode::planner_diagnostics::kPhaseNames) ||
      !put_array("diagnostic_count_names", fa_decode::planner_diagnostics::kCounterNames) ||
      !put_array("diagnostic_stamp_names", fa_decode::planner_diagnostics::kStampNames)) {
    Py_DECREF(result); return nullptr;
  }
  return result;
}

PyObject* ReservePlannerTicket(PyObject*, PyObject* args) {
  PyObject *service_object = nullptr, *active_object = nullptr;
  PyObject *edges_object = nullptr, *lengths_object = nullptr;
  PyObject *tokens_object = nullptr, *special_tokens_object = nullptr;
  unsigned long long request = 0, generation = 0, start_state = 0;
  unsigned int start_row = 0, start_core = 0, start_continuation = 0;
  unsigned int start_environment = 0, horizon = 0;
  Py_ssize_t total_labels = 0;
  Py_ssize_t ordinary_labels = 0;
  int derive_classifier = 0;
  int resolve_start_row = 0;
  if (!PyArg_ParseTuple(args, "OKKKIIIIIOOOnOOnpp", &service_object, &request,
                        &generation, &start_state, &start_row,
                        &start_core, &start_continuation,
                        &start_environment, &horizon, &active_object,
                        &edges_object, &lengths_object, &total_labels,
                        &tokens_object, &special_tokens_object,
                        &ordinary_labels, &derive_classifier,
                        &resolve_start_row))
    return nullptr;
  auto* service = GetPersistentPlannerService(service_object);
  if (service == nullptr) return nullptr;
  if (total_labels < 0 || ordinary_labels < 0) {
    PyErr_SetString(PyExc_ValueError, "label counts must be nonnegative");
    return nullptr;
  }
  ContiguousBuffer active, edges, lengths, tokens, special_tokens;
  if (!active.Load(active_object, "active codes", 8) ||
      !edges.Load(edges_object, "edge label IDs", 8) ||
      !lengths.Load(lengths_object, "group label lengths", 8) ||
      !tokens.Load(tokens_object, "token IDs", 4) ||
      !special_tokens.Load(special_tokens_object, "special token IDs", 4))
    return nullptr;
  fa_decode::planner_service::TicketKey key;
  const auto status = service->value->Reserve(
      {static_cast<std::uint64_t>(request),
       static_cast<std::uint64_t>(generation),
       static_cast<std::uint64_t>(start_state), start_row, start_core,
       start_continuation, start_environment, horizon,
       {active.data<std::uint64_t>(), active.size<std::uint64_t>()},
       {edges.data<std::int64_t>(), edges.size<std::int64_t>()},
       {lengths.data<std::int64_t>(), lengths.size<std::int64_t>()},
       static_cast<std::size_t>(total_labels),
       {tokens.data<std::uint32_t>(), tokens.size<std::uint32_t>()},
       {special_tokens.data<std::uint32_t>(),
        special_tokens.size<std::uint32_t>()},
       static_cast<std::size_t>(ordinary_labels),
       {}, {}, {}, {}, derive_classifier != 0, resolve_start_row != 0},
      &key);
  if (status != fa_decode::planner_service::TicketStatus::kReserved) {
    PyErr_Format(status == fa_decode::planner_service::TicketStatus::kBusy
                     ? PyExc_BlockingIOError
                     : status == fa_decode::planner_service::TicketStatus::kOversize
                           ? PyExc_BufferError
                           : PyExc_ValueError,
                 "planner ticket reserve failed with status %u",
                 static_cast<unsigned>(status));
    return nullptr;
  }
  return Py_BuildValue("(IKK)", key.slot,
                       static_cast<unsigned long long>(key.request_identity),
                       static_cast<unsigned long long>(key.generation));
}

PyObject* ReserveSchemaPlannerTicket(PyObject*, PyObject* args) {
  PyObject* service_object = nullptr;
  PyObject *specs_object = nullptr, *masks_object = nullptr;
  PyObject *parents_object = nullptr, *depths_object = nullptr;
  unsigned long long request = 0, generation = 0;
  unsigned int start_core = 0, start_continuation = 0;
  unsigned int start_environment = 0, horizon = 0;
  int has_terminal = 0;
  int require_sampling = 1;
  int require_semantic = 0;
  unsigned int terminal_core = 0, terminal_continuation = 0, terminal_environment = 0;
  if (!PyArg_ParseTuple(args, "OKKIIIIOOOO|pIIIpp", &service_object, &request,
                        &generation, &start_core, &start_continuation,
                        &start_environment, &horizon, &specs_object,
                        &masks_object, &parents_object, &depths_object, &has_terminal,
                        &terminal_core, &terminal_continuation, &terminal_environment, &require_sampling, &require_semantic))
    return nullptr;
  auto* service = GetPersistentPlannerService(service_object);
  if (service == nullptr) return nullptr;
  ContiguousBuffer specs, masks, parents, depths;
  if (!specs.Load(specs_object, "registry suffix specs", 4) ||
      !masks.Load(masks_object, "registry suffix masks", 4) ||
      !parents.Load(parents_object, "registry suffix parents", 4) ||
      !depths.Load(depths_object, "registry suffix depths", 4))
    return nullptr;
  const std::uint64_t start_state =
      (static_cast<std::uint64_t>(start_core) << 32U) | start_continuation;
  fa_decode::planner_service::TicketKey key;
  fa_decode::planner_service::TicketStatus status;
  Py_BEGIN_ALLOW_THREADS
  status = service->value->Reserve(
      {static_cast<std::uint64_t>(request),
       static_cast<std::uint64_t>(generation), start_state, 0U, start_core,
       start_continuation, start_environment, horizon, {}, {}, {}, 0U, {}, {},
       0U,
       {specs.data<std::uint32_t>(), specs.size<std::uint32_t>()},
       {masks.data<std::uint32_t>(), masks.size<std::uint32_t>()},
       {parents.data<std::uint32_t>(), parents.size<std::uint32_t>()},
       {depths.data<std::uint32_t>(), depths.size<std::uint32_t>()}, true,
       true, has_terminal != 0, terminal_core, terminal_continuation, terminal_environment,
       require_sampling != 0, require_semantic != 0},
      &key);
  Py_END_ALLOW_THREADS
  if (status != fa_decode::planner_service::TicketStatus::kReserved) {
    PyErr_Format(status == fa_decode::planner_service::TicketStatus::kBusy
                     ? PyExc_BlockingIOError
                     : status == fa_decode::planner_service::TicketStatus::kOversize
                           ? PyExc_BufferError
                           : PyExc_ValueError,
                 "planner schema ticket reserve failed with status %u",
                 static_cast<unsigned>(status));
    return nullptr;
  }
  return Py_BuildValue("(IKK)", key.slot,
                       static_cast<unsigned long long>(key.request_identity),
                       static_cast<unsigned long long>(key.generation));
}

PyObject* PlannerTicketOperation(PyObject* args, const char* operation) {
  PyObject* service_object = nullptr;
  unsigned int slot = 0;
  unsigned long long request = 0, generation = 0, timeout_ns = 0;
  const bool waits = std::strcmp(operation, "wait") == 0;
  if (!PyArg_ParseTuple(args, waits ? "OIKKK" : "OIKK", &service_object,
                        &slot, &request, &generation, &timeout_ns))
    return nullptr;
  auto* service = GetPersistentPlannerService(service_object);
  if (service == nullptr) return nullptr;
  const auto key = ParseTicketKey(slot, request, generation);
  if (waits) {
    fa_decode::planner_service::TicketDescriptor descriptor;
    Py_BEGIN_ALLOW_THREADS
    descriptor = service->value->Wait(key, timeout_ns);
    Py_END_ALLOW_THREADS
    return TicketDescriptorObject(descriptor);
  }
  fa_decode::planner_service::TicketStatus status;
  if (std::strcmp(operation, "arm") == 0)
    status = service->value->Arm(key);
  else if (std::strcmp(operation, "cancel") == 0)
    status = service->value->Cancel(key);
  else
    status = service->value->Release(key);
  return PyLong_FromUnsignedLong(static_cast<unsigned>(status));
}

PyObject* ArmPlannerTicket(PyObject*, PyObject* args) {
  return PlannerTicketOperation(args, "arm");
}

PyObject* CancelPlannerTicket(PyObject*, PyObject* args) {
  return PlannerTicketOperation(args, "cancel");
}

PyObject* ReleasePlannerTicket(PyObject*, PyObject* args) {
  return PlannerTicketOperation(args, "release");
}

PyObject* WaitPlannerTicket(PyObject*, PyObject* args) {
  return PlannerTicketOperation(args, "wait");
}

PyObject* PollPlannerTicket(PyObject*, PyObject* args) {
  PyObject* service_object = nullptr;
  unsigned int slot = 0;
  unsigned long long request = 0, generation = 0;
  if (!PyArg_ParseTuple(args, "OIKK", &service_object, &slot, &request,
                        &generation))
    return nullptr;
  auto* service = GetPersistentPlannerService(service_object);
  if (service == nullptr) return nullptr;
  return TicketDescriptorObject(service->value->Poll(
      ParseTicketKey(slot, request, generation)));
}

PyObject* ConsumePlannerTicketBooleanInto(PyObject*, PyObject* args) {
  PyObject *service_object = nullptr, *active_indices_object = nullptr;
  PyObject *token_rows_object = nullptr, *group_ids_object = nullptr;
  PyObject *active_rows_object = nullptr, *group_support_object = nullptr;
  unsigned int slot = 0;
  unsigned long long request = 0, generation = 0;
  if (!PyArg_ParseTuple(args, "OIKKOOOOO", &service_object, &slot, &request,
                        &generation, &active_indices_object,
                        &token_rows_object, &group_ids_object,
                        &active_rows_object, &group_support_object))
    return nullptr;
  auto* service = GetPersistentPlannerService(service_object);
  if (service == nullptr) return nullptr;
  ContiguousBuffer active_indices, token_rows, group_ids;
  WritableContiguousBuffer active_rows, group_support;
  if (!active_indices.Load(active_indices_object, "active indices", 4) ||
      !token_rows.Load(token_rows_object, "token rows", 4) ||
      !group_ids.Load(group_ids_object, "group IDs", 4) ||
      !active_rows.Load(active_rows_object, "active rows") ||
      !group_support.Load(group_support_object, "group support"))
    return nullptr;
  if (active_rows.view.len % 4 != 0) {
    PyErr_SetString(PyExc_ValueError,
                    "active-row output has an invalid byte length");
    return nullptr;
  }
  fa_decode::planner_service::TicketStatus status;
  const auto key = ParseTicketKey(slot, request, generation);
  Py_BEGIN_ALLOW_THREADS
  status = service->value->ConsumeBoolean(
      key,
      {{active_indices.data<std::uint32_t>(),
        active_indices.size<std::uint32_t>()},
       {token_rows.data<std::uint32_t>(), token_rows.size<std::uint32_t>()},
       {group_ids.data<std::uint32_t>(), group_ids.size<std::uint32_t>()},
       {active_rows.data<std::uint32_t>(), active_rows.size<std::uint32_t>()},
       {group_support.data<std::uint8_t>(),
        group_support.size<std::uint8_t>()}});
  Py_END_ALLOW_THREADS
  return PyLong_FromUnsignedLong(static_cast<unsigned>(status));
}

PyObject* ReplayPlannerTicket(PyObject*, PyObject* args) {
  PyObject *service_object = nullptr, *tokens_object = nullptr, *ignored_object = nullptr;
  unsigned int slot = 0, padding_core = 0, padding_continuation = 0;
  unsigned long long request = 0, generation = 0;
  long long pad_token = 0;
  if (!PyArg_ParseTuple(args, "OIKKOOIIL", &service_object, &slot, &request,
                        &generation, &tokens_object, &ignored_object,
                        &padding_core, &padding_continuation, &pad_token)) return nullptr;
  auto* service = GetPersistentPlannerService(service_object);
  if (service == nullptr) return nullptr;
  ContiguousBuffer tokens, ignored;
  if (!tokens.Load(tokens_object, "replay tokens", 8) ||
      !ignored.Load(ignored_object, "non-emitting tokens", 8)) return nullptr;
  fa_decode::planner_service::NativeReplayResult result;
  fa_decode::planner_service::TicketStatus status;
  const auto key = ParseTicketKey(slot, request, generation);
  Py_BEGIN_ALLOW_THREADS
  status = service->value->Replay(
      key, {tokens.data<std::int64_t>(), tokens.size<std::int64_t>()},
      {ignored.data<std::int64_t>(), ignored.size<std::int64_t>()},
      padding_core, padding_continuation, pad_token, &result);
  Py_END_ALLOW_THREADS
  if (status != fa_decode::planner_service::TicketStatus::kReady) {
    PyErr_Format(PyExc_RuntimeError, "native replay ticket is unavailable or invalid: %u",
                 static_cast<unsigned>(status));
    return nullptr;
  }
  if (!result.accepted) Py_RETURN_NONE;
  return Py_BuildValue("IIIO", result.core, result.continuation, result.environment,
                       result.ended_in_padding ? Py_True : Py_False);
}

template <typename T>
PyObject* BytesObject(fa_decode::choice_frontier::Span<T> span) {
  if (span.size > static_cast<std::size_t>(PY_SSIZE_T_MAX) / sizeof(T))
    return PyErr_NoMemory();
  return PyBytes_FromStringAndSize(
      reinterpret_cast<const char*>(span.data),
      static_cast<Py_ssize_t>(span.size * sizeof(T)));
}

template <typename T>
PyObject* BytesObject(fa_decode::planner::Span<T> span) {
  if (span.size > static_cast<std::size_t>(PY_SSIZE_T_MAX) / sizeof(T))
    return PyErr_NoMemory();
  return PyBytes_FromStringAndSize(
      reinterpret_cast<const char*>(span.data),
      static_cast<Py_ssize_t>(span.size * sizeof(T)));
}


PyObject* PlannerTicketResult(PyObject*, PyObject* args) {
  PyObject* service_object = nullptr;
  unsigned int slot = 0;
  unsigned long long request = 0, generation = 0;
  if (!PyArg_ParseTuple(args, "OIKK", &service_object, &slot, &request,
                        &generation))
    return nullptr;
  auto* service = GetPersistentPlannerService(service_object);
  if (service == nullptr) return nullptr;
  fa_decode::planner_service::NativeExecutorDescriptor result;
  const auto status = service->value->Executor(
      ParseTicketKey(slot, request, generation), &result);
  if (status != fa_decode::planner_service::TicketStatus::kReady) {
    PyErr_Format(PyExc_RuntimeError, "planner result unavailable with status %u",
                 static_cast<unsigned>(status));
    return nullptr;
  }
  auto exported_descriptor = result.descriptor;
  if (exported_descriptor.predicate_count) {
    exported_descriptor.packed_row_bytes = (exported_descriptor.classifier_group_count + 7) / 8;
    exported_descriptor.predicate_count = 0;  // This explicit export expands to group columns.
  }
  PyObject* descriptor = TicketDescriptorObject(exported_descriptor);
  PyObject* active = BytesObject(result.active_rows);
  PyObject* reachable = BytesObject(result.reachable_words);
  PyObject* productive = BytesObject(result.productive_words);
  PyObject* frontier = BytesObject(result.frontier_cells);
  PyObject* specs = BytesObject(result.appended_specs);
  PyObject* masks = BytesObject(result.appended_masks);
  PyObject* parents = BytesObject(result.appended_parents);
  PyObject* depths = BytesObject(result.appended_depths);
  PyObject* defaults = BytesObject(result.default_labels);
  PyObject* overrides = BytesObject(result.override_labels);
  PyObject* offsets = BytesObject(result.group_offsets);
  PyObject* groups = BytesObject(result.group_ids);
  const std::size_t token_count = result.descriptor.packed_token_count;
  const std::size_t class_count = result.descriptor.packed_class_count;
  const std::size_t row_bytes = result.descriptor.packed_row_bytes;
  const std::size_t output_row_bytes = result.descriptor.predicate_count
      ? (static_cast<std::size_t>(result.descriptor.classifier_group_count) + 7) / 8 : row_bytes;
  PyObject* packed = nullptr;
  if (result.token_class_ids.size != token_count ||
      (row_bytes != 0 &&
       (class_count > result.packed_rows.size / row_bytes ||
        token_count > static_cast<std::size_t>(PY_SSIZE_T_MAX) / row_bytes)) ||
      (output_row_bytes && token_count > static_cast<std::size_t>(PY_SSIZE_T_MAX) / output_row_bytes)) {
    PyErr_SetString(PyExc_RuntimeError,
                    "planner compact packed-row descriptor is invalid");
  } else {
    packed = PyBytes_FromStringAndSize(
        nullptr, static_cast<Py_ssize_t>(token_count * output_row_bytes));
    if (packed != nullptr) {
      auto* output = reinterpret_cast<std::uint8_t*>(PyBytes_AS_STRING(packed));
      for (std::size_t token = 0; token < token_count; ++token) {
        const std::size_t class_id = result.token_class_ids.data[token];
        if (class_id >= class_count) {
          Py_DECREF(packed);
          packed = nullptr;
          PyErr_SetString(PyExc_RuntimeError,
                          "planner token class exceeds row dictionary");
          break;
        }
        if (result.descriptor.predicate_count) {
          // Explicit compatibility materialization only; serving consumes the
          // native predicate dictionary directly and never expands this table.
          auto* row = output + token * output_row_bytes;
          if (output_row_bytes) std::memset(row, 0, output_row_bytes);
          for (std::size_t group = 0; group < result.group_predicate_ids.size; ++group) {
            const auto p = result.group_predicate_ids.data[group];
            if ((result.packed_rows.data[class_id * row_bytes + p / 8] >> (p & 7)) & 1U)
              row[group / 8] |= std::uint8_t(1U << (group & 7));
          }
        } else if (row_bytes != 0) {
          std::memcpy(output + token * row_bytes,
                      result.packed_rows.data + class_id * row_bytes,
                      row_bytes);
        }
      }
    }
  }
  PyObject* tokens = BytesObject(result.token_ids);
  PyObject* application_sources = BytesObject(result.application_sources);
  PyObject* application_targets = BytesObject(result.application_targets);
  PyObject* application_groups = BytesObject(result.application_groups);
  PyObject* terminal = BytesObject(result.terminal);
  if (descriptor == nullptr || active == nullptr || reachable == nullptr ||
      productive == nullptr || frontier == nullptr || specs == nullptr ||
      masks == nullptr || parents == nullptr || depths == nullptr ||
      defaults == nullptr || overrides == nullptr || offsets == nullptr ||
      groups == nullptr || packed == nullptr || tokens == nullptr ||
      application_sources == nullptr || application_targets == nullptr ||
      application_groups == nullptr || terminal == nullptr) {
    Py_XDECREF(descriptor);
    Py_XDECREF(active);
    Py_XDECREF(reachable);
    Py_XDECREF(productive);
    Py_XDECREF(frontier);
    Py_XDECREF(specs);
    Py_XDECREF(masks);
    Py_XDECREF(parents);
    Py_XDECREF(depths);
    Py_XDECREF(defaults);
    Py_XDECREF(overrides);
    Py_XDECREF(offsets);
    Py_XDECREF(groups);
    Py_XDECREF(packed);
    Py_XDECREF(tokens);
    Py_XDECREF(application_sources);
    Py_XDECREF(application_targets);
    Py_XDECREF(application_groups);
    Py_XDECREF(terminal);
    return nullptr;
  }
  PyObject* tuple = PyTuple_Pack(19, descriptor, active, reachable, productive,
                                 frontier, specs, masks, parents, depths,
                                 defaults, overrides, offsets, groups, packed,
                                 tokens, application_sources,
                                 application_targets, application_groups,
                                 terminal);
  Py_DECREF(descriptor);
  Py_DECREF(active);
  Py_DECREF(reachable);
  Py_DECREF(productive);
  Py_DECREF(frontier);
  Py_DECREF(specs);
  Py_DECREF(masks);
  Py_DECREF(parents);
  Py_DECREF(depths);
  Py_DECREF(defaults);
  Py_DECREF(overrides);
  Py_DECREF(offsets);
  Py_DECREF(groups);
  Py_DECREF(packed);
  Py_DECREF(tokens);
  Py_DECREF(application_sources);
  Py_DECREF(application_targets);
  Py_DECREF(application_groups);
  Py_DECREF(terminal);
  return tuple;
}

PyObject* PlannerTicketTopologyResult(PyObject*, PyObject* args) {
  PyObject* service_object = nullptr;
  unsigned int slot = 0;
  unsigned long long request = 0, generation = 0, timeout_ns = 0;
  if (!PyArg_ParseTuple(args, "OIKKK", &service_object, &slot, &request,
                        &generation, &timeout_ns))
    return nullptr;
  auto* service = GetPersistentPlannerService(service_object);
  if (service == nullptr) return nullptr;
  const auto key = ParseTicketKey(slot, request, generation);
  fa_decode::planner_service::NativeTopologyResultView result;
  auto status = service->value->Topology(key, &result);
  if (status != fa_decode::planner_service::TicketStatus::kReady &&
      status != fa_decode::planner_service::TicketStatus::kOversize) {
    // The production adoption path reaches this function after the native
    // DMA publication is terminal, so avoid an otherwise redundant
    // Wait/Describe lock and immediately consume the topology view.  Tests
    // and compatibility callers may still arrive before the worker; retain
    // the bounded wait only for that cold path.
    fa_decode::planner_service::TicketDescriptor waited;
    Py_BEGIN_ALLOW_THREADS
    waited = service->value->Wait(key, timeout_ns);
    Py_END_ALLOW_THREADS
    if (waited.status != fa_decode::planner_service::TicketStatus::kReady &&
        waited.status !=
            fa_decode::planner_service::TicketStatus::kOversize) {
      PyErr_Format(PyExc_RuntimeError,
                   "planner topology unavailable with status %u",
                   static_cast<unsigned>(waited.status));
      return nullptr;
    }
    status = service->value->Topology(key, &result);
  }
  if (status != fa_decode::planner_service::TicketStatus::kReady &&
      status != fa_decode::planner_service::TicketStatus::kOversize) {
    PyErr_Format(PyExc_RuntimeError,
                 "planner topology unavailable with status %u",
                 static_cast<unsigned>(status));
    return nullptr;
  }
  // These are private extension records consumed positionally by
  // PlannerTicket.topology_result().  Tuples avoid constructing and then
  // copying two dictionaries, while keeping the public Python result type
  // unchanged.
  PyObject* identity = Py_BuildValue(
      "(IKKKIIIII)", static_cast<unsigned>(result.status),
      static_cast<unsigned long long>(result.request_identity),
      static_cast<unsigned long long>(result.generation),
      static_cast<unsigned long long>(result.start_state), result.start_row,
      result.start_environment, result.horizon, result.schema_registry_count,
      result.registry_count);
  // One independently owned immutable export, not eight PyBytes allocations.
  // A native-endian uint64 length header describes eight 8-byte-aligned
  // sections.  No view escapes the ticket's storage: even a released/reused
  // slot cannot invalidate or alter this payload.
  const std::array<const void*, 8> sources = {
      result.active_rows.data, result.reachable_words.data,
      result.productive_words.data, result.frontier_cells.data,
      result.appended_specs.data, result.appended_masks.data,
      result.appended_parents.data, result.appended_depths.data};
  const std::array<std::size_t, 8> counts = {
      result.active_rows.size, result.reachable_words.size,
      result.productive_words.size, result.frontier_cells.size,
      result.appended_specs.size, result.appended_masks.size,
      result.appended_parents.size, result.appended_depths.size};
  constexpr std::array<std::size_t, 8> widths = {4, 8, 8, 8, 4, 4, 4, 4};
  std::array<std::uint64_t, 8> lengths{};
  std::size_t total = sizeof(lengths);
  for (std::size_t index = 0; index < counts.size(); ++index) {
    const auto limit = static_cast<std::size_t>(PY_SSIZE_T_MAX);
    if (total > limit - 7 ||
        counts[index] > (limit - total - 7) / widths[index] ||
        (counts[index] != 0 && sources[index] == nullptr)) {
      Py_XDECREF(identity);
      PyErr_SetString(PyExc_OverflowError, "native topology export is too large");
      return nullptr;
    }
    lengths[index] = counts[index] * widths[index];
    total += (static_cast<std::size_t>(lengths[index]) + 7) & ~std::size_t{7};
  }
  PyObject* payload = PyBytes_FromStringAndSize(nullptr, total);
  if (payload != nullptr) {
    char* destination = PyBytes_AS_STRING(payload);
    std::memcpy(destination, lengths.data(), sizeof(lengths));
    std::size_t offset = sizeof(lengths);
    for (std::size_t index = 0; index < lengths.size(); ++index) {
      const auto length = static_cast<std::size_t>(lengths[index]);
      if (length != 0) std::memcpy(destination + offset, sources[index], length);
      const auto padded = (length + 7) & ~std::size_t{7};
      if (padded != length)
        std::memset(destination + offset + length, 0, padded - length);
      offset += padded;
    }
  }
  PyObject* metrics = Py_BuildValue(
      "(ILKKKKKI)", result.positions_visited,
      static_cast<long long>(result.fixed_point_position),
      static_cast<unsigned long long>(result.state_visits),
      static_cast<unsigned long long>(result.edge_visits),
      static_cast<unsigned long long>(result.choice_applications),
      static_cast<unsigned long long>(result.traversal_nanoseconds),
      static_cast<unsigned long long>(result.productivity_nanoseconds),
      result.word_stride);
  if (identity == nullptr || payload == nullptr || metrics == nullptr) {
    Py_XDECREF(identity);
    Py_XDECREF(payload);
    Py_XDECREF(metrics);
    return nullptr;
  }
  PyObject* tuple = PyTuple_Pack(3, identity, payload, metrics);
  Py_DECREF(identity);
  Py_DECREF(payload);
  Py_DECREF(metrics);
  return tuple;
}

PyObject* ValidatePlannerRegistrySuffix(PyObject*, PyObject* args) {
  PyObject *fields_object = nullptr, *current_object = nullptr,
           *suffix_object = nullptr;
  unsigned long long schema_count = 0, registry_count = 0;
  if (!PyArg_ParseTuple(args, "OKKOO", &fields_object, &schema_count,
                        &registry_count, &current_object, &suffix_object))
    return nullptr;
  if (!PyTuple_Check(fields_object) || !PyTuple_Check(current_object) ||
      !PyTuple_Check(suffix_object) || PyTuple_GET_SIZE(current_object) != 4 ||
      PyTuple_GET_SIZE(suffix_object) != 4) {
    PyErr_SetString(PyExc_ValueError, "native registry columns must be four tuples");
    return nullptr;
  }
  std::array<ContiguousBuffer, 4> current, suffix;
  for (std::size_t column = 0; column < 4; ++column) {
    if (!current[column].Load(PyTuple_GET_ITEM(current_object, column),
                              "live registry column", 4) ||
        !suffix[column].Load(PyTuple_GET_ITEM(suffix_object, column),
                             "native registry suffix", 4))
      return nullptr;
  }
  const auto current_count = current[0].size<std::uint32_t>();
  const auto suffix_count = suffix[0].size<std::uint32_t>();
  for (std::size_t column = 1; column < 4; ++column) {
    if (current[column].size<std::uint32_t>() != current_count ||
        suffix[column].size<std::uint32_t>() != suffix_count) {
      PyErr_SetString(PyExc_ValueError, "native registry columns differ");
      return nullptr;
    }
  }
  if (schema_count < 1 || schema_count > current_count ||
      schema_count > registry_count || registry_count - schema_count != suffix_count) {
    PyErr_SetString(PyExc_ValueError, "native planner registry identity is inconsistent");
    return nullptr;
  }
  // Byte buffers can be sliced at an unaligned address by compatibility
  // callers. memcpy reads retain exact semantics without undefined loads.
  auto read = [](const ContiguousBuffer& buffer, std::size_t row) {
    std::uint32_t value;
    std::memcpy(&value, static_cast<const char*>(buffer.view.buf) + row * 4, 4);
    return value;
  };
  for (std::size_t offset = 0; offset < suffix_count; ++offset) {
    const auto spec = read(suffix[0], offset);
    const auto mask = read(suffix[1], offset);
    const auto parent = read(suffix[2], offset);
    const auto depth = read(suffix[3], offset);
    if (spec >= static_cast<std::size_t>(PyTuple_GET_SIZE(fields_object))) {
      PyErr_SetString(PyExc_ValueError, "native planner suffix references an unknown spec");
      return nullptr;
    }
    const auto fields = PyLong_AsLongLong(PyTuple_GET_ITEM(fields_object, spec));
    if (fields == -1 && PyErr_Occurred()) return nullptr;
    if (fields < 0 || (fields < 32 && mask >= (std::uint64_t{1} << fields))) {
      PyErr_SetString(PyExc_ValueError, "native planner suffix mask exceeds its spec");
      return nullptr;
    }
    if (parent >= schema_count + offset) {
      PyErr_SetString(PyExc_ValueError, "native planner suffix parent is not already defined");
      return nullptr;
    }
    const auto parent_depth = parent < schema_count
        ? read(current[3], parent) : read(suffix[3], parent - schema_count);
    if (static_cast<std::uint64_t>(depth) !=
        static_cast<std::uint64_t>(parent_depth) + 1) {
      PyErr_SetString(PyExc_ValueError, "native planner suffix depth is inconsistent");
      return nullptr;
    }
  }
  const auto overlap = std::min<std::uint64_t>(current_count, registry_count) -
                       schema_count;
  bool conflict = false;
  for (std::size_t column = 0; column < 4 && overlap != 0; ++column) {
    conflict |= std::memcmp(
        static_cast<const char*>(current[column].view.buf) + schema_count * 4,
        suffix[column].view.buf, overlap * 4) != 0;
  }
  return PyBool_FromLong(conflict);
}

bool SetUnsigned(PyObject* mapping, const char* name, std::uint64_t value) {
  PyObject* object = PyLong_FromUnsignedLongLong(value);
  if (object == nullptr) return false;
  const int result = PyDict_SetItemString(mapping, name, object);
  Py_DECREF(object);
  return result == 0;
}

PyObject* TransferLayoutObject(
    const fa_decode::planner_service::NativeTransferLayout& layout) {
  PyObject* result = PyDict_New();
  if (result == nullptr) return nullptr;
#define SET_LAYOUT_FIELD(field)                                                \
  if (!SetUnsigned(result, #field, layout.field)) {                            \
    Py_DECREF(result);                                                         \
    return nullptr;                                                            \
  }
  SET_LAYOUT_FIELD(logical_bytes)
  SET_LAYOUT_FIELD(input_bytes)
  SET_LAYOUT_FIELD(application_ranges_offset)
  SET_LAYOUT_FIELD(application_range_count)
  SET_LAYOUT_FIELD(active_rows_offset)
  SET_LAYOUT_FIELD(reachable_words_offset)
  SET_LAYOUT_FIELD(productive_words_offset)
  SET_LAYOUT_FIELD(frontier_cells_offset)
  SET_LAYOUT_FIELD(appended_specs_offset)
  SET_LAYOUT_FIELD(appended_masks_offset)
  SET_LAYOUT_FIELD(appended_parents_offset)
  SET_LAYOUT_FIELD(appended_depths_offset)
  SET_LAYOUT_FIELD(default_labels_offset)
  SET_LAYOUT_FIELD(override_labels_offset)
  SET_LAYOUT_FIELD(group_offsets_offset)
  SET_LAYOUT_FIELD(group_ids_offset)
  SET_LAYOUT_FIELD(packed_rows_offset)
  SET_LAYOUT_FIELD(token_ids_offset)
  SET_LAYOUT_FIELD(token_class_ids_offset)
  SET_LAYOUT_FIELD(application_sources_offset)
  SET_LAYOUT_FIELD(application_targets_offset)
  SET_LAYOUT_FIELD(application_groups_offset)
  SET_LAYOUT_FIELD(terminal_offset)
  SET_LAYOUT_FIELD(sampling_group_offsets)
  SET_LAYOUT_FIELD(sampling_group_labels_offset)
  SET_LAYOUT_FIELD(sampling_global_labels_offset)
  SET_LAYOUT_FIELD(sampling_group_origins_offset)
  SET_LAYOUT_FIELD(sampling_public_group_count)
  SET_LAYOUT_FIELD(sampling_edge_label_count)
  SET_LAYOUT_FIELD(sampling_label_count)
  SET_LAYOUT_FIELD(sampling_index_bytes)
  SET_LAYOUT_FIELD(viability_target_offset)
  SET_LAYOUT_FIELD(viability_source_offset)
  SET_LAYOUT_FIELD(group_support_offset)
  SET_LAYOUT_FIELD(active_row_count)
  SET_LAYOUT_FIELD(reachable_word_count)
  SET_LAYOUT_FIELD(productive_word_count)
  SET_LAYOUT_FIELD(frontier_cell_count)
  SET_LAYOUT_FIELD(appended_count)
  SET_LAYOUT_FIELD(default_label_count)
  SET_LAYOUT_FIELD(override_label_count)
  SET_LAYOUT_FIELD(group_offset_count)
  SET_LAYOUT_FIELD(group_id_count)
  SET_LAYOUT_FIELD(packed_row_byte_count)
  SET_LAYOUT_FIELD(packed_class_count)
  SET_LAYOUT_FIELD(token_id_count)
  SET_LAYOUT_FIELD(application_count)
  SET_LAYOUT_FIELD(cell_count)
  SET_LAYOUT_FIELD(group_support_count)
  SET_LAYOUT_FIELD(group_count)
  SET_LAYOUT_FIELD(horizon)
  SET_LAYOUT_FIELD(start_cell)
  SET_LAYOUT_FIELD(group_predicate_ids_offset)
  SET_LAYOUT_FIELD(predicate_count)
#undef SET_LAYOUT_FIELD
  return result;
}

PyObject* PlannerTicketTransferResult(PyObject*, PyObject* args) {
  PyObject* service_object = nullptr;
  unsigned int slot = 0;
  unsigned long long request = 0, generation = 0;
  if (!PyArg_ParseTuple(args, "OIKK", &service_object, &slot, &request,
                        &generation))
    return nullptr;
  auto* service = GetPersistentPlannerService(service_object);
  if (service == nullptr) return nullptr;
  fa_decode::planner_service::NativeTransferView transfer;
  const auto status = service->value->Transfer(
      ParseTicketKey(slot, request, generation), &transfer);
  if (status != fa_decode::planner_service::TicketStatus::kReady) {
    PyErr_Format(PyExc_RuntimeError,
                 "planner transfer unavailable with status %u",
                 static_cast<unsigned>(status));
    return nullptr;
  }
  if (transfer.layout.input_bytes > static_cast<std::uint64_t>(PY_SSIZE_T_MAX))
    return PyErr_NoMemory();
  PyObject* layout = TransferLayoutObject(transfer.layout);
  PyObject* bytes = PyBytes_FromStringAndSize(
      reinterpret_cast<const char*>(transfer.host_data),
      static_cast<Py_ssize_t>(transfer.layout.input_bytes));
  if (layout == nullptr || bytes == nullptr) {
    Py_XDECREF(layout);
    Py_XDECREF(bytes);
    return nullptr;
  }
  PyObject* result = PyTuple_Pack(2, layout, bytes);
  Py_DECREF(layout);
  Py_DECREF(bytes);
  return result;
}

PyObject* DmaDescriptorObject(
    const fa_decode::planner_dma::DmaDescriptor& descriptor) {
  PyObject* result = PyDict_New();
  if (result == nullptr) return nullptr;
  if (!SetUnsigned(result, "status", static_cast<std::uint32_t>(descriptor.status)) ||
      !SetUnsigned(result, "slot", descriptor.key.slot) ||
      !SetUnsigned(result, "request_identity", descriptor.key.request_identity) ||
      !SetUnsigned(result, "generation", descriptor.key.generation) ||
      !SetUnsigned(result, "notify_nanoseconds", descriptor.notify_nanoseconds) ||
      !SetUnsigned(result, "ready_to_event_nanoseconds",
                   descriptor.ready_to_event_nanoseconds) ||
      !SetUnsigned(result, "logical_bytes", descriptor.logical_bytes) ||
      !SetUnsigned(result, "input_bytes", descriptor.input_bytes) ||
      !SetUnsigned(result, "device_address", descriptor.device_address) ||
      !SetUnsigned(result, "copy_count", descriptor.copy_count) ||
      !SetUnsigned(result, "application_bind_count", descriptor.application_bind_count) ||
      !SetUnsigned(result, "error_code", descriptor.error_code)) {
    Py_DECREF(result);
    return nullptr;
  }
  PyObject* elapsed = PyFloat_FromDouble(descriptor.h2d_milliseconds);
  if (elapsed == nullptr ||
      PyDict_SetItemString(result, "h2d_milliseconds", elapsed) != 0) {
    Py_XDECREF(elapsed);
    Py_DECREF(result);
    return nullptr;
  }
  Py_DECREF(elapsed);
  elapsed = PyFloat_FromDouble(descriptor.application_bind_milliseconds);
  if (elapsed == nullptr || PyDict_SetItemString(result, "application_bind_milliseconds", elapsed) != 0) {
    Py_XDECREF(elapsed); Py_DECREF(result); return nullptr;
  }
  Py_DECREF(elapsed);
  return result;
}

PyObject* CreatePersistentPlannerDmaService(PyObject*, PyObject* args) {
  PyObject* planner_object = nullptr;
  unsigned long long slot_bytes = 0;
  int component_timing = 0;
  if (!PyArg_ParseTuple(args, "OK|p", &planner_object, &slot_bytes,
                        &component_timing))
    return nullptr;
  auto* planner = GetPersistentPlannerService(planner_object);
  if (planner == nullptr) return nullptr;
  auto capsule = std::make_unique<PersistentPlannerDmaServiceCapsule>();
  try {
    capsule->value =
        std::make_shared<fa_decode::planner_dma::PersistentPlannerDmaService>(
            planner->value, static_cast<std::size_t>(slot_bytes),
            component_timing != 0);
  } catch (const std::bad_alloc&) {
    return PyErr_NoMemory();
  } catch (const std::exception& error) {
    PyErr_SetString(PyExc_RuntimeError, error.what());
    return nullptr;
  }
  PyObject* result = PyCapsule_New(capsule.get(),
                                   kPersistentPlannerDmaServiceCapsuleName,
                                   DestroyPersistentPlannerDmaService);
  if (result != nullptr) capsule.release();
  return result;
}

PyObject* PersistentPlannerDmaServiceInfo(PyObject*, PyObject* args) {
  PyObject* object = nullptr;
  if (!PyArg_ParseTuple(args, "O", &object)) return nullptr;
  auto* service = GetPersistentPlannerDmaService(object);
  if (service == nullptr) return nullptr;
  return Py_BuildValue("{s:n,s:n,s:n,s:K,s:K,s:O}", "ring_capacity",
                       static_cast<Py_ssize_t>(service->value->ring_capacity()),
                       "slot_bytes",
                       static_cast<Py_ssize_t>(service->value->slot_bytes()),
                       "initial_slot_bytes",
                       static_cast<Py_ssize_t>(service->value->initial_slot_bytes()),
                       "growth_count",
                       static_cast<unsigned long long>(service->value->growth_count()),
                       "total_copy_count",
                       static_cast<unsigned long long>(
                           service->value->total_copy_count()),
                       "closed", service->value->closed() ? Py_True : Py_False);
}

bool ParseDmaTicket(PyObject* args,
                    PersistentPlannerDmaServiceCapsule** service,
                    fa_decode::planner_service::TicketKey* key,
                    unsigned long long* extra = nullptr) {
  PyObject* object = nullptr;
  unsigned int slot = 0;
  unsigned long long request = 0, generation = 0, value = 0;
  if (!PyArg_ParseTuple(args, extra == nullptr ? "OIKK" : "OIKKK", &object,
                        &slot, &request, &generation, &value))
    return false;
  *service = GetPersistentPlannerDmaService(object);
  if (*service == nullptr) return false;
  *key = ParseTicketKey(slot, request, generation);
  if (extra != nullptr) *extra = value;
  return true;
}

PyObject* StagePlannerDmaReplay(PyObject*, PyObject* args) {
  PersistentPlannerDmaServiceCapsule* service = nullptr;
  fa_decode::planner_service::TicketKey key;
  if (!ParseDmaTicket(args, &service, &key)) return nullptr;
  const auto status = fa_decode::planner_dma::StageReplayNotification(
      service->value, key);
  return PyLong_FromUnsignedLong(static_cast<unsigned>(status));
}

PyObject* StagePlannerDmaSerial(PyObject*, PyObject* args) {
  PersistentPlannerDmaServiceCapsule* service = nullptr;
  fa_decode::planner_service::TicketKey key;
  if (!ParseDmaTicket(args, &service, &key)) return nullptr;
  const auto status = service->value->Stage(key);
  return PyLong_FromUnsignedLong(static_cast<unsigned>(status));
}

PyObject* ArmPlannerDmaNow(PyObject*, PyObject* args) {
  PersistentPlannerDmaServiceCapsule* service = nullptr;
  fa_decode::planner_service::TicketKey key;
  if (!ParseDmaTicket(args, &service, &key)) return nullptr;
  const auto status = service->value->ArmAfterReplay(key);
  return PyLong_FromUnsignedLong(static_cast<unsigned>(status));
}

PyObject* NotifyPlannerDmaReplay(PyObject*, PyObject*) {
  const auto status = fa_decode::planner_dma::NotifyCudaGraphReplay();
  return PyLong_FromUnsignedLong(static_cast<unsigned>(status));
}

PyObject* DisarmPlannerDmaReplay(PyObject*, PyObject*) {
  const auto status = fa_decode::planner_dma::DisarmReplayNotification();
  return PyLong_FromUnsignedLong(static_cast<unsigned>(status));
}

PyObject* PollPlannerDmaTicket(PyObject*, PyObject* args) {
  PersistentPlannerDmaServiceCapsule* service = nullptr;
  fa_decode::planner_service::TicketKey key;
  if (!ParseDmaTicket(args, &service, &key)) return nullptr;
  return DmaDescriptorObject(service->value->Poll(key));
}

PyObject* PollPlannerDmaStatus(PyObject*, PyObject* args) {
  PersistentPlannerDmaServiceCapsule* service = nullptr;
  fa_decode::planner_service::TicketKey key;
  if (!ParseDmaTicket(args, &service, &key)) return nullptr;
  return PyLong_FromUnsignedLong(
      static_cast<unsigned>(service->value->Poll(key).status));
}

PyObject* WaitPlannerDmaTicket(PyObject*, PyObject* args) {
  PersistentPlannerDmaServiceCapsule* service = nullptr;
  fa_decode::planner_service::TicketKey key;
  unsigned long long timeout = 0;
  if (!ParseDmaTicket(args, &service, &key, &timeout)) return nullptr;
  fa_decode::planner_dma::DmaDescriptor descriptor;
  Py_BEGIN_ALLOW_THREADS
  descriptor = service->value->WaitEvent(key, timeout);
  Py_END_ALLOW_THREADS
  return DmaDescriptorObject(descriptor);
}

PyObject* WaitPlannerDmaOnStream(PyObject*, PyObject* args) {
  PersistentPlannerDmaServiceCapsule* service = nullptr;
  fa_decode::planner_service::TicketKey key;
  unsigned long long stream = 0;
  if (!ParseDmaTicket(args, &service, &key, &stream)) return nullptr;
  fa_decode::planner_dma::NativeDeviceExecutorDescriptor descriptor;
  fa_decode::planner_dma::DmaStatus status;
  Py_BEGIN_ALLOW_THREADS
  status = service->value->WaitOnModelStream(
      key, static_cast<std::uintptr_t>(stream), &descriptor);
  Py_END_ALLOW_THREADS
  if (status != fa_decode::planner_dma::DmaStatus::kConsumed)
    return PyLong_FromUnsignedLong(static_cast<unsigned>(status));
  PyObject* dma = DmaDescriptorObject(descriptor.descriptor);
  PyObject* layout = TransferLayoutObject(descriptor.layout);
  if (dma == nullptr || layout == nullptr) {
    Py_XDECREF(dma);
    Py_XDECREF(layout);
    return nullptr;
  }
  PyObject* result = PyTuple_Pack(2, dma, layout);
  Py_DECREF(dma);
  Py_DECREF(layout);
  return result;
}

PyObject* RecordPlannerDmaConsumption(PyObject*, PyObject* args) {
  PersistentPlannerDmaServiceCapsule* service = nullptr;
  fa_decode::planner_service::TicketKey key;
  unsigned long long stream = 0;
  if (!ParseDmaTicket(args, &service, &key, &stream)) return nullptr;
  const auto status = service->value->RecordConsumptionComplete(
      key, static_cast<std::uintptr_t>(stream));
  return PyLong_FromUnsignedLong(static_cast<unsigned>(status));
}

PyObject* CreatePlannerDmaBooleanBridge(PyObject*, PyObject* args) {
  PersistentPlannerDmaServiceCapsule* service = nullptr;
  fa_decode::planner_service::TicketKey key;
  if (!ParseDmaTicket(args, &service, &key)) return nullptr;
  const auto descriptor = service->value->Poll(key);
  if (descriptor.status != fa_decode::planner_dma::DmaStatus::kStaged &&
      descriptor.status != fa_decode::planner_dma::DmaStatus::kArmed &&
      descriptor.status != fa_decode::planner_dma::DmaStatus::kWaitingPlanner &&
      descriptor.status != fa_decode::planner_dma::DmaStatus::kEventRecorded) {
    PyErr_Format(PyExc_RuntimeError,
                 "planner DMA bridge unavailable with status %u",
                 static_cast<unsigned>(descriptor.status));
    return nullptr;
  }
  auto bridge = std::make_unique<PlannerDmaBooleanBridge>();
  bridge->service = service->value;
  bridge->key = key;
  bridge->abi = {FA_DECODE_PLANNER_DMA_BRIDGE_ABI, bridge.get(),
                 WaitPlannerDmaBooleanBridge,
                 RecordPlannerDmaBooleanBridge,
                 AbortPlannerDmaBooleanBridge,
                 SamplingSchemaPlannerDmaBridge,
                 WeightedMetadataPlannerDmaBridge};
  PyObject* capsule = PyCapsule_New(&bridge->abi,
                                    FA_DECODE_PLANNER_DMA_BRIDGE_CAPSULE,
                                    DestroyPlannerDmaBooleanBridge);
  if (capsule == nullptr) return nullptr;
  bridge.release();
  return capsule;
}

void DestroyNativeHostSnapshot(PyObject* capsule) {
  auto* value=static_cast<FaDecodeHostSnapshot*>(PyCapsule_GetPointer(capsule,FA_DECODE_HOST_SNAPSHOT_CAPSULE));
  if(value){Py_XDECREF(value->bridge_owner);delete value;}else PyErr_Clear();
}
PyObject* SnapshotPlannerNativeHostInputs(PyObject*,PyObject* args) {
  PyObject* source=nullptr;unsigned long long stream=0;
  if(!PyArg_ParseTuple(args,"OK",&source,&stream))return nullptr;
  auto* abi=static_cast<FaDecodePlannerDmaBridgeV1*>(PyCapsule_GetPointer(source,FA_DECODE_PLANNER_DMA_BRIDGE_CAPSULE));
  if(!abi)return nullptr;
  if(abi->abi_version!=FA_DECODE_PLANNER_DMA_BRIDGE_ABI){PyErr_SetString(PyExc_RuntimeError,"snapshot planner ABI mismatch");return nullptr;}
  auto* bridge=static_cast<PlannerDmaBooleanBridge*>(abi->context);
  bool active=false;
  try{
    auto value=std::make_unique<FaDecodeHostSnapshot>();
    int status=WaitPlannerDmaBooleanBridge(bridge,stream,&value->view,nullptr);
    if(status!=static_cast<int>(fa_decode::planner_dma::DmaStatus::kConsumed))throw std::runtime_error("CPU snapshot requires already bound current model stream");
    active=true;value->bridge_context=reinterpret_cast<std::uint64_t>(bridge);
    if(bridge->service->CopyNativeHostInputs(bridge->key,&value->input)!=fa_decode::planner_dma::DmaStatus::kConsumed)throw std::runtime_error("CPU snapshot lost its live native consumption lease");
    if(value->input.size()!=value->view.input_bytes)throw std::runtime_error("CPU snapshot geometry changed");
    if(RecordPlannerDmaBooleanBridge(bridge,stream)!=static_cast<int>(fa_decode::planner_dma::DmaStatus::kConsumed))throw std::runtime_error("CPU snapshot consumption publication failed");
    active=false;
    PyObject* capsule=PyCapsule_New(value.get(),FA_DECODE_HOST_SNAPSHOT_CAPSULE,DestroyNativeHostSnapshot);
    if(!capsule)return nullptr;
    Py_INCREF(source);value->bridge_owner=source;value.release();return capsule;
  }catch(const std::exception& error){if(active)AbortPlannerDmaBooleanBridge(bridge,stream);PyErr_SetString(PyExc_RuntimeError,error.what());return nullptr;}
}

PyObject* PlannerDmaTicketOperation(PyObject* args, const char* operation) {
  PersistentPlannerDmaServiceCapsule* service = nullptr;
  fa_decode::planner_service::TicketKey key;
  if (!ParseDmaTicket(args, &service, &key)) return nullptr;
  fa_decode::planner_dma::DmaStatus status;
  Py_BEGIN_ALLOW_THREADS
  if (std::strcmp(operation, "cancel") == 0)
    status = service->value->Cancel(key);
  else if (std::strcmp(operation, "release") == 0)
    status = service->value->Release(key);
  else
    status = service->value->SynchronizeForTest(key);
  Py_END_ALLOW_THREADS
  return PyLong_FromUnsignedLong(static_cast<unsigned>(status));
}

PyObject* CancelPlannerDmaTicket(PyObject*, PyObject* args) {
  return PlannerDmaTicketOperation(args, "cancel");
}

PyObject* ReleasePlannerDmaTicket(PyObject*, PyObject* args) {
  return PlannerDmaTicketOperation(args, "release");
}

PyObject* SynchronizePlannerDmaTicketForTest(PyObject*, PyObject* args) {
  return PlannerDmaTicketOperation(args, "synchronize");
}

PyObject* CopyPlannerDmaDeviceBytesForTest(PyObject*, PyObject* args) {
  PersistentPlannerDmaServiceCapsule* service = nullptr;
  fa_decode::planner_service::TicketKey key;
  unsigned long long applications_only = 0;
  if (!ParseDmaTicket(args, &service, &key, PyTuple_Size(args) == 5 ? &applications_only : nullptr)) return nullptr;
  if (applications_only > 1) { PyErr_SetString(PyExc_ValueError, "invalid device test copy mode"); return nullptr; }
  std::vector<std::uint8_t> bytes;
  fa_decode::planner_dma::DmaStatus status;
  Py_BEGIN_ALLOW_THREADS
  status = service->value->CopyDeviceBytesForTest(key, &bytes, applications_only != 0);
  Py_END_ALLOW_THREADS
  if (status != fa_decode::planner_dma::DmaStatus::kEventRecorded &&
      status != fa_decode::planner_dma::DmaStatus::kConsumed) {
    PyErr_Format(PyExc_RuntimeError,
                 "planner DMA device bytes unavailable with status %u",
                 static_cast<unsigned>(status));
    return nullptr;
  }
  if (bytes.size() > static_cast<std::size_t>(PY_SSIZE_T_MAX))
    return PyErr_NoMemory();
  return PyBytes_FromStringAndSize(
      reinterpret_cast<const char*>(bytes.data()),
      static_cast<Py_ssize_t>(bytes.size()));
}

PyObject* ClosePersistentPlannerDmaService(PyObject*, PyObject* args) {
  PyObject* service_object = nullptr;
  if (!PyArg_ParseTuple(args, "O", &service_object)) return nullptr;
  auto* service = GetPersistentPlannerDmaService(service_object);
  if (service == nullptr) return nullptr;
  fa_decode::planner_dma::DmaStatus status;
  Py_BEGIN_ALLOW_THREADS
  status = service->value->Close();
  Py_END_ALLOW_THREADS
  if (status != fa_decode::planner_dma::DmaStatus::kClosed) {
    PyErr_SetString(PyExc_RuntimeError,
                   "planner DMA shutdown could not fence/detach owned storage; retry close");
    return nullptr;
  }
  Py_RETURN_NONE;
}

PyObject* ClosePersistentPlannerService(PyObject*, PyObject* args) {
  PyObject* service_object = nullptr;
  if (!PyArg_ParseTuple(args, "O", &service_object)) return nullptr;
  auto* service = GetPersistentPlannerService(service_object);
  if (service == nullptr) return nullptr;
  Py_BEGIN_ALLOW_THREADS
  service->value->Close();
  Py_END_ALLOW_THREADS
  Py_RETURN_NONE;
}

PyObject* DeduplicateMembershipRows(PyObject*, PyObject* args) {
  PyObject *offset_object, *payload;
  int emit_rows = 0;
  if (!PyArg_ParseTuple(args, "OO|p", &offset_object, &payload, &emit_rows)) return nullptr;
  ContiguousBuffer offsets;
  if (!offsets.Load(offset_object, "membership offsets", 4)) return nullptr;
  if (offsets.size<std::uint32_t>() == 0 || !PyBytes_Check(payload) || !offsets.view.readonly) {
    PyErr_SetString(PyExc_ValueError, "membership dictionary requires immutable bytes");
    return nullptr;
  }
  const auto count = offsets.size<std::uint32_t>() - 1;
  if (count >= UINT32_MAX) {
    PyErr_SetString(PyExc_ValueError, "membership dictionary dimensions changed");
    return nullptr;
  }
  const auto* off = offsets.data<std::uint32_t>();
  const auto* data = PyBytes_AS_STRING(payload);
  const auto bytes = static_cast<std::size_t>(PyBytes_GET_SIZE(payload));
  std::vector<std::uint32_t> mapping, representatives;
  if (!RunWithoutGil([&] {
    if (off[0] != 0 || std::uint64_t(off[count]) * 4 != bytes)
      throw std::invalid_argument("invalid membership dictionary offsets");
    mapping.resize(count);
    std::unordered_map<std::uint64_t, std::uint32_t> heads;
    std::vector<std::uint32_t> next;
    for (std::size_t i = 0; i < count; ++i) {
      if (off[i + 1] < off[i] || std::uint64_t(off[i + 1]) * 4 > bytes)
        throw std::invalid_argument("invalid membership dictionary row bounds");
      // Constant-time bucket hint, never a content identity. Same-sized rows
      // with matching endpoints still require exact bulk equality below.
      const auto size = std::size_t(off[i + 1] - off[i]) * 4;
      std::uint32_t first = 0, last = 0;
      if (size) {
        std::memcpy(&first, data + std::size_t(off[i]) * 4, 4);
        std::memcpy(&last, data + std::size_t(off[i + 1]) * 4 - 4, 4);
      }
      const auto bucket = (std::uint64_t(first) << 32) ^ last ^ size;
      auto entry = heads.try_emplace(bucket, UINT32_MAX);
      auto& head = entry.first->second;
      auto id = head;
      for (; id != UINT32_MAX; id = next[id]) {
        const auto r = representatives[id];
        if (off[r + 1] - off[r] == off[i + 1] - off[i] &&
            (size == 0 || std::memcmp(data + std::size_t(off[r]) * 4,
                                      data + std::size_t(off[i]) * 4, size) == 0)) break;
      }
      if (id == UINT32_MAX) {
        id = static_cast<std::uint32_t>(representatives.size());
        representatives.push_back(static_cast<std::uint32_t>(i));
        next.push_back(head);
        head = id;
      }
      mapping[i] = id;
    }
  }, "membership dictionary construction failed")) return nullptr;
  PyObject* a = BytesFromU32(mapping);
  if (!a) return nullptr;
  PyObject* b = nullptr;
  if (!emit_rows) b = BytesFromU32(representatives);
  else {
    b = PyTuple_New(representatives.size());
    if (b) for (std::size_t i = 0; i < representatives.size(); ++i) {
      const auto r = representatives[i];
      auto* raw = PyBytes_FromStringAndSize(data + static_cast<std::size_t>(off[r])*4,
                                          static_cast<std::size_t>(off[r+1]-off[r])*4);
      if (!raw) { Py_DECREF(b); b = nullptr; break; }
      PyTuple_SET_ITEM(b, i, raw);
    }
  }
  PyObject* result = a && b ? PyTuple_Pack(2, a, b) : nullptr;
  Py_XDECREF(a); Py_XDECREF(b);
  return result;
}

PyObject* RestoreMembershipRows(PyObject*, PyObject* args) {
  PyObject *offset_object, *mapping_object, *rows;
  if (!PyArg_ParseTuple(args, "OOO", &offset_object, &mapping_object, &rows)) return nullptr;
  ContiguousBuffer offsets, mapping;
  if (!offsets.Load(offset_object, "membership offsets", 4) ||
      !mapping.Load(mapping_object, "membership mapping", 4)) return nullptr;
  const auto count = mapping.size<std::uint32_t>();
  if (!PyTuple_Check(rows) || !offsets.view.readonly || !mapping.view.readonly ||
      offsets.size<std::uint32_t>() != count + 1) {
    PyErr_SetString(PyExc_ValueError, "invalid classifier dictionary dimensions"); return nullptr;
  }
  struct Row { const char *data; std::size_t size; };
  std::vector<Row> entries;
  try { entries.reserve(PyTuple_GET_SIZE(rows)); }
  catch (const std::bad_alloc&) { return PyErr_NoMemory(); }
  for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(rows); ++i) {
    auto* raw = PyTuple_GET_ITEM(rows, i);
    if (!PyBytes_Check(raw) || PyBytes_GET_SIZE(raw) % 4) {
      PyErr_SetString(PyExc_ValueError, "invalid classifier dictionary payload"); return nullptr;
    }
    entries.push_back({PyBytes_AS_STRING(raw), static_cast<std::size_t>(PyBytes_GET_SIZE(raw))});
  }
  const auto* off = offsets.data<std::uint32_t>();
  const auto* ids = mapping.data<std::uint32_t>();
  std::size_t bytes = 0;
  if (!RunWithoutGil([&] {
    if (off[0] != 0) throw std::invalid_argument("classifier dictionary offsets must begin at zero");
    for (std::size_t i = 0; i < count; ++i) {
      if (ids[i] >= entries.size() || off[i+1] < off[i] ||
          static_cast<std::uint64_t>(off[i+1]-off[i])*4 != entries[ids[i]].size)
        throw std::invalid_argument("classifier dictionary row length changed");
      if (entries[ids[i]].size > static_cast<std::size_t>(PY_SSIZE_T_MAX) - bytes)
        throw std::overflow_error("classifier dictionary size overflow");
      bytes += entries[ids[i]].size;
    }
    if (static_cast<std::uint64_t>(off[count])*4 != bytes)
      throw std::invalid_argument("classifier dictionary byte count changed");
  }, "classifier dictionary restore failed")) return nullptr;
  auto* data = PyBytes_FromStringAndSize(nullptr, bytes);
  if (!data) return nullptr;
  auto* d = PyBytes_AS_STRING(data);
  // Private output bytes avoid a second full bytearray→bytes copy. Length and
  // index checks above do not recompute any content hashes.
  Py_BEGIN_ALLOW_THREADS
  for (std::size_t i = 0; i < count; ++i) {
    const auto& row = entries[ids[i]];
    if (row.size) std::memcpy(d + static_cast<std::size_t>(off[i])*4, row.data, row.size);
  }
  Py_END_ALLOW_THREADS
  return data;
}

// Cold compiler transaction: borrow immutable membership rows, perform the
// union/check/gather once without the GIL, and publish final uint32 columns.
// No concatenated input, Python token objects, CUDA, or persistent state.
PyObject* BuildDisjointMembershipUnion(PyObject*, PyObject* args) {
  PyObject *ordinary_object, *ordinal_object, *rows;
  if (!PyArg_ParseTuple(args, "OOO", &ordinary_object, &ordinal_object, &rows))
    return nullptr;
  ContiguousBuffer ordinary, ordinals;
  if (!ordinary.Load(ordinary_object, "ordinary IDs", 4) ||
      !ordinals.Load(ordinal_object, "ordinal index", 4)) return nullptr;
  if (!PyTuple_Check(rows) || ordinary.size<std::uint32_t>() > INT32_MAX) {
    PyErr_SetString(PyExc_ValueError, "membership union requires bounded columns and tuple rows");
    return nullptr;
  }
  std::vector<std::pair<const std::uint8_t*, std::size_t>> spans;
  std::size_t count = 0;
  try {
    spans.reserve(static_cast<std::size_t>(PyTuple_GET_SIZE(rows)));
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(rows); ++i) {
      PyObject* row = PyTuple_GET_ITEM(rows, i);
      if (!PyBytes_CheckExact(row) || PyBytes_GET_SIZE(row) % 4 != 0) {
        PyErr_SetString(PyExc_ValueError, "membership union requires immutable u32be rows");
        return nullptr;
      }
      const auto length = static_cast<std::size_t>(PyBytes_GET_SIZE(row)) / 4;
      if (length > ordinary.size<std::uint32_t>() - count) {
        PyErr_SetString(PyExc_ValueError, "packed kernel partition override memberships are not disjoint");
        return nullptr;
      }
      count += length;
      spans.emplace_back(reinterpret_cast<const std::uint8_t*>(PyBytes_AS_STRING(row)), length);
    }
  } catch (const std::bad_alloc&) {
    return PyErr_NoMemory();
  }
  if (count > static_cast<std::size_t>(PY_SSIZE_T_MAX) / 4) return PyErr_NoMemory();
  PyObject* members = PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(4 * count));
  if (members == nullptr) return nullptr;
  PyObject* positions = PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(4 * count));
  if (positions == nullptr) { Py_DECREF(members); return nullptr; }
  char* member_output = PyBytes_AS_STRING(members);
  char* position_output = PyBytes_AS_STRING(positions);
  const auto* universe = ordinary.data<std::uint32_t>();
  const auto* index = ordinals.data<std::int32_t>();
  const auto universe_size = ordinary.size<std::uint32_t>();
  const auto index_size = ordinals.size<std::int32_t>();
  int error = 0;
  Py_BEGIN_ALLOW_THREADS
  try {
    std::vector<std::uint8_t> present(universe_size, 0);
    for (const auto& span : spans) {
      for (std::size_t j = 0; j < span.second; ++j) {
        const auto token = fa_decode::planner::ReadBigEndianU32(span.first + 4 * j);
        if (token >= index_size || index[token] < 0 ||
            static_cast<std::size_t>(index[token]) >= universe_size ||
            universe[index[token]] != token) { error = 1; break; }
        if (present[index[token]]) { error = 2; break; }
        present[index[token]] = 1;
      }
      if (error) break;
    }
    std::size_t cursor = 0;
    if (!error) {
      for (std::size_t i = 0; i < universe_size; ++i) {
        if (i && universe[i] <= universe[i - 1]) { error = 3; break; }
        if (!present[i]) continue;
        const auto ordinal = static_cast<std::uint32_t>(i);
        std::memcpy(member_output + 4 * cursor, universe + i, 4);
        std::memcpy(position_output + 4 * cursor, &ordinal, 4);
        ++cursor;
      }
      if (!error && cursor != count) error = 2;
    }
  } catch (const std::bad_alloc&) {
    error = 4;
  } catch (...) {
    error = 5;
  }
  Py_END_ALLOW_THREADS
  if (error) {
    Py_DECREF(members); Py_DECREF(positions);
    if (error == 4) return PyErr_NoMemory();
    PyErr_SetString(PyExc_ValueError, error == 1
        ? "packed override token is outside the ordinary universe"
        : error == 2 ? "packed kernel partition override memberships are not disjoint"
        : error == 3 ? "ordinary token universe is not strictly sorted"
        : "native membership union failed");
    return nullptr;
  }
  PyObject* result = PyTuple_Pack(2, members, positions);
  Py_DECREF(members); Py_DECREF(positions);
  return result;
}

PyMethodDef kMethods[] = {
    {"snapshot_planner_native_host_inputs", SnapshotPlannerNativeHostInputs,METH_VARARGS,
     "Own an exact CPU input snapshot under the current native bridge lease; no D2H."},
    {"pack_projection_tables", PackProjectionTables, METH_O,
     "Pack immutable effect ID tables without Python generator staging."},
    {"build_projected_signature_csr", BuildSignatureCsr, METH_VARARGS,
     "Fuse sparse signature grouping, effect projection and final selector CSR."},
    {"build_disjoint_membership_union", BuildDisjointMembershipUnion, METH_VARARGS,
     "Borrow packed rows and build final union/ordinal columns without the GIL."},
    {"restore_membership_rows", RestoreMembershipRows, METH_VARARGS,
     "Restore final classifier payload columns directly without Python row scatter."},
    {"deduplicate_membership_rows", DeduplicateMembershipRows, METH_VARARGS,
     "Intern exact membership slices without copying duplicate payload rows."},
    {"project_signature_rows", ProjectSignatureRows, METH_VARARGS,
     "Gather effect IDs and intern descriptors in stable encounter order."},
    {"canonicalize_u32_rows", CanonicalizeU32Rows, METH_VARARGS,
     "Intern packed uint32 rows in numeric lexicographic order."},
    {"build_signature_csr", BuildSignatureCsr, METH_VARARGS,
     "Merge sparse signature columns into canonical grouped token CSR."},
    {"create_rerootable_schema_snapshot", CreateRerootableSchemaSnapshot,
     METH_VARARGS, "Create a unified immutable native schema snapshot."},
    {"rerootable_schema_snapshot_info", RerootableSchemaSnapshotInfo,
     METH_VARARGS, "Describe a unified immutable native schema snapshot."},
    {"schema_snapshot_owned_bytes", SchemaSnapshotOwnedBytes,
     METH_O, "Count known capsule-owned schema allocations without traversal."},
    {"schema_snapshot_allocation_parts", SchemaSnapshotAllocationParts,
     METH_O, "Separate exclusive schema allocations from immutable shared dictionaries."},
    {"schema_snapshot_exclusion_buffer", SchemaSnapshotExclusionBuffer,
     METH_O, "Read-only zero-copy exclusion column retaining its native owner."},
    {"schema_snapshot_graph_buffers", SchemaSnapshotGraphBuffers,
     METH_O, "Read-only zero-copy graph columns retaining their native owner."},
    {"schema_snapshot_protocol_coordinates", SchemaSnapshotProtocolCoordinates,
     METH_O, "Read native initial/padding coordinates, or None for a legacy descriptor."},
    {"create_schema_request", CreateSchemaRequest, METH_O,
     "Create an isolated native finite-choice registry for one request."},
    {"fork_schema_request", ForkSchemaRequest, METH_O, "Stage an immutable native registry transaction."},
    {"schema_choice_specs", SchemaChoiceSpecs, METH_O, "Borrow native finite-choice specification columns."},
    {"intern_schema_request", InternSchemaRequest, METH_VARARGS, "Intern one request-local choice frame."},
    {"schema_request_columns", SchemaRequestColumns, METH_O,
     "Borrow immutable native request registry columns with generation ownership."},
    {"adopt_schema_request", AdoptSchemaRequest, METH_VARARGS,
     "Transactionally adopt a native suffix without touching the compiler."},
    {"replay_schema_request", ReplaySchemaRequest, METH_VARARGS,
     "Exact CPU replay directly over the immutable native token program."},
    {"schema_snapshot_core_flags", SchemaSnapshotCoreFlags,
     METH_VARARGS, "Read native per-core protocol/terminal flags."},
    {"schema_snapshot_scalar_flags", SchemaSnapshotScalarFlags,
     METH_O, "Borrow native semantic scalar edge flags without Python edge reconstruction."},
    {"schema_snapshot_replay_semantics", SchemaSnapshotReplaySemantics, METH_O,
     "Borrow immutable native token-edge semantic provenance columns."},
    {"schema_snapshot_kernel_columns", SchemaSnapshotKernelColumns, METH_O,
     "Borrow native kernel recipes without rebuilding cached Python entries."},
    {"schema_execution_columns", SchemaExecutionColumns, METH_O, "Borrow native execution recipes."},
    {"schema_prefix_rank_rows", SchemaPrefixRankRows, METH_VARARGS,
     "Build bounded request-local rank rows directly from native packed schema."},
    {"classify_schema_group_rows", ClassifySchemaGroupRows, METH_VARARGS, "Classify from the native schema dictionary."},
    {"schema_cancellation_columns", SchemaCancellationColumns, METH_VARARGS, "Build request-local cancellation from native schema columns."},
    {"schema_exclusion_tokens", SchemaExclusionTokens, METH_VARARGS,
     "Export only requested CPU fallback token rows from the shared ordinal dictionary."},
    {"schema_partition_members", SchemaPartitionMembers, METH_VARARGS,
     "Project transient fallback memberships from the canonical class dictionary."},
    {"schema_snapshot_runtime_geometry", SchemaSnapshotRuntimeGeometry,
     METH_O, "Read native runtime capacities without a legacy Python base."},
    {"schema_snapshot_state_row", SchemaSnapshotStateRow,
     METH_VARARGS, "Resolve a grammar coordinate directly in the native schema."},
    {"serialize_rerootable_schema_snapshot", SerializeRerootableSchemaSnapshot,
     METH_VARARGS, "Export universal native columns, never runtime state."},
    {"deserialize_rerootable_schema_snapshot", DeserializeRerootableSchemaSnapshot,
     METH_VARARGS, "Restore universal columns without rebuilding indexes."},
    {"create_persistent_planner_service", CreatePersistentPlannerService,
     METH_VARARGS, "Create a bounded persistent CPU-only planner service."},
    {"persistent_planner_service_info", PersistentPlannerServiceInfo,
     METH_VARARGS, "Describe bounded native service ownership."},
    {"reserve_planner_ticket", ReservePlannerTicket, METH_VARARGS,
     "Reserve and stage one bounded native planner ticket."},
    {"reserve_schema_planner_ticket", ReserveSchemaPlannerTicket, METH_VARARGS,
     "Reserve one snapshot-derived ticket without dynamic input buffers."},
    {"arm_planner_ticket", ArmPlannerTicket, METH_VARARGS,
     "Publish one reserved ticket to the native worker."},
    {"poll_planner_ticket", PollPlannerTicket, METH_VARARGS,
     "Poll the POD status of one native ticket."},
    {"wait_planner_ticket", WaitPlannerTicket, METH_VARARGS,
     "Wait for one native ticket without holding the GIL."},
    {"cancel_planner_ticket", CancelPlannerTicket, METH_VARARGS,
     "Cancel one native ticket fail-closed."},
    {"release_planner_ticket", ReleasePlannerTicket, METH_VARARGS,
     "Invalidate and clear one completed native ticket."},
    {"planner_ticket_result", PlannerTicketResult, METH_VARARGS,
     "Copy one ready native POD result into Python-owned bytes."},
    {"planner_ticket_topology_result", PlannerTicketTopologyResult,
     METH_VARARGS,
     "Copy only one terminal ticket's compact authoritative topology."},
    {"validate_planner_registry_suffix", ValidatePlannerRegistrySuffix,
     METH_VARARGS,
     "Validate immutable registry suffix columns and report live-ID conflict."},
    {"planner_ticket_transfer_result", PlannerTicketTransferResult,
     METH_VARARGS,
     "Copy the fixed native transfer slab for focused compatibility tests."},
    {"consume_planner_ticket_boolean_into", ConsumePlannerTicketBooleanInto,
     METH_VARARGS,
     "Consume a READY native executor into caller-owned Boolean outputs."},
    {"replay_planner_ticket", ReplayPlannerTicket, METH_VARARGS,
     "Replay a token tape over the live native executor without Python callbacks."},
    {"close_persistent_planner_service", ClosePersistentPlannerService,
     METH_VARARGS, "Close the persistent planner worker and pending tickets."},
    {"create_persistent_planner_dma_service",
     CreatePersistentPlannerDmaService, METH_VARARGS,
     "Create prewarmed pinned/device slots and a native DMA dispatcher."},
    {"persistent_planner_dma_service_info", PersistentPlannerDmaServiceInfo,
     METH_VARARGS, "Describe native DMA service ownership and copy count."},
    {"stage_planner_dma_replay", StagePlannerDmaReplay, METH_VARARGS,
     "Stage a one-shot ticket for the next CUDA Graph replay return."},
    {"stage_planner_dma_serial", StagePlannerDmaSerial, METH_VARARGS,
     "Stage a strict native serial ticket without a replay callback."},
    {"arm_planner_dma_now", ArmPlannerDmaNow, METH_VARARGS,
     "Arm one already staged strict native serial ticket."},
    {"notify_planner_dma_replay", NotifyPlannerDmaReplay, METH_NOARGS,
     "Consume and arm the one-shot ticket after CUDA Graph replay."},
    {"disarm_planner_dma_replay", DisarmPlannerDmaReplay, METH_NOARGS,
     "Cancel a pending one-shot replay notification."},
    {"poll_planner_dma_ticket", PollPlannerDmaTicket, METH_VARARGS,
     "Poll native planner DMA publication."},
    {"poll_planner_dma_status", PollPlannerDmaStatus, METH_VARARGS,
     "Poll only the native planner DMA status."},
    {"wait_planner_dma_ticket", WaitPlannerDmaTicket, METH_VARARGS,
     "Wait for a reusable DMA completion event to be recorded."},
    {"wait_planner_dma_on_stream", WaitPlannerDmaOnStream, METH_VARARGS,
     "Make the model stream wait on DMA and publish typed device offsets."},
    {"record_planner_dma_consumption", RecordPlannerDmaConsumption,
     METH_VARARGS,
     "Record final solver consumption on the authoritative model stream."},
    {"create_planner_dma_boolean_bridge", CreatePlannerDmaBooleanBridge,
     METH_VARARGS,
     "Create a request-owned native Boolean solver bridge capsule."},
    {"cancel_planner_dma_ticket", CancelPlannerDmaTicket, METH_VARARGS,
     "Cancel a request-owned planner DMA ticket."},
    {"release_planner_dma_ticket", ReleasePlannerDmaTicket, METH_VARARGS,
     "Release a completed planner DMA ticket and invalidate its slot."},
    {"synchronize_planner_dma_ticket_for_test",
     SynchronizePlannerDmaTicketForTest, METH_VARARGS,
     "Synchronize a DMA event only for focused component tests."},
    {"copy_planner_dma_device_bytes_for_test",
     CopyPlannerDmaDeviceBytesForTest, METH_VARARGS,
     "Copy one device slab back only for focused exactness tests."},
    {"close_persistent_planner_dma_service",
     ClosePersistentPlannerDmaService, METH_VARARGS,
     "Close and release prewarmed native DMA resources."},
    {"build_classifier_block_plan", BuildClassifierBlockPlan, METH_VARARGS,
     "Build active label remap and label-to-group CSR without the GIL."},
    {"classify_packed_group_rows", ClassifyPackedGroupRows, METH_VARARGS,
     "Classify tokens and pack request-local group rows without the GIL."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef kModule = {
    PyModuleDef_HEAD_INIT,
    "_packed_rows",
    "Packed native compiler primitives.",
    -1,
    kMethods,
};

}  // namespace

PyMODINIT_FUNC PyInit__packed_rows() {
  PyObject* module = PyModule_Create(&kModule);
  if (module == nullptr) return nullptr;
  PyObject* type = PyType_FromSpec(&kSchemaColumnSpec);
  if (type == nullptr || PyModule_AddObject(module, "_SchemaColumnOwner", type) < 0) {
    Py_XDECREF(type);
    Py_DECREF(module);
    return nullptr;
  }
  return module;
}
