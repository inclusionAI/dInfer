#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "choice_frontier_core.hpp"

namespace {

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
  if (reinterpret_cast<std::uintptr_t>(output->value.buf) % item_size != 0) {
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

unsigned LeastSignificantBit(std::uint8_t value) {
  unsigned bit = 0;
  while ((value & 1U) == 0) {
    value >>= 1;
    ++bit;
  }
  return bit;
}

struct EnvironmentKey {
  std::uint32_t spec;
  std::uint32_t mask;
  std::uint32_t parent;

  bool operator==(const EnvironmentKey& other) const {
    return spec == other.spec && mask == other.mask && parent == other.parent;
  }
};

struct EnvironmentKeyHash {
  std::size_t operator()(const EnvironmentKey& key) const {
    std::uint64_t value = key.spec;
    value = (value ^ (static_cast<std::uint64_t>(key.mask) << 21)) *
            0x9e3779b97f4a7c15ULL;
    value ^= static_cast<std::uint64_t>(key.parent) +
             0x9e3779b97f4a7c15ULL + (value << 6) + (value >> 2);
    return static_cast<std::size_t>(value);
  }
};

struct Registry {
  std::vector<std::uint32_t> specs;
  std::vector<std::uint32_t> masks;
  std::vector<std::uint32_t> parents;
  std::vector<std::uint32_t> depths;
  std::unordered_map<EnvironmentKey, std::uint32_t, EnvironmentKeyHash> ids;

  std::uint32_t Intern(std::uint32_t spec, std::uint32_t mask,
                       std::uint32_t parent) {
    const EnvironmentKey key{spec, mask, parent};
    const auto known = ids.find(key);
    if (known != ids.end()) {
      return known->second;
    }
    if (specs.size() >= std::numeric_limits<std::uint32_t>::max()) {
      throw std::overflow_error("choice environment exceeds uint32 IDs");
    }
    const std::uint32_t result = static_cast<std::uint32_t>(specs.size());
    specs.push_back(spec);
    masks.push_back(mask);
    parents.push_back(parent);
    depths.push_back(depths[parent] + 1);
    ids.emplace(key, result);
    return result;
  }
};

struct Program {
  const std::uint32_t* effect_step_offsets;
  const std::uint32_t* step_program_offsets;
  const std::uint8_t* step_commits;
  const std::uint32_t* program_op_offsets;
  const std::uint8_t* op_kinds;
  const std::uint32_t* op_specs;
  const std::int32_t* op_fields;
  const std::uint32_t* spec_field_counts;
  const std::uint32_t* spec_required_masks;
};

bool ApplyOp(Registry* registry, const Program& program, std::uint32_t source,
             std::uint32_t op_index, std::uint32_t* target) {
  const std::uint8_t kind = program.op_kinds[op_index];
  const std::uint32_t spec = program.op_specs[op_index];
  if (kind == 0) {
    *target = registry->Intern(spec, 0, source);
    return true;
  }
  if (source == 0 || registry->specs[source] != spec) {
    return false;
  }
  const std::uint32_t seen = registry->masks[source];
  if (kind == 1 || kind == 2) {
    const std::int32_t field = program.op_fields[op_index];
    if ((kind == 1 && seen != 0) || (kind == 2 && seen == 0)) {
      return false;
    }
    const std::uint32_t field_bit = std::uint32_t{1} << field;
    if ((seen & field_bit) != 0) {
      return false;
    }
    *target = registry->Intern(spec, seen | field_bit,
                               registry->parents[source]);
    return true;
  }
  if ((seen & program.spec_required_masks[spec]) !=
      program.spec_required_masks[spec]) {
    return false;
  }
  *target = registry->parents[source];
  return true;
}

bool ApplyProgram(Registry* registry, const Program& program,
                  std::uint32_t source, std::uint32_t program_index,
                  std::uint32_t* target) {
  std::uint32_t current = source;
  for (std::uint32_t op = program.program_op_offsets[program_index];
       op < program.program_op_offsets[program_index + 1]; ++op) {
    if (!ApplyOp(registry, program, current, op, &current)) {
      return false;
    }
  }
  *target = current;
  return true;
}

bool ApplyEffect(Registry* registry, const Program& program,
                 std::uint32_t source, std::uint32_t effect,
                 std::uint32_t* target) {
  std::uint32_t current = source;
  for (std::uint32_t step = program.effect_step_offsets[effect];
       step < program.effect_step_offsets[effect + 1]; ++step) {
    bool valid = false;
    std::uint32_t first_target = 0;
    for (std::uint32_t candidate = program.step_program_offsets[step];
         candidate < program.step_program_offsets[step + 1]; ++candidate) {
      std::uint32_t candidate_target = 0;
      if (ApplyProgram(registry, program, current, candidate,
                       &candidate_target)) {
        if (!valid) {
          first_target = candidate_target;
        }
        valid = true;
      }
    }
    if (!valid) {
      return false;
    }
    if (program.step_commits[step] != 0) {
      current = first_target;
    }
  }
  *target = current;
  return true;
}

void SetBit(std::vector<std::uint8_t>* values, std::uint32_t bit) {
  const std::size_t byte = bit >> 3;
  if (values->size() <= byte) {
    values->resize(byte + 1, 0);
  }
  (*values)[byte] |= static_cast<std::uint8_t>(1U << (bit & 7));
}

PyObject* BytesFromU32(const std::vector<std::uint32_t>& values,
                       std::size_t start) {
  if (start == values.size()) {
    return PyBytes_FromStringAndSize(nullptr, 0);
  }
  return PyBytes_FromStringAndSize(
      reinterpret_cast<const char*>(values.data() + start),
      static_cast<Py_ssize_t>((values.size() - start) * sizeof(std::uint32_t)));
}

PyObject* BytesFromU32(const std::uint32_t* values, std::size_t count) {
  if (count == 0) return PyBytes_FromStringAndSize(nullptr, 0);
  if (values == nullptr ||
      count > static_cast<std::size_t>(PY_SSIZE_T_MAX) /
                  sizeof(std::uint32_t)) {
    PyErr_SetString(PyExc_OverflowError,
                    "packed uint32 result exceeds Python byte limits");
    return nullptr;
  }
  return PyBytes_FromStringAndSize(
      reinterpret_cast<const char*>(values),
      static_cast<Py_ssize_t>(count * sizeof(std::uint32_t)));
}

PyObject* ApplyChoiceFrontierBatch(PyObject*, PyObject* args) {
  PyObject *spec_field_counts_object, *spec_required_masks_object;
  PyObject *registry_specs_object, *registry_masks_object;
  PyObject *registry_parents_object, *registry_depths_object;
  PyObject *effect_step_offsets_object, *step_program_offsets_object;
  PyObject *step_commits_object, *program_op_offsets_object;
  PyObject *op_kinds_object, *op_specs_object, *op_fields_object;
  PyObject *request_effects_object, *request_bitsets_object;
  if (!PyArg_ParseTuple(
          args, "OOOOOOOOOOOOOOO", &spec_field_counts_object,
          &spec_required_masks_object, &registry_specs_object,
          &registry_masks_object, &registry_parents_object,
          &registry_depths_object, &effect_step_offsets_object,
          &step_program_offsets_object, &step_commits_object,
          &program_op_offsets_object, &op_kinds_object, &op_specs_object,
          &op_fields_object, &request_effects_object,
          &request_bitsets_object)) {
    return nullptr;
  }

  Buffer spec_field_counts, spec_required_masks, registry_specs;
  Buffer registry_masks, registry_parents, registry_depths;
  Buffer effect_step_offsets, step_program_offsets, step_commits;
  Buffer program_op_offsets, op_kinds, op_specs, op_fields, request_effects;
  if (!AcquireBuffer(spec_field_counts_object, 4, "spec field counts",
                     &spec_field_counts) ||
      !AcquireBuffer(spec_required_masks_object, 4, "spec required masks",
                     &spec_required_masks) ||
      !AcquireBuffer(registry_specs_object, 4, "registry specs",
                     &registry_specs) ||
      !AcquireBuffer(registry_masks_object, 4, "registry masks",
                     &registry_masks) ||
      !AcquireBuffer(registry_parents_object, 4, "registry parents",
                     &registry_parents) ||
      !AcquireBuffer(registry_depths_object, 4, "registry depths",
                     &registry_depths) ||
      !AcquireBuffer(effect_step_offsets_object, 4, "effect offsets",
                     &effect_step_offsets) ||
      !AcquireBuffer(step_program_offsets_object, 4, "step offsets",
                     &step_program_offsets) ||
      !AcquireBuffer(step_commits_object, 1, "step commits", &step_commits) ||
      !AcquireBuffer(program_op_offsets_object, 4, "program offsets",
                     &program_op_offsets) ||
      !AcquireBuffer(op_kinds_object, 1, "operation kinds", &op_kinds) ||
      !AcquireBuffer(op_specs_object, 4, "operation specs", &op_specs) ||
      !AcquireBuffer(op_fields_object, 4, "operation fields", &op_fields) ||
      !AcquireBuffer(request_effects_object, 4, "request effects",
                     &request_effects)) {
    return nullptr;
  }

  const std::size_t spec_count = Size<std::uint32_t>(spec_field_counts);
  const std::size_t registry_count = Size<std::uint32_t>(registry_specs);
  const std::size_t effect_offset_count =
      Size<std::uint32_t>(effect_step_offsets);
  const std::size_t step_count = Size<std::uint8_t>(step_commits);
  const std::size_t program_offset_count =
      Size<std::uint32_t>(program_op_offsets);
  const std::size_t op_count = Size<std::uint8_t>(op_kinds);
  const std::size_t request_count = Size<std::uint32_t>(request_effects);
  if (spec_count != Size<std::uint32_t>(spec_required_masks) ||
      registry_count == 0 ||
      registry_count > std::numeric_limits<std::uint32_t>::max() ||
      registry_count != Size<std::uint32_t>(registry_masks) ||
      registry_count != Size<std::uint32_t>(registry_parents) ||
      registry_count != Size<std::uint32_t>(registry_depths) ||
      effect_offset_count == 0 || program_offset_count == 0 ||
      op_count != Size<std::uint32_t>(op_specs) ||
      op_count != Size<std::int32_t>(op_fields) ||
      Size<std::uint32_t>(step_program_offsets) != step_count + 1 ||
      !OrderedOffsets(Data<std::uint32_t>(effect_step_offsets),
                      effect_offset_count, static_cast<std::uint32_t>(step_count)) ||
      !OrderedOffsets(Data<std::uint32_t>(step_program_offsets), step_count + 1,
                      static_cast<std::uint32_t>(program_offset_count - 1)) ||
      !OrderedOffsets(Data<std::uint32_t>(program_op_offsets),
                      program_offset_count, static_cast<std::uint32_t>(op_count))) {
    PyErr_SetString(PyExc_ValueError, "packed choice frontier shapes are inconsistent");
    return nullptr;
  }

  const auto* step_offsets_for_validation =
      Data<std::uint32_t>(step_program_offsets);
  for (std::size_t step = 0; step < step_count; ++step) {
    const std::uint32_t program_count =
        step_offsets_for_validation[step + 1] -
        step_offsets_for_validation[step];
    if (program_count == 0 ||
        (Data<std::uint8_t>(step_commits)[step] != 0 &&
         program_count != 1)) {
      PyErr_SetString(PyExc_ValueError,
                      "packed choice step is empty or nondeterministic");
      return nullptr;
    }
  }

  PyObject* request_bitsets =
      PySequence_Fast(request_bitsets_object, "request bitsets must be a sequence");
  if (request_bitsets == nullptr) {
    return nullptr;
  }
  if (static_cast<std::size_t>(PySequence_Fast_GET_SIZE(request_bitsets)) !=
      request_count) {
    Py_DECREF(request_bitsets);
    PyErr_SetString(PyExc_ValueError,
                    "one source bitset is required per choice request");
    return nullptr;
  }
  std::vector<std::vector<std::uint8_t>> source_bitsets(request_count);
  for (std::size_t request = 0; request < request_count; ++request) {
    PyObject* item = PySequence_Fast_GET_ITEM(request_bitsets, request);
    if (!PyBytes_Check(item)) {
      Py_DECREF(request_bitsets);
      PyErr_SetString(PyExc_TypeError, "source bitsets must be bytes");
      return nullptr;
    }
    const auto* data = reinterpret_cast<const std::uint8_t*>(PyBytes_AS_STRING(item));
    source_bitsets[request].assign(data, data + PyBytes_GET_SIZE(item));
  }
  Py_DECREF(request_bitsets);

  const auto* field_counts = Data<std::uint32_t>(spec_field_counts);
  const auto* required_masks = Data<std::uint32_t>(spec_required_masks);
  const auto* registry_spec_values = Data<std::uint32_t>(registry_specs);
  const auto* registry_mask_values = Data<std::uint32_t>(registry_masks);
  const auto* registry_parent_values = Data<std::uint32_t>(registry_parents);
  const auto* registry_depth_values = Data<std::uint32_t>(registry_depths);
  const auto* effect_offsets = Data<std::uint32_t>(effect_step_offsets);
  const auto* step_offsets = Data<std::uint32_t>(step_program_offsets);
  const auto* commits = Data<std::uint8_t>(step_commits);
  const auto* program_offsets = Data<std::uint32_t>(program_op_offsets);
  const auto* kinds = Data<std::uint8_t>(op_kinds);
  const auto* op_spec_values = Data<std::uint32_t>(op_specs);
  const auto* fields = Data<std::int32_t>(op_fields);
  const auto* requested_effects = Data<std::uint32_t>(request_effects);

  for (std::size_t spec = 0; spec < spec_count; ++spec) {
    if (field_counts[spec] > 30 ||
        (required_masks[spec] >> field_counts[spec]) != 0) {
      PyErr_SetString(PyExc_ValueError, "choice spec exceeds the packed uint32 domain");
      return nullptr;
    }
  }
  for (std::size_t op = 0; op < op_count; ++op) {
    if (kinds[op] > 3 || op_spec_values[op] >= spec_count ||
        ((kinds[op] == 1 || kinds[op] == 2) &&
         (fields[op] < 0 ||
          static_cast<std::uint32_t>(fields[op]) >=
              field_counts[op_spec_values[op]]))) {
      PyErr_SetString(PyExc_ValueError, "choice operation is outside its spec");
      return nullptr;
    }
  }
  for (std::size_t program_index = 0;
       program_index + 1 < program_offset_count; ++program_index) {
    if (Data<std::uint32_t>(program_op_offsets)[program_index] ==
        Data<std::uint32_t>(program_op_offsets)[program_index + 1]) {
      PyErr_SetString(PyExc_ValueError,
                      "packed choice programs must not be empty");
      return nullptr;
    }
  }
  const std::uint32_t effect_count =
      static_cast<std::uint32_t>(effect_offset_count - 1);
  for (std::size_t request = 0; request < request_count; ++request) {
    if (requested_effects[request] >= effect_count) {
      PyErr_SetString(PyExc_ValueError, "choice request references an unknown effect");
      return nullptr;
    }
  }

  Registry registry;
  registry.specs.assign(registry_spec_values,
                        registry_spec_values + registry_count);
  registry.masks.assign(registry_mask_values,
                        registry_mask_values + registry_count);
  registry.parents.assign(registry_parent_values,
                          registry_parent_values + registry_count);
  registry.depths.assign(registry_depth_values,
                         registry_depth_values + registry_count);
  registry.ids.reserve(registry_count * 2);
  for (std::uint32_t environment = 1; environment < registry_count;
       ++environment) {
    const std::uint32_t spec = registry.specs[environment];
    const std::uint32_t parent = registry.parents[environment];
    if (spec >= spec_count || parent >= environment ||
        registry.masks[environment] >= (std::uint32_t{1} << field_counts[spec]) ||
        registry.depths[environment] != registry.depths[parent] + 1) {
      PyErr_SetString(PyExc_ValueError, "choice registry columns are inconsistent");
      return nullptr;
    }
    registry.ids.emplace(
        EnvironmentKey{spec, registry.masks[environment], parent}, environment);
  }

  Program program{effect_offsets, step_offsets, commits, program_offsets,
                  kinds,          op_spec_values, fields, field_counts,
                  required_masks};
  std::vector<std::vector<std::uint8_t>> target_bitsets(request_count);
  std::string failure;
  Py_BEGIN_ALLOW_THREADS
  try {
    for (std::size_t request = 0; request < request_count; ++request) {
      const auto& source = source_bitsets[request];
      auto& target_bits = target_bitsets[request];
      for (std::size_t byte_index = 0; byte_index < source.size(); ++byte_index) {
        std::uint8_t byte = source[byte_index];
        while (byte != 0) {
          const unsigned bit = LeastSignificantBit(byte);
          const std::uint64_t source_id = byte_index * 8 + bit;
          if (source_id >= registry.specs.size()) {
            throw std::invalid_argument(
                "source bitset references an unknown choice environment");
          }
          std::uint32_t target = 0;
          if (ApplyEffect(&registry, program, static_cast<std::uint32_t>(source_id),
                          requested_effects[request], &target)) {
            SetBit(&target_bits, target);
          }
          byte &= static_cast<std::uint8_t>(byte - 1);
        }
      }
    }
  } catch (const std::exception& error) {
    failure = error.what();
  }
  Py_END_ALLOW_THREADS
  if (!failure.empty()) {
    PyErr_SetString(PyExc_ValueError, failure.c_str());
    return nullptr;
  }

  PyObject* target_tuple = PyTuple_New(static_cast<Py_ssize_t>(request_count));
  if (target_tuple == nullptr) {
    return nullptr;
  }
  for (std::size_t request = 0; request < request_count; ++request) {
    const auto& target = target_bitsets[request];
    PyObject* payload = PyBytes_FromStringAndSize(
        reinterpret_cast<const char*>(target.data()),
        static_cast<Py_ssize_t>(target.size()));
    if (payload == nullptr) {
      Py_DECREF(target_tuple);
      return nullptr;
    }
    PyTuple_SET_ITEM(target_tuple, static_cast<Py_ssize_t>(request), payload);
  }
  PyObject* appended_specs = BytesFromU32(registry.specs, registry_count);
  PyObject* appended_masks = BytesFromU32(registry.masks, registry_count);
  PyObject* appended_parents = BytesFromU32(registry.parents, registry_count);
  PyObject* appended_depths = BytesFromU32(registry.depths, registry_count);
  if (appended_specs == nullptr || appended_masks == nullptr ||
      appended_parents == nullptr || appended_depths == nullptr) {
    Py_DECREF(target_tuple);
    Py_XDECREF(appended_specs);
    Py_XDECREF(appended_masks);
    Py_XDECREF(appended_parents);
    Py_XDECREF(appended_depths);
    return nullptr;
  }
  PyObject* result = PyTuple_Pack(5, target_tuple, appended_specs,
                                  appended_masks, appended_parents,
                                  appended_depths);
  Py_DECREF(target_tuple);
  Py_DECREF(appended_specs);
  Py_DECREF(appended_masks);
  Py_DECREF(appended_parents);
  Py_DECREF(appended_depths);
  return result;
}

PyObject* MaterializeRowOnlyHorizon(PyObject*, PyObject* args) {
  const auto function_start = std::chrono::steady_clock::now();
  PyObject *row_offsets_object, *transition_targets_object;
  PyObject* productivity_modes_object;
  unsigned int start_row = 0;
  unsigned int start_environment = 0;
  unsigned int horizon = 0;
  if (!PyArg_ParseTuple(args, "OOOIII", &row_offsets_object,
                        &transition_targets_object, &productivity_modes_object,
                        &start_row, &start_environment, &horizon)) {
    return nullptr;
  }

  Buffer row_offsets, transition_targets, productivity_modes;
  if (!AcquireBuffer(row_offsets_object, 4, "row offsets", &row_offsets) ||
      !AcquireBuffer(transition_targets_object, 4, "transition targets",
                     &transition_targets) ||
      !AcquireBuffer(productivity_modes_object, 1, "productivity modes",
                     &productivity_modes)) {
    return nullptr;
  }
  const std::size_t row_offset_count = Size<std::uint32_t>(row_offsets);
  const std::size_t row_count =
      row_offset_count == 0 ? 0 : row_offset_count - 1;
  const std::size_t transition_count =
      Size<std::uint32_t>(transition_targets);
  const auto* graph_offsets = Data<std::uint32_t>(row_offsets);
  const auto* graph_targets = Data<std::uint32_t>(transition_targets);
  const auto* productivity = Data<std::uint8_t>(productivity_modes);
  if (row_count == 0 || row_count != Size<std::uint8_t>(productivity_modes) ||
      !OrderedOffsets(graph_offsets, row_offset_count,
                      static_cast<std::uint32_t>(transition_count)) ||
      start_row >= row_count || start_environment != 0 || horizon == 0) {
    PyErr_SetString(PyExc_ValueError,
                    "row-only rerootable horizon shapes are inconsistent");
    return nullptr;
  }
  for (std::size_t edge = 0; edge < transition_count; ++edge) {
    if (graph_targets[edge] >= row_count) {
      PyErr_SetString(PyExc_ValueError,
                      "row-only transition is outside its graph");
      return nullptr;
    }
  }
  for (std::size_t row = 0; row < row_count; ++row) {
    if (productivity[row] > 2) {
      PyErr_SetString(PyExc_ValueError,
                      "row-only graph contains a choice productivity guard");
      return nullptr;
    }
  }

  std::vector<std::uint8_t> reachable(row_count, 0);
  std::vector<std::uint32_t> frontier{start_row};
  std::vector<std::uint32_t> following;
  reachable[start_row] = 1;
  std::vector<std::uint64_t> frontier_cell_counts{1};
  std::uint64_t state_visits = 0;
  std::uint64_t edge_visits = 0;
  std::uint32_t positions_visited = 0;
  std::int64_t fixed_point_position = -1;
  const auto traversal_start = std::chrono::steady_clock::now();
  Py_BEGIN_ALLOW_THREADS
  for (std::uint32_t position = 0; position < horizon; ++position) {
    if (frontier.empty()) {
      fixed_point_position = position;
      break;
    }
    ++positions_visited;
    state_visits += frontier.size();
    following.clear();
    for (const std::uint32_t source : frontier) {
      for (std::uint32_t edge = graph_offsets[source];
           edge < graph_offsets[source + 1]; ++edge) {
        ++edge_visits;
        const std::uint32_t target = graph_targets[edge];
        if (reachable[target] != 0) {
          continue;
        }
        reachable[target] = 1;
        following.push_back(target);
      }
    }
    frontier.swap(following);
    frontier_cell_counts.push_back(frontier.size());
    if (frontier.empty()) {
      fixed_point_position = static_cast<std::int64_t>(position) + 1;
      break;
    }
  }
  Py_END_ALLOW_THREADS
  const auto traversal_end = std::chrono::steady_clock::now();

  const auto productivity_start = std::chrono::steady_clock::now();
  std::vector<std::uint32_t> active_rows;
  std::vector<std::uint64_t> productive;
  active_rows.reserve(row_count);
  productive.reserve(row_count);
  for (std::uint32_t row = 0; row < row_count; ++row) {
    if (reachable[row] == 0) {
      continue;
    }
    active_rows.push_back(row);
    productive.push_back(productivity[row] == 0 ? 0 : 1);
  }
  const auto productivity_end = std::chrono::steady_clock::now();

  PyObject* active_payload = BytesFromU32(active_rows, 0);
  const Py_ssize_t bit_payload_bytes = static_cast<Py_ssize_t>(
      active_rows.size() * sizeof(std::uint64_t));
  PyObject* reachable_payload =
      PyBytes_FromStringAndSize(nullptr, bit_payload_bytes);
  PyObject* productive_payload = PyBytes_FromStringAndSize(
      reinterpret_cast<const char*>(productive.data()), bit_payload_bytes);
  if (active_payload == nullptr || reachable_payload == nullptr ||
      productive_payload == nullptr) {
    Py_XDECREF(active_payload);
    Py_XDECREF(reachable_payload);
    Py_XDECREF(productive_payload);
    return nullptr;
  }
  auto* reachable_output = reinterpret_cast<std::uint64_t*>(
      PyBytes_AS_STRING(reachable_payload));
  std::fill_n(reachable_output, active_rows.size(), std::uint64_t{1});

  const auto packing_end = std::chrono::steady_clock::now();
  const auto nanoseconds = [](const auto begin, const auto end) {
    return static_cast<unsigned long long>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin)
            .count());
  };
  // Build the canonical ten-field metric envelope explicitly, matching
  // MaterializeRerootableHorizon below.
  PyObject* metrics = PyTuple_New(10);
  if (metrics == nullptr) {
    Py_DECREF(active_payload);
    Py_DECREF(reachable_payload);
    Py_DECREF(productive_payload);
    return nullptr;
  }
  PyObject* metric_values[10] = {
      PyLong_FromUnsignedLong(positions_visited),
      PyLong_FromLongLong(fixed_point_position),
      PyLong_FromUnsignedLongLong(state_visits),
      PyLong_FromUnsignedLongLong(edge_visits),
      PyLong_FromUnsignedLongLong(0),
      PyTuple_New(frontier_cell_counts.size()),
      PyLong_FromUnsignedLongLong(nanoseconds(function_start, traversal_start)),
      PyLong_FromUnsignedLongLong(nanoseconds(traversal_start, traversal_end)),
      PyLong_FromUnsignedLongLong(
          nanoseconds(productivity_start, productivity_end)),
      PyLong_FromUnsignedLongLong(
          nanoseconds(productivity_end, packing_end)),
  };
  for (PyObject* value : metric_values) {
    if (value == nullptr) {
      for (PyObject* owned : metric_values) {
        Py_XDECREF(owned);
      }
      Py_DECREF(metrics);
      Py_DECREF(active_payload);
      Py_DECREF(reachable_payload);
      Py_DECREF(productive_payload);
      return nullptr;
    }
  }
  for (std::size_t index = 0; index < frontier_cell_counts.size(); ++index) {
    PyObject* value = PyLong_FromUnsignedLongLong(frontier_cell_counts[index]);
    if (value == nullptr) {
      for (PyObject* owned : metric_values) {
        Py_XDECREF(owned);
      }
      Py_DECREF(metrics);
      Py_DECREF(active_payload);
      Py_DECREF(reachable_payload);
      Py_DECREF(productive_payload);
      return nullptr;
    }
    PyTuple_SET_ITEM(metric_values[5], index, value);
  }
  for (std::size_t index = 0; index < 10; ++index) {
    PyTuple_SET_ITEM(metrics, index, metric_values[index]);
  }
  PyObject* result = PyTuple_Pack(
      4, active_payload, reachable_payload, productive_payload, metrics);
  Py_DECREF(active_payload);
  Py_DECREF(reachable_payload);
  Py_DECREF(productive_payload);
  Py_DECREF(metrics);
  return result;
}

PyObject* MaterializeRerootableHorizon(PyObject*, PyObject* args) {
  const auto function_start = std::chrono::steady_clock::now();
  PyObject *row_offsets_object, *transition_targets_object;
  PyObject *transition_effects_object, *productivity_modes_object;
  PyObject *productivity_effects_object, *spec_field_counts_object;
  PyObject *spec_required_masks_object, *registry_specs_object;
  PyObject *registry_masks_object, *registry_parents_object;
  PyObject *registry_depths_object, *effect_step_offsets_object;
  PyObject *step_program_offsets_object, *step_commits_object;
  PyObject *program_op_offsets_object, *op_kinds_object;
  PyObject *op_specs_object, *op_fields_object;
  unsigned int start_row = 0, start_environment = 0, horizon = 0;
  if (!PyArg_ParseTuple(
          args, "OOOOOOOOOOOOOOOOOOIII", &row_offsets_object,
          &transition_targets_object, &transition_effects_object,
          &productivity_modes_object, &productivity_effects_object,
          &spec_field_counts_object, &spec_required_masks_object,
          &registry_specs_object, &registry_masks_object,
          &registry_parents_object, &registry_depths_object,
          &effect_step_offsets_object, &step_program_offsets_object,
          &step_commits_object, &program_op_offsets_object, &op_kinds_object,
          &op_specs_object, &op_fields_object, &start_row, &start_environment,
          &horizon)) {
    return nullptr;
  }

  Buffer row_offsets, transition_targets, transition_effects;
  Buffer productivity_modes, productivity_effects;
  Buffer spec_field_counts, spec_required_masks, registry_specs;
  Buffer registry_masks, registry_parents, registry_depths;
  Buffer effect_step_offsets, step_program_offsets, step_commits;
  Buffer program_op_offsets, op_kinds, op_specs, op_fields;
  if (!AcquireBuffer(row_offsets_object, 4, "row offsets", &row_offsets) ||
      !AcquireBuffer(transition_targets_object, 4, "transition targets",
                     &transition_targets) ||
      !AcquireBuffer(transition_effects_object, 4, "transition effects",
                     &transition_effects) ||
      !AcquireBuffer(productivity_modes_object, 1, "productivity modes",
                     &productivity_modes) ||
      !AcquireBuffer(productivity_effects_object, 4, "productivity effects",
                     &productivity_effects) ||
      !AcquireBuffer(spec_field_counts_object, 4, "spec field counts",
                     &spec_field_counts) ||
      !AcquireBuffer(spec_required_masks_object, 4, "spec required masks",
                     &spec_required_masks) ||
      !AcquireBuffer(registry_specs_object, 4, "registry specs",
                     &registry_specs) ||
      !AcquireBuffer(registry_masks_object, 4, "registry masks",
                     &registry_masks) ||
      !AcquireBuffer(registry_parents_object, 4, "registry parents",
                     &registry_parents) ||
      !AcquireBuffer(registry_depths_object, 4, "registry depths",
                     &registry_depths) ||
      !AcquireBuffer(effect_step_offsets_object, 4, "effect offsets",
                     &effect_step_offsets) ||
      !AcquireBuffer(step_program_offsets_object, 4, "step offsets",
                     &step_program_offsets) ||
      !AcquireBuffer(step_commits_object, 1, "step commits", &step_commits) ||
      !AcquireBuffer(program_op_offsets_object, 4, "program offsets",
                     &program_op_offsets) ||
      !AcquireBuffer(op_kinds_object, 1, "operation kinds", &op_kinds) ||
      !AcquireBuffer(op_specs_object, 4, "operation specs", &op_specs) ||
      !AcquireBuffer(op_fields_object, 4, "operation fields", &op_fields)) {
    return nullptr;
  }

  using fa_decode::choice_frontier::MutableSpan;
  using fa_decode::choice_frontier::RerootableTopologyInput;
  using fa_decode::choice_frontier::RerootableTopologyOutput;
  using fa_decode::choice_frontier::RerootableTopologyView;
  using fa_decode::choice_frontier::RerootableTopologyWorkspace;
  using fa_decode::choice_frontier::Span;
  using fa_decode::choice_frontier::Status;
  const RerootableTopologyView topology{
      {Data<std::uint32_t>(row_offsets), Size<std::uint32_t>(row_offsets)},
      {Data<std::uint32_t>(transition_targets),
       Size<std::uint32_t>(transition_targets)},
      {Data<std::int32_t>(transition_effects),
       Size<std::int32_t>(transition_effects)},
      {Data<std::uint8_t>(productivity_modes),
       Size<std::uint8_t>(productivity_modes)},
      {Data<std::int32_t>(productivity_effects),
       Size<std::int32_t>(productivity_effects)},
      {Data<std::uint32_t>(spec_field_counts),
       Size<std::uint32_t>(spec_field_counts)},
      {Data<std::uint32_t>(spec_required_masks),
       Size<std::uint32_t>(spec_required_masks)},
      {Data<std::uint32_t>(registry_specs), Size<std::uint32_t>(registry_specs)},
      {Data<std::uint32_t>(registry_masks), Size<std::uint32_t>(registry_masks)},
      {Data<std::uint32_t>(registry_parents),
       Size<std::uint32_t>(registry_parents)},
      {Data<std::uint32_t>(registry_depths),
       Size<std::uint32_t>(registry_depths)},
      {Data<std::uint32_t>(effect_step_offsets),
       Size<std::uint32_t>(effect_step_offsets)},
      {Data<std::uint32_t>(step_program_offsets),
       Size<std::uint32_t>(step_program_offsets)},
      {Data<std::uint8_t>(step_commits), Size<std::uint8_t>(step_commits)},
      {Data<std::uint32_t>(program_op_offsets),
       Size<std::uint32_t>(program_op_offsets)},
      {Data<std::uint8_t>(op_kinds), Size<std::uint8_t>(op_kinds)},
      {Data<std::uint32_t>(op_specs), Size<std::uint32_t>(op_specs)},
      {Data<std::int32_t>(op_fields), Size<std::int32_t>(op_fields)},
  };
  const Status validated =
      fa_decode::choice_frontier::ValidateRerootableTopology(topology);
  if (validated != Status::kOk || horizon == 0) {
    PyErr_Format(validated == Status::kOverflow ? PyExc_OverflowError
                                                : PyExc_ValueError,
                 "native rerootable topology rejected input with status %u",
                 static_cast<unsigned>(validated));
    return nullptr;
  }
  const std::size_t row_count = topology.row_offsets.size - 1;
  const std::size_t initial_registry_count = topology.registry_specs.size;
  if (row_count > std::numeric_limits<std::size_t>::max() / 2) {
    return PyErr_NoMemory();
  }
  const std::size_t required_group_hash_capacity = row_count * 2;
  std::size_t group_hash_capacity = 1;
  while (group_hash_capacity < required_group_hash_capacity) {
    if (group_hash_capacity >
        std::numeric_limits<std::size_t>::max() / 2) {
      return PyErr_NoMemory();
    }
    group_hash_capacity *= 2;
  }
  if (start_row >= row_count || start_environment >= initial_registry_count) {
    PyErr_SetString(PyExc_ValueError, "rerootable start is outside topology");
    return nullptr;
  }

  std::size_t environment_capacity =
      std::max<std::size_t>(64, initial_registry_count * 2);
  if (environment_capacity < initial_registry_count) return PyErr_NoMemory();
  std::vector<std::uint32_t> registry_specs_storage, registry_masks_storage;
  std::vector<std::uint32_t> registry_parents_storage, registry_depths_storage;
  std::vector<std::uint32_t> frontier_order, following_order;
  std::vector<std::uint32_t> next_order, group_representatives, group_heads;
  std::vector<std::uint32_t> group_tails, next_group_source, target_stamps;
  std::vector<std::uint32_t> plain_targets, touched_rows, touched_row_stamps;
  std::vector<std::uint32_t> group_hash_groups, group_hash_stamps, active_rows;
  std::vector<std::uint32_t> registry_hash_indices, registry_hash_stamps;
  std::vector<std::uint32_t> dynamic_registry_hash_buckets;
  std::vector<std::uint64_t> reachable, frontier, following, choice_targets;
  std::vector<std::uint64_t> compact_reachable, compact_productive;
  std::vector<std::uint64_t> frontier_counts(horizon + 1);
  fa_decode::choice_frontier::RerootableTopologyState topology_state;
  RerootableTopologyOutput output;
  Status status = Status::kInsufficientOutput;
  for (unsigned int attempt = 0; attempt < 12; ++attempt) {
    if (environment_capacity > std::numeric_limits<std::size_t>::max() - 63)
      return PyErr_NoMemory();
    const std::size_t word_capacity = (environment_capacity + 63) / 64;
    if (row_count != 0 &&
        word_capacity > std::numeric_limits<std::size_t>::max() / row_count)
      return PyErr_NoMemory();
    const std::size_t matrix_words = row_count * word_capacity;
    try {
      registry_specs_storage.resize(environment_capacity);
      registry_masks_storage.resize(environment_capacity);
      registry_parents_storage.resize(environment_capacity);
      registry_depths_storage.resize(environment_capacity);
      reachable.resize(matrix_words);
      frontier.resize(matrix_words);
      following.resize(matrix_words);
      compact_reachable.resize(matrix_words);
      compact_productive.resize(matrix_words);
      frontier_order.resize(row_count);
      following_order.resize(row_count);
      next_order.resize(row_count);
      group_representatives.resize(row_count);
      group_heads.resize(row_count);
      group_tails.resize(row_count);
      next_group_source.resize(row_count);
      target_stamps.resize(row_count);
      plain_targets.resize(row_count);
      choice_targets.resize(topology.transition_targets.size);
      touched_rows.resize(row_count);
      touched_row_stamps.resize(row_count);
      group_hash_groups.resize(group_hash_capacity);
      group_hash_stamps.resize(group_hash_capacity);
      if (environment_capacity >
          std::numeric_limits<std::size_t>::max() / 2) {
        return PyErr_NoMemory();
      }
      std::size_t registry_hash_capacity = 1;
      while (registry_hash_capacity < environment_capacity * 2) {
        if (registry_hash_capacity >
            std::numeric_limits<std::size_t>::max() / 2) {
          return PyErr_NoMemory();
        }
        registry_hash_capacity *= 2;
      }
      registry_hash_indices.resize(registry_hash_capacity);
      registry_hash_stamps.resize(registry_hash_capacity);
      dynamic_registry_hash_buckets.resize(environment_capacity);
      active_rows.resize(row_count);
    } catch (const std::bad_alloc&) {
      return PyErr_NoMemory();
    }
    RerootableTopologyWorkspace workspace{
        {registry_specs_storage.data(), registry_specs_storage.size()},
        {registry_masks_storage.data(), registry_masks_storage.size()},
        {registry_parents_storage.data(), registry_parents_storage.size()},
        {registry_depths_storage.data(), registry_depths_storage.size()},
        {reachable.data(), reachable.size()},
        {frontier.data(), frontier.size()},
        {following.data(), following.size()},
        {frontier_order.data(), frontier_order.size()},
        {following_order.data(), following_order.size()},
        {next_order.data(), next_order.size()},
        {group_representatives.data(), group_representatives.size()},
        {group_heads.data(), group_heads.size()},
        {group_tails.data(), group_tails.size()},
        {next_group_source.data(), next_group_source.size()},
        {target_stamps.data(), target_stamps.size()},
        {plain_targets.data(), plain_targets.size()},
        {choice_targets.data(), choice_targets.size()},
        {touched_rows.data(), touched_rows.size()},
        {touched_row_stamps.data(), touched_row_stamps.size()},
        {group_hash_groups.data(), group_hash_groups.size()},
        {group_hash_stamps.data(), group_hash_stamps.size()},
        {registry_hash_indices.data(), registry_hash_indices.size()},
        {registry_hash_stamps.data(), registry_hash_stamps.size()},
        {dynamic_registry_hash_buckets.data(),
         dynamic_registry_hash_buckets.size()},
        &topology_state,
    };
    output = RerootableTopologyOutput{
        {active_rows.data(), active_rows.size()},
        {compact_reachable.data(), compact_reachable.size()},
        {compact_productive.data(), compact_productive.size()},
        {frontier_counts.data(), frontier_counts.size()},
    };
    Py_BEGIN_ALLOW_THREADS
    status = fa_decode::choice_frontier::MaterializeRerootableTopologyTrusted(
        topology, RerootableTopologyInput{start_row, start_environment, horizon},
        &workspace, &output);
    Py_END_ALLOW_THREADS
    if (status != Status::kInsufficientOutput) break;
    if (environment_capacity >
        static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()) / 2)
      break;
    environment_capacity *= 2;
  }
  if (status != Status::kOk) {
    PyErr_Format(status == Status::kOverflow ? PyExc_OverflowError
                                             : PyExc_ValueError,
                 "native rerootable topology failed with status %u",
                 static_cast<unsigned>(status));
    return nullptr;
  }

  const auto packing_start = std::chrono::steady_clock::now();
  PyObject* active_payload = BytesFromU32(active_rows.data(), output.active_count);
  const std::size_t compact_words = output.active_count * output.word_stride;
  if (compact_words > static_cast<std::size_t>(PY_SSIZE_T_MAX) /
                          sizeof(std::uint64_t)) {
    Py_XDECREF(active_payload);
    return PyErr_NoMemory();
  }
  PyObject* reachable_payload = PyBytes_FromStringAndSize(
      reinterpret_cast<const char*>(compact_reachable.data()),
      static_cast<Py_ssize_t>(compact_words * sizeof(std::uint64_t)));
  PyObject* productive_payload = PyBytes_FromStringAndSize(
      reinterpret_cast<const char*>(compact_productive.data()),
      static_cast<Py_ssize_t>(compact_words * sizeof(std::uint64_t)));
  const std::size_t appended = output.registry_count - initial_registry_count;
  PyObject* appended_specs = BytesFromU32(
      registry_specs_storage.data() + initial_registry_count, appended);
  PyObject* appended_masks = BytesFromU32(
      registry_masks_storage.data() + initial_registry_count, appended);
  PyObject* appended_parents = BytesFromU32(
      registry_parents_storage.data() + initial_registry_count, appended);
  PyObject* appended_depths = BytesFromU32(
      registry_depths_storage.data() + initial_registry_count, appended);
  PyObject* word_stride_object = PyLong_FromSize_t(output.word_stride);
  PyObject* frontier_tuple = PyTuple_New(output.frontier_count);
  if (active_payload == nullptr || reachable_payload == nullptr ||
      productive_payload == nullptr || appended_specs == nullptr ||
      appended_masks == nullptr || appended_parents == nullptr ||
      appended_depths == nullptr || word_stride_object == nullptr ||
      frontier_tuple == nullptr) {
    Py_XDECREF(active_payload);
    Py_XDECREF(reachable_payload);
    Py_XDECREF(productive_payload);
    Py_XDECREF(appended_specs);
    Py_XDECREF(appended_masks);
    Py_XDECREF(appended_parents);
    Py_XDECREF(appended_depths);
    Py_XDECREF(word_stride_object);
    Py_XDECREF(frontier_tuple);
    return nullptr;
  }
  for (std::size_t index = 0; index < output.frontier_count; ++index) {
    PyObject* value = PyLong_FromUnsignedLongLong(frontier_counts[index]);
    if (value == nullptr) {
      Py_DECREF(frontier_tuple);
      Py_DECREF(active_payload);
      Py_DECREF(reachable_payload);
      Py_DECREF(productive_payload);
      Py_DECREF(appended_specs);
      Py_DECREF(appended_masks);
      Py_DECREF(appended_parents);
      Py_DECREF(appended_depths);
      Py_DECREF(word_stride_object);
      return nullptr;
    }
    PyTuple_SET_ITEM(frontier_tuple, index, value);
  }
  const auto packing_end = std::chrono::steady_clock::now();
  const auto nanoseconds = [](const auto duration) {
    return static_cast<unsigned long long>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(duration).count());
  };
  PyObject* metrics = Py_BuildValue(
      "(ILKKKOKKKK)", output.positions_visited, output.fixed_point_position,
      output.state_visits, output.edge_visits, output.choice_applications,
      frontier_tuple, nanoseconds(packing_start - function_start),
      output.traversal_nanoseconds, output.productivity_nanoseconds,
      nanoseconds(packing_end - packing_start));
  Py_DECREF(frontier_tuple);
  if (metrics == nullptr) {
    Py_DECREF(active_payload);
    Py_DECREF(reachable_payload);
    Py_DECREF(productive_payload);
    Py_DECREF(appended_specs);
    Py_DECREF(appended_masks);
    Py_DECREF(appended_parents);
    Py_DECREF(appended_depths);
    Py_DECREF(word_stride_object);
    return nullptr;
  }
  PyObject* result = PyTuple_Pack(
      9, active_payload, reachable_payload, productive_payload,
      word_stride_object, appended_specs, appended_masks, appended_parents,
      appended_depths, metrics);
  Py_DECREF(active_payload);
  Py_DECREF(reachable_payload);
  Py_DECREF(productive_payload);
  Py_DECREF(word_stride_object);
  Py_DECREF(appended_specs);
  Py_DECREF(appended_masks);
  Py_DECREF(appended_parents);
  Py_DECREF(appended_depths);
  Py_DECREF(metrics);
  return result;
}

PyObject* ExpandRerootableCells(PyObject*, PyObject* args) {
  PyObject *active_rows_object, *reachable_bits_object;
  PyObject *state_cores_object, *state_continuations_object;
  unsigned int word_stride = 0;
  unsigned int core_count = 0;
  if (!PyArg_ParseTuple(args, "OOIOOI", &active_rows_object,
                        &reachable_bits_object, &word_stride,
                        &state_cores_object, &state_continuations_object,
                        &core_count)) {
    return nullptr;
  }

  Buffer active_rows, reachable_bits, state_cores, state_continuations;
  if (!AcquireBuffer(active_rows_object, 4, "active row IDs", &active_rows) ||
      !AcquireBuffer(reachable_bits_object, 8, "reachable bit rows",
                     &reachable_bits) ||
      !AcquireBuffer(state_cores_object, 4, "state core IDs", &state_cores) ||
      !AcquireBuffer(state_continuations_object, 4,
                     "state continuation IDs", &state_continuations)) {
    return nullptr;
  }

  const std::size_t active_count = Size<std::uint32_t>(active_rows);
  const std::size_t state_count = Size<std::uint32_t>(state_cores);
  if (word_stride == 0 || core_count == 0 ||
      state_count != Size<std::uint32_t>(state_continuations) ||
      active_count > std::numeric_limits<std::size_t>::max() / word_stride ||
      active_count * word_stride != Size<std::uint64_t>(reachable_bits)) {
    PyErr_SetString(PyExc_ValueError,
                    "packed rerootable cell columns are inconsistent");
    return nullptr;
  }

  const fa_decode::choice_frontier::ExpandCellsInput input{
      Data<std::uint32_t>(active_rows),
      active_count,
      Data<std::uint64_t>(reachable_bits),
      word_stride,
      Data<std::uint32_t>(state_cores),
      Data<std::uint32_t>(state_continuations),
      state_count,
      core_count,
  };
  std::vector<std::int64_t> core_offsets(core_count + 1, 0);
  std::size_t cell_count = 0;
  fa_decode::choice_frontier::Status status;
  Py_BEGIN_ALLOW_THREADS
  status = fa_decode::choice_frontier::CountExpandedCells(
      input, core_offsets.data(), core_offsets.size(), &cell_count);
  Py_END_ALLOW_THREADS
  if (status != fa_decode::choice_frontier::Status::kOk) {
    PyErr_SetString(
        status == fa_decode::choice_frontier::Status::kOverflow
            ? PyExc_OverflowError
            : PyExc_ValueError,
        "packed rerootable cell input is invalid");
    return nullptr;
  }
  if (cell_count == 0 ||
      cell_count > static_cast<std::size_t>(PY_SSIZE_T_MAX) /
                       (3 * sizeof(std::int64_t))) {
    PyErr_SetString(PyExc_OverflowError,
                    "packed rerootable cell expansion exceeds byte limits");
    return nullptr;
  }

  const Py_ssize_t coordinate_bytes = static_cast<Py_ssize_t>(
      cell_count * 3 * sizeof(std::int64_t));
  const Py_ssize_t offset_bytes = static_cast<Py_ssize_t>(
      core_offsets.size() * sizeof(std::int64_t));
  PyObject* coordinates_payload =
      PyBytes_FromStringAndSize(nullptr, coordinate_bytes);
  PyObject* offsets_payload = PyBytes_FromStringAndSize(nullptr, offset_bytes);
  if (coordinates_payload == nullptr || offsets_payload == nullptr) {
    Py_XDECREF(coordinates_payload);
    Py_XDECREF(offsets_payload);
    return nullptr;
  }
  auto* coordinates = reinterpret_cast<std::int64_t*>(
      PyBytes_AS_STRING(coordinates_payload));
  auto* offsets = reinterpret_cast<std::int64_t*>(
      PyBytes_AS_STRING(offsets_payload));
  fa_decode::choice_frontier::ExpandCellsOutput output{
      coordinates,
      cell_count * 3,
      offsets,
      core_offsets.size(),
      0,
  };
  Py_BEGIN_ALLOW_THREADS
  status = fa_decode::choice_frontier::ExpandCellsInto(input, &output);
  Py_END_ALLOW_THREADS
  if (status != fa_decode::choice_frontier::Status::kOk ||
      output.cell_count != cell_count) {
    Py_DECREF(coordinates_payload);
    Py_DECREF(offsets_payload);
    PyErr_SetString(PyExc_RuntimeError,
                    "packed rerootable cell expansion changed cell count");
    return nullptr;
  }
  PyObject* cell_count_object = PyLong_FromUnsignedLongLong(cell_count);
  if (cell_count_object == nullptr) {
    Py_DECREF(coordinates_payload);
    Py_DECREF(offsets_payload);
    return nullptr;
  }
  PyObject* result = PyTuple_Pack(
      3, coordinates_payload, offsets_payload, cell_count_object);
  Py_DECREF(coordinates_payload);
  Py_DECREF(offsets_payload);
  Py_DECREF(cell_count_object);
  return result;
}

PyObject* AdvanceWorkspaceEpochForTest(PyObject*, PyObject* args) {
  unsigned long long raw_epoch = 0;
  Py_ssize_t stamp_count = 0;
  if (!PyArg_ParseTuple(args, "Kn", &raw_epoch, &stamp_count)) return nullptr;
  if (raw_epoch > std::numeric_limits<std::uint32_t>::max() ||
      stamp_count < 0) {
    PyErr_SetString(PyExc_ValueError, "invalid workspace epoch test input");
    return nullptr;
  }
  std::vector<std::uint32_t> stamps;
  try {
    stamps.assign(static_cast<std::size_t>(stamp_count), 1);
  } catch (const std::bad_alloc&) {
    return PyErr_NoMemory();
  }
  std::uint32_t epoch = static_cast<std::uint32_t>(raw_epoch);
  std::uint32_t value = 0;
  const auto status = fa_decode::choice_frontier::AdvanceWorkspaceEpoch(
      {stamps.data(), stamps.size()}, &epoch, &value);
  const std::size_t nonzero_count = static_cast<std::size_t>(std::count_if(
      stamps.begin(), stamps.end(),
      [](std::uint32_t stamp) { return stamp != 0; }));
  return Py_BuildValue("(kkkk)", static_cast<unsigned long>(status),
                       static_cast<unsigned long>(epoch),
                       static_cast<unsigned long>(value),
                       static_cast<unsigned long>(nonzero_count));
}

PyObject* RegistryPrefixAdmissionForTest(PyObject*, PyObject* args) {
  unsigned long long raw_count = 0;
  unsigned long long raw_cap = 0;
  if (!PyArg_ParseTuple(args, "KK", &raw_count, &raw_cap)) return nullptr;
  if (raw_count > std::numeric_limits<std::size_t>::max() ||
      raw_cap > std::numeric_limits<std::size_t>::max()) {
    PyErr_SetString(PyExc_ValueError,
                    "registry prefix admission input exceeds size_t");
    return nullptr;
  }
  static const std::uint32_t kDummy = 0;
  const fa_decode::choice_frontier::Span<std::uint32_t> column{
      &kDummy, static_cast<std::size_t>(raw_count)};
  fa_decode::choice_frontier::RerootableTopologyView topology;
  topology.registry_specs = column;
  topology.registry_masks = column;
  topology.registry_parents = column;
  topology.registry_depths = column;
  std::size_t resident_bytes = 0;
  bool admitted = false;
  const auto status = fa_decode::choice_frontier::
      EvaluateRerootableTopologyRegistryPrefixAdmission(
          topology, static_cast<std::size_t>(raw_cap), &resident_bytes,
          &admitted);
  return Py_BuildValue(
      "(KKK)", static_cast<unsigned long long>(status),
      static_cast<unsigned long long>(resident_bytes),
      static_cast<unsigned long long>(admitted));
}

PyObject* RegistryWordCountForTest(PyObject*, PyObject* args) {
  unsigned long long raw_count = 0;
  if (!PyArg_ParseTuple(args, "K", &raw_count)) return nullptr;
  if (raw_count > std::numeric_limits<std::size_t>::max()) {
    PyErr_SetString(PyExc_ValueError,
                    "registry word-count input exceeds size_t");
    return nullptr;
  }
  return PyLong_FromUnsignedLongLong(
      fa_decode::choice_frontier::RegistryWordCount(
          static_cast<std::size_t>(raw_count)));
}

PyMethodDef kMethods[] = {
    {"apply_choice_frontier_batch", ApplyChoiceFrontierBatch, METH_VARARGS,
     "Apply packed choice effects to ordered source bitsets."},
    {"materialize_rerootable_horizon", MaterializeRerootableHorizon,
     METH_VARARGS,
     "Materialize one compact H view from a packed rerootable graph."},
    {"materialize_row_only_horizon", MaterializeRowOnlyHorizon, METH_VARARGS,
     "Materialize one choice-free compact H view with CSR BFS."},
    {"expand_rerootable_cells", ExpandRerootableCells, METH_VARARGS,
     "Expand one compact reroot result to canonical cells and core offsets."},
    {"_advance_workspace_epoch_for_test", AdvanceWorkspaceEpochForTest,
     METH_VARARGS, "Exercise reusable workspace epoch wrap semantics."},
    {"_registry_prefix_admission_for_test", RegistryPrefixAdmissionForTest,
     METH_VARARGS, "Exercise overflow-safe registry prefix admission."},
    {"_registry_word_count_for_test", RegistryWordCountForTest, METH_VARARGS,
     "Exercise overflow-safe live registry word accounting."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef kModule = {
    PyModuleDef_HEAD_INIT,
    "_choice_frontier",
    "Packed exact choice-frontier compiler primitive.",
    -1,
    kMethods,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

}  // namespace

PyMODINIT_FUNC PyInit__choice_frontier() {
  PyObject* module = PyModule_Create(&kModule);
  if (module == nullptr) {
    return nullptr;
  }
#ifdef FA_DECODE_NATIVE_BUILD_KEY
  if (PyModule_AddStringConstant(module, "__fa_decode_native_build_key__",
                                 FA_DECODE_NATIVE_BUILD_KEY) < 0) {
    Py_DECREF(module);
    return nullptr;
  }
#endif
  return module;
}
