#pragma once

// Schema-only sibling of the Kimi selector extractor. No synthetic finite
// component is inserted into Gemma's language or its descriptor namespace.
#include <Python.h>
#include <memory>
#include <new>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace schema_selector {
struct Decref {
  void operator()(PyObject* value) const { Py_XDECREF(value); }
};
using Owned = std::unique_ptr<PyObject, Decref>;

inline PyObject* Extract(PyObject*, PyObject* args) {
  PyObject *descriptors, *namespaces, *slots, *effect_type, *stable_type;
  if (!PyArg_ParseTuple(args, "OOOOO", &descriptors, &namespaces, &slots,
                       &effect_type, &stable_type)) return nullptr;
  if (!PyTuple_CheckExact(descriptors) || !PyTuple_CheckExact(namespaces) ||
      !PyTuple_CheckExact(slots) || !PyType_Check(effect_type) ||
      !PyType_Check(stable_type)) {
    PyErr_SetString(PyExc_TypeError, "invalid schema selector batch types");
    return nullptr;
  }
  try {
    const auto count = PyTuple_GET_SIZE(descriptors);
    const auto columns = PyTuple_GET_SIZE(namespaces);
    const auto sources = PyTuple_GET_SIZE(slots);
    std::vector<Py_ssize_t> indices;
    std::vector<unsigned char> covered(columns, 0);
    indices.reserve(sources);
    for (Py_ssize_t j = 0; j < sources; ++j) {
      auto* slot = PyTuple_GET_ITEM(slots, j);
      if (!PyLong_CheckExact(slot)) {
        PyErr_SetString(PyExc_TypeError, "schema selector slot must be an integer");
        return nullptr;
      }
      const auto index = PyLong_AsSsize_t(slot);
      if (PyErr_Occurred()) return nullptr;
      if (index < 0 || index >= columns) {
        PyErr_SetString(PyExc_ValueError, "schema selector slot outside namespace");
        return nullptr;
      }
      indices.push_back(index);
      covered[index] = 1;
    }
    for (auto present : covered) if (!present) {
      PyErr_SetString(PyExc_ValueError, "schema selector has an unused namespace");
      return nullptr;
    }
    std::vector<std::unordered_set<PyObject*>> checked(columns);
    std::vector<Owned> checked_owners;
    Owned result(PyTuple_New(count));
    if (!result) return nullptr;
    for (Py_ssize_t i = 0; i < count; ++i) {
      Owned effects(PyObject_GetAttrString(PyTuple_GET_ITEM(descriptors, i), "effects"));
      if (!effects) return nullptr;
      if (!PyTuple_CheckExact(effects.get()) || PyTuple_GET_SIZE(effects.get()) != columns) {
        PyErr_SetString(PyExc_ValueError, "schema selector namespace cardinality changed");
        return nullptr;
      }
      // Exact frozen cells can be validated once per column; foreign records
      // retain the general attribute path on every use.
      for (Py_ssize_t j = 0; j < columns; ++j) {
        auto* item = PyTuple_GET_ITEM(effects.get(), j);
        if (Py_TYPE(item) == reinterpret_cast<PyTypeObject*>(stable_type)) {
          if (!checked[j].insert(item).second) continue;
          // Foreign descriptors can expose temporary effects tuples. Keep a
          // strong owner so pointer reuse cannot skip namespace validation.
          Owned owner(Py_NewRef(item));
          checked_owners.push_back(std::move(owner));
        }
        Owned actual(PyObject_GetAttrString(item, "namespace"));
        if (!actual) return nullptr;
        const int equal = PyObject_RichCompareBool(actual.get(), PyTuple_GET_ITEM(namespaces, j), Py_EQ);
        if (equal < 0) return nullptr;
        if (!equal) {
          PyErr_SetString(PyExc_ValueError, "schema selector namespace changed");
          return nullptr;
        }
        Owned effect(PyObject_GetAttrString(item, "effect"));
        if (!effect) return nullptr;
        if (!PyObject_TypeCheck(effect.get(), reinterpret_cast<PyTypeObject*>(effect_type))) {
          PyErr_SetString(PyExc_TypeError, "schema selector contains a non-schema effect");
          return nullptr;
        }
      }
      Owned refs(PyTuple_New(sources));
      if (!refs) return nullptr;
      for (Py_ssize_t j = 0; j < sources; ++j) {
        auto* item = PyTuple_GET_ITEM(effects.get(), indices[j]);
        auto* effect = PyObject_GetAttrString(item, "effect");
        if (!effect) return nullptr;
        PyTuple_SET_ITEM(refs.get(), j, effect);
      }
      Owned zero(PyLong_FromLong(0));
      if (!zero) return nullptr;
      auto* row = PyTuple_Pack(2, zero.get(), refs.get());
      if (!row) return nullptr;
      PyTuple_SET_ITEM(result.get(), i, row);
    }
    return result.release();
  } catch (const std::bad_alloc&) {
    return PyErr_NoMemory();
  } catch (const std::exception& error) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, error.what());
    return nullptr;
  }
}
}  // namespace schema_selector
