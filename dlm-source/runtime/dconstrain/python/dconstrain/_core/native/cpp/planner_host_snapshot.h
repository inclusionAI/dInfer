#pragma once
#include <Python.h>
#include <cstdint>
#include <vector>
#include "planner_dma_bridge.h"
#define FA_DECODE_HOST_SNAPSHOT_CAPSULE "dconstrain._core.native_host_snapshot.v1"
// Separately owned CPU bytes, never a borrowed pointer into a recyclable DMA
// slab. Retaining the source bridge prevents context-address ABA reuse.
struct FaDecodeHostSnapshot {
  std::uint32_t abi=1;
  std::uint64_t bridge_context=0;
  FaDecodePlannerDeviceViewV1 view{};
  std::vector<std::uint8_t> input;
  PyObject* bridge_owner=nullptr;
};
