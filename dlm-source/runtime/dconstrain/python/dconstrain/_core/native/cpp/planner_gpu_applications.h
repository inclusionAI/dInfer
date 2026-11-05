#pragma once
#include <stdint.h>
#include "planner_dma_bridge.h"
// Experimental native GPU builder. Inputs are compact topology columns, NOT
// materialized application edges. Output keeps the existing exact ordered
// affine-range ABI, including duplicate public groups. Synchronous completion
// is confined to the planner worker; the model thread is never synchronized.
struct FaDecodeGpuEdge {
  uint32_t first, last, schema_first;
  int32_t binding;
  uint64_t template_first, candidate_first;
};
struct FaDecodeGpuSpan { const void* data; uint64_t bytes; };
enum FaDecodeGpuColumn {
  kGpuEdges, kGpuRows, kGpuRowOffsets, kGpuEnvironments, kGpuTemplates,
  kGpuRowLookup, kGpuReachable, kGpuRanks, kGpuEffects, kGpuColumnCount
};
struct FaDecodeGpuInput {
  FaDecodeGpuSpan columns[kGpuColumnCount];
  uint32_t groups, rows, cells, registry, stride, epoch;
  uint64_t candidates;
};
struct FaDecodeGpuEdgeResult { uint32_t applications, ranges, first, range_first; int32_t group; };
struct FaDecodeGpuOutput {
  FaDecodeApplicationRangeV1* ranges;
  FaDecodeGpuEdgeResult* edges;
  uint32_t range_capacity, application_capacity;
  uint32_t applications, range_count, groups;
};
typedef int (*FaDecodeGpuBuild)(const FaDecodeGpuInput*, FaDecodeGpuOutput*, char*, uint32_t);
