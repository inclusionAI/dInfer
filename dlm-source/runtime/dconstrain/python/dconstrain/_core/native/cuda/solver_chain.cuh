#ifndef FA_DECODE_SOLVER_CHAIN_CUH
#define FA_DECODE_SOLVER_CHAIN_CUH

// Allocation-free numeric recurrences and queries. Application order, group
// membership multiplicity and confidence normalization are explicit adapters.
// No controller/selector/RNG, Python, Tensor or Boolean-support substitution.
#include <cooperative_groups.h>
#include "solver_reduction.cuh"

namespace fa_decode::solver::chain {

// The witness objective is independent of probability recurrences. Ordinary
// MAP has zero primary cost; semantic MAP minimizes cuts before comparing the
// SAME raw-log score and stable-prefix key. Guides belong to one native tape.
struct ZeroCutObjective {
  static constexpr bool HasCuts = false;
  static constexpr int32_t Infinity = 1 << 30;
  __device__ int32_t Initial(int64_t, int64_t) const { return 0; }
  __device__ int32_t Candidate(int64_t, int64_t, int64_t, int*, int64_t) const { return 0; }
  __device__ void Store(int64_t, int64_t, int32_t, int64_t) const {}
  __device__ int32_t Final(int64_t, int64_t, int64_t) const { return 0; }
  __device__ void Result(int32_t) const {}
  __device__ bool Validate(int64_t, int64_t, int64_t) const { return true; }
  __device__ int CoverageStatus() const { return 1; }
  __device__ bool ValidateApplication(int64_t, int64_t, int64_t) const { return true; }
  __device__ int64_t NumericIndex(int64_t p, int64_t groups, int64_t group) const { return p * groups + group; }
};

struct BranchCutObjective {
  static constexpr bool HasCuts = true;
  static constexpr int32_t Infinity = ZeroCutObjective::Infinity;
  // row_sources[H], row_offsets[H+1], guides[K,3]: occurrence, alternative, cut.
  // edges[G,3]: source-cell base, occurrence base, occurrence count.
  // event_offsets[G+1], events[E,2]: local occurrence, local alternative.
  const int64_t *row_sources, *row_offsets, *guides, *edges, *event_offsets, *events;
  int64_t guide_count, event_count;
  int32_t *loss_rows, *result;
  // Only the device-prefix entry supplies a live count. The original compact
  // host ABI still requires row_offsets[H] == guide_count exactly.
  const int64_t* live_guide_count = nullptr;
  // Optional compact application-group -> public semantic-edge adapter.
  // Numerical group reductions remain compact; cuts keep public provenance.
  const uint32_t* group_origins = nullptr;
  int64_t public_group_count = 0;
  const int32_t* prepared_metadata_valid = nullptr;
  // Per guide-source core, not H x applications. Public group intervals keep
  // exact branch provenance without expanding per-application cuts.
  const int32_t* prepared_cuts = nullptr;
  const int64_t* prepared_cut_ranges = nullptr;
  int64_t prepared_cut_stride = 0;
  // Native warm layout factors per-group edges into core rows. Compatibility
  // callers keep edges/event_offsets above; no expanded native shadow table.
  const int64_t* native_cores = nullptr; // K x 6, same order as source cells
  const uint32_t* native_event_offsets = nullptr;
  int64_t native_core_count = 0;
  __device__ int64_t EventOffset(int64_t group) const {
    return native_event_offsets ? native_event_offsets[group] : event_offsets[group];
  }
  __device__ const int64_t* SourceCore(int64_t source) const {
    int64_t lo = 0, hi = native_core_count;
    while (lo < hi) { const auto mid = lo + (hi - lo) / 2;
      if (native_cores[6 * mid] <= source) lo = mid + 1; else hi = mid; }
    if (!lo) return nullptr;
    const auto* core = native_cores + 6 * (lo - 1);
    return source - core[0] < core[1] ? core : nullptr;
  }
  __device__ int CoverageStatus() const { return 1; }
  __device__ bool ValidateApplication(int64_t, int64_t, int64_t) const { return true; }
  __device__ int64_t NumericIndex(int64_t p, int64_t groups, int64_t group) const { return p * groups + group; }

  __device__ bool Validate(int64_t h, int64_t cells, int64_t groups) const {
    const int64_t thread = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    const int64_t live = live_guide_count ? *live_guide_count : guide_count;
    if (live < 0 || live > guide_count || row_offsets[0] != 0 || row_offsets[h] != live ||
        EventOffset(0) != 0 || (group_origins && public_group_count <= 0) ||
        EventOffset(group_origins ? public_group_count : groups) != event_count) return false;
    for (int64_t p = thread; p < h; p += stride) {
      if (row_offsets[p] < 0 || row_offsets[p + 1] < row_offsets[p] ||
          row_offsets[p + 1] > live || row_sources[p] < -1 || row_sources[p] >= cells ||
          (row_offsets[p] != row_offsets[p + 1] && row_sources[p] < 0)) return false;
    }
    for (int64_t k = thread; k < live; k += stride)
      if (guides[k * 3] < 0 || guides[k * 3 + 1] < 0 ||
          guides[k * 3 + 2] <= 0 || guides[k * 3 + 2] >= Infinity) return false;
    if (prepared_metadata_valid) return prepared_metadata_valid[0] != 0;
    if (native_cores) return false; // compact columns require native producer ownership
    for (int64_t compact = thread; compact < groups; compact += stride) {
      const int64_t g = group_origins ? group_origins[compact] : compact;
      if (g < 0 || g >= (group_origins ? public_group_count : groups)) return false;
      const int64_t lo = event_offsets[g], hi = event_offsets[g + 1];
      if (lo < 0 || hi < lo || hi > event_count || edges[g * 3] < 0 || edges[g * 3] > cells ||
          edges[g * 3 + 1] < 0 || edges[g * 3 + 2] < 0 ||
          edges[g * 3 + 2] > (INT64_MAX - edges[g * 3 + 1]) / cells) return false;
      for (int64_t e = lo; e < hi; ++e)
        if (events[e * 2] < 0 || events[e * 2] >= edges[g * 3 + 2] || events[e * 2 + 1] < 0)
          return false;
    }
    return true;
  }
  __device__ int32_t Initial(int64_t c, int64_t start) const {
    return loss_rows[c] = c == start ? 0 : Infinity;
  }
  __device__ int32_t Cut(int64_t p, int64_t source, int64_t group, int* invalid,
      const int64_t* known_core = nullptr) const {
    if (source != row_sources[p]) return 0;
    if (group_origins) group = group_origins[group];
    if (prepared_cuts) {
      const auto first = prepared_cut_ranges[2 * p], count = prepared_cut_ranges[2 * p + 1];
      if (group >= first && group - first < count)
        return prepared_cuts[p * prepared_cut_stride + group - first];
      // A range miss is not a zero-cut certificate; retain exact interpretation.
    }
    int64_t cut = 0;
    if (source == row_sources[p]) {
      const auto* core = native_cores ? (known_core ? known_core : SourceCore(source)) : nullptr;
      if (native_cores && (!core || group < core[2] || group - core[2] >= core[3])) {
        atomicExch(invalid, 1); return Infinity;
      }
      const int64_t source_local = source - (core ? core[0] : edges[group * 3]);
      if (source_local < 0) { atomicExch(invalid, 1); return Infinity; }
      const int64_t occurrence_base = core ? core[4] : edges[group * 3 + 1];
      const int64_t choices = core ? core[5] : edges[group * 3 + 2];
      const int64_t lo = EventOffset(group), hi = EventOffset(group + 1);
      for (int64_t k = row_offsets[p]; k < row_offsets[p + 1]; ++k) {
        const int64_t e = lo + k - row_offsets[p];
        if (e >= hi || occurrence_base + source_local * choices + events[e * 2] != guides[k * 3] ||
            events[e * 2 + 1] != guides[k * 3 + 1]) {
          cut = guides[k * 3 + 2];
          break;  // First divergence cuts its subtree, never sums descendants.
        }
      }
    }
    if (cut >= Infinity) { atomicExch(invalid, 1); return Infinity; }
    return static_cast<int32_t>(cut);
  }
  __device__ int32_t Candidate(int64_t p, int64_t source, int64_t group,
      int* invalid, int64_t cells) const {
    const int32_t previous = loss_rows[(p & 1) * cells + source];
    if (previous >= Infinity) return Infinity;
    const int32_t cut = Cut(p, source, group, invalid);
    if (cut >= Infinity - previous) { atomicExch(invalid, 1); return Infinity; }
    return previous + cut;
  }
  __device__ void Store(int64_t p, int64_t c, int32_t loss, int64_t cells) const {
    loss_rows[((p + 1) & 1) * cells + c] = loss;
  }
  __device__ int32_t Final(int64_t h, int64_t c, int64_t cells) const {
    return loss_rows[(h & 1) * cells + c];
  }
  __device__ void Result(int32_t loss) const { result[0] = loss; }
};

// An adapter to the SAME target-owned recurrence, not another DP. Thirteen
// fixed application kinds encode the baseline/match/cut product of the old
// _value_transitions. Their numerical groups are all/match/mismatch maxima;
// alpha/beta and confidence continue on the unaugmented grammar separately.
struct ScalarCutObjective {
  static constexpr bool HasCuts = true;
  static constexpr int32_t Infinity = BranchCutObjective::Infinity;
  BranchCutObjective branch;
  const int64_t* spans;  // [capacity, 3]: first, exclusive stop, source cell
  const int64_t* control;  // coverage status, live scalar spans
  int64_t span_capacity, base_cells, base_groups, guide_count;
  const bool* terminal;
  bool compact_banks = false;
  __device__ int64_t NumericIndex(int64_t p, int64_t groups, int64_t group) const {
    if (!compact_banks) return p * groups + group;  // Compatibility oracle only.
    const int bank[13] = {0, 1, 2, 1, 2, 1, 2, 1, 2, 0, 0, 0, 0};
    return (p * 3 + bank[group / base_groups]) * base_groups + group % base_groups;
  }
  __device__ int CoverageStatus() const { return control[0] == 1 ? 1 : control[0] == 2 ? 2 : -3; }
  __device__ bool ValidateApplication(int64_t source, int64_t target, int64_t group) const {
    const int kind = group / base_groups;
    const int from[13] = {0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2};
    const int to[13] = {0, 1, 2, 0, 0, 1, 2, 0, 0, 0, 2, 0, 0};
    return kind >= 0 && kind < 13 && source / base_cells == from[kind] && target / base_cells == to[kind];
  }
  __device__ bool Validate(int64_t h, int64_t cells, int64_t groups) const {
    if (cells != 3 * base_cells || groups != 13 * base_groups || control[1] < 0 ||
        control[1] > span_capacity || !branch.Validate(h, base_cells, base_groups)) return false;
    const int64_t thread = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t c = base_cells + thread; c < cells; c += stride)
      if (terminal[c]) return false;
    for (int64_t i = thread; i < control[1]; i += stride) {
      const int64_t first = spans[3 * i], end = spans[3 * i + 1], source = spans[3 * i + 2];
      if (first < 0 || first >= end || end > h || source < 0 || source >= base_cells ||
          (i && spans[3 * (i - 1) + 1] > first)) return false;
    }
    return true;
  }
  __device__ int32_t Initial(int64_t c, int64_t start) const { return branch.Initial(c, start); }
  __device__ int32_t Candidate(int64_t p, int64_t source, int64_t group, int* invalid, int64_t cells) const {
    const int32_t previous = branch.loss_rows[(p & 1) * cells + source];
    if (previous >= Infinity) return Infinity;
    const int64_t kind = group / base_groups, original = group % base_groups;
    const int64_t state = source / base_cells, cell = source % base_cells;
    const int32_t cut = branch.Cut(p, cell, original, invalid);
    const int64_t* active = nullptr;
    for (int64_t i = 0; i < control[1]; ++i) {
      if (p < spans[3 * i]) break;
      if (p < spans[3 * i + 1]) { active = spans + 3 * i; break; }
    }
    bool allowed = false;
    int32_t extra = 0;
    if (!active) allowed = kind == 0 && state == 0;
    else {
      const bool first = p == active[0], last = p + 1 == active[1];
      const bool track = cell == active[2] && cut == 0;
      switch (kind) {
        case 0: allowed = state == 0 && (!first || !track); break;
        case 1: allowed = state == 0 && first && !last && track; break;
        case 2: allowed = state == 0 && first && !last && track; break;
        case 3: allowed = state == 0 && first && last && track; break;
        case 4: allowed = state == 0 && first && last && track; extra = 1; break;
        case 5: allowed = state == 1 && !first && !last && cut == 0; break;
        case 6: allowed = state == 1 && !first && !last && cut == 0; break;
        case 7: allowed = state == 1 && !first && last && cut == 0; break;
        case 8: allowed = state == 1 && !first && last && cut == 0; extra = 1; break;
        case 9: allowed = state == 1 && !first && cut != 0; break;
        case 10: allowed = state == 2 && !first && !last && cut == 0; break;
        case 11: allowed = state == 2 && !first && last && cut == 0; extra = 1; break;
        case 12: allowed = state == 2 && !first && cut != 0; break;
      }
    }
    if (!allowed) return Infinity;
    if (cut >= Infinity - previous - extra) { atomicExch(invalid, 1); return Infinity; }
    return previous + cut + extra;
  }
  __device__ void Store(int64_t p, int64_t c, int32_t loss, int64_t cells) const { branch.Store(p, c, loss, cells); }
  __device__ int32_t Final(int64_t h, int64_t c, int64_t cells) const { return branch.Final(h, c, cells); }
  __device__ void Result(int32_t loss) const { branch.Result(loss); }
};

template <bool Logarithmic> struct Domain {
  static __device__ double Zero() { return Logarithmic ? -INFINITY : 0.0; }
  static __device__ double One() { return Logarithmic ? 0.0 : 1.0; }
  static __device__ double Product(double a, double b) { return Logarithmic ? a + b : a * b; }
  static __device__ double Count(int64_t n, double x) {
    if (!n) return Zero();
    return Logarithmic ? x + log(double(n)) : x * double(n);
  }
  static __device__ double Confidence(double token, double factor, double normalizer) {
    return Logarithmic ? exp(token + factor - normalizer) : token * factor / normalizer;
  }
};

template <bool Logarithmic, typename Row>
inline __device__ double SerialMass(const Row& row, int64_t count) {
  double maximum = -INFINITY, sum = 0.0;
  if constexpr (Logarithmic) {
    for (int64_t i = 0; i < count; ++i) maximum = reduction::Maximum(maximum, row[i]);
    if (!isfinite(maximum)) return maximum;
  }
  for (int64_t i = 0; i < count; ++i) sum += Logarithmic ? exp(row[i] - maximum) : row[i];
  if constexpr (Logarithmic) return sum > 0 ? maximum + log(sum) : -INFINITY;
  return sum;
}

template <typename Offset> struct ApplicationView {
  const int32_t *sources, *targets, *groups;
  const Offset *source_offsets, *target_offsets, *group_offsets;
  const int32_t *source_apps, *target_apps, *group_apps;
  const bool* terminal;
  int64_t cells, groups_count, applications, start;
};

template <bool Logarithmic, bool Forward, typename View> struct RecurrenceRow {
  View view;
  const int32_t* apps;
  const double *previous, *group_values;
  __device__ double operator[](int64_t i) const {
    const int32_t app = apps[i];
    const int32_t cell = Forward ? view.sources[app] : view.targets[app];
    return Domain<Logarithmic>::Product(previous[cell], group_values[view.groups[app]]);
  }
};

// A cell owns its complete sum; stable CSR order preserves every application
// occurrence without atomics, source scatter or per-controller traversals.
template <bool Logarithmic, typename View>
__global__ void Recurrences(View view, const double* groups,
    const int32_t* valid, const int32_t* invalid, double* alpha, double* beta,
    double* log_z, int64_t horizon, bool need_alpha, bool need_beta,
    const int64_t* prefix_control = nullptr) {
  if (prefix_control && prefix_control[0] != 1) return;
  const auto grid = cooperative_groups::this_grid();
  bool okay = valid[0] != 0;
  for (int64_t p = 0; p < horizon; ++p) okay = okay && !invalid[p];
  if (!okay) {
    for (int64_t i = grid.thread_rank(); i < (horizon + 1) * view.cells; i += grid.size()) {
      if (need_alpha) alpha[i] = NAN;
      if (need_beta) beta[i] = NAN;
    }
    if (!grid.thread_rank() && log_z) log_z[0] = NAN;
    return;
  }
  for (int64_t c = grid.thread_rank(); c < view.cells; c += grid.size()) {
    if (need_alpha) alpha[c] = c == view.start ? Domain<Logarithmic>::One() : Domain<Logarithmic>::Zero();
    if (need_beta) beta[horizon * view.cells + c] =
        view.terminal[c] ? Domain<Logarithmic>::One() : Domain<Logarithmic>::Zero();
  }
  grid.sync();
  if (need_beta) for (int64_t p = horizon - 1; p >= 0; --p) {
    for (int64_t c = grid.thread_rank(); c < view.cells; c += grid.size()) {
      const int64_t lo = view.source_offsets[c], count = view.source_offsets[c + 1] - lo;
      RecurrenceRow<Logarithmic, false, View> row{view, count ? view.source_apps + lo : nullptr,
          beta + (p + 1) * view.cells, groups + p * view.groups_count};
      beta[p * view.cells + c] = SerialMass<Logarithmic>(row, count);
    }
    grid.sync();
  }
  if (need_alpha) for (int64_t p = 0; p < horizon; ++p) {
    for (int64_t c = grid.thread_rank(); c < view.cells; c += grid.size()) {
      const int64_t lo = view.target_offsets[c], count = view.target_offsets[c + 1] - lo;
      RecurrenceRow<Logarithmic, true, View> row{view, count ? view.target_apps + lo : nullptr,
          alpha + p * view.cells, groups + p * view.groups_count};
      alpha[(p + 1) * view.cells + c] = SerialMass<Logarithmic>(row, count);
    }
    grid.sync();
  }
  if (!grid.thread_rank() && log_z && need_beta)
    log_z[0] = Logarithmic ? beta[view.start] : log(beta[view.start]);
}

struct AlphaPrefix {
  const double* alpha;
  __device__ double operator[](int64_t source) const { return alpha[source]; }
};
struct GlobalPrefix {
  const double* alpha;
  int64_t cells;
  __device__ AlphaPrefix Bind(int64_t position) const { return {alpha + position * cells}; }
};
template <bool Logarithmic> struct SelectedCellPrefix {
  int64_t selected;
  __device__ double operator[](int64_t source) const {
    return source == selected ? Domain<Logarithmic>::One() : Domain<Logarithmic>::Zero();
  }
};

template <bool Logarithmic, typename View, typename Prefix> struct FactorRow {
  View view;
  const int32_t* apps;
  const double* suffix;
  Prefix prefix;
  __device__ double operator[](int64_t i) const {
    const int32_t a = apps[i];
    return Domain<Logarithmic>::Product(prefix[view.sources[a]], suffix[view.targets[a]]);
  }
};

// Once per requested round, not once per queried token. Global alpha/beta and
// sampled-source conditional beta differ only in PrefixPolicy, not traversal.
template <bool Logarithmic, typename View, typename PrefixPolicy>
__global__ void GroupFactors(View view, PrefixPolicy policy, const double* beta,
    const int32_t* valid, const int32_t* invalid, double* factors, int64_t horizon,
    const int64_t* prefix_control = nullptr) {
  if (prefix_control && prefix_control[0] != 1) return;
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= horizon * view.groups_count) return;
  const int64_t p = i / view.groups_count, g = i % view.groups_count;
  if (!valid[0] || invalid[p]) { factors[i] = NAN; return; }
  const int64_t lo = view.group_offsets[g], count = view.group_offsets[g + 1] - lo;
  const auto prefix = policy.Bind(p);
  FactorRow<Logarithmic, View, decltype(prefix)> row{view,
      count ? view.group_apps + lo : nullptr, beta + (p + 1) * view.cells, prefix};
  factors[i] = SerialMass<Logarithmic>(row, count);
}

template <bool Logarithmic, typename Membership> struct QueryRow {
  Membership membership;
  const double* factors;
  __device__ double operator[](int64_t group) const {
    return Domain<Logarithmic>::Count(membership.Count(group), factors[group]);
  }
};

// Original membership POSITIONS, not set membership. Repeated token values
// contribute repeatedly; repeated exclusions of the same position remove it
// only once. The owning schema adapter guarantees sorted, bounded spans.
struct SortedMemberOccurrences {
  const uint32_t *tokens, *excluded;
  int64_t count, excluded_count;
  __device__ int64_t Count(int64_t token) const {
    if (token < 0) return 0;
    int64_t lo = 0, hi = count;
    while (lo < hi) { const int64_t mid = lo + (hi - lo) / 2;
      if (tokens[mid] < token) lo = mid + 1; else hi = mid; }
    if (lo == count || tokens[lo] != token) return 0;
    const int64_t first = lo;
    hi = count;
    while (lo < hi) { const int64_t mid = lo + (hi - lo) / 2;
      if (tokens[mid] <= token) lo = mid + 1; else hi = mid; }
    const int64_t last = lo;
    lo = 0; hi = excluded_count;
    while (lo < hi) { const int64_t mid = lo + (hi - lo) / 2;
      if (excluded[mid] < first) lo = mid + 1; else hi = mid; }
    int64_t result = last - first;
    for (; lo < excluded_count && excluded[lo] < last; ++lo)
      if (!lo || excluded[lo - 1] != excluded[lo]) --result;
    return result;
  }
};

struct PartitionNormalizer {
  const double* partition;
  __device__ double operator[](int64_t) const { return partition[0]; }
};

// Query supplies selected/current tokens and a scalar status. Membership binds
// once to a token and returns its INTEGER label multiplicity per group; it is
// not a generic Boolean-support mask. The full dictionary is a legal 0/1 case.
template <bool Logarithmic, typename Query, typename Membership, typename Normalizer>
__global__ void MarginalQueries(Query query, Membership membership, Normalizer normalizer,
    const double* source, const double* factors, double* result,
    int64_t vocabulary, int64_t group_count, const int64_t* round_control = nullptr) {
  if (round_control && round_control[0] != 1) return;
  __shared__ double scratch[256];
  const int64_t p = blockIdx.x, q = blockIdx.y, token = query.Token(p, q);
  if (!threadIdx.x) query.Publish(p, q, token);
  if (!query.Okay() || token < 0 || token >= vocabulary) {
    if (!threadIdx.x) result[p * 2 + q] = 0.0;
    return;
  }
  const auto bound = membership.Bind(token);
  QueryRow<Logarithmic, decltype(bound)> row{bound, factors + p * group_count};
  const double factor = reduction::BlockMass<Logarithmic, 256>(row, group_count, scratch);
  if (!threadIdx.x) result[p * 2 + q] =
      Domain<Logarithmic>::Confidence(source[p * vocabulary + token], factor, normalizer[p]);
}

}  // namespace fa_decode::solver::chain
#endif
