#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

// Compiler-local memoization only. Intern each exact canonical input once,
// then index its byte transitions directly. Hashes select candidates; full
// equality remains authoritative. No stack/env state crosses compiler owners.
// Dense pages are bounded to 32 MiB; sparse rows preserve the same semantics.
template <class Pair, class Result>
class ColdByteMemo {
  static constexpr std::uint32_t missing = UINT32_MAX;
  struct Row {
    std::vector<Pair> input;
    std::unique_ptr<std::array<std::uint32_t, 256>> dense;
    std::unordered_map<unsigned int, std::uint32_t> sparse;
    template <class Range>
    explicit Row(const Range& source) : input(source.begin(), source.end()) {}
  };
  std::size_t dense_limit_, dense_count_ = 0;
  std::unordered_multimap<std::size_t, std::size_t> buckets_;
  std::deque<Row> rows_;
  // Replay borrows result.ready addresses across subsequent insertions.
  std::deque<Result> results_;

 public:
  explicit ColdByteMemo(std::size_t dense_limit = 32768) : dense_limit_(dense_limit) {}

  template <class Range, class Build>
  const Result& get(const Range& input, unsigned int byte, std::size_t hash, Build build) {
    if (byte > 255) throw std::invalid_argument("invalid symbolic byte");
    Row* row = nullptr;
    const auto candidates = buckets_.equal_range(hash);
    for (auto item = candidates.first; item != candidates.second; ++item) {
      auto& candidate = rows_[item->second];
      if (candidate.input.size() == input.size() &&
          std::equal(candidate.input.begin(), candidate.input.end(), input.begin())) {
        row = &candidate;
        break;
      }
    }
    if (!row) {
      rows_.emplace_back(input);
      try { buckets_.emplace(hash, rows_.size() - 1); }
      catch (...) { rows_.pop_back(); throw; }
      row = &rows_.back();
      if (dense_count_ < dense_limit_) {
        row->dense = std::make_unique<std::array<std::uint32_t, 256>>();
        row->dense->fill(missing);
        ++dense_count_;
      }
    }
    std::uint32_t known = missing;
    if (row->dense) known = (*row->dense)[byte];
    else {
      const auto item = row->sparse.find(byte);
      if (item != row->sparse.end()) known = item->second;
    }
    if (known != missing) return results_[known];
    if (results_.size() >= missing) throw std::overflow_error("too many symbolic byte results");
    const auto id = static_cast<std::uint32_t>(results_.size());
    results_.push_back(build());
    if (row->dense) (*row->dense)[byte] = id;
    else row->sparse.emplace(byte, id);
    return results_.back();
  }

  void clear() {
    buckets_.clear(); rows_.clear(); results_.clear(); dense_count_ = 0;
  }
};
