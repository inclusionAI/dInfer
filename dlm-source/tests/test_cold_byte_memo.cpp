#include "cold_byte_memo.hpp"
#include <cassert>
#include <set>
#include <string>

int main() {
  // Force hash collisions and exercise both dense and sparse storage.
  for (std::size_t limit : {0, 2, 32768}) {
    ColdByteMemo<int, std::string> memo(limit);
    std::size_t calls = 0;
    const std::string* first = nullptr;
    for (int round = 0; round < 3; ++round) {
      for (int row = 0; row < 70; ++row) {
        std::vector<int> values{row, row + 100};
        for (unsigned byte = 0; byte < 256; ++byte) {
          auto build = [&] { ++calls; return std::to_string(row) + ":" + std::to_string(byte); };
          const auto& result = memo.get(values, byte, 0, build);
          assert(result == std::to_string(row) + ":" + std::to_string(byte));
          const std::set<int> equivalent(values.begin(), values.end());
          assert(&memo.get(equivalent, byte, 0, build) == &result);
          if (row == 0 && byte == 0) {
            if (!first) first = &result;
            else assert(first == &result);
          }
          assert(*first == "0:0");
        }
      }
    }
    assert(calls == 70 * 256);
    bool rejected = false;
    try { memo.get(std::vector<int>{1}, 256, 0, [] { return "bad"; }); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    bool failed = false;
    try { memo.get(std::vector<int>{999}, 3, 0, []() -> std::string { throw std::runtime_error("failure"); }); }
    catch (const std::runtime_error&) { failed = true; }
    assert(failed);
    assert(memo.get(std::vector<int>{999}, 3, 0, [] { return "recovered"; }) == "recovered");
    memo.clear();
    assert(memo.get(std::vector<int>{0, 100}, 0, 0, [] { return "new owner"; }) == "new owner");
  }
}
