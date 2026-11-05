#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>
namespace ns {
using U=uint32_t;
using Thread=std::array<int32_t,4>;
using Threads=std::vector<Thread>;
#include "row_scratch.hpp"
}
int main(){
  ns::RowScratch dense(64,4),sparse(0,0);
  std::mt19937 rng(1729);
  for(unsigned round=0;round<1000;++round){
    unsigned count=round%2?16:128;
    dense.begin(count);sparse.begin(count);
    std::map<ns::U,ns::Threads> expected;
    for(unsigned j=0;j<100;++j){
      auto group=rng()%count;ns::Thread t{int32_t(j),int32_t(round),0,0};
      dense.get(group).push_back(t);sparse.get(group).push_back(t);
      expected[group].push_back(t);
    }
    for(auto* scratch:{&dense,&sparse}){
      std::map<ns::U,ns::Threads> actual;
      scratch->each([&](ns::U group,ns::Threads& row){actual[group]=row;});
      if(actual!=expected)throw std::runtime_error("row contribution mismatch");
      scratch->finish();
      for(const auto& row:scratch->slots)
        if(!row.empty()||row.capacity()>scratch->thread_limit)
          throw std::runtime_error("retention bound violated");
    }
  }
  dense.begin(16);dense.get(1).push_back({1,2,3,4});
  dense.begin(16); // Previous row aborted before finish.
  dense.each([](ns::U,ns::Threads&){throw std::runtime_error("stale contribution");});
  for(size_t limit:{size_t(8),size_t(4096)}){
    ns::RowJobSet jobs(limit);
    for(unsigned round=0;round<300;++round){
      jobs.begin();std::set<std::pair<ns::Thread,ns::U>> expected;
      for(unsigned j=0;j<(round%3?100:5000);++j){
        ns::RowJob job{{int32_t(rng()%20),int32_t(rng()%5),int32_t(rng()%3),0},unsigned(rng()%4)};
        bool inserted=expected.emplace(job.thread,job.row).second;
        if(jobs.insert(job)!=inserted||jobs.size()!=expected.size())throw std::runtime_error("job set mismatch");
        if(jobs.insert(job))throw std::runtime_error("job duplicate");
      }
      if(jobs.slots.size()>limit)throw std::runtime_error("job retention bound");
    }
    jobs.epoch=UINT32_MAX;jobs.begin();
    if(!jobs.insert({{1,2,3,4},5})||jobs.insert({{1,2,3,4},5}))throw std::runtime_error("epoch wrap");
  }
  std::cout<<"PASS: 1000 dense/sparse equivalence and capacity/cleanup rounds\n";
  std::cout<<"PASS: 600 job-set rounds, sparse fallback and epoch wrap\n";
}
