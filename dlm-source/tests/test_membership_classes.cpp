#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
using U=uint32_t;
struct ClassData{U groups=0;std::vector<uint8_t> rows;std::vector<U> tids,cids;};
#include "../integration/membership_classes.hpp"
int main(){
 std::mt19937 rng(21);
 for(U groups: {1,7,8,9,63,64,65,619,1031}){
  std::vector<int64_t> ts,gs;
  for(U i=0;i<4000;++i){ts.push_back(rng()%1000);gs.push_back(rng()%groups);}
  auto a=build_classes(ts.data(),gs.data(),ts.size(),groups,1000,0);
  auto b=build_classes(ts.data(),gs.data(),ts.size(),groups,1000);
  assert(a->groups==b->groups&&a->rows==b->rows&&a->tids==b->tids&&a->cids==b->cids);
 }
 std::vector<int64_t> ts,gs;
 for(U t=0;t<157184;++t)for(U g: {t%300,300+t%200}){ts.push_back(t);gs.push_back(g);}
 for(size_t budget:{size_t(0),size_t(64ull<<20)}){
  auto begin=std::chrono::steady_clock::now();
  for(U repeat=0;repeat<20;++repeat){auto value=build_classes(ts.data(),gs.data(),ts.size(),624,157184,budget);assert(value->tids.size()==157184);}
  std::cout<<"budget "<<budget<<" mean_ms "<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count()/20<<'\n';
 }
 int64_t t=-1,g=0;bool rejected=false;try{build_classes(&t,&g,1,8,10);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
}
