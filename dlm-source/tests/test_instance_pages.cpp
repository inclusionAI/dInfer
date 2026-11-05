#include <array>
#include <cassert>
#include <cstdint>
#include <limits>
#include <memory>
#include <unordered_map>
using U=uint32_t;using I=int32_t;constexpr U NONE=std::numeric_limits<U>::max();
using Thread=std::array<I,4>;
struct ThreadHash{size_t operator()(const Thread& t)const{size_t h=0;for(auto x:t)h=h*31+U(x);return h;}};
#include "../stack/stack_compiler/native_v3/instance_pages.hpp"
int main(){
 InstancePages p;Thread zero{1,2,3,0};assert(p.find(zero)==NONE);p.put(zero,0);p.put(zero,99);assert(p.find(zero)==0);
 for(I env: {1,63,64,65,127,128}){Thread k{1,2,3,env};p.put(k,U(env+100));assert(p.find(k)==U(env+100));}
 assert(p.find(Thread{1,2,3,62})==NONE);assert(p.find(Thread{1,2,4,63})==NONE);
 for(U i=0;i<InstancePages::page_limit+20;++i){Thread k{I(i+20),0,0,I((i%3)*64)};p.put(k,i+1);}
 assert(p.pages.size()==InstancePages::page_limit&&!p.overflow.empty());
 for(U i=0;i<InstancePages::page_limit+20;++i){Thread k{I(i+20),0,0,I((i%3)*64)};assert(p.find(k)==i+1);p.put(k,9);assert(p.find(k)==i+1);}
 p.clear();assert(p.pages.empty()&&p.overflow.empty()&&p.find(zero)==NONE);
}
