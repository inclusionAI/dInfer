#include "../stack/stack_compiler/native_v3/stack_native.cpp"
#include <cassert>
#include <iostream>
#include <random>

int main(){
  using namespace ns;
  StateIndex index;std::vector<Threads> states;
  for(U i=0;i<2000;++i){
    states.push_back({Thread{I(i),3,4,5},Thread{I(i+1),6,7,8}});
    // Deliberately collide every fingerprint: keys must still compare exactly.
    index.insert(17,i);
  }
  auto get=[&](U id)->const Threads&{return states.at(id);};
  for(U i=0;i<states.size();++i)assert(index.find(states[i],17,get)==i);
  assert(index.find({Thread{99999,3,4,5}},17,get)==NONE);
  index.clear();assert(index.find(states[0],17,get)==NONE);
  EnvActionCache actions(8);
  assert(actions.find(7000000,1)==NONE);
  actions.put(7000000,1,4,29);assert(actions.find(7000000,1)==29);
  assert(actions.find(7000000,2)==NONE);
  actions.put(7000001,3,4,37);assert(actions.find(7000001,3)==37);
  actions.put(7000002,1,4,41);assert(actions.find(7000002,1)==NONE);
  actions.put(7000000,2,4,31);assert(actions.find(7000000,2)==31);
  WindowStateIds ids(8000000);
  for(U id:{0u,4095u,4096u,65536u,7999999u}){assert(ids.at(id)==NONE);ids.at(id)=id+1;}
  for(U id:{0u,4095u,4096u,65536u,7999999u})assert(ids.at(id)==id+1);
  bool capped=false;try{ids.at(8000000);}catch(const std::runtime_error&){capped=true;}assert(capped);

  auto p=std::make_shared<Program>();p->nodes.emplace_back();p->nodes[0].accept=true;p->minimum={0};
  for(U fields:{0u,1u,20u,63u,64u,65u,130u}){
    Spec spec{fields,std::vector<uint64_t>((fields+63)/64)};
    if(fields)spec.required[(fields-1)/64]|=uint64_t(1)<<((fields-1)%64);
    p->specs.push_back(spec);
  }
  auto base=std::make_shared<Session>(p,100000);
  std::mt19937 random(112);
  auto compare=[&](Session& s,U env,const Op& op){
    U expected=apply_environment_op(*p,env,op,[&](U id)->const Env&{return s.env_at(id);},
        [&](U parent,U spec,std::vector<uint64_t> mask){return s.environment(parent,spec,std::move(mask));});
    U actual=s.apply(env,op);assert(actual==expected);return actual;
  };
  for(U spec=0;spec<p->specs.size();++spec){
    U env=compare(*base,0,{0,spec,-1});U first=env;
    assert(compare(*base,0,{0,spec,-1})==first);
    assert(compare(*base,env,{4,0,-1})==env);
    assert(compare(*base,env,{3,U((spec+1)%p->specs.size()),-1})==NONE);
    for(U i=0;i<1000;++i){
      if(!p->specs[spec].fields)break;
      Op op{U(1+random()%2),spec,I(random()%p->specs[spec].fields)};
      U next=compare(*base,env,op);if(next!=NONE)env=next;
      compare(*base,env,{3,spec,-1});
    }
    // Nested frames and masks crossing bit 63 take exactly the generic path.
    U nested=compare(*base,env,{0,0,-1});assert(compare(*base,nested,{3,0,-1})==env);
  }
  base->lazy_productivity=true;base->rows[123]={};
  auto envs=base->env_count(),keys=base->small_env_ids.size();
  Session a{std::shared_ptr<const Session>(base)},b{std::shared_ptr<const Session>(base)};
  U one=a.apply(0,{0,2,-1});assert(one==b.apply(0,{0,2,-1}));
  U selected=a.apply(one,{1,2,7});assert(selected!=NONE);
  assert(base->env_count()==envs&&base->small_env_ids.size()==keys);
  assert(b.envs.empty());
  Session limited(p,2);limited.apply(0,{0,0,-1});
  capped=false;try{limited.apply(1,{0,0,-1});}catch(const std::runtime_error&){capped=true;}assert(capped);
  // Required b, optional a/c. Reuse a successful suffix across seen masks,
  // while rejecting the same ops at a different PC, return stack or depth.
  auto proof=std::make_shared<Program>();proof->nodes.resize(8);proof->specs={{3,{2}}};
  proof->nodes[0].choices={{1,{0,0,-1}}};proof->nodes[2].accept=true;
  proof->nodes[1].choices={{2,{3,0,-1}},{3,{1,0,0}},{4,{1,0,1}},{7,{1,0,2}}};
  proof->nodes[5].choices={{2,{3,0,-1}},{3,{2,0,0}},{4,{2,0,1}},{7,{2,0,2}}};
  proof->nodes[3].bytes['a']={{5,0}};proof->nodes[4].bytes['b']={{5,0}};
  proof->nodes[7].bytes['c']={{5,0}};proof->nodes[6].bytes['x']={{6,0}};compile(*proof);
  Writer wire;wire.magic("NSVOC001");wire.u(5);
  for(char token:{'a','b','c','x'}){wire.i(1);wire.b.push_back(token);}wire.i(-1);
  Reader reader(wire.b.data(),wire.b.size());auto vocab=std::make_shared<Vocabulary>(reader);
  auto tokens=compile_tokens(proof,vocab);auto owner=std::make_shared<Session>(proof,10000);
  owner->bind_tokens(tokens);owner->enable_lazy_productivity();
  U empty=owner->apply(0,{0,0,-1}),seen_a=owner->apply(empty,{1,0,0}),seen_c=owner->apply(empty,{1,0,2});
  assert(owner->environment_productive({5,0,0,I(seen_a)}));
  // Either a cold certificate or a learned proof may answer this query.
  // Require no repeated search, without forcing a particular cache path.
  auto work=owner->env_completion_work;
  assert(owner->environment_productive({5,0,0,I(seen_c)}));assert(owner->env_completion_work==work);
  assert(owner->environment_productive({1,0,0,I(empty)}));
  assert(!owner->environment_productive({1,0,0,I(seen_a)}));
  assert(!owner->environment_productive({5,0,1,I(seen_a)}));
  U dead_stack=owner->push(0,6);assert(!owner->environment_productive({5,I(dead_stack),0,I(seen_a)}));
  owner->rows[vocab->id]={};auto proof_count=owner->completion_memo_stored;
  Session child{std::shared_ptr<const Session>(owner)};
  assert(child.environment_productive({5,0,0,I(seen_c)}));assert(child.env_completion_work==0);
  assert(owner->completion_memo_stored==proof_count);
  std::cout<<"state fingerprint collisions, page boundaries, env word boundaries, shared ownership and caps passed\n";
}
