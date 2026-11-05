#include "stack_native.cpp"
#include <iostream>
#include <random>

int main(){
  try{
    std::mt19937 rng(91738);uint64_t plans=0,token_checks=0;
    for(unsigned trial=0;trial<100;++trial){
      ns::Writer vb;vb.magic("NSVOC001");vb.u(49);
      for(unsigned i=0;i<48;++i){vb.i(1);vb.b.push_back(static_cast<uint8_t>(i+32));}vb.i(-1);
      ns::Reader reader(vb.b.data(),vb.b.size());auto vocab=std::make_shared<ns::Vocabulary>(reader);
      ns::TokenProgram t;t.vocab=vocab;t.groups.intern({});
      for(unsigned j=0;j<20;++j){std::vector<ns::U> tokens;
        for(unsigned i=0;i<48;++i)if(rng()%7<j%5)tokens.push_back(i);
        t.groups.intern(std::move(tokens));}
      ns::compile_selector_partition(t);ns::validate_selector_partition(t);
      for(unsigned subset=0;subset<40;++subset){
        std::vector<ns::U> groups;for(ns::U g=1;g<t.source_group_count;++g)if(rng()%3)groups.push_back(g);
        auto plan=ns::make_partition_recipe(t,groups);++plans;
        for(ns::U token=0;token<vocab->count;++token){
          std::vector<ns::U> want,got;unsigned copies=0;
          for(ns::U i=0;i<groups.size();++i){const auto& ids=*t.groups.values[groups[i]];if(std::binary_search(ids.begin(),ids.end(),token))want.push_back(i);}
          for(const auto& part:plan->parts){const auto& ids=*t.groups.values[part.group];if(std::binary_search(ids.begin(),ids.end(),token)){got=plan->owners[part.owner];++copies;}}
          ns::require(want==got&&copies==(want.empty()?0u:1u),"recipe does not match exact active membership");++token_checks;
        }
      }
      auto bad=t;bool rejected=false;bad.selector_atoms[1].clear();
      try{ns::validate_selector_partition(bad);}catch(const std::exception&){rejected=true;}
      ns::require(rejected,"invalid atom coverage accepted");
      if(t.atom_groups.size()>1){bad=t;bad.atom_groups[1]=bad.atom_groups[0];rejected=false;
        try{ns::validate_selector_partition(bad);}catch(const std::exception&){rejected=true;}
        ns::require(rejected,"overlapping atoms accepted");}
    }
    std::cout<<"{\"plans\":"<<plans<<",\"token_membership_checks\":"<<token_checks<<",\"status\":\"passed\"}"<<std::endl;
  }catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
}
