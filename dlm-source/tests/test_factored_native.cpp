#include "../stack/stack_compiler/native_v3/stack_native.cpp"
#include <cassert>
#include <iostream>
#include "completion_loop_cases.hpp"
int main(){
  using namespace ns;
  test_completion_loops();
  auto p=std::make_shared<Program>();p->root=0;p->nodes.resize(8);p->specs.push_back({2,{1}});
  p->nodes[0].bytes['{'].push_back({1,0});p->nodes[1].choices.push_back({2,{0,0,-1}});
  p->nodes[2].choices.push_back({3,{1,0,0}});p->nodes[2].choices.push_back({4,{1,0,1}});
  p->nodes[3].bytes['a'].push_back({5,0});p->nodes[4].bytes['b'].push_back({5,0});
  p->nodes[5].choices.push_back({6,{3,0,-1}});p->nodes[6].bytes['}'].push_back({7,0});p->nodes[7].accept=true;compile(*p);
  Writer bytes;bytes.magic("NSVOC001");bytes.u(7);
  for(const std::string piece:{"{","a","b","}","{a}","{b}"}){bytes.i(piece.size());bytes.b.insert(bytes.b.end(),piece.begin(),piece.end());}bytes.i(-1);
  Reader reader(bytes.b.data(),bytes.b.size());auto vocab=std::make_shared<Vocabulary>(reader);
  auto tokens=compile_tokens(p,vocab);auto templates=compile_templates(tokens,10000);
  auto make=[&]{auto s=std::make_shared<Session>(p,8192);s->bind_tokens(tokens);s->bind_templates(templates);s->enable_lazy_productivity();return s;};
  for(bool final:{false,true})for(U h:{1u,8u,32u}){
    auto a=make(),b=make();auto old=build(a,vocab,a->start,h,final,10000,100000,false,true);
    auto fast=build_factored(b,vocab,b->start,h,final,10000,100000);
    std::vector<double> probabilities(h*vocab->count);for(size_t i=0;i<probabilities.size();++i)probabilities[i]=.05+.01*(i%11);
    auto x=solve(*old,probabilities.data(),probabilities.size()),y=solve(*fast,probabilities.data(),probabilities.size());
    Reader xr(x.b.data(),x.b.size()),yr(y.b.data(),y.b.size());for(U i=0;i<2;++i)assert(std::abs(xr.d()-yr.d())<1e-12);
    auto packed=dump_packed_graph(*fast);assert(packed.b.size()>=32);
  }
  auto s=make();FactoredEnvironments registry(*s);I push=registry.programs.intern({{0,0,-1}});U env=0;
  for(U i=0;i<2500;++i){env=registry.apply(env,push);assert(env!=NONE);U actual=registry.export_env(env);assert(s->env_at(actual).spec==0);}
  assert(registry.count>1024);assert(registry.import_env(registry.export_env(env))==env);
  I select=registry.programs.intern({{1,0,0}}),close=registry.programs.intern({{3,0,-1}});
  U selected=registry.apply(env,select);assert(selected!=NONE);assert(registry.apply(selected,select)==NONE);
  assert(registry.apply(env,close)==NONE);assert(registry.apply(selected,close)==registry.parents[env]);
  // Exhaustive source masks plus deterministic mixed programs: compiled
  // completion predicates must equal BOTH original interpreters, including
  // failed first/next guards, nested temporary frames and required fields.
  auto gp=std::make_shared<Program>();gp->root=0;gp->nodes.resize(1);gp->nodes[0].accept=true;
  gp->specs={{4,{5}},{3,{2}},{0,{}}};compile(*gp);Session gs(gp,100000);FactoredEnvironments ge(gs);
  std::vector<U> sources{0};
  for(U spec=0;spec<2;++spec)for(U mask=0;mask<(U(1)<<gp->specs[spec].fields);++mask)sources.push_back(ge.intern(spec,mask,0));
  const auto single=sources;for(U parent:single)if(parent)for(U mask=0;mask<16;++mask)sources.push_back(ge.intern(0,mask,parent));
  uint32_t random=71933;auto next=[&](){random=random*1664525u+1013904223u;return random;};
  size_t accepted=0;
  for(U trial=0;trial<1000;++trial){std::vector<Op> ops;U length=next()%12;
    for(U i=0;i<length;++i){U kind=next()%5,spec=next()%2;ops.push_back({kind,spec,I(next()%gp->specs[spec].fields)});}
    if(trial<100){ops.clear();U spec=trial%2,field=trial%gp->specs[spec].fields;ops={{trial%3,spec,I(field)},{3,spec,-1}};}
    CompletionGuard guard(*gp,ops);auto real=ops;real.erase(std::remove_if(real.begin(),real.end(),[](const Op& op){return op.kind==4;}),real.end());I id=ge.programs.intern(real);
    const auto count=ge.count;const auto before=ge.specs;
    for(U source:sources){bool a=guard.accepts(source,ge.specs,ge.masks,ge.parents),b=ge.witness(source,id);
      auto exported=ge.export_env(source);bool c=gs.check_completion_program({0,0,0,I(exported)},ops);
      assert(a==b&&b==c);accepted+=a;}
    assert(ge.count==count&&ge.specs==before);
  }
  assert(accepted>100);
  // Exercise the actual parallel bulk/range path with ten independent env
  // bits and compare the exact count of accepted words to the concrete path.
  auto bp=std::make_shared<Program>();bp->root=0;bp->nodes.resize(25);bp->specs={{12,{0}}};
  bp->nodes[0].choices.push_back({1,{0,0,-1}});bp->nodes[1].choices.push_back({15,{3,0,-1}});bp->nodes[15].accept=true;
  bp->nodes[14].choices.push_back({15,{3,0,-1}});bp->nodes[14].bytes[','].push_back({16,0});bp->nodes[14].bytes['z'].push_back({17,0});
  for(U pc=17;pc<25;++pc)bp->nodes[pc].bytes['z'].push_back({pc==24?14u:pc+1,0});
  for(U field=0;field<12;++field){U value=field+2;bp->nodes[1].choices.push_back({value,{1,0,I(field)}});bp->nodes[16].choices.push_back({value,{2,0,I(field)}});bp->nodes[value].bytes['a'+field].push_back({14,0});}
  compile(*bp);Writer bw;bw.magic("NSVOC001");bw.u(15);for(U field=0;field<12;++field){bw.i(1);bw.b.push_back('a'+field);}bw.i(1);bw.b.push_back(',');bw.i(1);bw.b.push_back('z');bw.i(-1);
  Reader br(bw.b.data(),bw.b.size());auto bv=std::make_shared<Vocabulary>(br);auto bt=compile_tokens(bp,bv);
  auto ba=std::make_shared<Session>(bp,100000),bb=std::make_shared<Session>(bp,100000);
  for(auto z:{ba,bb}){z->bind_tokens(bt);z->enable_lazy_productivity();}
  U unused=0;for(U i=0;i<1100;++i)unused=bb->small_environment(unused,0,0);
  auto reference=build(ba,bv,ba->start,32,true,100000,1000000,false,true);
  auto ranged=build_factored(bb,bv,bb->start,32,true,100000,1000000);
  std::cerr<<"range fixture bulk="<<ranged->factored_counts[5]<<" rows="<<ranged->factored_counts[1]<<" cells="<<ranged->states.size()<<" ranges="<<ranged->ranges.size()<<" edges="<<ranged->edge_count()<<"\n";
  assert(ranged->factored_counts[5]==1&&ranged->ranged);
  auto compact=dump_packed_graph(*ranged,nullptr,0,true);assert(std::memcmp(compact.b.data(),"NSRNG003",8)==0);
  const auto edges=ranged->edge_count();assert(edges>10000&&ranged->ranges.size()*20<edges*12);
  assert(ranged->edges.empty());std::vector<double> ones(32*bv->count,0.1);
  auto rx=solve(*reference,ones.data(),ones.size()),ry=solve(*ranged,ones.data(),ones.size());Reader ra(rx.b.data(),rx.b.size()),rb(ry.b.data(),ry.b.size());
  double za=ra.d(),zb=rb.d();assert(std::abs(za-zb)<1e-10*std::max(1.0,std::abs(za)));assert(ranged->edges.size()==edges&&ranged->offsets.back()==edges);
  // A required-last schema must learn a short proof that also accepts
  // different optional-field masks, rather than spending one proof per mask.
  auto wp=std::make_shared<Program>();wp->root=bp->root;wp->nodes=bp->nodes;wp->specs={{12,{U(1)<<11}}};compile(*wp);
  auto wt=compile_tokens(wp,bv);Session ws(wp,100000);ws.bind_tokens(wt);ws.enable_lazy_productivity();
  for(U mask=1;mask<256;++mask){U environment=ws.small_environment(0,0,mask);assert(ws.environment_productive({16,0,0,I(environment)}));}
  const auto& learned=ws.completion_programs.at(Thread{16,0,0,0});
  assert(learned.size()==1&&learned[0].size()==2&&learned[0][0].field==11&&learned[0][1].kind==3);
  assert(ws.env_completion_work<100);
  // A large structural closure must fall back without truncating the language.
  auto tree=std::make_shared<Program>();tree->root=0;tree->nodes.resize(1);tree->specs.push_back({0,{}});
  std::vector<U> layer{0};
  for(U depth=0;depth<6;++depth){std::vector<U> next;
    for(U source:layer)for(U ch=0;ch<5;++ch){U target=tree->nodes.size();tree->nodes.emplace_back();tree->nodes[source].bytes['0'+ch].push_back({target,0});next.push_back(target);}
    layer=std::move(next);}
  for(U leaf:layer)tree->nodes[leaf].accept=true;compile(*tree);
  Writer payload;payload.magic("NSVOC001");payload.u(6);for(U ch=0;ch<5;++ch){payload.i(1);payload.b.push_back('0'+ch);}payload.i(-1);
  Reader tr(payload.b.data(),payload.b.size());auto tv=std::make_shared<Vocabulary>(tr);auto tt=compile_tokens(tree,tv);
  auto ts=std::make_shared<Session>(tree,100000);ts->bind_tokens(tt);ts->enable_lazy_productivity();
  U frame=0;for(U i=0;i<1100;++i)frame=ts->small_environment(frame,0,0);
  auto fallback=build_factored(ts,tv,ts->start,32,true,50000,200000);
  assert(fallback->factored_counts[1]>2048&&fallback->factored_counts[5]==0);
  std::vector<double> unit(32*tv->count,1.0);auto answer=solve(*fallback,unit.data(),unit.size());Reader ar(answer.b.data(),answer.b.size());assert(ar.d()==15625.0);
  std::cout<<"factored native sanitizer checks passed\n";
}
