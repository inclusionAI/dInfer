// Compare the new sufficient cold proof with the original exhaustive DFS.
// No test asks the new proof to be its own oracle.
static void test_completion_loops(){
  using namespace ns;
  auto vocabulary=[](const Program& p){std::set<U> bytes;
    for(const auto& node:p.nodes)for(const auto& entry:node.bytes)bytes.insert(entry.first);
    Writer w;w.magic("NSVOC001");w.u(bytes.size()+1);
    for(U byte:bytes){w.i(1);w.b.push_back(byte);}w.i(-1);
    Reader r(w.b.data(),w.b.size());return std::make_shared<Vocabulary>(r);};
  auto fixture=[](U fields,const std::vector<uint64_t>& required,I first_delta=0,bool dead_last=false){
    auto p=std::make_shared<Program>();p->root=0;p->nodes.resize(5+fields*2);p->specs={{fields,required},{0,{}}};
    p->nodes[0].choices.push_back({1,{0,0,-1}});
    for(U source:{1u,2u})p->nodes[source].choices.push_back({3,{3,0,-1}});
    p->nodes[3].bytes['}'].push_back({4,0});p->nodes[4].accept=true;
    for(U field=0;field<fields;++field){U body=5+field*2;
      p->nodes[1].choices.push_back({body,{1,0,I(field)}});
      p->nodes[2].choices.push_back({body,{2,0,I(field)}});
      if(dead_last&&field+1==fields)continue;
      p->nodes[body].bytes[33+field].push_back({body+1,first_delta});
      p->nodes[body+1].bytes[33+field].push_back({2,-first_delta});
    }
    compile(*p);return p;
  };
  size_t checked=0;
  auto compare=[&](std::shared_ptr<Program> p,U masks,bool expect_loop){
    auto v=vocabulary(*p);auto t=compile_tokens(p,v);
    assert(t->productivity.valid);
    assert(bool(t->productivity.env_completion->completion_loops)==expect_loop);
    auto original=std::make_shared<TokenProgram>(*t);
    auto plain=std::make_shared<CompletionCertificates>(*t->productivity.env_completion);
    for(auto& proof:plain->pc)proof.known=false;
    original->productivity.env_completion=plain;
    Session fast(p,100000),reference(p,100000);fast.bind_tokens(t);reference.bind_tokens(original);
    for(U mask=0;mask<masks;++mask)for(U source:{1u,2u,5u})for(I depth:{0,1}){
      U a=fast.environment(0,0,{mask}),b=reference.environment(0,0,{mask});
      Thread left{I(source),0,depth,I(a)},right{I(source),0,depth,I(b)};
      assert(fast.environment_productive(left)==reference.environment_productive(right));++checked;
    }
    // A proof must not borrow or discard an unmatched outer frame.
    for(U source:{1u,2u}){
      U a=fast.environment(0,1,{}),b=reference.environment(0,1,{});
      assert(!fast.environment_productive({I(source),0,0,I(a)}));
      assert(!reference.environment_productive({I(source),0,0,I(b)}));
      a=fast.environment(a,0,{1});b=reference.environment(b,0,{1});
      assert(!fast.environment_productive({I(source),0,0,I(a)}));
      assert(!reference.environment_productive({I(source),0,0,I(b)}));
    }
    // The compact mask predicate must agree with the independent original
    // DFS when it claims a proof, including pending first/next selection.
    if(p->specs[0].fields<=30){FactoredEnvironments env(fast);
      for(U source:{1u,2u})for(U kind:{1u,2u}){
        auto proof=t->productivity.env_completion->pc[source];
        // Match prepare_witnesses: the env predicate is only consulted after
        // its independent container-depth proof fits the seed and ends at 0.
        if(!proof.known||proof.need>0||proof.delta!=0)continue;
        auto ops=proof.ops;ops.insert(ops.begin(),{kind,0,0});CompletionGuard guard(*p,ops);
        for(U mask=0;mask<masks;++mask){U id=env.intern(0,mask,0);
          bool accepts=guard.accepts(id,env.specs,env.masks,env.parents);
          U actual=reference.environment(0,0,{mask});
          auto apply=[&](U parent,U spec,std::vector<uint64_t> value){return reference.environment(parent,spec,std::move(value));};
          actual=apply_environment_op(*p,actual,{kind,0,0},[&](U i)->const Env&{return reference.env_at(i);},apply);
          if(accepts)assert(actual!=NONE&&reference.environment_productive({I(source),0,0,I(actual)}));++checked;
        }
      }
    }
  };
  compare(fixture(9,{511}),512,true); // every required seen-mask combination
  compare(fixture(4,{9},-1),16,true); // intermediate underflow is not ignored
  compare(fixture(4,{9},1),16,true);
  compare(fixture(4,{9},0,true),16,false); // unavailable required value
  // A missing required SELECT branch cannot be silently treated as fillable.
  auto missing=fixture(3,{7});missing->nodes[2].choices.pop_back();compile(*missing);compare(missing,8,false);
  // A member that touches the borrowed env has no neutral return proof.
  auto borrowed=fixture(3,{7});borrowed->nodes[10].bytes.clear();borrowed->nodes[10].choices.push_back({2,{3,1,-1}});
  compile(*borrowed);compare(borrowed,8,false);
  // Multiword masks use the original wide interpreter, not the 30-bit guard.
  auto wide=fixture(70,{1,uint64_t(1)<<5});auto wv=vocabulary(*wide);auto wt=compile_tokens(wide,wv);
  assert(wt->productivity.env_completion->completion_loops==1);Session ws(wide,100000);ws.bind_tokens(wt);
  for(const auto& mask:std::vector<std::vector<uint64_t>>{{0,0},{1,0},{0,32},{1,32}}){
    U env=ws.environment(0,0,mask);assert(ws.environment_productive({1,0,0,I(env)})==(mask==std::vector<uint64_t>{0,0}||mask==std::vector<uint64_t>{1,32}));
    assert(ws.environment_productive({2,0,0,I(env)})!=(mask==std::vector<uint64_t>{0,0}));
  }
  // Nested object values require an independently proved child return first.
  auto nested=fixture(2,{3});auto child=fixture(2,{3});U base=nested->nodes.size();
  nested->specs.push_back(child->specs[0]);
  for(auto node:child->nodes){
    for(auto& x:node.eps)x+=base;
    for(auto& x:node.calls){x.first+=base;x.second+=base;}
    for(auto& x:node.choices){x.first+=base;x.second.spec=2;}
    for(auto& entry:node.bytes)for(auto& x:entry.second)x.first+=base;
    nested->nodes.push_back(std::move(node));
  }
  nested->nodes[5].bytes.clear();nested->nodes[5].calls={{base,2}};compile(*nested);
  compare(nested,4,true);auto nt=compile_tokens(nested,vocabulary(*nested));
  assert(nt->productivity.env_completion->completion_loops==2&&nt->productivity.env_completion->loop_analysis_passes>=3);
  // Counter CLOSE alternatives merge only a contiguous set with one target.
  auto tags=std::make_shared<Program>();tags->nodes.resize(3);tags->root=0;tags->specs.resize(7,{0,{}});tags->nodes[1].accept=true;
  for(U spec:{1u,2u,4u,5u})tags->nodes[0].choices.push_back({1,{3,spec,-1}});
  tags->nodes[0].choices.push_back({2,{3,3,-1}}); // 3 deliberately has no accepting suffix
  compile(*tags);CompletionCertificates tc(*tags);assert(tc.completion_ranges==2);
  const auto& proof=tc.pc[0];assert(proof.known);CompletionGuard guard(*tags,proof.ops);
  Session ts(tags,10000);FactoredEnvironments te(ts);
  for(U spec=0;spec<7;++spec){U env=te.intern(spec,0,0);bool got=guard.accepts(env,te.specs,te.masks,te.parents);
    assert(got==(spec==1||spec==2));
  }
  std::cerr<<"completion loop checks="<<checked<<" plus wide/nested/dead/range cases\n";
}
