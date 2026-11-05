// Schema-owned immutable concrete closure for the finite, environment-free
// specialization. The temporary mutable Session is destroyed before publish.
// No horizon cut-off: every reachable token target must have a completed row.
struct FrozenGraph {
  std::shared_ptr<const TokenProgram> token_program;
  U start=0;
  std::vector<Threads> states;
  std::vector<Return> stacks;
  std::vector<U> offsets;
  std::vector<std::pair<U,U>> edges; // global group ID, global state ID
  std::vector<uint8_t> reachable,complete,productive;
  std::array<uint64_t,14> counts{};
  double build_ms=0;
  uint64_t storage_bytes()const{
    uint64_t bytes=sizeof(*this)+states.capacity()*sizeof(Threads)+stacks.capacity()*sizeof(Return)
      +offsets.capacity()*sizeof(U)+edges.capacity()*sizeof(edges[0])
      +reachable.capacity()+complete.capacity()+productive.capacity();
    for(const auto& state:states)bytes+=state.capacity()*sizeof(Thread);
    return bytes; // Excludes pre-existing Program/Vocabulary/TokenProgram.
  }
  void check_state(U state)const{
    require(state<reachable.size()&&(state==0||reachable[state]),"state is outside frozen schema closure");
  }
};
void frozen_limit(bool ok,const char* reason){
  if(!ok)throw std::runtime_error(std::string("schema graph unavailable: ")+reason);
}
std::shared_ptr<const FrozenGraph> freeze_graph(std::shared_ptr<const Program> p,
    std::shared_ptr<const TokenProgram> t,U state_cap,U edge_cap,uint64_t byte_cap,uint64_t work_cap){
  require(state_cap>=2&&state_cap<=100000&&edge_cap>0&&edge_cap<=5000000
    &&byte_cap>0&&byte_cap<=(1ull<<30)&&work_cap>0,"invalid shared graph limits");
  require(p.get()==t->program.get()||program_identity(*p)==program_identity(*t->program),
    "token program grammar identity mismatch");
  frozen_limit(p->specs.empty(),"symbolic choice environments require private sessions");
  auto begin=Clock::now();auto g=std::make_shared<FrozenGraph>();
  std::unique_ptr<Session> s;g->token_program=t;
  std::vector<U> queue;std::vector<uint8_t> reached;
  uint64_t edge_count=0,thread_bytes=0;size_t counted_states=0;
  try{
    s=std::make_unique<Session>(p,state_cap);s->bind_tokens(t);g->start=s->start;
    queue.push_back(s->start);reached.resize(s->states.size());reached[s->start]=1;
    for(size_t i=0;i<queue.size();++i){
      const auto& row=s->row(queue[i],*t->vocab);
      frozen_limit(s->token_program_applications<=work_cap,"token-program work cap");
      edge_count+=row.size();frozen_limit(edge_count<=edge_cap,"edge cap");
      while(counted_states<s->states.size())thread_bytes+=s->states[counted_states++].capacity()*sizeof(Thread);
      uint64_t estimate=sizeof(FrozenGraph)+thread_bytes+s->states.size()*(sizeof(Threads)+sizeof(U)+3)
        +s->stacks.size()*sizeof(Return)+edge_count*sizeof(std::pair<U,U>);
      frozen_limit(estimate<=byte_cap,"structural byte cap");
      reached.resize(s->states.size());
      for(auto edge:row)if(!reached[edge.second]){
        reached[edge.second]=1;queue.push_back(edge.second);
      }
    }
  }catch(const std::runtime_error& e){
    const std::string reason=e.what();
    if(reason=="native state cap"||reason=="native return-stack cap"
        ||reason=="native token row cap"||reason=="token residual dispatch cap"
        ||reason=="native epsilon closure cap")
      throw std::runtime_error("schema graph unavailable: "+reason);
    throw;
  }
  require(s->envs.size()==1,"environment found in frozen schema specialization");
  const auto& rows=s->rows.at(t->vocab->id);
  g->reachable=std::move(reached);g->complete.resize(s->states.size());
  g->productive.resize(s->states.size());g->offsets.reserve(s->states.size()+1);g->edges.reserve(edge_count);
  for(U state=0;state<s->states.size();++state){
    g->offsets.push_back(g->edges.size());
    if(!g->reachable[state])continue;
    auto found=rows.find(state);require(found!=rows.end(),"incomplete frozen schema closure");
    g->complete[state]=s->complete(state);
    for(auto edge:found->second){
      require(edge.second<g->reachable.size()&&g->reachable[edge.second],"unclosed frozen target");
      g->edges.push_back(edge);
    }
  }
  g->offsets.push_back(g->edges.size());
  // Productivity is structural and independent of a request/horizon.
  std::vector<std::vector<U>> reverse(s->states.size());
  for(U src:queue)for(U i=g->offsets[src];i<g->offsets[src+1];++i)
    reverse[g->edges[i].second].push_back(src);
  std::vector<U> live;
  for(U state:queue)if(g->complete[state]){g->productive[state]=1;live.push_back(state);}
  for(size_t i=0;i<live.size();++i)for(U previous:reverse[live[i]])if(!g->productive[previous]){
    g->productive[previous]=1;live.push_back(previous);
  }
  g->states=std::move(s->states);g->stacks=std::move(s->stacks);
  frozen_limit(g->storage_bytes()<=byte_cap,"structural retained byte cap");
  g->counts={g->states.size(),queue.size(),g->stacks.size(),s->envs.size(),g->edges.size(),g->storage_bytes(),
    s->token_program_applications,s->residual_dispatches,s->row_miss,s->recipe_builds,s->recipe_hits,
    s->closure_work,s->effect_work,s->returns};
  // Publish only the const graph. Hash tables, row recipes, scratch and the
  // temporary Session's mutable registries are not part of shared ownership.
  s.reset();g->build_ms=ms(begin);return g;
}
struct FrozenRequest {
  std::shared_ptr<const FrozenGraph> graph;
  uint64_t row_reads=0;
  explicit FrozenRequest(std::shared_ptr<const FrozenGraph> g):graph(std::move(g)){}
};
Blob frozen_stats(const FrozenGraph& g){
  Writer b;b.d(g.build_ms);for(auto x:g.counts)b.q(x);return std::move(b);
}
Blob frozen_state(const FrozenGraph& g,U state){
  if(state)g.check_state(state);
  Writer b;b.u(g.states[state].size());
  for(auto thread:g.states[state]){
    require(thread[3]==0,"nonempty frozen environment");b.i(thread[0]);b.i(thread[2]);
    std::vector<U> stack;for(U s=thread[1];s;s=g.stacks[s].parent)stack.push_back(g.stacks[s].pc);
    b.u(stack.size());for(U pc:stack)b.u(pc);b.u(0);
  }
  return std::move(b);
}
