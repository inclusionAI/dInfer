// Native unique-state topology. Numerical positions remain separate in solve.
struct Edge {U src,token,dst;};
struct Window {
  std::array<uint64_t,8> factored_counts{};
  std::array<double,3> factored_ms{};
  std::shared_ptr<Session> session;std::shared_ptr<Vocabulary> vocab;
  std::shared_ptr<const TokenProgram> token_program;
  std::shared_ptr<const FrozenGraph> frozen;
  U horizon=0;bool final=false;
  std::vector<U> states,terminal,distance;
  mutable std::vector<U> offsets;
  mutable std::vector<Edge> edges;
  std::vector<FaDecodeApplicationRangeV1> ranges;
  U applications=0;bool ranged=false;
  mutable bool adjacency_ready=true;
  size_t edge_count()const{return ranged?applications:edges.size();}
  // Exact diagnostic/CPU solver materialization only. Production transfers
  // affine segments through the default runtime's existing ABI 13 callback.
  void materialize_edges()const{
    if(adjacency_ready)return;
    if(ranged&&edges.empty()){
      edges.reserve(applications);
      for(const auto& r:ranges)for(U i=0;i<r.count;++i)edges.push_back({r.source+i,r.group,r.target+i});
    }
    std::stable_sort(edges.begin(),edges.end(),[](const Edge& a,const Edge& b){return a.src<b.src;});
    offsets.assign(states.size()+1,0);
    for(const auto& e:edges){require(e.src<states.size(),"range adjacency source");++offsets[e.src+1];}
    for(size_t i=1;i<offsets.size();++i)offsets[i]+=offsets[i-1];
    adjacency_ready=true;
  }
  // Guarded protocol windows own only request-local intersections. Ordinary
  // JSON windows continue referencing the immutable cold token groups.
  std::vector<std::vector<U>> groups;
  const std::vector<U>& tokens(U group) const {
    return groups.empty()?*token_program->groups.values.at(group):groups.at(group);
  }
  double build_ms=0;
};
void mark_exact_productive(Window& w){
  // Receding BLOCK acceptance must prove an eventual complete root, not just
  // local reachability. All concrete configurations are request-owned/capped.
  std::vector<std::vector<U>> reverse(w.states.size());
  for(auto e:w.edges)reverse[e.dst].push_back(e.src);
  std::vector<uint8_t> live(w.states.size());std::vector<U> queue;
  for(U t:w.terminal){live[t]=1;queue.push_back(t);}
  for(size_t i=0;i<queue.size();++i)for(U p:reverse[queue[i]])if(!live[p]){live[p]=1;queue.push_back(p);}
  w.terminal.clear();for(U i=0;i<live.size();++i)if(live[i])w.terminal.push_back(i);
}
std::unique_ptr<Window> build(std::shared_ptr<Session> s,std::shared_ptr<Vocabulary> v,U start,U h,bool final,U cell_cap,U edge_cap,bool exact_partial=false,bool lazy=false){
  require(h>0&&h<=1024,"horizon cap/range");require(start<s->state_count(),"invalid start");require(cell_cap>0&&edge_cap>0,"invalid graph caps");
  require(s->token_program&&s->token_program->vocab->fingerprint==v->fingerprint,"required cold token program missing or tokenizer mismatch; no warm compilation");
  auto begin=Clock::now();auto w=std::make_unique<Window>();w->session=s;w->token_program=s->token_program;w->vocab=v;w->horizon=h;w->final=final;
  w->states.push_back(start);w->distance.push_back(0);
  WindowStateIds ids(s->cap);
  auto local_id=[&](U state)->U&{return ids.at(state);};
  local_id(start)=0;
  // Breadth-first discovery: a state/row is assembled at most once, regardless
  // of how many H positions can reach it. No H copies of edges are allocated.
  for(U src=0;src<w->states.size();++src){
    w->offsets.push_back(w->edges.size());
    if(lazy?(final?s->complete(w->states[src]):s->productive(w->states[src])):
       ((!final&&!exact_partial)||s->complete(w->states[src])))w->terminal.push_back(src);
    if(!exact_partial&&w->distance[src]>=h)continue;
    for(auto [group,target]:s->row(w->states[src],*v)){
      U& known=local_id(target);U dst=known;
      if(dst==NONE){
        require(w->states.size()<cell_cap,"native compact graph cell cap");dst=w->states.size();known=dst;w->states.push_back(target);w->distance.push_back(w->distance[src]+1);
      }
      require(w->edges.size()<edge_cap,"native compact graph edge cap");w->edges.push_back({src,group,dst});
    }
  }
  w->offsets.push_back(w->edges.size());if(exact_partial)mark_exact_productive(*w);w->build_ms=ms(begin);return w;
}
std::unique_ptr<Window> build_frozen(FrozenRequest& request,std::shared_ptr<Vocabulary> vocab,
    U start,U h,bool final,U cell_cap,U edge_cap,bool exact_partial){
  const auto& g=*request.graph;g.check_state(start);
  require(h>0&&h<=1024,"horizon cap/range");require(cell_cap>0&&edge_cap>0,"invalid graph caps");
  require(g.token_program->vocab->fingerprint==vocab->fingerprint,"frozen vocabulary mismatch");
  auto begin=Clock::now();auto w=std::make_unique<Window>();
  w->frozen=request.graph;w->token_program=g.token_program;w->vocab=std::move(vocab);w->horizon=h;w->final=final;
  std::vector<U> ids(g.states.size(),NONE);ids[start]=0;
  w->states.push_back(start);w->distance.push_back(0);
  for(U src=0;src<w->states.size();++src){
    U state=w->states[src];w->offsets.push_back(w->edges.size());
    if(final?g.complete[state]:(exact_partial?g.productive[state]:true))w->terminal.push_back(src);
    if(!exact_partial&&w->distance[src]>=h)continue;
    ++request.row_reads;
    for(U i=g.offsets[state];i<g.offsets[state+1];++i){
      auto [group,target]=g.edges[i];U dst=ids[target];
      if(dst==NONE){
        require(w->states.size()<cell_cap,"native compact graph cell cap");
        dst=w->states.size();ids[target]=dst;w->states.push_back(target);w->distance.push_back(w->distance[src]+1);
      }
      require(w->edges.size()<edge_cap,"native compact graph edge cap");w->edges.push_back({src,group,dst});
    }
  }
  w->offsets.push_back(w->edges.size());w->build_ms=ms(begin);return w;
}
Blob dump_compact(const Window& w){
  w.materialize_edges();
  Writer b;b.magic("NSCMP002");b.u(w.horizon);b.u(w.final);b.u(w.states.size());for(U s:w.states)b.u(s);
  b.u(w.offsets.size());for(U x:w.offsets)b.u(x);b.u(w.edges.size());for(auto e:w.edges){b.u(e.src);b.u(e.token);b.u(e.dst);}
  b.u(w.terminal.size());for(U x:w.terminal)b.u(x);return std::move(b);
}
Blob dump_window(const Window& w){
  w.materialize_edges();
  // Test-only expansion AFTER the compact build. Never called by build/solve.
  std::vector<std::vector<U>> layers{{0}};std::vector<std::vector<Edge>> rows;
  uint64_t expanded=0;
  for(U pos=0;pos<w.horizon;++pos){
    std::vector<U> next;std::unordered_map<U,U> index;std::vector<Edge> row;
    for(U source=0;source<layers.back().size();++source){U cell=layers.back()[source];
      for(U i=w.offsets[cell];i<w.offsets[cell+1];++i){auto e=w.edges[i];auto found=index.find(e.dst);U target;
        if(found==index.end()){target=next.size();index.emplace(e.dst,target);next.push_back(e.dst);}else target=found->second;
        expanded+=w.tokens(e.token).size();require(expanded<=5000000,"diagnostic token expansion cap; use native summary");
        for(U token:w.tokens(e.token))row.push_back({source,token,target});
      }
    }
    layers.push_back(std::move(next));rows.push_back(std::move(row));
  }
  std::unordered_set<U> accepting(w.terminal.begin(),w.terminal.end());std::vector<U> terminal;
  for(U x=0;x<layers.back().size();++x)if(accepting.count(layers.back()[x]))terminal.push_back(x);
  if(w.final){
    std::vector<std::vector<U>> remap(w.horizon+1);for(U i=0;i<=w.horizon;++i)remap[i].assign(layers[i].size(),NONE);
    for(U x:terminal)remap.back()[x]=0;
    for(U i=w.horizon;i-->0;){auto& row=rows[i];row.erase(std::remove_if(row.begin(),row.end(),[&](auto e){return remap[i+1][e.dst]==NONE;}),row.end());for(auto e:row)remap[i][e.src]=0;}
    remap[0][0]=0;
    for(U i=0;i<=w.horizon;++i){std::vector<U> keep;for(U x=0;x<layers[i].size();++x)if(remap[i][x]!=NONE){remap[i][x]=keep.size();keep.push_back(layers[i][x]);}layers[i]=std::move(keep);}
    for(U i=0;i<w.horizon;++i)for(auto& e:rows[i]){e.src=remap[i][e.src];e.dst=remap[i+1][e.dst];}
    for(U& x:terminal)x=remap.back()[x];
  }
  Writer b;b.magic("NSWIN001");b.d(w.build_ms);b.q(w.edges.size());b.u(layers.size());
  for(const auto& layer:layers){b.u(layer.size());for(U x:layer)b.u(w.states[x]);}b.u(rows.size());
  for(const auto& row:rows){b.u(row.size());for(auto e:row){b.u(e.src);b.u(e.token);b.u(e.dst);}}
  b.u(terminal.size());for(U x:terminal)b.u(x);return std::move(b);
}
Blob window_stats(const Window& w){
  uint64_t expanded=0;if(w.ranged){for(auto r:w.ranges)expanded+=uint64_t(r.count)*w.tokens(r.group).size();}
  else for(auto e:w.edges)expanded+=w.tokens(e.token).size();
  uint64_t bytes=(w.states.capacity()+w.offsets.capacity()+w.terminal.capacity()+w.distance.capacity())*sizeof(U)+w.edges.capacity()*sizeof(Edge)+w.ranges.capacity()*sizeof(FaDecodeApplicationRangeV1);
  Writer b;b.d(w.build_ms);for(auto n:{uint64_t(w.states.size()),uint64_t(w.edge_count()),expanded,bytes,uint64_t(w.token_program->groups.values.size())})b.q(n);return std::move(b);
}
Blob solve(const Window& w,const double* prob,size_t len){
  w.materialize_edges();
  U h=w.horizon,v=w.vocab->count,n=w.states.size();require(len==size_t(h)*v,"probability shape");
  for(size_t i=0;i<len;++i)require(std::isfinite(prob[i])&&prob[i]>=0,"probability finite/nonnegative");
  std::vector<std::unordered_map<U,std::pair<double,U>>> sums(h);
  for(U i=0;i<h;++i)for(auto e:w.edges)if(!sums[i].count(e.token)){
    double sum=0,maximum=-1;U selected=NONE;
    for(U token:w.tokens(e.token)){double x=prob[size_t(i)*v+token];sum+=x;if(x>maximum||(x==maximum&&token<selected)){maximum=x;selected=token;}}
    sums[i].emplace(e.token,std::make_pair(sum,selected));
  }
  // Sharing topology must NEVER merge different-position numerical values.
  std::vector<std::vector<double>> a(h+1,std::vector<double>(n)),b=a,score(h+1,std::vector<double>(n,-INFINITY));
  std::vector<std::vector<std::vector<U>>> paths(h+1,std::vector<std::vector<U>>(n));a[0][0]=1;score[0][0]=0;
  for(U i=0;i<h;++i)for(auto e:w.edges){
    auto [sum,token]=sums[i].at(e.token);double p=prob[size_t(i)*v+token];a[i+1][e.dst]+=a[i][e.src]*sum;
    if(p>0&&std::isfinite(score[i][e.src])){double val=score[i][e.src]+std::log(p);auto path=paths[i][e.src];path.push_back(token);
      if(val>score[i+1][e.dst]||(val==score[i+1][e.dst]&&path<paths[i+1][e.dst])){score[i+1][e.dst]=val;paths[i+1][e.dst]=std::move(path);}}
  }
  double z=0,best=-INFINITY;std::vector<U> path;
  for(U x:w.terminal){z+=a[h][x];b[h][x]=1;if(score[h][x]>best||(score[h][x]==best&&paths[h][x]<path)){best=score[h][x];path=paths[h][x];}}
  for(U i=h;i-->0;)for(auto e:w.edges)b[i][e.src]+=sums[i].at(e.token).first*b[i+1][e.dst];
  std::vector<double> marg(len);if(z>0)for(U i=0;i<h;++i)for(auto e:w.edges)for(U token:w.tokens(e.token))marg[size_t(i)*v+token]+=a[i][e.src]*prob[size_t(i)*v+token]*b[i+1][e.dst]/z;
  Writer out;out.d(z);out.d(b[0][0]);out.d(best);out.u(path.size());for(U x:path)out.u(x);out.u(marg.size());for(double x:marg)out.d(x);return std::move(out);
}

// GPU lowering exports unique edges + shared group CSR, never H-expanded
// token edges. This is a BLOCK transfer, not part of the numerical solve.
Blob dump_gpu(const Window& w){
  w.materialize_edges();
  Writer b;b.magic("NSGPU001");b.u(w.horizon);b.u(w.states.size());
  std::map<U,U> ids;std::vector<U> groups;
  for(auto e:w.edges)if(!ids.count(e.token)){ids[e.token]=groups.size();groups.push_back(e.token);}
  b.u(w.edges.size());for(auto e:w.edges){b.u(e.src);b.u(ids.at(e.token));b.u(e.dst);}
  b.u(w.terminal.size());for(U x:w.terminal)b.u(x);
  b.u(groups.size());for(U g:groups){const auto& row=w.tokens(g);b.u(row.size());for(U t:row)b.u(t);}
  return std::move(b);
}

// Dynamic graph only. Members retain their immutable SCHEMA group identity;
// protocol-guard intersections are explicitly marked request-owned instead.
struct PackedGroups {
  std::vector<U> ids,groups;
  explicit PackedGroups(const Window& w):ids(w.groups.empty()?
      w.token_program->groups.values.size():w.groups.size(),NONE){
    auto take=[&](U group){U& id=ids.at(group);if(id==NONE){id=groups.size();groups.push_back(group);}};
    if(w.ranged){for(const auto& r:w.ranges)take(r.group);}else for(auto e:w.edges)take(e.token);
    // Stable SCHEMA group ordering makes equivalent selections share one
    // membership pack even when prefix traversal discovers edges differently.
    std::sort(groups.begin(),groups.end());
    for(U i=0;i<groups.size();++i)ids[groups[i]]=i;
  }
};
Blob dump_packed_graph(const Window& w,const U* preferred=nullptr,size_t preferred_size=0,bool compact=false){
  if(!compact||!w.ranged)w.materialize_edges();
  PackedGroups selected(w);
  if(preferred_size&&w.groups.empty()){
    require(preferred&&preferred_size<=selected.ids.size(),"preferred group shape");
    require(std::is_sorted(preferred,preferred+preferred_size)&&std::adjacent_find(preferred,preferred+preferred_size)==preferred+preferred_size,"preferred group order");
    require(preferred[preferred_size-1]<selected.ids.size(),"preferred group ID");
    if(std::includes(preferred,preferred+preferred_size,selected.groups.begin(),selected.groups.end())){
      selected.groups.assign(preferred,preferred+preferred_size);std::fill(selected.ids.begin(),selected.ids.end(),NONE);
      for(U i=0;i<selected.groups.size();++i)selected.ids[selected.groups[i]]=i;
    }
  }
  const auto& ids=selected.ids;const auto& groups=selected.groups;
  if(compact&&w.ranged){
    Writer b;size_t bytes=40+w.ranges.size()*20+(w.terminal.size()+groups.size())*4;b.b.reserve(bytes);
    b.magic("NSRNG003");for(U x:{w.horizon,U(w.states.size()),w.applications,U(w.terminal.size()),U(groups.size()),U(w.groups.empty()),U(w.ranges.size()),0u})b.u(x);
    b.b.resize(bytes);uint8_t* dst=b.b.data()+40;
    auto put=[&](U value){dst[0]=uint8_t(value);dst[1]=uint8_t(value>>8);dst[2]=uint8_t(value>>16);dst[3]=uint8_t(value>>24);dst+=4;};
    for(const auto& r:w.ranges){put(r.first);put(r.count);put(r.source);put(r.target);put(ids.at(r.group));}
    for(U t:w.terminal)put(t);for(U g:groups)put(g);return std::move(b);
  }
  Writer b;size_t bytes=32+w.edges.size()*12+(w.terminal.size()+groups.size())*4;b.b.reserve(bytes);
  b.magic("NSGRP002");b.u(w.horizon);b.u(w.states.size());
  b.u(w.edges.size());b.u(w.terminal.size());b.u(groups.size());b.u(w.groups.empty());
  b.b.resize(bytes);uint8_t* dst=b.b.data()+32;
  auto put=[&](U value){dst[0]=uint8_t(value);dst[1]=uint8_t(value>>8);dst[2]=uint8_t(value>>16);dst[3]=uint8_t(value>>24);dst+=4;};
  for(auto e:w.edges){put(e.src);put(ids.at(e.token));put(e.dst);}
  for(U t:w.terminal)put(t);
  for(U g:groups)put(g);
  return std::move(b);
}

// Materialize one immutable selected-membership pack on a cache miss. No
// Python integer objects, concrete stacks or environments enter this pack.
Blob dump_packed_members(const Window& w,const int64_t* model_ids,size_t count){
  require(model_ids&&count==w.vocab->count,"model token mapping shape mismatch");
  PackedGroups selected(w);const auto& groups=selected.groups;uint64_t size=0;
  for(U group:groups)size+=w.tokens(group).size();
  require(size<=(SIZE_MAX-24)/16,"packed membership size overflow");
  Writer b;b.b.reserve(24+size*16);b.magic("NSMEM002");b.u(groups.size());b.u(0);b.q(size);
  // Identical little-endian bytes; reserve exact storage once, then fill it.
  size_t offset=b.b.size();b.b.resize(offset+size*16);uint8_t* dst=b.b.data()+offset;
  auto put64=[&](uint64_t value){for(U byte=0;byte<8;++byte)*dst++=uint8_t(value>>(byte*8));};
  for(U g:groups)for(U token:w.tokens(g)){
    require(token<count&&model_ids[token]>=0,"invalid model token mapping");put64(uint64_t(model_ids[token]));
  }
  for(U g=0;g<groups.size();++g)for(size_t i=0;i<w.tokens(groups[g]).size();++i)put64(g);
  return std::move(b);
}
