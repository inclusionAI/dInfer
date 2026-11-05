// Finite marker monitor. Its token projection is SCHEMA universal; no stacks,
// H, request state or path are retained. Ordinary bytes cannot impersonate an
// atomic control: controls reset the monitor only at an accepting byte state.
struct ProtocolGuard {
  U start=0,count=0;
  std::vector<U> accept,targets;
  std::vector<std::vector<std::pair<U,std::vector<U>>>> rows;
  explicit ProtocolGuard(Reader& r){
    r.magic("NSGRD001");U n=r.u();start=r.u();count=r.u();
    require(n>0&&n<=4096&&start<n&&count>0&&count<=1000000,"invalid guard dimensions");
    accept.resize(n);for(U& x:accept){x=r.u();require(x<2,"invalid guard accept");}
    std::vector<U> transitions(size_t(n)*256);
    for(U& x:transitions){x=r.u();require(x==NONE||x<n,"invalid guard transition");}
    std::vector<std::vector<uint8_t>> pieces(count);std::vector<I> kinds(count);
    for(U t=0;t<count;++t){I size=r.i();require(size>=-2&&size<=1048576,"invalid guard token");kinds[t]=size;
      if(size>=0){require(size_t(size)<=r.n-r.k,"truncated guard token");pieces[t].assign(r.p+r.k,r.p+r.k+size);r.k+=size;}}
    r.end();require(uint64_t(n)*count<=128000000,"guard projection capacity");
    targets.assign(size_t(n)*count,NONE);rows.resize(n);
    for(U s=0;s<n;++s){std::map<U,std::vector<U>> grouped;
      for(U t=0;t<count;++t){U d=s;
        if(kinds[t]==-2)d=accept[s]?start:NONE;
        else if(kinds[t]==-1)d=accept[s]?s:NONE;
        else for(uint8_t byte:pieces[t]){if(d==NONE)break;d=transitions[size_t(d)*256+byte];}
        targets[size_t(s)*count+t]=d;if(d!=NONE)grouped[d].push_back(t);
      }
      for(auto& item:grouped)rows[s].emplace_back(item.first,std::move(item.second));
    }
  }
  U target(U state,U token)const{require(state<rows.size()&&token<count,"invalid guard lookup");return targets[size_t(state)*count+token];}
};

std::unique_ptr<Window> build_guarded(std::shared_ptr<Session> s,std::shared_ptr<Vocabulary> v,
    const ProtocolGuard& guard,U start,U monitor,U h,bool final,U cell_cap,U edge_cap,bool exact_partial=false){
  require(h>0&&h<=1024&&cell_cap>0&&edge_cap>0,"invalid window limits");
  require(start<s->state_count()&&monitor<guard.rows.size()&&guard.count==v->count,"invalid protocol start/vocabulary");
  auto begin=Clock::now();auto w=std::make_unique<Window>();w->session=s;w->token_program=s->token_program;w->vocab=v;w->horizon=h;w->final=final;
  std::vector<U> monitors{monitor};w->states.push_back(start);w->distance.push_back(0);w->groups.push_back({});
  std::map<std::pair<U,U>,U> cells{{{start,monitor},0}};
  using Parts=std::vector<std::pair<U,U>>;
  std::map<std::pair<U,U>,Parts> intersections;
  for(U src=0;src<w->states.size();++src){
    U state=w->states[src],m=monitors[src];w->offsets.push_back(w->edges.size());
    if((!final&&!exact_partial)||(s->complete(state)&&guard.accept[m]))w->terminal.push_back(src);
    if(!exact_partial&&w->distance[src]>=h)continue;
    // Copy the small row: new concrete states can invalidate unordered maps.
    auto row=s->row(state,*v);
    for(auto [group,raw_dst]:row){auto key=std::make_pair(group,m);auto known=intersections.find(key);
      if(known==intersections.end()){
        Parts parts;const auto& tokens=s->tokens(group);
        for(const auto& [next,allowed]:guard.rows[m]){std::vector<U> common;
          std::set_intersection(tokens.begin(),tokens.end(),allowed.begin(),allowed.end(),std::back_inserter(common));
          if(!common.empty()){U id=w->groups.size();w->groups.push_back(std::move(common));parts.emplace_back(id,next);}}
        known=intersections.emplace(key,std::move(parts)).first;
      }
      for(auto [g,next]:known->second){auto k=std::make_pair(raw_dst,next);auto it=cells.find(k);U dst;
        if(it==cells.end()){require(w->states.size()<cell_cap,"protocol cell cap");dst=w->states.size();cells.emplace(k,dst);w->states.push_back(raw_dst);monitors.push_back(next);w->distance.push_back(w->distance[src]+1);}
        else dst=it->second;
        require(w->edges.size()<edge_cap,"protocol edge cap");w->edges.push_back({src,g,dst});
      }
    }
  }
  w->offsets.push_back(w->edges.size());if(exact_partial)mark_exact_productive(*w);w->build_ms=ms(begin);return w;
}
