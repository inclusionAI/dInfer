// Owned storage for the unchanged default choice_frontier_core materializer.
// Layout/admission follows its existing Python adapter and planner service.
struct DefaultFrontierWorkspace {
  std::vector<U> specs,masks,parents,depths,frontier_order,following_order,next_order,
    representatives,heads,tails,next_source,target_stamps,plain_targets,touched,touched_stamps,
    group_hash,group_stamps,registry_hash,registry_stamps,dynamic_buckets,active;
  std::vector<uint64_t> reachable,frontier,following,choices,compact,productive,counts;
  std::vector<choice::EffectMemoEntry> effect_memo,program_memo;
  std::vector<uint64_t> effect_row,row_hashes,row_counts;
  std::vector<U> row_widths,following_stamps,following_widths,reachable_stamps,union_sources,union_plain;
  std::vector<uint64_t> union_choices;
  choice::RerootableTopologyState state;
  choice::FrontierOptimizationWorkspace optimization;
  choice::RerootableTopologyOutput output;
  size_t capacity=0;
  bool allocate(size_t n,size_t transitions,size_t envs,U h){
    size_t words=choice::RegistryWordCount(envs);
    if(n&&words>((size_t(512)<<20)/40)/n)return false; // five matrices, 512MiB ceiling
    capacity=envs;size_t matrix=n*words,gh=1,rh=1;while(gh<n*2)gh*=2;while(rh<envs*2)rh*=2;
    specs.resize(envs);masks.resize(envs);parents.resize(envs);depths.resize(envs);
    reachable.resize(matrix);frontier.resize(matrix);following.resize(matrix);compact.resize(matrix);productive.resize(matrix);
    frontier_order.resize(n);following_order.resize(n);next_order.resize(n);representatives.resize(n);
    heads.resize(n);tails.resize(n);next_source.resize(n);target_stamps.resize(n);plain_targets.resize(n);
    touched.resize(n);touched_stamps.resize(n);group_hash.resize(gh);group_stamps.resize(gh);
    registry_hash.resize(rh);registry_stamps.resize(rh);dynamic_buckets.resize(envs);active.resize(n);
    choices.resize(transitions);counts.resize(size_t(h)+1);
    effect_memo.resize(1<<18);program_memo.resize(1<<16);effect_row.resize(words);
    row_hashes.resize(n);row_counts.resize(n);row_widths.resize(n);following_stamps.resize(n);
    following_widths.resize(n);reachable_stamps.resize(n);union_sources.resize(n);union_plain.resize(n);union_choices.resize(transitions);
    optimization.effects=mutable_span(effect_memo);optimization.programs=mutable_span(program_memo);
    optimization.effect_row=mutable_span(effect_row);optimization.row_hashes=mutable_span(row_hashes);
    optimization.row_counts=mutable_span(row_counts);optimization.row_widths=mutable_span(row_widths);
    optimization.following_stamps=mutable_span(following_stamps);optimization.following_widths=mutable_span(following_widths);
    optimization.reachable_stamps=mutable_span(reachable_stamps);optimization.union_sources=mutable_span(union_sources);
    optimization.union_plain=mutable_span(union_plain);optimization.union_choices=mutable_span(union_choices);
    return true;
  }
  choice::Status run(const choice::RerootableTopologyView& v,const choice::RerootableTopologyInput& input){
    choice::RerootableTopologyWorkspace workspace{
      mutable_span(specs),mutable_span(masks),mutable_span(parents),mutable_span(depths),
      mutable_span(reachable),mutable_span(frontier),mutable_span(following),
      mutable_span(frontier_order),mutable_span(following_order),mutable_span(next_order),
      mutable_span(representatives),mutable_span(heads),mutable_span(tails),mutable_span(next_source),
      mutable_span(target_stamps),mutable_span(plain_targets),mutable_span(choices),
      mutable_span(touched),mutable_span(touched_stamps),mutable_span(group_hash),mutable_span(group_stamps),
      mutable_span(registry_hash),mutable_span(registry_stamps),mutable_span(dynamic_buckets),&state};
    workspace.optimization=&optimization;workspace.parallel=&fa_decode::planner_parallel::SharedTeam();
    workspace.work_balanced=fa_decode::planner_parallel::WorkBalancedEnabled();
    output={mutable_span(active),mutable_span(compact),mutable_span(productive),mutable_span(counts)};
    return choice::MaterializeRerootableTopologyTrusted(v,input,&workspace,&output);
  }
};
