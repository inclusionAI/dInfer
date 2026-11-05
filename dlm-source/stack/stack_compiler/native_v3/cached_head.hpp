// Cold H-bounded concrete prefix, with a private append-only overlay per request.
// No full closure is requested; boundary rows can be absent and extended later.
struct CachedHead {
  std::shared_ptr<const Session> base;
  std::unique_ptr<Window> first;
  double cold_ms=0;
};
std::shared_ptr<const CachedHead> prepare_head(std::shared_ptr<const Program> p,
    std::shared_ptr<const TokenProgram> t,std::shared_ptr<Vocabulary> v,
    std::shared_ptr<const TemplateGraph> templates,U h,bool final,U cap,U edge_cap){
  auto begin=Clock::now();auto result=std::make_shared<CachedHead>();
  auto session=std::make_shared<Session>(std::move(p),cap);session->bind_tokens(std::move(t));
  if(templates)session->bind_templates(std::move(templates));
  session->enable_lazy_productivity();
  result->first=build(session,std::move(v),session->start,h,final,cap,edge_cap,false,true);
  result->base=std::move(session);result->cold_ms=ms(begin);return result;
}
Blob head_stats(const CachedHead& head){
  const auto& s=*head.base;const auto& w=*head.first;Writer b;b.d(head.cold_ms);
  for(auto x:{uint64_t(w.horizon),uint64_t(w.final),uint64_t(s.states.size()),uint64_t(s.stacks.size()),
      s.row_miss,uint64_t(w.states.size()),uint64_t(w.edges.size()),s.token_program_applications,
      uint64_t(s.env_count()),s.env_completion_queries,s.env_completion_work,s.env_completion_peak})b.q(x);
  return std::move(b);
}
