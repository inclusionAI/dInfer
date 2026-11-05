"""Reusable queried alpha/beta stage; no model or TP imports."""
import os
import torch


class PosteriorQueryOperator:
 """MAP-path and current-token FP32 marginals on the same native lease.

 ``stable_input`` retains an owned current-token buffer for captured reuse.
 Native arithmetic stays FP32; pair_dtype only controls the transport matrix.
 The adapter owns any model-specific interpretation and publication.
 """
 def __init__(self,native,lease,current,*,stable_input=False,pair_dtype=torch.float32):
  self.context=native.PosteriorContext(lease,True)
  self.paired=hasattr(self.context,'launch_paired') and os.environ.get('DCONSTRAIN_POSTERIOR_PAIR','1')!='0'
  # A retained graph owns this small input rather than the previous BLOCK's
  # history storage. The common GraphRuntime already uses the same pattern.
  self.stable_input=stable_input
  self.current_tokens=current.clone() if stable_input else current
  self.unfrozen=torch.zeros_like(current,dtype=torch.bool)
  self.bound_lease=None
  self.bind(lease)
  self.current=torch.empty_like(self.context.values)
  self.pair=torch.empty((current.numel(),2),device=current.device,dtype=pair_dtype)
 def stage_current(self,current):
  if self.stable_input:self.current_tokens.copy_(current)
 def bind(self,lease):
  self.context.bind(lease)
  if self.bound_lease is not lease:
   # The caller requests an unconditioned canvas. Initialize the
   # shared posterior's fixed-row view on every new owner, including reuse.
   lease.stage_fixed(self.current_tokens,self.unfrozen)
   self.bound_lease=lease
 def capture(self,lease,scores,invalid):
  if self.paired:self.context.launch_paired(lease,scores,self.current_tokens,self.current,invalid)
  else:
   self.context.launch(lease,scores,True,invalid)
   self.context.query(lease,scores,self.current_tokens,self.current)
  self.pair[:,0].copy_(self.context.values)
  self.pair[:,1].copy_(self.current)
