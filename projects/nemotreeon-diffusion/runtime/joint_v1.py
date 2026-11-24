"""Training-free packed verify/refresh pipeline, with causal verifier KV.

V nodes are a causal chain. Every selected anchor has a separate bidirectional
draft group [duplicate anchor, MASK^horizon]. Draft groups see only causal V
ancestors before their anchor and their own group. LoRA contributes only to D.
After verification only a group whose anchor is on the accepted path is reused.
This is related to quadratic self-speculation/PRESTO, not a novelty claim.
"""
from dataclasses import dataclass

import torch
from transformers.cache_utils import DynamicCache


@dataclass(frozen=True)
class Config:
    name: str
    horizon: int = 32
    anchor_stride: int = 0
    include_last: bool = False
    min_width: int = 4


CONFIGS = {c.name:c for c in [
    Config('joint_s0_h16',16), Config('joint_s0_h32',32),
    Config('joint_s0_h64',64), Config('joint_s0_h128',128),
    Config('joint_ends_h32',32,0,True), Config('joint_ends_h64',64,0,True),
    Config('joint_s4_h16',16,4,True), Config('joint_s4_h32',32,4,True),
    Config('joint_s8_h64',64,8,True),
    Config('joint_all_h8',8,1,True), Config('joint_all_h16',16,1,True),
]}


class Decoder:
    def __init__(self,model,use_lora=False):
        self.model=model;self.use_lora=use_lora
        self.attentions=[l.self_attn for l in model.encoder.layers]
        self.adapters=[m for m in model.modules() if hasattr(m,'_disable_adapters')]
        self.mode=None;self.nverify=None;self.handles=[]
        for module in self.adapters:
            if hasattr(module,'lora_B'):
                for projection in module.lora_B.values():
                    self.handles.append(projection.register_forward_hook(self._lora_role))

    def _lora_role(self,module,inputs,result):
        if self.nverify is not None:
            result[:,:self.nverify].zero_()
        return result

    def _mode(self,diffusion,lora,nverify=None):
        state=(diffusion,lora and self.use_lora)
        if self.mode!=state:
            for attn in self.attentions:attn.diffusion_lm=diffusion
            for adapter in self.adapters:adapter._disable_adapters=not state[1]
            self.mode=state
        self.nverify=nverify

    @staticmethod
    def anchors(nv,config):
        positions=list(range(0,nv,config.anchor_stride)) if config.anchor_stride else [0]
        if config.include_last and positions[-1]!=nv-1:positions.append(nv-1)
        return positions

    def pack(self,proposal,prefix,config):
        nv=proposal.shape[1];h=config.horizon;anchors=self.anchors(nv,config)
        size=nv+len(anchors)*(h+1);device=proposal.device
        tokens=torch.full((1,size),self.model.mask_token_id,device=device,dtype=torch.long)
        tokens[:,:nv]=proposal
        positions=torch.empty(size,device=device,dtype=torch.long)
        positions[:nv]=torch.arange(prefix,prefix+nv,device=device)
        allowed=torch.zeros((size,prefix+size),device=device,dtype=torch.bool)
        allowed[:,:prefix]=True
        allowed[:nv,prefix:prefix+nv]=torch.ones((nv,nv),device=device,dtype=torch.bool).tril()
        for group,anchor in enumerate(anchors):
            start=nv+group*(h+1);end=start+h+1
            tokens[:,start]=proposal[:,anchor]
            positions[start:end]=torch.arange(prefix+anchor,prefix+anchor+h+1,device=device)
            allowed[start:end,prefix:prefix+anchor]=True
            allowed[start:end,prefix+start:prefix+end]=True
        dtype=next(self.model.encoder.parameters()).dtype
        mask=torch.zeros(allowed.shape,device=device,dtype=dtype).masked_fill_(~allowed,torch.finfo(dtype).min)
        return tokens,positions,mask[None,None],anchors

    def packed_forward(self,proposal,cache,config):
        tokens,positions,mask,anchors=self.pack(proposal,cache.get_seq_length(),config)
        self._mode(False,True,proposal.shape[1])
        out=self.model.encoder(input_ids=tokens,attention_mask=mask,position_ids=positions[None],
            cache_position=positions,past_key_values=cache,use_cache=True,use_causal_mask=True)
        return out,anchors,tokens.shape[1]

    def fresh(self,seed,cache,width):
        block=torch.full((1,width),self.model.mask_token_id,device=seed.device,dtype=torch.long)
        block[:,:1]=seed
        self._mode(True,True)
        out=self.model.encoder(input_ids=block,past_key_values=cache,use_cache=False)
        proposal=self.model.diffusion_head(out.last_hidden_state).argmax(-1)
        proposal[:,:1]=seed
        return proposal

    @torch.no_grad()
    def generate(self,prompt,config,max_new_tokens=1024,eos_token_id=None):
        try:return self._generate(prompt,config,max_new_tokens,eos_token_id)
        finally:self._mode(False,False)

    def _generate(self,prompt,config,max_new_tokens,eos_token_id):
        self._mode(False,False)
        out=self.model.encoder(input_ids=prompt,past_key_values=DynamicCache(),use_cache=True,use_causal_mask=True)
        cache=out.past_key_values
        seed=self.model.diffusion_head(out.last_hidden_state[:,-1:]).argmax(-1)
        generated=[seed];total=1;nfe=1;cycles=[]
        if seed.item()==eos_token_id or max_new_tokens<=1:return seed,dict(nfe=nfe,cycles=cycles)
        proposal=self.fresh(seed,cache,config.horizon);nfe+=1
        while total<max_new_tokens:
            nv=proposal.shape[1];prefix=cache.get_seq_length()
            out,anchors,packed_positions=self.packed_forward(proposal,cache,config)
            cache=out.past_key_values;nfe+=1
            ar=self.model.diffusion_head(out.last_hidden_state[:,:nv]).argmax(-1)
            matches=int((ar[:,:-1]==proposal[:,1:]).long().cumprod(-1).sum().item())
            accepted=matches+1
            committed=ar[:,:min(accepted,max_new_tokens-total)]
            eos=(committed[0]==eos_token_id).nonzero(as_tuple=True)[0]
            stop=eos.numel()>0
            if stop:committed=committed[:,:int(eos[0].item())+1]
            generated.append(committed);actual=committed.shape[1];total+=actual
            record=dict(width=nv,accepted_draft=min(matches,actual),matched_prefix_before_stop=matches,
                        committed=actual,draft_nfe=0,branches=1,verified_positions=nv,
                        packed_positions=packed_positions,anchor_count=len(anchors),horizon=config.horizon,
                        fallback_draft=False,draft_positions_projected=0)
            cycles.append(record)
            if stop or total>=max_new_tokens:break
            anchor=max(i for i in anchors if i<=matches)
            group=anchors.index(anchor);delta=matches-anchor
            seed=ar[:,matches:matches+1]
            cache.crop(prefix+accepted)
            if config.horizon-delta<config.min_width:
                proposal=self.fresh(seed,cache,config.horizon);nfe+=1
                record['fallback_draft']=True;record['draft_nfe']=1
            else:
                start=nv+group*(config.horizon+1)
                hidden=out.last_hidden_state[:,start+delta+2:start+config.horizon+1]
                suffix=self.model.diffusion_head(hidden).argmax(-1) if hidden.shape[1] else seed[:,:0]
                proposal=torch.cat([seed,suffix],dim=1)
                record['draft_positions_projected']=hidden.shape[1]
                record['selected_anchor']=anchor;record['anchor_lag']=delta
        return torch.cat(generated,dim=1),dict(nfe=nfe,cycles=cycles)
