"""Prefix-sharing diffusion draft trees, optionally packed with next drafting.

No trained correction head is introduced. Initial scores are marginal path
probabilities, a known tree baseline. Joint mode conditions each D group on its
own causal tree ancestors; only groups on the verified path are eligible.
"""
from dataclasses import dataclass
import heapq

import torch
from transformers.cache_utils import DynamicCache

from joint_v1 import Decoder as JointBase


@dataclass(frozen=True)
class Config:
    name:str
    horizon:int=32
    nodes:int=64
    topk:int=4
    pipeline:bool=False
    anchor_count:int=1
    min_width:int=4
    temperature:float=1.0
    spine:bool=False
    ngram_weight:float=0.0


CONFIGS={c.name:c for c in [
    Config('tree128_plain',nodes=128),
    Config('tree128_spine',nodes=128,spine=True),
    Config('tree128_t07',nodes=128,temperature=0.7),
    Config('tree128_spine_t07',nodes=128,temperature=0.7,spine=True),
    Config('tree128_spine_ng02',nodes=128,spine=True,ngram_weight=0.2),
    Config('tree128_t07_ng02',nodes=128,temperature=0.7,ngram_weight=0.2),
    Config('tree256_h64_spine',nodes=256,horizon=64,spine=True),
    Config('tree256_h64_t07',nodes=256,horizon=64,temperature=0.7),
]}


class Decoder(JointBase):
    def append_history(self,values):
        for token in values:
            for order in [2,3]:
                if len(self.history)<order-1:continue
                context=tuple(self.history[-(order-1):])
                counts=self.ngrams[order].setdefault(context,{})
                counts[token]=counts.get(token,0)+1
            self.history.append(token)

    def build_tree(self,logits,seed,config):
        import math
        logp=(logits[0].float()/config.temperature).log_softmax(-1)
        vals,ids=logp.topk(config.topk,dim=-1)
        primary=logits[0].argmax(-1).tolist()
        vals=vals.tolist();ids=ids.tolist()
        for d,token in enumerate(primary):
            if ids[d][0]!=token:
                pairs=[(vals[d][0],token)]+[(v,t) for v,t in zip(vals[d],ids[d]) if t!=token]
                vals[d]=[v for v,t in pairs[:config.topk]];ids[d]=[t for v,t in pairs[:config.topk]]
        root=int(seed.item())
        tokens=[root];parents=[-1];depth=[0];scores=[0.0];heap=[];serial=0;existing={}
        def local_score(parent,value,token):
            weight=config.ngram_weight
            if weight==0:return value
            if depth[parent]>=2:context=(tokens[parents[parent]],tokens[parent])
            elif depth[parent]==1:context=(self.history[-1],tokens[parent])
            else:context=tuple(self.history[-2:])
            counts=self.ngrams[3].get(context)
            if not counts:counts=self.ngrams[2].get(context[-1:])
            if not counts:return value
            probability=(counts.get(token,0)+4*math.exp(value))/(sum(counts.values())+4)
            return (1-weight)*value+weight*math.log(max(probability,1e-30))
        def add_node(parent,token,d,score):
            index=len(tokens);tokens.append(token);parents.append(parent);depth.append(d);scores.append(score)
            existing[(parent,token)]=index
            return index
        def expand(parent):
            nonlocal serial
            d=depth[parent]
            if d>=len(ids):return
            for value,token in zip(vals[d],ids[d]):
                if (parent,token) in existing:continue
                score=scores[parent]+local_score(parent,value,token);serial+=1
                heapq.heappush(heap,(-score,serial,parent,token,d+1))
        if config.spine:
            parent=0
            for d in range(len(ids)):
                if len(tokens)>=config.nodes:break
                value,token=vals[d][0],ids[d][0]
                parent=add_node(parent,token,d+1,scores[parent]+local_score(parent,value,token))
            for node in range(len(tokens)):expand(node)
        else:expand(0)
        while heap and len(tokens)<config.nodes:
            negative,_,parent,token,d=heapq.heappop(heap)
            if (parent,token) in existing:continue
            index=add_node(parent,token,d,-negative);expand(index)
        children=[{} for _ in tokens];ancestor=[]
        for i,parent in enumerate(parents):
            if parent>=0:children[parent][tokens[i]]=i
            chain=[];n=i
            while n>=0:chain.append(n);n=parents[n]
            ancestor.append(list(reversed(chain)))
        return dict(tokens=tokens,parents=parents,depth=depth,scores=scores,children=children,ancestor=ancestor)

    @staticmethod
    def select_anchors(tree,config):
        if not config.pipeline:return []
        others=sorted(range(1,len(tree['tokens'])),key=lambda i:tree['scores'][i]+__import__('math').log(tree['depth'][i]+1),reverse=True)
        return [0]+others[:max(0,config.anchor_count-1)]

    def tree_pack(self,tree,prefix,config,device):
        nv=len(tree['tokens']);h=config.horizon;anchors=self.select_anchors(tree,config)
        size=nv+len(anchors)*(h+1)
        tokens=torch.full((1,size),self.model.mask_token_id,device=device,dtype=torch.long)
        tokens[:,:nv]=torch.tensor(tree['tokens'],device=device)[None]
        positions=torch.empty(size,device=device,dtype=torch.long)
        positions[:nv]=prefix+torch.tensor(tree['depth'],device=device)
        allow=torch.zeros((size,prefix+size),device=device,dtype=torch.bool);allow[:,:prefix]=True
        rows=[i for i,chain in enumerate(tree['ancestor']) for _ in chain]
        cols=[j for chain in tree['ancestor'] for j in chain]
        allow[torch.tensor(rows,device=device),prefix+torch.tensor(cols,device=device)]=True
        for group,anchor in enumerate(anchors):
            start=nv+group*(h+1);end=start+h+1
            tokens[:,start]=tree['tokens'][anchor]
            positions[start:end]=torch.arange(prefix+tree['depth'][anchor],prefix+tree['depth'][anchor]+h+1,device=device)
            before=tree['ancestor'][anchor][:-1]
            if before:allow[start:end,prefix+torch.tensor(before,device=device)]=True
            allow[start:end,prefix+start:prefix+end]=True
        dtype=next(self.model.encoder.parameters()).dtype
        mask=torch.zeros(allow.shape,device=device,dtype=dtype).masked_fill_(~allow,torch.finfo(dtype).min)
        return tokens,positions,mask[None,None],anchors

    def draft_logits(self,seed,cache,width):
        block=torch.full((1,width),self.model.mask_token_id,device=seed.device,dtype=torch.long);block[:,:1]=seed
        self._mode(True,True)
        out=self.model.encoder(input_ids=block,past_key_values=cache,use_cache=False)
        return self.model.diffusion_head(out.last_hidden_state[:,1:])

    @staticmethod
    def compact_cache(cache,prefix,path,device):
        indices=torch.cat([torch.arange(prefix,device=device),prefix+torch.tensor(path,device=device)])
        for layer in cache.layers:
            layer.keys=layer.keys.index_select(-2,indices)
            layer.values=layer.values.index_select(-2,indices)

    @torch.no_grad()
    def generate(self,prompt,config,max_new_tokens=1024,eos_token_id=None):
        try:return self._generate_tree(prompt,config,max_new_tokens,eos_token_id)
        finally:self._mode(False,False)

    def _generate_tree(self,prompt,config,max_new_tokens,eos_token_id):
        self._mode(False,False)
        self.history=[];self.ngrams={2:{},3:{}}
        self.append_history(prompt[0].tolist())
        out=self.model.encoder(input_ids=prompt,past_key_values=DynamicCache(),use_cache=True,use_causal_mask=True)
        cache=out.past_key_values;seed=self.model.diffusion_head(out.last_hidden_state[:,-1:]).argmax(-1)
        generated=[seed];total=1;nfe=1;cycles=[];device=prompt.device
        self.append_history([int(seed.item())])
        if seed.item()==eos_token_id or max_new_tokens<=1:return seed,dict(nfe=nfe,cycles=cycles)
        logits=self.draft_logits(seed,cache,config.horizon);nfe+=1
        tree=self.build_tree(logits,seed,config)
        while total<max_new_tokens:
            prefix=cache.get_seq_length();nv=len(tree['tokens'])
            tokens,positions,mask,anchors=self.tree_pack(tree,prefix,config,device)
            self._mode(False,config.pipeline,nv if config.pipeline else None)
            out=self.model.encoder(input_ids=tokens,attention_mask=mask,position_ids=positions[None],
                cache_position=positions,past_key_values=cache,use_cache=True,use_causal_mask=True)
            cache=out.past_key_values;nfe+=1
            ar=self.model.diffusion_head(out.last_hidden_state[:,:nv]).argmax(-1)
            predictions=ar[0].tolist();node=0;path=[0]
            while predictions[node] in tree['children'][node]:
                node=tree['children'][node][predictions[node]];path.append(node)
            committed=ar[:,torch.tensor(path,device=device)][:,:max_new_tokens-total]
            eos=(committed[0]==eos_token_id).nonzero(as_tuple=True)[0];stop=eos.numel()>0
            if stop:committed=committed[:,:int(eos[0].item())+1]
            generated.append(committed);actual=committed.shape[1];total+=actual
            self.append_history([predictions[n] for n in path[:actual]])
            record=dict(width=max(tree['depth'])+1,accepted_draft=min(len(path)-1,actual),
                matched_prefix_before_stop=len(path)-1,committed=actual,draft_nfe=0,branches=1,
                verified_positions=nv,packed_positions=tokens.shape[1],tree_nodes=nv,
                anchor_count=len(anchors),fallback_draft=False)
            cycles.append(record)
            if stop or total>=max_new_tokens:break
            self.compact_cache(cache,prefix,path,device)
            seed=ar[:,node:node+1]
            if not config.pipeline:
                logits=self.draft_logits(seed,cache,config.horizon);nfe+=1;record['draft_nfe']=1
            else:
                valid=[a for a in anchors if a in path]
                anchor=max(valid,key=lambda a:tree['depth'][a]);delta=tree['depth'][node]-tree['depth'][anchor]
                group=anchors.index(anchor);start=nv+group*(config.horizon+1)
                if config.horizon-delta<config.min_width:
                    logits=self.draft_logits(seed,cache,config.horizon);nfe+=1
                    record['draft_nfe']=1;record['fallback_draft']=True
                else:
                    hidden=out.last_hidden_state[:,start+delta+2:start+config.horizon+1]
                    logits=self.model.diffusion_head(hidden)
                    record['anchor_lag']=delta;record['selected_anchor_depth']=tree['depth'][anchor]
            tree=self.build_tree(logits,seed,config)
        return torch.cat(generated,dim=1),dict(nfe=nfe,cycles=cycles)
