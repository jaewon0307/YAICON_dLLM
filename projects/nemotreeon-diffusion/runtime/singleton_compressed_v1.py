"""H18: algebraically compressed corpus-free AR transition codebooks.

The candidate pool is unchanged; a candidate-only correction has an explicit
outside-mass normalizer. All outputs still pass full AR tree verification.
The 1 GiB feature table is compiled without data/training and its cost is logged.
"""
from dataclasses import dataclass
import heapq
import math
import numpy as np
import torch
from common import CAMPAIGN
from tree_v2 import Config as TreeConfig,Decoder as TreeDecoder
from tree_reference_v1 import Decoder as CanonicalDecoder

@dataclass(frozen=True)
class Config(TreeConfig):
    strength:float=.3
    correction:str='ratio'
    clip:float=8.
    gated:bool=True
    normalization:str='intervention'
    use_log_normalizers:bool=False
    projection_rank:int=64

CONFIGS={c.name:c for c in [
    TreeConfig('lazy128_h64_k8',nodes=128,horizon=64,topk=8),
    TreeConfig('lazy128_h64_k32',nodes=128,horizon=64,topk=32),
    Config('compressed_zero8',nodes=128,horizon=64,topk=8,strength=0),
    Config('compressed64_k8_c4',nodes=128,horizon=64,topk=8,strength=1.,clip=4.,projection_rank=64),
    Config('compressed128_k8_c4',nodes=128,horizon=64,topk=8,strength=1.,clip=4.,projection_rank=128),
    Config('compressed256_k8_c4',nodes=128,horizon=64,topk=8,strength=1.,clip=4.,projection_rank=256),
    Config('compressed64_k32_c4',nodes=128,horizon=64,topk=32,strength=1.,clip=4.,projection_rank=64),
    Config('compressed64_k8_c8',nodes=128,horizon=64,topk=8,strength=1.,clip=8.,projection_rank=64),
    Config('compressed64_k8_a03',nodes=128,horizon=64,topk=8,strength=.3,clip=8.,projection_rank=64),
    Config('compressed64_k8_mass',nodes=128,horizon=64,topk=8,strength=1.,clip=4.,normalization='preserve_mass',projection_rank=64),
    Config('compressed64_k8_pmi',nodes=128,horizon=64,topk=8,strength=1.,clip=4.,correction='mask_pmi',projection_rank=64,use_log_normalizers=True),
]}

def conditional_tree(seed,ids,edge_logprobs,nodes):
    h,k=ids.shape;tokens=[int(seed)];parents=[-1];depth=[0];scores=[0.];ranks=[0]
    heap=[];row_orders={};expansions={};serial=0
    def push(parent,offset):
        order,base=expansions[parent];r=int(order[offset]);d=depth[parent]
        score=scores[parent]+float(edge_logprobs[d,ranks[parent],r])
        heapq.heappush(heap,(-score,base+r,parent,offset,r))
    def expand(parent):
        nonlocal serial
        d=depth[parent]
        if d>=h:return
        key=(d,ranks[parent])
        if key not in row_orders:row_orders[key]=np.argsort(-edge_logprobs[key],kind='stable')
        order=row_orders[key];base=serial;serial+=k;expansions[parent]=(order,base);push(parent,0)
    expand(0)
    while heap and len(tokens)<nodes:
        negative,_,parent,offset,r=heapq.heappop(heap);d=depth[parent]
        if offset+1<k:push(parent,offset+1)
        index=len(tokens);tokens.append(int(ids[d,r]));parents.append(parent);depth.append(d+1);scores.append(-negative);ranks.append(r);expand(index)
    children=[{} for _ in tokens];ancestor=[]
    for i,parent in enumerate(parents):
        if parent>=0:children[parent][tokens[i]]=i
        chain=[];node=i
        while node>=0:chain.append(node);node=parents[node]
        ancestor.append(list(reversed(chain)))
    return dict(tokens=tokens,parents=parents,depth=depth,scores=scores,children=children,ancestor=ancestor)

def corrected_edges(logq,delta,gate,strength,clip,normalization="intervention"):
    """Unlisted vocabulary retains its q weight; normalize the intervention."""
    adjusted=logq[:,None,:]+strength*delta.clamp(-clip,clip)
    if normalization=='preserve_mass':
        result=logq.logsumexp(-1)[:,None,None]+adjusted.log_softmax(-1)
        return torch.where(gate[:,:,None],result,logq[:,None,:])
    assert normalization=='intervention'
    outside=torch.log1p(-logq.exp().sum(-1).clamp(max=1.))
    logz=torch.logaddexp(outside[:,None],adjusted.logsumexp(-1))
    result=adjusted-logz[:,:,None]
    return torch.where(gate[:,:,None],result,logq[:,None,:])

class Decoder(TreeDecoder):
    def __init__(self,model,use_lora=False):
        super().__init__(model,use_lora)
        directory=CAMPAIGN/'banks/ar_singletons_compressed_v1';assert (directory/'COMPLETED').exists()
        self.codebooks={}
        for rank in [64,128,256]:
            data=torch.load(directory/f'rank{rank}.pt',map_location='cpu',weights_only=True)
            self.codebooks[rank]=(data['left'].to(model.diffusion_head.weight.device),data['right'].to(model.diffusion_head.weight.device))
        directory=CAMPAIGN/'banks/ar_normalizers_v1';assert (directory/'COMPLETED').exists()
        normalizers=torch.load(directory/'normalizers.pt',map_location='cpu',weights_only=True)
        self.log_normalizers=normalizers['log_normalizers'].to(model.diffusion_head.weight.device)

    def build_tree(self,logits,seed,config):
        if not isinstance(config,Config):return CanonicalDecoder.build_tree(self,logits,seed,config)
        if config.strength==0:
            baseline=TreeConfig(f'lazy128_h64_k{config.topk}',nodes=config.nodes,horizon=config.horizon,topk=config.topk)
            return CanonicalDecoder.build_tree(self,logits,seed,baseline)
        logp=logits[0].float().log_softmax(-1);h,v=logp.shape;k=config.topk;device=logp.device
        ids=logp.topk(k,dim=-1).indices;primary=logits[0].argmax(-1)
        ranks=torch.arange(k,device=device)[None].expand(h,-1);matching=ids==primary[:,None]
        order=torch.where(matching,-torch.ones_like(ranks),ranks).argsort(dim=-1,stable=True)
        ids=ids.gather(1,order)
        missing=~matching.any(-1);replacement=torch.cat([primary[:,None],ids[:,:-1]],dim=1)
        ids=torch.where(missing[:,None],replacement,ids)
        unique=torch.unique(torch.cat([ids.flatten(),seed.flatten(),torch.tensor([self.model.mask_token_id],device=device)]))
        lookup=torch.full((v,),-1,device=device,dtype=torch.long);lookup[unique]=torch.arange(len(unique),device=device)
        left,right=self.codebooks[config.projection_rank]
        states=left.index_select(0,unique).float()
        weight=right.index_select(0,unique).float()
        pair=states@weight.T
        if config.use_log_normalizers:pair=pair-self.log_normalizers[unique][:,None]
        previous=torch.cat([seed.reshape(1,1).expand(1,k),ids[:-1]],dim=0)
        reference=torch.cat([seed.flatten(),primary[:-1]])
        candidate_columns=lookup[ids]
        actual=pair[lookup[previous][:,:,None],candidate_columns[:,None,:]]
        if config.correction=='ratio':
            control=pair[lookup[reference][:,None],candidate_columns];delta=actual-control[:,None,:]
        elif config.correction=='mask_pmi':
            control=pair[lookup[self.model.mask_token_id],candidate_columns];delta=actual-control[:,None,:]
        elif config.correction=='absolute':raise ValueError('Centered codebooks support ratio corrections only')
        else:raise ValueError(config.correction)
        gate=previous!=reference[:,None] if config.gated else torch.ones_like(previous,dtype=torch.bool)
        gate[0]=False
        edges=corrected_edges(logp.gather(1,ids),delta,gate,config.strength,config.clip,config.normalization)
        return conditional_tree(int(seed.item()),ids.cpu().numpy(),edges.cpu().numpy(),config.nodes)
