"""Single-rank corpus-free ratio implementation with local batched products.

Same proposal heuristic as singleton_compressed_prob_v1. This implementation
avoids a vocabulary-sized lookup and the all-unique-token cross product.
Only the frozen rank128 codebook is loaded (64 MiB plus 0.5 MiB logZ).
No new model forward, data, parameters, or training are introduced.
"""
import torch
from common import CAMPAIGN
from tree_v2 import Config as TreeConfig, Decoder as TreeDecoder
from tree_reference_v1 import Decoder as CanonicalDecoder
from singleton_compressed_v1 import Config, corrected_edges, conditional_tree

CONFIGS={c.name:c for c in [
    TreeConfig('lazy128_h64_k8',nodes=128,horizon=64,topk=8),
    TreeConfig('lazy128_h64_k32',nodes=128,horizon=64,topk=32),
    Config('fast_zero8',nodes=128,horizon=64,topk=8,strength=0,projection_rank=128),
    Config('fast128_k8_c4',nodes=128,horizon=64,topk=8,strength=1.,clip=4.,projection_rank=128,use_log_normalizers=True),
]}

class Decoder(TreeDecoder):
    def __init__(self,model,use_lora=False):
        super().__init__(model,use_lora)
        directory=CAMPAIGN/'banks/ar_singletons_compressed_v1'
        assert (directory/'COMPLETED').exists()
        data=torch.load(directory/'rank128.pt',map_location='cpu',weights_only=True)
        device=model.diffusion_head.weight.device
        self.left=data['left'].to(device);self.right=data['right'].to(device)
        directory=CAMPAIGN/'banks/ar_normalizers_v1'
        assert (directory/'COMPLETED').exists()
        data=torch.load(directory/'normalizers.pt',map_location='cpu',weights_only=True)
        self.log_normalizers=data['log_normalizers'].to(device)

    def build_tree(self,logits,seed,config):
        if not isinstance(config,Config) or config.strength==0:
            c=TreeConfig('canonical',nodes=config.nodes,horizon=config.horizon,topk=config.topk)
            return CanonicalDecoder.build_tree(self,logits,seed,c)
        assert config.projection_rank==128 and config.correction=='ratio'
        logp=logits[0].float().log_softmax(-1);h,v=logp.shape;k=config.topk;device=logp.device
        ids=logp.topk(k,dim=-1).indices;primary=logits[0].argmax(-1)
        ranks=torch.arange(k,device=device)[None].expand(h,-1);matching=ids==primary[:,None]
        order=torch.where(matching,-torch.ones_like(ranks),ranks).argsort(dim=-1,stable=True)
        ids=ids.gather(1,order)
        replacement=torch.cat([primary[:,None],ids[:,:-1]],dim=1)
        ids=torch.where((~matching.any(-1))[:,None],replacement,ids)
        previous=torch.cat([seed.reshape(1,1).expand(1,k),ids[:-1]],dim=0)
        # The canonical predecessor is rank zero after the explicit tie handling.
        reference=previous[:,0]
        left=self.left[previous].float();right=self.right[ids].float()
        pair=torch.bmm(left,right.transpose(1,2))
        if config.use_log_normalizers:pair=pair-self.log_normalizers[previous][:,:,None]
        delta=pair-pair[:,0:1,:]
        gate=previous!=reference[:,None]
        edges=corrected_edges(logp.gather(1,ids),delta,gate,config.strength,config.clip,config.normalization)
        return conditional_tree(int(seed.item()),ids.cpu().numpy(),edges.cpu().numpy(),config.nodes)
