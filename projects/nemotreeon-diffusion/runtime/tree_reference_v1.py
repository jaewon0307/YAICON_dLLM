"""DDTree-style lazy sibling/child search; no new algorithm claim.

The current plain tree only considers top4 at each position. Increasing the
candidate vocabulary with a lazy heap tests that restriction without increasing
the verifier's node budget. Virtual insertion serials preserve the existing
all-children builder's tie ordering when candidate sets agree.
"""
import heapq
from tree_v2 import Config,Decoder as TreeDecoder

CONFIGS={c.name:c for c in [Config('tree128_plain',nodes=128),
    Config('lazy128_k4',nodes=128,topk=4),Config('lazy128_k8',nodes=128,topk=8),
    Config('lazy128_k16',nodes=128,topk=16),Config('lazy128_k127',nodes=128,topk=127),
    Config('lazy128_h64_k127',nodes=128,horizon=64,topk=127),
    Config('lazy256_h64_k255',nodes=256,horizon=64,topk=255)]}

class Decoder(TreeDecoder):
    def build_tree(self,logits,seed,config):
        if config.name=='tree128_plain':return super().build_tree(logits,seed,config)
        assert not config.spine and not config.ngram_weight and config.temperature==1
        logp=logits[0].float().log_softmax(-1);k=min(config.topk,logp.shape[-1])
        values,ids=logp.topk(k,dim=-1);primary=logits[0].argmax(-1).tolist()
        values=values.tolist();ids=ids.tolist()
        for d,token in enumerate(primary):
            if ids[d][0]!=token:
                pairs=[(values[d][0],token)]+[(v,t) for v,t in zip(values[d],ids[d]) if t!=token]
                values[d]=[v for v,t in pairs[:k]];ids[d]=[t for v,t in pairs[:k]]
        tokens=[int(seed.item())];parents=[-1];depth=[0];scores=[0.0];serial=0;heap=[]
        def expand(parent):
            nonlocal serial
            d=depth[parent]
            if d>=len(ids):return
            base=serial;serial+=k
            score=scores[parent]+values[d][0]
            heapq.heappush(heap,(-score,base+1,parent,0,d,base))
        expand(0)
        while heap and len(tokens)<config.nodes:
            negative,_,parent,rank,d,base=heapq.heappop(heap)
            index=len(tokens);tokens.append(ids[d][rank]);parents.append(parent)
            depth.append(d+1);scores.append(-negative)
            if rank+1<k:
                sibling=scores[parent]+values[d][rank+1]
                heapq.heappush(heap,(-sibling,base+rank+2,parent,rank+1,d,base))
            expand(index)
        children=[{} for _ in tokens];ancestor=[]
        for i,parent in enumerate(parents):
            if parent>=0:children[parent][tokens[i]]=i
            chain=[];node=i
            while node>=0:chain.append(node);node=parents[node]
            ancestor.append(list(reversed(chain)))
        return dict(tokens=tokens,parents=parents,depth=depth,scores=scores,children=children,ancestor=ancestor)
