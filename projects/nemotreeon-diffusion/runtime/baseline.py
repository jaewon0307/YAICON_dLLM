"""Training-free greedy self-speculation. Final verification is always full AR.

All variants share the same implementation, precision, output budget and cache
rules. Recycled tokens are proposals, never committed without AR verification.
"""
from contextlib import contextmanager
import copy
from dataclasses import dataclass
import math
import time
import statistics

import torch
from transformers.cache_utils import DynamicCache


@dataclass(frozen=True)
class Config:
    name: str
    width: int = 32
    recycle_prefix: int = 0
    recycle_conf: float = 0.9
    refine_fraction: float = 0.0
    refine_prefix: int = 0
    skip_stride: int = 0
    adaptive: bool = False
    branches: int = 1
    lookup: bool = False
    branch_score: str = 'risk'
    reach_exponent: float = 1.0
    feedback: bool = False
    choose_budget: bool = False
    choose_width: bool = False
    fast_budget: bool = False
    feedback_bins: int = 16


CONFIGS = {
    c.name: c for c in [
        Config('base_b8', width=8),
        Config('tail4_b64', width=64, branches=4, branch_score='tail'),
        Config('base_b16', width=16),
        Config('base_b32'),
        Config('base_b64', width=64),
        Config('base_b128', width=128),
        Config('recycle_p2', recycle_prefix=2),
        Config('recycle_p4', recycle_prefix=4),
        Config('recycle_p4_c0', recycle_prefix=4, recycle_conf=0),
        Config('refine_low25', refine_fraction=0.25),
        Config('refine_p4', refine_prefix=4),
        Config('skip_1in8', skip_stride=8),
        Config('skip_1in4', skip_stride=4),
        Config('subnet_half_refine', skip_stride=2, refine_fraction=0.5, refine_prefix=4),
        Config('adaptive_b8_64', adaptive=True),
        Config('branch2_b32', branches=2),
        Config('branch4_b32', branches=4),
        Config('branch2_b64', branches=2, width=64),
        Config('lookup_b32', lookup=True),
        Config('lookup_b64', lookup=True, width=64),
        Config('mass2_b64', branches=2, width=64, branch_score='mass'),
        Config('mass4_b64', branches=4, width=64, branch_score='mass'),
        Config('tail2_b64', branches=2, width=64, branch_score='tail'),
        Config('softmass2_b64', branches=2, width=64, branch_score='mass', reach_exponent=0.5),
        Config('calmass2_b64', branches=2, width=64, branch_score='mass', feedback=True),
        Config('caltail2_b64', branches=2, width=64, branch_score='tail', feedback=True),
        Config('gate2_b64', branches=2, width=64, branch_score='tail', choose_budget=True),
        Config('gate4_b64', branches=4, width=64, branch_score='tail', choose_budget=True),
        Config('calgate4_b64', branches=4, width=64, branch_score='tail', choose_budget=True, feedback=True),
        Config('budget4_b64', branches=4, width=64, branch_score='tail', choose_budget=True, choose_width=True),
        Config('calbudget4_b64', branches=4, width=64, branch_score='tail', choose_budget=True, choose_width=True, feedback=True),
        Config('fastbudget4_b64', branches=4, width=64, branch_score='tail', choose_budget=True, choose_width=True, feedback=True, fast_budget=True),
        Config('fastglobal4_b64', branches=4, width=64, branch_score='tail', choose_budget=True, choose_width=True, feedback=True, fast_budget=True, feedback_bins=1),
        Config('fastuncal4_b64', branches=4, width=64, branch_score='tail', choose_budget=True, choose_width=True, fast_budget=True),
    ]
}


class Decoder:
    def __init__(self, model, use_lora=False):
        self.model = model
        self.use_lora = use_lora
        self.layers = model.encoder.layers
        self.attentions = [layer.self_attn for layer in self.layers]
        self.adapters = [m for m in model.modules() if hasattr(m, '_disable_adapters')]
        self.mode = None
        self.cost_table = None

    def set_mode(self, diffusion):
        state = (diffusion, self.use_lora and diffusion)
        if state != self.mode:
            for attn in self.attentions:
                attn.diffusion_lm = diffusion
            for module in self.adapters:
                module._disable_adapters = not state[1]
            self.mode = state

    @contextmanager
    def subnet(self, stride):
        if stride:
            # Keep original layer_idx values: each reads its full-model prefix KV.
            # This is an approximate draft subnet, not a newly trained network.
            selected = [l for i, l in enumerate(self.layers)
                        if i in (0, len(self.layers)-1) or i % stride != stride-1]
            self.model.encoder.layers = torch.nn.ModuleList(selected)
        try:
            yield
        finally:
            self.model.encoder.layers = self.layers

    def predict(self, block, cache, confidence=False, skip_stride=0, top2=False):
        with self.subnet(skip_stride):
            out = self.model.encoder(input_ids=block, past_key_values=cache, use_cache=False)
        logits = self.model.diffusion_head(out.last_hidden_state)
        tokens = logits.argmax(-1)
        self.alternatives = None
        if top2:
            top = logits.topk(2, dim=-1).indices
            self.alternatives = torch.where(top[..., 0] == tokens, top[..., 1], top[..., 0])
        conf = None
        if confidence:
            # Float32 scores only select proposals; the token argmax is BF16.
            logz = torch.logsumexp(logits.float(), dim=-1)
            peak = logits.gather(-1, tokens.unsqueeze(-1)).squeeze(-1).float()
            conf = (peak-logz).exp()
            if top2:
                alt = logits.gather(-1,self.alternatives.unsqueeze(-1)).squeeze(-1).float()
                self.alternative_conf = (alt-logz).exp()
        return tokens, conf

    def branch_scores(self, conf, alternate, config, calibration):
        c,a=self.calibrated_probabilities(conf,alternate,config,calibration)
        reach = torch.cat([torch.ones_like(c[:1]), c[:-1].cumprod(0)]).pow(config.reach_exponent)
        if config.branch_score == 'risk':
            score = reach*(1-c)
        else:
            score = reach*a
        if config.branch_score == 'tail':
            cumulative=c.cumprod(0)
            suffix=cumulative.flip(0).cumsum(0).flip(0)-cumulative
            tails=1+suffix/cumulative.clamp_min(1e-30)
            score = score*tails
        expected = 1+c.cumprod(0).sum()
        return score,expected

    def calibrated_probabilities(self, conf, alternate, config, calibration):
        c = conf[0,1:].clamp(0.001,0.999)
        a = alternate[0,1:]
        if config.feedback:
            count,success,alt_count,alt_success = calibration
            bins = (c*config.feedback_bins).long().clamp(0,config.feedback_bins-1)
            corrected = (8*c+success[bins])/(8+count[bins])
            cond_alt = a/(1-c).clamp_min(1e-4)
            corrected_alt = (4*cond_alt+alt_success[bins])/(4+alt_count[bins])
            a = corrected_alt*(1-corrected)
            c = corrected.clamp(0.001,0.999)
        return c,a

    @staticmethod
    def fast_utilities(c,a,cost_matrix):
        # For boundary j and verification end v:
        # gain(j,v) = (a_j / c_j) * sum_{t=j}^{v-1} prod_{i<=t} c_i.
        # All 3 widths and 3 branch counts are evaluated in one GPU expression.
        cumulative=c.cumprod(0)
        length=torch.tensor([15,31,63],device=c.device)
        valid=torch.arange(c.numel(),device=c.device)[None,:]<length[:,None]
        weighted=cumulative[None,:]*valid
        suffix=weighted.flip(-1).cumsum(-1).flip(-1)
        scores=(a/c)[None,:]*suffix
        scores=scores.masked_fill(~valid,-torch.inf)
        top,positions=scores.topk(3,dim=-1)
        gain=torch.stack([torch.zeros_like(top[:,0]),top[:,0],top.sum(-1)],dim=-1)
        expected=1+weighted.sum(-1)
        utilities=(expected[:,None]+gain)/cost_matrix
        return utilities,positions

    def fast_budget(self,conf,alternate,config,calibration):
        c,a=self.calibrated_probabilities(conf,alternate,config,calibration)
        utility,positions=self.fast_utilities(c,a,self.cost_matrix)
        index=int(utility.argmax().item())
        row,col=divmod(index,3)
        width=(16,32,64)[row]
        branches=(1,2,4)[col]
        return width,branches,positions[row,:branches-1]+1

    @torch.no_grad()
    def profile_costs(self, prompt, width=64):
        """Hardware cost table, measured before benchmark samples, no fitting."""
        self.set_mode(False)
        out=self.model.encoder(input_ids=prompt,past_key_values=DynamicCache(),
                               use_cache=True,use_causal_mask=True)
        cache=out.past_key_values
        seed=self.model.diffusion_head(out.last_hidden_state[:,-1:]).argmax(-1)
        masked=torch.full((1,width),self.model.mask_token_id,device=prompt.device,dtype=torch.long)
        masked[:,:1]=seed
        table={}
        for v in [16,32,64]:
            for k in [1,2,4]:
                times=[]
                for repeat in range(5):
                    torch.cuda.synchronize();t0=time.perf_counter()
                    self.set_mode(True)
                    proposed,_=self.predict(masked,cache,True,top2=True)
                    proposed[:,:1]=seed
                    block=proposed[:,:v].expand(k,-1).contiguous()
                    self.set_mode(False)
                    output=self.model.encoder(input_ids=block,past_key_values=self.fork_cache(cache,k),
                                              use_cache=True,use_causal_mask=True)
                    self.model.diffusion_head(output.last_hidden_state).argmax(-1)
                    torch.cuda.synchronize()
                    if repeat:times.append(time.perf_counter()-t0)
                table[(v,k)]=statistics.median(times)
        self.cost_table=table
        self.cost_matrix=torch.tensor([[table[(v,k)] for k in [1,2,4]] for v in [16,32,64]],
                                      device=prompt.device,dtype=torch.float32)
        return {f'{v}_{k}':cost for (v,k),cost in table.items()}

    @staticmethod
    def lookup_tokens(history, width):
        # Longest recent n-gram match; only previously observed tokens are copied.
        for n in (5, 4, 3):
            if len(history) < n+4: continue
            query = history[-n:]
            for start in range(len(history)-n-4, max(-1, len(history)-2048), -1):
                if history[start:start+n] == query:
                    result = history[start+n:start+n+width-1]
                    if len(result) >= 4: return result
        return None

    @staticmethod
    def fork_cache(cache, batch):
        result = copy.copy(cache)
        result.layers = [copy.copy(layer) for layer in cache.layers]
        for layer in result.layers:
            layer.keys = layer.keys.expand(batch, -1, -1, -1)
            layer.values = layer.values.expand(batch, -1, -1, -1)
        return result

    @torch.no_grad()
    def generate(self, prompt, config, max_new_tokens=1024, eos_token_id=None):
        assert prompt.shape[0] == 1
        self.set_mode(False)
        out = self.model.encoder(input_ids=prompt, past_key_values=DynamicCache(),
                                 use_cache=True, use_causal_mask=True)
        cache = out.past_key_values
        seed = self.model.diffusion_head(out.last_hidden_state[:, -1:]).argmax(-1)
        generated = [seed]
        total = 1
        nfe = 1
        cycles = []
        suffix = suffix_conf = None
        ema = 8.0
        history = prompt[0].tolist() + seed[0].tolist() if config.lookup else None
        calibration=tuple(torch.zeros(16,device=prompt.device) for _ in range(4))
        if seed.item() == eos_token_id:
            return seed, dict(nfe=nfe, cycles=cycles)
        mask_id = self.model.mask_token_id
        while total < max_new_tokens:
            width = config.width
            if config.adaptive:
                width = max(8, min(64, 2 ** math.ceil(math.log2(max(8, 2.5*ema)))))
            retrieved = self.lookup_tokens(history, width) if config.lookup else None
            if retrieved is not None:
                width = len(retrieved) + 1
            cache_len = cache.get_seq_length()
            block = torch.full((1, width), mask_id, device=prompt.device, dtype=torch.long)
            conf = torch.ones((1, width), device=prompt.device, dtype=torch.float32)
            recycled = 0
            if config.recycle_prefix and suffix is not None:
                length = min(width, suffix.shape[1])
                keep = suffix_conf[:, :length] >= config.recycle_conf
                keep[:, :config.recycle_prefix] = False
                block[:, :length] = torch.where(keep, suffix[:, :length], mask_id)
                conf[:, :length] = suffix_conf[:, :length]
                recycled = int(keep.sum().item())
            block[:, :1] = seed
            self.set_mode(True)
            is_mask = block == mask_id
            if retrieved is not None:
                block[:, 1:] = torch.tensor([retrieved], device=prompt.device)
                draft_nfe = 0
            else:
                need_conf = bool(config.recycle_prefix or config.refine_fraction or config.branches > 1)
                proposal, scores = self.predict(block, cache, need_conf, config.skip_stride,
                                                top2=config.branches > 1)
                block[is_mask] = proposal[is_mask]
                if scores is not None:
                    conf[is_mask] = scores[is_mask]
                draft_nfe = 1
                nfe += 1
            if config.refine_fraction or config.refine_prefix:
                remask = torch.zeros_like(block, dtype=torch.bool)
                count = max(1, round((width-1)*config.refine_fraction)) if config.refine_fraction else 0
                if count:
                    idx = conf[:, 1:].topk(count, largest=False).indices + 1
                    remask.scatter_(1, idx, True)
                if config.refine_prefix:
                    remask[:, 1:1+config.refine_prefix] = True
                refine_input = block.masked_fill(remask, mask_id)
                proposal, _ = self.predict(refine_input, cache)
                block[remask] = proposal[remask]
                draft_nfe += 1
                nfe += 1
            draft_width=width
            branches = config.branches
            positions=None
            if config.fast_budget:
                width,branches,positions=self.fast_budget(conf,self.alternative_conf,config,calibration)
                block=block[:,:width]
                conf=conf[:,:width]
            elif branches > 1:
                widths=[16,32,64] if config.choose_width else [width]
                best=None
                for v in widths:
                    score,expected=self.branch_scores(conf[:,:v],self.alternative_conf[:,:v],config,calibration)
                    if config.choose_budget:
                        if self.cost_table is None:raise RuntimeError('profile_costs required before adaptive budgeting')
                        for k in [1,2,4]:
                            if k>config.branches:continue
                            gain=score.topk(k-1).values.sum() if k>1 else 0
                            utility=float(((expected+gain)/self.cost_table[(v,k)]).item())
                            if best is None or utility>best[0]:best=(utility,v,k,score)
                    else:
                        best=(0,v,branches,score)
                _,width,branches,score=best
                block=block[:,:width]
                conf=conf[:,:width]
                if branches>1:positions=score.topk(branches-1).indices+1
            self.set_mode(False)
            if branches > 1:
                block = block.expand(branches, -1).clone()
                block[torch.arange(1, branches, device=prompt.device), positions] = self.alternatives[0, positions]
                cache = self.fork_cache(cache, branches)
            out = self.model.encoder(input_ids=block, past_key_values=cache,
                                     use_cache=True, use_causal_mask=True)
            cache = out.past_key_values
            ar = self.model.diffusion_head(out.last_hidden_state).argmax(-1)
            nfe += 1
            # One CPU synchronization instead of one for every candidate token.
            all_matches = (ar[:, :-1] == block[:, 1:]).long().cumprod(-1).sum(-1)
            match_counts=all_matches.tolist()
            if config.feedback:
                # Use only reached prefix + first rejection of the base chain.
                # Rows after that point are counterfactual and never calibrate.
                m0=match_counts[0]
                count,success,alt_count,alt_success=calibration
                observed=min(m0+1,width-1)
                bins=(conf[0,1:1+observed]*config.feedback_bins).long().clamp(0,config.feedback_bins-1)
                count.scatter_add_(0,bins,torch.ones_like(bins,dtype=torch.float32))
                success.scatter_add_(0,bins,(torch.arange(observed,device=prompt.device)<m0).float())
                if m0<width-1:
                    idx=bins[-1:]
                    alt_count.scatter_add_(0,idx,torch.ones(1,device=prompt.device))
                    good=(ar[0,m0]==self.alternatives[0,m0+1]).float().reshape(1)
                    alt_success.scatter_add_(0,idx,good)
            if branches > 1:
                choice = max(range(branches),key=lambda j:match_counts[j])
                matches = match_counts[choice]
                ar = ar[choice:choice+1]
                block = block[choice:choice+1]
                for layer in cache.layers:
                    layer.keys = layer.keys[choice:choice+1]
                    layer.values = layer.values[choice:choice+1]
            else:
                matches = match_counts[0]
            accepted = matches + 1
            committed = ar[:, :min(accepted, max_new_tokens-total)]
            eos = (committed[0] == eos_token_id).nonzero(as_tuple=True)[0]
            stop = len(eos) > 0
            if stop:
                committed = committed[:, :int(eos[0].item())+1]
            generated.append(committed)
            actual = committed.shape[1]
            total += actual
            if history is not None:
                history.extend(committed[0].tolist())
            cycles.append(dict(width=width, accepted_draft=min(matches, actual),
                               matched_prefix_before_stop=matches, committed=actual,
                               draft_nfe=draft_nfe, recycled=recycled,
                               branches=branches, verified_positions=branches*width,
                               draft_width=draft_width,feedback=config.feedback,
                               lookup=retrieved is not None))
            if stop or total >= max_new_tokens:
                break
            cache.crop(cache_len + accepted)
            seed = ar[:, accepted-1:accepted]
            suffix = block[:, accepted:].clone()
            suffix_conf = conf[:, accepted:].clone()
            ema = 0.75*ema + 0.25*accepted
        self.set_mode(False)
        return torch.cat(generated, dim=1), dict(nfe=nfe, cycles=cycles)
