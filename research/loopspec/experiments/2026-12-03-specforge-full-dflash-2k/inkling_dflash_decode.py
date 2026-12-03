"""Full-depth standalone AR and standard block16 DFlash with explicit commits."""
import time

import torch
import torch.nn.functional as F

from standard_dflash_standalone import full_target_with_taps, install_block16_attention


class Decoder:
    def __init__(self, eng, weights, prefills, batch, draft=None, capacity=2240):
        install_block16_attention(eng)
        self.eng, self.w, self.draft, self.b = eng, weights, draft, batch
        self.dev, self.capacity = weights.device, capacity
        b, q = batch, 16 if draft is not None else 1
        self.q = q
        self.cache = eng.Inkling2CacheState(b, capacity, self.dev)
        self.work = eng.DecodeWorkBuffer(b, q, q, eng.pick_splits(b, capacity), self.dev,
                                        vocab_unpadded=weights.lm_head_w.shape[0])
        self.tokens = torch.zeros((b,q),device=self.dev,dtype=torch.long)
        self.lens = torch.zeros(b,device=self.dev,dtype=torch.int32)
        self.offsets = torch.arange(q,device=self.dev,dtype=torch.int32)
        self.positions = torch.zeros((b,q),device=self.dev,dtype=torch.int32)
        self.tail_mask = ((1 << (self.offsets+1))-1)[None].expand(b,-1).contiguous()
        self.commit = torch.ones(b,device=self.dev,dtype=torch.int32)
        if draft is not None:
            self.taps = torch.empty((b,q,5,2304),device=self.dev,dtype=torch.bfloat16)
            self.ver_k = torch.empty((48,b,8,q,128),device=self.dev,dtype=torch.bfloat16)
            self.ver_v = torch.empty_like(self.ver_k)
            self.raw = [torch.empty((48,b,q,c),device=self.dev,dtype=torch.bfloat16)
                        for c in (1024,1024,2304,2304)]
            self.context = [(torch.zeros((b,8,capacity,128),device=self.dev,dtype=torch.bfloat16),
                             torch.zeros((b,8,capacity,128),device=self.dev,dtype=torch.bfloat16)) for _ in range(5)]
        self.reset(prefills)
        self.graphs = {}
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for name, function in [('draft',self.draft_step),('target',self.target_step),('commit',self.commit_step)]:
                if draft is None and name != 'target':
                    continue
                function()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    function()
                self.graphs[name] = graph
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self.reset(prefills)

    @torch.inference_mode()
    def reset(self, prefills):
        self.prefills = prefills
        self.cache.copy_from_prefill(prefills)
        lengths = [int(prefills[i%len(prefills)]['length']) for i in range(self.b)]
        assert max(lengths)+144 < self.capacity
        self.initial_tokens = [int(prefills[i%len(prefills)]['next_tok']) for i in range(self.b)]
        self.initial_lengths = lengths
        self.lens.copy_(torch.tensor(lengths,device=self.dev,dtype=torch.int32))
        self.positions.copy_(self.lens[:,None]+self.offsets)
        self.tokens.zero_()
        self.tokens[:,0].copy_(torch.tensor(self.initial_tokens,device=self.dev))
        if self.draft is not None:
            self.tokens[:,1:].fill_(self.draft.mask_token_id)
            for b in range(self.b):
                pf = prefills[b%len(prefills)]
                features = pf['taps_5'].transpose(0,1).reshape(1,pf['length'],5*2304).to(self.dev)
                pos = torch.arange(pf['length'],device=self.dev)[None]
                values = self.draft.project_context(features,pos)
                for (k,v),(new_k,new_v) in zip(self.context,values):
                    k[b].zero_();v[b].zero_()
                    k[b,:,:pf['length']].copy_(new_k[0]);v[b,:,:pf['length']].copy_(new_v[0])
        self.commit.fill_(1)

    def draft_step(self):
        self.tokens[:,1:].fill_(self.draft.mask_token_id)
        hidden = self.draft(F.embedding(self.tokens,self.w.embed_w),self.positions,self.context,self.lens)
        logits = F.linear(hidden[:,1:],self.w.lm_head_w).float()
        logits = 30.0*torch.tanh(logits/30.0)
        self.tokens[:,1:].copy_(logits.argmax(-1))

    def target_step(self):
        if self.draft is None:
            self.eng.forward_full_48_step(self.w,self.cache,self.work,self.tokens,self.positions,
                self.lens,self.tail_mask,update_conv=True,store_pfx_kv=True)
        else:
            full_target_with_taps(self.eng,self.w,self.cache,self.work,self.tokens,self.positions,
                self.lens,self.tail_mask,self.taps,update_conv=False,store_pfx_kv=False,
                store_tail_kv=True,save_raw=True,ver_k=self.ver_k,ver_v=self.ver_v,
                ver_raw_k=self.raw[0],ver_raw_v=self.raw[1],ver_raw_a=self.raw[2],ver_raw_m=self.raw[3])
        # Preserve the original model's FP32 output softcap, including its ties.
        self.work.argmax.copy_((30.0*torch.tanh(self.work.logits.float()/30.0)).argmax(-1))

    def commit_step(self):
        e,c = self.eng,self.cache
        e._commit_kv_kernel[(48,self.b,8)](self.ver_k,self.ver_v,c.k_cache,c.v_cache,
            self.lens,self.commit,*self.ver_k.stride()[:4],*c.k_cache.stride()[:4],128)
        states = (c.conv_k,c.conv_v,c.conv_attn,c.conv_mlp)
        for state,raw in zip(states,self.raw):
            channels = raw.shape[-1]
            e._commit_conv_states_kernel[(48,self.b,(channels+255)//256)](
                state,raw,self.commit,*state.stride()[:3],*raw.stride()[:3],channels,256,num_warps=4)
        projected = self.draft.project_context(self.taps.flatten(2),self.positions)
        indices = self.positions[:,None,:,None].long().expand(-1,8,-1,128)
        keep = (self.offsets[None,:] < self.commit[:,None])[:,None,:,None]
        for (k,v),(new_k,new_v) in zip(self.context,projected):
            k.scatter_(2,indices,torch.where(keep,new_k,k.gather(2,indices)))
            v.scatter_(2,indices,torch.where(keep,new_v,v.gather(2,indices)))

    @torch.inference_mode()
    def generate(self, gen_len=128):
        assert 2 <= gen_len <= 128
        outputs = [[t] for t in self.initial_tokens]
        lengths = list(self.initial_lengths)
        cycles = [0]*self.b
        accepted = [0]*self.b
        details = []
        torch.cuda.synchronize()
        begin = time.perf_counter()
        events = [[{'time':begin,'tokens':1}] for _ in outputs]
        while any(len(row)<gen_len for row in outputs):
            if self.draft is not None:
                self.graphs['draft'].replay()
            self.graphs['target'].replay()
            posterior = self.work.argmax.tolist()
            proposals = self.tokens.tolist() if self.draft is not None else None
            commits = [0]*self.b
            for b in range(self.b):
                if len(outputs[b]) >= gen_len:
                    continue
                count = 0
                if proposals is not None:
                    for j in range(15):
                        if proposals[b][j+1] != posterior[b][j]:
                            break
                        count += 1
                take = min(count+1,gen_len-len(outputs[b]))
                commits[b] = take
                outputs[b].extend(posterior[b][:take])
                cycles[b] += 1
                accepted[b] += count
            if self.draft is not None:
                self.commit.copy_(torch.tensor(commits,device=self.dev,dtype=torch.int32))
                self.graphs['commit'].replay()
            for b,n in enumerate(commits):
                lengths[b] += n
            self.lens.copy_(torch.tensor(lengths,device=self.dev,dtype=torch.int32))
            self.positions.copy_(self.lens[:,None]+self.offsets)
            self.tokens[:,0].copy_(torch.tensor([o[-1] for o in outputs],device=self.dev))
            torch.cuda.synchronize()
            now = time.perf_counter()
            for b,n in enumerate(commits):
                if n:
                    events[b].append({'time':now,'tokens':len(outputs[b])})
            details.append({'time':now,'commit_lengths':commits,'output_lengths':[len(o) for o in outputs]})
        end = max(row[-1]['time'] for row in events)
        first_end = min(row[-1]['time'] for row in events)
        live_tokens = sum(max(x['tokens'] for x in row if x['time']<=first_end)-1 for row in events)
        decoded = self.b*(gen_len-1)
        verify = sum(cycles)
        return {'output_ids':outputs,'events':events,'cycles':details,'verify_cycles':verify,
            'accepted_draft_tokens':sum(accepted) if self.draft is not None else None,
            'nominal_proposal_slots':15*verify if self.draft is not None else None,
            'accept_length':decoded/verify,'gamma':decoded/verify,
            'accept_rate_pct':100*sum(accepted)/(15*verify) if self.draft is not None else None,
            'whole_decode_tokens':decoded,'whole_decode_seconds':end-begin,
            'whole_decode_tok_s':decoded/(end-begin),'live_B_tokens':live_tokens,
            'live_B_seconds':first_end-begin,'live_B_tok_s':live_tokens/(first_end-begin),
            'counter_semantics':'15 slots per active cycle; accepted prefix before final output truncation; bonus excluded',
            'timing_semantics':'synchronous standalone cohort; decode starts with all prefill next tokens available'}
