"""Actual normalized proposal distributions and residual rejection sampling."""
import torch


def distribution(logits, mode):
    logits=logits.flatten()
    if mode=='greedy':
        p=torch.zeros_like(logits,dtype=torch.float32);p[logits.argmax()]=1;return p
    # Renormalize retained logits, not already-rounded full-softmax values.
    # Otherwise identical retained logits with different discarded tails can
    # yield p<=q everywhere in FP32 despite representing the same distribution.
    v,i=logits.double().sort(descending=True)
    full=v.softmax(-1)
    retained=v.masked_fill(full.cumsum(0)-full>=.7,float('-inf'))
    return torch.zeros_like(v).scatter(0,i,retained.softmax(-1))


def residual(p,q):
    r=(p.double()-q.double()).clamp_min(0)
    mass=r.sum()
    assert mass>0, 'A zero-residual rejection is impossible in exact arithmetic'
    return r/mass


class Sampler:
    def __init__(self,mode,seed):
        self.mode=mode
        self.rng=torch.Generator(device='cuda').manual_seed(seed)
        self.tested=0;self.accepted=0;self.alpha_sum=0.;self.residual_draws=0

    def draw(self,p):
        return int(p.argmax()) if self.mode=='greedy' else int(torch.multinomial(p,1,generator=self.rng))

    def propose(self,logits):
        p=distribution(logits,self.mode)
        return self.draw(p),p

    def accept(self,p,q,t):
        assert float(q[t])>0
        self.tested+=1
        self.alpha_sum+=float(torch.minimum(p,q).sum())
        if self.mode=='greedy':ok=t==int(p.argmax())
        else:ok=float(torch.rand((),device='cuda',dtype=torch.float64,generator=self.rng))<min(1.,float(p[t].double()/q[t].double()))
        self.accepted+=int(ok)
        return ok

    def verify(self,p,q,t):
        if self.accept(p,q,t):return True,t
        self.residual_draws+=1
        return False,self.draw(residual(p,q))


def exact_law_test():
    heads=torch.tensor([0.,-.125],dtype=torch.float64)
    reference=None;max_mass_error=0.
    for tail in torch.linspace(-3.,-12.,100,dtype=torch.float64):
        logits=torch.cat((heads,tail.repeat(8)))
        p=distribution(logits,'sampling')
        assert int((p>0).sum())==2
        if reference is None:reference=p
        assert torch.equal(p,reference), 'Discarded tails changed retained proposal law'
        assert not bool((p<reference).any()), 'Spurious residual gate'
        max_mass_error=max(max_mass_error,abs(float(p.sum())-1))
    assert max_mass_error<1e-14
    cases=[([.2,.3,.5],[.6,.4,0]),([1.,0,0],[0,1.,0]),([.25,.25,.5],[.25,.25,.5])]
    errors=[];monte_carlo=[]
    rng=torch.Generator(device='cpu').manual_seed(8127)
    for a,b in cases:
        p,q=torch.tensor(a,dtype=torch.float64),torch.tensor(b,dtype=torch.float64)
        accepted=torch.minimum(p,q)
        reject=1-accepted.sum()
        remainder=(p-q).clamp_min(0)
        out=accepted+(reject*remainder/remainder.sum() if reject>0 else 0)
        errors.append(float((out-p).abs().max()))
        n=100000
        draft=torch.multinomial(q,n,replacement=True,generator=rng)
        ok=torch.rand(n,generator=rng,dtype=torch.float64)<(p[draft]/q[draft]).clamp_max(1)
        output=draft.clone()
        if (~ok).any():
            output[~ok]=torch.multinomial(remainder/remainder.sum(),int((~ok).sum()),replacement=True,generator=rng)
        freq=torch.bincount(output,minlength=3).double()/n
        tolerance=6*torch.sqrt(p*(1-p)/n)+6/n
        assert bool(((freq-p).abs()<=tolerance).all())
        monte_carlo.append({'n':n,'target':p.tolist(),'observed':freq.tolist(),'accepted':float(ok.double().mean())})
    assert max(errors)<1e-12
    return {'analytic_max_errors':errors,'monte_carlo':monte_carlo,'passed':True,
            'covers':['overlap','disjoint','identical'],
            'retained_logits_regression':{'cases':100,'identical_distributions':True,'max_mass_error':max_mass_error}}
