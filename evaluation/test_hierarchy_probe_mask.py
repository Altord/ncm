"""Ensure a query cannot observe its own or same-rank true token."""
import torch
from evaluation.train_hierarchy_predictability_probe import Probe,attention_mask,ranks


def main():
    for mode in ('causal','hierarchy'):
        n,p=8,3; mask=attention_mask(n,p,mode); rank=ranks(n,mode); c=1+p; q=c+n
        for i in range(n):
            for j in range(n):
                assert bool(mask[q+i,c+j]) == (rank[j]>=rank[i])
                assert bool(mask[c+i,q+j])
        torch.manual_seed(3); model=Probe(64,width=16,layers=2,heads=2,target_length=n,prompt_length=p,mode=mode).eval()
        prompt=torch.tensor([[2,3,4]]); target=torch.tensor([[5,6,7,8,9,10,11,12]])
        valid=torch.ones_like(target,dtype=torch.bool); pv=torch.ones_like(prompt,dtype=torch.bool)
        i=2; changed=target.clone(); changed[0,i]=17
        with torch.no_grad(): a=model(prompt,pv,target,valid)[0,i]; b=model(prompt,pv,changed,valid)[0,i]
        assert torch.allclose(a,b,atol=1e-6),f'Target leakage: {mode}'
        with torch.no_grad(): subset=model(prompt,pv,target,valid,query_positions=torch.tensor([i]))[0,0]
        assert torch.allclose(a,subset,atol=1e-6),f'Query subset mismatch: {mode}'
        # Alter every same/later-rank true token simultaneously; no query may
        # learn those values through other context slots in later layers.
        for i in range(n):
            changed=target.clone()
            for j in range(n):
                if rank[j]>=rank[i]: changed[0,j]=(changed[0,j]+20)%64
            with torch.no_grad(): a=model(prompt,pv,target,valid)[0,i]; b=model(prompt,pv,changed,valid)[0,i]
            assert torch.allclose(a,b,atol=1e-6),f'Same/later rank leaked: {mode} position {i}'
    print('Hierarchy predictor attention leak checks passed.')


if __name__=='__main__': main()
