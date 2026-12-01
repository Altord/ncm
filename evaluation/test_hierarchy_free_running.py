"""Check schedule partition and that generated context begins without target data."""
import torch
from evaluation.evaluate_hierarchy_free_running import generate,generation_schedule


class Toy:
    def __init__(self): self.calls=0
    def __call__(self,prompt,prompt_mask,target,target_mask,query_positions=None):
        if self.calls==0: assert torch.all(target==0)
        self.calls+=1
        logits=torch.zeros(target.shape[0],len(query_positions),8)
        logits[:,:,self.calls % 8]=1
        return logits


def main():
    for mode in ('causal','hierarchy'):
        groups=generation_schedule(8,mode)
        assert sorted(i for group in groups for i in group)==list(range(8))
        model=Toy(); valid=torch.ones(1,8,dtype=torch.bool)
        output,calls=generate(model,torch.zeros(1,2,dtype=torch.long),torch.ones(1,2,dtype=torch.bool),valid,0,mode)
        assert calls==len(groups) and output.shape==(1,8)
    print('Free-running schedule checks passed.')


if __name__=='__main__': main()
