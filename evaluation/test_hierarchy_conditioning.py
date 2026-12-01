"""Check context ablation changes only valid target positions."""
import torch
from evaluation.diagnose_hierarchy_conditioning import reverse_valid


def main():
    x=torch.tensor([[1,2,3,0],[7,8,0,0]])
    mask=torch.tensor([[1,1,1,0],[1,1,0,0]],dtype=torch.bool)
    assert torch.equal(reverse_valid(x,mask),torch.tensor([[3,2,1,0],[8,7,0,0]]))
    assert torch.equal(x,torch.tensor([[1,2,3,0],[7,8,0,0]]))
    print('Conditioning ablation checks passed.')


if __name__=='__main__': main()
