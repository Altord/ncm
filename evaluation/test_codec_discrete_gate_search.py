"""Check gate search selects distinct VQ index positions."""
import torch
from evaluation.codec_discrete_gate_search import distinct_changes


def main():
    base=torch.tensor([[1,2,3]])
    candidates=[torch.tensor([[4,2,3]]),torch.tensor([[5,2,3]]),torch.tensor([[1,7,3]])]
    assert distinct_changes(base,candidates,8)==[(0,4),(1,7)]
    assert distinct_changes(base,candidates,1)==[(0,4)]
    try: distinct_changes(base,[torch.tensor([[4,7,3]])],2)
    except ValueError: pass
    else: raise AssertionError('Multi-index candidate accepted')
    print('Discrete gate candidate checks passed.')


if __name__=='__main__': main()
