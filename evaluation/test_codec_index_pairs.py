"""Check pairs preserve all other indices and reject conflicting positions."""
import torch
from evaluation.codec_index_search import pair_proposals


def main():
    base=torch.tensor([[1,2,3]])
    singles=[torch.tensor([[4,2,3]]),torch.tensor([[5,2,3]]),torch.tensor([[1,7,3]]),torch.tensor([[1,2,8]])]
    pairs=pair_proposals(base,singles,10)
    assert len(pairs)==5 and all(int((p!=base).sum())==2 for p in pairs)
    assert len(pair_proposals(base,singles,2))==2 and not pair_proposals(base,singles,0)
    try: pair_proposals(base,[torch.tensor([[4,7,3]])],1)
    except ValueError: pass
    else: raise AssertionError('Multi-index single proposal accepted')
    print('Discrete pair proposal checks passed.')


if __name__=='__main__': main()
