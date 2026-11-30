"""Check reproducible, record-specific latent restart noise."""
import torch
from evaluation.codec_latent_search import perturb_latent


def main():
    x=torch.zeros(2, 16)
    assert perturb_latent(x,0,42,'a') is x
    first=perturb_latent(x,.1,42,'a')
    assert torch.equal(first,perturb_latent(x,.1,42,'a'))
    assert not torch.equal(first,perturb_latent(x,.1,42,'b'))
    assert not torch.equal(first,perturb_latent(x,.1,43,'a'))
    print('Latent restart noise checks passed.')


if __name__=='__main__':
    main()
