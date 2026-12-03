"""Check relaxed latent forward endpoints and straight-through gradients."""
import torch
from evaluation.codec_latent_search import relaxed_latent


def main():
    for alpha in (0.,.5,1.):
        z=torch.tensor([1.,3.],requires_grad=True); q=torch.tensor([5.,7.])
        output=relaxed_latent(z,q,alpha)
        assert torch.allclose(output,q*(1-alpha)+z.detach()*alpha)
        output.sum().backward(); assert torch.equal(z.grad,torch.ones_like(z))
    print('Relaxed latent endpoints and gradients passed.')


if __name__=='__main__': main()
