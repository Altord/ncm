"""Check that search weighting changes gradients but not padding or control loss."""
import torch
from evaluation.codec_latent_search import error_weighted_loss


def main():
    logits=torch.tensor([[[3.,0.],[3.,0.],[3.,0.]]])
    target=torch.tensor([[0,1,1]]); mask=torch.tensor([[True,True,False]])
    losses=torch.tensor([[2.,6.,100.]],requires_grad=True)
    control=error_weighted_loss(losses,logits,target,mask,1)
    weighted=error_weighted_loss(losses,logits,target,mask,3)
    assert torch.isclose(control,torch.tensor(4.)) and torch.isclose(weighted,torch.tensor(5.))
    weighted.backward(); assert torch.allclose(losses.grad,torch.tensor([[.25,.75,0.]]))
    print('Error-weighted latent search checks passed.')


if __name__=='__main__': main()
