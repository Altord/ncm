"""Check hardest-token loss masks padding and preserves the control objective."""
import torch
from training.finetune_stochastic_codec_decoder import decoder_token_loss


def main():
    loss=torch.tensor([[1.,3.,100.],[5.,100.,100.]],requires_grad=True)
    mask=torch.tensor([[True,True,False],[True,False,False]])
    assert torch.isclose(decoder_token_loss(loss,mask,0,2),torch.tensor(3.))
    assert torch.isclose(decoder_token_loss(loss,mask,1,1),torch.tensor(4.))
    assert torch.isclose(decoder_token_loss(loss,mask,1,2),torch.tensor(3.5))
    decoder_token_loss(loss,mask,.5,2).backward()
    assert torch.equal(loss.grad[~mask],torch.zeros_like(loss.grad[~mask]))
    assert decoder_token_loss(loss,torch.zeros_like(mask),1,2)==0
    print('Hard-token decoder loss checks passed.')


if __name__=='__main__': main()
