"""Check encoder-only searched-latent training routes gradients as intended."""
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from models.vqvae import VQVAE


def main():
    cfg=OmegaConf.create({'in_vocab_size':32,'context_length':16,'embed_dim':8,
        'vqvae_vocab_size':[16,16],'n_layers':2,'compression_factor':1,'dropout':0.0,
        'vector_quantizer_config':{'clss':'multiscale_residual_vector_quantizer','decay':.95,
            'epsilon':1e-5,'commitment_cost':.25,'levels':{'use_manual_levels':True,'manual_levels':[4,16]},
            'aux':{'fine_drop':{'prob':0.0}}}})
    torch.manual_seed(7); model=VQVAE(**cfg).eval().requires_grad_(False)
    model.encoder.requires_grad_(True); x=torch.randint(0,32,(2,16))
    before=[emb.weight.detach().clone() for emb in model.vq.embeddings]
    with torch.no_grad(): target=model.vq.idx_to_z_q(model.encode(x))
    z=model._encode_pre_quant(x); zq,_,_,_,_=model.vq(z)
    loss=F.cross_entropy(model.decoder(zq).float().transpose(1,2),x)+.1*F.mse_loss(z,target)
    loss.backward()
    grads=[p.grad for p in model.encoder.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert all(p.grad is None for p in model.decoder.parameters())
    assert all(p.grad is None for p in model.vq.parameters())
    assert all(torch.equal(old,emb.weight) for old,emb in zip(before,model.vq.embeddings))
    print('Frozen-codebook encoder gradient checks passed.')


if __name__=='__main__': main()
