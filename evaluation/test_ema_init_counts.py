"""Check opt-in upstream EMA initialization and legacy checkpoint behavior."""
import torch
from omegaconf import OmegaConf
from models.quant import MultiscaleResidualVectorQuantizer


def make(fixed):
    torch.manual_seed(7)
    return MultiscaleResidualVectorQuantizer(
        vqvae_vocab_size=[32],embed_dim=8,
        levels=OmegaConf.create({'use_manual_levels':True,'manual_levels':[4]}),
        decay=.95,restart_threshold=0.0,ema_init_counts_one=fixed)


def main():
    old,new=make(False),make(True)
    assert torch.equal(old.embeddings[0].weight,new.embeddings[0].weight)
    assert torch.all(old.ema_cluster_size_0==0) and torch.all(new.ema_cluster_size_0==1)
    original=old.state_dict()
    new.load_state_dict(original,strict=True)
    assert torch.all(new.ema_cluster_size_0==0), 'Checkpoint buffers must override initialization'
    old,new=make(False),make(True)
    old.train(); new.train()
    z=torch.zeros(2,4,8)
    old(z); new(z)
    old_norm=old.embeddings[0].weight.norm(dim=-1).max().item()
    new_norm=new.embeddings[0].weight.norm(dim=-1).max().item()
    assert old_norm>1000*new_norm, (old_norm,new_norm)
    print('EMA initialization and checkpoint compatibility checks passed.')


if __name__=='__main__':
    main()
