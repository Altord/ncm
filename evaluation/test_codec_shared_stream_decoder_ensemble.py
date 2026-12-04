"""Check a shared stream requires identical non-decoder states."""
import torch
from evaluation.codec_shared_stream_decoder_ensemble import verify_shared_encoder


def main():
    a={'encoder.weight':torch.tensor([1]),'vq.weight':torch.tensor([2]),'decoder.weight':torch.tensor([3])}
    b={'encoder.weight':torch.tensor([1]),'vq.weight':torch.tensor([2]),'decoder.weight':torch.tensor([4])}
    verify_shared_encoder([a,b])
    b['vq.weight']=torch.tensor([9])
    try: verify_shared_encoder([a,b])
    except ValueError: pass
    else: raise AssertionError('Different VQ state accepted')
    print('Shared VQ encoder verification checks passed.')


if __name__=='__main__': main()
