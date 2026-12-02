"""Rank/escape encoding must preserve values and reject malformed streams."""
from evaluation.measure_vq_rank_archive import decode_ranks,encode_ranks


def main():
    top=[[4,5,6],[7,8,9],[10,11,12]]; truth=[5,32000,10]
    raw,hits,top1=encode_ranks(truth,top)
    assert hits==2 and top1==1 and decode_ranks(raw,top,32257)==truth
    for bad in (raw[:-1],raw+b'\x00'):
        try: decode_ranks(bad,top,32257)
        except ValueError: pass
        else: raise AssertionError('Malformed rank data accepted')
    print('VQ rank and escape checks passed.')


if __name__=='__main__': main()
