"""Check correction record framing and exact token restoration primitives."""
from evaluation.godot_csharp_codec_eval import _read_varint,apply_exact_residual,exact_residual,pack_codes,unpack_codes
from evaluation.measure_adaptive_vq_exact import make_record,select_guarded


def main():
    truth=[12,34,56,78]; predicted=[12,35,56,1]
    correction=exact_residual(truth,predicted)
    assert apply_exact_residual(predicted,correction)==truth
    packed=pack_codes([1,2,3],[3,3,3]); blob=make_record(1,0,4,packed,correction)
    mode,p=_read_varint(blob,0); level,p=_read_varint(blob,p); offset,p=_read_varint(blob,p); length,p=_read_varint(blob,p)
    size,p=_read_varint(blob,p); assert (mode,level,offset,length)==(0,1,0,4)
    assert unpack_codes(blob[p:p+size],[3,3,3])==[1,2,3]; p+=size
    n,p=_read_varint(blob,p); assert blob[p:p+n]==correction and p+n==len(blob)
    # Choice tuple positions 0/1/4 are size/level/token-errors.
    choices=[(10,1,None,None,9),(15,4,None,None,3),(20,64,None,None,3)]
    assert select_guarded(choices)[1]==4
    print('Adaptive VQ exact record checks passed.')


if __name__=='__main__': main()
