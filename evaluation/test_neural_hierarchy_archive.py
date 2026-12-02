"""Check deterministic positive frequency normalization."""
import numpy as np
from evaluation.arithmetic32 import Decoder,Encoder
from evaluation.measure_neural_hierarchy_archive import TOTAL,cumulative_from_logits


def main():
    for logits in ([0,0,0],[1000,-1000,0],list(range(-100,100))):
        c=cumulative_from_logits(logits)
        assert c[0]==0 and c[-1]==TOTAL and (np.diff(c)>0).all()
        assert np.array_equal(c,cumulative_from_logits(logits))
    c=cumulative_from_logits(np.linspace(-20,20,32257)); expected=[0,32256,1,20000,32014]
    enc=Encoder()
    for token in expected: enc.encode(c,token)
    dec=Decoder(enc.finish()); assert [dec.decode(c) for _ in expected]==expected
    print('Hierarchy probability-table checks passed.')


if __name__=='__main__': main()
