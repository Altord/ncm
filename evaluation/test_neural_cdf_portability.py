"""Check CPU/GPU comparison detects matching and differing CDFs."""
import numpy as np
from evaluation.diagnose_neural_cdf_portability import compare_logits, rounded_table_comparison


def main():
    x=np.linspace(-4,4,128,dtype=np.float32)
    same=compare_logits(x,x.copy(),127)
    assert same['cdf_equal'] and same['top64_equal'] and same['truth_in_cpu_top1']
    y=x.copy(); y[0]=100
    different=compare_logits(x,y,127)
    assert not different['cdf_equal'] and not different['top1_equal']
    equal,bits=rounded_table_comparison(x,x.copy(),127,0.1)
    assert equal and bits > 0
    assert not rounded_table_comparison(x,y,127,0.1)[0]
    print('CDF comparison checks passed.')


if __name__=='__main__': main()
