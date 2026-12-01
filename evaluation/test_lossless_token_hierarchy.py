"""Test hierarchy permutation and fixed-width token round trips."""
from evaluation.measure_lossless_token_hierarchy import hierarchy_order,pack_hierarchy,unpack_hierarchy


def main():
    for n in (0,1,2,3,63,64,127,128,255,256):
        order=hierarchy_order(n)
        assert sorted(order)==list(range(n))
        ids=[(i*277)%32768 for i in range(n)]
        assert unpack_hierarchy(pack_hierarchy(ids,15),n,15)==ids
    assert hierarchy_order(8)==[7,3,1,5,0,2,4,6]
    print('Lossless token hierarchy checks passed.')


if __name__=='__main__': main()
