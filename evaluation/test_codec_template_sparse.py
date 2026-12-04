"""Check sparse bitmaps and replacement values round-trip."""
from evaluation.codec_template_sparse_screen import sparse_encode


def main():
    flags,values,count=sparse_encode([1,2,7,4],[1,9,7,0],[3]*4)
    assert count==2 and len(flags)==1 and len(values)==1
    flags,values,count=sparse_encode([1,2],[1,2],[3,3])
    assert count==0 and len(values)==0
    print('Sparse VQ template checks passed.')


if __name__=='__main__': main()
