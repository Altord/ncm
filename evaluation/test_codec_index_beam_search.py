"""Check beam ranking retains unique streams and permits a second path."""
from evaluation.codec_index_beam_search import best_beam


def main():
    rows=[{'key':b'a','errors':2,'ce':.1},{'key':b'b','errors':1,'ce':3.},
          {'key':b'b','errors':1,'ce':4.},{'key':b'c','errors':1,'ce':2.}]
    result=best_beam(rows,2)
    assert [v['key'] for v in result]==[b'c',b'b']
    assert len(best_beam(rows,8))==3
    print('Discrete index beam ranking checks passed.')


if __name__=='__main__': main()
