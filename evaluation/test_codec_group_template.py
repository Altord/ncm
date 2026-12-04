"""Check groups cover retained indices without crossing levels."""
from evaluation.codec_group_template_screen import index_groups, restore_groups


def main():
    assert index_groups([3,5],[2,4],3)==[[0,1],[3,4,5],[6]]
    assert index_groups([2,4],[0,0],2)==[]
    assert restore_groups([[0,1],[3,4]],[True,False],[7,8,9,10,11],[1,2])==[7,8,1,2]
    try: index_groups([2],[3],2)
    except ValueError: pass
    else: raise AssertionError('Invalid prefix accepted')
    print('Template group layout checks passed.')


if __name__=='__main__': main()
