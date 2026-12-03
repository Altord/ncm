"""Check per-level prefix selection and preservation of the remaining template."""
from evaluation.codec_padding_template_screen import prefix_codes, prefix_lengths


def main():
    assert prefix_lengths([2,4],8,3,1)==[1,2]
    assert prefix_lengths([2,4],8,3,8)==[2,4]
    output,stored=prefix_codes([1,2,3,4,5,6],[7,7,7,7,7,7],[2,4],[1,2])
    assert output==[1,7,3,4,7,7] and stored==[1,3,4]
    print('Padding-template prefix checks passed.')


if __name__=='__main__': main()
