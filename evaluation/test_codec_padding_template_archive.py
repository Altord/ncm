"""Check level-prefix reconstruction from a stored padding template."""
from evaluation.codec_padding_template_archive import expand_widths, restore
from evaluation.codec_padding_template_screen import prefix_codes


def main():
    levels=[2,4]; prefix=[1,2]; template=[7]*6; codes=[1,2,3,4,5,6]
    expected,selected=prefix_codes(codes,template,levels,prefix)
    assert restore(selected,template,levels,prefix)==expected
    assert expand_widths(prefix,[3,5])==[3,5,5]
    print('VQ padding archive layout checks passed.')


if __name__=='__main__': main()
