"""Check level-prefix reconstruction from a stored padding template."""
from evaluation.codec_padding_template_archive import expand_widths, restore, pack_flags, unpack_flags
from evaluation.codec_padding_template_screen import prefix_codes
from evaluation.godot_csharp_codec_eval import exact_residual, apply_exact_residual


def main():
    levels=[2,4]; prefix=[1,2]; template=[7]*6; codes=[1,2,3,4,5,6]
    expected,selected=prefix_codes(codes,template,levels,prefix)
    assert restore(selected,template,levels,prefix)==expected
    assert expand_widths(prefix,[3,5])==[3,5,5]
    flags=[True,False,True,False,True,False,False,True,True]
    assert unpack_flags(pack_flags(flags),len(flags))==flags
    assert apply_exact_residual([1,9,3],exact_residual([1,2,3],[1,9,3]))==[1,2,3]
    try: unpack_flags(b'\x00\x80',9)
    except ValueError: pass
    else: raise AssertionError('Unused flag bits accepted')
    print('VQ padding archive layout checks passed.')


if __name__=='__main__': main()
