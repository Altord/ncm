"""Verify per-level shortening rules."""
from evaluation.codec_levelwise_padding_screen import per_level_prefix


def main():
    assert per_level_prefix([2,4,8],[1,2,3],[False,True,True])==[2,2,3]
    try: per_level_prefix([2],[3],[True])
    except ValueError: pass
    else: raise AssertionError('Expanded prefix accepted')
    print('Levelwise padding checks passed.')


if __name__=='__main__': main()
