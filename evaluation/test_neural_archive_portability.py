"""Check independently framed checksummed zlib baseline."""
from evaluation.verify_neural_archive_portability import zlib_decode,zlib_roundtrip


def main():
    rows=[b'',b'hello', '🐍中文'.encode(),b'x'*1000]
    archive=zlib_roundtrip(rows); assert zlib_decode(archive)==rows
    try: zlib_decode(archive[:-1])
    except ValueError: pass
    else: raise AssertionError('Truncated archive accepted')
    print('Portability zlib framing checks passed.')


if __name__=='__main__': main()
