"""Measure standard lossless compression applied to a serialized VQ archive."""
import argparse
import bz2
import hashlib
import json
import lzma
import time
import zlib
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--archive',required=True); p.add_argument('--output',required=True)
    a=p.parse_args(); out=Path(a.output)
    if out.exists(): raise SystemExit('Output exists')
    raw=Path(a.archive).read_bytes()
    if raw[:4]!=b'NTP1': raise ValueError('Not a padding-template VQ archive')
    methods={'zlib':(lambda x:zlib.compress(x,9),zlib.decompress),
             'bz2':(lambda x:bz2.compress(x,9),bz2.decompress),
             'lzma':(lambda x:lzma.compress(x,preset=6),lzma.decompress)}
    result={}
    for name,(compress,decompress) in methods.items():
        start=time.perf_counter(); packed=compress(raw); encode=time.perf_counter()-start
        start=time.perf_counter(); restored=decompress(packed); decode=time.perf_counter()-start
        if restored!=raw: raise ValueError(f'{name} compressed archive did not round trip')
        result[name]={'compressed_bytes':len(packed),'ratio_to_archive':len(packed)/len(raw),
                      'compress_seconds':encode,'decompress_seconds':decode}
    summary={'archive_bytes':len(raw),'archive_sha256':hashlib.sha256(raw).hexdigest(),'methods':result,
             'scope':'Whole-archive standard compression, verified byte-for-byte; includes stored template and output-text checksums.',
             'limitations':'Outer compressor is optional; full archive must be decompressed to access records. Shared model/tokenizer excluded. Does not improve reconstruction or generation.'}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f: json.dump(summary,f,indent=2); f.write('\n')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__': main()
