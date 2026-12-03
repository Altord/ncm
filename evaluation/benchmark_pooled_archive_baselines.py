"""Compare lossless, checksummed pooled source archives against saved neural results."""
import argparse
import bz2
import hashlib
import json
import lzma
import statistics
import time
import zlib
from pathlib import Path


def frame(rows):
    data = bytearray(b'PZ01' + len(rows).to_bytes(4, 'big'))
    for row in rows:
        raw = row['target'].encode('utf-8')
        data.extend(len(raw).to_bytes(4, 'big')); data.extend(raw)
        data.extend(hashlib.sha256(raw).digest())
    return bytes(data)


def unframe(blob):
    if blob[:4] != b'PZ01' or len(blob) < 8: raise ValueError('Invalid frame header')
    count = int.from_bytes(blob[4:8], 'big'); pos = 8; result = []
    for _ in range(count):
        if pos + 4 > len(blob): raise ValueError('Truncated length')
        length = int.from_bytes(blob[pos:pos+4], 'big'); pos += 4
        if pos + length + 32 > len(blob): raise ValueError('Truncated record')
        raw = blob[pos:pos+length]; pos += length
        digest = blob[pos:pos+32]; pos += 32
        if hashlib.sha256(raw).digest() != digest: raise ValueError('Checksum mismatch')
        result.append(raw.decode('utf-8'))
    if pos != len(blob): raise ValueError('Trailing bytes')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('input', 'neural-report', 'output'): p.add_argument('--'+name, required=True)
    p.add_argument('--repeats', type=int, default=5)
    a = p.parse_args(); output = Path(a.output)
    if output.exists(): raise SystemExit('Output exists; stopping to preserve it')
    if a.repeats < 1: p.error('repeats must be positive')
    data = Path(a.input).read_bytes()
    rows = [json.loads(x) for x in data.splitlines() if x.strip()]
    if not rows or len({r['id'] for r in rows}) != len(rows): raise ValueError('Empty or duplicate IDs')
    report = json.loads(Path(a.neural_report).read_text())
    if report['input_sha256'] != hashlib.sha256(data).hexdigest(): raise ValueError('Neural report input mismatch')
    raw_frame = frame(rows); expected = [r['target'] for r in rows]
    methods = {'zlib_6': (lambda x:zlib.compress(x, 6), zlib.decompress),
               'zlib_9': (lambda x:zlib.compress(x, 9), zlib.decompress),
               'bz2_9': (lambda x:bz2.compress(x, 9), bz2.decompress),
               'lzma_6': (lambda x:lzma.compress(x, preset=6), lzma.decompress)}
    results = {}
    for name, (compress, decompress) in methods.items():
        enc=[]; dec=[]
        for _ in range(a.repeats):
            start=time.perf_counter(); archive=compress(raw_frame); enc.append(time.perf_counter()-start)
            start=time.perf_counter(); decoded=unframe(decompress(archive)); dec.append(time.perf_counter()-start)
            if decoded != expected: raise ValueError(f'{name} restoration mismatch')
        results[name]={'archive_bytes':len(archive), 'restored_exact':len(decoded),
                       'median_compress_seconds':statistics.median(enc),
                       'median_decompress_and_verify_seconds':statistics.median(dec)}
    result={'examples':len(rows),'input_sha256':hashlib.sha256(data).hexdigest(),
            'source_utf8_bytes':sum(len(s.encode('utf-8')) for s in expected),
            'neural_archive_bytes':report['archive_bytes'],
            'neural_per_record_zlib_bytes':report['framed_checksummed_zlib_bytes'],
            'pooled_baselines':results,
            'scope':'Known-input lossless archive. Each pooled frame has record lengths and SHA-256 checksums, then is compressed as one stream.',
            'limitations':'Pooled streams cannot independently decode a single record. Neural model/tokenizer size is excluded; timing scopes differ. Reused data, not generation.'}
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x',encoding='utf-8') as f: json.dump(result,f,indent=2); f.write('\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
