"""Run fresh-process archive decoding and benchmark a framed zlib baseline."""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
import zlib
from pathlib import Path
from evaluation.godot_csharp_codec_eval import _read_varint,_varint
from training.data import sha256_file


def zlib_roundtrip(rows):
    archive=bytearray(b'ZLB2'+_varint(len(rows)))
    for raw in rows:
        payload=zlib.compress(raw); archive.extend(_varint(len(payload))); archive.extend(payload); archive.extend(hashlib.sha256(raw).digest())
    return bytes(archive)


def zlib_decode(blob):
    if blob[:4]!=b'ZLB2': raise ValueError('Invalid zlib magic')
    count,pos=_read_varint(blob,4); rows=[]
    for _ in range(count):
        size,pos=_read_varint(blob,pos)
        if size>len(blob)-pos-32: raise ValueError('Truncated zlib record')
        raw=zlib.decompress(blob[pos:pos+size]); pos+=size
        digest=blob[pos:pos+32]; pos+=32
        if hashlib.sha256(raw).digest()!=digest: raise ValueError('Zlib checksum mismatch')
        rows.append(raw)
    if pos!=len(blob): raise ValueError('Trailing zlib bytes')
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('config','checkpoint','archive','input','original-report','output'): p.add_argument('--'+n,required=True)
    a=p.parse_args(); out=Path(a.output)
    if out.exists(): raise SystemExit('Output exists')
    source=[json.loads(line) for line in Path(a.input).read_text(encoding='utf-8').splitlines() if line.strip()]
    if not source or len({r['id'] for r in source})!=len(source): raise SystemExit('Source IDs invalid')
    raw=[r['target'].encode('utf-8') for r in source]; meta=json.loads(Path(a.original_report).read_text())
    if meta['input_sha256']!=sha256_file(a.input) or meta['checkpoint_sha256']!=sha256_file(a.checkpoint): raise SystemExit('Source or checkpoint provenance differs')
    out.parent.mkdir(parents=True,exist_ok=True); checks={}
    for device,limit in (('cuda',0),('cpu',1)):
        output=out.with_name(out.stem+'-'+device+'.jsonl'); log=out.with_name(out.stem+'-'+device+'.log')
        if any(p.exists() for p in (output,output.with_suffix('.report.json'),log)): raise SystemExit(f'Existing output: {output}')
        command=[sys.executable,'-m','evaluation.decode_neural_hierarchy_archive','--config',a.config,'--checkpoint',a.checkpoint,
                 '--archive',a.archive,'--output',str(output),'--device',device,'--limit',str(limit)]
        env=os.environ.copy(); env['OMP_NUM_THREADS']='4'; env['MKL_NUM_THREADS']='4'
        started=time.perf_counter()
        try:
            process=subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=240,env=env)
            code=process.returncode; text=process.stdout; timeout=False
        except subprocess.TimeoutExpired as error:
            code=None; text=(error.stdout or b'').decode(errors='replace') if isinstance(error.stdout,bytes) else (error.stdout or '')
            timeout=True
        log.write_text(text,encoding='utf-8')
        elapsed=time.perf_counter()-started
        if code==0:
            decoded=[json.loads(line) for line in output.read_text(encoding='utf-8').splitlines() if line.strip()]
            expected=len(source) if not limit else min(limit,len(source))
            matches=sum(row['text'].encode('utf-8')==raw[i] and row['index']==i for i,row in enumerate(decoded))
            if len(decoded)!=expected or matches!=expected: raise SystemExit(f'Offline source mismatch: {device}')
            details=json.loads(output.with_suffix('.report.json').read_text())
            checks[device]={'status':'passed','records':len(decoded),'matched_source':matches,'wall_seconds':elapsed,'decode_seconds':details['decode_seconds']}
        else:
            checks[device]={'status':'timeout' if timeout else 'failed','records':0,'wall_seconds':elapsed,
                            'error_tail':text[-1200:]}
            if device=='cuda': raise RuntimeError(f'Fresh GPU decode failed; see {log}')
    enc=[]; dec=[]; payload=None
    for _ in range(10):
        start=time.perf_counter(); payload=zlib_roundtrip(raw); enc.append(time.perf_counter()-start)
        start=time.perf_counter(); decoded=zlib_decode(payload); dec.append(time.perf_counter()-start)
        if decoded!=raw: raise AssertionError('Zlib round-trip mismatch')
    if len(payload)!=meta['framed_checksummed_zlib_bytes']: raise SystemExit('Zlib baseline size differs')
    report={'fresh_process_decoding':checks,'zlib':{'bytes':len(payload),'records':len(raw),'repeats':10,
             'median_encode_seconds':statistics.median(enc),'median_decode_seconds':statistics.median(dec)},
            'neural_archive_bytes':meta['archive_bytes'],'source_bytes':meta['source_utf8_bytes'],
            'archive_sha256':sha256_file(a.archive),'input_sha256':sha256_file(a.input),
            'scope':'Independent archive decode processes; GPU verifies all records and CPU tests only first record. Source text is available only to the supervising scorer.',
            'limitations':'A passing first CPU record does not establish cross-device portability for all records; failure identifies only this CPU/software environment. GPU model/tokenizer must match. Zlib timings use in-memory preloaded UTF-8 bytes; neural archived timing scope differs. No generation or semantics test.'}
    with out.open('x',encoding='utf-8') as f: json.dump(report,f,indent=2); f.write('\n')
    print(f'Portability verification complete: {out}',flush=True)


if __name__=='__main__': main()
