"""Prepare bounded, byte-preserving UTF-8 chunks for codec experiments."""
import argparse
import hashlib
import json
from pathlib import Path
from omegaconf import OmegaConf
from evaluation.godot_csharp_codec_eval import visible_text
from training.data import encode_text,load_base_tokenizer,sha256_file


def split_text(text, context, encode, decode):
    """Split at Unicode boundaries; every piece must round-trip its tokenizer."""
    if context < 2: raise ValueError('Context too small')
    pieces=[]; pos=0
    while pos < len(text):
        # A conservative character window limits tokenization work for very large files.
        lo,hi=pos+1,min(len(text),pos+context*4); best=None
        while lo<=hi:
            middle=(lo+hi)//2; piece=text[pos:middle]; ids=encode(piece)
            if len(ids)<=context:
                best=(middle,piece,ids); lo=middle+1
            else: hi=middle-1
        if best is None: raise ValueError('A single Unicode character exceeds context')
        end,piece,ids=best
        if decode(ids)!=piece: raise ValueError(f'Tokenizer cannot preserve input text at character {pos}')
        pieces.append(piece); pos=end
    if not pieces:
        if decode(encode(''))!='': raise ValueError('Tokenizer cannot preserve empty input')
        pieces=['']
    if ''.join(pieces)!=text: raise AssertionError('Chunking changed input')
    return pieces


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('config','input','output'): p.add_argument('--'+n,required=True)
    args=p.parse_args(); source=Path(args.input); out=Path(args.output)
    if out.exists() or out.with_suffix('.manifest.json').exists(): raise SystemExit('Output exists')
    raw=source.read_bytes(); text=raw.decode('utf-8',errors='strict')
    cfg=OmegaConf.load(args.config); OmegaConf.resolve(cfg); tok=load_base_tokenizer(cfg.tokenizer)
    eos,pad=int(tok.eos_token_id),int(tok.pad_token_id); context=int(cfg.model.context_length)
    pieces=split_text(text,context,lambda s:encode_text(tok,s,True),lambda ids:visible_text(tok,ids,eos,pad))
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8',newline='\n') as f:
        for i,piece in enumerate(pieces): f.write(json.dumps({'id':f'chunk-{i:08d}','target':piece},ensure_ascii=False)+'\n')
    report={'chunks':len(pieces),'input_utf8_bytes':len(raw),'input_sha256':hashlib.sha256(raw).hexdigest(),
            'chunk_jsonl_sha256':sha256_file(out),'context':context,'config_sha256':sha256_file(args.config),
            'scope':'Tokenizer-preserving Unicode-boundary chunks; original file content remains in chunk JSONL.',
            'limitations':'No source structure or generator quality guarantee. Each chunk requires its own full VQ stream.'}
    with out.with_suffix('.manifest.json').open('x',encoding='utf-8') as f: json.dump(report,f,indent=2); f.write('\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__': main()
