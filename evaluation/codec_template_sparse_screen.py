"""Measure lossless sparse coding of retained VQ indices against a fixed template."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from evaluation.codec_latent_refiner_screen import load_codec
from evaluation.codec_levelwise_padding_screen import per_level_prefix
from evaluation.codec_padding_template_screen import prefix_codes, prefix_lengths
from evaluation.ensemble_codec_methods import load_rows
from evaluation.godot_csharp_codec_eval import _varint, pack_codes, unpack_codes
from training.data import encode_text, load_base_tokenizer, sha256_file


def sparse_encode(values,reference,widths):
    if len(values)!=len(reference) or len(values)!=len(widths): raise ValueError('Invalid sparse input')
    bitmap=[int(v!=r) for v,r in zip(values,reference)]
    differing=[v for v,flag in zip(values,bitmap) if flag]
    differing_widths=[w for w,flag in zip(widths,bitmap) if flag]
    flags_blob=pack_codes(bitmap,[1]*len(bitmap)); values_blob=pack_codes(differing,differing_widths)
    flags=unpack_codes(flags_blob,[1]*len(bitmap)); restored_values=unpack_codes(values_blob,differing_widths)
    it=iter(restored_values); restored=[next(it) if flag else ref for flag,ref in zip(flags,reference)]
    if restored!=values: raise ValueError('Sparse index round trip differs')
    return flags_blob,values_blob,sum(bitmap)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('config','checkpoint','input','search','choices','archive','output'): p.add_argument('--'+n,required=True)
    a=p.parse_args(); out=Path(a.output)
    if out.exists(): raise SystemExit('Output exists')
    source,search,choices=(load_rows(v) for v in (a.input,a.search,a.choices)); meta=json.loads(Path(a.choices).with_suffix('.report.json').read_text())
    if (source.keys()!=search.keys() or source.keys()!=choices.keys() or meta['input_sha256']!=sha256_file(a.input)
        or meta['codec_sha256']!=sha256_file(a.checkpoint) or meta['search_sha256']!=sha256_file(a.search)):
        raise SystemExit('Provenance mismatch')
    actual_size=Path(a.archive).stat().st_size
    if actual_size!=meta['selected_estimated_bytes']: raise SystemExit('Archive and choice sizes differ')
    if not torch.cuda.is_available(): raise SystemExit('GPU unavailable')
    device=torch.device('cuda'); cfg,model=load_codec(a.config,a.checkpoint,device); tok=load_base_tokenizer(cfg.tokenizer)
    pad=int(tok.pad_token_id); context=int(cfg.model.context_length)
    levels=[int(n) for n in model.vq.levels]; widths=[max(1,math.ceil(math.log2(int(e.num_embeddings)))) for e in model.vq.embeddings]
    template=model.encode(torch.full((1,context),pad,device=device,dtype=torch.long))[0].tolist()
    full_widths=[w for n,w in zip(levels,widths) for _ in range(n)]; template_blob=pack_codes(template,full_widths)
    if hashlib.sha256(template_blob).hexdigest()!=meta['template_sha256']: raise SystemExit('Template mismatch')
    rows=[]; total_delta=0
    for key,row in source.items():
        saved=search[key]; choice=choices[key]; ids=encode_text(tok,row['target'],True)
        offset=int(saved.get('offset',0)); end=offset+len(ids); margin=int(choice['global_margin']); flags=choice['level_flags']
        if not 0<=offset or end>context or len(flags)!=len(levels): raise SystemExit('Invalid record bounds')
        prefix=per_level_prefix(prefix_lengths(levels,context,end,margin),prefix_lengths(levels,context,end,0),flags)
        _,values=prefix_codes(saved['codes'],template,levels,prefix); _,reference=prefix_codes(template,template,levels,prefix)
        selected_widths=[w for n,w in zip(prefix,widths) for _ in range(n)]; dense=pack_codes(values,selected_widths)
        flags_blob,values_blob,different=sparse_encode(values,reference,selected_widths)
        sparse_size=len(flags_blob)+len(values_blob)
        # Each mode adds one varint; sparse bitmap length is determined from record layout.
        dense_cost=1+len(_varint(len(dense)))+len(dense)
        sparse_cost=1+len(_varint(sparse_size))+sparse_size
        chosen=min(dense_cost,sparse_cost); old_cost=len(_varint(len(dense)))+len(dense)
        total_delta+=chosen-old_cost
        rows.append({'id':key,'indices':len(values),'matches_template':len(values)-different,
                     'dense_payload_bytes':len(dense),'sparse_payload_bytes':sparse_size,
                     'sparse_selected':sparse_cost<dense_cost,'record_delta_bytes':chosen-old_cost})
    result={'examples':len(rows),'indices':sum(r['indices'] for r in rows),'matches_template':sum(r['matches_template'] for r in rows),
            'sparse_selected':sum(r['sparse_selected'] for r in rows),'baseline_archive_bytes':actual_size,
            'estimated_archive_bytes':actual_size+total_delta,'record_delta_bytes':total_delta,
            'template_sha256':hashlib.sha256(template_blob).hexdigest(),'input_sha256':sha256_file(a.input),
            'codec_sha256':sha256_file(a.checkpoint),'choices_sha256':sha256_file(a.choices),'archive_sha256':sha256_file(a.archive),
            'scope':'Exact index-level screen: each packed sparse bitmap and replacement list is independently unpacked and checked against the original retained VQ indices.',
            'limitations':'Reused data. Adds one mode byte per record and estimates modified archive size; no full sparse archive written. Shared model/tokenizer excluded. Does not change reconstruction, correct errors or demonstrate generation.'}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f: json.dump(result,f,indent=2); f.write('\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__': main()
