"""Greedily prune padding indices per level while preserving decoded text."""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from evaluation.codec_latent_refiner_screen import load_codec
from evaluation.codec_padding_template_screen import prefix_codes, prefix_lengths
from evaluation.ensemble_codec_methods import load_rows
from evaluation.godot_csharp_codec_eval import _varint, pack_codes, unpack_codes, visible_text
from training.data import encode_text, load_base_tokenizer, sha256_file


def per_level_prefix(global_prefix, short_prefix, flags):
    if len(global_prefix)!=len(short_prefix) or len(flags)!=len(global_prefix): raise ValueError('Invalid prefix layout')
    if any(s>g for s,g in zip(short_prefix,global_prefix)): raise ValueError('Short prefix exceeds global prefix')
    return [s if flag else g for g,s,flag in zip(global_prefix,short_prefix,flags)]


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('config','checkpoint','input','search','choices','output'): p.add_argument('--'+name,required=True)
    a=p.parse_args(); out=Path(a.output); report=out.with_suffix('.report.json')
    if out.exists() or report.exists(): raise SystemExit('Output exists')
    source,search,choices=(load_rows(v) for v in (a.input,a.search,a.choices))
    meta=json.loads(Path(a.choices).with_suffix('.report.json').read_text())
    if (source.keys()!=search.keys() or source.keys()!=choices.keys() or meta['input_sha256']!=sha256_file(a.input)
        or meta['codec_sha256']!=sha256_file(a.checkpoint) or meta['search_sha256']!=sha256_file(a.search)):
        raise SystemExit('Input, codec or choice provenance mismatch')
    if not torch.cuda.is_available(): raise SystemExit('GPU unavailable')
    device=torch.device('cuda'); cfg,model=load_codec(a.config,a.checkpoint,device)
    tok=load_base_tokenizer(cfg.tokenizer); eos,pad=int(tok.eos_token_id),int(tok.pad_token_id); context=int(cfg.model.context_length)
    levels=[int(v) for v in model.vq.levels]; widths=[max(1,math.ceil(math.log2(int(e.num_embeddings)))) for e in model.vq.embeddings]
    if len(levels)!=len(widths): raise SystemExit('Invalid VQ layout')
    template=model.encode(torch.full((1,context),pad,device=device,dtype=torch.long))[0].tolist()
    template_widths=[w for count,w in zip(levels,widths) for _ in range(count)]
    template_blob=pack_codes(template,template_widths); rows=[]; started=time.perf_counter(); decoder_calls=0
    for key,row in source.items():
        saved=search[key]; choice=choices[key]['selected']; ids=encode_text(tok,row['target'],True)
        offset=int(saved.get('offset',0)); margin=int(choice['margin']); end=offset+len(ids)
        if offset<0 or end>context: raise SystemExit('Invalid offset or length')
        codes=saved['codes']; original=model.decode(torch.tensor([codes],device=device,dtype=torch.long))
        baseline=visible_text(tok,original[0].argmax(-1)[offset:].tolist(),eos,pad)
        if baseline!=saved['selected']: raise SystemExit(f'Saved baseline mismatch: {key}')
        global_prefix=prefix_lengths(levels,context,end,margin); short_prefix=prefix_lengths(levels,context,end,0)
        flags=[False]*len(levels); pending=[i for i,(s,g) in enumerate(zip(short_prefix,global_prefix)) if s<g]
        def attempt(group):
            nonlocal decoder_calls,flags
            proposed=flags.copy()
            for level in group: proposed[level]=True
            prefix=per_level_prefix(global_prefix,short_prefix,proposed); modified,_=prefix_codes(codes,template,levels,prefix)
            logits=model.decode(torch.tensor([modified],device=device,dtype=torch.long)); decoder_calls+=1
            text=visible_text(tok,logits[0].argmax(-1)[offset:].tolist(),eos,pad)
            if text==baseline: flags=proposed; return
            if len(group)>1:
                mid=len(group)//2; attempt(group[:mid]); attempt(group[mid:])
        if pending: attempt(pending)
        prefix=per_level_prefix(global_prefix,short_prefix,flags); modified,selected=prefix_codes(codes,template,levels,prefix)
        bit_widths=[w for n,w in zip(prefix,widths) for _ in range(n)]; body=pack_codes(selected,bit_widths)
        if unpack_codes(body,bit_widths)!=selected: raise SystemExit('Packed prefixes differ')
        old_prefix=global_prefix; _,old_selected=prefix_codes(codes,template,levels,old_prefix)
        old_widths=[w for n,w in zip(old_prefix,widths) for _ in range(n)]; old_body=pack_codes(old_selected,old_widths)
        # One flag byte selects legacy or per-level layout; the latter adds a fixed bitmap.
        common=len(_varint(len(ids)))+len(_varint(offset))+len(_varint(margin))+32+1
        old_bytes=common+len(_varint(len(old_body)))+len(old_body)
        new_bytes=common+(len(levels)+7)//8+len(_varint(len(body)))+len(body)
        use_levelwise=bool(any(flags) and new_bytes<old_bytes)
        if not use_levelwise: flags=[False]*len(levels); prefix=old_prefix; modified,_=prefix_codes(codes,template,levels,prefix)
        final=visible_text(tok,model.decode(torch.tensor([modified],device=device,dtype=torch.long))[0].argmax(-1)[offset:].tolist(),eos,pad)
        if final!=baseline: raise SystemExit(f'Text preservation failed: {key}')
        rows.append({'id':key,'baseline_exact':baseline==row['target'],'selected_exact':final==row['target'],
                     'global_margin':margin,'level_flags':[int(x) for x in flags],
                     'global_indices':sum(old_prefix),'selected_indices':sum(prefix),
                     'global_record_bytes':old_bytes,'selected_record_bytes':new_bytes if use_levelwise else old_bytes,
                     'text_preserved':True})
        if len(rows)%16==0 or len(rows)==len(source): print(f'Processed {len(rows)}/{len(source)}; decoder calls={decoder_calls}',flush=True)
    template_size=len(template_blob); header_bytes=4+32+32+len(_varint(template_size))+template_size+len(_varint(len(rows)))
    result={'examples':len(rows),'levels':len(levels),'baseline_exact':sum(r['baseline_exact'] for r in rows),
            'selected_exact':sum(r['selected_exact'] for r in rows),'text_preserved':sum(r['text_preserved'] for r in rows),
            'levelwise_records':sum(any(r['level_flags']) for r in rows),'global_indices':sum(r['global_indices'] for r in rows),
            'selected_indices':sum(r['selected_indices'] for r in rows),
            'global_estimated_bytes':header_bytes+sum(r['global_record_bytes'] for r in rows),
            'selected_estimated_bytes':header_bytes+sum(r['selected_record_bytes'] for r in rows),
            'shared_template_bytes':template_size,'template_sha256':hashlib.sha256(template_blob).hexdigest(),
            'decoder_calls':decoder_calls,'seconds':time.perf_counter()-started,
            'input_sha256':sha256_file(a.input),'codec_sha256':sha256_file(a.checkpoint),'search_sha256':sha256_file(a.search),
            'scope':'Known-input VQ streams; per-level cuts are selected only when decoded text matches the saved full stream. Target used for length and offline scoring.',
            'limitations':'Reused datasets and greedy grouping; not globally optimal. Bytes count packed indices, stored template, record fields, bitmap, text hashes and estimated header, but no binary archive is written. Model/tokenizer/outer IDs excluded. Full output may differ from source; no generator or behavior test.'}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f:
        for row in rows: f.write(json.dumps(row)+'\n')
    with report.open('x',encoding='utf-8') as f: json.dump(result,f,indent=2); f.write('\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__': main()
