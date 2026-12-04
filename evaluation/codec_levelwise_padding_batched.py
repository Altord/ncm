"""Batch independent per-record levelwise padding decisions across methods."""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from evaluation.codec_latent_refiner_screen import load_codec
from evaluation.codec_levelwise_padding_screen import per_level_prefix
from evaluation.codec_padding_template_screen import prefix_codes, prefix_lengths
from evaluation.ensemble_codec_methods import load_rows
from evaluation.godot_csharp_codec_eval import _varint, pack_codes, visible_text
from training.data import encode_text, load_base_tokenizer, sha256_file


def update_stack(stack, accepted):
    """Commit a matching group or split it in the original depth-first order."""
    group=stack.pop()
    if not accepted and len(group)>1:
        mid=len(group)//2; stack.append(group[mid:]); stack.append(group[:mid])
    return group


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('config','checkpoint','input','search','choices','output'): p.add_argument('--'+name,required=True)
    p.add_argument('--reference',help='Optional serial levelwise choices for a paired comparison')
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--limit',type=int,default=0)
    a=p.parse_args(); out=Path(a.output); report=out.with_suffix('.report.json')
    if out.exists() or report.exists(): raise SystemExit('Output exists')
    if a.batch_size<1 or a.limit<0: p.error('Invalid batch size or limit')
    source,search,choices=(load_rows(v) for v in (a.input,a.search,a.choices)); reference=load_rows(a.reference) if a.reference else None
    cmeta=json.loads(Path(a.choices).with_suffix('.report.json').read_text())
    rmeta=json.loads(Path(a.reference).with_suffix('.report.json').read_text()) if a.reference else None
    if (source.keys()!=search.keys() or source.keys()!=choices.keys()
        or cmeta['input_sha256']!=sha256_file(a.input) or cmeta['codec_sha256']!=sha256_file(a.checkpoint)
        or cmeta['search_sha256']!=sha256_file(a.search)
        or (reference is not None and (source.keys()!=reference.keys() or rmeta['input_sha256']!=sha256_file(a.input)
            or rmeta['codec_sha256']!=sha256_file(a.checkpoint) or rmeta['search_sha256']!=sha256_file(a.search)))):
        raise SystemExit('Input, codec or reference provenance differs')
    if not torch.cuda.is_available(): raise SystemExit('GPU unavailable')
    device=torch.device('cuda'); cfg,model=load_codec(a.config,a.checkpoint,device)
    tok=load_base_tokenizer(cfg.tokenizer); eos,pad=int(tok.eos_token_id),int(tok.pad_token_id); context=int(cfg.model.context_length)
    levels=[int(v) for v in model.vq.levels]; widths=[max(1,math.ceil(math.log2(int(e.num_embeddings)))) for e in model.vq.embeddings]
    template=model.encode(torch.full((1,context),pad,device=device,dtype=torch.long))[0].tolist()
    template_blob=pack_codes(template,[w for n,w in zip(levels,widths) for _ in range(n)])
    rows=[]; started=time.perf_counter(); batches=0; candidate_checks=0
    for key,row in source.items():
        saved=search[key]; ids=encode_text(tok,row['target'],True); offset=int(saved.get('offset',0))
        if offset<0 or offset+len(ids)>context: raise SystemExit('Invalid length or offset')
        margin=int(choices[key]['selected']['margin']); end=offset+len(ids)
        global_prefix=prefix_lengths(levels,context,end,margin); short_prefix=prefix_lengths(levels,context,end,0)
        pending=[i for i,(s,g) in enumerate(zip(short_prefix,global_prefix)) if s<g]
        rows.append({'id':key,'target':row['target'],'baseline':saved['selected'],'codes':saved['codes'],
                     'offset':offset,'token_length':len(ids),'margin':margin,'global_prefix':global_prefix,
                     'short_prefix':short_prefix,'flags':[False]*len(levels),'stack':[pending] if pending else []})
        if a.limit and len(rows)>=a.limit: break
    while True:
        active=[row for row in rows if row['stack']][:a.batch_size]
        if not active: break
        candidates=[]; proposed_flags=[]
        for row in active:
            flags=row['flags'].copy()
            for level in row['stack'][-1]: flags[level]=True
            prefix=per_level_prefix(row['global_prefix'],row['short_prefix'],flags)
            modified,_=prefix_codes(row['codes'],template,levels,prefix)
            candidates.append(modified); proposed_flags.append(flags)
        logits=model.decode(torch.tensor(candidates,device=device,dtype=torch.long)); batches+=1; candidate_checks+=len(active)
        for i,row in enumerate(active):
            text=visible_text(tok,logits[i].argmax(-1)[row['offset']:].tolist(),eos,pad)
            accepted=text==row['baseline']; update_stack(row['stack'],accepted)
            if accepted: row['flags']=proposed_flags[i]
        if batches%100==0: print(f'Batches={batches}; candidate checks={candidate_checks}',flush=True)
    output=[]
    for row in rows:
        prefix=per_level_prefix(row['global_prefix'],row['short_prefix'],row['flags'])
        modified,selected=prefix_codes(row['codes'],template,levels,prefix)
        text=visible_text(tok,model.decode(torch.tensor([modified],device=device,dtype=torch.long))[0].argmax(-1)[row['offset']:].tolist(),eos,pad)
        if text!=row['baseline']: raise SystemExit(f'Final text preservation failed: {row["id"]}')
        widths_selected=[w for n,w in zip(prefix,widths) for _ in range(n)]; body=pack_codes(selected,widths_selected)
        _,global_codes=prefix_codes(row['codes'],template,levels,row['global_prefix'])
        global_widths=[w for n,w in zip(row['global_prefix'],widths) for _ in range(n)]; global_body=pack_codes(global_codes,global_widths)
        common=len(_varint(row['token_length']))+len(_varint(row['offset']))+len(_varint(row['margin']))+32+1
        global_bytes=common+len(_varint(len(global_body)))+len(global_body)
        selected_bytes=common+(len(levels)+7)//8+len(_varint(len(body)))+len(body)
        flags=row['flags'] if any(row['flags']) and selected_bytes<global_bytes else [False]*len(levels)
        prefix=per_level_prefix(row['global_prefix'],row['short_prefix'],flags)
        output.append({'id':row['id'],'global_margin':row['margin'],'level_flags':[int(v) for v in flags],
                       'text_preserved':True,'selected_exact':text==row['target'],
                       'selected_indices':sum(prefix),'selected_record_bytes':selected_bytes if any(flags) else global_bytes,
                       'matches_serial_flags':([int(v) for v in flags]==reference[row['id']]['level_flags']) if reference else None})
    torch.cuda.synchronize(); header=4+32+32+len(_varint(len(template_blob)))+len(template_blob)+len(_varint(len(rows)))
    result={'examples':len(output),'text_preserved':sum(r['text_preserved'] for r in output),
            'selected_exact':sum(r['selected_exact'] for r in output),'matches_serial_flags':sum(r['matches_serial_flags'] for r in output) if reference else None,
            'selected_indices':sum(r['selected_indices'] for r in output),'selected_estimated_bytes':header+sum(r['selected_record_bytes'] for r in output),
            'batch_size':a.batch_size,'decoder_batches':batches,'candidate_checks':candidate_checks,'seconds':time.perf_counter()-started,
            'template_sha256':hashlib.sha256(template_blob).hexdigest(),'input_sha256':sha256_file(a.input),
            'codec_sha256':sha256_file(a.checkpoint),'search_sha256':sha256_file(a.search),'reference_sha256':sha256_file(a.reference) if a.reference else None,
            'scope':'Batches independent methods during known-input levelwise VQ padding selection; every final text is checked against the original full-stream output.',
            'limitations':'Reused data. Timing includes data preparation and final validation but excludes model loading, prior code search and archive writing. Estimated bytes include template, fields, bitmaps and text hashes; no archive written. No generator or behavioral test.'}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f:
        for row in output: f.write(json.dumps(row)+'\n')
    with report.open('x',encoding='utf-8') as f: json.dump(result,f,indent=2); f.write('\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__': main()
