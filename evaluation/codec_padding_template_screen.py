"""Screen deterministic padding templates for 64-level VQ index streams."""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from evaluation.codec_index_search import score
from evaluation.codec_latent_refiner_screen import load_codec
from evaluation.ensemble_codec_methods import load_rows
from evaluation.godot_csharp_codec_eval import _varint, pack_codes, unpack_codes, visible_text
from training.data import encode_text, fixed_sequence, load_base_tokenizer, sha256_file


def prefix_lengths(levels, context, end, margin):
    if context<1 or not 0<=end<=context or margin<0: raise ValueError('Invalid padding bounds')
    kept=min(context,end+margin)
    return [min(int(n),math.ceil(int(n)*kept/context)) for n in levels]


def prefix_codes(codes, template, levels, prefix):
    if len(codes)!=sum(levels) or len(template)!=len(codes) or len(levels)!=len(prefix): raise ValueError('Invalid index layout')
    result=list(template); chosen=[]; pos=0
    for count,keep in zip(levels,prefix):
        if not 0<=keep<=count: raise ValueError('Invalid prefix')
        result[pos:pos+keep]=codes[pos:pos+keep]; chosen.extend(codes[pos:pos+keep]); pos+=count
    return result,chosen


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('config','checkpoint','input','search','output'): p.add_argument('--'+name,required=True)
    a=p.parse_args(); out=Path(a.output); report=out.with_suffix('.report.json')
    if out.exists() or report.exists(): raise SystemExit('Output exists')
    source,search=load_rows(a.input),load_rows(a.search); meta=json.loads(Path(a.search).with_suffix('.report.json').read_text())
    if source.keys()!=search.keys() or meta['input_sha256']!=sha256_file(a.input) or meta['codec_sha256']!=sha256_file(a.checkpoint):
        raise SystemExit('Search provenance mismatch')
    if not torch.cuda.is_available(): raise SystemExit('GPU unavailable')
    device=torch.device('cuda'); cfg,model=load_codec(a.config,a.checkpoint,device)
    tok=load_base_tokenizer(cfg.tokenizer); eos,pad=int(tok.eos_token_id),int(tok.pad_token_id); context=int(cfg.model.context_length)
    levels=[int(v) for v in model.vq.levels]; widths=[max(1,math.ceil(math.log2(int(e.num_embeddings)))) for e in model.vq.embeddings]
    if len(levels)!=len(widths): raise SystemExit('Invalid codebook layout')
    template=model.encode(torch.full((1,context),pad,device=device,dtype=torch.long))[0].tolist()
    if len(template)!=sum(levels): raise SystemExit('Unexpected template shape')
    template_widths=[w for count,w in zip(levels,widths) for _ in range(count)]
    template_blob=pack_codes(template,template_widths)
    if unpack_codes(template_blob,template_widths)!=template: raise SystemExit('Template packing mismatch')
    rows=[]; started=time.perf_counter(); margins=(0,16,64,context)
    for key,row in source.items():
        saved=search[key]; ids=encode_text(tok,row['target'],True); offset=int(saved.get('offset',0)); end=offset+len(ids)
        if offset<0 or end>context: raise SystemExit('Invalid offset or target length')
        packed,valid=fixed_sequence(ids,context,pad,eos); x=torch.tensor([packed],device=device); mask=torch.tensor([valid],device=device,dtype=torch.bool)
        if offset:
            n=int(mask.sum()); shifted=torch.full_like(x,pad); shifted[:,offset:offset+n]=x[:,:n]
            shifted_mask=torch.zeros_like(mask); shifted_mask[:,offset:offset+n]=True; x,mask=shifted,shifted_mask
        codes=saved['codes']; base=torch.tensor([codes],device=device,dtype=torch.long); logits=model.decode(base)
        base_text=visible_text(tok,logits[0].argmax(-1)[offset:].tolist(),eos,pad); errors,_=score(logits,x,mask); base_error=int(errors[0])
        if base_text!=saved['selected'] or base_error!=saved['selected_token_errors']: raise SystemExit(f'Baseline mismatch: {key}')
        candidates=[]
        for margin in margins:
            prefix=prefix_lengths(levels,context,end,margin); modified,selected=prefix_codes(codes,template,levels,prefix)
            bit_widths=[w for keep,w in zip(prefix,widths) for _ in range(keep)]
            body=pack_codes(selected,bit_widths)
            recovered=unpack_codes(body,bit_widths)
            if recovered!=selected: raise SystemExit('Packed prefix does not round trip')
            rebuilt=[]; cursor=0
            for count,keep in zip(levels,prefix):
                pos=len(rebuilt); rebuilt.extend(recovered[cursor:cursor+keep]); rebuilt.extend(template[pos+keep:pos+count]); cursor+=keep
            if rebuilt!=modified: raise SystemExit('Template restoration differs')
            pred=model.decode(torch.tensor([rebuilt],device=device,dtype=torch.long)); decoded=visible_text(tok,pred[0].argmax(-1)[offset:].tolist(),eos,pad)
            err,_=score(pred,x,mask); errors=int(err[0]); exact=decoded==row['target']
            record_bytes=len(_varint(len(ids)))+len(_varint(offset))+len(_varint(margin))+len(_varint(len(body)))+len(body)
            candidates.append({'margin':margin,'indices':len(selected),'record_bytes':record_bytes,'token_errors':errors,'exact':exact,'text_preserved':decoded==base_text})
        full=candidates[-1]
        if not full['text_preserved'] or full['token_errors']!=base_error: raise SystemExit('Full stream changed')
        # The full-stream decoded output, not the known target, chooses the shorter stream.
        eligible=[c for c in candidates if c['text_preserved']]
        selected=min(eligible,key=lambda c:(c['record_bytes'],c['margin']))
        rows.append({'id':key,'baseline_exact':base_text==row['target'],'baseline_token_errors':base_error,
                     'full':full,'selected':selected,'candidates':candidates})
        if len(rows)%16==0 or len(rows)==len(source): print(f'Processed {len(rows)}/{len(source)}',flush=True)
    result={'examples':len(rows),'levels':len(levels),'margins':list(margins),'baseline_exact':sum(r['baseline_exact'] for r in rows),
            'selected_exact':sum(r['selected']['exact'] for r in rows),'baseline_token_errors':sum(r['baseline_token_errors'] for r in rows),
            'selected_token_errors':sum(r['selected']['token_errors'] for r in rows),
            'full_indices':sum(r['full']['indices'] for r in rows),'selected_indices':sum(r['selected']['indices'] for r in rows),
            'full_record_bytes':sum(r['full']['record_bytes'] for r in rows),'selected_record_bytes':sum(r['selected']['record_bytes'] for r in rows),
            'shared_template_bytes':len(template_blob),'shared_template_sha256':hashlib.sha256(template_blob).hexdigest(),
            'selected_with_template_bytes':sum(r['selected']['record_bytes'] for r in rows)+len(template_blob),
            'margin_counts':{str(m):sum(r['selected']['margin']==m for r in rows) for m in margins},
            'seconds':time.perf_counter()-started,'input_sha256':sha256_file(a.input),'codec_sha256':sha256_file(a.checkpoint),
            'search_sha256':sha256_file(a.search),
            'scope':'Known-input diagnostic. All 64 levels remain; packed index prefixes use a model-encoded all-padding template. Selection compares decoded candidate text with full-stream output, not the target.',
            'limitations':'Reused development set. Template bytes are included in the selected-with-template figure; model, global framing and tokenizer are excluded. Actual packed prefixes and per-record lengths are measured, but no complete archive or end-to-end timing. Lossy nonexact outputs remain possible; no generator, compilation or behavior test.'}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f:
        for row in rows: f.write(json.dumps(row)+'\n')
    with report.open('x',encoding='utf-8') as f: json.dump(result,f,indent=2); f.write('\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__': main()
