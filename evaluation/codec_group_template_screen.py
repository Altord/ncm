"""Screen text-preserving template replacement of retained VQ index groups."""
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
from evaluation.godot_csharp_codec_eval import _varint,pack_codes,unpack_codes,visible_text
from training.data import encode_text,load_base_tokenizer,sha256_file


def index_groups(levels,prefix,block):
    if len(levels)!=len(prefix) or block<1: raise ValueError('Invalid group layout')
    groups=[]; start=0
    for count,keep in zip(levels,prefix):
        if not 0<=keep<=count: raise ValueError('Invalid retained prefix')
        for offset in range(0,keep,block): groups.append(list(range(start+offset,start+min(keep,offset+block))))
        start+=count
    return groups


def restore_groups(groups,removed,template,values):
    if len(groups)!=len(removed): raise ValueError('Invalid group flags')
    result=[]; cursor=0
    for group,flag in zip(groups,removed):
        for index in group:
            if flag: result.append(template[index])
            else:
                if cursor>=len(values): raise ValueError('Truncated group values')
                result.append(values[cursor]); cursor+=1
    if cursor!=len(values): raise ValueError('Extra group values')
    return result


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('config','checkpoint','input','search','choices','archive','output'): p.add_argument('--'+n,required=True)
    p.add_argument('--block',type=int,default=32); p.add_argument('--batch-size',type=int,default=8)
    a=p.parse_args(); out=Path(a.output); report=out.with_suffix('.report.json')
    if out.exists() or report.exists(): raise SystemExit('Output exists')
    if a.block<1 or a.batch_size<1 or not torch.cuda.is_available(): raise SystemExit('Invalid settings or GPU unavailable')
    source,search,choices=(load_rows(v) for v in (a.input,a.search,a.choices)); meta=json.loads(Path(a.choices).with_suffix('.report.json').read_text())
    if (source.keys()!=search.keys() or source.keys()!=choices.keys() or meta['input_sha256']!=sha256_file(a.input)
        or meta['codec_sha256']!=sha256_file(a.checkpoint) or meta['search_sha256']!=sha256_file(a.search)):
        raise SystemExit('Provenance mismatch')
    actual_size=Path(a.archive).stat().st_size
    if actual_size!=meta['selected_estimated_bytes']: raise SystemExit('Archive and selected sizes differ')
    device=torch.device('cuda'); cfg,model=load_codec(a.config,a.checkpoint,device); tok=load_base_tokenizer(cfg.tokenizer)
    eos,pad=int(tok.eos_token_id),int(tok.pad_token_id); context=int(cfg.model.context_length)
    levels=[int(n) for n in model.vq.levels]; widths=[max(1,math.ceil(math.log2(int(e.num_embeddings)))) for e in model.vq.embeddings]
    template=model.encode(torch.full((1,context),pad,device=device,dtype=torch.long))[0].tolist()
    full_widths=[w for n,w in zip(levels,widths) for _ in range(n)]; template_blob=pack_codes(template,full_widths)
    if hashlib.sha256(template_blob).hexdigest()!=meta['template_sha256']: raise SystemExit('Template mismatch')
    rows=[]; start=time.perf_counter(); batches=checks=0
    for key,row in source.items():
        saved=search[key]; choice=choices[key]; ids=encode_text(tok,row['target'],True)
        offset=int(saved.get('offset',0)); end=offset+len(ids); margin=int(choice['global_margin']); flags=choice['level_flags']
        if offset<0 or end>context or len(flags)!=len(levels): raise SystemExit('Invalid record bounds')
        prefix=per_level_prefix(prefix_lengths(levels,context,end,margin),prefix_lengths(levels,context,end,0),flags)
        current,_=prefix_codes(saved['codes'],template,levels,prefix); groups=index_groups(levels,prefix,a.block)
        rows.append({'id':key,'baseline':saved['selected'],'target':row['target'],'offset':offset,'codes':current,
                     'global_margin':margin,'level_flags':flags,'prefix':prefix,'groups':groups,'cursor':0,'removed':[False]*len(groups)})
    while True:
        active=[r for r in rows if r['cursor']<len(r['groups'])][:a.batch_size]
        if not active: break
        candidates=[]
        for row in active:
            trial=row['codes'].copy()
            for i in row['groups'][row['cursor']]: trial[i]=template[i]
            candidates.append(trial)
        logits=model.decode(torch.tensor(candidates,device=device,dtype=torch.long)); batches+=1; checks+=len(active)
        for i,row in enumerate(active):
            text=visible_text(tok,logits[i].argmax(-1)[row['offset']:].tolist(),eos,pad)
            if text==row['baseline']: row['codes']=candidates[i]; row['removed'][row['cursor']]=True
            row['cursor']+=1
        if batches%250==0: print(f'Batches={batches}; candidates={checks}',flush=True)
    output=[]; total_delta=0
    for row in rows:
        final=visible_text(tok,model.decode(torch.tensor([row['codes']],device=device,dtype=torch.long))[0].argmax(-1)[row['offset']:].tolist(),eos,pad)
        if final!=row['baseline']: raise SystemExit(f'Final text mismatch: {row["id"]}')
        dense_values=[]; dense_widths=[]; sparse_values=[]; sparse_widths=[]
        for group,removed in zip(row['groups'],row['removed']):
            for index in group:
                value=row['codes'][index]; dense_values.append(value); dense_widths.append(full_widths[index])
                if not removed: sparse_values.append(value); sparse_widths.append(full_widths[index])
        dense=pack_codes(dense_values,dense_widths); sparse=pack_codes(sparse_values,sparse_widths)
        bitmap=pack_codes([int(v) for v in row['removed']],[1]*len(row['removed']))
        if unpack_codes(sparse,sparse_widths)!=sparse_values or unpack_codes(bitmap,[1]*len(row['removed']))!=[int(v) for v in row['removed']]:
            raise SystemExit('Group packing mismatch')
        if restore_groups(row['groups'],row['removed'],template,sparse_values)!=dense_values:
            raise SystemExit('Group index restoration mismatch')
        old_cost=len(_varint(len(dense)))+len(dense)
        sparse_cost=1+len(bitmap)+len(_varint(len(sparse)))+len(sparse)
        dense_cost=1+old_cost
        selected_sparse=bool(any(row['removed']) and sparse_cost<dense_cost)
        delta=min(sparse_cost,dense_cost)-old_cost; total_delta+=delta
        output.append({'id':row['id'],'text_preserved':True,'source_exact':final==row['target'],
                       'global_margin':row['global_margin'],'level_flags':row['level_flags'],
                       'group_flags':[int(v) for v in row['removed']] if selected_sparse else [0]*len(row['removed']),
                       'groups':len(row['groups']),'removed_groups':sum(row['removed']) if selected_sparse else 0,
                       'dense_indices':len(dense_values),'stored_indices':len(sparse_values) if selected_sparse else len(dense_values),
                       'sparse_selected':selected_sparse,'record_delta_bytes':delta})
    torch.cuda.synchronize(); candidate_size=actual_size+total_delta+len(_varint(a.block))
    result={'examples':len(output),'text_preserved':sum(r['text_preserved'] for r in output),'source_exact':sum(r['source_exact'] for r in output),
            'baseline_indices':sum(r['dense_indices'] for r in output),'selected_indices':sum(r['stored_indices'] for r in output),
            'sparse_selected':sum(r['sparse_selected'] for r in output),'baseline_archive_bytes':actual_size,
            'candidate_archive_bytes':candidate_size,'best_with_global_fallback_bytes':min(actual_size,candidate_size),
            'block':a.block,'batch_size':a.batch_size,'decoder_batches':batches,'candidate_checks':checks,
            'seconds':time.perf_counter()-start,'input_sha256':sha256_file(a.input),'codec_sha256':sha256_file(a.checkpoint),
            'template_sha256':hashlib.sha256(template_blob).hexdigest(),
            'search_sha256':sha256_file(a.search),'choices_sha256':sha256_file(a.choices),'archive_sha256':sha256_file(a.archive),
            'scope':'Greedy source-independent selection compares decoded text with the saved full-stream reconstruction, replacing entire retained groups by the stored VQ padding template.',
            'limitations':'Previously inspected data; greedy search, sampled block size. No full new archive written; sizes include existing archive, mode and group bitmaps but exclude model/tokenizer and outer record IDs. Retained payloads and bitmaps are packed and unpacked; no independent full decode or generation test.'}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f:
        for row in output: f.write(json.dumps(row)+'\n')
    with report.open('x',encoding='utf-8') as f: json.dump(result,f,indent=2); f.write('\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__': main()
