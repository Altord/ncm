"""Diagnose optimized known-input codec errors, including offline true-token ranks."""
import argparse
from collections import Counter
import difflib
import json
from pathlib import Path
import torch
from evaluation.codec_latent_refiner_screen import load_codec
from evaluation.compare_codec_error_regions import regions
from evaluation.ensemble_codec_methods import load_rows
from evaluation.godot_csharp_codec_eval import visible_text
from training.data import encode_text,fixed_sequence,load_base_tokenizer,sha256_file


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('config','checkpoint','input','search','output'): p.add_argument('--'+n,required=True)
    p.add_argument('--device',default='cuda'); args=p.parse_args(); out=Path(args.output)
    if out.exists(): raise SystemExit('Output exists')
    source,search=load_rows(args.input),load_rows(args.search)
    report=json.loads(Path(args.search).with_suffix('.report.json').read_text())
    if source.keys()!=search.keys() or report['input_sha256']!=sha256_file(args.input) or report['codec_sha256']!=sha256_file(args.checkpoint):
        raise SystemExit('Input or codec differs')
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise SystemExit('GPU unavailable')
    cfg,model=load_codec(args.config,args.checkpoint,device); tok=load_base_tokenizer(cfg.tokenizer)
    pad,eos=int(tok.pad_token_id),int(tok.eos_token_id); context=int(cfg.model.context_length)
    rows=[]; changed=Counter(); methods=Counter(); ranks=[]
    with torch.inference_mode():
        for key,item in source.items():
            target=item['target']; saved=search[key]
            if target==saved['selected']: continue
            ids=encode_text(tok,target,True)
            if len(ids)>context: raise SystemExit('Input exceeds context')
            _,mask=fixed_sequence(ids,context,pad,eos); offset=int(saved.get('offset',0))
            if offset+len(ids)>context: raise SystemExit('Offset exceeds context')
            logits=model.decode(torch.tensor([saved['codes']],device=device,dtype=torch.long))[0,offset:].float()
            predicted=logits.argmax(-1)
            if visible_text(tok,predicted.tolist(),eos,pad)!=saved['selected']: raise SystemExit(f'Decode mismatch: {key}')
            errors=[]
            for pos in range(sum(mask)):
                true=int(ids[pos]); got=int(predicted[pos])
                if true!=got:
                    rank=int((logits[pos]>logits[pos,true]).sum())+1
                    ranks.append(rank); errors.append({'position':pos,'rank':rank,'target_piece':tok.decode([true],skip_special_tokens=False),
                                                       'predicted_piece':tok.decode([got],skip_special_tokens=False)})
            labels,parse_error=regions(target); touched=set(); inserted=0
            for op,start,end,_,_ in difflib.SequenceMatcher(None,target,saved['selected'],autojunk=False).get_opcodes():
                if op=='insert': touched.add('insertions'); inserted+=1
                elif op!='equal':
                    for label in labels[start:end]: changed[label]+=1; touched.add(label)
            methods.update(touched)
            rows.append({'id':key,'source':item.get('source'),'target_parse_error':parse_error,'regions':sorted(touched),
                         'insertion_spans':inserted,'token_errors':errors})
            print(f'Processed {len(rows)} optimized failures',flush=True)
    result={'examples':len(source),'failures':len(rows),'token_errors':len(ranks),'methods_by_region':dict(methods),
            'changed_target_characters_by_region':dict(changed),'ranks_at_most':{str(k):sum(r<=k for r in ranks) for k in (2,5,10,100,1000)},
            'input_sha256':sha256_file(args.input),'search_sha256':sha256_file(args.search),'checkpoint_sha256':sha256_file(args.checkpoint),
            'rows':rows,'scope':'Offline diagnostic uses the original target and previously selected optimized codes.',
            'limitations':'True token ranks and target AST are unavailable for selecting a repair at inference; diff alignment is heuristic and regions overlap. No generator or semantic correctness test.'}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f: json.dump(result,f,indent=2,ensure_ascii=False); f.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2),flush=True)


if __name__=='__main__': main()
