"""Compile methods only where the standalone wrapper compiles the original."""
import argparse
import json
import time
from pathlib import Path
from evaluation.ensemble_codec_methods import load_rows
from evaluation.godot_csharp_generator_pilot import compile_candidate
from training.data import sha256_file


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('input','search','output'): p.add_argument('--'+name,required=True)
    p.add_argument('--framework',default='net8.0'); args=p.parse_args(); out=Path(args.output)
    if out.exists() or out.with_suffix('.report.json').exists(): raise SystemExit('Output exists')
    source,search=load_rows(args.input),load_rows(args.search)
    meta=json.loads(Path(args.search).with_suffix('.report.json').read_text())
    if source.keys()!=search.keys() or meta['input_sha256']!=sha256_file(args.input): raise SystemExit('Input mismatch')
    rows=[]; started=time.perf_counter(); calls=0
    for key,row in source.items():
        text,selected=row['target'],search[key]['selected']
        original=compile_candidate(text,args.framework); calls+=1
        if original['status'] not in ('passed','failed','empty'): raise RuntimeError(f'Compiler unavailable: {key}: {original}')
        selected_status=None
        if original['status']=='passed':
            if selected==text: selected_status='passed'
            else:
                selected_status=compile_candidate(selected,args.framework)['status']; calls+=1
                if selected_status not in ('passed','failed','empty'): raise RuntimeError(f'Compiler unavailable: {key}: {selected_status}')
        rows.append({'id':key,'original_status':original['status'],'selected_status':selected_status,
                     'exact_text':selected==text,'original_detail':original.get('detail')})
        print(f'Processed {len(rows)}/{len(source)}; original compiles={sum(r["original_status"]=="passed" for r in rows)}',flush=True)
    valid=sum(r['original_status']=='passed' for r in rows); passes=sum(r['selected_status']=='passed' for r in rows)
    report={'examples':len(rows),'standalone_original_compiles':valid,'selected_compiles_among_original_passes':passes,
            'originals_requiring_context_or_failing':len(rows)-valid,'compiler_calls':calls,'seconds':time.perf_counter()-started,
            'input_sha256':sha256_file(args.input),'search_sha256':sha256_file(args.search),
            'scope':'Only methods whose originals compile in the existing .NET/Godot-stub standalone wrapper are scored.',
            'limitations':'Not a project build, semantic check or generation test. Wrapper excludes methods needing class, dependency or project context; exact duplicates reuse original compile status.'}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f:
        for r in rows: f.write(json.dumps(r,ensure_ascii=False)+'\n')
    with out.with_suffix('.report.json').open('x',encoding='utf-8') as f: json.dump(report,f,indent=2); f.write('\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__': main()
