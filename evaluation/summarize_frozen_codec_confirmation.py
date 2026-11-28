"""Summarize fixed known-input search results by pinned source project."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from evaluation.ensemble_codec_methods import load_rows
from evaluation.compare_codec_error_regions import regions
from training.data import sha256_file


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('input','baseline','search','output'): p.add_argument('--'+n,required=True)
    args=p.parse_args(); out=Path(args.output)
    if out.exists(): raise SystemExit('Output exists')
    source,base,search=(load_rows(x) for x in (args.input,args.baseline,args.search))
    meta=json.loads(Path(args.search).with_suffix('.report.json').read_text())
    if source.keys()!=base.keys() or source.keys()!=search.keys() or meta['input_sha256']!=sha256_file(args.input):
        raise SystemExit('Input mismatch')
    groups=defaultdict(lambda: {'examples':0,'baseline_exact':0,'search_exact':0,'baseline_errors':0,'search_errors':0,
                                 'target_parser_errors':0,'baseline_parser_errors':0,'search_parser_errors':0})
    for key,row in source.items():
        if base[key]['target']!=row['target']: raise SystemExit('Target mismatch')
        r=search[key]; g=groups[row['source'].split('/')[0]]; g['examples']+=1
        g['baseline_exact']+=base[key]['reconstructed']==row['target']; g['search_exact']+=r['selected']==row['target']
        g['baseline_errors']+=base[key]['valid_token_count']-base[key]['correct_tokens']
        g['search_errors']+=r['selected_token_errors']
        for label,text in (('target',row['target']),('baseline',base[key]['reconstructed']),('search',r['selected'])):
            g[label+'_parser_errors']+=regions(text)[1]
    report={'projects':dict(groups),'input_sha256':sha256_file(args.input),'search_sha256':sha256_file(args.search),
            'scope':'Known-input codec reconstruction; original targets choose encoder codes and score outputs. Parser runs on wrapped method text.',
            'limitations':'Parser syntax checks are not compilation or behavior. Public sources are sampled and lexically screened; semantic/pretraining overlap may remain.'}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f: json.dump(report,f,indent=2); f.write('\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__': main()
