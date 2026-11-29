"""Predeclared development gate for encoder-only searched-latent candidates."""
import argparse
import json
from pathlib import Path
from training.data import sha256_file


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--control',required=True); p.add_argument('--candidate',action='append',required=True)
    p.add_argument('--validation',required=True); p.add_argument('--base-checkpoint',required=True); p.add_argument('--output',required=True)
    args=p.parse_args(); out=Path(args.output)
    if out.exists(): raise SystemExit('Output exists')
    def load(path):
        report=json.loads(Path(path).with_suffix('.report.json').read_text())
        if (report['validation_sha256']!=sha256_file(args.validation) or report['base_sha256']!=sha256_file(args.base_checkpoint)
            or report['output_sha256']!=sha256_file(path)):
            raise SystemExit(f'Candidate provenance differs: {path}')
        return report
    control=load(args.control); candidates=[(path,load(path)) for path in args.candidate]
    initial=control['initial']; ctrl=control['selected']; ref=max(initial['exact_text'],ctrl['exact_text'])
    correct=max(initial['correct_tokens'],ctrl['correct_tokens']); eligible=[]
    if ctrl['exact_text']>=initial['exact_text']+2 and ctrl['correct_tokens']>=initial['correct_tokens'] and control['selected_step']>0:
        eligible.append((args.control,control))
    for path,r in candidates:
        if r['initial']!=initial or r['selected']['valid_tokens']!=initial['valid_tokens']: raise SystemExit('Validation baseline mismatch')
        if r['selected_step']>0 and r['selected']['exact_text']>=ref+2 and r['selected']['correct_tokens']>=correct:
            eligible.append((path,r))
    winner=max(eligible,key=lambda item:(item[1]['selected']['exact_text'],item[1]['selected']['correct_tokens'],-item[1]['weight'])) if eligible else None
    result={'promoted':winner[0] if winner else None,'control':control,'candidates':{path:r for path,r in candidates},
            'rule':'Control needs >=2 more exact than frozen baseline and no token regression; aligned candidates need >=2 more exact than both baseline and control and no token regression against either.',
            'limitations':'One seed and 54 reused development methods; checkpoint and promotion both use this set. Promotion is a screen, not independent evidence.'}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f: json.dump(result,f,indent=2); f.write('\n')
    print(json.dumps({'promoted':result['promoted'],'rule':result['rule'],'limitations':result['limitations']},indent=2),flush=True)


if __name__=='__main__': main()
