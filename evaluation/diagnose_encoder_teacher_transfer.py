"""Measure searched-teacher index transfer on known training examples."""
import argparse
import json
from pathlib import Path

import torch

from evaluation.codec_latent_refiner_screen import load_codec
from evaluation.ensemble_codec_methods import load_rows
from evaluation.godot_csharp_codec_eval import visible_text
from training.data import encode_text, fixed_sequence, load_base_tokenizer, sha256_file


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'baseline', 'candidate', 'train', 'teacher', 'output'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    out = Path(a.output)
    if out.exists():
        raise SystemExit('Output already exists')
    source = load_rows(a.train)
    teacher = load_rows(a.teacher)
    meta = json.loads(Path(a.teacher).with_suffix('.report.json').read_text())
    if source.keys() != teacher.keys() or meta['input_sha256'] != sha256_file(a.train) or meta['codec_sha256'] != sha256_file(a.baseline):
        raise SystemExit('Teacher provenance differs')
    raw = torch.load(Path(a.teacher).with_suffix('.codes.pt'), map_location='cpu', weights_only=True)
    codes = {r['id']: r for r in raw}
    if len(codes) != len(raw) or codes.keys() != source.keys():
        raise SystemExit('Teacher code IDs differ')
    device = torch.device(a.device)
    cfg, base = load_codec(a.config, a.baseline, device)
    _, candidate = load_codec(a.config, a.candidate, device)
    tok = load_base_tokenizer(cfg.tokenizer)
    eos, pad, context = int(tok.eos_token_id), int(tok.pad_token_id), int(cfg.model.context_length)
    rows = []
    for key, row in source.items():
        ids = encode_text(tok, row['target'], True)
        if len(ids) > context or len(ids) != codes[key]['valid_length']:
            raise SystemExit(f'Invalid length for {key}')
        fixed, mask = fixed_sequence(ids, context, pad, eos)
        rows.append((key, row['target'], fixed, mask))
    groups = {k: {'examples': 0, 'base_exact': 0, 'candidate_exact': 0, 'teacher_exact': 0,
                  'base_errors': 0, 'candidate_errors': 0, 'teacher_errors': 0,
                  'indices': 0, 'base_matches_teacher': 0, 'candidate_matches_teacher': 0,
                  'teacher_changed_indices': 0, 'candidate_matches_changed_indices': 0}
              for k in ('all', 'teacher_improved', 'teacher_unchanged')}
    with torch.inference_mode():
        for start in range(0, len(rows), a.batch_size):
            batch = rows[start:start + a.batch_size]
            x = torch.tensor([r[2] for r in batch], device=device)
            mask = torch.tensor([r[3] for r in batch], device=device, dtype=torch.bool)
            ti = torch.stack([codes[r[0]]['indices'] for r in batch]).to(device).long()
            bi, ci = base.encode(x), candidate.encode(x)
            bp, cp, tp = base.decode(bi).argmax(-1), candidate.decode(ci).argmax(-1), base.decode(ti).argmax(-1)
            for i, (key, target, _, _) in enumerate(batch):
                errors = [int(((pred[i] != x[i]) & mask[i]).sum()) for pred in (bp, cp, tp)]
                if errors[2] > errors[0]:
                    raise SystemExit(f'Teacher has more errors: {key}')
                if visible_text(tok, tp[i].tolist(), eos, pad) != teacher[key]['selected']:
                    raise SystemExit(f'Teacher decode mismatch: {key}')
                changed = bi[i] != ti[i]
                for name in ('all', 'teacher_improved' if errors[2] < errors[0] else 'teacher_unchanged'):
                    g = groups[name]
                    g['examples'] += 1
                    for label, pred, count in zip(('base', 'candidate', 'teacher'), (bp, cp, tp), errors):
                        g[label + '_errors'] += count
                        g[label + '_exact'] += visible_text(tok, pred[i].tolist(), eos, pad) == target
                    g['indices'] += ti[i].numel()
                    g['base_matches_teacher'] += int((bi[i] == ti[i]).sum())
                    g['candidate_matches_teacher'] += int((ci[i] == ti[i]).sum())
                    g['teacher_changed_indices'] += int(changed.sum())
                    g['candidate_matches_changed_indices'] += int(((ci[i] == ti[i]) & changed).sum())
            if (start // a.batch_size) % 16 == 0:
                print(f'Processed {min(start + len(batch), len(rows))}/{len(rows)}', flush=True)
    result = {'groups': groups, 'training_sha256': sha256_file(a.train),
              'teacher_sha256': sha256_file(a.teacher), 'baseline_sha256': sha256_file(a.baseline),
              'candidate_sha256': sha256_file(a.candidate),
              'scope': 'Training examples and known-input teacher; offline diagnosis only.',
              'limitations': 'Code index agreement is descriptive; equivalent representations need not share indices. Not independent evaluation or generation.'}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
