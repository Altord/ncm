"""Select one known-input VQ stream from several frozen codec checkpoints."""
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
from evaluation.godot_csharp_codec_eval import _read_varint,_varint,pack_codes,unpack_codes,visible_text
from evaluation.measure_neural_hierarchy_archive import _take,tokenizer_fingerprint
from training.data import encode_text,fixed_sequence,load_base_tokenizer,sha256_file


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--mode',choices=('encode','decode'),required=True)
    for n in ('config','archive','output'): p.add_argument('--'+n,required=True)
    p.add_argument('--checkpoint',action='append',required=True); p.add_argument('--reference',action='append',default=[])
    p.add_argument('--input'); p.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    p.add_argument('--batch-size',type=int,default=4); p.add_argument('--limit',type=int,default=0)
    a=p.parse_args(); out=Path(a.output); archive=Path(a.archive); report=out.with_suffix('.report.json')
    if out.exists() or report.exists() or (a.mode=='encode' and archive.exists()): raise SystemExit('Output exists')
    if a.batch_size<1 or a.limit<0 or not a.checkpoint: p.error('Invalid settings')
    if a.mode=='encode' and (not a.input or len(a.reference)!=len(a.checkpoint)): p.error('Encode requires input and matching references')
    if a.device=='cuda' and not torch.cuda.is_available(): raise SystemExit('GPU unavailable')
    device=torch.device(a.device); loaded=[load_codec(a.config,path,device) for path in a.checkpoint]
    cfg=loaded[0][0]; models=[x[1] for x in loaded]; tok=load_base_tokenizer(cfg.tokenizer)
    eos,pad=int(tok.eos_token_id),int(tok.pad_token_id); context=int(cfg.model.context_length)
    widths=[[w for n,e in zip(m.vq.levels,m.vq.embeddings) for w in [max(1,math.ceil(math.log2(int(e.num_embeddings))))]*int(n)] for m in models]
    hashes=[sha256_file(path) for path in a.checkpoint]; fingerprint=tokenizer_fingerprint(tok); started=time.perf_counter()
    if a.mode=='encode':
        source=load_rows(a.input); refs=[load_rows(path) for path in a.reference]
        for path,checkpoint,rows in zip(a.reference,a.checkpoint,refs):
            meta=json.loads(Path(path).with_suffix('.report.json').read_text())
            if source.keys()!=rows.keys() or meta['input_sha256']!=sha256_file(a.input) or Path(meta['checkpoint']).resolve()!=Path(checkpoint).resolve():
                raise SystemExit('Reference input or checkpoint mismatch')
        rows=list(source.values()); rows=rows[:a.limit] if a.limit else rows
        if not rows: raise SystemExit('Empty input')
        blob=bytearray(b'NMS1'+_varint(len(models))+b''.join(bytes.fromhex(h) for h in hashes)+fingerprint+_varint(len(rows)))
        output=[]; counts=[0]*len(models); correct=valid=0
        for off in range(0,len(rows),a.batch_size):
            group=rows[off:off+a.batch_size]; packed=[]; lengths=[]
            for row in group:
                if any(ref[row['id']]['target']!=row['target'] for ref in refs): raise SystemExit('Reference target mismatch')
                ids=encode_text(tok,row['target'],True)
                if not ids or len(ids)>context: raise SystemExit('Invalid target length')
                packed.append(fixed_sequence(ids,context,pad,eos)); lengths.append(len(ids))
            x=torch.tensor([r[0] for r in packed],device=device,dtype=torch.long)
            mask=torch.tensor([r[1] for r in packed],device=device,dtype=torch.bool)
            codes=[m.encode(x) for m in models]; logits=[m.decode(c).float() for m,c in zip(models,codes)]
            all_scores=[score(v,x,mask) for v in logits]
            for i,row in enumerate(group):
                candidates=[]
                for j,ref in enumerate(refs):
                    pred=logits[j][i].argmax(-1); text=visible_text(tok,pred.tolist(),eos,pad)
                    if text!=ref[row['id']]['reconstructed']: raise SystemExit(f'Saved endpoint mismatch: {j}/{row["id"]}')
                    errors=int(all_scores[j][0][i]); ce=float(all_scores[j][1][i])
                    candidates.append(((text!=row['target'],errors,ce,j),j,text))
                _,chosen,text=min(candidates); counts[chosen]+=1
                selected=codes[chosen][i].tolist(); payload=pack_codes(selected,widths[chosen])
                if unpack_codes(payload,widths[chosen])!=selected: raise SystemExit('Packed index mismatch')
                blob.extend(_varint(chosen)+_varint(lengths[i])+_varint(len(payload))+payload+hashlib.sha256(text.encode('utf-8')).digest())
                errors=int(all_scores[chosen][0][i]); correct+=lengths[i]-errors; valid+=lengths[i]
                output.append({'id':row['id'],'index':len(output),'model':chosen,'selected':text,'exact':text==row['target']})
            print(f'Encoded {len(output)}/{len(rows)}',flush=True)
        archive.parent.mkdir(parents=True,exist_ok=True)
        with archive.open('xb') as f: f.write(blob)
        result={'mode':'encode','examples':len(output),'source_exact':sum(r['exact'] for r in output),
                'valid_token_accuracy':correct/valid,'model_counts':counts,'archive_bytes':len(blob),
                'source_utf8_bytes':sum(len(r['target'].encode('utf-8')) for r in rows),
                'archive_sha256':sha256_file(archive),'input_sha256':sha256_file(a.input),'checkpoint_sha256':hashes,
                'scope':'Known-input encoder chooses one of three codec streams using source exactness, token errors and CE; only the chosen stream and model ID are stored.',
                'limitations':'Source is required to choose the stream; reused data. Models/tokenizer and outer IDs excluded from size. No generation, behavior or complete application timing.'}
    else:
        blob=archive.read_bytes(); pos=4
        if blob[:4]!=b'NMS1': raise ValueError('Invalid archive magic')
        model_count,pos=_read_varint(blob,pos)
        if model_count!=len(models): raise ValueError('Model count differs')
        for expected in hashes:
            digest,pos=_take(blob,pos,32)
            if digest!=bytes.fromhex(expected): raise ValueError('Checkpoint differs')
        token_hash,pos=_take(blob,pos,32)
        if token_hash!=fingerprint: raise ValueError('Tokenizer differs')
        count,pos=_read_varint(blob,pos); output=[]
        for i in range(count):
            which,pos=_read_varint(blob,pos); length,pos=_read_varint(blob,pos); size,pos=_read_varint(blob,pos)
            if which>=len(models) or not 1<=length<=context or size!=(sum(widths[which])+7)//8: raise ValueError('Invalid record')
            payload,pos=_take(blob,pos,size); digest,pos=_take(blob,pos,32); indices=unpack_codes(payload,widths[which])
            pred=models[which].decode(torch.tensor([indices],device=device,dtype=torch.long))[0].argmax(-1)
            text=visible_text(tok,pred.tolist(),eos,pad)
            if hashlib.sha256(text.encode('utf-8')).digest()!=digest: raise ValueError(f'Decoded text checksum mismatch: {i}')
            output.append({'index':i,'model':which,'text':text})
        if pos!=len(blob): raise ValueError('Trailing archive bytes')
        result={'mode':'decode','examples':len(output),'checksums_verified':len(output),'device':a.device,
                'archive_bytes':len(blob),'archive_sha256':sha256_file(archive),'checkpoint_sha256':hashes,
                'scope':'Fresh-process decode uses model ID, selected VQ stream, fixed checkpoints and tokenizer only.',
                'limitations':'Output checksum verifies the encoded reconstruction, not original source. Cross-hardware portability and generation are not established.'}
    if device.type=='cuda': torch.cuda.synchronize()
    result['seconds_excluding_model_load']=time.perf_counter()-started
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f:
        for row in output: f.write(json.dumps(row,ensure_ascii=False)+'\n')
    with report.open('x',encoding='utf-8') as f: json.dump(result,f,indent=2); f.write('\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__': main()
