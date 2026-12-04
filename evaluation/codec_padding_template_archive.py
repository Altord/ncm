"""Serialize and independently decode text-preserving 64-level VQ prefixes."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from evaluation.codec_latent_refiner_screen import load_codec
from evaluation.codec_padding_template_screen import prefix_codes, prefix_lengths
from evaluation.codec_levelwise_padding_screen import per_level_prefix
from evaluation.codec_group_template_screen import index_groups, restore_groups
from evaluation.ensemble_codec_methods import load_rows
from evaluation.godot_csharp_codec_eval import _read_varint, _varint, pack_codes, unpack_codes, visible_text, exact_residual, apply_exact_residual
from evaluation.measure_neural_hierarchy_archive import _take, tokenizer_fingerprint
from training.data import encode_text, load_base_tokenizer, sha256_file


def layout(model):
    levels=[int(v) for v in model.vq.levels]
    widths=[max(1,math.ceil(math.log2(int(e.num_embeddings)))) for e in model.vq.embeddings]
    if len(levels)!=len(widths): raise ValueError('Invalid VQ layout')
    return levels,widths


def expand_widths(prefix,widths):
    return [width for n,width in zip(prefix,widths) for _ in range(n)]


def restore(prefix_values,template,levels,prefix):
    output=[]; cursor=0
    for count,keep in zip(levels,prefix):
        pos=len(output); output.extend(prefix_values[cursor:cursor+keep]); output.extend(template[pos+keep:pos+count]); cursor+=keep
    if cursor!=len(prefix_values): raise ValueError('Invalid prefix length')
    return output


def pack_flags(flags):
    result=bytearray((len(flags)+7)//8)
    for i,flag in enumerate(flags):
        if flag not in (0,1,False,True): raise ValueError('Invalid level flag')
        if flag: result[i//8] |= 1 << (i%8)
    return bytes(result)


def unpack_flags(blob,count):
    if len(blob)!=(count+7)//8: raise ValueError('Invalid level bitmap length')
    if count%8 and blob[-1] >> (count%8): raise ValueError('Nonzero unused level flags')
    return [bool(blob[i//8] & (1 << (i%8))) for i in range(count)]


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('encode','decode'),required=True)
    for name in ('config','checkpoint','archive','output'): p.add_argument('--'+name,required=True)
    for name in ('input','search','choices'): p.add_argument('--'+name)
    p.add_argument('--device',default='cuda',choices=('cuda','cpu'))
    p.add_argument('--levelwise',action='store_true',help='Encode NTP2 per-level cut bitmaps')
    p.add_argument('--grouped',action='store_true',help='Encode NTP3 level and group bitmaps')
    p.add_argument('--exact',action='store_true',help='Add known-source token corrections and source checksums (NTP4)')
    a=p.parse_args(); out=Path(a.output); archive=Path(a.archive); report=out.with_suffix('.report.json')
    if out.exists() or report.exists() or (a.mode=='encode' and archive.exists()): raise SystemExit('Output exists')
    if a.mode=='encode' and not all((a.input,a.search,a.choices)): p.error('Encode requires input, search and choices')
    if a.levelwise and a.grouped: p.error('Choose one archive format')
    if a.exact and (a.mode!='encode' or not a.grouped): p.error('Exact mode requires grouped encoding')
    if a.device=='cuda' and not torch.cuda.is_available(): raise SystemExit('GPU unavailable')
    device=torch.device(a.device); cfg,model=load_codec(a.config,a.checkpoint,device); tok=load_base_tokenizer(cfg.tokenizer)
    eos,pad=int(tok.eos_token_id),int(tok.pad_token_id); context=int(cfg.model.context_length); levels,widths=layout(model)
    template_widths=expand_widths(levels,widths); checkpoint_hash=sha256_file(a.checkpoint); token_hash=tokenizer_fingerprint(tok)
    if a.mode=='encode':
        source,search,choices=(load_rows(v) for v in (a.input,a.search,a.choices))
        smeta=json.loads(Path(a.search).with_suffix('.report.json').read_text()); cmeta=json.loads(Path(a.choices).with_suffix('.report.json').read_text())
        if (source.keys()!=search.keys() or source.keys()!=choices.keys() or smeta['input_sha256']!=sha256_file(a.input)
            or smeta['codec_sha256']!=checkpoint_hash or cmeta['input_sha256']!=sha256_file(a.input)
            or cmeta['codec_sha256']!=checkpoint_hash or cmeta['search_sha256']!=sha256_file(a.search)):
            raise SystemExit('Input, codec or choice provenance mismatch')
        template=model.encode(torch.full((1,context),pad,device=device,dtype=torch.long))[0].tolist()
        template_blob=pack_codes(template,template_widths)
        group_block=int(cmeta['block']) if a.grouped else None
        if a.grouped and not 1<=group_block<=context: raise ValueError('Invalid group block')
        blob=bytearray((b'NTP4' if a.exact else b'NTP3' if a.grouped else b'NTP2' if a.levelwise else b'NTP1')+bytes.fromhex(checkpoint_hash)+token_hash+_varint(len(template_blob))+template_blob)
        if a.grouped: blob.extend(_varint(group_block))
        blob.extend(_varint(len(source)))
        outputs=[]; correction_bytes=0; corrected_tokens=0
        for key,row in source.items():
            saved=search[key]; chosen=choices[key]; ids=encode_text(tok,row['target'],True)
            offset=int(saved.get('offset',0)); margin=int(chosen['global_margin'] if (a.levelwise or a.grouped) else chosen['selected']['margin']); end=offset+len(ids)
            if offset<0 or end>context or margin<0: raise ValueError('Invalid record bounds')
            prefix=prefix_lengths(levels,context,end,margin); flags=[]
            if a.levelwise or a.grouped:
                flags=chosen['level_flags']
                if len(flags)!=len(levels): raise ValueError('Invalid level flags')
                pack_flags(flags)
                prefix=per_level_prefix(prefix,prefix_lengths(levels,context,end,0),flags)
            modified,selected=prefix_codes(saved['codes'],template,levels,prefix)
            widths_record=expand_widths(prefix,widths); group_flags=[]; groups=[]
            if a.grouped:
                groups=index_groups(levels,prefix,group_block); group_flags=chosen['group_flags']
                if len(group_flags)!=len(groups): raise ValueError('Invalid group flags')
                pack_flags(group_flags); sparse_values=[]; sparse_widths=[]; cursor=0
                for group,flag in zip(groups,group_flags):
                    if flag:
                        for index in group: modified[index]=template[index]
                    else:
                        sparse_values.extend(selected[cursor:cursor+len(group)]); sparse_widths.extend(widths_record[cursor:cursor+len(group)])
                    cursor+=len(group)
                selected=sparse_values; widths_record=sparse_widths
            payload=pack_codes(selected,widths_record)
            recovered=unpack_codes(payload,widths_record)
            if a.grouped: recovered=restore_groups(groups,group_flags,template,recovered)
            if restore(recovered,template,levels,prefix)!=modified: raise ValueError('Packed stream mismatch')
            predicted=model.decode(torch.tensor([modified],device=device,dtype=torch.long))[0].argmax(-1)[offset:].tolist()
            text=visible_text(tok,predicted,eos,pad)
            if text!=saved['selected']: raise ValueError(f'Full-stream output not preserved: {key}')
            raw=text.encode('utf-8'); digest=hashlib.sha256(raw).digest()
            blob.extend(_varint(len(ids))+_varint(offset)+_varint(margin))
            if a.levelwise or a.grouped:
                blob.extend(_varint(int(any(flags))))
                if any(flags): blob.extend(pack_flags(flags))
            if a.grouped:
                blob.extend(_varint(int(any(group_flags))))
                if any(group_flags): blob.extend(pack_flags(group_flags))
            blob.extend(_varint(len(payload))+payload+digest)
            if a.exact:
                correction=exact_residual(ids,predicted[:len(ids)])
                restored=apply_exact_residual(predicted[:len(ids)],correction)
                if restored!=ids or visible_text(tok,restored,eos,pad)!=row['target']: raise ValueError(f'Tokenizer cannot exactly restore source: {key}')
                blob.extend(_varint(len(correction))+correction+hashlib.sha256(row['target'].encode('utf-8')).digest())
                correction_bytes+=len(correction); corrected_tokens+=sum(x!=y for x,y in zip(ids,predicted))
            outputs.append({'index':len(outputs),'id':key,'text':text,'source_exact':text==row['target']})
        archive.parent.mkdir(parents=True,exist_ok=True)
        with archive.open('xb') as f: f.write(blob)
        result={'mode':'encode','examples':len(outputs),'archive_bytes':len(blob),'template_bytes':len(template_blob),
                'source_exact':sum(r['source_exact'] for r in outputs),'restored_source_exact':len(outputs) if a.exact else None,'archive_sha256':sha256_file(archive),
                'input_sha256':sha256_file(a.input),'search_sha256':sha256_file(a.search),
                'exact_source_corrections':a.exact,'correction_bytes':correction_bytes,'corrected_tokens':corrected_tokens,
                'scope':'One shared stored padding template and per-record packed index prefixes; exact mode adds corrections and original-source checksums.',
                'limitations':'Without exact corrections outputs may differ from original source. Corrections require the known original at encoding. Shared model/config/tokenizer and outer record IDs are excluded. Not generation.'}
    else:
        blob=archive.read_bytes(); pos=4
        if blob[:4] not in (b'NTP1',b'NTP2',b'NTP3',b'NTP4'): raise ValueError('Invalid archive magic')
        exact=blob[:4]==b'NTP4'; levelwise=blob[:4] in (b'NTP2',b'NTP3',b'NTP4'); grouped=blob[:4] in (b'NTP3',b'NTP4')
        model_id,pos=_take(blob,pos,32); tokenizer_id,pos=_take(blob,pos,32)
        if model_id!=bytes.fromhex(checkpoint_hash) or tokenizer_id!=token_hash: raise ValueError('Model or tokenizer fingerprint differs')
        size,pos=_read_varint(blob,pos); template_blob,pos=_take(blob,pos,size)
        if size!=(sum(template_widths)+7)//8: raise ValueError('Invalid template size')
        template=unpack_codes(template_blob,template_widths)
        group_block=None
        if grouped:
            group_block,pos=_read_varint(blob,pos)
            if not 1<=group_block<=context: raise ValueError('Invalid group block')
        count,pos=_read_varint(blob,pos); outputs=[]
        for i in range(count):
            token_length,pos=_read_varint(blob,pos); offset,pos=_read_varint(blob,pos); margin,pos=_read_varint(blob,pos)
            if not 1<=token_length<=context or offset+token_length>context or margin>context: raise ValueError('Invalid record bounds')
            flags=[False]*len(levels)
            if levelwise:
                flag,pos=_read_varint(blob,pos)
                if flag not in (0,1): raise ValueError('Invalid bitmap flag')
                if flag:
                    bitmap,pos=_take(blob,pos,(len(levels)+7)//8); flags=unpack_flags(bitmap,len(levels))
            prefix=prefix_lengths(levels,context,offset+token_length,margin)
            if levelwise: prefix=per_level_prefix(prefix,prefix_lengths(levels,context,offset+token_length,0),flags)
            record_widths=expand_widths(prefix,widths)
            group_flags=[]; groups=[]
            if grouped:
                groups=index_groups(levels,prefix,group_block); group_mode,pos=_read_varint(blob,pos)
                if group_mode not in (0,1): raise ValueError('Invalid group mode')
                group_flags=[False]*len(groups)
                if group_mode:
                    bitmap,pos=_take(blob,pos,(len(groups)+7)//8); group_flags=unpack_flags(bitmap,len(groups))
                sparse_widths=[]; cursor=0
                for group,flag in zip(groups,group_flags):
                    if not flag: sparse_widths.extend(record_widths[cursor:cursor+len(group)])
                    cursor+=len(group)
                record_widths=sparse_widths
            size,pos=_read_varint(blob,pos)
            payload,pos=_take(blob,pos,size); digest,pos=_take(blob,pos,32)
            correction=source_digest=None
            if exact:
                correction_size,pos=_read_varint(blob,pos); correction,pos=_take(blob,pos,correction_size); source_digest,pos=_take(blob,pos,32)
            if size!=(sum(record_widths)+7)//8: raise ValueError('Invalid packed prefix size')
            values=unpack_codes(payload,record_widths)
            if grouped: values=restore_groups(groups,group_flags,template,values)
            codes=restore(values,template,levels,prefix)
            predicted=model.decode(torch.tensor([codes],device=device,dtype=torch.long))[0].argmax(-1)[offset:].tolist()
            text=visible_text(tok,predicted,eos,pad)
            if hashlib.sha256(text.encode('utf-8')).digest()!=digest: raise ValueError(f'Decoded text checksum mismatch: {i}')
            if exact:
                text=visible_text(tok,apply_exact_residual(predicted[:token_length],correction),eos,pad)
                if hashlib.sha256(text.encode('utf-8')).digest()!=source_digest: raise ValueError(f'Corrected source checksum mismatch: {i}')
            outputs.append({'index':i,'text':text})
        if pos!=len(blob): raise ValueError('Trailing archive bytes')
        result={'mode':'decode','examples':len(outputs),'checksums_verified':len(outputs),'archive_bytes':len(blob),
                'archive_sha256':sha256_file(archive),'checkpoint_sha256':checkpoint_hash,
                'device':a.device,'exact_source_corrections':exact,
                'scope':'Fresh-process VQ reconstruction from archive, stored template, checkpoint and tokenizer; exact mode applies stored source corrections.',
                'limitations':'Exact mode verifies a stored source checksum but requires source-derived corrections at encoding. GPU/software portability beyond this environment is untested; no generation or behavior evaluation.'}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f:
        for row in outputs: f.write(json.dumps(row,ensure_ascii=False)+'\n')
    with report.open('x',encoding='utf-8') as f: json.dump(result,f,indent=2); f.write('\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__': main()
