"""Checks for the fixed CountBenchQA V1 run. Compare independent rollout receipts with the real Actor loss dumps."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def fatal(reason):
    path = Path(os.environ['VERL_DSV41_RUN_DIR']) / 'STOP'
    path.write_text(str(reason) + '\n', encoding='utf8')

def check_stop():
    path = Path(os.environ['VERL_DSV41_RUN_DIR']) / 'STOP'
    require(not path.exists(), f'worker failure, see {path}')

def digest(sequence):
    return hashlib.sha256(json.dumps(sequence).encode()).hexdigest()

def tag(field, parts):
    import torch
    p, r, m, scores = (field[k] for k in ('prompts','responses','response_mask','rollout_log_probs'))
    require(p.shape == (1024,) and r.shape == m.shape == scores.shape == (2048,), 'wrong fixed lengths')
    require(bool((m == 1).all()) and scores.dtype == torch.float32 and bool(scores.isfinite().all()), 'invalid mask or FP32 rollout')
    result = dict(index=str(field['extra_info']['index']), parts=parts,
                  sig=[digest(p.tolist()),digest(r.tolist()),hashlib.sha256(scores.contiguous().numpy().tobytes()).hexdigest()])
    return json.dumps(result, allow_nan=False, separators=(',',':'))

def validate(rows, step, catalog):
    require(len(rows)==96 and len({r['key'] for r in rows})==96, 'expected 96 unique trajectories')
    groups = {}
    for r in rows:
        uid, sample, turn = r['key'].rsplit('_',2)
        require(turn=='0' and r['submitted']==step and r['first']==r['last']==step-1, f'wrong version: {r}')
        require(r['parts'] and all(type(v) is int and v==step-1 and type(n) is int and n>0 for v,n in r['parts'])
                and sum(n for v,n in r['parts'])==2048, f'incomplete or stale rollout: {r}')
        require(len(r['sig'])==3 and r['sig'][0]==catalog[r['index']]['prompt_ids_sha256'], 'wrong expanded CountBenchQA prompt')
        groups.setdefault((uid,r['index']),set()).add(int(sample))
    require(len(groups)==len({k[0] for k in groups})==len({k[1] for k in groups})==12 and
            all(s==set(range(8)) for s in groups.values()), 'expected 12 distinct questions times 8 answers')

def selected(batch,step):
    check_stop()
    rows=[]
    for key,meta in zip(batch.keys,batch.tags,strict=True):
        require(not meta.get('is_padding') and meta['status']=='success','bad sample')
        rows.append(dict(key=key,submitted=meta['global_steps'],first=meta['min_global_steps'],
                         last=meta['max_global_steps'],**json.loads(meta['dsv41_receipt'])))
    catalog=json.loads(Path(os.environ['VERL_DSV41_FIXED_CATALOG']).read_bytes())['rows']
    validate(rows,step,catalog)
    return rows

def before_actor(batch,step,rows,tq):
    import torch
    check_stop()
    require(Counter(batch.keys)==Counter(r['key'] for r in rows),'Actor selection changed')
    data=tq.kv_batch_get(keys=batch.keys,partition_id=batch.partition_id,
                         select_fields=['advantages','response_mask','rm_scores','prompts','responses','rollout_log_probs']).to_padded_tensor()
    mask=data['response_mask']
    require(tuple(mask.shape)==(96,2048) and bool((mask==1).all()), 'incomplete responses')
    require(bool(torch.isfinite(data['advantages']).all()) and bool(torch.isfinite(data['rm_scores']).all()),'nonfinite training data')
    # Match by trajectory key after V1 balancing, never by original row position.
    by_key={r['key']:r['sig'] for r in rows}
    require(tuple(data['prompts'].shape)==(96,1024) and tuple(data['responses'].shape)==(96,2048)
            and tuple(data['rollout_log_probs'].shape)==(96,2048) and data['rollout_log_probs'].dtype==torch.float32,
            'TransferQueue changed the fixed layout or FP32 score dtype')
    for i,key in enumerate(batch.keys):
        sig=[digest(data['prompts'][i].tolist()),digest(data['responses'][i].tolist()),
             hashlib.sha256(data['rollout_log_probs'][i].cpu().contiguous().numpy().tobytes()).hexdigest()]
        require(sig==by_key[key], f'TransferQueue trajectory or raw score changed: {key}')
    root=Path(os.environ['VERL_DSV41_RUN_DIR'])
    result=dict(rows=[r['sig'] for r in rows],versions=rows,
                sync_offsets={p.name:p.stat().st_size for p in (root/'sync').glob('*.jsonl')},
                nonzero_response_advantages=int(data['advantages'].count_nonzero()),
                sequence_rewards=data['rm_scores'].sum(-1).tolist())
    directory=root/'before_actor'
    directory.mkdir(exist_ok=True)
    with (directory/f'{step}.json').open('x') as f:
        json.dump(result,f,allow_nan=False)
    batch.extra_info['train_rollout_audit_step']=step

def review(root,steps):
    require(not (root/'STOP').exists(),'job was stopped')
    catalog=json.loads(Path(os.environ['VERL_DSV41_FIXED_CATALOG']).read_bytes())['rows']
    seen=set()
    for step in range(1,steps+1):
        record=json.loads((root/'before_actor'/f'{step}.json').read_bytes())
        rows=record['versions']
        validate(rows,step,catalog)
        require(record['rows']==[r['sig'] for r in rows],'trajectory fingerprints changed')
        keys={r['key'] for r in rows}
        require(seen.isdisjoint(keys),'trajectory reused')
        seen.update(keys)
    return {'mode':'sync','warmup_batches':0,'max_policy_lag':0,'trajectories':len(seen)}
