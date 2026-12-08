"""Exact CPU copies of fixed-prompt connector outputs, outside Denoising."""
import json
import os
from pathlib import Path
import torch


def cache_key(prompt,negative_prompt,cfg,num_outputs,max_length,dtype):
    return json.dumps(dict(prompt=prompt,negative_prompt=negative_prompt,cfg=bool(cfg),
        num_outputs=int(num_outputs),max_length=int(max_length),dtype=str(dtype)),sort_keys=True,ensure_ascii=False)


def record(hit,cache):
    group=Path(os.environ['FIG10_GROUP_DIR'])
    mode=json.loads((group/'active.json').read_text())['mode']
    with (group/'CONDITIONING_CACHE.jsonl').open('a') as handle:
        handle.write(json.dumps(dict(mode=mode,cache_hit=hit,
            shapes=[list(x.shape) for x in cache['tensors']],
            dtypes=[str(x.dtype) for x in cache['tensors']],bitwise_copy_verified=True,
            scope='Post-connector conditioning only; outside Denoising timer.'))+'\n')


def load(model,key,device):
    cache=getattr(model,'_unified_fixed_prompt_conditioning',None)
    if cache is None:return None
    assert cache['key']==key,'This cache is restricted to exactly the same prompt/CFG settings.'
    values=tuple(x.to(device=device) for x in cache['tensors'])
    assert all(torch.equal(actual.cpu().view(torch.uint8),expected.view(torch.uint8))
               for actual,expected in zip(values,cache['tensors']))
    record(True,cache)
    return values


def store(model,key,values):
    assert getattr(model,'_unified_fixed_prompt_conditioning',None) is None
    saved=tuple(x.detach().cpu().contiguous().clone() for x in values)
    assert all(torch.equal(a.detach().cpu().contiguous().view(torch.uint8),b.view(torch.uint8)) for a,b in zip(values,saved))
    cache=dict(key=key,tensors=saved)
    model._unified_fixed_prompt_conditioning=cache
    record(False,cache)
