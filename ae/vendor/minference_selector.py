"""Vertical-and-slash 128-token block selection adapted for non-causal video attention.

Computes representative query-key probabilities on anchor queries and selects
128-token vertical columns and signed block-diagonal slash bands.
"""
import math
import torch
import torch.nn.functional as F

BLOCK=128


@torch.inference_mode()
def probability(q,k):
    # Preserve original runtime order: dot in input dtype, then scale, FP32 softmax.
    return torch.softmax((q@k.T)/math.sqrt(q.shape[-1]),dim=-1,dtype=torch.float32)


def column_mass(p):
    return F.pad(p,(0,(-p.shape[-1])%BLOCK)).reshape(p.shape[0],-1,BLOCK).sum(-1)


def query_ids(length,query_count,anchors):
    assert anchors in ('last','first_last','quartiles')
    count=min(query_count,length)
    last=torch.arange(length-count,length)
    if anchors=='last':return last,last
    parts=[torch.arange(count),last]
    if anchors=='quartiles':
        for fraction in [1/3,2/3]:
            start=min(max(0,int(length*fraction)//128*128),length-count)
            parts.append(torch.arange(start,start+count))
    return torch.unique(torch.cat(parts),sorted=True),last


@torch.inference_mode()
def scores(q,k,*,query_count=128,anchors='first_last'):
    assert q.ndim==k.ndim==2 and q.shape==k.shape
    assert query_count>0 and query_count%128==0
    length,dim=q.shape;blocks=math.ceil(length/128)
    ids,last=query_ids(length,query_count,anchors)
    ids,last=ids.to(q.device),last.to(q.device)
    vertical=torch.zeros(blocks,device=q.device,dtype=torch.float32)
    slash=torch.zeros(2*blocks-1,device=q.device,dtype=torch.float32)
    for start in range(0,len(ids),128):
        selected=ids[start:start+128]
        mass=column_mass(probability(q[selected],k))
        actual_q_blocks=selected//128
        for row in actual_q_blocks.unique().tolist():
            values=mass[actual_q_blocks==row].sum(0)/len(ids)
            begin=blocks-1-row
            slash[begin:begin+blocks]+=values
        tail=selected>=length-len(last)
        if bool(tail.any()):vertical+=mass[tail].sum(0)/len(last)
    assert bool(torch.isfinite(vertical).all()) and bool(torch.isfinite(slash).all())
    return vertical,slash


def selected_ids(v,s,*,vertical_blocks,slash_block_deltas,force_sink_blocks=1,
                 force_local_deltas=(0,-1)):
    n=len(v);assert len(s)==2*n-1
    nv=min(vertical_blocks,n);ns=min(slash_block_deltas,2*n-1)
    assert nv>=1 and ns>=1 and force_sink_blocks<=nv
    v=v.clone();s=s.clone();v[:force_sink_blocks]=torch.inf
    local=[d for d in force_local_deltas if -(n-1)<=d<=n-1]
    assert len(local)<=ns
    for delta in local:s[n-1+delta]=torch.inf
    return v.topk(nv,sorted=False).indices,s.topk(ns,sorted=False).indices-(n-1)


def mask_from_scores(v,s,cfg):
    assert cfg['selector_block']==128 and cfg['pattern']=='vertical_slash'
    columns,shifts=selected_ids(v,s,vertical_blocks=cfg['vertical_blocks'],
        slash_block_deltas=cfg['slash_block_deltas'],force_sink_blocks=cfg['force_sink_blocks'],
        force_local_deltas=tuple(cfg['force_local_deltas']))
    n=len(v);mask=torch.zeros((n,n),dtype=torch.bool,device=v.device);mask[:,columns]=True
    rows=torch.arange(n,device=v.device)[:,None];cols=rows+shifts[None,:]
    valid=(cols>=0)&(cols<n);mask.view(-1)[(rows*n+cols)[valid]]=True
    return mask


def upstream_parity(upstream_forward):
    import ast
    from pathlib import Path
    from types import SimpleNamespace
    tree=ast.parse(Path(upstream_forward).read_text())
    diagonal=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='sum_all_diagonal_matrix')
    parent=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='gather_last_q_vertical_slash_topk_v4')
    original=next(n for n in parent.body if isinstance(n,ast.FunctionDef) and n.name=='vertical_and_slash_kernel')
    def capture(q,k,v,vertical,slash):return vertical,slash
    namespace={'torch':torch,'math':math,'q_len':397,'self':SimpleNamespace(head_dim=16),
      'vertical_slash_sparse_attention':capture,
      'LAST_Q_MASK':(torch.arange(64)[:,None]>=torch.arange(64)[None,:])[None,None]}
    exec(compile(ast.Module(body=[diagonal,original],type_ignores=[]),str(upstream_forward),'exec'),namespace)
    generator=torch.Generator().manual_seed(20261007);cases=[]
    for dtype in [torch.float32,torch.bfloat16]:
        q=torch.randn(1,1,397,16,generator=generator).to(dtype);k=torch.randn_like(q)
        for nv,ns in [(60,100),(100,150)]:
            actual_v,actual_s=namespace['vertical_and_slash_kernel'](q,k,k,nv,ns)
            p=probability(q[0,0,-64:],k[0,0])
            # The reference probability must include original decoder's causal mask.
            score=(q[0,0,-64:]@k[0,0].T)/4
            qpos=torch.arange(333,397);kpos=torch.arange(397)
            score=score.masked_fill(kpos[None,:]>qpos[:,None],-torch.inf)
            p=torch.softmax(score,dim=-1,dtype=torch.float32)
            vertical=p.sum(0);vertical[:30]=torch.inf
            backward=torch.zeros(397)
            for row,pos in enumerate(qpos.tolist()):
                valid=kpos<=pos;backward.scatter_add_(0,pos-kpos[valid],p[row,valid])
            backward[:100]=torch.inf
            expected_v=vertical.topk(nv).indices;expected_s=backward.topk(ns).indices
            assert torch.equal(actual_v.flatten().sort().values,expected_v.sort().values)
            assert torch.equal(actual_s.flatten().sort().values,expected_s.sort().values)
            cases.append(dict(dtype=str(dtype),V_tokens=nv,S_tokens=ns,original_runtime_token_selection_parity=True))
    return namespace['sum_all_diagonal_matrix'],cases


def preflight(upstream_forward):
    diagonal,original_cases=upstream_parity(upstream_forward)
    generator=torch.Generator().manual_seed(17);cases=[]
    for length in [1,128,129,397,519]:
        q=torch.randn(length,16,generator=generator);k=torch.randn(length,16,generator=generator)
        n=math.ceil(length/128)
        for anchors in ['last','first_last','quartiles']:
            v,s=scores(q,k,query_count=128,anchors=anchors)
            ids,last=query_ids(length,128,anchors)
            p=probability(q[ids],k);mass=column_mass(p)
            native=torch.zeros((n,n))
            for row,idx in enumerate(ids.tolist()):native[idx//128]+=mass[row]/len(ids)
            expected_s=diagonal(native[None,None])[0,0]
            expected_v=column_mass(probability(q[last],k)).mean(0)
            assert torch.allclose(v,expected_v,atol=2e-7)
            assert torch.allclose(s,expected_s,atol=2e-7)
            cfg=dict(selector_block=128,pattern='vertical_slash',vertical_blocks=1,
                slash_block_deltas=min(3,2*n-1),force_sink_blocks=1,force_local_deltas=[0,-1])
            columns,shifts=selected_ids(v,s,vertical_blocks=1,slash_block_deltas=cfg['slash_block_deltas'])
            expected=torch.tensor([[col in columns.tolist() or col-row in shifts.tolist() for col in range(n)] for row in range(n)])
            assert torch.equal(mask_from_scores(v,s,cfg),expected)
            cases.append(dict(length=length,anchors=anchors,native128_diagonal_equals_upstream_primitive=True,
                independent_mask_coordinates=True))
    return dict(status='passed',GPU_calls=0,original_runtime_cases=original_cases,native128_cases=cases,
        preserved=['post-dot scale','FP32softmax','vertical probability sum','signed diagonal direction','sink/local consume budgets'],
        adaptations=['noncausal','aggregate128 grid before top-k','representative128 queries','optional multiple query anchors'],
        no_token_topk_or64_mask_in_native_candidates=True,
        exact_original_token_mask_equivalence_claim=False)
