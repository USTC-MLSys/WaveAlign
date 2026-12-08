"""Actual XAttention sparse generation with same-call compressed QKV capture."""
import ast
from datetime import datetime,timezone
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from qkv_codec import Writer
from kv_compact import compact_metadata
from flash_attn.cute import interface as fa

DIRECTORY=Path(os.environ['WAN_CAPTURE_DIR'])
CONTRACT=json.loads((DIRECTORY/'contract.json').read_text())
CONTEXT={};COMPLETED=set();SEEN=set();ESTIMATOR=None
RAW_WRITTEN=0;PACKED_WRITTEN=0


def atomic_json(path,obj):
    p=Path(path);tmp=p.with_suffix(p.suffix+'.part');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(p)


def now():return datetime.now(timezone.utc).isoformat()


def set_step(step,timestep,scheduler):
    CONTEXT.clear();CONTEXT.update(denoise_step=int(step),timestep=float(timestep.item()),cfg_branch=None)
    sigmas=getattr(scheduler,'sigmas',None)
    if sigmas is not None and step<len(sigmas):CONTEXT['sigma']=float(sigmas[step].item())
    with (DIRECTORY/'step_progress.jsonl').open('a') as f:f.write(json.dumps({**CONTEXT,'time_utc':now()})+'\n')
    print('[CAPTURE_STEP]',step,flush=True)


def start_forward(model,branch):
    assert branch in ['positive','negative'],branch
    CONTEXT['cfg_branch']=branch
    assert len(model.blocks)==CONTRACT['layers']
    for layer,block in enumerate(model.blocks):block.attn1._qkv_capture_layer=layer


def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module;spec.loader.exec_module(module);return module


def estimator():
    global ESTIMATOR
    if ESTIMATOR is None:
        source=Path(__file__).parent/'official_xattention'
        utils=load_module('capture_xattention_utils',source/'utils.py');kernels=load_module('capture_xattention_kernels',source/'kernels.py')
        p=source/'Xattention.py'
        fn=next(n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='xattn_estimate')
        ns={'torch':torch,'math':math,'F':F,**vars(utils),**{n:getattr(kernels,n) for n in ['flat_group_gemm','flat_group_gemm_fuse_reshape','softmax_fuse_block_sum']}}
        exec(compile(ast.Module(body=[fn],type_ignores=[]),str(p),'exec'),ns);ESTIMATOR=ns['xattn_estimate']
    return ESTIMATOR


@torch.inference_mode()
def build_mask(q,k):
    cfg=CONTRACT['sparse'];rows=math.ceil(q.shape[1]/128);columns=math.ceil(k.shape[1]/128)
    qb,kb=q.transpose(1,2).contiguous(),k.transpose(1,2).contiguous()
    scores,selected=estimator()(qb,kb,block_size=128,stride=cfg['stride'],threshold=cfg['threshold'],norm=1,chunk_size=cfg['chunk_size'],use_triton=True,causal=False,kdb=1)
    mask=selected[0,:,:rows,:columns].bool().contiguous()
    indices=torch.arange(min(rows,columns),device=q.device);mask[:,indices,indices]=True
    del qb,kb,scores,selected
    return mask


@torch.inference_mode()
def sparse_attention(q,k,v,mask):
    qlen=q.shape[1]
    if qlen%128:q=F.pad(q,(0,0,0,0,0,(-qlen)%128))
    heads,_,columns=mask.shape
    priority=torch.arange(columns-1,-1,-1,device=mask.device,dtype=torch.int32)[None].expand(heads,-1).contiguous()
    md=compact_metadata(mask,priority)
    output=fa._flash_attn_fwd(q.contiguous(),k.contiguous(),v.contiguous(),causal=False,tile_mn=(128,128),num_splits=1,block_sparse_tensors=md,return_lse=False)[0]
    return output[:,:qlen]


def capacity_guard():
    fs=os.statvfs(DIRECTORY);free=fs.f_bavail*fs.f_frsize
    remaining=CONTRACT['expected_points']-len(COMPLETED)
    ratio=max(.72,PACKED_WRITTEN/RAW_WRITTEN*1.035) if RAW_WRITTEN else .72
    bytes_one=3*CONTRACT['heads']*CONTRACT['logical_length']*CONTRACT['head_dim']*2
    mask_one=CONTRACT['heads']*math.ceil(CONTRACT['logical_length']/128)**2/8
    projection=remaining*(bytes_one*ratio+mask_one)
    info=dict(time_utc=now(),free_bytes=free,remaining_points=remaining,estimated_remaining_bytes=projection,
              projected_final_free_bytes=free-projection,assumed_ratio=ratio,reserve_bytes=CONTRACT['reserve_bytes'])
    atomic_json(DIRECTORY/'capacity.json',info)
    if free-projection<CONTRACT['reserve_bytes']:raise RuntimeError('Projected disk reserve insufficient; completed captures preserved: '+json.dumps(info))


@torch.inference_mode()
def write_tensor(tensor,path):
    view=tensor.transpose(1,2);writer=Writer(path,view.shape)
    for batch in range(view.shape[0]):
        for head in range(view.shape[1]):
            for start in range(0,view.shape[2],65536):
                cpu=view[batch,head,start:start+65536].detach().cpu().contiguous()
                assert bool(torch.isfinite(cpu).all()),('nonfinite QKV',path)
                writer.append(cpu.view(torch.uint16).numpy().tobytes())
    result=writer.finish();result.update(finite_all=True,codec='BF16ZS01')
    return result


@torch.inference_mode()
def attention(module,q,k,v,attn_metadata=None):
    global RAW_WRITTEN,PACKED_WRITTEN
    layer=getattr(module,'_qkv_capture_layer',None)
    assert layer is not None and 0<=layer<CONTRACT['layers']
    step=CONTEXT['denoise_step'];branch=CONTEXT['cfg_branch'];key=(step,layer,branch)
    assert key not in SEEN,('duplicate self-attention',key)
    assert attn_metadata is None or getattr(attn_metadata,'attn_mask',None) is None,'unexpected external self-attention mask'
    expected=(1,CONTRACT['logical_length'],CONTRACT['heads'],CONTRACT['head_dim'])
    assert tuple(q.shape)==tuple(k.shape)==tuple(v.shape)==expected,(key,q.shape,expected)
    assert q.dtype==k.dtype==v.dtype==torch.bfloat16
    mask=build_mask(q,k)
    degrees=mask.sum(2).float();std,mean=torch.std_mean(degrees,dim=1,correction=0)
    stat=dict(**CONTEXT,layer=layer,backend='FA4 block sparse',actual_sparse=True,
        threshold=CONTRACT['sparse']['threshold'],stride=CONTRACT['sparse']['stride'],head_count=q.shape[2],
        density_per_head=(mean/mask.shape[2]).tolist(),row_nnz_mean=mean.tolist(),row_nnz_min=degrees.min(1).values.tolist(),
        row_nnz_max=degrees.max(1).values.tolist(),row_nnz_cv=(std/mean.clamp_min(1)).tolist(),time_utc=now())
    with (DIRECTORY/'all_invocations.jsonl').open('a') as f:f.write(json.dumps(stat)+'\n')
    selected=(step in CONTRACT['capture_steps'] and layer in CONTRACT['capture_layers'] and branch in CONTRACT['capture_cfg_branches'])
    point=None;meta=None
    if selected:
        capacity_guard()
        point=DIRECTORY/f'step{step:02d}_layer{layer:02d}_{branch}';point.mkdir(exist_ok=False)
        meta=dict(**CONTEXT,layer=layer,frame=CONTRACT['frames'],height=CONTRACT['height'],width=CONTRACT['width'],
            logical_length=CONTRACT['logical_length'],model=CONTRACT['model'],trajectory=CONTRACT['trajectory'],
            capture_position=CONTRACT['capture_position'],time_utc=now(),tensors={},sparse=CONTRACT['sparse'],status='writing')
        atomic_json(point/'metadata.pending.json',meta)
        print('[CAPTURE_BEGIN]',point.name,flush=True)
        for name,tensor in [('q',q),('k',k),('v',v)]:
            meta['tensors'][name]=write_tensor(tensor,point/(name+'.bf16zs'))
            RAW_WRITTEN+=meta['tensors'][name]['raw_bytes'];PACKED_WRITTEN+=meta['tensors'][name]['compressed_bytes']
            print('[TENSOR_WRITTEN]',point.name,name,meta['tensors'][name]['compressed_bytes'],flush=True)
        cpu=mask.cpu().numpy()
        temp=point/'mask.npz.part'
        with temp.open('wb') as f:np.savez_compressed(f,bits=np.packbits(cpu.reshape(-1),bitorder='little'),shape=np.asarray(cpu.shape));f.flush();os.fsync(f.fileno())
        temp.replace(point/'mask.npz')
        meta['mask']=dict(path=str(point/'mask.npz'),shape=list(cpu.shape),used_for_generation=True,
            density=float(cpu.mean()),format='numpy packbits little + lossless zip',force_diagonal=True)
        del cpu
    output=sparse_attention(q,k,v,mask)
    if selected:
        ids=torch.linspace(0,q.shape[1]-1,CONTRACT['output_probe_queries'],device=q.device).long()
        probe=output.index_select(1,ids).detach().cpu().contiguous()
        assert bool(torch.isfinite(probe).all())
        torch.save(dict(query_indices=ids.cpu(),output_blhd=probe,scope='same-call actual XAttention sparse FA4 output before projection'),point/'online_output_probe.pt')
        meta.update(status='captured',output_probe_queries=ids.numel(),finished_utc=now())
        atomic_json(point/'metadata.json',meta);(point/'metadata.pending.json').unlink()
        COMPLETED.add(key)
        atomic_json(DIRECTORY/'capture_progress.json',dict(status='capturing',completed=len(COMPLETED),expected=CONTRACT['expected_points'],points=sorted(COMPLETED),raw_bytes=RAW_WRITTEN,compressed_bytes=PACKED_WRITTEN,updated_utc=now()))
        print('[CAPTURE_DONE]',point.name,len(COMPLETED),'/',CONTRACT['expected_points'],flush=True)
    SEEN.add(key)
    return output


def step_done(step):
    count=sum(s==step for s,l,b in SEEN)
    assert count==CONTRACT['layers']*2,('missing branch or layer',step,count)
    with (DIRECTORY/'step_completion.jsonl').open('a') as f:f.write(json.dumps(dict(denoise_step=step,time_utc=now(),actual_sparse_invocations=count))+'\n')


def finish():
    expected={(s,l,b) for s in CONTRACT['capture_steps'] for l in CONTRACT['capture_layers'] for b in CONTRACT['capture_cfg_branches']}
    assert COMPLETED==expected,(len(COMPLETED),len(expected))
    assert len(SEEN)==CONTRACT['denoise_steps']*CONTRACT['layers']*2
    atomic_json(DIRECTORY/'capture_progress.json',dict(status='capture_complete',completed=len(COMPLETED),expected=len(expected),points=sorted(COMPLETED),raw_bytes=RAW_WRITTEN,compressed_bytes=PACKED_WRITTEN,actual_sparse_invocations=len(SEEN),updated_utc=now()))
