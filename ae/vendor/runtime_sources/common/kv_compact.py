"""Shared-priority compaction with exact FA4 maximum-selected-block-first rule."""
import torch
import triton
import triton.language as tl
from flash_attn.cute.block_sparsity import BlockSparseTensorsTorch


@triton.jit
def _compact(mask, priority, counts, indices, ROWS:tl.constexpr, COLS:tl.constexpr, TILE:tl.constexpr):
    row=tl.program_id(0)
    head=tl.program_id(1)
    x=tl.arange(0,TILE)
    column=tl.load(priority+head*COLS+x,x<COLS,other=0)
    selected=tl.load(mask+(head*ROWS+row)*COLS+column,x<COLS,other=0).to(tl.int32)
    count=tl.sum(selected,0)
    maximum=tl.max(tl.where(selected!=0,column,-1),0)
    remaining=selected*((column!=maximum).to(tl.int32))
    rank=tl.cumsum(remaining,0)-1
    destination=count-2-rank
    base=indices+(head*ROWS+row)*COLS
    tl.store(base+destination,column,(remaining!=0))
    tl.store(base+count-1,maximum,count>0)
    tl.store(base+x,0,(x<COLS)&(x>=count))
    tl.store(counts+head*ROWS+row,count)


@torch.inference_mode()
def make_priority(heads,columns,device,seed):
    generator=torch.Generator(device=device).manual_seed(seed)
    # Identical priorities and stable ties as the reference intervention.
    return torch.rand((heads,columns),device=device,generator=generator).argsort(dim=1,stable=True).int().contiguous()


@torch.inference_mode()
def compact_metadata(mask,priority):
    assert mask.is_cuda and mask.is_contiguous() and mask.dtype==torch.bool
    heads,rows,columns=mask.shape
    assert priority.shape==(heads,columns) and priority.is_contiguous()
    counts=torch.empty((1,heads,rows),device=mask.device,dtype=torch.int32)
    indices=torch.empty((1,heads,rows,columns),device=mask.device,dtype=torch.int32)
    _compact[(rows,heads)](mask,priority,counts,indices,rows,columns,triton.next_power_of_2(columns),num_warps=8)
    return BlockSparseTensorsTorch(full_block_cnt=counts,full_block_idx=indices,
        mask_block_cnt=torch.zeros_like(counts),mask_block_idx=torch.zeros_like(indices),block_size=(128,128))
