import sys
import torch
from flash_attn.cute import interface as fa

torch.manual_seed(42)
def tensor():
    return torch.randn(1, 256, 2, 128, device="cuda", dtype=torch.bfloat16)
q, k, v = tensor(), tensor(), tensor()
qt, kt, vt = (x.transpose(1, 2).float() for x in (q, k, v))
if sys.argv[1] == "fa4":
    from flash_attn.cute.block_sparsity import BlockSparseTensorsTorch
    row = torch.arange(2, device="cuda", dtype=torch.int32)
    idx = row.view(1, 1, 2, 1).expand(1, 2, 2, 2).contiguous()
    cnt = torch.ones((1, 2, 2), device="cuda", dtype=torch.int32)
    md = BlockSparseTensorsTorch(torch.zeros_like(cnt), torch.zeros_like(idx), cnt, idx,
                                 block_size=(128, 128))
    args = dict(causal=False, tile_mn=(128, 128), num_splits=1, block_sparse_tensors=md)
    out = fa._flash_attn_fwd(q, k, v, **args)[0]
    order = row.flip(0).expand(2, -1).contiguous()
    scheduled = fa._flash_attn_fwd(q, k, v, **args, aux_tensors=[order])[0]
    torch.testing.assert_close(scheduled, out, atol=0, rtol=0)
    blocks = torch.arange(256, device="cuda") // 128
    mask = blocks[:, None] == blocks[None, :]
else:
    from xattn.src.Xattention import xattn_estimate
    import vllm, vllm_omni
    out = fa.flash_attn_func(q, k, v)
    out = out[0] if isinstance(out, tuple) else out
    mask = None
ref = torch.nn.functional.scaled_dot_product_attention(qt, kt, vt, attn_mask=mask)
torch.testing.assert_close(out.float(), ref.transpose(1, 2), atol=0.06, rtol=0.06)
print("GPU smoke passed", sys.argv[1], torch.cuda.get_device_name(), fa.__file__)
