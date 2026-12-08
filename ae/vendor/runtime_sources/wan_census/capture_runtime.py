"""Fresh sparse generation with all-layer/all-head streaming wave census."""
import ast
import csv
from datetime import datetime, timezone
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
from kv_compact import compact_metadata
from flash_attn.cute import interface as fa
from wave_metrics import gpu_metrics, cpu_metrics

DIRECTORY = Path(os.environ['WAN_CAPTURE_DIR'])
CONTRACT = json.loads((DIRECTORY / 'contract.json').read_text())
CONTEXT, COMPLETED, SEEN, SELECTORS, WRITERS = {}, set(), set(), {}, {}
STARTED = time.monotonic()
FAMILIES = ('xattention', 'sparge', 'minference', 'flexprefill')


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, obj):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.part')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')
    temp.replace(path)


def append_json(name, row):
    with (DIRECTORY / name).open('a') as f:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')


def write_rows(name, rows):
    if name not in WRITERS:
        path = DIRECTORY / name
        assert not path.exists(), ('refuse to overwrite earlier statistics', path)
        handle = path.open('w', newline='')
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        WRITERS[name] = (handle, writer)
    handle, writer = WRITERS[name]
    writer.writerows(rows)
    handle.flush()


def progress(status, **extra):
    atomic_json(DIRECTORY / 'PROGRESS.json', dict(status=status, utc=now(),
        completed_positions=len(COMPLETED), expected_positions=CONTRACT['expected_statistical_positions'],
        completed_masks=4 * len(COMPLETED), current=dict(CONTEXT), **extra))


def set_step(step, timestep, scheduler):
    assert len(scheduler.timesteps) == CONTRACT['denoise_steps'] == 40
    CONTEXT.clear()
    CONTEXT.update(step_index=int(step), step_label=int(step) + 1,
                   timestep=float(timestep.item()), cfg_branch=None)
    sigmas = getattr(scheduler, 'sigmas', None)
    if sigmas is not None:
        CONTEXT['sigma'] = float(sigmas[step].item())
    append_json('STEP_START.jsonl', dict(**CONTEXT, utc=now()))
    print('[CENSUS_STEP]', step + 1, '/', CONTRACT['run_steps'], flush=True)


def start_forward(model, branch):
    assert branch in ('positive', 'negative')
    assert len(model.blocks) == CONTRACT['layers']
    CONTEXT['cfg_branch'] = branch
    for layer, item in enumerate(model.blocks):
        item.attn1._qkv_capture_layer = layer


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    sys.modules[name] = obj
    spec.loader.exec_module(obj)
    return obj


def load_selectors():
    if SELECTORS:
        return
    source = Path(__file__).parent / 'official_xattention'
    utils = module('census_x_utils', source / 'utils.py')
    kernels = module('census_x_kernels', source / 'kernels.py')
    path = source / 'Xattention.py'
    fn = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == 'xattn_estimate')
    ns = {'torch': torch, 'math': math, 'F': F, **vars(utils)}
    ns.update({n: getattr(kernels, n) for n in ('flat_group_gemm', 'flat_group_gemm_fuse_reshape', 'softmax_fuse_block_sum')})
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), 'exec'), ns)
    snapshot = DIRECTORY / 'source_snapshot'
    SELECTORS.update(xattention=ns['xattn_estimate'],
        sparge=module('census_sparge', snapshot / 'sparge_utils_b128_safe.py'),
        minference=module('census_mi', snapshot / 'selector.py'),
        flexprefill=module('census_flex', snapshot / 'flexprefill_noncausal_selector.py'))
    profile = torch.load(snapshot / 'wan_saved_state_dict_frame401.rank0.pt', map_location='cpu', weights_only=False)
    SELECTORS['profile'] = profile['transformers']['transformer']['autotune_params']
    assert len(SELECTORS['profile']) == CONTRACT['layers']


@torch.inference_mode()
def build_mask(q, k, family='xattention', layer=None):
    load_selectors()
    heads, length = q.shape[2], q.shape[1]
    columns = math.ceil(length / 128)
    mask = torch.zeros((heads, columns, columns), dtype=torch.bool, device=q.device)
    diagonal = torch.arange(columns, device=q.device)
    if family in ('xattention', 'sparge'):
        qb, kb = q.transpose(1, 2), k.transpose(1, 2)
        if family == 'sparge':
            profile = SELECTORS['profile'][layer]
            sim = torch.as_tensor(profile['simthreshd1'], device=q.device)
            cdf = torch.as_tensor(profile['cdfthreshd'], device=q.device)
            assert sim.numel() == cdf.numel() == heads
        for first in range(0, heads, 4):
            qq, kk = qb[:, first:first + 4].contiguous(), kb[:, first:first + 4].contiguous()
            if family == 'xattention':
                scores, selected = SELECTORS[family](qq, kk, block_size=128, stride=8,
                    threshold=.7, norm=1, chunk_size=4096, use_triton=True, causal=False,
                    kdb=1, keep_sink=False, keep_recent=False)
                part = selected[0, :, :columns, :columns].bool()
                mask[first:first + 4].copy_(part)
                del scores, selected, part
            else:
                part = SELECTORS[family].get_block_map_meansim(qq, kk, is_causal=False,
                    BLKQ=128, BLKK=128, simthreshd1=sim[first:first + 4],
                    cdfthreshd=cdf[first:first + 4], topk=None, return_lut=False, attention_sink=True)[0]
                mask[first:first + 4].copy_(part.bool())
                del part
            del qq, kk
    elif family == 'minference':
        del mask
        mask, _ = SELECTORS[family].build_mask(q.transpose(1, 2), k.transpose(1, 2), top_k=2400)
    else:
        ids = SELECTORS[family].select_noncausal_flexprefill_blocks(q, k,
            gamma=.7, tau=.2, min_budget=16, max_budget=None)[0]
        for head, selected in enumerate(ids):
            mask[head].view(-1)[selected] = True
        del ids
    mask[:, diagonal, diagonal] = True
    return mask.contiguous()


def qk_probe(q, k):
    ids = torch.linspace(0, q.shape[1] - 1, 16, device=q.device).long()
    result = {}
    for name, tensor in (('q', q), ('k', k)):
        sample = tensor.index_select(1, ids).cpu().contiguous()
        assert bool(torch.isfinite(sample).all())
        result[name] = sample.view(torch.uint16).numpy().tobytes()
    return result


def tensor_version(tensor):
    try:
        return tensor._version
    except RuntimeError:
        return None  # Inference tensors do not expose a mutation version counter.


def record_mask(mask, family, layer, duration, verify=False):
    cfg = CONTRACT
    metric, tail, total_nnz, kv_bytes = gpu_metrics(mask, cfg['logical_length'],
        wave_rows=cfg['wave_rows'], dim=cfg['head_dim'], l2_bytes=cfg['physical_L2_bytes'])
    if verify:
        raw = mask.cpu().numpy()
        independent = cpu_metrics(raw, cfg['logical_length'], wave_rows=cfg['wave_rows'],
                                  dim=cfg['head_dim'], l2_bytes=cfg['physical_L2_bytes'])
        for actual, reference in ((metric, independent[0]), (tail, independent[1])):
            for key in actual:
                np.testing.assert_array_equal(actual[key], reference[key])
        np.testing.assert_array_equal(total_nnz, independent[2])
        append_json('ONLINE_METRIC_CHECKS.jsonl', dict(step_index=CONTEXT['step_index'],
            layer=layer, method=family, status='PASS', independent_CPU_reduction=True,
            mask_saved=False, utc=now()))
        del raw
    heads, waves = metric['kv_ratio'].shape
    assert heads == cfg['heads'] and waves == cfg['full_waves_per_head']
    common = dict(step_index=CONTEXT['step_index'], step_label=CONTEXT['step_label'],
                  layer=layer, method=family, cfg_branch='positive')
    rows, head_rows, tail_rows = [], [], []
    for head in range(heads):
        for wave in range(waves):
            row = dict(**common, head=head, wave=wave, rows=cfg['wave_rows'], full_wave=True)
            row.update({key: value[head, wave].item() for key, value in metric.items()})
            rows.append(row)
        head_rows.append(dict(**common, head=head, waves=waves,
            nnz=int(total_nnz[head]), density_pct=float(total_nnz[head] / mask.shape[1] ** 2 * 100),
            kv_ratio=float(np.median(metric['kv_ratio'][head])),
            nnz_max_over_mean=float(np.median(metric['nnz_max_over_mean'][head]))))
        tail_row = dict(**common, head=head, wave=waves, rows=mask.shape[1] - waves * cfg['wave_rows'],
                        full_wave=False, partial_query_tokens=cfg['logical_length'] % 128)
        tail_row.update({key: value[head].item() for key, value in tail.items()})
        tail_rows.append(tail_row)
    write_rows('WAVE_METRICS.csv', rows)
    write_rows('HEAD_MEDIANS_AUXILIARY.csv', head_rows)
    write_rows('TAIL_WAVE_METRICS.csv', tail_rows)
    summary = dict(**common, utc=now(), fresh_selector=True, mask_saved=False,
        masks=1, heads=heads, complete_waves=heads * waves, full_KV_bytes=int(kv_bytes.sum()),
        NNZ=int(total_nnz.sum()), density_pct=float(total_nnz.sum() / mask.numel() * 100),
        full_KV_wave_pct=float((metric['union_blocks'] == mask.shape[2]).mean() * 100),
        kv_ratio_median=float(np.median(metric['kv_ratio'])),
        nnz_max_over_mean_median=float(np.median(metric['nnz_max_over_mean'])),
        selector_wall_seconds=duration, statistics_are_not_performance_measurement=True)
    write_rows('METHOD_LAYER_STEP_SUMMARY.csv', [summary])


@torch.inference_mode()
def sparse_attention(q, k, v, mask):
    qlen = q.shape[1]
    if qlen % 128:
        q = F.pad(q, (0, 0, 0, 0, 0, (-qlen) % 128))
    heads, _, columns = mask.shape
    priority = torch.arange(columns - 1, -1, -1, device=mask.device,
                            dtype=torch.int32)[None].expand(heads, -1).contiguous()
    md = compact_metadata(mask, priority)
    output = fa._flash_attn_fwd(q.contiguous(), k.contiguous(), v.contiguous(),
        causal=False, tile_mn=(128, 128), num_splits=1,
        block_sparse_tensors=md, return_lse=False)[0]
    return output[:, :qlen]


@torch.inference_mode()
def attention(module, q, k, v, attn_metadata=None):
    layer = getattr(module, '_qkv_capture_layer', None)
    step, branch = CONTEXT['step_index'], CONTEXT['cfg_branch']
    key = (step, layer, branch)
    assert key not in SEEN and layer is not None and 0 <= layer < CONTRACT['layers']
    assert attn_metadata is None or getattr(attn_metadata, 'attn_mask', None) is None
    expected = (1, CONTRACT['logical_length'], CONTRACT['heads'], CONTRACT['head_dim'])
    assert tuple(q.shape) == tuple(k.shape) == tuple(v.shape) == expected
    assert q.dtype == k.dtype == v.dtype == torch.bfloat16
    torch.cuda.synchronize()
    begin = time.monotonic()
    mask = build_mask(q, k)
    torch.cuda.synchronize()
    x_seconds = time.monotonic() - begin
    if branch == 'positive':
        progress('running', layer=layer, method='xattention')
        before = qk_probe(q, k)
        versions = (tensor_version(q), tensor_version(k))
        verify = step == 0 and layer == 0
        record_mask(mask, 'xattention', layer, x_seconds, verify=verify)
        for family in FAMILIES[1:]:
            progress('running', layer=layer, method=family)
            torch.cuda.synchronize()
            begin = time.monotonic()
            extra_mask = build_mask(q, k, family=family, layer=layer)
            torch.cuda.synchronize()
            record_mask(extra_mask, family, layer, time.monotonic() - begin, verify=verify)
            del extra_mask
        assert versions == (tensor_version(q), tensor_version(k)), 'selector mutated shared Q/K'
        assert before == qk_probe(q, k), 'selector changed sampled Q/K values'
        append_json('POSITION_PROVENANCE.jsonl', dict(**CONTEXT, layer=layer, utc=now(),
            same_QK_objects_for_all_selectors=True,
            QK_mutation_version_available=all(v is not None for v in versions),
            fresh_masks=4, mask_saved=False, QKV_saved=False))
        COMPLETED.add((step, layer))
        progress('running', layer=layer, method='all_four_done')
        print('[CENSUS_POSITION]', step + 1, layer, len(COMPLETED), '/', CONTRACT['expected_statistical_positions'], flush=True)
    output = sparse_attention(q, k, v, mask)
    SEEN.add(key)
    return output


def step_done(step):
    expected = {(step, layer, branch) for layer in range(CONTRACT['layers']) for branch in ('positive', 'negative')}
    assert {key for key in SEEN if key[0] == step} == expected
    assert {(step, layer) for layer in range(CONTRACT['layers'])} <= COMPLETED
    append_json('STEP_COMPLETE.jsonl', dict(step_index=step, step_label=step + 1, utc=now(),
        positions=CONTRACT['layers'], fresh_masks=4 * CONTRACT['layers'],
        complete_wave_observations=4 * CONTRACT['layers'] * CONTRACT['heads'] * CONTRACT['full_waves_per_head']))
    progress('step_complete', completed_steps=step + 1)


def finish():
    expected = {(step, layer) for step in CONTRACT['statistics_steps'] for layer in CONTRACT['statistics_layers']}
    assert COMPLETED == expected
    assert len(SEEN) == CONTRACT['run_steps'] * CONTRACT['layers'] * 2
    for handle, _ in WRITERS.values():
        handle.close()
    atomic_json(DIRECTORY / 'RUNTIME_COMPLETE.json', dict(status='PASS', utc=now(),
        completed_steps=CONTRACT['run_steps'], statistical_positions=len(COMPLETED),
        fresh_masks=4 * len(COMPLETED), actual_generation_attention_calls=len(SEEN),
        expected_complete_wave_observations=CONTRACT['expected_wave_observations'],
        diagnostic_wall_seconds=time.monotonic() - STARTED, no_QKV_or_mask_dump=True))
    progress('statistics_complete', completed_steps=CONTRACT['run_steps'])
