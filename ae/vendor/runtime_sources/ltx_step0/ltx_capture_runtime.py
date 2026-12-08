"""Same-call LTX video self-attention capture in an isolated source snapshot."""
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import torch

DIRECTORY = Path(os.environ['LTX_CAPTURE_DIR'])
CONTRACT = json.loads((DIRECTORY / 'contract.json').read_text())
CONTEXT = {}
COMPLETED = set()


def save(path, value):
    temporary = path.with_suffix('.part')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def set_step(step, timestep, scheduler, transformer, cfg):
    assert len(transformer.transformer_blocks) == CONTRACT['layers']
    assert scheduler.num_inference_steps == CONTRACT['denoise_steps'] == 40
    if step == 0:
        save(DIRECTORY / 'SCHEDULE.json', dict(schedule_steps=40, executed_schedule='step0_of_original40', timesteps=scheduler.timesteps.cpu().tolist(), sigmas=scheduler.sigmas.cpu().tolist(), scheduler_class=type(scheduler).__name__, config=dict(scheduler.config)))
    CONTEXT.clear()
    CONTEXT.update(step=int(step), timestep=float(timestep.item()),
                   sigma=float(scheduler.sigmas[step].item()), cfg=bool(cfg))
    for layer, block in enumerate(transformer.transformer_blocks):
        block.attn1._ltx_capture_video_layer = layer
    with (DIRECTORY / 'steps.jsonl').open('a') as handle:
        handle.write(json.dumps({**CONTEXT, 'utc': datetime.now(timezone.utc).isoformat()}) + '\n')
    print('[LTX_CAPTURE_STEP]', json.dumps(CONTEXT), flush=True)


def write_tensor(tensor_blhd, path):
    tensor = tensor_blhd.transpose(1, 2)
    assert tensor.dtype == torch.bfloat16
    temporary = path.with_suffix('.raw.part')
    with temporary.open('wb', buffering=16 * 1024 * 1024) as handle:
        for head in range(tensor.shape[1]):
            for start in range(0, tensor.shape[2], 65536):
                chunk = tensor[0, head, start:start + 65536].detach().cpu().contiguous()
                assert bool(torch.isfinite(chunk).all()), str(path)
                payload = memoryview(chunk.view(torch.uint16).numpy())
                handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    assert temporary.stat().st_size == tensor.numel() * 2
    temporary.replace(path)
    disk = torch.from_file(str(path), shared=False, size=tensor.numel(), dtype=torch.bfloat16).reshape(tensor.shape)
    indices = torch.linspace(0, tensor.shape[2] - 1, 16, device=tensor.device).long()
    assert torch.equal(tensor.index_select(2, indices).cpu(), disk.index_select(2, indices.cpu()))
    return dict(path=str(path), shape=list(tensor.shape), dtype='bfloat16', layout='BHLD',
                bytes=path.stat().st_size, finite=True, live_disk_equal=True)


def before_attention(attn, q, k, v):
    layer = getattr(attn, '_ltx_capture_video_layer', None)
    step = CONTEXT.get('step')
    if layer not in CONTRACT['capture_layers'] or step not in CONTRACT['capture_steps']:
        return None
    identity = (step, layer)
    assert identity not in COMPLETED, f'duplicate {identity}'
    expected_batch = 2 if CONTEXT['cfg'] else 1
    expected = (expected_batch, CONTRACT['logical_length'], CONTRACT['heads'], CONTRACT['head_dim'])
    assert tuple(q.shape) == tuple(k.shape) == tuple(v.shape) == expected, (q.shape, expected)
    branch = 1 if CONTEXT['cfg'] else 0
    point = DIRECTORY / f'step{step:02d}_layer{layer:02d}_positive'
    point.mkdir(exist_ok=False)
    metadata = dict(**CONTEXT, layer=layer, branch='positive', batch_index=branch,
                    attention_kind='video_self_attention', module=f'transformer_blocks.{layer}.attn1',
                    logical_length=CONTRACT['logical_length'], model=CONTRACT['model'],
                    frames=CONTRACT['frames'], height=CONTRACT['height'], width=CONTRACT['width'], seed=CONTRACT['seed'], prompt=CONTRACT['prompt'], guidance_scale=CONTRACT['guidance_scale'],
                    trajectory=CONTRACT['trajectory'], capture_position=CONTRACT['capture_position'],
                    tensors={})
    print('[LTX_CAPTURE_BEGIN]', point.name, flush=True)
    for name, tensor in [('q', q), ('k', k), ('v', v)]:
        metadata['tensors'][name] = write_tensor(tensor[branch:branch + 1], point / f'{name}.raw')
    indices = torch.linspace(0, q.shape[1] - 1, CONTRACT['output_probe_queries'], device=q.device).long()
    save(point / 'metadata.pending.json', metadata)
    return point, metadata, indices, identity, branch


def after_attention(ticket, output):
    if ticket is None:
        return
    point, metadata, indices, identity, branch = ticket
    probe = output[branch:branch + 1].index_select(1, indices).detach().cpu().contiguous()
    assert bool(torch.isfinite(probe).all())
    torch.save(dict(query_indices=indices.cpu(), output_blhd=probe,
                    scope='Dense online video self-attention output before gating and projection'),
               point / 'online_output_probe.pt')
    metadata.update(status='captured')
    save(point / 'metadata.json', metadata)
    (point / 'metadata.pending.json').unlink()
    COMPLETED.add(identity)
    save(DIRECTORY / 'capture_progress.json', dict(status='capturing', completed=len(COMPLETED),
         expected=CONTRACT['expected_points'], points=sorted(COMPLETED)))
    print('[LTX_CAPTURE_DONE]', point.name, flush=True)


def finish():
    expected = {(s, l) for s in CONTRACT['capture_steps'] for l in CONTRACT['capture_layers']}
    assert COMPLETED == expected, (COMPLETED, expected)
    save(DIRECTORY / 'capture_progress.json', dict(status='complete', completed=len(COMPLETED),
         expected=len(expected), points=sorted(COMPLETED)))
    print('[LTX_CAPTURE_COMPLETE]', len(COMPLETED), flush=True)
