"""Preserve actual full video frames before lossy codec/export.

Floating tensor outputs use the existing CLI's [-1,1] normalization. Float
NumPy outputs are already postprocessed [0,1]; PIL/integer inputs divide by255.
"""
from pathlib import Path
import json
import numpy as np
import torch


def unwrap(value):
    audio=None
    # Follow the concrete output/container formats supported by the CLI.
    for _ in range(12):
        if hasattr(value,'images'):
            metadata=getattr(value,'multimodal_output',None)
            if metadata and metadata.get('audio') is not None:
                audio=metadata['audio']
            inner=getattr(value,'request_output',None)
            if getattr(value,'is_pipeline_output',False) and inner is not None:
                value=inner
            else:
                value=value.images
        elif isinstance(value,dict):
            if value.get('audio') is not None:audio=value['audio']
            frames=value.get('frames')
            if frames is None:frames=value.get('video')
            assert frames is not None,'Missing video in output dictionary'
            value=frames
        elif isinstance(value,tuple) and len(value)==2:
            value,audio=value
        elif isinstance(value,list) and len(value)==1:
            value=value[0]
        elif isinstance(value,list) and value and hasattr(value[0],'images'):
            assert len(value)==1,'One request per generation'
            value=value[0]
        else:
            return value,audio
    raise ValueError('Unexpected recursive output container')


def frame(value):
    if isinstance(value,torch.Tensor):
        value=value.detach().cpu()
        if value.ndim==4 and value.shape[0]==1:value=value[0]
        if value.ndim==3 and value.shape[0] in [3,4]:value=value.permute(1,2,0)
        if value.is_floating_point():value=value.clamp(-1,1)*.5+.5
        else:value=value.float()/255
        return value.float().numpy()
    value=np.asarray(value)
    if value.ndim==4 and value.shape[0]==1:value=value[0]
    if np.issubdtype(value.dtype,np.integer):value=value.astype(np.float32)/255
    return value


def normalized(value):
    if isinstance(value,torch.Tensor):
        value=value.detach().cpu()
        if value.ndim==5:
            value=value[0]
            if value.shape[0] in [3,4]:value=value.permute(1,2,3,0)
        elif value.ndim==4 and value.shape[0] in [3,4]:value=value.permute(1,2,3,0)
        if value.is_floating_point():value=value.clamp(-1,1)*.5+.5
        else:value=value.float()/255
        return np.ascontiguousarray(value.float().numpy())
    if isinstance(value,list):
        value=np.stack([frame(x) for x in value])
    else:
        value=np.asarray(value)
        if value.ndim==5:value=value[0]
        if value.ndim==3:value=value[None]
        if np.issubdtype(value.dtype,np.integer):value=value.astype(np.float32)/255
    return np.ascontiguousarray(value,dtype=np.float32)


def export_result(outputs,dest,expected_frames):
    dest=Path(dest)
    value,audio=unwrap(outputs)
    rgb=normalized(value)
    assert rgb.ndim==4 and rgb.shape[0]==expected_frames and rgb.shape[3]==3,rgb.shape
    assert np.isfinite(rgb).all() and rgb.min()>=0 and rgb.max()<=1
    dest.mkdir(exist_ok=True)
    with (dest/'frames_float.npz').open('xb') as f:
        np.savez_compressed(f,rgb=rgb)
    result=dict(status='full_frames_preserved',shape=list(rgb.shape),dtype=str(rgb.dtype),
        range=[float(rgb.min()),float(rgb.max())],codec_applied=False,
        normalized_boundary='Existing CLI tensor[-1,1], NumPy[0,1], PIL/integer255 conventions',
        metric_input='Lossless pre-codec normalized RGB; no temporal/spatial truncation')
    if audio is not None:
        if isinstance(audio,torch.Tensor):audio=audio.detach().cpu().float().numpy()
        if isinstance(audio,list):audio=audio[0]
        audio=np.ascontiguousarray(np.asarray(audio,dtype=np.float32))
        with (dest/'audio_float.npz').open('xb') as f:np.savez_compressed(f,audio=audio)
        result.update(audio_shape=list(audio.shape))
    (dest/'EXPORT.json').write_text(json.dumps(result,indent=2)+'\n')
    print('QUALITY_FULL_FRAMES',dest.name,result['shape'],flush=True)


def verify_cpu():
    from PIL import Image
    # Independent prescribed RGB levels and three actual container/layout forms.
    raw=np.zeros((2,4,6,3),dtype=np.uint8)
    raw[...,0]=128;raw[...,1]=255
    expected=raw.astype(np.float32)/255
    pil=[Image.fromarray(x) for x in raw]
    assert np.array_equal(normalized(pil),expected)
    assert np.array_equal(normalized(raw[None]),expected)
    tensor=torch.from_numpy(expected*2-1).permute(3,0,1,2)[None]
    assert np.allclose(normalized(tensor),expected,atol=1e-7,rtol=0)
    audio=np.zeros(80,dtype=np.float32)
    nested=type('Output',(),dict(images=[(raw[None],audio)],multimodal_output=None,request_output=None,is_pipeline_output=False))()
    video,sound=unwrap([nested])
    assert np.array_equal(normalized(video),expected) and sound is audio
    # NumPy floating frames are already postprocessed; no second affine mapping.
    assert np.array_equal(normalized(expected),expected)
    return dict(status='CPU_frame_boundary_verified',PIL_integer_and_float_numpy=True,
        tensor_BCFHW_layout=True,no_second_numpy_normalization=True,tuple_audio_preserved=True,
        actual_generator_output_validation=False)


if __name__=='__main__':print(json.dumps(verify_cpu()))
