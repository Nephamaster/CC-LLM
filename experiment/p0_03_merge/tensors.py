"""Compare a CPU in-memory fresh merge with published safetensors, one tensor at a time."""
import json
from pathlib import Path


class UnsupportedWeightsFormat(ValueError):
    pass


def published_tensors(path):
    from safetensors import safe_open
    path=Path(path)
    index=path/'model.safetensors.index.json'
    # Match HF's local-file precedence when an old index coexists with a single file.
    if (path/'model.safetensors').is_file():
        mapping=None;files=['model.safetensors']
    elif index.exists():
        mapping=json.loads(index.read_text())['weight_map']
        files=sorted(set(mapping.values()))
    else:
        raise UnsupportedWeightsFormat('tensor audit requires model.safetensors or its shard index; model probes may still use supported HF formats')
    if any(not (path/f).is_file() for f in files):
        raise FileNotFoundError('published index refers to an unavailable tensor shard')
    seen=set()
    for file in files:
        with safe_open(path/file,framework='pt',device='cpu') as handle:
            keys=[k for k in handle.keys() if mapping is None or mapping.get(k)==file]
            for key in keys:
                if key in seen:raise ValueError(f'duplicate serialized key: {key}')
                seen.add(key)
                yield key,handle.get_tensor(key)
    if mapping is not None and seen!=set(mapping):raise ValueError('published index contains missing tensors')


def compare_weights(model, published, chunk=1_000_000):
    import torch
    state=model.state_dict()
    if any(v.device.type!='cpu' for v in state.values()):raise ValueError('fresh merge tensor audit must run on CPU')
    aliases={}
    for key,value in state.items():
        signature=(value.data_ptr(),value.storage_offset(),tuple(value.shape),str(value.dtype)) if value.numel() else ('empty',key)
        aliases.setdefault(signature,[]).append(key)
    seen=set();different=[];unexpected=[];dtype_changes=[];elements=0;max_error=0.
    for key,value in published_tensors(published):
        seen.add(key)
        if key not in state:
            unexpected.append(key);continue
        ref=state[key]
        if ref.shape!=value.shape:
            different.append({'key':key,'shape_reference':list(ref.shape),'shape_published':list(value.shape)});continue
        if ref.dtype!=value.dtype:dtype_changes.append({'key':key,'reference':str(ref.dtype),'published':str(value.dtype)})
        # A save-time dtype conversion is reported separately; never called bitwise identity across dtypes.
        a,b=ref.reshape(-1),value.reshape(-1)
        count=0;maximum=0.;squared=0.
        for start in range(0,a.numel(),chunk):
            x,y=a[start:start+chunk].to(b.dtype),b[start:start+chunk]
            if torch.equal(x,y):continue
            diff=x.double()-y.double()
            if not torch.isfinite(diff).all():raise ValueError(f'non-finite tensor difference: {key}')
            count+=int(x.ne(y).sum());maximum=max(maximum,float(diff.abs().max()));squared+=float(diff.square().sum())
        elements+=a.numel();max_error=max(max_error,maximum)
        if count:different.append({'key':key,'different_elements':count,'elements':a.numel(),
                                   'max_abs_error':maximum,'rms_error':(squared/max(a.numel(),1))**.5})
    missing=set(state)-seen
    allowed={}
    for group in aliases.values():
        saved=sorted(set(group)&seen)
        if saved:
            for key in set(group)&missing:allowed[key]=saved[0]
    unresolved=sorted(missing-set(allowed))
    return {'scope':'fresh CPU merge cast to each published storage dtype; streaming serialized tensors',
            'serialized_tensors':len(seen),'reference_state_keys':len(state),'compared_elements':elements,
            'omitted_tied_aliases':allowed,'missing_keys':unresolved,'unexpected_keys':unexpected,
            'dtype_differences':dtype_changes,'different_tensors':different,'max_abs_error':max_error,
            'all_equal_after_storage_cast':not (different or unresolved or unexpected),
            'values_and_dtypes_equal':not (different or unresolved or unexpected or dtype_changes),
            'note':'a difference alone does not identify wrong export; historical merge dtype/runtime may differ'}
