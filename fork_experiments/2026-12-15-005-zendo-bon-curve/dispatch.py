"""Dispatch instrumentation from cipher-batch-sweep worker_v2."""
from functools import wraps

def kernel_hooks(torch):
    # Install before constructing modules: Qwen captures these callables in __init__.
    from transformers.models.qwen3_5 import modeling_qwen3_5 as kernels
    calls = {}
    for module, name in [(kernels, n) for n in (
        'chunk_gated_delta_rule', 'fused_recurrent_gated_delta_rule',
        'causal_conv1d_fn', 'causal_conv1d_update', 'torch_causal_conv1d_update')
    ] + [(torch.nn.functional, 'scaled_dot_product_attention'), (torch.nn.functional, 'conv1d')]:
        fn = getattr(module, name, None)
        if fn is None:
            # The pinned environment may use the model-native torch convolution.
            # Record availability rather than claim the optional extension ran.
            calls[name] = None
            continue
        calls[name] = 0
        @wraps(fn)
        def wrapped(*args, _fn=fn, _name=name, **kwargs):
            calls[_name] += 1
            return _fn(*args, **kwargs)
        setattr(module, name, wrapped)
    return calls


def require_dispatch(calls, generation=False):
    names = ['chunk_gated_delta_rule', 'scaled_dot_product_attention']
    if generation:
        names.append('fused_recurrent_gated_delta_rule')
    missing = [name for name in names if not calls.get(name)]
    if not (calls.get('causal_conv1d_fn') or calls.get('conv1d')):
        missing.append('convolution prefill')
    if generation and not (calls.get('causal_conv1d_update') or calls.get('torch_causal_conv1d_update')):
        missing.append('convolution decode')
    if missing:
        raise RuntimeError('Expected kernel dispatch was not observed: ' + ', '.join(missing))
