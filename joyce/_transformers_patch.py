"""Workaround for transformers v5 bug #43032.

4-bit loading OOMs on small GPUs because ``core_model_loading.spawn_materialize``
materializes weights in bf16 on the *target* device (the GPU) before quantizing.
On an 8GB card this blows up before bitsandbytes ever gets to shrink the tensors.

The patch forces materialization onto the CPU; bitsandbytes then places the
quantized 4-bit result on the GPU. This is the single source of truth for the
patch -- both the training entry point (``joyce.train.run``) and the inference
harness (``joyce.inference.harness``) call ``patch_spawn_materialize()`` so the
behaviour can never drift between the two.

It targets a *private* transformers API, so remove it once #43032 is fixed
upstream. ``patch_spawn_materialize`` is idempotent: calling it more than once
(or from both entry points in one process) is a no-op after the first call.
"""

import transformers
import transformers.core_model_loading as _cml

_PATCH_FLAG = "_joyce_spawn_materialize_patched"
# Upstream transformers fixed #43032 and changed spawn_materialize to perform
# final device placement; forcing "cpu" on modern releases strands parameters
# on CPU and breaks CUDA-only causal_conv1d / Gated DeltaNet kernels.
_MAX_AFFECTED_VERSION = (5, 10)


def _version_tuple(version_str: str) -> tuple[int, ...]:
    parts: list[int] = []
    for piece in version_str.split("."):
        digits = "".join(ch for ch in piece if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def patch_spawn_materialize() -> None:
    """Force CPU materialization on affected transformers builds (<5.10). Idempotent."""
    if getattr(_cml, _PATCH_FLAG, False):
        return
    if _version_tuple(getattr(transformers, "__version__", "0.0")) >= _MAX_AFFECTED_VERSION:
        setattr(_cml, _PATCH_FLAG, True)
        return

    _orig = _cml.spawn_materialize

    def _patched(pool, tensor, device, dtype, **kw):
        return _orig(pool, tensor, "cpu", dtype, **kw)

    _cml.spawn_materialize = _patched
    setattr(_cml, _PATCH_FLAG, True)
