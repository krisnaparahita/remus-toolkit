"""Compatibility shims for the PyTorch build of the JupyterHub image.

The Hub's NVIDIA NGC 24.12 image ships PyTorch ``2.6.0a0`` (a pre-release). transformers 5.x treats any 2.6 build as
"torch >= 2.6" and imports ``TransformGetItemToIndex`` from ``torch._dynamo._trace_wrapped_higher_order_op``, a class
the pre-release does not have. transformers only enters it when a mask is built with ``use_vmap=True`` (custom mask
patterns); the default path never does. The shim adds the class with the behaviour of the PyTorch 2.6 release
(turn ``tensor[index_tensor]`` into ``aten.index`` inside the mode) only when it is missing, so a complete PyTorch
is never changed. It must run before transformers builds a model; ``remus/__init__.py`` applies it on import.
"""

from __future__ import annotations


def apply_torch_compat() -> list[str]:
    """Add missing PyTorch symbols that transformers 5.x expects. Returns the names that were added."""
    added: list[str] = []
    try:
        import torch
        import torch._dynamo._trace_wrapped_higher_order_op as wrapped_ops
    except Exception:  # noqa: BLE001 -- no torch (e.g. a CPU-only analysis machine): nothing to patch
        return added
    if not hasattr(wrapped_ops, "TransformGetItemToIndex"):
        import torch.utils._pytree as pytree
        from torch.overrides import TorchFunctionMode

        class TransformGetItemToIndex(TorchFunctionMode):
            """Same behaviour as in PyTorch 2.6: index with tensors through aten.index inside the mode."""

            def __torch_function__(self, func, types, args=(), kwargs=None):
                if func is torch.Tensor.__getitem__:
                    index_args = pytree.tree_leaves(args[1])
                    if all(isinstance(item, torch.Tensor) for item in index_args):
                        return torch.ops.aten.index(args[0], index_args)
                return func(*args, **(kwargs or {}))

        wrapped_ops.TransformGetItemToIndex = TransformGetItemToIndex
        added.append("torch._dynamo._trace_wrapped_higher_order_op.TransformGetItemToIndex")
    if added:
        print(f"remus.torch_compat: added {added} for PyTorch {torch.__version__}")
    return added
