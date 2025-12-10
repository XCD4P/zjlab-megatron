# megatron/utils/dist_helper.py
import torch.distributed as dist
from typing import Optional

_GLOO_GROUP: Optional[dist.ProcessGroup] = None

def init_gloo_group():
    global _GLOO_GROUP
    if _GLOO_GROUP is None:
        # 必须在 init_process_group 之后调用
        _GLOO_GROUP = dist.new_group(backend="gloo")

def get_gloo_group() -> dist.ProcessGroup:
    global _GLOO_GROUP
    if _GLOO_GROUP is None:
        raise RuntimeError("Gloo group not initialized. Call init_gloo_group() after dist.init_process_group().")
    return _GLOO_GROUP
