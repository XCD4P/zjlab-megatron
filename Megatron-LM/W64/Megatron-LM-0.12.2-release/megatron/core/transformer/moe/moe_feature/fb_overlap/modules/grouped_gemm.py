import torch
try:
    from apex.grouped_gemm import grouped_gemm_cuda
except:
    from grouped_gemm import backend as grouped_gemm_cuda

    
# define gmm backend op
def _allocate_output(a, b, group_list, trans_a, trans_b):
    assert not (trans_a and trans_b)
    assert group_list.ndim == 1, "Expected 1d tensor for group_list"
    assert a.ndim == 2, "Expected 2d tensor for 'a'"
    assert b.ndim == (2 if trans_a else 3)

    shape = (
        (group_list.shape[0], a.shape[1], b.shape[1])
        if trans_a else
        (a.shape[0], (b.shape[1] if trans_b else b.shape[2]))
    )
    return torch.empty(*shape, device=a.device, dtype=a.dtype)
  
def _gmm(a, b, group_list, trans_a=False, trans_b=False, c=None):
    if c is None:
        c = _allocate_output(a, b, group_list, trans_a, trans_b)
    grouped_gemm_cuda.gmm(a, b, c, group_list, trans_a, trans_b)
    return c

def gmm(a, b, group_list, trans_a=False, trans_b=False, c=None):
    return _gmm(a, b, group_list, trans_a, trans_b, c)