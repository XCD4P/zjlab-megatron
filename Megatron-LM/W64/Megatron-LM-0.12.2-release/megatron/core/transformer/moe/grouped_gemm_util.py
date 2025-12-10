# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

try:
    import grouped_gemm
except ImportError:
    grouped_gemm = None

try:
    from apex import grouped_gemm as apex_grouped_gemm
except ImportError:
    apex_grouped_gemm = None


def grouped_gemm_is_available():
    """Check if grouped_gemm is available."""
    return grouped_gemm is not None or apex_grouped_gemm is not None


def assert_grouped_gemm_is_available():
    """Assert that grouped_gemm is available."""
    assert grouped_gemm_is_available(), (
        "Grouped GEMM is not available. Please run "
        "`pip install git+https://github.com/fanshiqing/grouped_gemm@v1.1.4`."
    )


#ops = grouped_gemm.ops if grouped_gemm_is_available() else None
if apex_grouped_gemm is not None:
    ops = apex_grouped_gemm
elif grouped_gemm is not None:
    ops = grouped_gemm.ops
else:
    ops = None
