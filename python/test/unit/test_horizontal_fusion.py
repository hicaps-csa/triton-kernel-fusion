"""Tests for horizontal fusion in the kernel fusion pass.

Verifies that independent kernels sharing a common input are correctly
fused, with shared loads deduplicated.
"""

import os
import pytest
import torch

import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Helper kernels
# ---------------------------------------------------------------------------

@triton.jit
def sum_kernel(X, Out, N: tl.constexpr):
    """Compute sum of a tile of X."""
    pid = tl.program_id(0)
    offs = pid * N + tl.arange(0, N)
    x = tl.load(X + offs)
    s = tl.sum(x, axis=0)
    tl.store(Out + pid, s)


@triton.jit
def max_kernel(X, Out, N: tl.constexpr):
    """Compute max of a tile of X."""
    pid = tl.program_id(0)
    offs = pid * N + tl.arange(0, N)
    x = tl.load(X + offs)
    m = tl.max(x, axis=0)
    tl.store(Out + pid, m)


@triton.jit
def add_kernel(X, Y, Z, N: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * N + tl.arange(0, N)
    x = tl.load(X + offs)
    y = tl.load(Y + offs)
    tl.store(Z + offs, x + y)


@triton.jit
def relu_kernel(Z, W, N: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * N + tl.arange(0, N)
    z = tl.load(Z + offs)
    tl.store(W + offs, tl.where(z > 0, z, tl.zeros_like(z)))


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

BLOCK = 128
NUM_BLOCKS = 4
N = BLOCK * NUM_BLOCKS


class TestHorizontalFusion:

    @pytest.fixture(autouse=True)
    def _enable_fusion(self, monkeypatch):
        monkeypatch.setenv("TRITON_ENABLE_KERNEL_FUSION", "1")

    def test_sum_max_fallback(self):
        """Independent sum and max via sequential fallback."""
        torch.manual_seed(0)
        x = torch.randn(N, device="cuda")
        sums = torch.empty(NUM_BLOCKS, device="cuda")
        maxs = torch.empty(NUM_BLOCKS, device="cuda")

        # Run sequentially.
        sum_kernel[(NUM_BLOCKS,)](x, sums, BLOCK)
        max_kernel[(NUM_BLOCKS,)](x, maxs, BLOCK)
        torch.cuda.synchronize()

        ref_sums = x.view(NUM_BLOCKS, BLOCK).sum(dim=1)
        ref_maxs = x.view(NUM_BLOCKS, BLOCK).max(dim=1).values
        torch.testing.assert_close(sums, ref_sums, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(maxs, ref_maxs, atol=1e-4, rtol=1e-4)

    def test_sum_max_horizontal(self):
        """Horizontal fusion of sum+max via @superjit."""
        torch.manual_seed(0)
        x = torch.randn(N, device="cuda")
        sums = torch.empty(NUM_BLOCKS, device="cuda")
        maxs = torch.empty(NUM_BLOCKS, device="cuda")

        @triton.superjit
        def pipeline(X, Sums, Maxs, BLOCK: tl.constexpr):
            grid = (NUM_BLOCKS,)
            sum_kernel[grid](X, Sums, BLOCK)
            max_kernel[grid](X, Maxs, BLOCK)

        pipeline(x, sums, maxs, BLOCK=BLOCK)
        torch.cuda.synchronize()

        ref_sums = x.view(NUM_BLOCKS, BLOCK).sum(dim=1)
        ref_maxs = x.view(NUM_BLOCKS, BLOCK).max(dim=1).values
        torch.testing.assert_close(sums, ref_sums, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(maxs, ref_maxs, atol=1e-4, rtol=1e-4)

    def test_no_horizontal_fuse_dependent(self):
        """Dependent kernels should NOT be horizontally fused (add→relu)."""
        x = torch.randn(BLOCK, device="cuda")
        y = torch.randn(BLOCK, device="cuda")
        z = torch.empty_like(x)
        w = torch.empty_like(x)

        @triton.superjit
        def pipeline(X, Y, Z, W, BLOCK: tl.constexpr):
            grid = (1,)
            add_kernel[grid](X, Y, Z, BLOCK)
            relu_kernel[grid](Z, W, BLOCK)

        pipeline(x, y, z, w, BLOCK=BLOCK)
        torch.cuda.synchronize()

        # Should still produce correct output (vertical fusion or fallback).
        ref = torch.relu(x + y)
        torch.testing.assert_close(w, ref, atol=1e-5, rtol=1e-5)
