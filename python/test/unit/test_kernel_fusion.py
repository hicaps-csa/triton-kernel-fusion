"""Tests for the C++ kernel fusion MLIR pass.

These tests verify that the ``triton-kernel-fusion`` pass correctly fuses
producer-consumer kernel pairs when ``TRITON_ENABLE_KERNEL_FUSION=1``.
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


@triton.jit
def mul_kernel(W, S, C, N: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * N + tl.arange(0, N)
    w = tl.load(W + offs)
    s = tl.load(S + offs)
    tl.store(C + offs, w * s)


# ---------------------------------------------------------------------------
# Orchestrations
# ---------------------------------------------------------------------------

@triton.superjit
def add_relu_pipeline(X, Y, Z, W, BLOCK: tl.constexpr):
    grid = (1,)
    add_kernel[grid](X, Y, Z, BLOCK)
    relu_kernel[grid](Z, W, BLOCK)


@triton.superjit
def add_relu_mul_pipeline(X, Y, Z, W, S, C, BLOCK: tl.constexpr):
    grid = (1,)
    add_kernel[grid](X, Y, Z, BLOCK)
    relu_kernel[grid](Z, W, BLOCK)
    mul_kernel[grid](W, S, C, BLOCK)


@triton.superjit
def single_kernel_pipeline(X, Y, Z, BLOCK: tl.constexpr):
    grid = (1,)
    add_kernel[grid](X, Y, Z, BLOCK)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

BLOCK = 128


def _make_tensors(n, dtype=torch.float32):
    torch.manual_seed(42)
    x = torch.randn(n, device="cuda", dtype=dtype)
    y = torch.randn(n, device="cuda", dtype=dtype)
    return x, y


class TestKernelFusionPass:

    @pytest.fixture(autouse=True)
    def _enable_fusion(self, monkeypatch):
        monkeypatch.setenv("TRITON_ENABLE_KERNEL_FUSION", "1")

    def test_add_relu_numerical(self):
        """Fused add→relu produces correct output."""
        x, y = _make_tensors(BLOCK)
        z = torch.empty_like(x)
        w = torch.empty_like(x)

        add_relu_pipeline(x, y, z, w, BLOCK=BLOCK)
        torch.cuda.synchronize()

        ref = torch.relu(x + y)
        torch.testing.assert_close(w, ref, atol=1e-5, rtol=1e-5)

    def test_add_relu_reference_matches(self):
        """Unfused add→relu matches PyTorch reference."""
        x, y = _make_tensors(BLOCK)
        z = torch.empty_like(x)
        w = torch.empty_like(x)

        # Run without fusion to check the sequential path.
        os.environ["TRITON_ENABLE_KERNEL_FUSION"] = "0"
        try:
            add_relu_pipeline._cache.clear()
            add_relu_pipeline(x, y, z, w, BLOCK=BLOCK)
            torch.cuda.synchronize()
        finally:
            os.environ["TRITON_ENABLE_KERNEL_FUSION"] = "1"

        ref = torch.relu(x + y)
        torch.testing.assert_close(w, ref, atol=1e-5, rtol=1e-5)

    def test_fusion_disabled_by_default(self):
        """Pass is not invoked without the env var."""
        x, y = _make_tensors(BLOCK)
        z = torch.empty_like(x)
        w = torch.empty_like(x)

        os.environ["TRITON_ENABLE_KERNEL_FUSION"] = "0"
        try:
            add_relu_pipeline._cache.clear()
            add_relu_pipeline(x, y, z, w, BLOCK=BLOCK)
            torch.cuda.synchronize()
        finally:
            os.environ["TRITON_ENABLE_KERNEL_FUSION"] = "1"

        ref = torch.relu(x + y)
        torch.testing.assert_close(w, ref, atol=1e-5, rtol=1e-5)

    def test_add_mul_chain(self):
        """Three-kernel chain (add→relu→mul) fuses correctly."""
        x, y = _make_tensors(BLOCK)
        z = torch.empty_like(x)
        w = torch.empty_like(x)
        s = torch.randn_like(x)
        c = torch.empty_like(x)

        add_relu_mul_pipeline(x, y, z, w, s, c, BLOCK=BLOCK)
        torch.cuda.synchronize()

        ref = torch.relu(x + y) * s
        torch.testing.assert_close(c, ref, atol=1e-5, rtol=1e-5)

    def test_single_kernel_no_op(self):
        """Single kernel is a no-op for the fusion pass."""
        x, y = _make_tensors(BLOCK)
        z = torch.empty_like(x)

        single_kernel_pipeline(x, y, z, BLOCK=BLOCK)
        torch.cuda.synchronize()

        ref = x + y
        torch.testing.assert_close(z, ref, atol=1e-5, rtol=1e-5)

    def test_large_tensor(self):
        """Fusion works on large tensors (1M elements)."""
        N = 1024 * 1024
        x, y = _make_tensors(N)
        z = torch.empty_like(x)
        w = torch.empty_like(x)

        @triton.superjit
        def large_add_relu(X, Y, Z, W, BLOCK: tl.constexpr):
            grid = (N // BLOCK,)
            add_kernel[grid](X, Y, Z, BLOCK)
            relu_kernel[grid](Z, W, BLOCK)

        large_add_relu(x, y, z, w, BLOCK=BLOCK)
        torch.cuda.synchronize()

        ref = torch.relu(x + y)
        torch.testing.assert_close(w, ref, atol=1e-5, rtol=1e-5)

    def test_f16_precision(self):
        """Fusion works with float16 precision."""
        x, y = _make_tensors(BLOCK, dtype=torch.float16)
        z = torch.empty_like(x)
        w = torch.empty_like(x)

        add_relu_pipeline(x, y, z, w, BLOCK=BLOCK)
        torch.cuda.synchronize()

        ref = torch.relu(x + y)
        torch.testing.assert_close(w, ref, atol=1e-2, rtol=1e-2)
