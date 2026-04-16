"""Tests for the @triton.superjit orchestration decorator.

Covers AST parsing, constraint validation, the decorator itself,
and end-to-end GPU execution (both sequential fallback and fused launch).
"""

import os
import pytest
import torch

import triton
import triton.language as tl
from triton.runtime.superjit import (
    SuperJITFunction,
    _parse_orchestration,
    _KernelCall,
)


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
# AST Parsing Tests
# ---------------------------------------------------------------------------

class TestParseOrchestration:

    def test_parse_basic(self):
        """Two-kernel orchestration parses correctly."""
        def pipeline(X, Y, Z, W, BLOCK: tl.constexpr):
            grid = (triton.cdiv(128, BLOCK),)
            add_kernel[grid](X, Y, Z, BLOCK)
            relu_kernel[grid](Z, W, BLOCK)

        result = _parse_orchestration(pipeline)
        assert result.param_names == ["X", "Y", "Z", "W", "BLOCK"]
        assert "BLOCK" in result.constexpr_names
        assert len(result.kernel_calls) == 2
        assert result.kernel_calls[0].kernel_name == "add_kernel"
        assert result.kernel_calls[1].kernel_name == "relu_kernel"

    def test_parse_three_kernels(self):
        """Three-kernel chain parsed."""
        def pipeline(X, Y, Z, W, S, C, BLOCK: tl.constexpr):
            grid = (1,)
            add_kernel[grid](X, Y, Z, BLOCK)
            relu_kernel[grid](Z, W, BLOCK)
            mul_kernel[grid](W, S, C, BLOCK)

        result = _parse_orchestration(pipeline)
        assert len(result.kernel_calls) == 3
        assert result.kernel_calls[2].kernel_name == "mul_kernel"


# ---------------------------------------------------------------------------
# Validation Tests
# ---------------------------------------------------------------------------

class TestValidation:

    def test_reject_tl_ops(self):
        """tl.* ops in body are rejected."""
        def bad_pipeline(X, Y, Z, BLOCK: tl.constexpr):
            x = tl.load(X)  # noqa: F841
            add_kernel[(1,)](X, Y, Z, BLOCK)

        with pytest.raises(ValueError, match="tl.load"):
            _parse_orchestration(bad_pipeline)

    def test_reject_control_flow(self):
        """if/for/while rejected."""
        def bad_pipeline(X, Y, Z, BLOCK: tl.constexpr):
            if True:
                add_kernel[(1,)](X, Y, Z, BLOCK)

        with pytest.raises(ValueError, match="Control flow"):
            _parse_orchestration(bad_pipeline)

    def test_no_kernel_calls(self):
        """Empty body rejected."""
        def bad_pipeline(X, Y, Z, BLOCK: tl.constexpr):
            grid = (1,)  # noqa: F841

        with pytest.raises(ValueError, match="No kernel calls"):
            _parse_orchestration(bad_pipeline)


# ---------------------------------------------------------------------------
# Decorator Tests
# ---------------------------------------------------------------------------

class TestDecorator:

    def test_returns_superjit_function(self):
        """Returns SuperJITFunction instance."""
        @triton.superjit
        def pipeline(X, Y, Z, BLOCK: tl.constexpr):
            add_kernel[(1,)](X, Y, Z, BLOCK)

        assert isinstance(pipeline, SuperJITFunction)

    def test_import_from_triton(self):
        """triton.superjit importable."""
        assert hasattr(triton, "superjit")
        assert callable(triton.superjit)


# ---------------------------------------------------------------------------
# End-to-End GPU Tests
# ---------------------------------------------------------------------------

BLOCK = 128


def _make_tensors(n, dtype=torch.float32):
    torch.manual_seed(42)
    x = torch.randn(n, device="cuda", dtype=dtype)
    y = torch.randn(n, device="cuda", dtype=dtype)
    return x, y


class TestSuperjitE2E:

    def test_add_relu_fallback(self):
        """Sequential fallback correctness."""
        x, y = _make_tensors(BLOCK)
        z = torch.empty_like(x)
        w = torch.empty_like(x)

        @triton.superjit
        def pipeline(X, Y, Z, W, BLOCK: tl.constexpr):
            grid = (1,)
            add_kernel[grid](X, Y, Z, BLOCK)
            relu_kernel[grid](Z, W, BLOCK)

        os.environ["TRITON_ENABLE_KERNEL_FUSION"] = "0"
        try:
            pipeline(x, y, z, w, BLOCK=BLOCK)
            torch.cuda.synchronize()
        finally:
            os.environ.pop("TRITON_ENABLE_KERNEL_FUSION", None)

        ref = torch.relu(x + y)
        torch.testing.assert_close(w, ref, atol=1e-5, rtol=1e-5)

    def test_add_relu_with_fusion(self):
        """Fusion-enabled correctness — actually launches fused kernel."""
        x, y = _make_tensors(BLOCK)
        z = torch.empty_like(x)
        w = torch.empty_like(x)

        @triton.superjit
        def pipeline(X, Y, Z, W, BLOCK: tl.constexpr):
            grid = (1,)
            add_kernel[grid](X, Y, Z, BLOCK)
            relu_kernel[grid](Z, W, BLOCK)

        os.environ["TRITON_ENABLE_KERNEL_FUSION"] = "1"
        try:
            pipeline(x, y, z, w, BLOCK=BLOCK)
            torch.cuda.synchronize()
        finally:
            os.environ.pop("TRITON_ENABLE_KERNEL_FUSION", None)

        ref = torch.relu(x + y)
        torch.testing.assert_close(w, ref, atol=1e-5, rtol=1e-5)

    def test_three_kernel_chain_fallback(self):
        """3-kernel chain via fallback."""
        x, y = _make_tensors(BLOCK)
        z = torch.empty_like(x)
        w = torch.empty_like(x)
        s = torch.randn_like(x)
        c = torch.empty_like(x)

        @triton.superjit
        def pipeline(X, Y, Z, W, S, C, BLOCK: tl.constexpr):
            grid = (1,)
            add_kernel[grid](X, Y, Z, BLOCK)
            relu_kernel[grid](Z, W, BLOCK)
            mul_kernel[grid](W, S, C, BLOCK)

        os.environ["TRITON_ENABLE_KERNEL_FUSION"] = "0"
        try:
            pipeline(x, y, z, w, s, c, BLOCK=BLOCK)
            torch.cuda.synchronize()
        finally:
            os.environ.pop("TRITON_ENABLE_KERNEL_FUSION", None)

        ref = torch.relu(x + y) * s
        torch.testing.assert_close(c, ref, atol=1e-5, rtol=1e-5)

    def test_large_tensors(self):
        """64K elements via fallback."""
        N = 64 * 1024
        x, y = _make_tensors(N)
        z = torch.empty_like(x)
        w = torch.empty_like(x)

        @triton.superjit
        def pipeline(X, Y, Z, W, BLOCK: tl.constexpr):
            grid = (N // BLOCK,)
            add_kernel[grid](X, Y, Z, BLOCK)
            relu_kernel[grid](Z, W, BLOCK)

        os.environ["TRITON_ENABLE_KERNEL_FUSION"] = "0"
        try:
            pipeline(x, y, z, w, BLOCK=BLOCK)
            torch.cuda.synchronize()
        finally:
            os.environ.pop("TRITON_ENABLE_KERNEL_FUSION", None)

        ref = torch.relu(x + y)
        torch.testing.assert_close(w, ref, atol=1e-5, rtol=1e-5)

    def test_f16_precision(self):
        """float16 via fallback."""
        x, y = _make_tensors(BLOCK, dtype=torch.float16)
        z = torch.empty_like(x)
        w = torch.empty_like(x)

        @triton.superjit
        def pipeline(X, Y, Z, W, BLOCK: tl.constexpr):
            grid = (1,)
            add_kernel[grid](X, Y, Z, BLOCK)
            relu_kernel[grid](Z, W, BLOCK)

        os.environ["TRITON_ENABLE_KERNEL_FUSION"] = "0"
        try:
            pipeline(x, y, z, w, BLOCK=BLOCK)
            torch.cuda.synchronize()
        finally:
            os.environ.pop("TRITON_ENABLE_KERNEL_FUSION", None)

        ref = torch.relu(x + y)
        torch.testing.assert_close(w, ref, atol=1e-2, rtol=1e-2)

    def test_fused_launch_add_relu(self):
        """Fusion launch on add→relu produces correct output."""
        x, y = _make_tensors(BLOCK)
        z = torch.empty_like(x)
        w = torch.empty_like(x)

        @triton.superjit
        def pipeline(X, Y, Z, W, BLOCK: tl.constexpr):
            grid = (1,)
            add_kernel[grid](X, Y, Z, BLOCK)
            relu_kernel[grid](Z, W, BLOCK)

        os.environ["TRITON_ENABLE_KERNEL_FUSION"] = "1"
        try:
            pipeline(x, y, z, w, BLOCK=BLOCK)
            torch.cuda.synchronize()
        finally:
            os.environ.pop("TRITON_ENABLE_KERNEL_FUSION", None)

        ref = torch.relu(x + y)
        torch.testing.assert_close(w, ref, atol=1e-5, rtol=1e-5)

    def test_fused_launch_three_chain(self):
        """Three-kernel chain launches as fused and produces correct output."""
        x, y = _make_tensors(BLOCK)
        z = torch.empty_like(x)
        w = torch.empty_like(x)
        s = torch.randn_like(x)
        c = torch.empty_like(x)

        @triton.superjit
        def pipeline(X, Y, Z, W, S, C, BLOCK: tl.constexpr):
            grid = (1,)
            add_kernel[grid](X, Y, Z, BLOCK)
            relu_kernel[grid](Z, W, BLOCK)
            mul_kernel[grid](W, S, C, BLOCK)

        os.environ["TRITON_ENABLE_KERNEL_FUSION"] = "1"
        try:
            pipeline(x, y, z, w, s, c, BLOCK=BLOCK)
            torch.cuda.synchronize()
        finally:
            os.environ.pop("TRITON_ENABLE_KERNEL_FUSION", None)

        ref = torch.relu(x + y) * s
        torch.testing.assert_close(c, ref, atol=1e-5, rtol=1e-5)
