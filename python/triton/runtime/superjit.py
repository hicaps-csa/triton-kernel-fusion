"""
@triton.superjit -- orchestration decorator for inter-kernel fusion.

The decorator wraps an orchestration function that contains sequential
kernel launch statements (kernel[grid](args)).  At the first call the
system:

  1. Parses the orchestration body (Python AST) to extract kernel calls.
  2. When TRITON_ENABLE_KERNEL_FUSION=1, lowers every sub-kernel into a
     shared TTIR ModuleOp, annotates ``tt.arg_alias`` attributes, and runs
     the ``triton-kernel-fusion`` MLIR pass.
  3. Launches the (possibly fused) kernel directly, or falls back to
     sequential execution via standard ``kernel[grid](args)`` syntax.

Usage::

    @triton.superjit
    def add_relu(X, Y, Z, W, N, BLOCK: tl.constexpr):
        grid = (triton.cdiv(N, BLOCK),)
        add_kernel[grid](X, Y, Z, N, BLOCK)
        relu_kernel[grid](Z, W, N, BLOCK)

    add_relu(x, y, z, w, N, BLOCK=256)
"""

import ast
import copy
import functools
import hashlib
import inspect
import textwrap
import os
from collections import namedtuple

from ..compiler.compiler import ASTSource, make_backend
from ..runtime.driver import driver
from ..backends.compiler import GPUTarget

# AST helpers
class _KernelCall:
    """One parsed kernel[grid](args) statement."""
    __slots__ = ("kernel_name", "grid_expr", "arg_names")

    def __init__(self, kernel_name, grid_expr, arg_names):
        self.kernel_name = kernel_name
        self.grid_expr = grid_expr
        self.arg_names = arg_names


class _ParseResult:
    """Result of parsing an orchestration function."""
    __slots__ = ("param_names", "constexpr_names", "kernel_calls",
                 "assign_sources")

    def __init__(self, param_names, constexpr_names, kernel_calls,
                 assign_sources):
        self.param_names = param_names
        self.constexpr_names = constexpr_names
        self.kernel_calls = kernel_calls
        self.assign_sources = assign_sources  # list of assignment source strings


def _parse_orchestration(fn):
    """Return (param_names, constexpr_names, kernel_calls) by walking the AST.

    Raises ``ValueError`` on constraint violations (tl.* ops, control flow
    around launches, etc.).
    """
    source = textwrap.dedent(inspect.getsource(fn))
    tree = ast.parse(source, filename=inspect.getfile(fn))

    # Locate the function def (skip decorators).
    func_def = None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == fn.__name__:
            func_def = node
            break
    if func_def is None:
        raise ValueError(f"Cannot locate function '{fn.__name__}' in source")

    # Extract parameter names and constexpr annotations.
    param_names = []
    constexpr_names = set()
    for arg in func_def.args.args:
        param_names.append(arg.arg)
        ann = arg.annotation
        if ann is not None:
            # tl.constexpr appears as Attribute(value=Name('tl'), attr='constexpr')
            if isinstance(ann, ast.Attribute) and ann.attr == "constexpr":
                constexpr_names.add(arg.arg)

    # Walk body statements, extract kernel calls, enforce constraints.
    kernel_calls = []
    assign_sources = []
    for stmt in func_def.body:
        if isinstance(stmt, (ast.If, ast.For, ast.While)):
            raise ValueError(
                "Control flow over kernel calls is not allowed "
                "in @triton.superjit body")
        # Check assignments for tl.* usage, then record source.
        if isinstance(stmt, ast.Assign):
            _check_no_tl(stmt)
            seg = ast.get_source_segment(source, stmt)
            if seg:
                assign_sources.append(seg)
            continue
        if not isinstance(stmt, ast.Expr):
            continue

        call = stmt.value
        if not isinstance(call, ast.Call):
            continue

        # kernel[grid](args) -> Call(func=Subscript(value=Name, slice=...), ...)
        if not isinstance(call.func, ast.Subscript):
            _check_no_tl(call)
            continue

        kernel_node = call.func.value
        if isinstance(kernel_node, ast.Name):
            kname = kernel_node.id
        elif isinstance(kernel_node, ast.Attribute):
            kname = kernel_node.attr
        else:
            raise ValueError(
                f"Unsupported kernel reference: {ast.dump(kernel_node)}")

        grid_expr = call.func.slice
        arg_names = []
        for a in call.args:
            if isinstance(a, ast.Name):
                arg_names.append(a.id)
            else:
                arg_names.append(
                    ast.get_source_segment(source, a) or "<expr>")
        for kw in call.keywords:
            if isinstance(kw.value, ast.Name):
                arg_names.append(kw.value.id)
            else:
                arg_names.append(
                    ast.get_source_segment(source, kw.value) or "<expr>")

        kernel_calls.append(_KernelCall(kname, grid_expr, arg_names))

    if not kernel_calls:
        raise ValueError("No kernel calls found in @triton.superjit body")

    return _ParseResult(param_names, constexpr_names, kernel_calls,
                        assign_sources)


def _check_no_tl(node):
    """Raise if the AST node contains tl.<anything> references."""
    for child in ast.walk(node):
        if isinstance(child, ast.Attribute) and isinstance(child.value, ast.Name):
            if child.value.id == "tl":
                raise ValueError(
                    f"Triton language op 'tl.{child.attr}' found in "
                    "@triton.superjit body. The orchestration function must "
                    "contain only kernel launch statements.")


# Helpers
def _triton_dtype_str(torch_dtype):
    """Convert a torch dtype to a Triton type string for signatures."""
    import torch
    _map = {
        torch.float16: "fp16",
        torch.bfloat16: "bf16",
        torch.float32: "fp32",
        torch.float64: "fp64",
        torch.int8: "i8",
        torch.int16: "i16",
        torch.int32: "i32",
        torch.int64: "i64",
        torch.uint8: "u8",
        torch.bool: "i1",
    }
    return _map.get(torch_dtype, "fp32")


def _build_kernel_source(jit_fn, kc, bound_args, param_to_alias):
    """Build an ASTSource and alias map for one kernel call.

    Returns (src, alias_map) where alias_map is {ttir_arg_idx: alias_id}.
    The alias_map uses TTIR function argument indices (constexpr parameters
    are excluded since they are compiled away as constants).
    """
    kernel_param_names = jit_fn.arg_names
    constexprs_dict = {}
    sig = {}
    alias_map = {}

    ttir_arg_idx = 0
    for karg_idx, (kparam, orch_arg_name) in enumerate(
        zip(kernel_param_names, kc.arg_names)
    ):
        is_kernel_constexpr = karg_idx in jit_fn.constexprs
        if is_kernel_constexpr:
            constexprs_dict[(karg_idx,)] = bound_args.get(orch_arg_name)
        else:
            if orch_arg_name in param_to_alias:
                alias_map[ttir_arg_idx] = param_to_alias[orch_arg_name]

            val = bound_args.get(orch_arg_name)
            if val is None:
                sig[kparam] = "i32"
            elif hasattr(val, "data_ptr"):
                sig[kparam] = f"*{_triton_dtype_str(val.dtype)}"
            elif isinstance(val, int):
                sig[kparam] = "i32"
            elif isinstance(val, float):
                sig[kparam] = "fp32"
            else:
                sig[kparam] = "i32"
            ttir_arg_idx += 1

    src = ASTSource(jit_fn, sig, constexprs=constexprs_dict)
    return src, alias_map


class _FusedCacheEntry:
    """Holds a compiled fused kernel binary and everything needed to launch it."""

    def __init__(self, binary, metadata, name, fused_arg_aliases, signature):
        self.binary = binary          # cubin bytes
        self.metadata = metadata      # namedtuple with shared, num_warps, etc.
        self.name = name              # fused kernel function name
        self.fused_arg_aliases = fused_arg_aliases  # [alias_id, ...] per fused arg
        self.signature = signature    # {idx: type_str} for non-constexpr fused args
        # Lazy GPU handles
        self._module = None
        self._function = None
        self._launcher = None
        self._packed_metadata = None

    def _init_handles(self):
        if self._module is not None:
            return
        device = driver.active.get_current_device()
        self._module, self._function, _, _, _ = (
            driver.active.utils.load_binary(
                self.name, self.binary, self.metadata.shared, device))
        # Build a minimal src-like object for CudaLauncher
        arg_names = [f"arg{i}" for i in range(len(self.fused_arg_aliases))]
        src_proxy = _SourceProxy(self.signature, arg_names)
        self._launcher = driver.active.launcher_cls(src_proxy, self.metadata)
        backend = make_backend(self.metadata.target)
        self._packed_metadata = backend.pack_metadata(self.metadata)

    def launch(self, grid, stream, *args):
        self._init_handles()
        grid = _canonicalize_grid(grid)
        from .. import knobs
        self._launcher(
            grid[0], grid[1], grid[2], stream,
            self._function, self._packed_metadata,
            None,  # launch_metadata (no hooks for fused kernels)
            knobs.runtime.launch_enter_hook,
            knobs.runtime.launch_exit_hook,
            *args)


class _SourceProxy:
    """Minimal stand-in for ASTSource, satisfying CudaLauncher.__init__."""

    def __init__(self, signature, arg_names):
        self.signature = signature
        self.constants = {}
        self.fn = type('_FN', (), {
            'arg_names': arg_names,
            'launch_metadata': None,
        })()


def _canonicalize_grid(grid):
    """Ensure grid is a 3-element tuple."""
    if callable(grid):
        grid = grid({})
    if not isinstance(grid, tuple):
        grid = (grid,)
    if len(grid) == 1:
        return (grid[0], 1, 1)
    if len(grid) == 2:
        return (grid[0], grid[1], 1)
    return grid[:3]


def _compile_fused_superjit(kernel_calls, kernel_fns, param_to_alias,
                            bound_args):
    """Lower all sub-kernels into a shared module, annotate aliases, fuse.

    Returns a ``_FusedCacheEntry`` that can directly launch the fused kernel,
    or None if fusion produced no benefit (all functions remain separate).
    """
    from .._C.libtriton import ir, passes
    from ..compiler.code_generator import ast_to_ttir

    target = driver.active.get_current_target()
    assert isinstance(target, GPUTarget)
    backend = make_backend(target)
    options = backend.parse_options({})

    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)

    codegen_fns = backend.get_codegen_implementation(options)
    module_map = backend.get_module_map()

    # Lower each kernel into the shared module.
    shared_module = None
    call_info = []  # [(func_name, alias_map)]
    last_src = None
    original_func_names = []

    for kc in kernel_calls:
        jit_fn = kernel_fns[kc.kernel_name]
        src, alias_map = _build_kernel_source(jit_fn, kc, bound_args,
                                              param_to_alias)
        last_src = src

        shared_module = ast_to_ttir(
            src.fn, src, context=context, options=options,
            codegen_fns=codegen_fns, module_map=module_map,
            module=shared_module,
        )

        call_info.append((src.name, alias_map))
        original_func_names.append(src.name)

    if shared_module is None:
        raise RuntimeError("No kernels lowered")

    # Annotate tt.arg_alias on every function argument.
    for func_name, alias_map in call_info:
        func = shared_module.get_function(func_name)
        if func is None:
            continue
        for arg_idx, alias_id in alias_map.items():
            func.set_arg_attr(arg_idx, "tt.arg_alias", alias_id)

    # Run the kernel fusion pass.
    pm = ir.pass_manager(shared_module.context)
    pm.enable_debug()
    passes.ttir.add_kernel_fusion(pm)
    pm.run(shared_module, "kernel_fusion")

    # --- Extract fused function info BEFORE backend stages ---
    # After fusion, the fused function takes the producer's name
    # (for vertical fusion) or a new combined name (for horizontal fusion).
    # First try the producer's original name (vertical fusion case).
    # If that was erased, scan for any remaining function (horizontal fusion
    # creates names like fn1_h_fn2).
    fused_func_name = None
    fused_func = None

    # Try original producer name first (vertical fusion).
    first_name = original_func_names[0]
    if shared_module.has_function(first_name):
        fused_func_name = first_name
        fused_func = shared_module.get_function(first_name)
    else:
        # Horizontal fusion: find the surviving function by walking the
        # module and looking for tt.func ops not in the original set.
        # Skip library/builtin functions (e.g., triton.language.* helpers).
        surviving_names = []
        def _collect_func(op):
            if op.get_name() == "tt.func":
                name = op.get_str_attr("sym_name")
                if name is not None and not name.startswith("triton."):
                    surviving_names.append(name)
        shared_module.walk(_collect_func)
        for name in surviving_names:
            if name not in original_func_names:
                fused_func_name = name
                fused_func = shared_module.get_function(name)
                break
        # If no new function found, try any surviving non-library original
        if fused_func is None:
            for name in surviving_names:
                fused_func_name = name
                fused_func = shared_module.get_function(name)
                break

    if fused_func is None:
        return None

    # Check that fusion actually happened.  For vertical fusion the
    # consumer(s) are erased; for horizontal fusion both originals are
    # erased and a new combined function is created.
    fusion_occurred = (fused_func_name not in original_func_names)
    if not fusion_occurred:
        for name in original_func_names[1:]:
            if not shared_module.has_function(name):
                fusion_occurred = True
                break
    if not fusion_occurred:
        return None

    # Read the fused function's arg aliases and signature.
    num_fused_args = fused_func.get_num_args()
    fused_arg_aliases = []
    for i in range(num_fused_args):
        alias = fused_func.get_arg_attr(i, "tt.arg_alias")
        fused_arg_aliases.append(int(alias) if alias is not None else -1)

    # Get type strings from the MLIR module.
    sig_types = shared_module.get_function_signature(fused_func)
    fused_signature = {i: t for i, t in enumerate(sig_types)}

    # Compile through backend stages.
    stages = {}
    backend.add_stages(stages, options, last_src.language)
    metadata = {"target": target, **options.__dict__}
    module = shared_module
    for ext, compile_ir in stages.items():
        module = compile_ir(module, metadata)

    # `module` is now the cubin binary (bytes).
    # `metadata` dict has been populated by all stages.
    cubin = module

    # Convert metadata dict to namedtuple for CudaLauncher.
    KernelMetadata = namedtuple(
        'KernelMetadata', sorted(list(metadata.keys())))
    metadata_nt = KernelMetadata(**metadata)

    return _FusedCacheEntry(
        binary=cubin,
        metadata=metadata_nt,
        name=metadata.get("name", fused_func_name),
        fused_arg_aliases=fused_arg_aliases,
        signature=fused_signature,
    )


# SuperJITFunction wrapper
class SuperJITFunction:
    """Wrapper returned by ``@triton.superjit``.

    The orchestration function is parsed once.  Compilation and caching
    happen on the first real call, keyed on argument types/constexpr values.
    """

    def __init__(self, fn):
        self.fn = fn
        self._parsed = None
        self._cache = {}
        self._caller_globals = fn.__globals__
        self._source_text = None
        # Capture closure variables so grid expressions can reference
        # free variables from the enclosing scope (e.g. N in tests).
        self._closure_vars = {}
        if fn.__code__.co_freevars and fn.__closure__:
            for name, cell in zip(fn.__code__.co_freevars, fn.__closure__):
                try:
                    self._closure_vars[name] = cell.cell_contents
                except ValueError:
                    pass

    def __repr__(self):
        return f"SuperJITFunction({self.fn.__qualname__})"

    def _ensure_parsed(self):
        if self._parsed is None:
            self._parsed = _parse_orchestration(self.fn)
            self._source_text = textwrap.dedent(inspect.getsource(self.fn))
        return self._parsed

    def __call__(self, *args, **kwargs):
        parsed = self._ensure_parsed()
        param_names = parsed.param_names
        constexpr_names = parsed.constexpr_names
        kernel_calls = parsed.kernel_calls
        assign_sources = parsed.assign_sources

        # Bind arguments to parameter names.
        bound_args = {}
        for i, val in enumerate(args):
            if i < len(param_names):
                bound_args[param_names[i]] = val
        bound_args.update(kwargs)

        fusion_enabled = (
            os.environ.get("TRITON_ENABLE_KERNEL_FUSION", "0") == "1")

        if fusion_enabled:
            key_parts = []
            for name in param_names:
                val = bound_args.get(name)
                if name in constexpr_names:
                    key_parts.append(("constexpr", name, val))
                elif hasattr(val, "data_ptr"):
                    key_parts.append(("tensor", name, str(val.dtype),
                                      val.stride(), val.shape))
                elif isinstance(val, int):
                    key_parts.append(("int", name))
                elif isinstance(val, float):
                    key_parts.append(("float", name))
                else:
                    key_parts.append(("other", name, type(val).__name__))
            cache_key = tuple(key_parts)

            if cache_key not in self._cache:
                kernel_fns = self._resolve_kernels(kernel_calls)
                param_to_alias = {
                    name: idx for idx, name in enumerate(param_names)}
                try:
                    entry = _compile_fused_superjit(
                        kernel_calls, kernel_fns, param_to_alias, bound_args)
                    self._cache[cache_key] = entry
                except Exception:
                    self._cache[cache_key] = None

            entry = self._cache[cache_key]
            if entry is not None:
                self._launch_fused(entry, bound_args, param_names,
                                   kernel_calls, assign_sources)
                return

        # Sequential execution (fallback or non-fusion path).
        self._sequential_execute(bound_args, kernel_calls, assign_sources)

    def _launch_fused(self, entry, bound_args, param_names, kernel_calls,
                      assign_sources):
        """Launch the fused kernel using the cached _FusedCacheEntry."""
        import triton

        # Build alias_id → value mapping from orchestration params.
        param_to_alias = {name: idx for idx, name in enumerate(param_names)}
        alias_to_value = {}
        for name, alias_id in param_to_alias.items():
            if name in bound_args:
                alias_to_value[alias_id] = bound_args[name]

        # Assemble fused arguments in the order the fused function expects.
        fused_args = []
        for alias_id in entry.fused_arg_aliases:
            if alias_id in alias_to_value:
                fused_args.append(alias_to_value[alias_id])
            else:
                raise RuntimeError(
                    f"Fused kernel argument (alias={alias_id}) "
                    f"not found in bound arguments")

        # Evaluate grid expressions. For broadcast fusion the consumer
        # (last kernel) has the larger grid; for one-to-one all grids match.
        # Evaluate every kernel's grid and pick the one with the most elements.
        grid_ns = dict(self._caller_globals)
        grid_ns.update(self._closure_vars)
        grid_ns.update(bound_args)
        grid_ns["triton"] = triton
        for assign_src in assign_sources:
            exec(assign_src, grid_ns)  # noqa: S102

        best_grid = None
        best_volume = 0
        for kc in kernel_calls:
            grid_source = ast.get_source_segment(self._source_text,
                                                 kc.grid_expr)
            if grid_source is None:
                continue
            g = eval(grid_source, grid_ns)  # noqa: S307
            g = _canonicalize_grid(g)
            volume = g[0] * g[1] * g[2]
            if volume > best_volume:
                best_volume = volume
                best_grid = g

        if best_grid is None:
            raise RuntimeError("Cannot evaluate any grid expression")
        grid = best_grid

        # Get stream and launch.
        device = driver.active.get_current_device()
        stream = driver.active.get_current_stream(device)
        entry.launch(grid, stream, *fused_args)

    def _resolve_kernels(self, kernel_calls):
        kernel_fns = {}
        for kc in kernel_calls:
            if kc.kernel_name not in kernel_fns:
                obj = self._caller_globals.get(kc.kernel_name)
                if obj is None:
                    raise NameError(
                        f"Kernel '{kc.kernel_name}' not found")
                kernel_fns[kc.kernel_name] = obj
        return kernel_fns

    def _sequential_execute(self, bound_args, kernel_calls, assign_sources):
        """Execute kernels sequentially using standard Triton launch."""
        import triton
        source_text = self._source_text

        grid_ns = dict(self._caller_globals)
        grid_ns.update(self._closure_vars)
        grid_ns.update(bound_args)
        grid_ns["triton"] = triton

        for assign_src in assign_sources:
            exec(assign_src, grid_ns)  # noqa: S102

        for kc in kernel_calls:
            jit_fn = self._caller_globals.get(kc.kernel_name)
            if jit_fn is None:
                raise NameError(f"Kernel '{kc.kernel_name}' not found")

            grid_source = ast.get_source_segment(source_text, kc.grid_expr)
            if grid_source is None:
                raise RuntimeError(
                    f"Cannot reconstruct grid expression for "
                    f"{kc.kernel_name}")

            grid = eval(grid_source, grid_ns)  # noqa: S307

            call_args = []
            for aname in kc.arg_names:
                if aname in bound_args:
                    call_args.append(bound_args[aname])
                else:
                    call_args.append(eval(aname, grid_ns))  # noqa: S307

            jit_fn[grid](*call_args)


# Decorator
def superjit(fn):
    """Decorator that marks an orchestration function for inter-kernel fusion.

    Usage::

        @triton.superjit
        def pipeline(X, Y, Z, W, N, BLOCK: tl.constexpr):
            grid = (triton.cdiv(N, BLOCK),)
            add_kernel[grid](X, Y, Z, N, BLOCK)
            relu_kernel[grid](Z, W, N, BLOCK)

        pipeline(x, y, z, w, N, BLOCK=256)
    """
    return SuperJITFunction(fn)
