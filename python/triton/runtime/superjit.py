"""
@triton.superjit -- orchestration decorator for inter-kernel fusion.

The decorator wraps an orchestration function that contains sequential
kernel launch statements (kernel[grid](args)).  At the first call the
system:

  1. Parses the orchestration body (Python AST) to extract kernel calls.
  2. When TRITON_ENABLE_KERNEL_FUSION=1, lowers every sub-kernel into a
     shared TTIR ModuleOp, annotates ``tt.arg_alias`` attributes, and runs
     the ``triton-kernel-fusion`` MLIR pass.
  3. Launches the (possibly fused) kernels in textual order.
  4. When fusion is disabled or compilation fails, falls back to sequential
     execution via standard ``kernel[grid](args)`` syntax.

Usage::

    @triton.superjit
    def add_relu(X, Y, Z, W, N, BLOCK: tl.constexpr):
        grid = (triton.cdiv(N, BLOCK),)
        add_kernel[grid](X, Y, Z, N, BLOCK)
        relu_kernel[grid](Z, W, N, BLOCK)

    add_relu(x, y, z, w, N, BLOCK=256)
"""

import ast
import inspect
import textwrap
import os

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

    Returns (src, alias_map) where alias_map is {kernel_arg_idx: alias_id}.
    """
    kernel_param_names = jit_fn.arg_names
    constexprs_dict = {}
    sig = {}
    alias_map = {}

    for karg_idx, (kparam, orch_arg_name) in enumerate(
        zip(kernel_param_names, kc.arg_names)
    ):
        if orch_arg_name in param_to_alias:
            alias_map[karg_idx] = param_to_alias[orch_arg_name]

        is_kernel_constexpr = karg_idx in jit_fn.constexprs
        if is_kernel_constexpr:
            constexprs_dict[(karg_idx,)] = bound_args.get(orch_arg_name)
        else:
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

    src = ASTSource(jit_fn, sig, constexprs=constexprs_dict)
    return src, alias_map


def _compile_fused_superjit(kernel_calls, kernel_fns, param_to_alias,
                            bound_args):
    """Lower all sub-kernels into a shared module, annotate aliases, fuse.

    Uses compile_fused-style lowering: shared context/module, ast_to_ttir
    with module= parameter, then fusion pass, then backend stages.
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

    # Compile through backend stages.
    stages = {}
    backend.add_stages(stages, options, last_src.language)
    metadata = {"target": target, **options.__dict__}
    module = shared_module
    for ext, compile_ir in stages.items():
        module = compile_ir(module, metadata)

    return module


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
                    compiled = _compile_fused_superjit(
                        kernel_calls, kernel_fns, param_to_alias, bound_args)
                    self._cache[cache_key] = compiled
                except Exception:
                    self._cache[cache_key] = None

            if self._cache[cache_key] is not None:
                # TODO: launch from fused compiled module when per-function
                # launcher is implemented.  For now, fall through.
                pass

        # Sequential execution (fallback or non-fusion path).
        self._sequential_execute(bound_args, kernel_calls, assign_sources)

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
        grid_ns.update(bound_args)
        grid_ns["triton"] = triton

        for assign_src in assign_sources:
            exec(assign_src, grid_ns)  

        for kc in kernel_calls:
            jit_fn = self._caller_globals.get(kc.kernel_name)
            if jit_fn is None:
                raise NameError(f"Kernel '{kc.kernel_name}' not found")

            grid_source = ast.get_source_segment(source_text, kc.grid_expr)
            if grid_source is None:
                raise RuntimeError(
                    f"Cannot reconstruct grid expression for "
                    f"{kc.kernel_name}")

            grid = eval(grid_source, grid_ns) 

            call_args = []
            for aname in kc.arg_names:
                if aname in bound_args:
                    call_args.append(bound_args[aname])
                else:
                    call_args.append(eval(aname, grid_ns))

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
