"""AST-validated security sandbox with OS-level timeout and partition verification."""

from __future__ import annotations

import ast
import math
import multiprocessing
from queue import Empty as QueueEmpty
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from src.solver.evaluator import validate_partition


ALLOWED_ROOT_MODULES: frozenset[str] = frozenset({"numpy", "math", "scipy", "__future__"})

BLOCKED_MODULES: frozenset[str] = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "socket",
        "shutil",
        "pathlib",
        "urllib",
        "requests",
        "http",
        "ctypes",
        "importlib",
        "builtins",
        "pickle",
        "tempfile",
        "multiprocessing",
        "threading",
        "signal",
        "io",
        "glob",
        "inspect",
        "pty",
        "fcntl",
        "winreg",
    }
)

BLOCKED_CALL_NAMES: frozenset[str] = frozenset(
    {
        "open",
        "eval",
        "exec",
        "compile",
        "__import__",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "dir",
        "memoryview",
        "help",
        "exit",
        "quit",
    }
)

BLOCKED_DUNDER_ATTRS: frozenset[str] = frozenset(
    {
        "__subclasses__",
        "__base__",
        "__bases__",
        "__mro__",
        "__globals__",
        "__builtins__",
        "__code__",
        "__closure__",
        "__dict__",
        "__class__",
        "__import__",
        "__loader__",
        "__spec__",
    }
)

# Dangerous attributes & submodules on numpy/scipy that expose OS/sys access or file I/O
BLOCKED_ATTR_NAMES: frozenset[str] = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "socket",
        "shutil",
        "pathlib",
        "ctypes",
        "importlib",
        "builtins",
        "pickle",
        "io",
        "tempfile",
        "system",
        "popen",
        "f2py",
        "testing",
        "distutils",
        "_lib",
        "npyio",
        "fromfile",
        "tofile",
        "loadtxt",
        "savetxt",
        "genfromtxt",
        "load",
        "save",
        "savez",
        "savez_compressed",
        "memmap",
        "DataSource",
        "savemat",
        "loadmat",
        "whosmat",
        "mmread",
        "mmwrite",
        "netcdf_file",
        "wavfile",
        "hb_read",
        "hb_write",
    }
)

BLOCKED_SUBMODULE_SEGMENTS: frozenset[str] = frozenset(
    {
        "io",
        "f2py",
        "testing",
        "distutils",
        "_lib",
        "npyio",
        "ctypeslib",
        "sys",
        "os",
    }
)

EXPECTED_SIGNATURE_ARGS: tuple[str, ...] = (
    "num_nodes",
    "demands",
    "vehicle_capacity",
    "time_windows",
    "service_times",
    "travel_time_matrix",
)


class ASTSecurityError(ValueError):
    """Raised when candidate heuristic code violates AST security or signature rules."""


@dataclass
class SandboxExecutionResult:
    """Structured outcome from sandboxed execution of a candidate heuristic."""

    success: bool
    clusters: list[list[int]] | None
    runtime_sec: float
    error_message: str = ""
    is_deterministic: bool = True


def _make_safe_builtins() -> dict[str, Any]:
    """Build restricted __builtins__ allowing only safe pure computation + allowlisted imports."""

    def safe_import(
        name: str,
        globals_: Any = None,
        locals_: Any = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> Any:
        if level != 0:
            raise ASTSecurityError("Relative imports are disallowed in sandbox.")
        parts = name.split(".")
        root = parts[0]
        if root in BLOCKED_MODULES or root not in ALLOWED_ROOT_MODULES:
            raise ASTSecurityError(f"Blocked module import in sandbox: '{name}'")
        if any(seg in BLOCKED_SUBMODULE_SEGMENTS or seg.startswith("__") for seg in parts[1:]):
            raise ASTSecurityError(f"Blocked submodule import in sandbox: '{name}'")
        for item in fromlist or ():
            if item in BLOCKED_ATTR_NAMES or item in BLOCKED_SUBMODULE_SEGMENTS or str(item).startswith("__"):
                raise ASTSecurityError(f"Blocked symbol import in sandbox: '{name}.{item}'")
        return __import__(name, globals_, locals_, fromlist, level)

    return {
        "__import__": safe_import,
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "divmod": divmod,
        "enumerate": enumerate,
        "filter": filter,
        "float": float,
        "frozenset": frozenset,
        "int": int,
        "isinstance": isinstance,
        "len": len,
        "list": list,
        "map": map,
        "max": max,
        "min": min,
        "pow": pow,
        "range": range,
        "reversed": reversed,
        "round": round,
        "set": set,
        "slice": slice,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
        "ValueError": ValueError,
        "RuntimeError": RuntimeError,
        "ZeroDivisionError": ZeroDivisionError,
        "IndexError": IndexError,
        "KeyError": KeyError,
        "TypeError": TypeError,
        "True": True,
        "False": False,
        "None": None,
    }


def validate_heuristic_ast(code: str) -> ast.Module:
    """Strictly validate candidate Python code using AST inspection prior to execution."""
    if not isinstance(code, str) or not code.strip():
        raise ASTSecurityError("Candidate code is empty.")

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise ASTSecurityError(f"Syntax error in candidate code: {exc}") from exc

    found_decompose = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                root = parts[0]
                if root in BLOCKED_MODULES or root not in ALLOWED_ROOT_MODULES:
                    raise ASTSecurityError(
                        f"Disallowed import '{alias.name}'. Only {sorted(ALLOWED_ROOT_MODULES - {'__future__'})} are permitted."
                    )
                if any(seg in BLOCKED_SUBMODULE_SEGMENTS or seg.startswith("__") for seg in parts[1:]):
                    raise ASTSecurityError(
                        f"Disallowed submodule import '{alias.name}' (OS/IO/internal submodule blocked)."
                    )
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                raise ASTSecurityError("Relative imports are prohibited.")
            module_name = node.module or ""
            parts = module_name.split(".")
            root = parts[0]
            if root in BLOCKED_MODULES or root not in ALLOWED_ROOT_MODULES:
                raise ASTSecurityError(
                    f"Disallowed from-import '{module_name}'. Only {sorted(ALLOWED_ROOT_MODULES - {'__future__'})} are permitted."
                )
            if any(seg in BLOCKED_SUBMODULE_SEGMENTS or seg.startswith("__") for seg in parts[1:]):
                raise ASTSecurityError(
                    f"Disallowed submodule from-import '{module_name}' (OS/IO/internal submodule blocked)."
                )
            for alias in node.names:
                if (
                    alias.name == "*"
                    or alias.name in BLOCKED_ATTR_NAMES
                    or alias.name in BLOCKED_SUBMODULE_SEGMENTS
                    or alias.name.startswith("__")
                ):
                    raise ASTSecurityError(
                        f"Disallowed imported symbol '{alias.name}' from '{module_name}'."
                    )
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in BLOCKED_CALL_NAMES or node.func.id.startswith("__"):
                    raise ASTSecurityError(f"Blocked builtin call '{node.func.id}()'.")
            elif isinstance(node.func, ast.Attribute):
                if (
                    node.func.attr in BLOCKED_CALL_NAMES
                    or node.func.attr in BLOCKED_DUNDER_ATTRS
                    or node.func.attr in BLOCKED_ATTR_NAMES
                    or node.func.attr.startswith("__")
                ):
                    raise ASTSecurityError(f"Blocked attribute call '.{node.func.attr}()'.")
        elif isinstance(node, ast.Attribute):
            if (
                node.attr.startswith("__")
                or node.attr in BLOCKED_DUNDER_ATTRS
                or node.attr in BLOCKED_ATTR_NAMES
            ):
                raise ASTSecurityError(f"Blocked attribute access '.{node.attr}'.")
        elif isinstance(node, ast.Name):
            if (
                (node.id in BLOCKED_CALL_NAMES or node.id.startswith("__"))
                and isinstance(node.ctx, ast.Load)
            ):
                raise ASTSecurityError(f"Reference to blocked identifier '{node.id}'.")
        elif isinstance(node, ast.FunctionDef) and node.name == "decompose_orders":
            found_decompose = True
            arg_names = tuple(a.arg for a in node.args.args)
            if (
                arg_names != EXPECTED_SIGNATURE_ARGS
                or bool(node.args.posonlyargs)
                or bool(node.args.kwonlyargs)
                or node.args.vararg is not None
                or node.args.kwarg is not None
            ):
                raise ASTSecurityError(
                    f"decompose_orders must have exact parameters {EXPECTED_SIGNATURE_ARGS} "
                    f"(no *args/**kwargs/kw-only args), got {arg_names}."
                )

    if not found_decompose:
        raise ASTSecurityError("Candidate code must define 'def decompose_orders(...)'.")

    return tree


def _compile_sandbox_function(code: str) -> Callable[..., list[list[int]]]:
    """Validate AST and compile candidate code in restricted namespace."""
    validate_heuristic_ast(code)
    sandbox_globals: dict[str, Any] = {
        "__builtins__": _make_safe_builtins(),
        "np": np,
        "math": math,
    }
    compiled = compile(code, filename="<evolved_heuristic>", mode="exec")
    exec(compiled, sandbox_globals)  # noqa: S102 - AST-validated restricted execution
    func = sandbox_globals.get("decompose_orders")
    if not callable(func):
        raise ASTSecurityError("Compiled code did not expose a callable 'decompose_orders'.")
    return func


def _sandbox_worker(
    code: str,
    payload: tuple[int, np.ndarray, int, np.ndarray, np.ndarray, np.ndarray],
    check_determinism: bool,
    ready_event: Any,
    result_queue: Any,
) -> None:
    """Subprocess entrypoint for OS-enforced timeout execution on Windows 11."""
    try:
        # Warm allowed scientific modules before signaling ready so Windows cold-import
        # latency does not unfairly consume the candidate execution timeout.
        if "scipy" in code:
            import scipy  # noqa: F401
        ready_event.set()

        func = _compile_sandbox_function(code)
        num_nodes, demands, cap, tw, service, t_mat = payload

        t0 = time.perf_counter()
        raw_clusters = func(
            num_nodes,
            demands.copy(),
            int(cap),
            tw.copy(),
            service.copy(),
            t_mat.copy(),
        )
        elapsed = time.perf_counter() - t0

        valid, msg = validate_partition(raw_clusters, num_nodes)
        if not valid:
            result_queue.put(("error", f"Partition validation failed: {msg}", elapsed, True))
            return

        cleaned = [[int(x) for x in cluster] for cluster in raw_clusters]

        is_det = True
        if check_determinism:
            second = func(
                num_nodes,
                demands.copy(),
                int(cap),
                tw.copy(),
                service.copy(),
                t_mat.copy(),
            )
            valid2, _ = validate_partition(second, num_nodes)
            if not valid2:
                is_det = False
            else:
                cleaned2 = [[int(x) for x in cluster] for cluster in second]
                is_det = cleaned == cleaned2

        result_queue.put(("ok", cleaned, elapsed, is_det))
    except Exception as exc:
        ready_event.set()
        result_queue.put(("error", f"{type(exc).__name__}: {exc}", 0.0, False))


def execute_heuristic_in_sandbox(
    code: str,
    num_nodes: int,
    demands: np.ndarray,
    vehicle_capacity: int,
    time_windows: np.ndarray,
    service_times: np.ndarray,
    travel_time_matrix: np.ndarray,
    timeout_sec: float = 8.0,
    check_determinism: bool = False,
    isolate_process: bool = True,
) -> SandboxExecutionResult:
    """Validate AST and execute decompose_orders safely with timeout & partition checks."""
    # Always run AST check first in-process (fast rejection of unsafe code)
    try:
        validate_heuristic_ast(code)
    except ASTSecurityError as exc:
        return SandboxExecutionResult(
            success=False,
            clusters=None,
            runtime_sec=0.0,
            error_message=str(exc),
            is_deterministic=False,
        )

    if not isolate_process:
        try:
            func = _compile_sandbox_function(code)
            t0 = time.perf_counter()
            raw_clusters = func(
                num_nodes,
                demands.copy(),
                int(vehicle_capacity),
                time_windows.copy(),
                service_times.copy(),
                travel_time_matrix.copy(),
            )
            elapsed = time.perf_counter() - t0
            valid, msg = validate_partition(raw_clusters, num_nodes)
            if not valid:
                return SandboxExecutionResult(
                    success=False,
                    clusters=None,
                    runtime_sec=elapsed,
                    error_message=f"Partition validation failed: {msg}",
                    is_deterministic=False,
                )
            cleaned = [[int(x) for x in c] for c in raw_clusters]
            is_det = True
            if check_determinism:
                second = func(
                    num_nodes,
                    demands.copy(),
                    int(vehicle_capacity),
                    time_windows.copy(),
                    service_times.copy(),
                    travel_time_matrix.copy(),
                )
                cleaned2 = [[int(x) for x in c] for c in second]
                is_det = cleaned == cleaned2
            return SandboxExecutionResult(
                success=True,
                clusters=cleaned,
                runtime_sec=elapsed,
                error_message="" if is_det else "Non-deterministic heuristic output detected.",
                is_deterministic=is_det,
            )
        except Exception as exc:
            return SandboxExecutionResult(
                success=False,
                clusters=None,
                runtime_sec=0.0,
                error_message=f"{type(exc).__name__}: {exc}",
                is_deterministic=False,
            )

    # OS-level process isolation so infinite loops are forcibly terminated cleanly on Windows 11
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    ready_event = ctx.Event()
    payload = (
        int(num_nodes),
        np.asarray(demands, dtype=np.int64),
        int(vehicle_capacity),
        np.asarray(time_windows, dtype=np.float64),
        np.asarray(service_times, dtype=np.float64),
        np.asarray(travel_time_matrix, dtype=np.float64),
    )
    proc = ctx.Process(
        target=_sandbox_worker,
        args=(code, payload, check_determinism, ready_event, queue),
    )
    proc.start()
    # Allow Windows subprocess spawn & allowed-library warm-up before enforcing execution timeout
    ready_event.wait(timeout=15.0)
    proc.join(timeout=timeout_sec)

    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=2.0)
        return SandboxExecutionResult(
            success=False,
            clusters=None,
            runtime_sec=timeout_sec,
            error_message=f"Sandbox execution timed out after {timeout_sec:.2f}s.",
            is_deterministic=False,
        )

    try:
        status, data, elapsed, is_det = queue.get(timeout=2.0)
    except QueueEmpty:
        return SandboxExecutionResult(
            success=False,
            clusters=None,
            runtime_sec=0.0,
            error_message="Sandbox subprocess terminated without returning a result.",
            is_deterministic=False,
        )

    if status == "ok":
        return SandboxExecutionResult(
            success=True,
            clusters=data,
            runtime_sec=float(elapsed),
            error_message="" if is_det else "Non-deterministic heuristic output detected.",
            is_deterministic=bool(is_det),
        )
    return SandboxExecutionResult(
        success=False,
        clusters=None,
        runtime_sec=float(elapsed),
        error_message=str(data),
        is_deterministic=bool(is_det),
    )


def load_heuristic_callable(code: str) -> Callable[..., list[list[int]]]:
    """Validate and return an in-process callable for an already vetted heuristic."""
    return _compile_sandbox_function(code)
