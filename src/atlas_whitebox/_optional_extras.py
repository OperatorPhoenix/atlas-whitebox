"""Lazy-on-use optional extra guards for `atlas-whitebox`.

Core exact-read verification, Semantic C14 v3 certificates, companion exact-Q audits,
and resumable stream audits require strictly `numpy` and `verification-kernel`.
Optional heavy libraries (`torch`, `transformers`, `safetensors`, `scipy`, `sympy`)
are loaded strictly on demand via `importlib.import_module` so `import atlas_whitebox`
and full submodule sweeps succeed cleanly in a `0`-`torch` environment.
"""
from __future__ import annotations

import importlib
from typing import Any


class OptionalDependencyError(ImportError):
    """Raised when an optional extra (`[torch]`, `[hf]`, `[symbolic]`) is invoked without being installed."""

    def __init__(self, module_name: str, extra: str) -> None:
        self.module_name = module_name
        self.extra = extra
        super().__init__(
            f"Optional dependency {module_name!r} is required for this adapter. "
            f"Install with: pip install 'atlas-whitebox[{extra}]'"
        )


class _OptionalTorchModuleBase:
    """Placeholder base class allowing subclass declarations without importing `torch`."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise OptionalDependencyError("torch", "torch")


class _OptionalNoOpDecorator:
    """Placeholder decorator/context-manager for `@torch.no_grad()` / `@torch.inference_mode()`."""

    def __init__(self, module_name: str, extra: str) -> None:
        self._module_name = module_name
        self._extra = extra

    def __call__(self, fn: Any) -> Any:
        mod_name = self._module_name
        extra = self._extra

        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            try:
                real_mod = importlib.import_module(mod_name)
            except ImportError as exc:
                raise OptionalDependencyError(mod_name, extra) from exc
            if hasattr(real_mod, "inference_mode"):
                with real_mod.inference_mode():
                    return fn(*args, **kwargs)
            return fn(*args, **kwargs)

        _wrapped.__name__ = getattr(fn, "__name__", "_wrapped")
        _wrapped.__doc__ = getattr(fn, "__doc__", None)
        return _wrapped

    def __enter__(self) -> Any:
        raise OptionalDependencyError(self._module_name, self._extra)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False


class _LazyOptionalProxy:
    """Lazy attribute-chaining proxy that never triggers optional imports at module import time."""

    def __init__(self, module_name: str, attr_path: tuple[str, ...] = (), extra: str = "all") -> None:
        object.__setattr__(self, "_wb_module_name", module_name)
        object.__setattr__(self, "_wb_attr_path", attr_path)
        object.__setattr__(self, "_wb_extra", extra)

    def _resolve_real(self) -> Any:
        mod_name: str = object.__getattribute__(self, "_wb_module_name")
        attr_path: tuple[str, ...] = object.__getattribute__(self, "_wb_attr_path")
        extra: str = object.__getattribute__(self, "_wb_extra")
        try:
            obj: Any = importlib.import_module(mod_name)
        except ImportError as exc:
            raise OptionalDependencyError(mod_name, extra) from exc
        for part in attr_path:
            obj = getattr(obj, part)
        return obj

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        mod_name: str = object.__getattribute__(self, "_wb_module_name")
        attr_path: tuple[str, ...] = object.__getattribute__(self, "_wb_attr_path")
        extra: str = object.__getattribute__(self, "_wb_extra")
        full_path = attr_path + (name,)
        if mod_name.split(".", 1)[0] == "torch" and name == "Module":
            return _OptionalTorchModuleBase
        return _LazyOptionalProxy(mod_name, full_path, extra)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        mod_name: str = object.__getattribute__(self, "_wb_module_name")
        attr_path: tuple[str, ...] = object.__getattribute__(self, "_wb_attr_path")
        extra: str = object.__getattribute__(self, "_wb_extra")
        if mod_name.split(".", 1)[0] == "torch" and attr_path and attr_path[-1] in ("no_grad", "inference_mode"):
            if not args and not kwargs:
                return _OptionalNoOpDecorator(mod_name, extra)
        real = self._resolve_real()
        return real(*args, **kwargs)

    def __getitem__(self, item: Any) -> Any:
        if isinstance(item, int):
            raise IndexError(item)
        return self

    def __iter__(self) -> Any:
        return iter(())

    def __or__(self, other: Any) -> Any:
        return self

    def __ror__(self, other: Any) -> Any:
        return self

    def __repr__(self) -> str:
        mod_name: str = object.__getattribute__(self, "_wb_module_name")
        attr_path: tuple[str, ...] = object.__getattribute__(self, "_wb_attr_path")
        suffix = "." + ".".join(attr_path) if attr_path else ""
        return f"<LazyOptionalProxy {mod_name}{suffix}>"


def _try_compat_shim(module_name: str, attr_name: str | None = None) -> tuple[bool, Any]:
    from . import _compat_shims

    return _compat_shims.resolve_compat(module_name, attr_name)


def import_optional(module_name: str, *, extra: str = "all") -> Any:
    ok, val = _try_compat_shim(module_name, None)
    if ok:
        return val
    return _LazyOptionalProxy(module_name, (), extra)


def from_optional_one(module_name: str, attr_name: str, *, extra: str = "all") -> Any:
    ok, val = _try_compat_shim(module_name, attr_name)
    if ok:
        return val
    if module_name.split(".", 1)[0] == "torch" and attr_name == "Module":
        return _OptionalTorchModuleBase
    return _LazyOptionalProxy(module_name, (attr_name,), extra)
