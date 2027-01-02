"""Zero-copy subpackage aliasing for extracted Skyborn packages."""

from __future__ import annotations

import importlib
import importlib.util
import sys
from dataclasses import dataclass
from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import ModuleSpec
from types import ModuleType


@dataclass(frozen=True)
class _CompanionMetadata:
    """Distribution and installation guidance for an extracted companion package."""

    distribution: str
    install_hint: str | None = None


@dataclass(frozen=True)
class _AliasTarget:
    """Target mapping and optional companion metadata for a registered alias."""

    target: str
    distribution: str | None = None
    install_hint: str | None = None


_DEFAULT_COMPANIONS: dict[str, _CompanionMetadata] = {
    "skybornplot": _CompanionMetadata(
        distribution="skyborn-plot",
        install_hint="pip install skyborn-plot",
    ),
    "skybornspharm": _CompanionMetadata(
        distribution="skyborn-spharm",
        install_hint="pip install skyborn-spharm",
    ),
    "skybornbackend": _CompanionMetadata(
        distribution="skyborn-backend",
        install_hint="pip install skyborn-backend",
    ),
}


def _resolve_companion_metadata(
    target_root: str,
    *,
    distribution: str | None = None,
    install_hint: str | None = None,
) -> tuple[str | None, str | None]:
    """Resolve PyPI distribution name and install hint for a companion root module."""

    default_meta = _DEFAULT_COMPANIONS.get(target_root)
    dist = distribution or (default_meta.distribution if default_meta else None)
    hint = install_hint or (
        f"pip install {dist}"
        if dist
        else (default_meta.install_hint if default_meta else None)
    )
    return dist, hint


def _build_missing_companion_error(
    alias_name: str,
    target_root: str,
    *,
    distribution: str | None = None,
    install_hint: str | None = None,
) -> ModuleNotFoundError:
    """Build an actionable ModuleNotFoundError for a missing companion package."""

    dist, hint = _resolve_companion_metadata(
        target_root,
        distribution=distribution,
        install_hint=install_hint,
    )
    if dist and hint:
        message = (
            f"{alias_name} requires the companion package '{dist}' "
            f"(module '{target_root}'). Install it with `{hint}`."
        )
    elif dist:
        message = (
            f"{alias_name} requires the companion package '{dist}' "
            f"(module '{target_root}')."
        )
    elif hint:
        message = (
            f"{alias_name} requires the companion module '{target_root}'. "
            f"Install it with `{hint}`."
        )
    else:
        message = f"No module named {target_root!r}"
    return ModuleNotFoundError(message, name=target_root)


def _is_root_available(target_root: str) -> bool:
    """Return True if the top-level companion package can be found/imported."""

    if target_root in sys.modules:
        return sys.modules[target_root] is not None
    try:
        return importlib.util.find_spec(target_root) is not None
    except ModuleNotFoundError:
        return False


def _is_missing_companion(exc: ModuleNotFoundError, target_root: str) -> bool:
    """Return True if ``exc`` indicates that ``target_root`` itself is absent."""

    return exc.name == target_root or not _is_root_available(target_root)


def import_companion_module(
    target_name: str,
    *,
    alias_name: str | None = None,
    distribution: str | None = None,
    install_hint: str | None = None,
) -> ModuleType:
    """Import a companion package/module with actionable install guidance if absent."""

    target_root = target_name.split(".", 1)[0]
    public_name = alias_name or target_name
    try:
        return importlib.import_module(target_name)
    except ModuleNotFoundError as exc:
        if _is_missing_companion(exc, target_root):
            raise _build_missing_companion_error(
                public_name,
                target_root,
                distribution=distribution,
                install_hint=install_hint,
            ) from exc
        raise


class _SubpackageAliasLoader(Loader):
    """Loader that maps ``alias.*`` directly onto existing ``target.*`` modules."""

    def __init__(self, alias_name: str, target_name: str) -> None:
        self.alias_name = alias_name
        self.target_name = target_name
        self._saved_attrs: dict[int, tuple[str, str | None, ModuleSpec | None]] = {}

    def create_module(self, spec: ModuleSpec) -> ModuleType:
        module = importlib.import_module(self.target_name)
        self._saved_attrs[id(module)] = (
            module.__name__,
            module.__package__,
            module.__spec__,
        )
        return module

    def exec_module(self, module: ModuleType) -> None:
        saved = self._saved_attrs.pop(id(module), None)
        if saved is not None:
            orig_name, orig_package, orig_spec = saved
            module.__name__ = orig_name
            module.__package__ = orig_package
            module.__spec__ = orig_spec
        sys.modules[self.alias_name] = module


class _SubpackageAliasFinder(MetaPathFinder):
    """Meta-path finder redirecting legacy package subtrees/modules to external packages."""

    def __init__(self) -> None:
        self.mappings: dict[str, _AliasTarget] = {}
        self.exact_mappings: dict[str, _AliasTarget] = {}

    def register(
        self,
        alias_prefix: str,
        target_prefix: str,
        *,
        distribution: str | None = None,
        install_hint: str | None = None,
    ) -> None:
        self.mappings[alias_prefix] = _AliasTarget(
            target=target_prefix,
            distribution=distribution,
            install_hint=install_hint,
        )

    def register_exact(
        self,
        alias_name: str,
        target_name: str,
        *,
        distribution: str | None = None,
        install_hint: str | None = None,
    ) -> None:
        self.exact_mappings[alias_name] = _AliasTarget(
            target=target_name,
            distribution=distribution,
            install_hint=install_hint,
        )

    def find_spec(self, fullname: str, path=None, target=None) -> ModuleSpec | None:
        entry = self.exact_mappings.get(fullname)
        target_name: str | None = entry.target if entry is not None else None
        if target_name is None:
            for alias_prefix, mapped in self.mappings.items():
                prefix = f"{alias_prefix}."
                if fullname.startswith(prefix):
                    suffix = fullname[len(prefix) :]
                    entry = mapped
                    target_name = f"{mapped.target}.{suffix}"
                    break
        if target_name is None or entry is None:
            return None

        target_root = target_name.split(".", 1)[0]
        try:
            target_spec = importlib.util.find_spec(target_name)
        except ModuleNotFoundError as exc:
            if _is_missing_companion(exc, target_root):
                raise _build_missing_companion_error(
                    fullname,
                    target_root,
                    distribution=entry.distribution,
                    install_hint=entry.install_hint,
                ) from exc
            raise

        if target_spec is None:
            if target_name == target_root:
                dist, hint = _resolve_companion_metadata(
                    target_root,
                    distribution=entry.distribution,
                    install_hint=entry.install_hint,
                )
                if dist or hint:
                    raise _build_missing_companion_error(
                        fullname,
                        target_root,
                        distribution=dist,
                        install_hint=hint,
                    )
            return None
        loader = _SubpackageAliasLoader(fullname, target_name)
        search_locations = target_spec.submodule_search_locations
        is_pkg = search_locations is not None
        spec = ModuleSpec(fullname, loader, is_package=is_pkg)
        if search_locations is not None:
            spec.submodule_search_locations = list(search_locations)
        return spec


_ALIAS_FINDER = _SubpackageAliasFinder()


def register_subpackage_alias(
    alias_prefix: str,
    target_prefix: str,
    *,
    distribution: str | None = None,
    install_hint: str | None = None,
) -> None:
    """Register ``alias_prefix.*`` to resolve transparently to ``target_prefix.*``."""
    _ALIAS_FINDER.register(
        alias_prefix,
        target_prefix,
        distribution=distribution,
        install_hint=install_hint,
    )
    if _ALIAS_FINDER not in sys.meta_path:
        sys.meta_path.insert(0, _ALIAS_FINDER)


def register_module_alias(
    alias_name: str,
    target_name: str,
    *,
    distribution: str | None = None,
    install_hint: str | None = None,
) -> None:
    """Register exact module ``alias_name`` to resolve to ``target_name``."""
    _ALIAS_FINDER.register_exact(
        alias_name,
        target_name,
        distribution=distribution,
        install_hint=install_hint,
    )
    if _ALIAS_FINDER not in sys.meta_path:
        sys.meta_path.insert(0, _ALIAS_FINDER)
