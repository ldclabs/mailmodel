from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
import sys

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py as _build_py

try:
    from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:  # pragma: no cover
    try:
        from wheel.bdist_wheel import bdist_wheel as _bdist_wheel
    except ImportError:  # pragma: no cover
        _bdist_wheel = None


def _lib_filename() -> str:
    if sys.platform == "darwin":
        return "libmailmodel.dylib"
    if sys.platform == "win32":
        return "mailmodel.dll"
    return "libmailmodel.so"


def _ensure_native_lib() -> pathlib.Path:
    pkg_root = pathlib.Path(__file__).resolve().parent
    native_dir = pkg_root / "src" / "mailmodel" / "_native"
    native_dir.mkdir(parents=True, exist_ok=True)
    lib_name = _lib_filename()
    dest = native_dir / lib_name

    workspace_root = pkg_root.parent.parent
    if (workspace_root / "Cargo.toml").is_file():
        subprocess.run(
            ["cargo", "build", "--release", "-p", "mailmodel-ffi"],
            cwd=workspace_root,
            check=True,
        )
        meta_raw = subprocess.check_output(
            ["cargo", "metadata", "--no-deps", "--format-version", "1"],
            cwd=workspace_root,
            text=True,
        )
        target_dir = pathlib.Path(json.loads(meta_raw)["target_directory"])
        built = target_dir / "release" / lib_name
        shutil.copy2(built, dest)

    if not dest.is_file():
        raise FileNotFoundError(f"Native mailmodel library not found at {dest}")
    return dest


class BinaryDistribution(Distribution):
    """Mark distribution as non-pure so native shared libraries land in platlib."""

    def has_ext_modules(self) -> bool:
        return True


class BuildPy(_build_py):
    def run(self) -> None:
        _ensure_native_lib()
        super().run()


cmdclass: dict[str, type] = {"build_py": BuildPy}

if _bdist_wheel is not None:

    class BdistWheel(_bdist_wheel):
        def finalize_options(self) -> None:
            super().finalize_options()
            self.root_is_pure = False

        def get_tag(self) -> tuple[str, str, str]:
            _, _, plat = super().get_tag()
            return ("py3", "none", plat)

    cmdclass["bdist_wheel"] = BdistWheel


setup(cmdclass=cmdclass, distclass=BinaryDistribution)
