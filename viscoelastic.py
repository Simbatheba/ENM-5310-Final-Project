"""Use the modules in code/ as the viscoelastic package."""

from pathlib import Path

# Keep 'import code' available for Python's standard library and debugger.
__path__ = [str(Path(__file__).resolve().with_name("code"))]
