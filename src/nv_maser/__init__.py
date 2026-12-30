"""NV Maser Digital Twin — active magnetic shimming simulation."""
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _installed_version

# The version is declared once, in pyproject.toml. The command line, the API
# and this attribute all read the installed package metadata.
try:
    __version__ = _installed_version("nv-maser-twin")
except PackageNotFoundError:  # source tree on sys.path, package never installed
    __version__ = "0+unknown"
