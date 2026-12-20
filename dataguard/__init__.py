"""Small, dependency-free tools for tabular data quality and drift."""
from .core import analyze, compare, read_csv

__version__ = "0.1.0"
__all__ = ["analyze", "compare", "read_csv"]
