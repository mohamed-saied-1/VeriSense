"""Research-only DeepPrint integration primitives.

The runtime stays fail-closed until a license-verified encoder checkpoint and
validation-trained verifier package are installed locally.
"""

from .pair_features import build_pair_features
from .template_builder import aggregate_references

__all__ = ["build_pair_features", "aggregate_references"]
