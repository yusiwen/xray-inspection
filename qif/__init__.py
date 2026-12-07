"""qif - quality inspection framework.

The book (`labs/`) teaches the method on tyres, one topic per lab, deliberately
spelled out. This package is the other half of PLAN-QIF: the same method with the
domain-specific parts pushed into adapters, so a second workpiece is a new
adapter instead of a new pipeline.

Nothing here imports `labs`. The two trees only meet in
`qif/tests/test_regression_numbers.py`, which asserts that both produce the same
numbers.
"""

__all__ = ["schema", "taxonomy"]
__version__ = "0.1.0"
