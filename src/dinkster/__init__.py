"""Dinkster umbrella development package.

Pack authors should use the stable, frozen extension surface in ``dinkster_api.v1``.
Other umbrella-package modules remain pre-release."""

from importlib.metadata import version

__version__ = version("dinkster")
