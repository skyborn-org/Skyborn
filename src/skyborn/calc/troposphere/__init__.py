"""
Troposphere calculation module.

This module provides WMO tropopause height calculation functionality
for atmospheric science research.

Main Functions:
    trop_wmo : WMO tropopause calculation for numpy arrays
    trop_wmo_profile : WMO tropopause calculation for 1D profiles

For xarray interface:
    >>> from skyborn.calc.troposphere.xarray import trop_wmo
"""

from ..._package_alias import register_module_alias
from . import xarray as xarray
from .core import trop_wmo, trop_wmo_profile
from .core import tropopause_height as tropopause_height

register_module_alias(
    "skyborn.calc.troposphere.tropopause_height",
    "skybornbackend.calc.troposphere.tropopause_height",
    distribution="skyborn-backend",
    install_hint="pip install skyborn-backend",
)

__all__ = ["trop_wmo", "trop_wmo_profile"]
