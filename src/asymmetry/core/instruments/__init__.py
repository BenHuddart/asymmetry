"""Sourced instrument declarations and pure geometry expansion."""

from asymmetry.core.instruments.isis_emu import PROFILE as _EMU
from asymmetry.core.instruments.isis_hifi import PROFILE as _HIFI
from asymmetry.core.instruments.isis_musr import PROFILE as _MUSR
from asymmetry.core.instruments.psi_alc import PROFILE as _ALC
from asymmetry.core.instruments.psi_dolly import PROFILE as _DOLLY
from asymmetry.core.instruments.psi_flame import PROFILE as _FLAME
from asymmetry.core.instruments.psi_gpd import PROFILE as _GPD
from asymmetry.core.instruments.psi_gps import PROFILE as _GPS
from asymmetry.core.instruments.psi_hal9500 import PROFILE as _HAL9500
from asymmetry.core.instruments.psi_lem import PROFILE as _LEM
from asymmetry.core.instruments.psi_ltf import PROFILE as _LTF
from asymmetry.core.instruments.resolve import layout_from_profile
from asymmetry.core.instruments.schema import InstrumentProfile

#: ISIS EMU spectrometer profile.
EMU: InstrumentProfile = _EMU
#: ISIS HiFi spectrometer profile.
HIFI: InstrumentProfile = _HIFI
#: ISIS MuSR spectrometer profile.
MUSR: InstrumentProfile = _MUSR
#: PSI GPS spectrometer profile.
GPS: InstrumentProfile = _GPS
#: PSI FLAME spectrometer profile.
FLAME: InstrumentProfile = _FLAME
#: PSI HAL-9500 spectrometer profile.
HAL9500: InstrumentProfile = _HAL9500
#: PSI LTF spectrometer profile.
LTF: InstrumentProfile = _LTF
#: PSI GPD spectrometer profile.
GPD: InstrumentProfile = _GPD
#: PSI DOLLY spectrometer profile.
DOLLY: InstrumentProfile = _DOLLY
#: PSI ALC spectrometer profile.
ALC: InstrumentProfile = _ALC
#: PSI LEM spectrometer profile.
LEM: InstrumentProfile = _LEM

__all__ = [
    "EMU",
    "HIFI",
    "MUSR",
    "GPS",
    "FLAME",
    "HAL9500",
    "LTF",
    "GPD",
    "DOLLY",
    "ALC",
    "LEM",
    "InstrumentProfile",
    "layout_from_profile",
]
