"""streamspray: particle-spray stellar streams (Fardal+2015 and Chen+2025 release laws) with AGAMA."""
from .release import chen_parameters, release_chen, release_fardal, tidal_frame
from .spray import T_MYR, make_stream

__all__ = ["make_stream", "tidal_frame", "release_chen", "release_fardal", "chen_parameters", "T_MYR"]
__version__ = "0.1.0"
