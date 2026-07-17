"""SceneAPI matching-backend plugin bundle (Vismatch + hloc).

Providers live in the ``sceneapi_match.vismatch`` and ``sceneapi_match.hloc``
subpackages; each keeps the module layout of the plugin repo it was ported
from. Nothing is re-exported here so that importing one provider never pays
for the other's dependencies.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
