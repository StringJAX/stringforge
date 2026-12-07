r"""
Read-only audit of the Hugging Face dataset ``cy-database`` (sub-datasets ``tdf``, ``cicy``, ``kklt`` and ``toric``).

This package lives in ``tools/`` of the ``stringforge`` repository and is not part of the installed ``stringforge``
package. Run it through ``tools/audit_cy_database.py``; see ``tools/README.md``.
"""

from . import core, mutants, references  # noqa: F401
# importing the check modules registers their checks, in this order
from . import checks_hub, checks_meta, checks_tdf, checks_kklt_cicy, checks_gv, checks_toric  # noqa: F401,E402

__all__ = ["core", "mutants", "references"]
