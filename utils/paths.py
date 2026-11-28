"""Canonical raw-CSV path builder.

The method name in the file name is sanitized the same way everywhere, so the
runners and the analysis scripts always agree on the file name.
"""

import os
import re


def sanitize_method_name(method):
    return re.sub(r"[^\w\-]", "_", method)


def raw_csv_path(out_dir, info_model, method, variant=None):
    """Return ``<out_dir>/raw_<cell tag>__<method>[@<variant>].csv``."""
    safe = sanitize_method_name(method)
    if variant is not None:
        safe = f"{safe}@{variant}"
    return os.path.join(out_dir, f"raw_{info_model}__{safe}.csv")
