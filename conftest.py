"""Make `pytest` work from the repo root without installing the package.

Its only job is to exist: pytest puts the directory holding the top-level
conftest on `sys.path`, which is what lets `from src.evals import ...` resolve.
It also pins the working directory to the repo root, because some frozen outputs
embed the relative paths they were generated with.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

#: Anything that reaches an API needs a key. The test suite must never have a usable
#: one, so tests run with an obviously invalid sentinel: an accidental call dies
#: on HTTP 401 instead of spending money. BOTH providers' variables are covered —
#: a belt that named only one would leave the other live the moment LLM_PROVIDER
#: moved, and the repo now has two.
for _key_var in ("OPENROUTER_API_KEY", "DEEPSEEK_API_KEY"):
    os.environ[_key_var] = "sk-INVALID-SENTINEL-VERIFY-FROZEN"
os.chdir(ROOT)
