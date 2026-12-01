"""
Container smoke test for the Hugging Face Space image
------------------------------------------------------
Runs inside the built Docker image in CI (see .github/workflows/ci.yml):

    docker run --rm alphasignal:ci python scripts/smoke_test.py

1. Imports the heavy runtime libraries, so a broken or incompatible
   dependency (e.g. a pyarrow that needs NumPy 2) fails here.
2. Runs app_deploy.py headlessly with Streamlit's AppTest, with no
   GROQ_API_KEY, so the app renders the cached AAPL demo data exactly
   as it does on first load in the Space.
3. Exits non-zero if the app raised any exception or did not render the
   cached data.

Kept outside tests/ on purpose: it needs the full runtime image, while
the unit tests run with requirements-dev.txt only.
"""

import importlib
import os
import sys
from pathlib import Path

# `streamlit run app_deploy.py` puts the app's directory on sys.path, which is how
# `from src...` imports resolve. AppTest does not, and `python scripts/smoke_test.py`
# adds scripts/ instead, so add the repository root (and run from it) explicitly.
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)   # load_cached() uses relative paths like data/processed/

RUNTIME_MODULES = ["numpy", "pyarrow", "pandas", "chromadb", "groq", "streamlit"]


def check_imports() -> None:
    for name in RUNTIME_MODULES:
        module = importlib.import_module(name)
        print(f"  import {name:<10} {getattr(module, '__version__', '?')}")


def check_app() -> list[str]:
    from streamlit.testing.v1 import AppTest

    # Simulate the Space with no secret set: the app must fall back to cached data.
    os.environ.pop("GROQ_API_KEY", None)

    at = AppTest.from_file("app_deploy.py", default_timeout=120).run()

    failures = [f"app raised: {e.message}" for e in at.exception]

    metrics = {m.label: m.value for m in at.metric}
    print(f"  metrics: {metrics}")
    if metrics.get("Total Revenue", "N/A") == "N/A":
        failures.append("cached financials not loaded (Total Revenue is N/A)")
    if len(at.dataframe) == 0:
        failures.append("no st.dataframe rendered (pyarrow serialization not exercised)")

    return failures


def main() -> int:
    print("Smoke test: imports")
    check_imports()

    print("Smoke test: app_deploy.py with AppTest (no GROQ_API_KEY)")
    failures = check_app()

    if failures:
        print("SMOKE TEST FAILED")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("SMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
