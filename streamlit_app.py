"""Entry point for a hosted demo (Streamlit Community Cloud looks for this file).

Runs the dashboard in demo mode: seeded demo data only, no API key, no
provider calls. Locally, run the real dashboard with:
    python -m streamlit run dashboard/app.py
"""

import os
import runpy
from pathlib import Path

os.environ["WATCHDOG_DEMO"] = "1"
runpy.run_path(str(Path(__file__).resolve().parent / "dashboard" / "app.py"), run_name="__main__")
