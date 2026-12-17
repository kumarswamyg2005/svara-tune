"""Write reports/RESULTS.md and reports/figures/* from every runs/*/results.json.

uv run python scripts/report.py
"""

from svara.report import build

if __name__ == "__main__":
    build()
    print("wrote reports/RESULTS.md and reports/figures/")
