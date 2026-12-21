"""Compare freshly reproduced numerical tables with the archived project outputs."""
from pathlib import Path
import sys
import pandas as pd

root = Path(__file__).resolve().parent
expected = root / "reference_results"
actual = root / "reproduced"
failures = []
for reference in sorted(expected.glob("*.csv")):
    target = actual / reference.name
    try:
        pd.testing.assert_frame_equal(
            pd.read_csv(reference),
            pd.read_csv(target),
            check_exact=False,
            rtol=1e-9,
            atol=1e-10,
        )
        print("PASS", reference.name)
    except (AssertionError, FileNotFoundError) as exc:
        print("FAIL", reference.name, str(exc))
        failures.append(reference.name)
print(f"{len(list(expected.glob('*.csv'))) - len(failures)} reference tables matched.")
sys.exit(bool(failures))
