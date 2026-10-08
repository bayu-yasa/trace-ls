"""Convert the dissertation workbook sheets into the CSV inputs of TRACE-LS.

Usage
    python scripts/prepare_inputs.py Dataset_Publik_Disertasi_Longsor_Jawa_Barat.xlsx data/

Writes data/NASA_GLC_WJ_Raw.csv and data/UGLC_Java_Raw.csv and prints the
SHA-256 of the workbook and of each CSV, plus the column names found, so that
any column-mapping problem is visible before the workflow is run.
"""
import hashlib
import sys
from pathlib import Path

import pandas as pd

SHEETS = {"NASA_GLC_WJ_Raw": "NASA_GLC_WJ_Raw.csv", "UGLC_Java_Raw": "UGLC_Java_Raw.csv"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    wb, out = Path(sys.argv[1]), Path(sys.argv[2] if len(sys.argv) > 2 else "data")
    out.mkdir(parents=True, exist_ok=True)
    print(f"workbook  {wb.name}  sha256={sha256(wb)}")
    xl = pd.ExcelFile(wb)
    print("sheets:", xl.sheet_names)
    for sheet, fname in SHEETS.items():
        if sheet not in xl.sheet_names:
            print(f"!! sheet {sheet} not found")
            continue
        df = xl.parse(sheet)
        f = out / fname
        df.to_csv(f, index=False)
        print(f"{sheet:18s} rows={len(df):5d} -> {f}  sha256={sha256(f)}")
        print("   columns:", list(df.columns))
    return 0


if __name__ == "__main__":
    sys.exit(main())
