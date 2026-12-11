"""
Build `it_fuel_weekly.csv`: weekly Italian pump prices (taxes included) from the EU Weekly Oil Bulletin.

Run once to refresh the snapshot: `uv run --no-project python examples/fuel_prices/data/build_it_fuel.py`.
The notebooks read the committed CSV, so they never depend on this URL staying alive.
"""

from pathlib import Path
import pandas as pd

# EU Weekly Oil Bulletin, full price history since 2005 (one row per Monday, EUR per 1000 L)
WOB_URL = ("https://energy.ec.europa.eu/document/download/906e60ca-8b6a-44e7-8589-652854d2fd3f_en"
           "?filename=Weekly_Oil_Bulletin_Prices_History_maticni_4web.xlsx")
OUT = Path(__file__).with_name("it_fuel_weekly.csv")


def main():
    # Row 0 holds the machine-readable column names; rows 1-2 are labels and units
    df = pd.read_excel(WOB_URL, sheet_name="Prices with taxes", header=0, skiprows=[1, 2])
    df = df.rename(columns={df.columns[0]: "date"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).set_index("date").sort_index()

    # Italian petrol (Euro-super 95) and diesel, converted to EUR/L
    cols = {"IT_price_with_tax_euro95": "petrol", "IT_price_with_tax_diesel": "diesel"}
    df = df[list(cols)].rename(columns=cols).astype(float) / 1000

    # No bulletin in some holiday weeks: put every Monday on the grid, then fill linearly in time
    df = df.asfreq("W-MON")
    df["interpolated"] = df["diesel"].isna() | df["petrol"].isna()
    df[["petrol", "diesel"]] = df[["petrol", "diesel"]].interpolate(method="time")

    df.index.name = "date"
    df.round(4).to_csv(OUT)
    print(f"Wrote {OUT.name}: {len(df)} weeks, {df.index[0].date()} to {df.index[-1].date()}, "
          f"{int(df['interpolated'].sum())} interpolated")


if __name__ == "__main__":
    main()
