"""
DS 2043 Data Processing Workshop I
Dogecoin Data Analytics | Integrated group project script

This script combines the work of Members A through E.
A. Read, inspect and clean the DOGE and BTCUSDT source data.
B. Calculate historical maximum High and minimum Low with matching dates.
C. Calculate daily High values and draw linear-scale charts.
D. Draw logarithmic charts and linear/log comparisons.
E. Compare daily High ranges over each sample and the dates observed for both.

DOGE comes from the course CSV. Its quote currency is unspecified.
BTC comes from Binance Public Data, BTCUSDT Spot, 1-day klines (UTC).
The project archive covers August 2017 through March 2021. Source directory:
https://data.binance.vision/?prefix=data/spot/monthly/klines/BTCUSDT/1d/

Expected input structure:
    data/
        02doge.csv
        BTCUSDT201708-202103.zip
    In the group workshop folder, inputs can also be found under A/data/.

Run from the project folder:
    python -m pip install pandas matplotlib
    python Dogecoin_Data_Analytics.py

Results are saved under output/. Open output/figures/ for the presentation.
"""

from pathlib import Path
import zipfile

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


# ------------------------------------------------------------
# 1. Project paths and data settings
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
CLEAN_DIR = OUTPUT_DIR / "cleaned_data"
RESULT_DIR = OUTPUT_DIR / "results"
DAILY_DIR = OUTPUT_DIR / "daily_high"
FIGURE_DIR = OUTPUT_DIR / "figures"

BTC_COLUMNS = [
    "OpenTime", "Open", "High", "Low", "Close", "Volume",
    "CloseTime", "QuoteVolume", "Trades",
    "TakerBuyBaseVolume", "TakerBuyQuoteVolume", "Ignore"
]

OHLCV_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
PRICE_COLUMNS = ["Open", "High", "Low", "Close"]

COIN_SETTINGS = {
    "DOGE": {
        "unit": "quote unit unspecified",
        "decimals": 6,
        "color": "#237d89",
    },
    "BTC": {
        "unit": "USDT per BTC",
        "decimals": 2,
        "color": "#3652a5",
    },
}


# ------------------------------------------------------------
# 2. Read the original DOGE and BTC data
# ------------------------------------------------------------

def source_file(filename):
    """Resolve a local input from the submission or Member A's folder."""
    folders = (DATA_DIR, BASE_DIR / "A" / "data")
    for folder in folders:
        path = folder / filename
        if path.is_file():
            print(f"Reading {path.relative_to(BASE_DIR)}")
            return path
    raise FileNotFoundError(
        f"Cannot find {filename} in {folders[0]} or {folders[1]}."
    )


def read_doge_file(path):
    """Read the teacher-provided DOGE CSV and prepare its data types."""
    if not path.exists():
        raise FileNotFoundError(f"Cannot find DOGE source file: {path}")

    data = pd.read_csv(path)
    required = ["Date", *OHLCV_COLUMNS]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"DOGE file is missing required columns: {missing}")

    data["Date"] = pd.to_datetime(
        data["Date"], format="%Y/%m/%d", errors="raise"
    )
    for column in OHLCV_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="raise")

    return data[required].copy()


def read_btc_archive(zip_path):
    """Read and combine the daily BTCUSDT CSV files inside the ZIP archive."""
    if not zip_path.exists():
        raise FileNotFoundError(f"Cannot find BTC archive: {zip_path}")

    monthly_data = []

    with zipfile.ZipFile(zip_path) as archive:
        file_names = sorted(
            name for name in archive.namelist()
            if Path(name).name.startswith("BTCUSDT-1d-")
            and name.lower().endswith(".csv")
        )

        for file_name in file_names:
            with archive.open(file_name) as csv_file:
                monthly = pd.read_csv(csv_file, header=None)

            if monthly.shape[1] != len(BTC_COLUMNS):
                raise ValueError(
                    f"Unexpected number of columns in {file_name}: "
                    f"{monthly.shape[1]}"
                )

            monthly.columns = BTC_COLUMNS
            monthly_data.append(monthly)

    if not monthly_data:
        raise ValueError("No BTCUSDT daily CSV files were found in the archive.")

    raw_btc = pd.concat(monthly_data, ignore_index=True)

    # Binance OpenTime is a Unix timestamp in milliseconds (UTC).
    raw_btc["Date"] = pd.to_datetime(
        raw_btc["OpenTime"], unit="ms", utc=True
    ).dt.tz_localize(None)

    for column in OHLCV_COLUMNS:
        raw_btc[column] = pd.to_numeric(raw_btc[column], errors="raise")

    btc = raw_btc[["Date", *OHLCV_COLUMNS]].copy()
    return raw_btc, btc.sort_values("Date").reset_index(drop=True), len(file_names)


def inspect_raw_data(data, name):
    """Print basic information before cleaning."""
    print(f"\n===== {name}: RAW DATA CHECK =====")
    print("Shape:", data.shape)
    print("Columns:", list(data.columns))
    print("Data types after parsing:")
    print(data.dtypes.to_string())
    print("Duplicate rows:", data.duplicated().sum())
    print("Missing values by column:")
    print(data.isna().sum().to_string())
    print("First five rows:")
    print(data.head().to_string(index=False))


# ------------------------------------------------------------
# 3. Clean and validate the datasets
# ------------------------------------------------------------

def clean_data(data, name):
    """
    Remove only rows whose five OHLCV fields are all missing.
    Partially missing rows are flagged for review, not silently removed.
    """
    if data["Date"].isna().any():
        raise ValueError(f"{name} contains a missing Date in the source data.")

    cleaned = data.dropna(subset=OHLCV_COLUMNS, how="all").copy()

    if cleaned[OHLCV_COLUMNS].isna().any().any():
        raise ValueError(
            f"{name} contains partially missing OHLCV records. "
            "Please review these rows before analysis."
        )

    cleaned = cleaned.sort_values("Date").reset_index(drop=True)
    print(f"{name} rows excluded because all OHLCV fields were blank:",
          len(data) - len(cleaned))
    return cleaned


def validate_clean_data(data, name):
    """Check completeness, unique calendar dates, finite OHLCV and price rules."""
    print(f"\n===== {name}: CLEANING VALIDATION =====")

    if data.empty:
        raise ValueError(f"{name} has no records after cleaning.")

    missing_count = int(data.isna().sum().sum())
    duplicate_dates = int(data["Date"].dt.normalize().duplicated().sum())
    infinite_values = int(
        data[OHLCV_COLUMNS].isin([float("inf"), float("-inf")]).sum().sum()
    )
    nonpositive_prices = int((data[PRICE_COLUMNS] <= 0).sum().sum())
    negative_volume = int((data["Volume"] < 0).sum())

    wrong_high = data["High"] < data[["Open", "Low", "Close"]].max(axis=1)
    wrong_low = data["Low"] > data[["Open", "High", "Close"]].min(axis=1)
    ohlc_errors = int((wrong_high | wrong_low).sum())

    print("Rows:", len(data))
    print("Date range:",
          data["Date"].min().date(), "to", data["Date"].max().date())
    print("Missing values:", missing_count)
    print("Duplicate dates:", duplicate_dates)
    print("Infinite OHLCV values:", infinite_values)
    print("Non-positive prices:", nonpositive_prices)
    print("Negative volume:", negative_volume)
    print("OHLC rule errors:", ohlc_errors)

    if any([missing_count, duplicate_dates, infinite_values,
            nonpositive_prices, negative_volume, ohlc_errors]):
        raise ValueError(
            f"{name} failed validation. Review the checks above."
        )


def save_cleaned_data(doge_clean, btc_clean, doge_for_plot):
    """Save clean analysis files and a DOGE plotting file with missing dates."""
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)

    doge_clean.to_csv(
        CLEAN_DIR / "DOGE_clean.csv",
        index=False, date_format="%Y-%m-%d"
    )
    btc_clean.to_csv(
        CLEAN_DIR / "BTC_clean.csv",
        index=False, date_format="%Y-%m-%d"
    )
    doge_for_plot.to_csv(
        CLEAN_DIR / "DOGE_plot.csv",
        index=False, date_format="%Y-%m-%d"
    )

    print("\nSaved cleaned data files in:", CLEAN_DIR)


# ------------------------------------------------------------
# 4. Member B: historical price extremes and top daily highs
# ------------------------------------------------------------

def calculate_price_extremes(datasets):
    """Find maximum High and minimum Low, keeping the matching date."""
    rows = []
    top_rows = []

    for coin, data in datasets.items():
        quote_unit = "Unspecified" if coin == "DOGE" else "USDT/BTC"

        for metric, field, price in (
            ("Maximum High", "High", data["High"].max()),
            ("Minimum Low", "Low", data["Low"].min()),
        ):
            matching_rows = data.loc[data[field].eq(price), ["Date", field]]

            for row in matching_rows.itertuples(index=False):
                rows.append({
                    "Asset": coin,
                    "Price measure": metric,
                    "Price": price,
                    "Date": row.Date,
                    "Quote unit": quote_unit,
                })

        top_three = data.nlargest(3, "High")[["Date", "High"]].copy()
        top_three.insert(0, "Asset", coin)
        top_rows.append(top_three)

    extremes = pd.DataFrame(rows)
    top_highs = pd.concat(top_rows, ignore_index=True)

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    extremes.to_csv(
        RESULT_DIR / "price_extremes.csv",
        index=False, date_format="%Y-%m-%d"
    )
    top_highs.to_csv(
        RESULT_DIR / "top_daily_highs.csv",
        index=False, date_format="%Y-%m-%d"
    )

    print("\n===== MEMBER B: HISTORICAL PRICE EXTREMES =====")
    print(extremes.to_string(index=False))
    print("\nTop three daily High values:")
    print(top_highs.to_string(index=False))
    print("\nSaved price_extremes.csv and top_daily_highs.csv")

    return extremes, top_highs


def style_date_axis(ax, dates=None):
    """Display the source calendar, including blank days at either end."""
    if dates is not None:
        start, end = dates.min(), dates.max()
        margin = max((end - start) * 0.04, pd.Timedelta(hours=12))
        ax.set_xlim(start - margin, end + margin)
    locator = mdates.AutoDateLocator(minticks=3, maxticks=8)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=False, fontsize=9)


def save_figure(fig, filename):
    """Save a presentation PNG and release its figure without opening a window."""
    path = FIGURE_DIR / filename
    try:
        FIGURE_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=220, facecolor="white")
    finally:
        plt.close(fig)
    print("Saved:", path)


def draw_extreme_history_chart(data, extremes, coin):
    """
    Recreate Member B's supplementary price-history figure.
    The daily High line is shown on both scales, with the sample maximum
    High and minimum Low observations marked on their matching dates.
    """
    color = COIN_SETTINGS[coin]["color"]
    unit = COIN_SETTINGS[coin]["unit"]

    # A missing calendar day interrupts the line on both scales.
    daily_high = data.set_index("Date")["High"].asfreq("D")
    coin_extremes = extremes.loc[extremes["Asset"].eq(coin)]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharex=True)
    for ax, scale, title in zip(
        axes,
        ["linear", "log"],
        ["Linear scale", "Logarithmic scale"],
    ):
        ax.plot(
            daily_high.index, daily_high.values,
            color=color, linewidth=1.35, label="Daily High"
        )

        for measure, points in coin_extremes.groupby("Price measure", sort=False):
            if measure == "Maximum High":
                marker, marker_color, label = "o", "#b46a12", "Highest High"
            else:
                marker, marker_color, label = "D", "#9b3150", "Lowest Low"
            ax.scatter(
                points["Date"], points["Price"],
                marker=marker, s=45, color=marker_color,
                edgecolors="white", linewidths=0.7, zorder=4,
                label=label
            )

        ax.set_yscale(scale)
        if scale == "linear":
            ax.set_ylim(bottom=0)
        else:
            min_observed = min(
                daily_high.dropna().min(), coin_extremes["Price"].min()
            )
            max_observed = max(
                daily_high.dropna().max(), coin_extremes["Price"].max()
            )
            ax.set_ylim(min_observed / 1.6, max_observed * 1.6)

        ax.set_title(title, loc="left", fontsize=12, weight="bold")
        ax.set_xlabel("Date")
        ax.set_ylabel(f"Price ({unit})")
        ax.grid(axis="y", which="major", color="#e3eaf1")
        style_date_axis(ax, daily_high.index)

    fig.suptitle(
        f"{coin} | Price History and Historical Extremes",
        fontsize=15, weight="bold", y=0.98
    )
    fig.text(
        0.06, 0.015,
        "Daily High is the line; the minimum Low marker is a separate OHLC observation.",
        fontsize=8, color="#68788b"
    )
    fig.subplots_adjust(
        left=0.075, right=0.98, top=0.83, bottom=0.18, wspace=0.32
    )

    save_figure(fig, f"{coin}_price_history_extremes.png")


# ------------------------------------------------------------
# 5. Member C: calculate daily High and draw linear-scale charts
# ------------------------------------------------------------

def calculate_daily_high(data, coin):
    """Return one High per calendar day, leaving unobserved days as NaN."""
    daily = data[["Date", "High"]].copy()
    daily["Date"] = pd.to_datetime(daily["Date"]).dt.normalize()
    daily["High"] = pd.to_numeric(daily["High"], errors="raise")

    # max() preserves blank days. asfreq() also inserts days absent from the file.
    daily = (
        daily.groupby("Date")["High"]
        .max()
        .asfreq("D")
        .reset_index()
    )

    print(f"\n===== MEMBER C: {coin} DAILY HIGH =====")
    print("Number of dates:", len(daily))
    print("Missing daily High:", daily["High"].isna().sum())
    print("First five rows:")
    print(daily.head().to_string(index=False))
    print("Last five rows:")
    print(daily.tail().to_string(index=False))

    DAILY_DIR.mkdir(parents=True, exist_ok=True)
    daily.to_csv(
        DAILY_DIR / f"{coin}_daily_high.csv",
        index=False, date_format="%Y-%m-%d"
    )
    return daily


def format_price(price, coin):
    decimals = COIN_SETTINGS[coin]["decimals"]
    return f"{price:,.{decimals}f}"


def format_peak(price, date, coin):
    return f"Peak: {format_price(price, coin)} ({date:%Y-%m-%d})"


def draw_linear_chart(daily, coin):
    """Draw the daily High series using an ordinary linear y-axis."""
    color = COIN_SETTINGS[coin]["color"]
    unit = COIN_SETTINGS[coin]["unit"]

    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    ax.plot(
        daily["Date"], daily["High"],
        color=color, linewidth=1.7, label="Daily highest price"
    )

    observed = daily.dropna(subset=["High"])
    peak_row = observed.loc[observed["High"].idxmax()]
    peak_date, peak_price = peak_row["Date"], peak_row["High"]

    ax.scatter([peak_date], [peak_price], color=color, s=45, zorder=4)
    ax.annotate(
        format_peak(peak_price, peak_date, coin),
        xy=(peak_date, peak_price),
        xytext=(-165, -42),
        textcoords="offset points",
        fontsize=9,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "white",
            "edgecolor": "#dce3ec",
        },
        arrowprops={"arrowstyle": "->", "color": "#8795a8"},
    )

    ax.set_yscale("linear")
    ax.set_ylim(bottom=0)
    ax.set_title(
        f"{coin} | Daily Highest Price (Linear Scale)",
        fontsize=15, pad=15, weight="bold", loc="left"
    )
    ax.set_xlabel("Date")
    ax.set_ylabel(f"Daily High ({unit})")
    ax.grid(axis="y", color="#e8edf3", linewidth=0.9)
    style_date_axis(ax, daily["Date"])

    fig.text(
        0.10, 0.013,
        "Source: group processed dataset; missing prices are not filled.",
        fontsize=8, color="#68788b"
    )
    fig.subplots_adjust(left=0.10, right=0.96, top=0.85, bottom=0.18)

    print(f"{coin} highest daily High: {peak_price} on "
          f"{peak_date:%Y-%m-%d}")
    save_figure(fig, f"{coin}_daily_high_linear.png")


# ------------------------------------------------------------
# 6. Member D: logarithmic charts and linear/log comparisons
# ------------------------------------------------------------

def check_log_prices(daily, coin):
    """Return observed daily Highs after verifying finite, positive values."""
    observed = daily["High"].dropna()
    if observed.empty:
        raise ValueError(f"{coin}: no observed daily High values.")

    invalid = observed[~observed.between(0, float("inf"), inclusive="neither")]
    if not invalid.empty:
        raise ValueError(
            f"{coin}: a log axis requires finite, positive daily High values:\n"
            f"{invalid}"
        )
    return observed


def draw_log_chart(daily, coin):
    """Draw the same daily High values using a logarithmic y-axis."""
    observed = check_log_prices(daily, coin)

    color = COIN_SETTINGS[coin]["color"]
    unit = COIN_SETTINGS[coin]["unit"]

    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    ax.plot(
        daily["Date"], daily["High"],
        color=color, linewidth=1.7, label="Daily highest price"
    )
    ax.set_yscale("log", base=10)
    ax.set_ylim(observed.min() / 1.6, observed.max() * 1.6)
    ax.set_title(
        f"{coin} | Daily Highest Price (Log Scale)",
        fontsize=15, pad=15, weight="bold", loc="left"
    )
    ax.set_xlabel("Date")
    ax.set_ylabel(f"Daily High ({unit}; log scale)")
    ax.grid(axis="y", which="major", color="#dae4ed", linewidth=0.9)
    ax.grid(axis="y", which="minor", color="#edf2f6", linewidth=0.5)
    style_date_axis(ax, daily["Date"])

    fig.text(
        0.10, 0.013,
        "Source: same daily High data; missing values remain as gaps.",
        fontsize=8, color="#68788b"
    )
    fig.subplots_adjust(left=0.10, right=0.96, top=0.85, bottom=0.18)

    save_figure(fig, f"{coin}_daily_high_log.png")


def draw_linear_log_comparison(daily, coin):
    """Compare linear and log y-axes using the identical daily High series."""
    observed = check_log_prices(daily, coin)

    color = COIN_SETTINGS[coin]["color"]
    unit = COIN_SETTINGS[coin]["unit"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), sharex=True)

    for ax, scale, title in zip(
        axes,
        ["linear", "log"],
        ["Linear y-axis", "Logarithmic y-axis"],
    ):
        ax.plot(
            daily["Date"], daily["High"],
            color=color, linewidth=1.45, label="Daily highest price"
        )
        ax.set_yscale(scale)
        if scale == "linear":
            ax.set_ylim(bottom=0)
        else:
            ax.set_ylim(observed.min() / 1.6, observed.max() * 1.6)

        ax.set_title(title, fontsize=12, loc="left", weight="bold")
        ax.set_xlabel("Date")
        ax.set_ylabel(f"Daily High ({unit})")
        ax.grid(axis="y", which="major", color="#e3eaf1")
        style_date_axis(ax, daily["Date"])

    fig.suptitle(
        f"{coin} | The Same Daily High Prices on Two Scales",
        fontsize=15, weight="bold", y=0.98
    )
    fig.text(
        0.06, 0.015,
        "Only the y-axis scale changes. A log axis uses equal distances for equal price ratios.",
        fontsize=8, color="#68788b"
    )
    fig.subplots_adjust(
        left=0.075, right=0.98, top=0.83, bottom=0.18, wspace=0.32
    )

    save_figure(fig, f"{coin}_linear_vs_log.png")


# ------------------------------------------------------------
# 7. Member E: compare the full samples and their common observations
# ------------------------------------------------------------

def compare_findings(daily_data):
    """Describe each daily High range and repeat the comparison on shared dates."""
    print("\n===== MEMBER E: DAILY HIGH COMPARISON =====")
    observed_by_coin = {}

    for coin, daily in daily_data.items():
        observed = check_log_prices(daily.set_index("Date"), coin)
        observed_by_coin[coin] = observed
        start, end = daily["Date"].min(), daily["Date"].max()
        lowest, highest = observed.min(), observed.max()
        print(
            f"{coin} sample {start:%Y-%m-%d} to {end:%Y-%m-%d}: "
            f"{len(observed)} of {len(daily)} calendar days observed, "
            f"{len(daily) - len(observed)} missing."
        )
        print(
            f"  Daily High ({COIN_SETTINGS[coin]['unit']}): "
            f"{format_price(lowest, coin)} to {format_price(highest, coin)}. "
            f"Max/min daily High: {highest / lowest:,.2f}x."
        )

    # The inner join keeps only dates with an observed High for every asset.
    shared = pd.concat(observed_by_coin, axis=1, join="inner")
    if shared.empty:
        print("The samples have no shared observed dates.")
    else:
        print(
            f"Shared observations: {len(shared)} days between "
            f"{shared.index.min():%Y-%m-%d} and {shared.index.max():%Y-%m-%d}."
        )
        for coin, values in shared.items():
            print(f"  {coin} max/min daily High on shared dates: "
                  f"{values.max() / values.min():,.2f}x.")

    print("The range ratio describes the spread of observed daily Highs. "
          "A return uses start and end prices in time order. "
          "Volatility measures variation in returns.")
    print("Full-sample ratios depend on each asset's date coverage. "
          "Comparing absolute price levels would require a common quote unit.")


# ------------------------------------------------------------
# 8. Run the complete project workflow
# ------------------------------------------------------------

def main():
    for folder in [OUTPUT_DIR, CLEAN_DIR, RESULT_DIR, DAILY_DIR, FIGURE_DIR]:
        folder.mkdir(parents=True, exist_ok=True)

    print("============================================================")
    print("DOGECOIN DATA ANALYTICS | INTEGRATED GROUP PROJECT")
    print("============================================================")

    # Member A: read the original files.
    doge_raw = read_doge_file(source_file("02doge.csv"))
    btc_raw_full, btc_prepared, btc_month_count = read_btc_archive(
        source_file("BTCUSDT201708-202103.zip")
    )

    print(f"\nBTC monthly CSV files read: {btc_month_count}")
    inspect_raw_data(doge_raw, "DOGE")
    inspect_raw_data(btc_raw_full, "BTCUSDT")

    # Member A: clean and validate the analysis datasets.
    doge_clean = clean_data(doge_raw, "DOGE")
    btc_clean = clean_data(btc_prepared, "BTC")

    validate_clean_data(doge_clean, "DOGE")
    validate_clean_data(btc_clean, "BTC")

    # Use the original bounds so even leading and trailing blank days survive.
    doge_calendar = pd.date_range(
        doge_raw["Date"].min(), doge_raw["Date"].max(), freq="D", name="Date"
    )
    doge_for_plot = doge_clean.set_index("Date").reindex(doge_calendar).reset_index()
    save_cleaned_data(doge_clean, btc_clean, doge_for_plot)

    # Member B: price extremes and top three daily highs.
    datasets = {"DOGE": doge_clean, "BTC": btc_clean}
    extremes, _ = calculate_price_extremes(datasets)

    # Member C: keep each source calendar, including dated rows with blank Highs.
    daily_data = {
        "DOGE": calculate_daily_high(doge_for_plot, "DOGE"),
        "BTC": calculate_daily_high(btc_prepared, "BTC"),
    }

    # Members B, C and D plot the same daily series on every chart.
    for coin, daily in daily_data.items():
        draw_extreme_history_chart(daily, extremes, coin)
        draw_linear_chart(daily, coin)
        draw_log_chart(daily, coin)
        draw_linear_log_comparison(daily, coin)

    compare_findings(daily_data)

    print("\n============================================================")
    print("ALL TASKS COMPLETED")
    print("Cleaned data: output/cleaned_data/")
    print("Statistics: output/results/")
    print("Daily High CSVs: output/daily_high/")
    print("Open this folder for the presentation:", FIGURE_DIR)
    print("============================================================")


if __name__ == "__main__":
    # The command-line workflow writes PNGs for the presentation.
    plt.switch_backend("Agg")
    main()
