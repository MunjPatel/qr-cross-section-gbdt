"""Databento EQUS.MINI daily OHLCV download + cache."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from config import DATA_CACHE, DATASET, END, SCHEMA, START, UNIVERSE

# Databento raw_symbol variants for common class shares.
SYMBOL_ALIASES: dict[str, list[str]] = {
    "BRK.B": ["BRK.B", "BRK/B", "BRKB"],
}


def _api_key() -> str:
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    key = os.environ.get("DATABENTO_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "DATABENTO_API_KEY missing. Copy .env.example → .env and set the key."
        )
    return key


def _cache_path() -> Path:
    DATA_CACHE.mkdir(parents=True, exist_ok=True)
    return DATA_CACHE / f"equs_mini_ohlcv_{START}_{END.replace(':', '')}.parquet"


def _pull_chunk(client, symbols: list[str], start: str, end: str) -> pd.DataFrame:
    import databento as db  # noqa: F401 — client already constructed

    data = client.timeseries.get_range(
        dataset=DATASET,
        symbols=symbols,
        schema=SCHEMA,
        start=start,
        end=end,
    )
    sym = data.request_symbology(client)
    data.insert_symbology_json(sym)
    df = data.to_df()
    if df.empty:
        return pd.DataFrame(
            columns=["date", "symbol", "open", "high", "low", "close", "volume"]
        )
    df = df.reset_index()
    # ts_event is the bar date
    date_col = "ts_event" if "ts_event" in df.columns else df.columns[0]
    out = pd.DataFrame(
        {
            "date": pd.to_datetime(df[date_col]).dt.tz_localize(None).dt.normalize(),
            "symbol": df["symbol"].astype(str),
            "open": df["open"].astype(float),
            "high": df["high"].astype(float),
            "low": df["low"].astype(float),
            "close": df["close"].astype(float),
            "volume": df["volume"].astype(float),
        }
    )
    return out.dropna(subset=["close"])


def download_universe(
    symbols: list[str] | None = None,
    start: str = START,
    end: str = END,
    chunk_size: int = 25,
    force: bool = False,
) -> pd.DataFrame:
    """
    Download daily OHLCV for the universe, chunked to keep requests small.
    Returns long panel: date, symbol, open, high, low, close, volume.
    """
    cache = _cache_path()
    if cache.exists() and not force:
        print(f"Loading cached bars: {cache}")
        return pd.read_parquet(cache)

    import databento as db

    client = db.Historical(_api_key())
    symbols = list(symbols or UNIVERSE)

    # Expand aliases for first-pass request; keep preferred display symbol.
    request_syms: list[str] = []
    alias_to_canon: dict[str, str] = {}
    for s in symbols:
        alts = SYMBOL_ALIASES.get(s, [s])
        for a in alts:
            request_syms.append(a)
            alias_to_canon[a] = s
    request_syms = list(dict.fromkeys(request_syms))

    frames: list[pd.DataFrame] = []
    failed: list[str] = []
    for i in range(0, len(request_syms), chunk_size):
        chunk = request_syms[i : i + chunk_size]
        print(f"Databento pull {i // chunk_size + 1}: {chunk[0]}…{chunk[-1]} ({len(chunk)})")
        try:
            part = _pull_chunk(client, chunk, start, end)
            if not part.empty:
                part["symbol"] = part["symbol"].map(lambda x: alias_to_canon.get(x, x))
                frames.append(part)
            else:
                failed.extend(chunk)
        except Exception as exc:  # noqa: BLE001 — surface per-chunk failures
            print(f"  chunk failed ({exc}); retrying one-by-one")
            for sym in chunk:
                try:
                    part = _pull_chunk(client, [sym], start, end)
                    if part.empty:
                        failed.append(sym)
                        continue
                    part["symbol"] = part["symbol"].map(lambda x: alias_to_canon.get(x, x))
                    frames.append(part)
                except Exception as e2:  # noqa: BLE001
                    print(f"  skip {sym}: {e2}")
                    failed.append(sym)
                time.sleep(0.15)
        time.sleep(0.25)

    if not frames:
        raise RuntimeError("No OHLCV returned from Databento")

    panel = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(subset=["date", "symbol"], keep="last")
        .sort_values(["symbol", "date"])
        .reset_index(drop=True)
    )
    # Keep only symbols with enough history
    counts = panel.groupby("symbol")["date"].nunique()
    keep = counts[counts >= 200].index
    panel = panel.loc[panel["symbol"].isin(keep)].copy()

    panel.to_parquet(cache, index=False)
    meta = DATA_CACHE / "SOURCE.txt"
    meta.write_text(
        f"dataset={DATASET}\nschema={SCHEMA}\nstart={start}\nend={end}\n"
        f"n_rows={len(panel)}\nn_symbols={panel['symbol'].nunique()}\n"
        f"failed={failed}\n",
        encoding="utf-8",
    )
    print(
        f"Cached {len(panel):,} rows, {panel['symbol'].nunique()} symbols → {cache}"
        + (f" (failed: {failed})" if failed else "")
    )
    return panel


def load_prices(force: bool = False) -> pd.DataFrame:
    return download_universe(force=force)
