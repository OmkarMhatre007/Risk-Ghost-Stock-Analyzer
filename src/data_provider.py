"""
Online Market Data Provider for Risk Ghost.

Retrieves historical prices, volumes, and instrument metadata using yfinance online.
No runtime dependence on offline CSV fallbacks.
Handles connection failures, rate limits, currency identification, and quote subunits.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import re
import time
import warnings
from typing import Any, Dict, List, Optional, Tuple, TypedDict
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)


class MarketDataError(Exception):
    """Base exception for market data errors."""
    pass


class TickerNotFoundError(MarketDataError):
    """Raised when a ticker cannot be found or resolved."""
    pass


class UnsupportedInstrumentError(MarketDataError):
    """Raised when instrument is unsupported (e.g., indices, crypto, options)."""
    pass


class InsufficientDataError(MarketDataError):
    """Raised when historical observations are insufficient for covariance/risk analysis."""
    pass


class RateLimitError(MarketDataError):
    """Raised when provider rate limits requests."""
    pass


class FXConversionError(MarketDataError):
    """Raised when foreign exchange rates cannot be retrieved or aligned."""
    pass


@dataclass
class InstrumentMetadata:
    symbol: str
    name: str
    exchange: str
    quote_type: str
    currency: str
    is_subunit: bool = False
    subunit_factor: float = 1.0
    fetch_timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def standard_currency(self) -> str:
        """Returns the standard currency code (e.g., GBP instead of GBp)."""
        if self.currency.upper() == "GBP" and self.is_subunit:
            return "GBP"
        if self.currency.upper() == "GBPEUR" or self.currency.upper() == "GBP":
            return "GBP"
        if self.currency.upper() == "GBX" or self.currency.upper() == "GBP":
            return "GBP"
        return self.currency.upper()


# Factual dual-class share registry for clear disambiguation and correlation warnings.
# (Not an allowlist or restriction — all valid Yahoo Finance tickers remain searchable.)
DUAL_CLASS_GROUPS: Dict[str, Dict[str, str]] = {
    "GOOGL": {"group": "ALPHABET", "label": "Alphabet Inc.", "share_class": "Class A Voting", "exchange": "NMS", "currency": "USD"},
    "GOOG": {"group": "ALPHABET", "label": "Alphabet Inc.", "share_class": "Class C Non-Voting", "exchange": "NMS", "currency": "USD"},
    "BRK-A": {"group": "BERKSHIRE", "label": "Berkshire Hathaway Inc.", "share_class": "Class A", "exchange": "NYQ", "currency": "USD"},
    "BRK-B": {"group": "BERKSHIRE", "label": "Berkshire Hathaway Inc.", "share_class": "Class B", "exchange": "NYQ", "currency": "USD"},
    "NWSA": {"group": "NEWS_CORP", "label": "News Corp", "share_class": "Class A Voting", "exchange": "NMS", "currency": "USD"},
    "NWS": {"group": "NEWS_CORP", "label": "News Corp", "share_class": "Class B", "exchange": "NMS", "currency": "USD"},
    "FOXA": {"group": "FOX", "label": "Fox Corporation", "share_class": "Class A Voting", "exchange": "NMS", "currency": "USD"},
    "FOX": {"group": "FOX", "label": "Fox Corporation", "share_class": "Class B", "exchange": "NMS", "currency": "USD"},
    "UAA": {"group": "UNDER_ARMOUR", "label": "Under Armour Inc.", "share_class": "Class A Voting", "exchange": "NYQ", "currency": "USD"},
    "UA": {"group": "UNDER_ARMOUR", "label": "Under Armour Inc.", "share_class": "Class C Non-Voting", "exchange": "NYQ", "currency": "USD"},
    "ZG": {"group": "ZILLOW", "label": "Zillow Group", "share_class": "Class A Voting", "exchange": "NMS", "currency": "USD"},
    "Z": {"group": "ZILLOW", "label": "Zillow Group", "share_class": "Class C Non-Voting", "exchange": "NMS", "currency": "USD"},
    "LEN": {"group": "LENNAR", "label": "Lennar Corporation", "share_class": "Class A", "exchange": "NYQ", "currency": "USD"},
    "LEN-B": {"group": "LENNAR", "label": "Lennar Corporation", "share_class": "Class B", "exchange": "NYQ", "currency": "USD"},
    "BF-A": {"group": "BROWN_FORMAN", "label": "Brown-Forman Corp.", "share_class": "Class A Voting", "exchange": "NYQ", "currency": "USD"},
    "BF-B": {"group": "BROWN_FORMAN", "label": "Brown-Forman Corp.", "share_class": "Class B Non-Voting", "exchange": "NYQ", "currency": "USD"},
    "HEI": {"group": "HEICO", "label": "HEICO Corporation", "share_class": "Common", "exchange": "NYQ", "currency": "USD"},
    "HEI-A": {"group": "HEICO", "label": "HEICO Corporation", "share_class": "Class A", "exchange": "NYQ", "currency": "USD"},
}

_EXACT_TICKER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.\-]{0,14}$")


def is_likely_exact_ticker(query: str) -> bool:
    """Returns True when the input resembles a direct ticker symbol (e.g. GOOGL, TCS.NS, BRK-B)."""
    q = query.strip()
    return bool(q) and (" " not in q) and bool(_EXACT_TICKER_RE.match(q))


def find_dual_class_siblings_in_portfolio(ticker: str, existing_tickers: List[str]) -> List[str]:
    """
    Returns any sibling share-class tickers of the same issuer already held in `existing_tickers`
    (e.g., adding 'GOOG' when 'GOOGL' is present returns ['GOOGL']).
    """
    clean_t = ticker.strip().upper()
    info = DUAL_CLASS_GROUPS.get(clean_t)
    if not info:
        return []
    group = info["group"]
    siblings: List[str] = []
    for sym in existing_tickers:
        s_clean = sym.strip().upper()
        if s_clean == clean_t:
            continue
        s_info = DUAL_CLASS_GROUPS.get(s_clean)
        if s_info and s_info["group"] == group and s_clean not in siblings:
            siblings.append(s_clean)
    return siblings


def search_company(query: str, max_results: int = 8) -> List[Dict[str, Any]]:
    """
    Search for companies or tickers using yfinance.Search.
    Returns a list of candidate dictionaries with symbol, name, exchange, quote_type,
    currency, is_supported, share_class, and issuer_group.
    Does not automatically collapse dual-class issuers to a single symbol — when one
    share class of a known dual-class issuer appears (e.g. GOOGL), its active sibling
    class (e.g. GOOG) is also surfaced for explicit user choice.
    """
    clean_query = query.strip()
    if not clean_query:
        return []

    try:
        search_obj = yf.Search(clean_query, max_results=max_results, enable_fuzzy_query=True)
        raw_quotes = getattr(search_obj, "quotes", [])
    except Exception as e:
        err_msg = str(e).lower()
        if "rate" in err_msg or "too many" in err_msg:
            raise RateLimitError(f"Yahoo Finance rate limit reached while searching for '{clean_query}'.") from e
        raise MarketDataError(f"Search request failed for '{clean_query}': {e}") from e

    results: List[Dict[str, Any]] = []
    seen_symbols: set[str] = set()
    supported_types = {"EQUITY", "ETF", "MUTUALFUND"}

    for q in raw_quotes:
        symbol = q.get("symbol", "").strip()
        if not symbol:
            continue
        sym_upper = symbol.upper()
        if sym_upper in seen_symbols:
            continue
        seen_symbols.add(sym_upper)

        quote_type = q.get("quoteType", "").upper()
        name = q.get("shortname") or q.get("longname") or symbol
        exchange = q.get("exchange", "")
        currency = q.get("currency", "")
        dc_info = DUAL_CLASS_GROUPS.get(sym_upper)

        results.append({
            "symbol": symbol,
            "name": dc_info["label"] if dc_info and name == symbol else name,
            "exchange": exchange or (dc_info["exchange"] if dc_info else ""),
            "quote_type": quote_type,
            "currency": currency or (dc_info["currency"] if dc_info else ""),
            "is_supported": quote_type in supported_types,
            "share_class": dc_info["share_class"] if dc_info else "",
            "issuer_group": dc_info["group"] if dc_info else "",
        })

    # Ensure dual-class siblings (e.g. GOOGL <-> GOOG, BRK-A <-> BRK-B) are both surfaced
    matched_groups: List[str] = []
    for r in results:
        grp = r.get("issuer_group", "")
        if grp and grp not in matched_groups:
            matched_groups.append(grp)
    # Also detect direct company-name queries such as "google", "alphabet", "berkshire"
    q_lower = clean_query.lower()
    if any(k in q_lower for k in ("google", "alphabet")):
        if "ALPHABET" not in matched_groups:
            matched_groups.append("ALPHABET")
    elif "berkshire" in q_lower and "BERKSHIRE" not in matched_groups:
        matched_groups.append("BERKSHIRE")

    if matched_groups:
        sibling_entries: List[Dict[str, Any]] = []
        for grp in matched_groups:
            for sib_sym, sib_info in DUAL_CLASS_GROUPS.items():
                if sib_info["group"] == grp and sib_sym not in seen_symbols:
                    seen_symbols.add(sib_sym)
                    sibling_entries.append({
                        "symbol": sib_sym,
                        "name": sib_info["label"],
                        "exchange": sib_info["exchange"],
                        "quote_type": "EQUITY",
                        "currency": sib_info["currency"],
                        "is_supported": True,
                        "share_class": sib_info["share_class"],
                        "issuer_group": grp,
                    })
        # Insert siblings right after their matching issuer entry so classes sit adjacent
        if sibling_entries:
            merged: List[Dict[str, Any]] = []
            added_sibs: set[str] = set()
            for r in results:
                merged.append(r)
                r_grp = r.get("issuer_group", "")
                if r_grp:
                    for se in sibling_entries:
                        if se["issuer_group"] == r_grp and se["symbol"] not in added_sibs:
                            merged.append(se)
                            added_sibs.add(se["symbol"])
            for se in sibling_entries:
                if se["symbol"] not in added_sibs:
                    merged.insert(0, se)
            results = merged

    return results


def get_ticker_metadata(symbol: str, retries: int = 2) -> InstrumentMetadata:
    """
    Fetch instrument metadata online for a specific ticker symbol.
    Identifies trading currency and handles pence/GBP subunit conventions.
    Rejects unsupported instruments such as indices as purchasable holdings.
    """
    clean_symbol = symbol.strip().upper()
    if not clean_symbol:
        raise ValueError("Symbol cannot be empty.")

    # Reject obvious index symbols upfront if attempted as holdings
    if clean_symbol.startswith("^"):
        raise UnsupportedInstrumentError(
            f"Symbol '{clean_symbol}' appears to be a market index. Indices cannot be purchased as direct stock holdings."
        )

    last_err: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            ticker_obj = yf.Ticker(clean_symbol)
            fast_info = getattr(ticker_obj, "fast_info", None)
            info: Dict[str, Any] = {}
            # Try fast_info first (faster, less overhead)
            currency = ""
            exchange = ""
            quote_type = ""
            name = clean_symbol

            if fast_info:
                try:
                    currency = getattr(fast_info, "currency", "") or ""
                    exchange = getattr(fast_info, "exchange", "") or ""
                    quote_type = getattr(fast_info, "quote_type", "") or ""
                except Exception:
                    pass

            if not currency or not quote_type:
                try:
                    info = ticker_obj.info or {}
                    currency = currency or info.get("currency", "")
                    exchange = exchange or info.get("exchange", "")
                    quote_type = quote_type or info.get("quoteType", "")
                    name = info.get("shortName") or info.get("longName") or clean_symbol
                except Exception:
                    pass

            if not currency:
                # If still empty, attempt history probe to verify symbol exists
                hist = ticker_obj.history(period="5d")
                if hist.empty:
                    raise TickerNotFoundError(f"Symbol '{clean_symbol}' not found or lacks available market data.")
                currency = "USD"  # fallback if provider omits currency

            quote_type_upper = quote_type.upper()
            if quote_type_upper == "INDEX":
                raise UnsupportedInstrumentError(
                    f"'{clean_symbol}' is a market index and cannot be treated as a stock holding."
                )

            # Detect London Stock Exchange pence quote conventions
            is_subunit = False
            subunit_factor = 1.0
            currency_upper = currency.upper()

            if currency_upper in ("GBX", "GBP") or (exchange in ("LSE", "LON") and currency_upper == "GBP"):
                # Frequently LSE equities are quoted in pence (GBp / GBX) where 100 pence = 1 GBP
                if currency_upper in ("GBX", "GBP") or currency == "GBp":
                    is_subunit = True
                    subunit_factor = 100.0
                    standard_curr = "GBP"
                else:
                    standard_curr = currency_upper
            else:
                standard_curr = currency_upper

            return InstrumentMetadata(
                symbol=clean_symbol,
                name=name,
                exchange=exchange,
                quote_type=quote_type_upper or "EQUITY",
                currency=standard_curr,
                is_subunit=is_subunit,
                subunit_factor=subunit_factor,
            )
        except (TickerNotFoundError, UnsupportedInstrumentError):
            raise
        except Exception as e:
            last_err = e
            err_str = str(e).lower()
            if "rate" in err_str or "too many" in err_str:
                if attempt < retries:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                raise RateLimitError(f"Rate limit exceeded while querying '{clean_symbol}'.") from e
            if attempt < retries:
                time.sleep(0.5 * (attempt + 1))
                continue

    raise MarketDataError(f"Failed to retrieve metadata for '{clean_symbol}': {last_err}")


DEFAULT_LOOKBACK_PERIOD = "252d"
DEFAULT_ADV_WINDOW = 30

class CrisisPreset(TypedDict):
    label: str
    start_date: str
    end_date: str
    tickers: List[str]


# Historical crisis stress-test presets accessible by both CLI and UI
CRISIS_PRESETS: Dict[str, CrisisPreset] = {
    "2008_gfc": {
        "label": "2008 Global Financial Crisis",
        "start_date": "2008-01-01",
        "end_date": "2009-06-30",
        "tickers": ["XLF", "XLK", "XLE", "XLV", "TLT", "GLD"],
    },
    "2020_covid": {
        "label": "2020 COVID-19 Crash",
        "start_date": "2020-01-01",
        "end_date": "2020-06-30",
        "tickers": ["AAPL", "MSFT", "NVDA", "TSLA", "BA", "CCL", "TLT"],
    },
    "2025_ai_selloff": {
        "label": "2025 AI & Power Selloff",
        "start_date": "2024-11-01",
        "end_date": "2025-03-31",
        "tickers": ["NVDA", "AVGO", "MSFT", "AAPL", "VST", "CEG", "TLT"],
    },
}


def calculate_trailing_adv(volume_df: pd.DataFrame, adv_window: int = DEFAULT_ADV_WINDOW) -> pd.Series:
    """
    Computes trailing Average Daily Volume (ADV) over the most recent `adv_window`
    trading days so liquidity metrics reflect recent market depth:
        ADV_i = mean(volume_i[-adv_window:])
    """
    if adv_window <= 0:
        raise ValueError("adv_window must be a positive integer.")
    if volume_df.empty:
        return pd.Series(dtype=float)
    return volume_df.tail(adv_window).mean()


def fetch_historical_prices_and_volumes(
    tickers: List[str],
    period: str = DEFAULT_LOOKBACK_PERIOD,
    interval: str = "1d",
    min_observations: int = 15,
    retries: int = 2,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    adv_window: int = DEFAULT_ADV_WINDOW,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, InstrumentMetadata], str]:
    """
    Downloads historical close prices and trading volumes online using yfinance.
    If both `start_date` and `end_date` are provided, passes them to yfinance
    instead of `period`. Otherwise defaults to `period="252d"` (1 trading year).
    Performs bounded retries on transient connection failures.
    Returns:
        close_df: DataFrame of closing prices (in instrument native trading units, corrected for subunits)
        volume_df: DataFrame of share trading volumes
        metadata_map: Dict mapping ticker to InstrumentMetadata
        fetch_timestamp: UTC ISO timestamp of retrieval
    Raises:
        MarketDataError, TickerNotFoundError, InsufficientDataError, RateLimitError, ValueError
    """
    if not tickers:
        raise ValueError("Tickers list cannot be empty.")
    if bool(start_date) != bool(end_date):
        raise ValueError("Both start_date and end_date must be provided together.")
    if adv_window <= 0:
        raise ValueError("adv_window must be a positive integer.")

    clean_tickers = [t.strip().upper() for t in tickers]
    metadata_map: Dict[str, InstrumentMetadata] = {}

    for t in clean_tickers:
        meta = get_ticker_metadata(t)
        metadata_map[t] = meta

    fetch_time = datetime.now(timezone.utc).isoformat()
    raw_df: Optional[pd.DataFrame] = None
    last_err: Optional[Exception] = None

    download_kwargs: Dict[str, object] = {
        "tickers": clean_tickers,
        "interval": interval,
        "progress": False,
        "auto_adjust": True,
        "timeout": 10,
    }
    if start_date and end_date:
        download_kwargs["start"] = start_date
        download_kwargs["end"] = end_date
    else:
        download_kwargs["period"] = period

    for attempt in range(retries + 1):
        try:
            # yfinance download
            raw_df = yf.download(**download_kwargs)
            if raw_df is not None and not raw_df.empty:
                break
        except Exception as e:
            last_err = e
            err_str = str(e).lower()
            if "rate" in err_str or "too many" in err_str:
                if attempt < retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise RateLimitError(f"Rate limited while downloading historical data: {e}") from e
            if attempt < retries:
                time.sleep(1.0 * (attempt + 1))
                continue

    if raw_df is None or raw_df.empty:
        raise MarketDataError(
            f"Failed to fetch market data online for {clean_tickers}. Error: {last_err or 'Empty response from provider'}"
        )

    # Extract Close and Volume series
    close_data: Dict[str, pd.Series] = {}
    volume_data: Dict[str, pd.Series] = {}

    # Multi-ticker downloads have MultiIndex columns (Price, Ticker) or (Ticker, Price)
    if isinstance(raw_df.columns, pd.MultiIndex):
        level_0 = raw_df.columns.get_level_values(0)
        if "Close" in level_0:
            closes_sub = raw_df["Close"]
            vols_sub = raw_df["Volume"] if "Volume" in level_0 else pd.DataFrame()
            for t in clean_tickers:
                if t in closes_sub.columns:
                    close_data[t] = closes_sub[t]
                    volume_data[t] = vols_sub[t] if t in vols_sub.columns else pd.Series(dtype=float)
        else:
            # Level 1 might be Close
            for t in clean_tickers:
                try:
                    c = raw_df.xs(key=(t, "Close"), axis=1, drop_level=True)
                    v = raw_df.xs(key=(t, "Volume"), axis=1, drop_level=True)
                    close_data[t] = c
                    volume_data[t] = v
                except Exception:
                    pass
    else:
        # Single ticker case
        t = clean_tickers[0]
        if "Close" in raw_df.columns:
            close_data[t] = raw_df["Close"]
        if "Volume" in raw_df.columns:
            volume_data[t] = raw_df["Volume"]

    # Verify every requested ticker has returned data
    missing_tickers = [t for t in clean_tickers if t not in close_data or close_data[t].dropna().empty]
    if missing_tickers:
        raise TickerNotFoundError(
            f"No usable historical data returned for: {', '.join(missing_tickers)}. Check ticker symbols."
        )

    close_df = pd.DataFrame(close_data)
    volume_df = pd.DataFrame(volume_data)

    # Forward fill bounded to 2 trading days to account for holiday differences, then drop unaligned edges
    close_df = close_df.ffill(limit=2).dropna()
    volume_df = volume_df.reindex(close_df.index).ffill(limit=2).fillna(0.0)

    if len(close_df) < min_observations:
        raise InsufficientDataError(
            f"Insufficient aligned trading observations ({len(close_df)} found, minimum {min_observations} required). "
            f"Check if tickers trade on conflicting market schedules or have insufficient history."
        )

    # Correct subunit pricing (e.g. GBp pence -> GBP pounds)
    for t in clean_tickers:
        meta = metadata_map[t]
        if meta.is_subunit and meta.subunit_factor > 1.0:
            close_df[t] = close_df[t] / meta.subunit_factor

    return close_df, volume_df, metadata_map, fetch_time


def align_fx_to_calendar(
    fx_series: pd.Series,
    target_index: pd.DatetimeIndex,
    from_currency: str = "",
    to_currency: str = "",
) -> pd.Series:
    """
    Aligns an FX rate series onto an equity trading calendar index:
    - Validates that the FX series has at least one valid numeric observation.
    - Normalizes both indices to timezone-naive date-only timestamps.
    - Reindexes onto the sorted union of dates, applies full `.ffill().bfill()`,
      and extracts the target calendar dates with the original `target_index`.
    """
    fx_clean = pd.to_numeric(fx_series, errors="coerce").dropna()
    if fx_clean.empty:
        pair_label = f"{from_currency}/{to_currency}".strip("/") or "FX"
        raise FXConversionError(
            f"Missing FX rate observations when aligning {pair_label} to trading calendar."
        )

    fx_dt = pd.to_datetime(fx_clean.index)
    if fx_dt.tz is not None:
        fx_dt = fx_dt.tz_localize(None)
    fx_dt = fx_dt.normalize()
    fx_clean = pd.Series(fx_clean.values, index=fx_dt, dtype=float)
    fx_clean = fx_clean.groupby(level=0).last().sort_index()

    target_dt = pd.to_datetime(target_index)
    if target_dt.tz is not None:
        target_dt = target_dt.tz_localize(None)
    target_dt = target_dt.normalize()

    union_idx = fx_clean.index.union(target_dt).sort_values()
    aligned = fx_clean.reindex(union_idx).ffill().bfill().reindex(target_dt)

    if aligned.isna().any():
        pair_label = f"{from_currency}/{to_currency}".strip("/") or "FX"
        raise FXConversionError(
            f"Missing FX rate observations when aligning {pair_label} to trading calendar."
        )

    aligned.index = target_index
    return aligned


def fetch_fx_history(
    from_currency: str,
    to_currency: str,
    period: str = DEFAULT_LOOKBACK_PERIOD,
    target_index: Optional[pd.DatetimeIndex] = None,
    retries: int = 2,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.Series:
    """
    Retrieves historical FX exchange rates online to convert from_currency -> to_currency.
    Quote Direction:
      1 unit of from_currency = rate units of to_currency.
      Converted_Price = Original_Price * rate.
    Handles reciprocal lookup if the inverse pair is standard on Yahoo Finance (e.g. USD/INR).
    Aligns dates against target_index using bounded forward-fill.
    """
    if bool(start_date) != bool(end_date):
        raise ValueError("Both start_date and end_date must be provided together.")

    from_curr = from_currency.strip().upper()
    to_curr = to_currency.strip().upper()

    if from_curr == to_curr:
        if target_index is not None:
            return pd.Series(1.0, index=target_index)
        return pd.Series([1.0])

    # Direct pair symbol, e.g., EURUSD=X (1 EUR = X USD)
    direct_symbol = f"{from_curr}{to_curr}=X"
    inverse_symbol = f"{to_curr}{from_curr}=X"

    fx_series: Optional[pd.Series] = None
    last_err: Optional[Exception] = None

    fx_kwargs: Dict[str, object] = {
        "progress": False,
        "auto_adjust": True,
        "timeout": 10,
    }
    if start_date and end_date:
        fx_kwargs["start"] = start_date
        fx_kwargs["end"] = end_date
    else:
        fx_kwargs["period"] = period

    for attempt in range(retries + 1):
        try:
            # Try direct pair first
            df = yf.download(direct_symbol, **fx_kwargs)
            if df is not None and not df.empty and "Close" in df:
                close = df["Close"]
                if isinstance(close, pd.DataFrame):
                    close = close.iloc[:, 0]
                close = close.dropna()
                if len(close) >= 5:
                    fx_series = close
                    break

            # Try inverse pair
            df_inv = yf.download(inverse_symbol, **fx_kwargs)
            if df_inv is not None and not df_inv.empty and "Close" in df_inv:
                close_inv = df_inv["Close"]
                if isinstance(close_inv, pd.DataFrame):
                    close_inv = close_inv.iloc[:, 0]
                close_inv = close_inv.dropna()
                if len(close_inv) >= 5:
                    # Invert rate: 1 from_currency = 1 / rate to_currency
                    fx_series = 1.0 / close_inv
                    break
        except Exception as e:
            last_err = e
            if attempt < retries:
                time.sleep(1.0 * (attempt + 1))
                continue

    if fx_series is None or fx_series.empty:
        raise FXConversionError(
            f"Unable to retrieve online FX rates for {from_curr} -> {to_curr} (tried {direct_symbol} & {inverse_symbol}). "
            f"Details: {last_err or 'No data returned.'}"
        )

    # Align to target equity calendar using date-only normalized union + ffill/bfill
    if target_index is not None:
        fx_series = align_fx_to_calendar(
            fx_series=fx_series,
            target_index=target_index,
            from_currency=from_curr,
            to_currency=to_curr,
        )

    return fx_series
