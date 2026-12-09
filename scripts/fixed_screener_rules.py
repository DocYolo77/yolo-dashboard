"""Common EOD screener rules; no network requests or legacy eligibility gate.

The four RS definitions belong to the preset configuration. EMA proximity is
an optional display filter and deliberately does not gate the common universe.
"""
import math


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def passes_common_rules(row):
    fields = ("close", "sma50", "sma200", "adtv20_usd", "adr20", "atr_extension")
    if not all(finite(row.get(field)) for field in fields):
        return False
    return (
        row["close"] > row["sma50"] > 0
        and row["close"] > row["sma200"] > 0
        and row["adtv20_usd"] >= 10_000_000
        and row["adr20"] > 4
        and row["atr_extension"] < 5
    )


def ema_proximity(close, average):
    """Signed percent distance and inclusive +/-4% flag; missing is unavailable."""
    if not finite(close) or close <= 0 or not finite(average) or average <= 0:
        return {"distance_pct": None, "near": False}
    distance = (close / average - 1) * 100
    near = abs(distance) <= 4 or math.isclose(abs(distance), 4, rel_tol=0, abs_tol=1e-9)
    return {"distance_pct": round(distance, 6), "near": near}


def with_ema_flags(row):
    result = dict(row)
    for field in ("ema10", "ema20"):
        proximity = ema_proximity(row.get("close"), row.get(field))
        result[field + "_distance_pct"] = proximity["distance_pct"]
        result["near_" + field] = proximity["near"]
    result["near_either_ema"] = result["near_ema10"] or result["near_ema20"]
    return result


def combine_presets(presets):
    """One row per ticker, retaining every preset that matched that ticker."""
    combined = {}
    for preset_id, rows in presets.items():
        for row in rows:
            symbol = row["symbol"]
            if symbol not in combined:
                combined[symbol] = {**row, "matched_presets": []}
            existing = combined[symbol]
            for field in ("as_of_date", "close"):
                if existing.get(field) != row.get(field):
                    raise ValueError(f"Conflicting {field} for {symbol} in preset union")
            if preset_id not in existing["matched_presets"]:
                existing["matched_presets"].append(preset_id)
    return [combined[symbol] for symbol in sorted(combined)]
