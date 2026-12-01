"""Project 2 — Personal inflation tracker.

Your inflation is the spend-weighted price change of YOUR basket, which is
rarely the official CPI basket. Core input is a receipt CSV / manual table:
item, category, price_then, price_now (or two dated receipts). OCR of paper
receipts (Tesseract) is an OPTIONAL extra — see `ocr_receipt()`.

Official comparison: BLS CPI (key-free) via live_data.get_cpi_yoy().
"""
from __future__ import annotations

import pandas as pd

from .live_data import get_cpi_yoy

SAMPLE_RECEIPTS = [
    # item, category, monthly_spend_then (INR-style basket kept currency-neutral), price_change_pct
    {"item": "Milk 1L x 12", "category": "Food at home", "monthly_spend": 720.0, "price_change_pct": 6.5},
    {"item": "Rice 5kg", "category": "Food at home", "monthly_spend": 650.0, "price_change_pct": 4.2},
    {"item": "Eggs x 30", "category": "Food at home", "monthly_spend": 240.0, "price_change_pct": 11.0},
    {"item": "Cooking oil 1L", "category": "Food at home", "monthly_spend": 180.0, "price_change_pct": -2.0},
    {"item": "Rent", "category": "Shelter", "monthly_spend": 15000.0, "price_change_pct": 5.0},
    {"item": "Electricity", "category": "Energy", "monthly_spend": 1400.0, "price_change_pct": 3.1},
    {"item": "Petrol / transport", "category": "Energy", "monthly_spend": 3000.0, "price_change_pct": 1.5},
    {"item": "Eating out", "category": "Food away", "monthly_spend": 2500.0, "price_change_pct": 8.4},
]


def sample_receipts() -> pd.DataFrame:
    df = pd.DataFrame(SAMPLE_RECEIPTS)
    df.attrs["label"] = "SAMPLE basket (illustrative — replace with your receipts)"
    return df


def personal_inflation(df: pd.DataFrame) -> dict:
    """Spend-weighted average price change = your personal inflation rate."""
    need = {"monthly_spend", "price_change_pct"}
    if not need.issubset(df.columns):
        raise ValueError(f"receipt table needs columns {sorted(need)}")
    total = float(df["monthly_spend"].sum())
    if total <= 0:
        raise ValueError("total spend must be positive")
    rate = round(float((df["monthly_spend"] * df["price_change_pct"]).sum() / total), 2)
    by_cat = {}
    for cat, g in df.groupby("category"):
        by_cat[str(cat)] = round(
            float((g["monthly_spend"] * g["price_change_pct"]).sum() / g["monthly_spend"].sum()), 2)
    top = df.loc[df["price_change_pct"].idxmax()]
    return {
        "personal_inflation_pct": rate,
        "monthly_spend_total": round(total, 2),
        "monthly_extra_cost": round(total * rate / 100.0, 2),
        "by_category_pct": by_cat,
        "fastest_riser": {"item": str(top["item"]), "price_change_pct": float(top["price_change_pct"])},
    }


def compare_with_cpi(df: pd.DataFrame, cpi_series: str = "Food at home") -> dict:
    mine = personal_inflation(df)
    cpi, source = get_cpi_yoy(cpi_series)
    mine["official_cpi_yoy_pct"] = (round(cpi, 2) if cpi is not None else None)
    mine["cpi_source"] = source
    mine["gap_pct_points"] = (
        round(mine["personal_inflation_pct"] - cpi, 2) if cpi is not None else None
    )
    return mine


def receipts_from_prices(df: pd.DataFrame) -> pd.DataFrame:
    """Convert raw receipts (item, category, qty, price_then, price_now) to
    the monthly_spend / price_change_pct shape used above."""
    out = df.copy()
    out["monthly_spend"] = out["qty"] * out["price_then"]
    out["price_change_pct"] = (out["price_now"] / out["price_then"] - 1) * 100
    return out[["item", "category", "monthly_spend", "price_change_pct"]]


def ocr_receipt(image_path: str) -> str | None:
    """OPTIONAL extra: Tesseract OCR if installed. Core works without it."""
    try:
        import pytesseract  # type: ignore
        from PIL import Image  # type: ignore

        return pytesseract.image_to_string(Image.open(image_path))
    except Exception:
        return None
