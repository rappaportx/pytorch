#!/usr/bin/env python3
"""Find out what's eating your Anthropic credits.

This talks to the Anthropic **Admin API** (organization-level reporting), which
is separate from the Messages API and requires an *admin* API key
(``sk-ant-admin...``). It pulls two reports and prints a ranked breakdown:

1. **Cost report** (``/v1/organizations/cost_report``) -> real USD spend,
   grouped by model and by workspace. This is the "what is eating my credits"
   answer in actual dollars.
2. **Messages usage report** (``/v1/organizations/usage_report/messages``) ->
   token counts, grouped by API key + model.

Because the cost report *cannot* group by API key, the script also computes an
**estimated USD cost per API key** by multiplying each key's per-model token
counts by list prices. That answers "which key/app is spending" in dollars.
The estimate is approximate -- see ``DEFAULT_PRICES`` and the notes printed at
the end. The cost report is the source of truth for exact dollars.

Usage::

    export ANTHROPIC_ADMIN_KEY=sk-ant-admin-...
    python anthropic_credit_report.py --days 30

Only dependency beyond the stdlib is ``requests``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, Iterator

import requests

DEFAULT_BASE_URL = "https://api.anthropic.com"
ANTHROPIC_VERSION = "2023-06-01"
# The cost report only supports 1-day buckets; usage report also accepts 1h/1m.
BUCKET_WIDTH = "1d"
# Max time buckets the API returns per page for 1d granularity.
PAGE_LIMIT = 31

# List prices in USD per 1M tokens, as (uncached_input, output). Cache and tier
# adjustments are derived from these (see _estimated_cost_usd). Standard tier,
# <=200k context. Prices drift and vary by tier/context window -- override with
# --prices <file.json>. The cost report is authoritative for exact dollars.
DEFAULT_PRICES: dict[str, tuple[float, float]] = {
    "claude-fable-5": (10.0, 50.0),
    "claude-mythos-5": (10.0, 50.0),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-opus-4-7": (5.0, 25.0),
    "claude-opus-4-6": (5.0, 25.0),
    "claude-opus-4-5": (5.0, 25.0),
    "claude-opus-4-1": (15.0, 75.0),
    "claude-opus-4": (15.0, 75.0),
    "claude-3-opus": (15.0, 75.0),
    "claude-sonnet-5": (3.0, 15.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-sonnet-4-5": (3.0, 15.0),
    "claude-sonnet-4": (3.0, 15.0),
    "claude-3-7-sonnet": (3.0, 15.0),
    "claude-3-5-sonnet": (3.0, 15.0),
    "claude-haiku-4-5": (1.0, 5.0),
    "claude-3-5-haiku": (0.80, 4.0),
    "claude-3-haiku": (0.25, 1.25),
}

# Cache multipliers relative to the uncached input price.
CACHE_READ_MULT = Decimal("0.10")
CACHE_WRITE_5M_MULT = Decimal("1.25")
CACHE_WRITE_1H_MULT = Decimal("2.00")


def _iso_day_start(dt: datetime) -> str:
    """RFC 3339 timestamp snapped to the start of the UTC day."""
    day = dt.astimezone(timezone.utc).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    return day.strftime("%Y-%m-%dT%H:%M:%SZ")


def _get_paginated(
    session: requests.Session, base_url: str, path: str, params: dict[str, Any]
) -> Iterator[dict[str, Any]]:
    """Yield every time-bucket in ``data`` across all pages of a report."""
    params = dict(params)
    url = f"{base_url.rstrip('/')}{path}"
    while True:
        resp = session.get(url, params=params, timeout=60)
        if resp.status_code == 401:
            sys.exit(
                "401 Unauthorized. This endpoint needs an *admin* API key "
                "(sk-ant-admin...), not a regular Messages API key."
            )
        if resp.status_code >= 400:
            sys.exit(f"HTTP {resp.status_code} from {path}: {resp.text}")
        payload = resp.json()
        yield from payload.get("data", [])
        if not payload.get("has_more"):
            return
        params["page"] = payload["next_page"]


def _iter_results(
    session: requests.Session,
    base_url: str,
    path: str,
    starting_at: str,
    group_by: list[str],
) -> Iterator[dict[str, Any]]:
    """Yield each flattened ``results`` item across every bucket/page."""
    params = {
        "starting_at": starting_at,
        "bucket_width": BUCKET_WIDTH,
        "group_by[]": group_by,
        "limit": PAGE_LIMIT,
    }
    for bucket in _get_paginated(session, base_url, path, params):
        yield from bucket.get("results", [])


def cost_by_group(
    session: requests.Session, base_url: str, starting_at: str, group_by: str
) -> dict[str, Decimal]:
    """Total USD spend keyed by model/description (group_by='description')
    or by workspace (group_by='workspace_id')."""
    totals: dict[str, Decimal] = defaultdict(Decimal)
    for item in _iter_results(
        session, base_url, "/v1/organizations/cost_report", starting_at, [group_by]
    ):
        # amount is a decimal string in the lowest currency unit (cents).
        dollars = Decimal(item["amount"]) / Decimal(100)
        if group_by == "workspace_id":
            key = item.get("workspace_id") or "(default workspace)"
        else:
            # Token costs carry a model; server-tool/session costs don't.
            key = (
                item.get("model")
                or item.get("description")
                or f"[{item.get('cost_type', 'other')}]"
            )
        totals[key] += dollars
    return totals


def usage_items(
    session: requests.Session, base_url: str, starting_at: str
) -> list[dict[str, Any]]:
    """All usage results grouped by API key, model, and service tier."""
    return list(
        _iter_results(
            session,
            base_url,
            "/v1/organizations/usage_report/messages",
            starting_at,
            ["api_key_id", "model", "service_tier"],
        )
    )


def _price_for(
    model: str, prices: dict[str, tuple[Decimal, Decimal]]
) -> tuple[Decimal, Decimal] | None:
    """Look up (input, output) price for a model id. Exact match first, then
    the longest matching known prefix (handles dated snapshots)."""
    if model in prices:
        return prices[model]
    for key in sorted(prices, key=len, reverse=True):
        if model.startswith(key):
            return prices[key]
    return None


def _estimated_cost_usd(
    item: dict[str, Any], prices: dict[str, tuple[Decimal, Decimal]]
) -> Decimal | None:
    """Estimate one usage item's USD cost. None if the model isn't priced."""
    price = _price_for(item.get("model") or "", prices)
    if price is None:
        return None
    in_price, out_price = price
    cache = item.get("cache_creation") or {}
    tokens_cost = (
        Decimal(item.get("uncached_input_tokens", 0)) * in_price
        + Decimal(item.get("output_tokens", 0)) * out_price
        + Decimal(item.get("cache_read_input_tokens", 0)) * in_price * CACHE_READ_MULT
        + Decimal(cache.get("ephemeral_5m_input_tokens", 0))
        * in_price
        * CACHE_WRITE_5M_MULT
        + Decimal(cache.get("ephemeral_1h_input_tokens", 0))
        * in_price
        * CACHE_WRITE_1H_MULT
    ) / Decimal(1_000_000)
    # Batch tier is 50% off list. Other tiers are billed at standard here.
    if item.get("service_tier") == "batch":
        tokens_cost *= Decimal("0.5")
    return tokens_cost


def estimated_cost_by_key(
    items: list[dict[str, Any]], prices: dict[str, tuple[Decimal, Decimal]]
) -> tuple[dict[str, Decimal], set[str]]:
    """Estimated USD per API key, plus the set of models we couldn't price."""
    totals: dict[str, Decimal] = defaultdict(Decimal)
    unpriced: set[str] = set()
    for item in items:
        cost = _estimated_cost_usd(item, prices)
        if cost is None:
            unpriced.add(item.get("model") or "(unknown)")
            continue
        totals[item.get("api_key_id") or "(console / no key)"] += cost
    return totals, unpriced


def tokens_by_key_model(
    items: list[dict[str, Any]],
) -> dict[tuple[str, str], dict[str, int]]:
    """Token usage keyed by (api_key_id, model), summed over service tier."""
    totals: dict[tuple[str, str], dict[str, int]] = defaultdict(
        lambda: {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
    )
    for item in items:
        key = (
            item.get("api_key_id") or "(console / no key)",
            item.get("model") or "(unknown)",
        )
        cache = item.get("cache_creation") or {}
        agg = totals[key]
        agg["input"] += item.get("uncached_input_tokens", 0)
        agg["output"] += item.get("output_tokens", 0)
        agg["cache_read"] += item.get("cache_read_input_tokens", 0)
        agg["cache_write"] += cache.get("ephemeral_5m_input_tokens", 0) + cache.get(
            "ephemeral_1h_input_tokens", 0
        )
    return totals


def _fmt_usd(amount: Decimal) -> str:
    return f"${amount.quantize(Decimal('0.01')):>12,}"


def _print_cost_table(title: str, totals: dict[str, Decimal], top: int) -> None:
    print(f"\n{title}")
    print("-" * len(title))
    if not totals:
        print("  (nothing in this period)")
        return
    ranked = sorted(totals.items(), key=lambda kv: kv[1], reverse=True)
    grand = sum(totals.values(), Decimal(0))
    for name, amount in ranked[:top]:
        share = (amount / grand * 100) if grand else Decimal(0)
        print(f"  {_fmt_usd(amount)}  ({share:5.1f}%)  {name}")
    if len(ranked) > top:
        rest = sum((a for _, a in ranked[top:]), Decimal(0))
        print(f"  {_fmt_usd(rest)}  ( ... )  {len(ranked) - top} more")
    print(f"  {_fmt_usd(grand)}  (100.0%)  TOTAL")


def _print_token_table(
    totals: dict[tuple[str, str], dict[str, int]], top: int
) -> None:
    title = "Token usage by API key + model"
    print(f"\n{title}")
    print("-" * len(title))
    if not totals:
        print("  (no usage in this period)")
        return

    def total_tokens(v: dict[str, int]) -> int:
        return v["input"] + v["output"] + v["cache_read"] + v["cache_write"]

    ranked = sorted(totals.items(), key=lambda kv: total_tokens(kv[1]), reverse=True)
    print(f"  {'total':>14}  {'in':>12}  {'out':>12}  {'cache_r':>12}  key / model")
    for (api_key, model), v in ranked[:top]:
        print(
            f"  {total_tokens(v):>14,}  {v['input']:>12,}  {v['output']:>12,}"
            f"  {v['cache_read']:>12,}  {api_key} / {model}"
        )


def _load_prices(path: str | None) -> dict[str, tuple[Decimal, Decimal]]:
    prices = {k: (Decimal(str(i)), Decimal(str(o))) for k, (i, o) in DEFAULT_PRICES.items()}
    if path:
        with open(path) as fh:
            for model, pair in json.load(fh).items():
                prices[model] = (Decimal(str(pair[0])), Decimal(str(pair[1])))
    return prices


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--api-key",
        default=os.environ.get("ANTHROPIC_ADMIN_KEY")
        or os.environ.get("ANTHROPIC_API_KEY"),
        help="Admin API key (sk-ant-admin...). Defaults to "
        "$ANTHROPIC_ADMIN_KEY / $ANTHROPIC_API_KEY.",
    )
    parser.add_argument(
        "--days", type=int, default=30, help="Look back this many days (default 30)."
    )
    parser.add_argument(
        "--top", type=int, default=15, help="Rows to show per table (default 15)."
    )
    parser.add_argument(
        "--prices",
        metavar="FILE",
        help='JSON file overriding list prices: {"model-id": [input_per_mtok, '
        'output_per_mtok], ...}. Merged over the built-in defaults.',
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("ANTHROPIC_BASE_URL", DEFAULT_BASE_URL),
        help="API base URL (default %(default)s).",
    )
    args = parser.parse_args()

    if not args.api_key:
        parser.error(
            "No admin key given. Set $ANTHROPIC_ADMIN_KEY or pass --api-key. "
            "It must be an admin key (sk-ant-admin...), not a Messages API key."
        )

    prices = _load_prices(args.prices)
    starting_at = _iso_day_start(datetime.now(timezone.utc) - timedelta(days=args.days))

    session = requests.Session()
    session.headers.update(
        {"x-api-key": args.api_key, "anthropic-version": ANTHROPIC_VERSION}
    )

    print(f"Anthropic credit report  |  since {starting_at}  |  {args.base_url}")

    # Real dollars from the cost report.
    _print_cost_table(
        "Cost by model (USD, exact)",
        cost_by_group(session, args.base_url, starting_at, "description"),
        args.top,
    )

    # One usage fetch feeds both the per-key estimate and the token detail.
    items = usage_items(session, args.base_url, starting_at)
    est_by_key, unpriced = estimated_cost_by_key(items, prices)
    _print_cost_table("Cost by API key (USD, ESTIMATED)", est_by_key, args.top)
    if unpriced:
        print(
            "  note: no price for "
            + ", ".join(sorted(unpriced))
            + " -- add them via --prices to include in the estimate."
        )

    _print_cost_table(
        "Cost by workspace (USD, exact)",
        cost_by_group(session, args.base_url, starting_at, "workspace_id"),
        args.top,
    )
    _print_token_table(tokens_by_key_model(items), args.top)

    print(
        "\nCost-by-model / workspace are exact (cost report). Cost-by-API-key is "
        "ESTIMATED from token counts x list prices (batch tier -50%; other tiers, "
        "context-window premiums, and price changes are not modeled)."
    )


if __name__ == "__main__":
    main()
