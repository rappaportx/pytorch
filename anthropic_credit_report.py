#!/usr/bin/env python3
"""Find out what's eating your Anthropic credits.

This talks to the Anthropic **Admin API** (organization-level reporting), which
is separate from the Messages API and requires an *admin* API key
(``sk-ant-admin...``). It pulls two reports and prints a ranked breakdown:

1. **Cost report** (``/v1/organizations/cost_report``) -> real USD spend,
   grouped by model and by workspace. This is the "what is eating my credits"
   answer in actual dollars.
2. **Messages usage report** (``/v1/organizations/usage_report/messages``) ->
   token counts, grouped by API key + model. The cost report *cannot* group by
   API key, so this is how you attribute spend to a specific key/app.

Usage::

    export ANTHROPIC_ADMIN_KEY=sk-ant-admin-...
    python anthropic_credit_report.py --days 30

Only dependency beyond the stdlib is ``requests``.
"""

from __future__ import annotations

import argparse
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


def cost_by_group(
    session: requests.Session, base_url: str, starting_at: str, group_by: str
) -> dict[str, Decimal]:
    """Total USD spend keyed by model/description (group_by='description')
    or by workspace (group_by='workspace_id')."""
    totals: dict[str, Decimal] = defaultdict(Decimal)
    params = {
        "starting_at": starting_at,
        "bucket_width": BUCKET_WIDTH,
        "group_by[]": [group_by],
        "limit": PAGE_LIMIT,
    }
    for bucket in _get_paginated(
        session, base_url, "/v1/organizations/cost_report", params
    ):
        for item in bucket.get("results", []):
            # amount is a decimal string in the lowest currency unit (cents).
            dollars = Decimal(item["amount"]) / Decimal(100)
            if group_by == "workspace_id":
                key = item.get("workspace_id") or "(default workspace)"
            else:
                # Token costs carry a model; server-tool/session costs don't.
                key = item.get("model") or item.get("description") or (
                    f"[{item.get('cost_type', 'other')}]"
                )
            totals[key] += dollars
    return totals


def tokens_by_key_model(
    session: requests.Session, base_url: str, starting_at: str
) -> dict[tuple[str, str], dict[str, int]]:
    """Token usage keyed by (api_key_id, model)."""
    totals: dict[tuple[str, str], dict[str, int]] = defaultdict(
        lambda: {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
    )
    params = {
        "starting_at": starting_at,
        "bucket_width": BUCKET_WIDTH,
        "group_by[]": ["api_key_id", "model"],
        "limit": PAGE_LIMIT,
    }
    for bucket in _get_paginated(
        session, base_url, "/v1/organizations/usage_report/messages", params
    ):
        for item in bucket.get("results", []):
            key = (
                item.get("api_key_id") or "(console / no key)",
                item.get("model") or "(unknown)",
            )
            cache = item.get("cache_creation") or {}
            agg = totals[key]
            agg["input"] += item.get("uncached_input_tokens", 0)
            agg["output"] += item.get("output_tokens", 0)
            agg["cache_read"] += item.get("cache_read_input_tokens", 0)
            agg["cache_write"] += cache.get(
                "ephemeral_5m_input_tokens", 0
            ) + cache.get("ephemeral_1h_input_tokens", 0)
    return totals


def _fmt_usd(amount: Decimal) -> str:
    return f"${amount.quantize(Decimal('0.01')):>12,}"


def _print_cost_table(title: str, totals: dict[str, Decimal], top: int) -> None:
    print(f"\n{title}")
    print("-" * len(title))
    if not totals:
        print("  (no spend in this period)")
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
    title = "Token usage by API key + model  (attribution proxy for spend)"
    print(f"\n{title}")
    print("-" * len(title))
    if not totals:
        print("  (no usage in this period)")
        return

    def total_tokens(v: dict[str, int]) -> int:
        return v["input"] + v["output"] + v["cache_read"] + v["cache_write"]

    ranked = sorted(totals.items(), key=lambda kv: total_tokens(kv[1]), reverse=True)
    header = f"  {'total':>14}  {'in':>12}  {'out':>12}  {'cache_r':>12}  key / model"
    print(header)
    for (api_key, model), v in ranked[:top]:
        print(
            f"  {total_tokens(v):>14,}  {v['input']:>12,}  {v['output']:>12,}"
            f"  {v['cache_read']:>12,}  {api_key} / {model}"
        )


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

    starting_at = _iso_day_start(datetime.now(timezone.utc) - timedelta(days=args.days))

    session = requests.Session()
    session.headers.update(
        {"x-api-key": args.api_key, "anthropic-version": ANTHROPIC_VERSION}
    )

    print(f"Anthropic credit report  |  since {starting_at}  |  {args.base_url}")

    _print_cost_table(
        "Cost by model (USD)",
        cost_by_group(session, args.base_url, starting_at, "description"),
        args.top,
    )
    _print_cost_table(
        "Cost by workspace (USD)",
        cost_by_group(session, args.base_url, starting_at, "workspace_id"),
        args.top,
    )
    _print_token_table(
        tokens_by_key_model(session, args.base_url, starting_at), args.top
    )
    print(
        "\nNote: the Cost Report cannot group by API key, so use the token "
        "table above to see which key/app drives the model spend."
    )


if __name__ == "__main__":
    main()
