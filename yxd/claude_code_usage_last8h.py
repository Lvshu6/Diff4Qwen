#!/usr/bin/env python3
"""Report recent local Claude Code token usage and estimated DeepSeek cost.

Token usage is read from:
    ~/.claude/projects/**/*.jsonl   (Claude Code / VS Code extension sessions)

Only `assistant` entries with a `message.usage` object are counted. Claude
Code writes one `assistant` entry per streamed chunk with an IDENTICAL
`message.usage` for the same `requestId`; these are deduplicated by
(requestId + token tuple) so each API response is counted once. Entries of
type `api-request` / `api-request-blob` carry no usage and are ignored.

Because Claude Code is pointed at a DeepSeek-compatible API here, cost is
estimated with DeepSeek's public pricing (CNY, peak / off-peak), NOT with
Anthropic pricing. `cost-state.totalCostUSD` in the log is Anthropic's own
billing figure and is deliberately ignored.

Token mapping (Claude Code -> DeepSeek billing):
    cache_read_input_tokens      -> cache_hit
    input_tokens + cache_creation_input_tokens -> cache_miss (uncached)
    output_tokens                -> output
    output_tokens_details.thinking_tokens is a subset of output_tokens:
    it is reported but NOT billed twice.

Model mapping: logs record the client-side alias (e.g. claude-opus-5-5),
not the DeepSeek model. Use --model-map to map aliases to the pricing keys
below; unmatched models use --default-model.
"""

import argparse
import json
import sqlite3  # kept for backwards-compatible --codex-home style titles (unused)
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

UTC = timezone.utc
LOCAL_TZ = timezone(timedelta(hours=8), name="Asia/Shanghai")

# DeepSeek official public pricing, CNY per 1M tokens (same as codex_usage_last8h.py).
# Peak: 09:00-12:00 and 14:00-18:00 Asia/Shanghai on weekdays, excluding holidays.
DEFAULT_PRICING = {
    "deepseek-flash": {
        "cache_hit": {"peak": 0.04, "off_peak": 0.02},
        "cache_miss": {"peak": 2.00, "off_peak": 1.00},
        "output": {"peak": 8.00, "off_peak": 4.00},
    },
    "deepseek-v4-pro": {
        "cache_hit": {"peak": 0.30, "off_peak": 0.15},
        "cache_miss": {"peak": 9.00, "off_peak": 4.50},
        "output": {"peak": 27.00, "off_peak": 13.50},
    },
}

# Common Claude Code aliases -> DeepSeek pricing tier. Override with --model-map.
DEFAULT_MODEL_MAP = {}


def parse_timestamp(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def is_peak(timestamp: datetime, holidays=None) -> bool:
    holidays = holidays or set()
    local_time = timestamp.astimezone(LOCAL_TZ)
    if local_time.weekday() >= 5 or local_time.date().isoformat() in holidays:
        return False
    hour = local_time.hour
    return 9 <= hour < 12 or 14 <= hour < 18


def load_titles(claude_home: Path) -> dict:
    """Read ai-title / aiTitle events; fall back to project directory names."""
    titles = {}
    projects = claude_home / "projects"
    if projects.is_dir():
        for d in projects.iterdir():
            if d.is_dir():
                titles[d.name] = d.name  # e.g. d--Project-xxx
    for path in (claude_home / "projects").rglob("*.jsonl"):
        session_id = path.stem
        try:
            with path.open(encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if event.get("type") == "ai-title" and event.get("aiTitle"):
                        titles[session_id] = str(event["aiTitle"])
                        break
        except OSError:
            continue
    return titles


@dataclass
class SessionUsage:
    session_id: str
    path: Path
    source: str = ""
    cwd: str = ""
    model: str = "unknown"
    title: str = ""
    started_at: Optional[datetime] = None
    last_at: Optional[datetime] = None
    input_tokens: int = 0          # uncached input (Claude: message.usage.input_tokens)
    cached_input_tokens: int = 0   # cache read
    cache_write_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_output_tokens: int = 0
    records: int = 0
    peak_records: int = 0
    peak_cost_cny: float = 0.0
    off_peak_cost_cny: float = 0.0
    unknown_cost_records: int = 0
    web_searches: int = 0
    models: set = field(default_factory=set)
    priced_as: set = field(default_factory=set)

    @property
    def total_tokens(self) -> int:
        return (self.input_tokens + self.cached_input_tokens
                + self.cache_write_input_tokens + self.output_tokens)

    @property
    def uncached_input_tokens(self) -> int:
        return self.input_tokens + self.cache_write_input_tokens

    @property
    def cost_cny(self) -> Optional[float]:
        if self.unknown_cost_records:
            return None
        return self.peak_cost_cny + self.off_peak_cost_cny

    @property
    def search_cost_cny(self) -> float:
        return self.web_searches * 5 / 1000

    @property
    def estimated_total_cost_cny(self) -> Optional[float]:
        token_cost = self.cost_cny
        return None if token_cost is None else token_cost + self.search_cost_cny


def model_cost(input_tokens: int, cache_write: int, cache_read: int,
               output_tokens: int, model: str, timestamp: datetime,
               pricing: dict, holidays: set) -> Optional[float]:
    rates = pricing.get(model)
    if not rates:
        return None
    period = "peak" if is_peak(timestamp, holidays) else "off_peak"
    cached = cache_read
    uncached = input_tokens + cache_write
    output = output_tokens
    return (
        cached * rates["cache_hit"][period]
        + uncached * rates["cache_miss"][period]
        + output * rates["output"][period]
    ) / 1_000_000


def resolve_model(model: str, pricing: dict, model_map: dict,
                  default_model: str) -> Optional[str]:
    """Map a logged model alias to a pricing key."""
    mapped = model_map.get(model, model)
    if mapped in pricing:
        return mapped
    if default_model in pricing:
        return default_model
    return None


def collect_sessions(claude_home: Path, cutoff: datetime, pricing: dict,
                     holidays: set, model_map: dict, default_model: str,
                     ignore_older_days: float = 1.0):
    sessions = {}
    seen_usage = set()
    titles = load_titles(claude_home)
    projects_dir = claude_home / "projects"
    files = sorted(projects_dir.rglob("*.jsonl")) if projects_dir.is_dir() else []
    for path in files:
        try:
            if datetime.fromtimestamp(path.stat().st_mtime, UTC) < (
                    cutoff - timedelta(days=ignore_older_days)):
                continue
        except OSError:
            continue

        session_id = path.stem
        current_model = "unknown"
        try:
            handle = path.open(encoding="utf-8", errors="replace")
        except OSError:
            continue
        with handle:
            for line in handle:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue

                etype = event.get("type")
                timestamp = parse_timestamp(event.get("timestamp"))

                if etype == "ai-title" and event.get("aiTitle"):
                    titles[session_id] = str(event["aiTitle"])
                    continue

                if etype in ("user", "assistant"):
                    message = event.get("message") or {}
                    if isinstance(message, dict):
                        candidate = (message.get("model")
                                     or event.get("requestedModel"))
                        if candidate:
                            current_model = str(candidate)
                    if event.get("cwd"):
                        sessions.setdefault(
                            session_id,
                            SessionUsage(session_id=session_id, path=path),
                        ).cwd = str(event["cwd"])

                if etype != "assistant":
                    continue

                message = event.get("message") or {}
                usage = message.get("usage") if isinstance(message, dict) else None
                if not isinstance(usage, dict):
                    continue
                if not timestamp or timestamp < cutoff:
                    continue

                model = str(
                    (message.get("model") if isinstance(message, dict) else None)
                    or event.get("requestedModel")
                    or current_model
                )
                in_tokens = int(usage.get("input_tokens", 0) or 0)
                cache_write = int(usage.get("cache_creation_input_tokens", 0) or 0)
                cache_read = int(usage.get("cache_read_input_tokens", 0) or 0)
                out_tokens = int(usage.get("output_tokens", 0) or 0)

                # Deduplicate streamed chunks of the same API response.
                request_key = (event.get("requestId")
                               or (message.get("id") if isinstance(message, dict) else None)
                               or ("ts:" + timestamp.isoformat()))
                dedupe_key = (session_id, request_key, in_tokens,
                              cache_write, cache_read, out_tokens)
                if dedupe_key in seen_usage:
                    continue
                seen_usage.add(dedupe_key)

                session = sessions.setdefault(
                    session_id, SessionUsage(session_id=session_id, path=path)
                )
                session.model = model
                session.models.add(model)
                if session.started_at is None or timestamp < session.started_at:
                    session.started_at = timestamp
                session.last_at = timestamp
                session.records += 1
                session.input_tokens += in_tokens
                session.cache_write_input_tokens += cache_write
                session.cached_input_tokens += cache_read
                session.output_tokens += out_tokens
                details = usage.get("output_tokens_details") or {}
                if isinstance(details, dict):
                    session.reasoning_output_tokens += int(
                        details.get("thinking_tokens", 0) or 0)

                tool_use = usage.get("server_tool_use") or {}
                if isinstance(tool_use, dict):
                    session.web_searches += int(
                        tool_use.get("web_search_requests", 0) or 0)

                priced_model = resolve_model(model, pricing, model_map, default_model)
                if priced_model is None:
                    session.unknown_cost_records += 1
                else:
                    session.priced_as.add(priced_model)
                    cost = model_cost(in_tokens, cache_write, cache_read,
                                      out_tokens, priced_model, timestamp,
                                      pricing, holidays)
                    if cost is None:
                        session.unknown_cost_records += 1
                    elif is_peak(timestamp, holidays):
                        session.peak_records += 1
                        session.peak_cost_cny += cost
                    else:
                        session.off_peak_cost_cny += cost

    for session in sessions.values():
        session.title = titles.get(session.session_id, "")
    return [s for s in sessions.values() if s.records > 0]


def format_int(value):
    return f"{value:,}"


def print_report(sessions, cutoff, now):
    sessions = sorted(sessions, key=lambda item: item.total_tokens, reverse=True)
    print("Claude Code usage report (DeepSeek pricing)")
    print(f"Window: {cutoff.astimezone(LOCAL_TZ):%Y-%m-%d %H:%M:%S} -> "
          f"{now.astimezone(LOCAL_TZ):%Y-%m-%d %H:%M:%S} Asia/Shanghai")
    print(
        "Session  Requests  Input  Cached  Uncached  Output  Reasoning  "
        "Total  Cost(CNY)  Title"
    )
    for session in sessions:
        cost = ("unknown" if session.estimated_total_cost_cny is None
                else f"¥{session.estimated_total_cost_cny:.6f}")
        title = session.title or session.cwd or session.session_id
        priced = ",".join(sorted(session.priced_as)) or "?"
        print(
            f"{session.session_id}  {session.records}  "
            f"{format_int(session.input_tokens)}  "
            f"{format_int(session.cached_input_tokens)}  "
            f"{format_int(session.uncached_input_tokens)}  "
            f"{format_int(session.output_tokens)}  "
            f"{format_int(session.reasoning_output_tokens)}  "
            f"{format_int(session.total_tokens)}  {cost}  "
            f"[{priced}] {title}"
        )
    print()
    totals = {
        "sessions": len(sessions),
        "requests": sum(x.records for x in sessions),
        "input_tokens": sum(x.input_tokens for x in sessions),
        "cached_input_tokens": sum(x.cached_input_tokens for x in sessions),
        "cache_write_input_tokens": sum(x.cache_write_input_tokens for x in sessions),
        "uncached_input_tokens": sum(x.uncached_input_tokens for x in sessions),
        "output_tokens": sum(x.output_tokens for x in sessions),
        "reasoning_output_tokens": sum(x.reasoning_output_tokens for x in sessions),
        "total_tokens": sum(x.total_tokens for x in sessions),
        "peak_requests": sum(x.peak_records for x in sessions),
        "off_peak_requests": sum(
            x.records - x.peak_records - x.unknown_cost_records for x in sessions),
        "unknown_cost_requests": sum(x.unknown_cost_records for x in sessions),
        "web_searches": sum(x.web_searches for x in sessions),
    }
    known = [x.cost_cny for x in sessions if x.cost_cny is not None]
    totals["estimated_token_cost_cny"] = round(sum(known), 6)
    totals["estimated_search_cost_cny"] = round(
        sum(x.search_cost_cny for x in sessions), 6)
    totals["estimated_total_cost_cny"] = round(
        totals["estimated_token_cost_cny"]
        + totals["estimated_search_cost_cny"], 6)
    totals["cost_complete"] = totals["unknown_cost_requests"] == 0
    print(
        f"TOTAL sessions={totals['sessions']} requests={totals['requests']} "
        f"input={format_int(totals['input_tokens'])} "
        f"cached={format_int(totals['cached_input_tokens'])} "
        f"uncached={format_int(totals['uncached_input_tokens'])} "
        f"output={format_int(totals['output_tokens'])} "
        f"total={format_int(totals['total_tokens'])} "
        f"token_cost=¥{totals['estimated_token_cost_cny']:.6f} "
        f"search_cost=¥{totals['estimated_search_cost_cny']:.6f} "
        f"total_cost=¥{totals['estimated_total_cost_cny']:.6f}"
    )
    return totals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours", type=float, default=8)
    parser.add_argument("--claude-home", default=str(Path.home() / ".claude"))
    parser.add_argument("--json", type=Path)
    parser.add_argument("--pricing-json", type=Path,
                        help="Pricing override with the same schema as DEFAULT_PRICING")
    parser.add_argument("--model-map-json", type=Path,
                        help='Alias map file, e.g. {"claude-opus-5-5": "deepseek-v4-pro"}')
    parser.add_argument("--map-model", action="append", default=[],
                        metavar="ALIAS=PRICING_KEY",
                        help="Map a logged alias to a pricing key (repeatable)")
    parser.add_argument("--default-model", default="deepseek-v4-pro",
                        help="Pricing key for unmatched aliases (default: deepseek-v4-pro)")
    parser.add_argument("--holiday", action="append", default=[],
                        help="Asia/Shanghai date YYYY-MM-DD treated as off-peak")
    parser.add_argument("--ignore-older-days", type=float, default=1.0,
                        help="Skip session files older than cutoff minus N days")
    args = parser.parse_args()

    now = datetime.now(UTC)
    cutoff = now - timedelta(hours=args.hours)
    pricing = DEFAULT_PRICING
    if args.pricing_json:
        pricing = json.loads(args.pricing_json.read_text(encoding="utf-8"))

    model_map = dict(DEFAULT_MODEL_MAP)
    if args.model_map_json:
        model_map.update(json.loads(args.model_map_json.read_text(encoding="utf-8")))
    for item in args.map_model:
        if "=" not in item:
            parser.error(f"--map-model expects ALIAS=PRICING_KEY, got {item!r}")
        alias, key = item.split("=", 1)
        model_map[alias.strip()] = key.strip()

    sessions = collect_sessions(
        Path(args.claude_home).expanduser(), cutoff, pricing,
        set(args.holiday), model_map, args.default_model,
        args.ignore_older_days,
    )
    totals = print_report(sessions, cutoff, now)

    if args.json:
        output = {
            "source": "Claude Code (~/.claude/projects/**/*.jsonl)",
            "window": {
                "cutoff_utc": cutoff.isoformat(),
                "now_utc": now.isoformat(),
                "hours": args.hours,
            },
            "pricing": pricing,
            "model_map": model_map,
            "default_model": args.default_model,
            "totals": totals,
            "sessions": [
                {
                    "session_id": s.session_id,
                    "title": s.title,
                    "model": s.model,
                    "models": sorted(s.models),
                    "priced_as": sorted(s.priced_as),
                    "cwd": s.cwd,
                    "path": str(s.path),
                    "requests": s.records,
                    "input_tokens": s.input_tokens,
                    "cached_input_tokens": s.cached_input_tokens,
                    "cache_write_input_tokens": s.cache_write_input_tokens,
                    "uncached_input_tokens": s.uncached_input_tokens,
                    "output_tokens": s.output_tokens,
                    "reasoning_output_tokens": s.reasoning_output_tokens,
                    "total_tokens": s.total_tokens,
                    "estimated_token_cost_cny": (
                        None if s.cost_cny is None else round(s.cost_cny, 6)),
                    "web_searches": s.web_searches,
                    "estimated_search_cost_cny": round(s.search_cost_cny, 6),
                    "estimated_total_cost_cny": (
                        None if s.estimated_total_cost_cny is None
                        else round(s.estimated_total_cost_cny, 6)),
                }
                for s in sessions
            ],
        }
        args.json.write_text(
            json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
