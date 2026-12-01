"""Check remaining AlfaHack LLM budget (LiteLLM GET /key/info) and log it.

    python scripts/check_budget.py
    python scripts/run_local.py ...   # calls this automatically before the run
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mlz_logging import setup_logging  # noqa: E402

log = logging.getLogger("check_budget")
MSK = ZoneInfo("Europe/Moscow")

DEFAULT_BASE_URL = "https://changellenge.up.railway.app/v1"
FALLBACK_BASE_URL = "https://api.alfahack-gateway26.ru/v1"


@dataclass
class BudgetInfo:
    key_alias: str
    key_name: str
    spend: float
    max_budget: float
    remaining: float
    budget_duration: str
    budget_reset_at: datetime | None
    models: list[str]
    base_url: str

    @property
    def used_frac(self) -> float:
        if self.max_budget <= 0:
            return 1.0
        return min(1.0, max(0.0, self.spend / self.max_budget))

    @property
    def left_frac(self) -> float:
        return 1.0 - self.used_frac


def _read_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip("'\"")
    return values


def _openai_creds(*, base_url_override: str | None = None) -> tuple[str, str]:
    file_env = _read_env_file(ROOT / ".env")

    def pick(name: str, default: str = "") -> str:
        return (os.environ.get(name) or file_env.get(name) or default).strip()

    key = pick("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY not found in env / .env")
    base = base_url_override or pick("OPENAI_BASE_URL", DEFAULT_BASE_URL)
    return key, base


def gateway_root(openai_base_url: str) -> str:
    """https://host/v1 → https://host  (LiteLLM /key/info is outside /v1)."""
    raw = openai_base_url.rstrip("/")
    if raw.endswith("/v1"):
        return raw[:-3]
    return raw


def fetch_budget(*, api_key: str, openai_base_url: str, timeout: float = 20.0) -> BudgetInfo:
    root = gateway_root(openai_base_url)
    url = f"{root}/key/info"
    with httpx.Client(timeout=timeout) as client:
        response = client.get(url, headers={"Authorization": f"Bearer {api_key}"})
        response.raise_for_status()
        payload = response.json()
    info = payload.get("info") or payload
    spend = float(info.get("spend") or 0.0)
    max_budget = float(info.get("max_budget") or 0.0)
    reset_raw = info.get("budget_reset_at")
    reset_at = None
    if reset_raw:
        reset_at = datetime.fromisoformat(str(reset_raw).replace("Z", "+00:00"))
        if reset_at.tzinfo is None:
            reset_at = reset_at.replace(tzinfo=timezone.utc)
    return BudgetInfo(
        key_alias=str(info.get("key_alias") or "—"),
        key_name=str(info.get("key_name") or "sk-…"),
        spend=spend,
        max_budget=max_budget,
        remaining=max(0.0, max_budget - spend),
        budget_duration=str(info.get("budget_duration") or "—"),
        budget_reset_at=reset_at,
        models=[str(m) for m in (info.get("models") or [])],
        base_url=root,
    )


def _bar(frac_left: float, width: int = 24) -> str:
    filled = int(round(frac_left * width))
    filled = min(width, max(0, filled))
    return "█" * filled + "░" * (width - filled)


def format_budget(info: BudgetInfo) -> str:
    host = urlparse(info.base_url).netloc or info.base_url
    reset = "—"
    if info.budget_reset_at is not None:
        reset = info.budget_reset_at.astimezone(MSK).strftime("%Y-%m-%d %H:%M %Z")
    models = ", ".join(info.models) if info.models else "—"
    pct = 100.0 * info.left_frac
    return "\n".join(
        [
            "LLM budget (AlfaHack gateway)",
            f"  key      {info.key_alias}  ({info.key_name})",
            f"  host     {host}",
            f"  model    {models}",
            f"  spent    {info.spend:,.2f} / {info.max_budget:,.2f} RUB  (window {info.budget_duration})",
            f"  left     {info.remaining:,.2f} RUB  ({pct:.1f}%)",
            f"  bar      [{_bar(info.left_frac)}] {pct:.0f}% left",
            f"  reset    {reset}",
        ]
    )


def log_budget(info: BudgetInfo) -> None:
    text = format_budget(info)
    if info.left_frac <= 0.05:
        log.error("%s", text)
    elif info.left_frac <= 0.20:
        log.warning("%s", text)
    else:
        log.info("%s", text)


def check_and_log(*, base_url_override: str | None = None, fail_if_empty: bool = False) -> BudgetInfo | None:
    """Fetch budget and log it. Returns None if the check itself failed (non-fatal)."""
    try:
        api_key, base_url = _openai_creds(base_url_override=base_url_override)
        try:
            info = fetch_budget(api_key=api_key, openai_base_url=base_url)
        except httpx.HTTPError as exc:
            if base_url_override is None and gateway_root(base_url) != gateway_root(FALLBACK_BASE_URL):
                log.warning("budget check failed on %s (%s); trying fallback", base_url, exc)
                info = fetch_budget(api_key=api_key, openai_base_url=FALLBACK_BASE_URL)
            else:
                raise
    except Exception as exc:  # noqa: BLE001
        log.warning("budget check skipped: %s", exc)
        return None
    log_budget(info)
    if fail_if_empty and info.remaining <= 0:
        raise SystemExit("LLM budget exhausted — wait for reset at 03:00 MSK")
    return info


def main() -> int:
    setup_logging(level=logging.INFO, force=True)
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description="Show remaining AlfaHack LLM budget")
    parser.add_argument("--base-url", default=None, help=f"override (default from .env / {DEFAULT_BASE_URL})")
    parser.add_argument("--fail-if-empty", action="store_true", help="exit 1 when remaining budget is 0")
    args = parser.parse_args()
    info = check_and_log(base_url_override=args.base_url, fail_if_empty=args.fail_if_empty)
    return 0 if info is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
