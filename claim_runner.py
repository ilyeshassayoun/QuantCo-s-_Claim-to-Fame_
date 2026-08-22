"""QuantCo Claim-to-Fame automated round runner.

Safe defaults: analysis is local/API-backed, but a submission is only sent when
--submit is explicitly supplied.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import logging
import os
import re
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import pymupdf
import pyzipper
import requests
from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parent
CASES = ROOT / "cases"
ARTIFACTS = ROOT / "artifacts"
LOGS = ROOT / "logs"
BASE_URL = "https://c2f.public.quantco.cloud"


class LineDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=1)
    coverage: Literal["covered", "excluded", "uncertain"]
    related: bool
    estimated_fair_gross: float = Field(ge=0)
    conservative_fair_gross: float = Field(ge=0)
    confidence: float = Field(ge=0, le=1)
    charge_price: float = Field(ge=0)
    acceptance_limit: float = Field(ge=0)

    @model_validator(mode="after")
    def enforce_safe_values(self) -> "LineDecision":
        if self.coverage == "excluded" or not self.related:
            self.charge_price = 0.0
            self.acceptance_limit = 0.0
        self.charge_price = round(min(self.charge_price, self.conservative_fair_gross), 2)
        self.acceptance_limit = round(self.acceptance_limit, 2)
        return self


class CaseAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lines: list[LineDecision]


def setup_logging() -> None:
    LOGS.mkdir(exist_ok=True)
    handlers = [logging.StreamHandler(sys.stdout), logging.FileHandler(LOGS / "runner.log", encoding="utf-8")]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=handlers)


def credentials(require_openai: bool = False) -> tuple[str, str | None]:
    load_dotenv(ROOT / ".env")
    team_key = os.getenv("TEAM_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not team_key:
        raise RuntimeError("TEAM_API_KEY is missing from .env")
    if require_openai and not openai_key:
        raise RuntimeError("OPENAI_API_KEY is missing from .env")
    return team_key, openai_key or None


def api_session() -> requests.Session:
    team_key, _ = credentials()
    session = requests.Session()
    session.headers.update({"X-API-Key": team_key, "User-Agent": "claim-to-fame-runner/0.1"})
    return session


def checked(response: requests.Response, action: str):
    if not response.ok:
        raise RuntimeError(f"{action} failed: HTTP {response.status_code}: {response.text[:500]}")
    return response.json()


def list_games() -> list[dict]:
    with api_session() as session:
        return checked(session.get(f"{BASE_URL}/api/games/list", timeout=8), "list games")


def get_key(game_id: int) -> str:
    with api_session() as session:
        data = checked(session.get(f"{BASE_URL}/api/games/{game_id}/key", timeout=8), "get key")
    return data["decryption_key"]


def safe_members(names: list[str]) -> None:
    for name in names:
        normalized = name.replace("\\", "/")
        if normalized.startswith("/") or ".." in Path(normalized).parts:
            raise RuntimeError(f"Unsafe archive member: {name}")


def extract_bundle(bundle: Path) -> None:
    CASES.mkdir(exist_ok=True)
    with zipfile.ZipFile(bundle) as archive:
        safe_members(archive.namelist())
        archive.extractall(ROOT)
    count = len(list(CASES.glob("case_*.zip")))
    logging.info("Extracted bundle: %d encrypted case archives", count)
    if count < 101:
        raise RuntimeError(f"Expected 101 case archives, found {count}")


def extract_case(game_id: int, password: str) -> Path:
    archive_path = CASES / f"case_{game_id:02d}.zip"
    output = CASES / f"case_{game_id:02d}"
    if not archive_path.exists():
        raise FileNotFoundError(archive_path)
    output.mkdir(exist_ok=True)
    with pyzipper.AESZipFile(archive_path) as archive:
        safe_members(archive.namelist())
        archive.setpassword(password.encode())
        archive.extractall(output)
    logging.info("Decrypted game %d into %s", game_id, output)
    return output


def text_context(case_dir: Path) -> str:
    chunks: list[str] = []
    for path in sorted(case_dir.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        try:
            if suffix in {".txt", ".md", ".csv", ".json"}:
                chunks.append(f"\n--- {path.name} ---\n{path.read_text(encoding='utf-8', errors='replace')}")
            elif suffix == ".pdf":
                with pymupdf.open(path) as document:
                    pdf_text = "\n".join(page.get_text("text") for page in document)
                chunks.append(f"\n--- {path.name} extracted text ---\n{pdf_text}")
        except Exception as exc:
            logging.warning("Could not extract text from %s: %s", path, exc)
    return "".join(chunks)[:80_000]


def invoice_indices(case_dir: Path) -> list[int]:
    """Line numbers printed on the invoices.

    The model occasionally returns fewer decisions than the invoice has lines, and
    an omitted line defaults to a zero charge, forfeiting its income. Feeding the
    printed numbers back in keeps the set complete.
    """
    found: set[int] = set()
    for path in sorted(case_dir.rglob("*.pdf")):
        try:
            with pymupdf.open(path) as document:
                text = "\n".join(page.get_text("text") for page in document)
        except Exception as exc:
            logging.warning("Could not read line numbers from %s: %s", path, exc)
            continue
        found.update(int(match) for match in re.findall(r"^(\d{1,3})$", text, re.MULTILINE))
    return sorted(found)


def image_data_url(image: Image.Image) -> str:
    image = image.convert("RGB")
    image.thumbnail((1200, 1200))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=70, optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode()
    return f"data:image/jpeg;base64,{encoded}"


def visual_context(case_dir: Path, maximum: int = 4) -> list[str]:
    images: list[str] = []
    for path in sorted(case_dir.rglob("*")):
        if len(images) >= maximum or not path.is_file():
            break
        try:
            if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                with Image.open(path) as image:
                    images.append(image_data_url(image))
            elif path.suffix.lower() == ".pdf":
                with pymupdf.open(path) as document:
                    for page in document:
                        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5), alpha=False)
                        with Image.open(io.BytesIO(pixmap.tobytes("png"))) as image:
                            images.append(image_data_url(image))
                        if len(images) >= maximum:
                            break
        except Exception as exc:
            logging.warning("Could not render %s: %s", path, exc)
    return images


INSTRUCTIONS = """You are an elite German/European property and motor insurance claims expert and repair-cost estimator.
Analyze the policy, reported damage, invoice without prices, and evidence. Return exactly one decision per invoice line, preserving its printed line index/order.
The hidden threshold t is the maximum reasonable GROSS TOTAL for the COMPLETE LINE (quantity times unit price including VAT), and is zero for excluded or unrelated work.
Use realistic 2026 regional market pricing. Check coverage, causality, necessity, quantities, labor, materials, VAT, duplicates, upgrades, pre-existing damage, depreciation, and repair-vs-replace. Price an equivalent ordinary replacement, never a premium upgrade or an unsupported round-number retail guess. Use exact product/model evidence when present.
For covered/related lines: estimated_fair_gross is your best t estimate; conservative_fair_gross is a defensible lower estimate; charge_price should usually be 75-88% of the conservative estimate. Set acceptance_limit cautiously, normally 90-100% of the best supported fair estimate and never add a generic safety premium. A slightly low fair charge still earns money, while an inflated charge usually earns zero; an excessively high acceptance limit admits opponents' fraud.
Calibration from completed rounds: high-value consumer-electronics replacement estimates were materially too high, while supported labor and modest repair/accessory items were closer. For electronics, use like-for-like mainstream street price and account for age/condition rather than new premium MSRP.
For excluded or unrelated lines, both prices must be zero. Do not invent invoice lines. Be concise because this is a timed competition."""

# Both prices are derived from the estimates rather than taken from the model.
# Fractions come from replaying finished games against the real field (backtest.py).
# Fractions come from replaying finished games against the real field (backtest.py).
# The limit approximates t, and the estimate is our estimate of t. Successive rounds
# have all pushed it upward: 0.40 came from exclusion-heavy games and cost 6.5k in
# game 12, then 0.80 still lost game 13, where the best pair wanted 1.5. Both losses
# came the same way - a limit under t wrongly rejects the field's fair charges and
# pays the 0.5a penalty on each. Over games 1-14, 1.00 beats 0.80 on total and on
# the count of losing rounds. The charge stays at 0.80: measured take is flat across
# 0.6-0.9 (ratio.py), so there is nothing to gain by moving it.
CHARGE_FRACTION = 0.90
LIMIT_FRACTION = 1.00


def price_lines(analysis: "CaseAnalysis") -> None:
    for line in analysis.lines:
        if line.coverage == "excluded" or not line.related:
            line.charge_price = 0.0
            line.acceptance_limit = 0.0
            continue
        best = max(line.estimated_fair_gross, line.conservative_fair_gross)
        line.charge_price = round(CHARGE_FRACTION * best, 2)
        line.acceptance_limit = round(LIMIT_FRACTION * best, 2)


def analyze_case(game_id: int, case_dir: Path) -> CaseAnalysis:
    _, openai_key = credentials(require_openai=True)
    printed = invoice_indices(case_dir)
    prompt_text = text_context(case_dir)
    if printed:
        prompt_text += (
            f"\n\nThe invoices print these line numbers: {printed}. "
            "Return exactly one decision per printed line, using those numbers as the index, "
            "and no others. Do not skip a line, even one you judge worthless - price it zero instead."
        )
    content: list[dict] = [{"type": "input_text", "text": prompt_text}]
    # A long invoice spends its budget on lines rather than pictures: on the 39-line
    # case the images pushed the call from 32s to 57s, past the 60s window.
    images = [] if len(printed) > 25 else visual_context(case_dir)
    if not images and printed:
        logging.info("Skipping images: %d invoice lines", len(printed))
    content.extend({"type": "input_image", "image_url": url, "detail": "low"} for url in images)
    # One sufficiently long attempt is safer than two short attempts inside the
    # game's fixed 60-second submission window.
    # Overhead before the call is roughly 4-7s (poll, key, decrypt, extract) and the
    # submit after it under a second, so 50s still lands inside the 60s window. A
    # timeout means no submission at all, which is far worse than a late one.
    client = OpenAI(api_key=openai_key, timeout=50.0, max_retries=0)
    model = os.getenv("OPENAI_MODEL", "gpt-5-mini")
    response = client.responses.create(
        model=model,
        instructions=INSTRUCTIONS,
        input=[{"role": "user", "content": content}],
        text={"format": {"type": "json_schema", "name": "case_analysis", "strict": True, "schema": CaseAnalysis.model_json_schema()}},
        reasoning={"effort": os.getenv("OPENAI_EFFORT", "low")},
        max_output_tokens=5000,
        store=False,
    )
    analysis = CaseAnalysis.model_validate_json(response.output_text)
    price_lines(analysis)
    indices = [line.index for line in analysis.lines]
    if len(indices) != len(set(indices)):
        raise RuntimeError("Model returned duplicate line indices")
    dropped = [i for i in printed if i not in indices]
    if dropped:
        logging.warning("Model omitted invoice lines %s; they default to a zero charge", dropped)
    ARTIFACTS.mkdir(exist_ok=True)
    (ARTIFACTS / f"game_{game_id:02d}_analysis.json").write_text(analysis.model_dump_json(indent=2), encoding="utf-8")
    return analysis


def payload_for(analysis: CaseAnalysis) -> list[dict]:
    return [
        {"index": line.index, "charge_price": line.charge_price, "acceptance_limit": line.acceptance_limit}
        for line in sorted(analysis.lines, key=lambda item: item.index)
    ]


def submit(game_id: int, payload: list[dict]) -> list[dict]:
    with api_session() as session:
        result = checked(session.put(f"{BASE_URL}/api/games/{game_id}/submissions", json=payload, timeout=8), "submit")
    if len(result) != len(payload):
        raise RuntimeError(f"Submission confirmation count mismatch: sent {len(payload)}, received {len(result)}")
    return result


def run_game(game_id: int, do_submit: bool) -> None:
    started = time.monotonic()
    case_dir = extract_case(game_id, get_key(game_id))
    analysis = analyze_case(game_id, case_dir)
    payload = payload_for(analysis)
    print(json.dumps(payload, indent=2))
    if do_submit:
        result = submit(game_id, payload)
        logging.info("SUBMITTED game %d: %d lines in %.1fs", game_id, len(result), time.monotonic() - started)
    else:
        logging.warning("DRY RUN: game %d was not submitted (add --submit)", game_id)


def parse_start(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def watch(do_submit: bool, poll_seconds: float) -> None:
    processed: set[int] = set()
    last_future_id: int | None = None
    logging.info("Watching schedule; submission=%s", do_submit)
    games: list[dict] | None = None
    while True:
        now = datetime.now(timezone.utc)
        if games is None:
            try:
                games = sorted(list_games(), key=lambda game: parse_start(game["start_time"]))
                logging.info("Cached schedule for %d games", len(games))
            except Exception as exc:
                logging.warning("Schedule fetch failed (%s); retrying in %.1fs", exc, poll_seconds)
                time.sleep(poll_seconds)
                continue
        # The API accepts submissions for exactly one minute. Never burn model
        # time retrying historical games after a watcher restart.
        eligible = [
            g for g in games
            if g["id"] != 0
            and 0 <= (now - parse_start(g["start_time"])).total_seconds() < 55
            and g["id"] not in processed
        ]
        for game in eligible:
            game_id = int(game["id"])
            processed.add(game_id)
            try:
                run_game(game_id, do_submit)
            except Exception:
                logging.exception("Game %s failed; will retry", game["id"])
                if (datetime.now(timezone.utc) - parse_start(game["start_time"])).total_seconds() < 40:
                    processed.discard(game_id)
        future = next((g for g in games if parse_start(g["start_time"]) > now), None)
        if future and int(future["id"]) != last_future_id:
            logging.info("Next game %s at %s", future["id"], future["start_time"])
            last_future_id = int(future["id"])
        time.sleep(poll_seconds)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    bundle = sub.add_parser("setup-cases")
    bundle.add_argument("path", type=Path)
    sub.add_parser("schedule")
    run = sub.add_parser("run")
    run.add_argument("game_id", type=int)
    run.add_argument("--submit", action="store_true")
    watcher = sub.add_parser("watch")
    watcher.add_argument("--submit", action="store_true")
    watcher.add_argument("--poll-seconds", type=float, default=2.0)
    args = parser.parse_args()
    setup_logging()
    if args.command == "setup-cases":
        extract_bundle(args.path.resolve())
    elif args.command == "schedule":
        for game in list_games():
            print(f"{game['id']:>3}  {game['start_time']}")
    elif args.command == "run":
        run_game(args.game_id, args.submit)
    elif args.command == "watch":
        watch(args.submit, args.poll_seconds)


if __name__ == "__main__":
    main()
