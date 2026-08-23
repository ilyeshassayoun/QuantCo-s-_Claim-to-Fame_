"""QuantCo Claim-to-Fame automated round runner.

Safe defaults: analysis is local/API-backed, but a submission is only sent when
--submit is explicitly supplied.
"""

from __future__ import annotations

import argparse
import atexit
import base64
import hashlib
import io
import json
import logging
import math
import os
import re
import sys
import time
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Thread
from typing import Literal

import pymupdf
import pyzipper
import requests
import categories
import historical_retrieval
import invoice_lines
import live_pricing
from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
_cases_setting = os.getenv("CASES_DIR", "").strip()
CASES = Path(_cases_setting).expanduser() if _cases_setting else ROOT / "cases"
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
    quantity_semantics: Literal["measured", "repeated_count", "bundle", "flat_rate", "unknown"] = "unknown"
    scope_components: list[str] = Field(default_factory=list, max_length=8)
    betterment_applied: bool = False
    covered_baseline_gross: float = Field(default=0.0, ge=0)
    charge_price: float = Field(ge=0)
    acceptance_limit: float = Field(ge=0)

    @model_validator(mode="after")
    def enforce_safe_values(self) -> "LineDecision":
        # The conservative value is defined as a lower estimate.  Do not let a
        # reversed pair silently become an upward-only pricing error.
        self.conservative_fair_gross = min(
            self.conservative_fair_gross, self.estimated_fair_gross
        )
        self.scope_components = [
            component.strip() for component in self.scope_components if component.strip()
        ][:8]
        # When an upgraded item carries both the invoice's premium total and an
        # ordinary covered baseline, only the baseline may drive either decision.
        if self.betterment_applied and self.covered_baseline_gross > 0:
            self.estimated_fair_gross = min(
                self.estimated_fair_gross or self.covered_baseline_gross,
                self.covered_baseline_gross,
            )
            self.conservative_fair_gross = min(
                self.conservative_fair_gross or self.covered_baseline_gross,
                self.estimated_fair_gross,
            )
        # An upgraded replacement can still contain a covered like-for-like
        # baseline. The model expressed exactly that in game 20 as
        # excluded+related+EUR 1,300, but the old guard erased the baseline and
        # caused EUR 24.8k of wrongful-rejection cost. Preserve a positive,
        # related baseline as uncertain; only wholly unrelated or genuinely
        # zero-value exclusions collapse to 0/0.
        if self.related and self.coverage == "excluded" and max(
            self.estimated_fair_gross, self.conservative_fair_gross
        ) > 0:
            self.coverage = "uncertain"
        if self.coverage == "excluded" or not self.related:
            self.charge_price = 0.0
            self.acceptance_limit = 0.0
        self.charge_price = round(min(self.charge_price, self.conservative_fair_gross), 2)
        self.acceptance_limit = round(self.acceptance_limit, 2)
        return self


class CaseAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lines: list[LineDecision]


class IncompleteModelResponseError(RuntimeError):
    """A structured model response ended before its JSON object was complete."""

    def __init__(
        self,
        *,
        status: str | None,
        reason: str | None,
        output_chars: int,
        max_output_tokens: int,
    ) -> None:
        self.status = status
        self.reason = reason
        self.output_chars = output_chars
        self.max_output_tokens = max_output_tokens
        super().__init__(
            "Incomplete model response "
            f"(status={status or 'unavailable'}, "
            f"reason={reason or 'unavailable'}, "
            f"output_chars={output_chars}, "
            f"max_output_tokens={max_output_tokens})"
        )


class CoverageReviewDecision(LineDecision):
    """Review-only decision with an auditable consistency explanation.

    Keeping this field out of :class:`LineDecision` avoids changing the primary
    analysis response contract.  It is required only on the existing coverage
    second pass.
    """

    exclusion_consistency_explanation: str

    @model_validator(mode="after")
    def require_consistency_explanation(self) -> "CoverageReviewDecision":
        explanation = self.exclusion_consistency_explanation.strip()
        if not explanation:
            raise ValueError("Coverage review must explain exclusion consistency")
        self.exclusion_consistency_explanation = explanation[:1200]
        return self


class CoverageReviewAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lines: list[CoverageReviewDecision]


def _strict_model_schema(model: type[BaseModel]) -> dict:
    """Project a Pydantic model into the subset OpenAI strict mode accepts."""
    schema = model.model_json_schema()

    def normalize(node):
        if isinstance(node, dict):
            node.pop("default", None)
            properties = node.get("properties")
            if isinstance(properties, dict):
                node["required"] = list(properties)
            for value in node.values():
                normalize(value)
        elif isinstance(node, list):
            for value in node:
                normalize(value)

    normalize(schema)
    return schema


def strict_case_schema() -> dict:
    """OpenAI strict schema while keeping defaults compatible with old artifacts.

    The live response must return the new structural fields, but historical JSON
    predates them. Pydantic defaults let us replay those artifacts; this schema
    projection makes every live property required and removes unsupported JSON
    Schema defaults.
    """
    return _strict_model_schema(CaseAnalysis)


def strict_coverage_review_schema() -> dict:
    """Strict schema for the existing second-pass coverage review only."""
    return _strict_model_schema(CoverageReviewAnalysis)


COVERAGE_REVIEW_INSTRUCTIONS = """You are the skeptical coverage auditor for a timed insurance-pricing game.
The first analysis has already been submitted. Review ONLY the listed high-risk invoice lines that it priced at zero. They were selected by deterministic exclusion-consistency checks, independent historical evidence, measured quantity, or the preserved low-confidence-zero rule.

The most dangerous error is inventing a link between a narrative-mentioned exclusion and a generic invoice line. Do not assume unrelated or duplicate work must appear on the invoice. A generic labour, material, vehicle, attendance, or trade line remains part of the documented covered repair unless its own wording, trade, quantity, location, chronology, or other concrete evidence ties it to excluded work.

Keep zero only when the line itself is clearly unrelated, excluded, duplicated, administrative/catering, or unsupported. If a line plausibly belongs to the covered repair and there is no concrete contrary evidence, mark it covered or uncertain and related, then estimate a reasonable gross market total. Use the invoice quantity and unit honestly; distinguish repeated/measured units from bundle descriptors. The conservative estimate is a lower plausible value and must not exceed the central estimate.

For each requested line, explicitly compare the original exclusion with the supplied similar covered lines and surrounding invoice decisions. In exclusion_consistency_explanation, identify the concrete invoice, policy, location, duplication, causality, or scope evidence that makes the exclusion internally consistent, or explain why the surrounding lines contradict it. Model confidence by itself is not evidence.

Return exactly one decision for every requested index and no other indices. Set charge_price and acceptance_limit to zero; the runner derives them after review. Confidence describes confidence in this audit decision. Do not reconsider any unlisted line."""


HIGH_EXPOSURE_REVIEW_INSTRUCTIONS = """You are the independent valuation auditor for a timed insurance-pricing game.
Review ONLY the listed high-exposure invoice lines. Be materially skeptical: price the reasonable gross market cost of the stated covered scope, not the contractor's most expansive interpretation. Separate diagnosis, stabilisation, restoration, transport, labour and materials; do not duplicate components. For art, antiques, luxury goods, specialist restoration, electronics, or conservation work, require concrete scope evidence before accepting a four-figure estimate. If evidence is sparse, use the defensible ordinary market baseline and give a conservative lower estimate.

Do not change coverage just to reduce price. Return exactly one decision for every requested index and no others. Set charge_price and acceptance_limit to zero; the runner derives them after review. Confidence describes confidence in this independent valuation."""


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


def openai_api_key() -> str:
    """Load only the model credential for QuantCo-independent analysis paths."""
    load_dotenv(ROOT / ".env")
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("OPENAI_API_KEY is missing from .env")
    return key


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


def with_retries(action, *, attempts: int = 3, delay: float = 0.4, deadline=None,
                 description: str = "call", max_delay: float | None = None):
    """Retry a short idempotent network call a bounded number of times.

    Bounded on purpose. Inside a 60-second window an unbounded retry is
    indistinguishable from a hang, and a hang costs the whole round. ``deadline``
    is a callable returning the seconds still available; the loop stops rather
    than starting an attempt it cannot finish, and never sleeps past it either.
    ``max_delay`` caps linear backoff so a larger attempt budget buys more
    attempts rather than a longer wait.
    """
    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        if deadline is not None and deadline() <= 0:
            break
        try:
            return action()
        except Exception as exc:  # noqa: BLE001 - re-raised below
            last = exc
            logging.warning("%s attempt %d/%d failed: %s", description, attempt, attempts, exc)
            if attempt < attempts:
                pause = delay * attempt
                if max_delay is not None:
                    pause = min(pause, max_delay)
                if deadline is not None:
                    pause = min(pause, max(0.0, deadline()))
                if pause > 0:
                    time.sleep(pause)
    raise last if last else RuntimeError(f"{description} failed")


KEY_FETCH_ATTEMPTS = 8
KEY_FETCH_MAX_DELAY = 1.5
KEY_FETCH_TIMEOUT = 5.0


def get_key(game_id: int, deadline=None) -> str:
    """Fetch the decryption key, retrying a slow or briefly unreachable server.

    The key server is occasionally slow or unresolvable in the first seconds of a
    round; games 28 and 30 both lost time here. Short timeouts with a couple of
    retries recover faster than one long wait.

    Game 44 exhausted three attempts inside 1.5 seconds against a resolver
    outage and forfeited the whole round -- including the insurance payload,
    which cannot be built without the key -- while more than fifty seconds of
    window remained. The budget is therefore attempt-rich and delay-poor, and
    every attempt, its backoff and its socket timeout are clamped by the same
    round deadline, so a larger budget can never overrun the window.
    """
    def fetch():
        budget = KEY_FETCH_TIMEOUT
        if deadline is not None:
            budget = max(1.0, min(KEY_FETCH_TIMEOUT, deadline()))
        with api_session() as session:
            return checked(
                session.get(f"{BASE_URL}/api/games/{game_id}/key", timeout=budget),
                "get key",
            )

    data = with_retries(
        fetch, attempts=KEY_FETCH_ATTEMPTS, delay=0.4, max_delay=KEY_FETCH_MAX_DELAY,
        deadline=deadline, description="get key",
    )
    key = data.get("decryption_key")
    if not key:
        raise RuntimeError(f"Key response for game {game_id} carried no decryption_key: {data!r}")
    return key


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
                for page in document:
                    # The generated invoices place POS values in the far-left
                    # column below the table header. Quantities occupy a distinct
                    # x-position, so coordinates avoid treating "25 m²" as line
                    # 25 (which happened in game 17 with the old regex).
                    for x0, y0, _x1, _y1, word, *_rest in page.get_text("words"):
                        if 40 <= x0 <= 70 and 250 <= y0 <= 760 and re.fullmatch(r"\d{1,3}", word):
                            found.add(int(word))
        except Exception as exc:
            logging.warning("Could not read line numbers from %s: %s", path, exc)
    return sorted(found)


def invoice_indices_from_text(case_dir: Path) -> list[int]:
    """Last-resort recovery of the printed line numbers from the PDF text stream.

    The coordinate reader is the right tool: it knows the POS column and will not
    mistake a quantity such as "25 m2" for line 25. But when a PDF lays its table
    out differently the reader returns nothing, and with no line set there is no
    insurance payload at all -- a later model failure then costs the whole round.

    This accepts a recovered set only when it looks like a real POS column: a run
    starting at 1 with no gaps. Anything else is rejected rather than guessed at,
    because an invented index is refused by ``validate_payload`` and would take
    the submission down with it.
    """
    candidates: set[int] = set()
    for path in sorted(case_dir.rglob("*.pdf")):
        try:
            with pymupdf.open(path) as document:
                text = "\n".join(page.get_text("text") for page in document)
        except Exception as exc:
            logging.warning("Could not read text from %s: %s", path, exc)
            continue
        for match in re.finditer(r"^\s*(\d{1,3})\s*$", text, re.MULTILINE):
            candidates.add(int(match.group(1)))
    if not candidates:
        return []
    ordered = sorted(candidates)
    contiguous = [n for n in ordered if n <= len(ordered)]
    if contiguous != list(range(1, len(contiguous) + 1)) or len(contiguous) < 1:
        logging.warning("Text-recovered line numbers %s are not a clean POS run; ignoring", ordered)
        return []
    return contiguous


def image_data_url(image: Image.Image) -> str:
    image = image.convert("RGB")
    image.thumbnail((1200, 1200))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=70, optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode()
    return f"data:image/jpeg;base64,{encoded}"


def visual_context(case_dir: Path, maximum: int = 4) -> list[str]:
    """Return useful evidence images, prioritising photos over invoice renders.

    Invoice text is already present in ``text_context``. Previously a multi-page
    invoice could consume all four image slots before the damage photos were
    reached, adding latency while hiding the most useful visual evidence.
    """
    images: list[str] = []
    paths = [path for path in sorted(case_dir.rglob("*")) if path.is_file()]
    raster_paths = [path for path in paths if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}]
    for path in raster_paths:
        if len(images) >= maximum:
            return images
        try:
            with Image.open(path) as image:
                images.append(image_data_url(image))
        except Exception as exc:
            logging.warning("Could not render %s: %s", path, exc)

    # Render invoice pages only when the case has no separate visual evidence.
    # One page is enough to recover layout cues without spending the image budget
    # on content already supplied as extracted text.
    if images:
        return images
    for path in (path for path in paths if path.suffix.lower() == ".pdf"):
        try:
            with pymupdf.open(path) as document:
                if document.page_count:
                    pixmap = document[0].get_pixmap(matrix=pymupdf.Matrix(1.25, 1.25), alpha=False)
                    with Image.open(io.BytesIO(pixmap.tobytes("png"))) as image:
                        images.append(image_data_url(image))
                    return images
        except Exception as exc:
            logging.warning("Could not render %s: %s", path, exc)
    return images


_CLIENT_CACHE: dict[float, OpenAI] = {}


def model_client(timeout: float) -> OpenAI:
    """One client per timeout, reused across rounds.

    Building a fresh client each call also builds a fresh connection pool, so
    every round paid for a DNS lookup and a TLS handshake. Game 36 lost its model
    payload to five consecutive ``nodename nor servname provided`` errors -- the
    resolver, not the API. A reused pool keeps a warm connection and stops asking
    the resolver the same question every round.

    SDK retries stay at zero: they have no view of the 60-second submission
    window. Retrying is the caller's job, because the caller knows the deadline.
    """
    openai_key = openai_api_key()
    client = _CLIENT_CACHE.get(timeout)
    if client is None:
        client = OpenAI(api_key=openai_key, timeout=timeout, max_retries=0)
        _CLIENT_CACHE[timeout] = client
    return client


# Warm the model connection while the next round is this far away, in seconds.
# Far enough out that a failure has time to be retried on the next poll, close
# enough that the pooled connection is unlikely to have idled out.
WARMUP_WINDOW = (25.0, 60.0)
WARMUP_TIMEOUT = 10.0


def warm_model_connection() -> bool:
    """Resolve DNS and open a connection before the submission window starts.

    Games 36 and 37 both lost their model payload to transient resolver failures
    (`api.openai.com` intermittently returns SERVFAIL here while other domains
    resolve). Retrying inside the round barely helps -- the blip outlasted a full
    round -- but the schedule is known minutes ahead, so the lookup and the TLS
    handshake can be done before the clock starts, with room to try again.

    Best effort by design: a failure here is logged and changes nothing, because
    the round still has its own retries and its retrieval fallback.
    """
    try:
        started = time.monotonic()
        model_client(WARMUP_TIMEOUT).models.list()
        logging.info("Warmed the model connection in %.2fs", time.monotonic() - started)
        return True
    except Exception as exc:  # noqa: BLE001 - warm-up must never raise
        logging.warning("Model connection warm-up failed (%s); the round will retry", exc)
        return False


def warm_api_connection() -> bool:
    """Resolve and connect to the QuantCo host before the window opens.

    Game 44 lost its whole round -- insurance included -- to a ``getaddrinfo``
    failure on ``c2f.public.quantco.cloud`` in the first seconds of the window.
    The schedule is known minutes ahead, so the lookup can be done early and
    left in the resolver cache. This is a read-only GET against the same
    schedule endpoint the watcher already polls; it never submits anything.

    Best effort by design: a failure changes nothing and must never raise.
    """
    try:
        started = time.monotonic()
        with api_session() as session:
            session.get(f"{BASE_URL}/api/games/list", timeout=WARMUP_TIMEOUT)
        logging.info("Warmed the QuantCo connection in %.2fs", time.monotonic() - started)
        return True
    except Exception as exc:  # noqa: BLE001 - warm-up must never raise
        logging.warning("QuantCo connection warm-up failed (%s); the round will retry", exc)
        return False


def retry_fast_failures(action, *, attempts: int = 4, delay: float = 0.5,
                        description: str = "model call"):
    """Retry only the failures that cost no time, and give up on the rest at once.

    A resolver blip fails in milliseconds; three attempts cost under a second and
    recover the round. A timeout has already spent the budget and must not be
    retried, so it propagates immediately.
    """
    last: BaseException | None = None
    for attempt in range(1, attempts + 1):
        try:
            return action()
        except Exception as exc:  # noqa: BLE001 - re-raised below
            last = exc
            if not is_fast_failure(exc):
                raise
            logging.warning("%s: fast failure on attempt %d/%d (%s)",
                            description, attempt, attempts, exc)
            if attempt < attempts:
                time.sleep(delay * attempt)
    raise last


def is_fast_failure(exc: BaseException) -> bool:
    """Did the call fail before it could have spent any real time?

    A DNS or connection error costs milliseconds, so retrying it in place is
    nearly free and far cheaper than unwinding the whole round, re-decrypting the
    archive and re-sending the insurance payload -- which is what game 36 did
    five times. A timeout is the opposite: it has already spent the budget, and
    retrying would spend it twice.
    """
    text = f"{type(exc).__name__}: {exc}".lower()
    if "timeout" in text or "timed out" in text:
        return False
    return any(
        marker in text
        for marker in ("connect", "nodename", "servname", "resolve", "dns",
                       "temporary failure", "broken pipe", "reset by peer")
    )


INSTRUCTIONS = """You are an elite German/European property and motor insurance claims expert and repair-cost estimator.
Analyze the policy, reported damage, invoice without prices, and evidence. Return exactly one decision per invoice line, preserving its printed line index/order.
The hidden threshold t is the maximum reasonable GROSS TOTAL for the COMPLETE PRICED SCOPE OF THE LINE including VAT, and is zero for excluded or unrelated work.
Use realistic 2026 regional market pricing. Check coverage, causality, necessity, quantities, labor, materials, VAT, duplicates, upgrades, pre-existing damage, depreciation, and repair-vs-replace. Before pricing a quantity-bearing line, classify its quantity semantics. Multiply quantity by a realistic gross unit rate for genuinely repeated homogeneous units or measurements such as hours, m2, metres, devices, or explicitly repeated tasks. An invoice may instead use an arbitrary "pcs" count on a single bundled service, recovery event, combined repair, delivery, or flat-rate scope; in that situation estimate the described bundle once and do NOT mechanically multiply the count. Resolve ambiguity from the singular/plural wording, narrative, physical evidence, neighbouring lines, and whether multiplication would double-count components. Never replace a clearly large measured quantity with a generic flat-rate guess. Price an equivalent ordinary replacement, never a premium upgrade or an unsupported round-number retail guess. Use exact product/model evidence when present.
For every line, set quantity_semantics and list the distinct priced services in scope_components. Decompose combined diagnosis/access/repair/reinstatement wording into components for reasoning, but return one total for the printed invoice line and never bill the components twice. If betterment exists, set betterment_applied=true, put the ordinary like-for-like covered amount in covered_baseline_gross, and ensure both gross estimates exclude the upgrade increment. Otherwise set betterment_applied=false and covered_baseline_gross=0.
For covered/related lines, estimated_fair_gross is your best estimate of t and conservative_fair_gross is a defensible lower estimate. The program derives charge and acceptance limit independently from a calibrated threshold distribution, so set their schema fields to zero and spend your effort on accurate coverage and gross estimates.
Calibration from completed rounds:
- High-value consumer-electronics estimates were materially too high. Use like-for-like mainstream street price and account for age/condition rather than new premium MSRP. For an older portable computer with battery health below 80% or other end-of-life evidence, cap any repair at its depreciated pre-loss device value: use roughly EUR 5-15 for a simple diagnostic and EUR 120-170 for a combined ordinary screen/chassis repair unless exact model evidence supports more. Never let a commercially uneconomic repair estimate exceed the value of the aged device.
- Large explicitly measured water-restoration quantities were materially too low. Useful gross priors, to be adjusted for the actual case and wording, are: specialist damage assessment EUR 500-650 each; complex concealed-leak localization EUR 450-600 each; measurement/restoration technician EUR 90-105 per hour; linoleum plus skirting removal and container transport EUR 20-26 per m2; floor preparation EUR 7-9 per m2; dust protection including labor EUR 16-20 per m2; disinfection EUR 7-9 per m2; special drying boreholes EUR 85-100 each; large-area structural drying EUR 19-23 per m2; cavity drying EUR 500-600 flat. These are category priors, not automatic entitlements, and must not be extrapolated to an unstated area, duration, or project scope.
- When the leak source is already known and the line is an ordinary post-loss leak/moisture survey, use roughly EUR 245-350 gross per genuine occurrence rather than the specialist concealed-leak prior. For generic flat-rate multi-room escape-of-water scopes with no printed area or duration, useful completed-round anchors are EUR 1,300-1,700 for combined strip-out and drying, EUR 800-1,000 for parquet/skirting path reinstatement, EUR 1,100-1,500 for ceiling/wall restoration, and EUR 90-120 for final cleaning. Adjust for documented scope; do not invent measurements.
- Repeated small-cellar-leak calibration: for a failed pipe fitting with roughly one square metre of local damage and about two weeks of drying, completed-round gross anchors are skilled labour 8 hours EUR 630-760 total, ordinary work materials EUR 45-140, one vehicle visit EUR 80-100, indoor leak detection EUR 360-475, helper 5 hours EUR 200-240, service technician 5.5 hours EUR 380-475, tiler 14 hours EUR 985-1,100, and small tiling materials EUR 30-110. A 30 m2 room-drying line has supported roughly EUR 250-485 depending on whether it includes equipment. If the drying service is already an all-inclusive flat rate, a separate dryer-unit line may be duplicative and low; if service and two-week equipment rental are clearly separate scopes, price both rather than folding one into the other.
- For ordinary water-damaged interiors, useful gross priors are: multi-room condensation-dryer setup and rental EUR 600-750 flat; laminate removal EUR 24-28 per m2; ordinary laminate supply and installation including impact-sound insulation EUR 75-85 per m2; skirting replacement EUR 15-18 per linear metre; and wall preparation plus two-coat painting EUR 30-36 per m2. A simple moisture measurement is much cheaper than leak detection and should normally remain below EUR 100.
- Generic disposal, material-surcharge, and crew-catering lines are often low-value or excluded; do not transfer the scale of the main repair to those fees. However, an ordinary labour, attendance, or sundries line that is necessary to perform covered principal work normally inherits that covered purpose. Estimate its reasonable market total rather than suppressing it merely because its wording is generic. Keep it zero only when it is unsupported, duplicated, administrative/catering, excessive, or tied solely to excluded work.
When the narrative, invoice, policy, or photos conflict, resolve the conflict line by line and reduce confidence. Do not infer that a necessary measured item is unrelated merely because its quantity is large, and do not treat an invoice as proof of coverage.
CRITICAL EVIDENCE-ALLOCATION RULE: a narrative may mention that some unrelated or duplicate work occurred without printing that wording on any invoice line. Do not map that excluded work onto otherwise plausible generic skilled-labour, materials, or vehicle lines merely by guessing which contractor performed it. Generic lines attached to the documented covered repair remain covered unless their invoice wording, trade scope, quantity, evidence, or a clear duplicate ties them to the excluded task. Conversely, zero the line that actually identifies the unrelated location or duplicated disposal. Absence of an invoiced excluded line is possible.
DIRECT-LOSS AND SEQUENTIAL-REMEDY RULE: if the narrative says movable contents were directly damaged or destroyed by the insured event, treat them as related unless the policy supplies a specific exclusion. A diagnostic/inspection line followed by replacement is not automatically duplicated: the inspection may establish total loss and both can be reasonable. Ordinary on-site trade inspection or callout commonly totals EUR 100-150 gross; do not transfer the special EUR 5-15 bench-diagnostic prior for an aged portable computer to unrelated on-site trades or appliances.
CRITICAL PARTIAL-BETTERMENT RULE: when a covered damaged item is replaced by a larger, newer, premium, higher-output, or otherwise upgraded item on the same invoice line, do NOT exclude the whole line. Mark it covered or uncertain and estimate only the ordinary like-for-like pre-loss replacement baseline; exclude only the incremental upgrade excess. Whole-line exclusion is reserved for an item with no covered baseline at all, such as a purely decorative optional accessory or work unrelated to the damaged item.
For excluded or unrelated lines, both prices must be zero. Do not invent invoice lines. Be concise because this is a timed competition."""

# Both prices are derived from the estimates rather than taken from the model.
# Fractions come from replaying finished games against the real field (backtest.py).
# The limit approximates t, and the estimate is our estimate of t. Successive rounds
# have all pushed it upward: 0.40 came from exclusion-heavy games and cost 6.5k in
# game 12, then 0.80 still lost game 13, where the best pair wanted 1.5. Both losses
# came the same way - a limit under t wrongly rejects the field's fair charges and
# pays the 0.5a penalty on each. Over games 1-14, 1.00 beats 0.80 on total and on
# the count of losing rounds. Including game 17, 0.90/1.00 remains the best tested
# global pair; keep it frozen until a chronological holdout supports a change.
CHARGE_FRACTION = 0.90
LIMIT_FRACTION = 1.00

# A charge above the hidden threshold is simply rejected: the issuer receives
# nothing and pays no penalty (verified across 78,608 settled transactions, none
# of which is negative).  A zero charge is therefore strictly dominated by any
# positive one -- it forfeits income and buys no protection, because our reviewer
# cost depends only on our acceptance limit.
#
# Of the 70 lines we have priced at zero, 65 turned out to have a positive
# threshold; their median threshold is 12 and their 90th percentile is 81.  A
# small floor charge collects the guaranteed 16x payment on the ones that are
# genuinely fair and costs nothing on the rest.  Replaying every completed round,
# a floor of 50 adds 15,650 points and improves 15 rounds while worsening none;
# every floor between 10 and 250 improves the total, so the exact level is not a
# knife edge.  The acceptance limit on these lines stays at zero: their
# thresholds really are near zero, and raising the limit only buys other teams'
# fraud (a floor of 50 on the limit as well gives back 3,878 points).
MIN_CHARGE = 50.0


def price_lines(
    analysis: "CaseAnalysis",
    game_id: int | None = None,
    case_dir: Path | None = None,
) -> None:
    """Derive charge and limit independently from the threshold posterior.

    Tests and offline callers without a game retain the frozen baseline. The live
    path fits only on completed rounds before ``game_id`` and falls back cleanly
    if those local artifacts are unavailable.
    """
    context = None
    descriptions: dict[int, str] = {}
    if game_id is not None and case_dir is not None:
        try:
            context = live_pricing.build(game_id, str(Path(case_dir).parent))
            descriptions = {
                index: item.description for index, item in invoice_lines.parse(case_dir).items()
            }
            logging.info(
                "Pricing from %d censored observations over %d prior rounds",
                context.observations,
                context.rounds,
            )
        except Exception:
            logging.exception("Calibrated pricing unavailable; using frozen fractions")
    for line in analysis.lines:
        if line.coverage == "excluded" or not line.related:
            line.charge_price = MIN_CHARGE
            line.acceptance_limit = 0.0
            continue
        central = (
            line.covered_baseline_gross
            if line.betterment_applied and line.covered_baseline_gross > 0
            else line.estimated_fair_gross
        )
        if context is not None:
            decision = context.decide(
                central,
                descriptions.get(line.index, ""),
                conservative=line.conservative_fair_gross,
            )
            line.charge_price = decision.charge
            line.acceptance_limit = decision.limit
        else:
            line.charge_price = round(CHARGE_FRACTION * central, 2)
            line.acceptance_limit = round(LIMIT_FRACTION * central, 2)


def _analysis_response_metadata(response) -> tuple[str | None, str | None, str]:
    """Extract completion metadata without assuming a particular SDK model."""
    status = getattr(response, "status", None)
    if status is not None:
        status = str(status)
    incomplete = getattr(response, "incomplete_details", None)
    if isinstance(incomplete, dict):
        reason = incomplete.get("reason")
    else:
        reason = getattr(incomplete, "reason", None)
    if reason is not None:
        reason = str(reason)
    output_text = getattr(response, "output_text", "") or ""
    if not isinstance(output_text, str):
        output_text = str(output_text)
    return status, reason, output_text


def _log_analysis_response_failure(
    game_id: int,
    stage: str,
    *,
    status: str | None,
    reason: str | None,
    output_chars: int,
    max_output_tokens: int,
    failure: str,
) -> None:
    logging.error(
        "Game %d %s response %s: status=%s incomplete_reason=%s "
        "output_chars=%d max_output_tokens=%d",
        game_id,
        stage,
        failure,
        status or "unavailable",
        reason or "unavailable",
        output_chars,
        max_output_tokens,
    )


def analyze_case(
    game_id: int,
    case_dir: Path,
    *,
    use_images: bool = True,
    effort: str | None = None,
    timeout: float = 50.0,
    stage: str = "analysis",
    extra_context: str | None = None,
    max_output_tokens: int = 5000,
) -> CaseAnalysis:
    printed = invoice_indices(case_dir)
    prompt_text = text_context(case_dir)
    if os.getenv("ENABLE_HISTORICAL_RETRIEVAL", "true").lower() in {"1", "true", "yes"}:
        try:
            retrieved = historical_retrieval.historical_context(game_id, case_dir)
            if retrieved:
                prompt_text += "\n\n" + retrieved
                logging.info("Added %d characters of historical comparables", len(retrieved))
        except Exception:
            # Retrieval is an enhancement. It must never endanger a timed model
            # submission when a historical artifact is malformed or missing.
            logging.exception("Historical retrieval failed; continuing without comparables")
    if printed:
        prompt_text += (
            f"\n\nThe invoices print these line numbers: {printed}. "
            "Return exactly one decision per printed line, using those numbers as the index, "
            "and no others. Do not skip a line, even one you judge worthless - price it zero instead."
        )
    if extra_context:
        prompt_text += "\n\n" + extra_context
    content: list[dict] = [{"type": "input_text", "text": prompt_text}]
    # A long invoice spends its budget on lines rather than pictures: on the 39-line
    # case the images pushed the call from 32s to 57s, past the 60s window.
    images = [] if (not use_images or len(printed) > 25) else visual_context(case_dir)
    if not images and printed:
        logging.info("Skipping images: %d invoice lines", len(printed))
    content.extend({"type": "input_image", "image_url": url, "detail": "low"} for url in images)
    # One sufficiently long attempt is safer than two short attempts inside the
    # game's fixed 60-second submission window.
    # Overhead before the call is roughly 4-7s (poll, key, decrypt, extract) and the
    # submit after it under a second, so 50s still lands inside the 60s window. A
    # timeout means no submission at all, which is far worse than a late one.
    client = model_client(timeout)
    model = os.getenv("OPENAI_MODEL", "gpt-5-mini")
    def call_model():
        return client.responses.create(
            model=model,
            instructions=INSTRUCTIONS,
            input=[{"role": "user", "content": content}],
            text={"format": {"type": "json_schema", "name": "case_analysis", "strict": True, "schema": strict_case_schema()}},
            reasoning={"effort": effort or os.getenv("OPENAI_EFFORT", "low")},
            max_output_tokens=max_output_tokens,
            store=False,
        )

    response = retry_fast_failures(call_model, description=f"game {game_id} {stage}")
    status, incomplete_reason, output_text = _analysis_response_metadata(response)
    if status == "incomplete" or incomplete_reason is not None:
        _log_analysis_response_failure(
            game_id,
            stage,
            status=status,
            reason=incomplete_reason,
            output_chars=len(output_text),
            max_output_tokens=max_output_tokens,
            failure="incomplete",
        )
        raise IncompleteModelResponseError(
            status=status,
            reason=incomplete_reason,
            output_chars=len(output_text),
            max_output_tokens=max_output_tokens,
        )
    response_error = getattr(response, "error", None)
    if response_error is not None or status not in {None, "completed"}:
        _log_analysis_response_failure(
            game_id,
            stage,
            status=status,
            reason=incomplete_reason,
            output_chars=len(output_text),
            max_output_tokens=max_output_tokens,
            failure="not completed",
        )
        error_code = getattr(response_error, "code", None)
        error_message = getattr(response_error, "message", None)
        raise RuntimeError(
            f"Model response was not completed (status={status or 'unavailable'}, "
            f"error={error_code or 'unavailable'}: {error_message or 'unavailable'})"
        )
    try:
        analysis = CaseAnalysis.model_validate_json(output_text)
    except Exception:
        _log_analysis_response_failure(
            game_id,
            stage,
            status=status,
            reason=incomplete_reason,
            output_chars=len(output_text),
            max_output_tokens=max_output_tokens,
            failure="failed schema validation",
        )
        raise
    price_lines(analysis, game_id, case_dir)
    indices = [line.index for line in analysis.lines]
    if len(indices) != len(set(indices)):
        raise RuntimeError("Model returned duplicate line indices")
    dropped = [i for i in printed if i not in indices]
    if dropped:
        logging.warning("Model omitted invoice lines %s; they default to a zero charge", dropped)
    ARTIFACTS.mkdir(exist_ok=True)
    suffix = "" if stage == "analysis" else f"_{stage}"
    (ARTIFACTS / f"game_{game_id:02d}_analysis{suffix}.json").write_text(
        analysis.model_dump_json(indent=2), encoding="utf-8"
    )
    return analysis


LOW_CONFIDENCE_ZERO = 0.35
REVIEW_RESCUE_CONFIDENCE = 0.60
# Below the full-strength gate a rescue still lands, but only when the
# deterministic plan already found material retrieval support for the line, and
# only with its reviewer limit held at the review's own conservative value.
#
# Game 47 line 12 is the case this exists for. The auditor returned
# related=true, coverage=uncertain, central 765 and conservative 648 at
# confidence 0.50; the true threshold was at least 837.90. A flat 0.60 gate threw
# that away and the line settled at -9,534. Confidence is a poor separator here
# -- the same auditor was right on all seven candidates it has ever been asked
# about -- so the medium band is gated on evidence instead, and the exposure it
# can add is bounded by the conservative limit rather than the central estimate.
REVIEW_RESCUE_MIN_CONFIDENCE = 0.40
MAX_COVERAGE_REVIEW_LINES = 4


REVIEW_IMPLIED_THRESHOLD = 200.0
HIGH_VALUE_ZERO_RE = re.compile(
    r"\b(?:replace|replacement|repair|reinstate|restore|drying|dryer|dehumidif|"
    r"leak detection|locali[sz]ation|damage assessment|technician|skilled|tiler|"
    r"plumb|electric|roof|floor|parquet|laminate|furniture|appliance)\b",
    re.IGNORECASE,
)
HIGH_EXPOSURE_RE = re.compile(
    r"\b(?:painting|artwork|art\b|antique|conservation|restoration|restorer|"
    r"specialist|jewel|watch|designer|luxury|collection|piano|high-value)\b",
    re.IGNORECASE,
)
HIGH_EXPOSURE_MIN_ESTIMATE = 1_000.0
HIGH_EXPOSURE_REDUCTION = 0.85
HIGH_EXPOSURE_RESCUE_CONFIDENCE = 0.60


@dataclass(frozen=True)
class ExclusionReviewCandidate:
    """One zero decision selected for the existing second-pass model call.

    ``priority_score`` is deliberately unitless.  It ranks structural evidence
    (same-invoice consistency, quantity semantics, nearby scope and already
    available historical support); it is not a fabricated fair-value estimate.
    """

    line: LineDecision
    reasons: tuple[str, ...]
    priority_score: float
    similar_covered_indices: tuple[int, ...] = ()
    same_category_covered_indices: tuple[int, ...] = ()
    nearby_indices: tuple[int, ...] = ()
    historical_comparable_value: float = 0.0
    protected_reason: str | None = None


ORDINARY_REPAIR_SCOPE_RE = re.compile(
    r"\b(?:repair|replace|replacement|remove|removal|dispose|disposal|material|"
    r"labou?r|worker|technician|install|installation|reinstate|restore|drying|"
    r"clean(?:ing)?|demolish|strip(?:ping)?|supply|delivery|transport|insulation|"
    r"plumb|electric|floor|wall|ceiling|roof|pipe)\b",
    re.IGNORECASE,
)
EXPLICIT_DUPLICATE_RE = re.compile(
    r"\b(?:duplicate(?:d)?|double[- ]billed|already (?:billed|charged|included)|"
    r"included (?:in|under) (?:line|item|position|pos)\s*\d+)\b",
    re.IGNORECASE,
)
EXPLICIT_UNRELATED_RE = re.compile(
    r"\b(?:unrelated|pre[- ]existing|not caused by|outside (?:the )?(?:insured|"
    r"claim(?:ed)?|covered) (?:loss|damage|scope)|private work|customer[- ]requested|"
    r"optional|elective|not required)\b",
    re.IGNORECASE,
)
EXPLICIT_POLICY_EXCLUSION_RE = re.compile(
    r"\b(?:(?:expressly|explicitly) excluded|excluded by (?:the )?policy|not covered "
    r"by (?:the )?policy|policy exclusion|outside (?:the )?policy scope)\b",
    re.IGNORECASE,
)
EXPLICIT_SEPARATE_LOCATION_RE = re.compile(
    r"\b(?:further|additional|other)\b.*\b(?:stored|located)\b.*"
    r"\b(?:garden|shed|outbuilding|off[- ]site)\b",
    re.IGNORECASE,
)
CATERING_RE = re.compile(r"\b(?:catering|refreshments?|crew meals?)\b", re.IGNORECASE)
UNDAMAGED_RE = re.compile(r"\b(?:undamaged|unaffected|not damaged)\b", re.IGNORECASE)
EXPLICIT_CASE_EXCLUSION_RE = re.compile(
    r"\b(?:exclud(?:e|es|ed|ing)|exclusion|not covered|not insured|uninsured|"
    r"not indemnified|no cover exists|outside (?:the )?(?:policy|insured) scope)\b",
    re.IGNORECASE,
)
CASE_EVIDENCE_GENERIC_TOKENS = {
    "attendance", "callout", "charge", "cost", "damage", "damaged", "disposal",
    "hour", "install", "installation", "inspection", "labor", "material", "remove",
    "removal", "repair", "replace", "replacement", "return", "service", "skilled",
    "supply", "transport", "travel", "unskilled", "vehicle", "visit", "work", "worker",
}
CASE_EVIDENCE_SYNONYMS = {
    "connection": "fitting",
    "connector": "fitting",
    "connections": "fitting",
    "connectors": "fitting",
    "fittings": "fitting",
    "pipework": "pipe",
}


def _strong_exclusion_reason(description: str) -> str | None:
    """Return narrow, explicit evidence that deterministic similarity cannot override."""
    text = description or ""
    if CATERING_RE.search(text):
        return "explicit catering/crew-refreshment scope"
    if EXPLICIT_DUPLICATE_RE.search(text):
        return "invoice wording explicitly identifies duplicate/already-included work"
    if UNDAMAGED_RE.search(text):
        return "invoice wording identifies undamaged or unaffected scope"
    if EXPLICIT_POLICY_EXCLUSION_RE.search(text):
        return "invoice wording cites an explicit policy exclusion"
    if EXPLICIT_UNRELATED_RE.search(text):
        return "invoice wording explicitly identifies unrelated, optional, or pre-existing work"
    if EXPLICIT_SEPARATE_LOCATION_RE.search(text):
        return "invoice wording identifies separate additional scope at another location"
    return None


def _contextual_strong_exclusion_reason(
    index: int,
    parsed: dict[int, invoice_lines.InvoiceLine],
) -> str | None:
    """Concrete cross-line duplicate evidence that is unsafe to rescue."""
    current = parsed.get(index)
    if current is None:
        return None
    if re.search(r"\breturn[- ]visit\b", current.description, re.IGNORECASE) and re.search(
        r"\b(?:vehicle|travel|transport|call[- ]?out)\b",
        current.description,
        re.IGNORECASE,
    ):
        other_attendance = any(
            other_index != index
            and re.search(
                r"\b(?:vehicle|travel|transport|call[- ]?out)\b",
                other.description,
                re.IGNORECASE,
            )
            for other_index, other in parsed.items()
        )
        if other_attendance:
            return "return-visit attendance duplicates another printed transport/vehicle line"
    return None


def _case_exclusion_clauses(case_dir: Path) -> tuple[tuple[str, str], ...]:
    """Explicit exclusion sentences from policy/narrative files, never invoices."""
    clauses: list[tuple[str, str]] = []
    for path in sorted(Path(case_dir).rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        # Invoice wording is handled separately.  Including it here would turn
        # a model's inferred exclusion back into purported policy evidence.
        if re.search(r"invoice|rechnung|bill", path.name, re.IGNORECASE):
            continue
        try:
            if suffix in {".txt", ".md", ".csv", ".json"}:
                source = path.read_text(encoding="utf-8", errors="replace")
            elif suffix == ".pdf":
                with pymupdf.open(path) as document:
                    source = "\n".join(page.get_text("text") for page in document)
            else:
                continue
        except Exception:
            logging.exception("Could not inspect %s for explicit exclusion evidence", path)
            continue
        normalized = re.sub(r"\s+", " ", source).strip()
        if not normalized:
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", normalized):
            sentence = sentence.strip()
            if sentence and EXPLICIT_CASE_EXCLUSION_RE.search(sentence):
                clauses.append((path.name, sentence[:1600]))
    return tuple(clauses)


def _case_evidence_tokens(text: str) -> set[str]:
    tokens = historical_retrieval.tokens(text)
    normalized = {CASE_EVIDENCE_SYNONYMS.get(token, token) for token in tokens}
    return normalized - CASE_EVIDENCE_GENERIC_TOKENS


def _case_exclusion_reason(
    description: str,
    clauses: tuple[tuple[str, str], ...],
) -> str | None:
    """Match a line's concrete object/scope to an explicit policy exclusion."""
    candidate = _case_evidence_tokens(description)
    if not candidate:
        return None
    matches: list[tuple[int, float, str, str]] = []
    for source_name, clause in clauses:
        clause_tokens = _case_evidence_tokens(clause)
        overlap = candidate & clause_tokens
        containment = len(overlap) / len(candidate)
        # One shared noun is too ambiguous: "vehicle costs" must not match a
        # policy exclusion for damage *caused by a vehicle*. Require a concrete
        # multi-token object/scope match such as "failed pipe connector".
        enough = len(overlap) >= 2 and containment >= 0.50
        if enough:
            matches.append((len(overlap), containment, source_name, clause))
    if not matches:
        return None
    _overlap, _containment, source_name, clause = max(
        matches, key=lambda item: (item[0], item[1], -len(item[3]))
    )
    excerpt = re.sub(r"\s+", " ", clause).strip()
    if len(excerpt) > 180:
        excerpt = excerpt[:177].rstrip() + "..."
    return f'explicit exclusion in {source_name}: "{excerpt}"'


def _description_similarity(left_text: str, right_text: str) -> float:
    """Token overlap for same-invoice consistency; exact wording scores one."""
    left = historical_retrieval.tokens(left_text)
    right = historical_retrieval.tokens(right_text)
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    overlap = left & right
    if len(overlap) < 2:
        return 0.0
    return max(
        len(overlap) / len(left | right),
        len(overlap) / min(len(left), len(right)),
    )


def _substantial_quantity(line: invoice_lines.InvoiceLine) -> tuple[bool, str]:
    quantity = line.quantity or 0.0
    kind = categories.quantity_kind(line.unit)
    substantial = (
        (kind == "measured_time" and quantity >= 4)
        or (kind == "measured_area_length" and quantity >= 3)
        or (kind == "count" and quantity >= 2)
    )
    return substantial, kind


def _quantity_priority(line: invoice_lines.InvoiceLine) -> float:
    """A bounded, non-monetary magnitude signal for measured/repeated work."""
    substantial, kind = _substantial_quantity(line)
    if not substantial:
        return 0.0
    quantity = max(line.quantity or 0.0, 1.0)
    base = 14.0 if kind in {"measured_time", "measured_area_length"} else 10.0
    return base + min(12.0, 4.0 * math.log2(quantity))


def _nearby_indices(parsed: dict[int, invoice_lines.InvoiceLine], index: int) -> tuple[int, ...]:
    """Two printed rows either side, including non-contiguous invoice indices."""
    ordered = sorted(parsed)
    try:
        position = ordered.index(index)
    except ValueError:
        return ()
    return tuple(ordered[max(0, position - 2):position] + ordered[position + 1:position + 3])


def high_exposure_indices(case_dir: Path) -> list[int]:
    """Lines worth an independent valuation before the primary model returns.

    This deliberately targets specialist/high-value wording rather than routine
    water mitigation, where the primary strategy is already calibrated. Starting
    this narrow review in parallel leaves the 60-second submission budget intact.
    """
    try:
        return [
            index for index, line in invoice_lines.parse(case_dir).items()
            if HIGH_EXPOSURE_RE.search(line.description)
        ]
    except Exception:
        logging.exception("Could not parse high-exposure candidates")
        return []


def run_high_exposure_review(
    game_id: int,
    case_dir: Path,
    requested: list[int],
    result: dict,
) -> None:
    """Best-effort early valuation review; errors are retained for logging only."""
    try:
        if not requested:
            return
        prompt = text_context(case_dir)
        prompt += "\n\nHIGH-EXPOSURE LINES TO VALUE: " + json.dumps(requested)
        try:
            retrieved = historical_retrieval.historical_context(game_id, case_dir)
            if retrieved:
                prompt += "\n\n" + retrieved
        except Exception:
            logging.exception("High-exposure retrieval context unavailable")
        response = model_client(24.0).responses.create(
            model=os.getenv("OPENAI_MODEL", "gpt-5-mini"),
            instructions=INSTRUCTIONS + "\n\nSECOND-PASS ROLE:\n" + HIGH_EXPOSURE_REVIEW_INSTRUCTIONS,
            input=prompt,
            text={"format": {"type": "json_schema", "name": "high_exposure_review", "strict": True, "schema": strict_case_schema()}},
            reasoning={"effort": "low"},
            max_output_tokens=1800,
            store=False,
        )
        review = CaseAnalysis.model_validate_json(response.output_text)
        returned = [line.index for line in review.lines]
        if sorted(returned) != sorted(requested) or len(returned) != len(set(returned)):
            raise RuntimeError(f"High-exposure review index mismatch: requested {requested}, returned {returned}")
        result["review"] = review
    except Exception as exc:  # noqa: BLE001 - parallel critic must never block the round
        result["error"] = exc


def merge_high_exposure_review(
    preliminary: CaseAnalysis,
    review: CaseAnalysis,
    candidate_indices: set[int],
    game_id: int | None = None,
    case_dir: Path | None = None,
) -> tuple[CaseAnalysis, list[int]]:
    """Accept only a confident, materially lower independent valuation.

    The critic is a downside control, not a second general estimator: it can only
    reduce an expensive specialist line and cannot erase routine work or raise
    exposure. This directly guards the game-40 painting-restoration failure.
    """
    merged = preliminary.model_copy(deep=True)
    positions = {line.index: pos for pos, line in enumerate(merged.lines)}
    reduced: list[int] = []
    for line in review.lines:
        if line.index not in candidate_indices or line.index not in positions:
            continue
        original = merged.lines[positions[line.index]]
        if (
            original.estimated_fair_gross < HIGH_EXPOSURE_MIN_ESTIMATE
            or line.coverage not in {"covered", "uncertain"}
            or not line.related
            or line.confidence < HIGH_EXPOSURE_RESCUE_CONFIDENCE
            or line.estimated_fair_gross <= 0
            or line.conservative_fair_gross <= 0
            or line.estimated_fair_gross > original.estimated_fair_gross * HIGH_EXPOSURE_REDUCTION
        ):
            continue
        merged.lines[positions[line.index]] = line
        reduced.append(line.index)
    price_lines(merged, game_id, case_dir)
    return merged, sorted(reduced)


def _zero_review_prior(case_dir: Path, index: int) -> float:
    """Independent heuristic value for a zeroed line when retrieval is sparse."""
    try:
        line = invoice_lines.parse(case_dir).get(index)
    except Exception:
        return 0.0
    if line is None:
        return 0.0
    if invoice_lines.has_betterment(line.description):
        return REVIEW_IMPLIED_THRESHOLD
    if HIGH_VALUE_ZERO_RE.search(line.description):
        return REVIEW_IMPLIED_THRESHOLD
    kind = categories.quantity_kind(line.unit)
    if kind in {"measured_area_length", "measured_time"} and (line.quantity or 0) >= 4:
        return REVIEW_IMPLIED_THRESHOLD
    return 0.0


def exclusion_review_plan(
    analysis: CaseAnalysis,
    game_id: int | None = None,
    case_dir: Path | None = None,
    *,
    maximum: int = MAX_COVERAGE_REVIEW_LINES,
) -> list[ExclusionReviewCandidate]:
    """Select and rank zero decisions for one consistency-aware review call.

    The preserved low-confidence rule is one independent route into the plan.
    With invoice context, confidence is no veto: deterministic contradictions
    can select a 0.90-confidence exclusion.  Explicit exclusion wording blocks
    the new structural route (but not the legacy low-confidence route), and the
    returned list is capped before it reaches the model.
    """
    zeroed = [
        line for line in analysis.lines
        if (line.coverage == "excluded" or not line.related)
        and line.acceptance_limit == 0
    ]
    if not zeroed or maximum <= 0:
        return []

    # Offline/unit callers without a case retain the original behaviour exactly:
    # only low-confidence zero decisions are eligible.
    if game_id is None or case_dir is None:
        return [
            ExclusionReviewCandidate(
                line=line,
                reasons=(
                    f"legacy low-confidence-zero rule: {line.confidence:.2f} < "
                    f"{LOW_CONFIDENCE_ZERO:.2f}",
                ),
                priority_score=round(LOW_CONFIDENCE_ZERO - line.confidence, 6),
            )
            for line in sorted(zeroed, key=lambda item: (item.confidence, item.index))
            if line.confidence < LOW_CONFIDENCE_ZERO
        ][:maximum]

    try:
        parsed = invoice_lines.parse(case_dir)
    except Exception:
        logging.exception("Could not parse invoice lines for exclusion consistency review")
        parsed = {}
    exclusion_clauses = _case_exclusion_clauses(case_dir)

    # Keep the pre-existing retrieval disagreement as an eligibility/ranking
    # signal.  This is an already-available historical comparable, not a new
    # estimate fabricated for a zero line.
    try:
        historical_values = historical_retrieval.price_from_history(
            game_id, case_dir, floor=0.0
        )
    except Exception:
        logging.exception(
            "Retrieval unavailable for the exclusion consistency gate; using local structure"
        )
        historical_values = {}

    covered = {
        line.index: line for line in analysis.lines
        if line.coverage == "covered"
        and line.related
        and line.estimated_fair_gross > 0
        and line.index in parsed
    }
    process_generic = {
        "repair", "replace", "replacement", "remove", "removal", "disposal",
        "dispose", "material", "labor", "work", "service", "damaged", "damage",
    }
    candidates: list[ExclusionReviewCandidate] = []

    for line in zeroed:
        invoice = parsed.get(line.index)
        low_confidence = line.confidence < LOW_CONFIDENCE_ZERO
        if invoice is None:
            if low_confidence:
                candidates.append(ExclusionReviewCandidate(
                    line=line,
                    reasons=(
                        f"legacy low-confidence-zero rule: {line.confidence:.2f} < "
                        f"{LOW_CONFIDENCE_ZERO:.2f}",
                    ),
                    priority_score=round(LOW_CONFIDENCE_ZERO - line.confidence, 6),
                ))
            continue

        protected_reason = (
            _strong_exclusion_reason(invoice.description)
            or _contextual_strong_exclusion_reason(line.index, parsed)
            or _case_exclusion_reason(invoice.description, exclusion_clauses)
        )
        if protected_reason and not low_confidence:
            # Strong explicit evidence must not be overturned merely because a
            # broad category, unit, or historical line happens to look similar.
            continue

        candidate_category = categories.classify(invoice.description)
        nearby = _nearby_indices(parsed, line.index)
        similarities = [
            (index, _description_similarity(invoice.description, parsed[index].description))
            for index in covered
        ]
        similar = sorted(
            ((index, score) for index, score in similarities if score >= 0.68),
            key=lambda item: (-item[1], item[0]),
        )
        same_category = sorted(
            index for index in covered
            if candidate_category not in {"other", "fees_admin", "upgrade"}
            and categories.classify(parsed[index].description) == candidate_category
        )[:4]

        physical_neighbors: list[int] = []
        candidate_specific = (
            historical_retrieval.tokens(invoice.description) - process_generic
        )
        for index in nearby:
            if index not in covered:
                continue
            neighbor = parsed[index]
            neighbor_specific = (
                historical_retrieval.tokens(neighbor.description) - process_generic
            )
            if (
                _description_similarity(invoice.description, neighbor.description) >= 0.35
                or (
                    candidate_category not in {"other", "fees_admin", "upgrade"}
                    and categories.classify(neighbor.description) == candidate_category
                    and bool(candidate_specific & neighbor_specific)
                )
            ):
                physical_neighbors.append(index)

        reasons: list[str] = []
        priority = 0.0
        affirmative_signal = False
        if low_confidence:
            reasons.append(
                f"legacy low-confidence-zero rule: {line.confidence:.2f} < "
                f"{LOW_CONFIDENCE_ZERO:.2f}"
            )
            priority += 3.0 + (LOW_CONFIDENCE_ZERO - line.confidence)
            affirmative_signal = True
        if protected_reason:
            reasons.append(f"legacy review retained despite {protected_reason}")

        if similar:
            affirmative_signal = True
            indices = [index for index, _score in similar[:4]]
            strongest = similar[0][1]
            reasons.append(
                f"wording is highly similar to covered line(s) {indices} "
                f"(strongest similarity {strongest:.2f})"
            )
            priority += 45.0 * strongest
            if strongest == 1.0:
                priority += 10.0

            # A larger measured quantity than the covered peer is an exposure
            # signal without pretending the peer's price scales perfectly.
            candidate_kind = categories.quantity_kind(invoice.unit)
            measured = {"measured_time", "measured_area_length"}
            comparable_quantities = [
                parsed[index].quantity for index, _score in similar
                if categories.quantity_kind(parsed[index].unit) == candidate_kind
                and parsed[index].quantity
                and parsed[index].quantity > 0
            ]
            if (
                candidate_kind in measured
                and invoice.quantity
                and comparable_quantities
                and invoice.quantity > min(comparable_quantities)
            ):
                ratio = invoice.quantity / min(comparable_quantities)
                reasons.append(
                    f"measured quantity is {ratio:.1f}x a similar covered line"
                )
                priority += min(14.0, 4.0 * math.log2(ratio))

        if same_category:
            affirmative_signal = True
            reasons.append(
                f"same {candidate_category} category as covered line(s) "
                f"{same_category[:6]}"
            )
            priority += 10.0

        substantial, quantity_kind = _substantial_quantity(invoice)
        if substantial:
            affirmative_signal = True
            reasons.append(
                f"substantial {quantity_kind} quantity: "
                f"{invoice.quantity:g} {invoice.unit or 'units'}"
            )
            priority += _quantity_priority(invoice)

        if ORDINARY_REPAIR_SCOPE_RE.search(invoice.description):
            affirmative_signal = True
            reasons.append(
                "wording describes ordinary repair/removal/disposal/material/labour scope"
            )
            priority += 12.0

        if physical_neighbors:
            affirmative_signal = True
            reasons.append(
                f"nearby covered line(s) {physical_neighbors} describe the same repair process"
            )
            priority += 18.0

        if not protected_reason:
            reasons.append(
                "invoice wording contains no explicit exclusion cue; causality may have been inferred"
            )
            priority += 5.0
            if line.coverage != "excluded" and not line.related:
                reasons.append(
                    "line was marked covered but zeroed solely by the unrelated-causality decision"
                )
                priority += 12.0
                affirmative_signal = True

        if invoice_lines.has_betterment(invoice.description):
            affirmative_signal = True
            reasons.append(
                "upgrade wording may still contain a covered like-for-like baseline"
            )
            priority += 15.0
        elif HIGH_VALUE_ZERO_RE.search(invoice.description):
            affirmative_signal = True
            reasons.append("existing high-value zero-scope prior also requests review")
            priority += 15.0

        historical_value = historical_values.get(line.index, 0.0)
        if not isinstance(historical_value, (int, float)) or not math.isfinite(historical_value):
            historical_value = 0.0
        historical_value = max(0.0, float(historical_value))
        if historical_value >= REVIEW_IMPLIED_THRESHOLD:
            affirmative_signal = True
            reasons.append(
                "existing prior-game comparables indicate material economic exposure"
            )
            # The logarithm keeps a large comparable from drowning out a direct
            # same-invoice contradiction while retaining economic ordering.
            priority += 20.0 + 8.0 * math.log1p(
                historical_value / REVIEW_IMPLIED_THRESHOLD
            )
        elif historical_value > 0:
            priority += min(5.0, math.log1p(historical_value / 50.0))

        # A non-protected invoice with no explicit exclusion cue is itself a
        # deterministic inconsistency signal.  Strong protected lines enter only
        # through the preserved low-confidence path above.
        if affirmative_signal and (not protected_reason or low_confidence):
            candidates.append(ExclusionReviewCandidate(
                line=line,
                reasons=tuple(reasons),
                priority_score=round(priority, 6),
                similar_covered_indices=tuple(
                    index for index, _score in similar[:4]
                ),
                same_category_covered_indices=tuple(same_category),
                nearby_indices=nearby,
                historical_comparable_value=round(historical_value, 2),
                protected_reason=protected_reason,
            ))

    # Preserve the old historical-value ordering where that gate fired; for
    # newly detected inconsistencies use the unitless structural priority.
    candidates.sort(key=lambda item: (
        -(
            item.historical_comparable_value
            if item.historical_comparable_value >= REVIEW_IMPLIED_THRESHOLD
            else 0.0
        ),
        -item.priority_score,
        item.line.index,
    ))
    if len(candidates) > maximum:
        logging.info(
            "Exclusion consistency audit capped %d suspicious zeros at %d",
            len(candidates), maximum,
        )
    return candidates[:maximum]


def coverage_review_candidates(
    analysis: CaseAnalysis,
    game_id: int | None = None,
    case_dir: Path | None = None,
) -> list[LineDecision]:
    """Compatibility wrapper returning the selected original line decisions."""
    return [
        candidate.line
        for candidate in exclusion_review_plan(analysis, game_id, case_dir)
    ]


def _coverage_rescue_rejection_reason(
    original: LineDecision,
    reviewed: LineDecision,
    *,
    protected: bool = False,
    evidence: float = 0.0,
) -> str | None:
    """Why a reviewed zero cannot safely replace its original decision.

    ``evidence`` is the candidate's ``historical_comparable_value`` from the
    deterministic exclusion plan -- an already-computed retrieval figure, not a
    new estimate invented for a zero line. It only ever admits a rescue in the
    medium confidence band; it can never override any other guard.
    """
    if protected:
        return "strong explicit exclusion evidence is protected"
    if not (
        (original.coverage == "excluded" or not original.related)
        and original.acceptance_limit == 0
    ):
        return "original line was not an excluded/unrelated zero decision"
    if reviewed.coverage not in {"covered", "uncertain"}:
        return "review did not change coverage to covered or uncertain"
    if not reviewed.related:
        return "review still considers the line unrelated"
    if reviewed.confidence < REVIEW_RESCUE_MIN_CONFIDENCE:
        return (
            f"review confidence {reviewed.confidence:.2f} is below "
            f"{REVIEW_RESCUE_MIN_CONFIDENCE:.2f}"
        )
    if reviewed.confidence < REVIEW_RESCUE_CONFIDENCE and evidence < REVIEW_IMPLIED_THRESHOLD:
        return (
            f"review confidence {reviewed.confidence:.2f} is below "
            f"{REVIEW_RESCUE_CONFIDENCE:.2f} and the historical comparable "
            f"{evidence:.2f} is below {REVIEW_IMPLIED_THRESHOLD:.2f}"
        )
    if reviewed.estimated_fair_gross <= 0:
        return "review supplied no positive defensible fair-value estimate"
    if reviewed.conservative_fair_gross <= 0:
        return "review supplied no positive conservative fair-value estimate"
    return None


def merge_coverage_review(
    preliminary: CaseAnalysis,
    review: CaseAnalysis,
    candidate_indices: set[int],
    game_id: int | None = None,
    case_dir: Path | None = None,
    protected_indices: set[int] | None = None,
    evidence: dict[int, float] | None = None,
) -> tuple[CaseAnalysis, list[int]]:
    """Apply only defensible rescues; a review can never erase a live price.

    A rescue at or above ``REVIEW_RESCUE_CONFIDENCE`` is priced exactly as
    before. One in the medium band keeps the central estimate on the charge --
    over-charging has no downside for the issuer -- but has its acceptance limit
    clamped to the review's conservative value, because the limit is the only
    half of a wrong rescue that can actually cost anything.
    """
    merged = preliminary.model_copy(deep=True)
    positions = {line.index: position for position, line in enumerate(merged.lines)}
    protected = set(protected_indices or ())
    if case_dir is not None:
        try:
            parsed = invoice_lines.parse(case_dir)
            exclusion_clauses = _case_exclusion_clauses(case_dir)
            protected.update(
                index for index in candidate_indices
                if index in parsed and (
                    _strong_exclusion_reason(parsed[index].description)
                    or _contextual_strong_exclusion_reason(index, parsed)
                    or _case_exclusion_reason(
                        parsed[index].description, exclusion_clauses
                    )
                )
            )
        except Exception:
            logging.exception("Could not re-check explicit exclusion guards during merge")
    support = evidence or {}
    rescued: list[int] = []
    medium_band: list[int] = []
    seen: set[int] = set()
    for line in review.lines:
        if line.index in seen:
            raise RuntimeError(f"Coverage review returned duplicate line {line.index}")
        seen.add(line.index)
        if line.index not in candidate_indices or line.index not in positions:
            continue
        original = merged.lines[positions[line.index]]
        if _coverage_rescue_rejection_reason(
            original, line,
            protected=line.index in protected,
            evidence=support.get(line.index, 0.0),
        ) is not None:
            continue
        merged.lines[positions[line.index]] = line
        rescued.append(line.index)
        if line.confidence < REVIEW_RESCUE_CONFIDENCE:
            medium_band.append(line.index)
    price_lines(merged, game_id, case_dir)
    # Pricing is untouched: this only caps what a medium-band rescue is willing
    # to accept. Measured against every line in games 31-47 whose threshold is
    # provably under 60, a wrong rescue carrying a central limit costs 555-748 on
    # average and up to 5,033; the same rescue with a conservative limit gives up
    # about 5% of the upside for most of that tail.
    for index in medium_band:
        line = merged.lines[positions[index]]
        line.acceptance_limit = min(
            line.acceptance_limit, round(line.conservative_fair_gross, 2)
        )
    return merged, sorted(rescued)


def _invoice_review_context(
    index: int,
    parsed: dict[int, invoice_lines.InvoiceLine],
    decisions: dict[int, LineDecision],
) -> dict:
    invoice = parsed.get(index)
    decision = decisions.get(index)
    return {
        "index": index,
        "description": invoice.description if invoice else "",
        "quantity": invoice.quantity if invoice else None,
        "unit": invoice.unit if invoice else "",
        "category": categories.classify(invoice.description) if invoice else "unknown",
        "preliminary_decision": decision.model_dump() if decision else None,
    }


def exclusion_review_prompt(
    case_dir: Path,
    preliminary: CaseAnalysis,
    candidates: list[ExclusionReviewCandidate],
) -> str:
    """Build compact line-level contradictions for the existing reviewer call."""
    parsed = invoice_lines.parse(case_dir)
    decisions = {line.index: line for line in preliminary.lines}
    records = []
    for selection_rank, candidate in enumerate(candidates, start=1):
        references = sorted(set(
            candidate.similar_covered_indices
            + candidate.same_category_covered_indices
        ))
        records.append({
            "candidate": _invoice_review_context(candidate.line.index, parsed, decisions),
            "selection_rank": selection_rank,
            "why_flagged": list(candidate.reasons),
            "priority_score_unitless": candidate.priority_score,
            "historical_comparable_value_if_available": (
                candidate.historical_comparable_value or None
            ),
            "protected_explicit_evidence": candidate.protected_reason,
            "similar_or_same_trade_covered_lines": [
                _invoice_review_context(index, parsed, decisions)
                for index in references
            ],
            "surrounding_invoice_lines": [
                _invoice_review_context(index, parsed, decisions)
                for index in candidate.nearby_indices
            ],
        })
    requested = [candidate.line.index for candidate in candidates]
    return (
        text_context(case_dir)
        + "\n\nEXCLUSION CONSISTENCY AUDIT (deterministic evidence; priority is not a valuation):\n"
        + json.dumps(records, indent=2, ensure_ascii=False)
        + f"\n\nReview exactly these invoice indices: {requested}."
    )


def _exclusion_audit_path(game_id: int, artifact_stage: str | None = None) -> Path:
    suffix = f"_{artifact_stage}" if artifact_stage else ""
    return ARTIFACTS / f"game_{game_id:02d}_exclusion_consistency_audit{suffix}.json"


def _write_exclusion_audit(
    game_id: int,
    diagnostic: dict,
    *,
    artifact_stage: str | None = None,
) -> None:
    """Persist review reasoning separately from analyses and submission records."""
    try:
        ARTIFACTS.mkdir(exist_ok=True)
        _exclusion_audit_path(game_id, artifact_stage).write_text(
            json.dumps(diagnostic, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    except Exception:
        # Observability must not change which pricing generation remains live.
        logging.exception("Could not write exclusion-consistency diagnostics")


def _record_exclusion_audit_submission(
    game_id: int,
    *,
    publish_requested: bool,
    landed: bool | None,
    artifact_stage: str | None = None,
) -> None:
    """Distinguish an in-memory rescue from a replacement that actually landed."""
    path = _exclusion_audit_path(game_id, artifact_stage)
    if not path.exists():
        return
    try:
        diagnostic = json.loads(path.read_text(encoding="utf-8"))
        diagnostic["submission_publish_requested"] = publish_requested
        diagnostic["submission_landed"] = landed
        for item in diagnostic.get("candidates", []):
            item["rescue_landed_in_submission"] = (
                bool(landed) if item.get("rescue_applied") else False
            )
        _write_exclusion_audit(
            game_id, diagnostic, artifact_stage=artifact_stage
        )
    except Exception:
        # Diagnostics must never change the live submission result they record.
        logging.exception("Could not update exclusion-audit submission status")


def _initial_exclusion_audit(
    game_id: int,
    case_dir: Path,
    candidates: list[ExclusionReviewCandidate],
) -> dict:
    parsed = invoice_lines.parse(case_dir)
    return {
        "game_id": game_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "review_requested",
        "maximum_candidates": MAX_COVERAGE_REVIEW_LINES,
        "requested_indices": [candidate.line.index for candidate in candidates],
        "ranking_basis": (
            "material existing historical-comparable signal descending, then "
            "unitless structural consistency priority"
        ),
        "submission_publish_requested": False,
        "submission_landed": None,
        "candidates": [
            {
                "selection_rank": selection_rank,
                "index": candidate.line.index,
                "description": parsed[candidate.line.index].description
                if candidate.line.index in parsed else "",
                "quantity": parsed[candidate.line.index].quantity
                if candidate.line.index in parsed else None,
                "unit": parsed[candidate.line.index].unit
                if candidate.line.index in parsed else "",
                "category": categories.classify(parsed[candidate.line.index].description)
                if candidate.line.index in parsed else "unknown",
                "why_flagged": list(candidate.reasons),
                "priority_score_unitless": candidate.priority_score,
                "similar_covered_indices": list(candidate.similar_covered_indices),
                "same_category_covered_indices": list(
                    candidate.same_category_covered_indices
                ),
                "surrounding_indices": list(candidate.nearby_indices),
                "historical_comparable_value_if_available": (
                    candidate.historical_comparable_value or None
                ),
                "protected_explicit_evidence": candidate.protected_reason,
                "original_decision": candidate.line.model_dump(),
                "reviewed_decision": None,
                "reviewer_consistency_explanation": None,
                "rescue_applied": False,
                "rescue_applied_scope": "reviewed_analysis_only",
                "rescue_landed_in_submission": None,
                "rescue_rejection_reason": None,
            }
            for selection_rank, candidate in enumerate(candidates, start=1)
        ],
    }


def review_low_confidence_zeros(
    game_id: int,
    case_dir: Path,
    preliminary: CaseAnalysis,
    *,
    timeout: float,
    plan: list[ExclusionReviewCandidate] | None = None,
    artifact_stage: str | None = None,
) -> tuple[CaseAnalysis, list[int]]:
    """Run one text-only consistency audit and merge only defensible rescues."""
    printed = set(invoice_indices(case_dir))
    candidates = [
        candidate
        for candidate in (
            plan if plan is not None
            else exclusion_review_plan(preliminary, game_id, case_dir)
        )
        if candidate.line.index in printed
    ][:MAX_COVERAGE_REVIEW_LINES]
    if not candidates:
        return preliminary, []

    requested = [candidate.line.index for candidate in candidates]
    diagnostic = _initial_exclusion_audit(game_id, case_dir, candidates)
    _write_exclusion_audit(
        game_id, diagnostic, artifact_stage=artifact_stage
    )
    try:
        response = model_client(timeout).responses.create(
            model=os.getenv("OPENAI_MODEL", "gpt-5-mini"),
            instructions=(
                INSTRUCTIONS + "\n\nSECOND-PASS ROLE:\n" + COVERAGE_REVIEW_INSTRUCTIONS
            ),
            input=exclusion_review_prompt(case_dir, preliminary, candidates),
            text={"format": {
                "type": "json_schema",
                "name": "coverage_review",
                "strict": True,
                "schema": strict_coverage_review_schema(),
            }},
            reasoning={"effort": "low"},
            max_output_tokens=2400,
            store=False,
        )
        enriched_review = CoverageReviewAnalysis.model_validate_json(response.output_text)
        returned = [line.index for line in enriched_review.lines]
        if sorted(returned) != sorted(requested) or len(returned) != len(set(returned)):
            raise RuntimeError(
                f"Coverage review index mismatch: requested {requested}, returned {returned}"
            )
        review = CaseAnalysis(lines=[
            LineDecision.model_validate(line.model_dump(
                exclude={"exclusion_consistency_explanation"}
            ))
            for line in enriched_review.lines
        ])
        protected = {
            candidate.line.index for candidate in candidates
            if candidate.protected_reason
        }
        # Already computed by the plan; passing it through costs nothing and is
        # the only new input the medium band consults.
        support = {
            candidate.line.index: candidate.historical_comparable_value
            for candidate in candidates
        }
        merged, rescued = merge_coverage_review(
            preliminary,
            review,
            set(requested),
            game_id=game_id,
            case_dir=case_dir,
            protected_indices=protected,
            evidence=support,
        )

        originals = {line.index: line for line in preliminary.lines}
        enriched = {line.index: line for line in enriched_review.lines}
        base_review = {line.index: line for line in review.lines}
        records = {item["index"]: item for item in diagnostic["candidates"]}
        for index in requested:
            item = records[index]
            item["reviewed_decision"] = base_review[index].model_dump()
            item["reviewer_consistency_explanation"] = (
                enriched[index].exclusion_consistency_explanation
            )
            item["rescue_applied"] = index in rescued
            item["rescue_band"] = (
                "full" if base_review[index].confidence >= REVIEW_RESCUE_CONFIDENCE
                else "medium (limit clamped to conservative)"
            ) if index in rescued else None
            if index not in rescued:
                item["rescue_rejection_reason"] = _coverage_rescue_rejection_reason(
                    originals[index],
                    base_review[index],
                    protected=index in protected,
                    evidence=support.get(index, 0.0),
                )
        diagnostic["status"] = "completed"
        diagnostic["rescued_indices"] = rescued
        _write_exclusion_audit(
            game_id, diagnostic, artifact_stage=artifact_stage
        )

        ARTIFACTS.mkdir(exist_ok=True)
        suffix = f"_{artifact_stage}" if artifact_stage else ""
        (ARTIFACTS / f"game_{game_id:02d}_analysis{suffix}_coverage_review.json").write_text(
            review.model_dump_json(indent=2), encoding="utf-8"
        )
        (ARTIFACTS / f"game_{game_id:02d}_analysis{suffix}_reviewed.json").write_text(
            merged.model_dump_json(indent=2), encoding="utf-8"
        )
        return merged, rescued
    except Exception as exc:
        diagnostic["status"] = "review_failed"
        diagnostic["error"] = f"{type(exc).__name__}: {str(exc)[:500]}"
        _write_exclusion_audit(
            game_id, diagnostic, artifact_stage=artifact_stage
        )
        raise


def payload_for(analysis: CaseAnalysis, printed: list[int] | None = None) -> list[dict]:
    """One entry per line, filling anything the model dropped with a floor charge.

    A missing index is submitted rather than left out: sending it keeps the
    payload complete and auditable, and a dropped line must never be a reason to
    withhold the whole submission.  It carries ``MIN_CHARGE`` with a zero
    acceptance limit for the same reason an excluded line does -- a charge that
    turns out to be too high is rejected at no cost, so declining to charge only
    forfeits income.
    """
    priced = {line.index: line for line in analysis.lines}
    if printed:
        for index in printed:
            if index not in priced:
                logging.warning("Line %d missing from analysis; submitting the floor charge", index)
        invented = sorted(set(priced) - set(printed))
        if invented:
            logging.warning("Dropping model-invented line indices %s", invented)
        indices = printed
    else:
        indices = sorted(priced)
    payload = []
    for index in indices:
        line = priced.get(index)
        payload.append({
            "index": index,
            "charge_price": line.charge_price if line else MIN_CHARGE,
            "acceptance_limit": line.acceptance_limit if line else 0.0,
        })
    return payload


def validate_payload(payload: list[dict], printed: list[int]) -> None:
    """Refuse anything the scorer would treat as malformed or incomplete.

    An omitted line silently defaults to a zero charge and a zero limit, which
    forfeits its income and wrongly rejects every fair charge on it, so a payload
    that does not cover exactly the printed line numbers is not worth sending.
    """
    if not payload:
        raise RuntimeError("Refusing to submit an empty payload")
    indices = [item["index"] for item in payload]
    if len(indices) != len(set(indices)):
        raise RuntimeError(f"Duplicate indices in payload: {indices}")
    for item in payload:
        for field in ("charge_price", "acceptance_limit"):
            value = item[field]
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise RuntimeError(f"Bad {field} on line {item['index']}: {value!r}")
    if printed and set(indices) != set(printed):
        missing = sorted(set(printed) - set(indices))
        invented = sorted(set(indices) - set(printed))
        raise RuntimeError(f"Payload index mismatch after normalization: missing {missing}, invented {invented}")


def submit(game_id: int, payload: list[dict], deadline=None) -> list[dict]:
    """PUT a submission, retrying briefly on a transport failure.

    The endpoint replaces the whole submission, so it is idempotent and a retry
    after a timeout is safe even when the first attempt actually landed. A
    confirmation whose length disagrees with what we sent is treated as a failed
    attempt rather than a success, because we cannot tell which lines were
    stored.
    """
    def put_once():
        with api_session() as session:
            result = checked(
                session.put(f"{BASE_URL}/api/games/{game_id}/submissions", json=payload, timeout=6),
                "submit",
            )
        if not isinstance(result, list) or len(result) != len(payload):
            raise RuntimeError(
                f"Submission confirmation mismatch: sent {len(payload)}, "
                f"received {len(result) if isinstance(result, list) else type(result).__name__}"
            )
        return result

    return with_retries(put_once, attempts=3, delay=0.3, deadline=deadline, description="submit")


# Ranked strength of each generation. The recovery order is
#   last unambiguous generation > retrieval fallback > insurance > nothing,
# and a weaker generation must never replace a stronger one that already landed.
STAGE_STRENGTH = {
    "insurance": 1,
    "retrieval": 2,
    "prelim": 3,
    "coverage_review": 4,
    "valuation_review": 4,
    "refined": 4,
}


class RoundSubmitter:
    """Owns every write for one round, so the recovery order cannot be violated.

    Every stage goes through :meth:`publish`, which validates the payload,
    refuses a downgrade, retries the PUT within the remaining window, records the
    exact bytes sent, and remembers the strongest generation that landed.
    """

    def __init__(self, game_id: int, printed: list[int], do_submit: bool, elapsed,
                 landed: dict[int, str] | None = None):
        self.game_id = game_id
        self.printed = printed
        self.do_submit = do_submit
        self.elapsed = elapsed
        # Survives one round across watcher retries. ``run_game`` can still raise
        # after the preliminary has landed (the high-exposure merge and the
        # exclusion plan are outside its try blocks), and a retry builds a fresh
        # submitter. Without a shared record that retry would republish the
        # insurance floor over a landed preliminary, which is exactly the
        # downgrade STAGE_STRENGTH exists to prevent.
        self._landed = {} if landed is None else landed
        self.best_stage: str | None = self._landed.get(game_id)
        self.last_payload: list[dict] | None = None
        self.history: list[tuple[str, float]] = []

    @property
    def landed(self) -> bool:
        return self.best_stage is not None

    def _remaining(self) -> float:
        return WINDOW_SECONDS - self.elapsed()

    def publish(self, stage: str, payload: list[dict]) -> bool:
        strength = STAGE_STRENGTH[stage]
        if self.best_stage and strength < STAGE_STRENGTH[self.best_stage]:
            logging.warning(
                "Refusing to replace the %s generation with a weaker %s payload",
                self.best_stage, stage,
            )
            return False
        try:
            validate_payload(payload, self.printed)
        except Exception:
            logging.exception("Game %d: %s payload failed validation and was not sent",
                              self.game_id, stage)
            return False
        if not self.do_submit:
            print(json.dumps(payload, indent=2))
            logging.warning("DRY RUN: %s for game %d not submitted", stage, self.game_id)
            return False
        if payload == self.last_payload:
            logging.info("Game %d: %s payload is identical to the %s already sent; not resending",
                         self.game_id, stage, self.best_stage)
            return False
        if self.landed and self._remaining() < SUBMIT_RESERVE / 2:
            logging.warning(
                "Game %d: %s ready at %.1fs but too late to replace %s safely",
                self.game_id, stage, self.elapsed(), self.best_stage,
            )
            return False
        try:
            submit(self.game_id, payload, deadline=self._remaining)
        except Exception:
            logging.exception("Game %d: %s submission failed", self.game_id, stage)
            return False
        save_submission_artifact(self.game_id, stage, payload, self.elapsed())
        self.best_stage = stage
        self._landed[self.game_id] = stage
        self.last_payload = payload
        self.history.append((stage, self.elapsed()))
        logging.info("%s game %d: %d lines at %.1fs",
                     stage.upper(), self.game_id, len(payload), self.elapsed())
        return True


def save_submission_artifact(game_id: int, stage: str, payload: list[dict], elapsed: float) -> None:
    """Preserve the exact live payload separately from repeatable analyses."""
    ARTIFACTS.mkdir(exist_ok=True)
    record = {
        "game_id": game_id,
        "stage": stage,
        "submitted_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(elapsed, 3),
        "model": os.getenv("OPENAI_MODEL", "gpt-5-mini"),
        "pricing_strategy": "retrieval_lower_tail" if stage in {"insurance", "retrieval"} else "censored_posterior_optimizer",
        "charge_fraction": CHARGE_FRACTION,
        "limit_fraction": LIMIT_FRACTION,
        "min_charge": MIN_CHARGE,
        "revision": code_revision(),
        "payload": payload,
    }
    (ARTIFACTS / f"game_{game_id:02d}_submitted_{stage}.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8"
    )


# The window is 60s from the game's start. Stage one is text-only so it lands
# early; stage two adds images and deeper reasoning and overwrites only if it
# finishes in time. A failed refinement must never erase a good preliminary.
WINDOW_SECONDS = 60.0
PRELIM_CAP = 50.0
COVERAGE_REVIEW_CAP = 20.0
COVERAGE_REVIEW_MIN_REMAINING = 16.0
REFINE_MIN_REMAINING = 26.0
SUBMIT_RESERVE = 6.0
# A failed round is worth re-entering only while a full decrypt/price/PUT can
# still finish inside the window.
RETRY_MIN_REMAINING = SUBMIT_RESERVE
# A quiet poll should cost microseconds plus its sleep. Several times longer means
# the loop itself was stalled, which is invisible today because a quiet poll logs
# nothing at all -- game 65 lost 48.6s of its window in exactly this silence.
POLL_STALL_FACTOR = 3.0
POLL_STALL_FLOOR = 5.0
# Periodic baseline so the distribution is known before the next anomaly, not
# only after it. At a 2s poll this is roughly every five minutes.
POLL_SUMMARY_EVERY = 150
# The watcher only retries a round while it is under 40s old, so a failure after
# this point has to be handled in place rather than left to a retry.
RETRY_UNTIL_SECONDS = 25.0
ENABLE_COVERAGE_REVIEW = os.getenv("ENABLE_COVERAGE_REVIEW", "true").lower() in {"1", "true", "yes"}
ENABLE_REFINEMENT = os.getenv("ENABLE_REFINEMENT", "false").lower() in {"1", "true", "yes"}
LOCAL_ANALYSIS_MAX_OUTPUT_TOKENS = 10_000
LOCAL_ANALYSIS_RETRY_MAX_OUTPUT_TOKENS = 12_000
LOCAL_ANALYSIS_TIMEOUT = 120.0
LOCAL_EXCLUSION_REVIEW_TIMEOUT = 90.0


def analyze_local_game(game_id: int) -> CaseAnalysis:
    """Replay the current analysis and exclusion review on an extracted case.

    This path deliberately has no QuantCo client, key retrieval, extraction, or
    submission object. It can call the configured analysis model, but all case
    input comes from the existing local directory and every output is namespaced
    as a local artifact.
    """
    case_dir = CASES / f"case_{game_id:02d}"
    if not case_dir.is_dir():
        raise FileNotFoundError(
            f"Local case directory does not exist: {case_dir}. "
            "Extract the completed case before using analyze-local."
        )

    logging.info(
        "OFFLINE LOCAL REPLAY: game %d from %s; no QuantCo API calls or submissions",
        game_id,
        case_dir,
    )
    try:
        preliminary = analyze_case(
            game_id,
            case_dir,
            timeout=LOCAL_ANALYSIS_TIMEOUT,
            stage="local_prelim",
            max_output_tokens=LOCAL_ANALYSIS_MAX_OUTPUT_TOKENS,
        )
    except IncompleteModelResponseError as exc:
        if exc.reason != "max_output_tokens":
            raise
        logging.warning(
            "OFFLINE LOCAL REPLAY: game %d hit max_output_tokens=%d; "
            "retrying once with max_output_tokens=%d",
            game_id,
            LOCAL_ANALYSIS_MAX_OUTPUT_TOKENS,
            LOCAL_ANALYSIS_RETRY_MAX_OUTPUT_TOKENS,
        )
        preliminary = analyze_case(
            game_id,
            case_dir,
            timeout=LOCAL_ANALYSIS_TIMEOUT,
            stage="local_prelim",
            max_output_tokens=LOCAL_ANALYSIS_RETRY_MAX_OUTPUT_TOKENS,
        )
    final = preliminary
    plan = exclusion_review_plan(preliminary, game_id, case_dir)
    if plan:
        try:
            final, rescued = review_low_confidence_zeros(
                game_id,
                case_dir,
                preliminary,
                timeout=LOCAL_EXCLUSION_REVIEW_TIMEOUT,
                plan=plan,
                artifact_stage="local",
            )
            if rescued:
                logging.info(
                    "OFFLINE LOCAL REPLAY: exclusion review rescued lines %s",
                    rescued,
                )
            else:
                logging.info(
                    "OFFLINE LOCAL REPLAY: exclusion review confirmed all suspicious zeros"
                )
        except Exception:
            logging.exception(
                "OFFLINE LOCAL REPLAY: exclusion review failed; saving preliminary analysis"
            )
    else:
        logging.info("OFFLINE LOCAL REPLAY: no suspicious exclusions required review")

    ARTIFACTS.mkdir(exist_ok=True)
    reviewed_path = ARTIFACTS / f"game_{game_id:02d}_analysis_local_reviewed.json"
    reviewed_path.write_text(final.model_dump_json(indent=2), encoding="utf-8")
    logging.info("OFFLINE LOCAL REPLAY: saved reviewed analysis to %s", reviewed_path)
    return final


def _elapsed_ms(since: float) -> float:
    return (time.monotonic() - since) * 1000.0


@dataclass
class PollTiming:
    """What one idle poll iteration actually spent its time on.

    A poll-gap warning on its own says the loop stalled but not where. These
    components are measured separately so a stall is attributable: an oversleep
    means the process was descheduled, a slow heartbeat means the filesystem
    blocked, and time in neither means something outside the loop took the CPU.
    """

    poll_gap_ms: float = 0.0
    poll_work_ms: float = 0.0
    heartbeat_write_ms: float = 0.0
    loop_sleep_requested_ms: float = 0.0
    loop_sleep_actual_ms: float = 0.0

    @property
    def sleep_overshoot_ms(self) -> float:
        return self.loop_sleep_actual_ms - self.loop_sleep_requested_ms

    @property
    def unaccounted_ms(self) -> float:
        """Gap the loop cannot explain from its own work: descheduling."""
        return self.poll_gap_ms - (
            self.poll_work_ms + self.heartbeat_write_ms + self.loop_sleep_actual_ms
        )

    def describe(self) -> str:
        return (
            f"gap={self.poll_gap_ms:.0f}ms work={self.poll_work_ms:.0f}ms "
            f"heartbeat={self.heartbeat_write_ms:.0f}ms "
            f"sleep={self.loop_sleep_actual_ms:.0f}/{self.loop_sleep_requested_ms:.0f}ms "
            f"(overshoot {self.sleep_overshoot_ms:+.0f}ms) "
            f"unaccounted={self.unaccounted_ms:.0f}ms"
        )


@dataclass
class RoundTiming:
    """Milliseconds spent in each stage of one round, measured not inferred.

    Game 65 landed insurance at 49.0s. The log could not say whether that was the
    key endpoint, the archive, the parser or the poll loop, because the first
    line a round writes is already past all four. Every stage below is timed
    separately so the next slow round localises itself.

    ``detect_latency_ms`` is the one that matters most: it is the gap between the
    game opening and the watcher noticing, and it is the only stage that is not
    inside ``run_game`` at all. The poll fields alongside it are a snapshot of the
    iteration immediately before detection, so a late round also carries the
    reason the loop was late.
    """

    game_id: int
    detect_latency_ms: float = 0.0
    key_fetch_ms: float = 0.0
    extract_ms: float = 0.0
    invoice_parse_ms: float = 0.0
    insurance_build_ms: float = 0.0
    submit_ms: float = 0.0
    prelim_start_elapsed: float = 0.0
    prelim_end_elapsed: float = 0.0
    lines: int = 0
    poll_gap_ms: float = 0.0
    heartbeat_write_ms: float = 0.0
    loop_sleep_requested_ms: float = 0.0
    loop_sleep_actual_ms: float = 0.0
    poll_unaccounted_ms: float = 0.0

    def adopt(self, poll: "PollTiming | None") -> None:
        if poll is None:
            return
        self.poll_gap_ms = poll.poll_gap_ms
        self.heartbeat_write_ms = poll.heartbeat_write_ms
        self.loop_sleep_requested_ms = poll.loop_sleep_requested_ms
        self.loop_sleep_actual_ms = poll.loop_sleep_actual_ms
        self.poll_unaccounted_ms = poll.unaccounted_ms

    def record(self) -> None:
        """Emit the record. Best effort: never let observability move a payload."""
        try:
            logging.info(
                "TIMING game %d: detect=%.0fms key=%.0fms extract=%.0fms parse=%.0fms "
                "build=%.0fms submit=%.0fms prelim=%.1fs..%.1fs lines=%d "
                "| prior poll: gap=%.0fms heartbeat=%.0fms sleep=%.0f/%.0fms unaccounted=%.0fms",
                self.game_id, self.detect_latency_ms, self.key_fetch_ms, self.extract_ms,
                self.invoice_parse_ms, self.insurance_build_ms, self.submit_ms,
                self.prelim_start_elapsed, self.prelim_end_elapsed, self.lines,
                self.poll_gap_ms, self.heartbeat_write_ms, self.loop_sleep_actual_ms,
                self.loop_sleep_requested_ms, self.poll_unaccounted_ms,
            )
            ARTIFACTS.mkdir(exist_ok=True)
            (ARTIFACTS / f"game_{self.game_id:02d}_timing.json").write_text(
                json.dumps(self.__dict__, indent=2), encoding="utf-8"
            )
        except Exception:
            logging.exception("Could not write timing diagnostics for game %d", self.game_id)


def run_game(game_id: int, do_submit: bool, started: float | None = None,
             landed: dict[int, str] | None = None,
             timing: "RoundTiming | None" = None) -> None:
    """Drive one round through the submission cascade.

    The order is fixed and each step only ever replaces the previous one with
    something stronger:

        insurance  ->  preliminary  ->  coverage review
                   |
                   +->  retrieval fallback (only when the estimator failed)

    Nothing below the preliminary can overwrite it; ``RoundSubmitter`` enforces
    that rather than leaving it to the order of the code.
    """
    started = time.monotonic() if started is None else started
    elapsed = lambda: time.monotonic() - started
    remaining = lambda: WINDOW_SECONDS - elapsed()

    timing = timing if timing is not None else RoundTiming(game_id=game_id)
    mark = time.monotonic()
    key = get_key(game_id, deadline=remaining)
    timing.key_fetch_ms = _elapsed_ms(mark)
    mark = time.monotonic()
    case_dir = extract_case(game_id, key)
    timing.extract_ms = _elapsed_ms(mark)
    mark = time.monotonic()
    printed = invoice_indices(case_dir)
    timing.invoice_parse_ms = _elapsed_ms(mark)
    if not printed:
        # The coordinate reader found no POS column. Fall back to the printed
        # text before giving up: without a line set there is no insurance payload
        # and a later model failure would cost the whole round.
        printed = invoice_indices_from_text(case_dir)
        if printed:
            logging.warning("Recovered invoice lines %s from PDF text", printed)

    submitter = RoundSubmitter(game_id, printed, do_submit, elapsed, landed=landed)

    # Two-sided insurance first: no model call, so it lands before external model
    # work begins. Settled comparables supply both a median issuer charge and a
    # lower-tail reviewer limit; unmatched lines keep the 50/0 floor.
    if printed:
        mark = time.monotonic()
        payload = insurance_payload(game_id, case_dir, printed)
        timing.insurance_build_ms = _elapsed_ms(mark)
        timing.lines = len(printed)
        mark = time.monotonic()
        submitter.publish("insurance", payload)
        timing.submit_ms = _elapsed_ms(mark)
        timing.record()
    else:
        logging.error("Game %d: no invoice line numbers found; no insurance payload", game_id)

    # Start a narrow independent valuation of art/specialist/luxury work while
    # the primary model runs. It never delays the early fallback or primary call.
    high_exposure = high_exposure_indices(case_dir)
    valuation_result: dict = {}
    valuation_thread: Thread | None = None
    if high_exposure:
        valuation_thread = Thread(
            target=run_high_exposure_review,
            args=(game_id, case_dir, high_exposure, valuation_result),
            daemon=True,
            name=f"high-exposure-{game_id}",
        )
        valuation_thread.start()
        logging.info("Started high-exposure valuation review for lines %s", high_exposure)

    budget = min(PRELIM_CAP, remaining() - SUBMIT_RESERVE)
    if budget <= 1:
        raise RuntimeError(f"Only {budget:.1f}s of model budget remains; cannot make a safe submission")
    # Small and medium cases have headroom for photo-first image selection;
    # larger ones keep the proven fast text-only path.
    timing.prelim_start_elapsed = elapsed()
    try:
        preliminary = analyze_case(
            game_id, case_dir, use_images=len(printed) <= 15, effort="low",
            timeout=budget, stage="prelim",
        )
        timing.prelim_end_elapsed = elapsed()
        timing.record()
    except Exception:
        timing.prelim_end_elapsed = elapsed()
        timing.record()
        # A fast failure leaves room for the watcher to retry the whole round,
        # which is how game 30 was recovered; re-raise so it can.
        if elapsed() < RETRY_UNTIL_SECONDS:
            logging.warning(
                "Preliminary analysis failed for game %d at %.1fs; leaving it to the retry",
                game_id, elapsed(),
            )
            raise
        logging.exception("Preliminary analysis failed for game %d; pricing from retrieval", game_id)
        submit_retrieval_fallback(submitter, case_dir)
        return

    payload = payload_for(preliminary, printed)
    if not submitter.publish("prelim", payload):
        # A generation we could not send is not a generation. Retrieval is the
        # next rung down, and it is worth far more than the insurance floor.
        logging.warning("Game %d: preliminary did not land; falling back to retrieval", game_id)
        submit_retrieval_fallback(submitter, case_dir)
        return

    # The critic has been running alongside the preliminary call. A tiny bounded
    # join harvests an almost-complete response but never endangers the reserve.
    if valuation_thread and valuation_thread.is_alive() and remaining() > SUBMIT_RESERVE + 2:
        valuation_thread.join(timeout=2.0)
    review = valuation_result.get("review")
    if review is not None:
        reviewed, reduced = merge_high_exposure_review(
            preliminary, review, set(high_exposure), game_id=game_id, case_dir=case_dir
        )
        if reduced:
            submitter.publish("valuation_review", payload_for(reviewed, printed))
            preliminary = reviewed
            logging.info("High-exposure review reduced lines %s", reduced)
        else:
            logging.info("High-exposure review made no supported reduction")
    elif valuation_result.get("error"):
        logging.warning("High-exposure review failed for game %d: %s", game_id, valuation_result["error"])

    exclusion_plan = exclusion_review_plan(preliminary, game_id, case_dir)
    candidates = [candidate.line for candidate in exclusion_plan]
    if not (ENABLE_COVERAGE_REVIEW and candidates):
        if candidates:
            logging.info("Coverage review disabled for lines %s",
                         [line.index for line in candidates])
            diagnostic = _initial_exclusion_audit(game_id, case_dir, exclusion_plan)
            diagnostic["status"] = "review_skipped"
            diagnostic["skip_reason"] = "coverage review disabled"
            _write_exclusion_audit(game_id, diagnostic)
    elif remaining() < COVERAGE_REVIEW_MIN_REMAINING:
        logging.info("Skipping coverage review for lines %s: only %.1fs left",
                     [line.index for line in candidates], remaining())
        diagnostic = _initial_exclusion_audit(game_id, case_dir, exclusion_plan)
        diagnostic["status"] = "review_skipped"
        diagnostic["skip_reason"] = "insufficient submission-window time"
        _write_exclusion_audit(game_id, diagnostic)
    else:
        try:
            reviewed, rescued = review_low_confidence_zeros(
                game_id, case_dir, preliminary,
                timeout=min(COVERAGE_REVIEW_CAP, remaining() - SUBMIT_RESERVE),
                plan=exclusion_plan,
            )
            if rescued:
                landed = submitter.publish(
                    "coverage_review", payload_for(reviewed, printed)
                )
                _record_exclusion_audit_submission(
                    game_id, publish_requested=True, landed=landed
                )
            else:
                _record_exclusion_audit_submission(
                    game_id, publish_requested=False, landed=None
                )
                logging.info("Coverage review confirmed all high-risk zero lines")
        except Exception:
            logging.exception("Coverage review failed for game %d; preliminary stands", game_id)

    if not ENABLE_REFINEMENT:
        logging.info("Refinement disabled pending evidence of out-of-sample benefit")
        return
    if remaining() < REFINE_MIN_REMAINING:
        logging.info("Skipping refinement: only %.1fs left", remaining())
        return
    try:
        refined = analyze_case(
            game_id, case_dir, use_images=True, effort="low",
            timeout=remaining() - SUBMIT_RESERVE, stage="refined",
        )
        submitter.publish("refined", payload_for(refined, printed))
    except Exception:
        logging.exception("Refinement failed for game %d; preliminary stands", game_id)


def insurance_payload(game_id: int, case_dir: Path, printed: list[int]) -> list[dict]:
    """The payload that stands if everything after this point fails.

    A flat floor on every line, upgraded to retrieval pricing wherever comparable
    settled lines can supply one. Replayed over 15 holdout rounds as the final
    payload, retrieval pricing earns 242,256 against the flat floor's 104,400 and
    is ahead in every censoring scenario, so the upgrade is worth the tenth of a
    second it costs.

    Pricing is best-effort by design: any failure falls straight back to the flat
    floor rather than delaying the one submission that is guaranteed to land.
    Matched lines receive a proven lower-tail reviewer limit; unmatched lines
    remain at zero. This avoids game 37's universal-rejection failure without
    accepting on lines for which the fallback has no positive evidence.
    """
    decisions: dict[int, historical_retrieval.HistoricalDecision] = {}
    try:
        decisions = historical_retrieval.decisions_from_history(
            game_id, case_dir, floor=MIN_CHARGE
        )
    except Exception:
        logging.exception("Retrieval pricing unavailable for game %d; using the flat floor", game_id)
    return [
        {
            "index": index,
            "charge_price": max(
                MIN_CHARGE,
                decisions[index].charge if index in decisions else MIN_CHARGE,
            ),
            "acceptance_limit": decisions[index].limit if index in decisions else 0.0,
        }
        for index in printed
    ]


def retrieval_prices(game_id: int, case_dir: Path, printed: list[int]) -> dict[int, float]:
    """Price every line from comparable settled lines, with no model call.

    Used only when the estimator fails. Charges the similarity-weighted median of
    what the nearest completed lines imply; a line with no confident match keeps
    the flat floor. Shares the estimator's retrieval index rather than carrying a
    second one, and that index only ever reads rounds before ``game_id``.

    Benchmarked over 15 holdout rounds against the flat floor: 242,256 of issuer
    income versus 104,400, better on 11 rounds and worse on 2 by under 1,300.
    """
    prices = historical_retrieval.price_from_history(game_id, case_dir, floor=MIN_CHARGE)
    return {position: prices.get(position, MIN_CHARGE) for position in printed}


def retrieval_decisions(
    game_id: int,
    case_dir: Path,
    printed: list[int],
) -> dict[int, historical_retrieval.HistoricalDecision]:
    """Two-sided fallback decisions, defaulting unmatched printed lines safely."""
    decisions = historical_retrieval.decisions_from_history(
        game_id, case_dir, floor=MIN_CHARGE
    )
    empty = historical_retrieval.HistoricalDecision(
        charge=MIN_CHARGE,
        limit=0.0,
        threshold_low=0.0,
        threshold_high=math.inf,
        match_count=0,
        strongest_similarity=0.0,
    )
    return {position: decisions.get(position, empty) for position in printed}


def submit_retrieval_fallback(submitter: "RoundSubmitter", case_dir: Path) -> None:
    """Price the round from settled comparables when the estimator is gone.

    Charge and acceptance limit come from different parts of the historical
    interval evidence. The limit uses a lower-tail proven bound and remains
    zero when no positive comparable exists.
    """
    if not submitter.printed:
        logging.warning("No printed lines; the insurance payload stands")
        return
    try:
        decisions = retrieval_decisions(submitter.game_id, case_dir, submitter.printed)
    except Exception:
        logging.exception("Retrieval pricing failed for game %d; insurance payload stands",
                          submitter.game_id)
        return
    submitter.publish("retrieval", [
        {
            "index": position,
            "charge_price": decisions[position].charge,
            "acceptance_limit": decisions[position].limit,
        }
        for position in submitter.printed
    ])


def parse_start(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


WATCHER_LOCK = LOGS / "watcher.lock"

# How long the lease may go unrefreshed before the watcher is reported unhealthy.
# One round can occupy the loop for a whole 60-second window without a poll, so
# the threshold has to clear that comfortably.
STALE_HEARTBEAT_SECONDS = 120.0

# Files whose contents decide how a round is priced. Their combined digest is the
# fallback identity when git is unavailable.
REVISION_FILES = (
    "claim_runner.py",
    "live_pricing.py",
    "optimizer.py",
    "threshold_model.py",
    "historical_retrieval.py",
)

# Lease state for this process. Empty until the lease is acquired, so a heartbeat
# can never invent an owner.
_LEASE_STATE: dict = {}


def _source_fingerprint() -> str:
    """A stable identity for the pricing code, for when git cannot answer.

    The live watcher logged ``revision=unknown`` because its ``git`` subprocess
    failed inside a sandbox, which left no way to tell which code was pricing
    rounds. A content digest needs no subprocess and no repository.
    """
    digest = hashlib.sha256()
    for name in REVISION_FILES:
        try:
            digest.update((ROOT / name).read_bytes())
        except OSError:
            digest.update(b"\0")
    return f"sha256:{digest.hexdigest()[:12]}"


def code_revision() -> str:
    """The exact revision the running process was started from.

    A watcher never reloads edited code, so the revision recorded here is the one
    that will price every round until it is deliberately restarted.
    """
    try:
        import subprocess

        head = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT, capture_output=True, text=True, timeout=5,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=ROOT, capture_output=True, text=True, timeout=5,
        ).stdout.strip()
        if head:
            return f"{head}{'+dirty' if dirty else ''}"
    except Exception:
        logging.debug("git could not identify the revision; using a source digest", exc_info=True)
    return _source_fingerprint()


def _process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def read_lease() -> tuple[str, dict]:
    """Classify the lease file as ``absent``, ``unreadable`` or ``held``.

    ``unreadable`` is deliberately distinct from ``absent``. A lock we cannot
    parse does not prove that nobody owns it, and treating the two the same is
    how a truncated file would authorise a second watcher.
    """
    if not WATCHER_LOCK.exists():
        return "absent", {}
    try:
        held = json.loads(WATCHER_LOCK.read_text(encoding="utf-8"))
    except Exception:
        return "unreadable", {}
    if not isinstance(held, dict):
        return "unreadable", {}
    try:
        pid = int(held.get("pid", 0))
    except (TypeError, ValueError):
        return "unreadable", {}
    if pid <= 0:
        return "unreadable", {}
    held["pid"] = pid
    return "held", held


def heartbeat_age(held: dict) -> float | None:
    """Seconds since the lease was last refreshed, or None if it never was."""
    raw = held.get("heartbeat")
    if not raw:
        return None
    try:
        stamp = datetime.fromisoformat(str(raw))
    except (TypeError, ValueError):
        return None
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - stamp).total_seconds()


def _write_lease(state: dict) -> None:
    """Publish the lease atomically.

    The heartbeat rewrites this file every poll. A crash partway through an
    in-place write would leave malformed JSON, and an unreadable lease is the one
    state that could let a second watcher believe the seat is free. Writing a
    sibling temporary file and renaming it means a reader only ever sees a
    complete previous or complete new lease, never a half-written one.
    """
    WATCHER_LOCK.parent.mkdir(parents=True, exist_ok=True)
    temporary = WATCHER_LOCK.with_name(f"{WATCHER_LOCK.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(state, indent=2), encoding="utf-8")
        os.replace(temporary, WATCHER_LOCK)
    except Exception:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise


def touch_watcher_lease(current_game: int | None = None) -> bool:
    """Refresh the heartbeat, preserving pid, revision and the original start.

    Best effort: a heartbeat is observability, and it must never be able to end
    the watch loop. A persistent write failure simply lets the lease go stale,
    which is reported as unhealthy rather than mistaken for a free seat.
    """
    if not _LEASE_STATE:
        return False
    _LEASE_STATE["heartbeat"] = datetime.now(timezone.utc).isoformat()
    _LEASE_STATE["current_game"] = current_game
    try:
        _write_lease(dict(_LEASE_STATE))
        return True
    except Exception:
        logging.warning("Could not refresh the watcher heartbeat", exc_info=True)
        return False


def acquire_watcher_lease() -> None:
    """Refuse to start a second watcher.

    Two watchers raced on game 28: both decrypted the same case into the same
    directory and called the model together, the budget collapsed, and the round
    was lost. They are also a silent strategy bug, because the last PUT wins and
    the two processes can be running different code.

    A live owner is never displaced, whether its heartbeat is fresh, stale or
    absent. A stale heartbeat on a live pid means "unhealthy, a human should
    look", not "take the seat": terminating another process is a separate
    capability this version deliberately does not have.
    """
    global _LEASE_STATE
    WATCHER_LOCK.parent.mkdir(parents=True, exist_ok=True)
    status, held = read_lease()
    if status == "unreadable":
        raise RuntimeError(
            f"{WATCHER_LOCK} exists but carries no readable owner, so it cannot "
            "prove that no watcher is running. Refusing to start a possible "
            "second watcher. Check with `pgrep -f 'claim_runner.py watch'` and "
            "delete the file only once you are certain none is running."
        )
    if status == "held" and held["pid"] != os.getpid():
        pid = held["pid"]
        if _process_alive(pid):
            age = heartbeat_age(held)
            if age is None:
                health = "no heartbeat recorded (pre-heartbeat build)"
            elif age > STALE_HEARTBEAT_SECONDS:
                health = (
                    f"UNHEALTHY: last heartbeat {age:.0f}s ago, over the "
                    f"{STALE_HEARTBEAT_SECONDS:.0f}s threshold"
                )
            else:
                health = f"healthy: last heartbeat {age:.0f}s ago"
            raise RuntimeError(
                f"A watcher is already running (pid {pid}, revision "
                f"{held.get('revision', '?')}, started {held.get('started', '?')}; "
                f"{health}). Refusing to start a second one. Stop it deliberately "
                f"before starting another, or delete {WATCHER_LOCK} if it is stale."
            )
        logging.warning("Taking over a stale watcher lease from pid %s", pid)
    now = datetime.now(timezone.utc).isoformat()
    _LEASE_STATE = {
        "pid": os.getpid(),
        "revision": code_revision(),
        "started": now,
        "heartbeat": now,
        "current_game": None,
    }
    _write_lease(dict(_LEASE_STATE))


def release_watcher_lease() -> None:
    global _LEASE_STATE
    try:
        status, held = read_lease()
        if status == "held" and held["pid"] == os.getpid():
            WATCHER_LOCK.unlink()
    except Exception:
        logging.warning("Could not release the watcher lease", exc_info=True)
    finally:
        _LEASE_STATE = {}


def lease_report() -> tuple[bool, list[str]]:
    """(healthy, human-readable lines) describing the recorded watcher.

    Read-only: it inspects the lease and the pid, and never signals, starts or
    stops anything.
    """
    status, held = read_lease()
    if status == "absent":
        return False, [f"watcher            NOT RUNNING (no {WATCHER_LOCK})"]
    if status == "unreadable":
        return False, [
            f"watcher            UNKNOWN ({WATCHER_LOCK} is unreadable)",
            "verdict            refusing to guess; a new watcher will not start "
            "until this file is checked by hand",
        ]
    pid = held["pid"]
    alive = _process_alive(pid)
    age = heartbeat_age(held)
    game = held.get("current_game")
    lines = [
        f"watcher pid        {pid} ({'alive' if alive else 'DEAD'})",
        f"revision           {held.get('revision', '?')}",
        f"started            {held.get('started', '?')}",
        f"last heartbeat     {held.get('heartbeat') or 'never'}"
        + (f"  ({age:.0f}s ago)" if age is not None else ""),
        f"current game       {'none' if game is None else game}",
    ]
    if not alive:
        lines.append("verdict            DEAD - a new watcher may take this lease over")
        return False, lines
    if age is None:
        lines.append("verdict            UNKNOWN - alive, but this build records no heartbeat")
        return False, lines
    if age > STALE_HEARTBEAT_SECONDS:
        lines.append(
            f"verdict            UNHEALTHY - alive but silent for {age:.0f}s "
            f"(> {STALE_HEARTBEAT_SECONDS:.0f}s). No automatic takeover; investigate by hand."
        )
        return False, lines
    lines.append("verdict            HEALTHY")
    return True, lines


def scheduled_at(game: dict) -> datetime | None:
    """One schedule row's start time, or None when the row cannot be used.

    A single malformed row must not be able to end the watch loop. The outer
    guard would catch it, but skipping just that row keeps every other game in
    the same poll.
    """
    try:
        return parse_start(game["start_time"])
    except (KeyError, TypeError, ValueError) as exc:
        logging.warning(
            "Skipping schedule row %r with an unusable start time (%s)",
            game.get("id"), exc,
        )
        return None


def should_retry_round(age: float, landed_stage: str | None) -> bool:
    """Is another attempt at this round both possible and an improvement?

    Two conditions. There has to be enough window left to decrypt, price and
    PUT -- game 44 stopped retrying at 41s with nineteen seconds still open --
    and nothing at or above the preliminary may already have landed. ``run_game``
    can raise after a successful preliminary (the high-exposure merge and the
    exclusion plan sit outside its try blocks), and a retry builds a fresh
    submitter, so without the second condition a retry could republish the
    insurance floor over a landed preliminary.
    """
    if WINDOW_SECONDS - age <= RETRY_MIN_REMAINING:
        return False
    return STAGE_STRENGTH.get(landed_stage or "", 0) < STAGE_STRENGTH["prelim"]


def watch(do_submit: bool, poll_seconds: float) -> None:
    acquire_watcher_lease()
    atexit.register(release_watcher_lease)
    processed: set[int] = set()
    landed: dict[int, str] = {}
    last_future_id: int | None = None
    warmed_for: int | None = None
    logging.info(
        "Watching schedule; submission=%s revision=%s pid=%d",
        do_submit, code_revision(), os.getpid(),
    )
    games: list[dict] | None = None
    last_poll: PollTiming | None = None

    def poll() -> None:
        nonlocal games, last_future_id, warmed_for, last_poll
        now = datetime.now(timezone.utc)
        if games is None:
            try:
                rows = [g for g in list_games() if scheduled_at(g) is not None]
                games = sorted(rows, key=lambda game: parse_start(game["start_time"]))
                logging.info("Cached schedule for %d games", len(games))
            except Exception as exc:
                logging.warning("Schedule fetch failed (%s); retrying in %.1fs", exc, poll_seconds)
                return
        # The API accepts submissions for exactly one minute. Never burn model
        # time retrying historical games after a watcher restart.
        eligible = []
        for game in games:
            start = scheduled_at(game)
            if start is None or int(game["id"]) == 0 or int(game["id"]) in processed:
                continue
            if 0 <= (now - start).total_seconds() < 55:
                eligible.append((int(game["id"]), start))
        for game_id, start in eligible:
            processed.add(game_id)
            # Measure the window from the game's own start, not from now: the
            # poll loop can already have burned a couple of seconds.
            age = (datetime.now(timezone.utc) - start).total_seconds()
            # The single most diagnostic number in a slow round: how much of the
            # window was gone before the round even began. Game 65 spent 48.6 of
            # its 49.0 seconds here, and nothing in the log could show it. The
            # preceding poll's decomposition rides along so a late round also
            # carries the reason the loop was late.
            timing = RoundTiming(game_id=game_id, detect_latency_ms=age * 1000.0)
            timing.adopt(last_poll)
            if age > POLL_STALL_FLOOR:
                logging.warning(
                    "Game %s detected %.1fs after it opened; prior poll %s",
                    game_id, age, last_poll.describe() if last_poll else "(none)",
                )
            touch_watcher_lease(current_game=game_id)
            try:
                run_game(game_id, do_submit, started=time.monotonic() - age,
                         landed=landed, timing=timing)
            except (KeyboardInterrupt, SystemExit):
                raise
            except Exception:
                logging.exception("Game %s failed", game_id)
                age_now = (datetime.now(timezone.utc) - start).total_seconds()
                if should_retry_round(age_now, landed.get(game_id)):
                    logging.info("Game %s will be retried; %.1fs of window remains",
                                 game_id, WINDOW_SECONDS - age_now)
                    processed.discard(game_id)
                else:
                    logging.warning(
                        "Game %s will not be retried (%.1fs of window left, strongest "
                        "landed generation %s)",
                        game_id, WINDOW_SECONDS - age_now, landed.get(game_id) or "none",
                    )
            finally:
                touch_watcher_lease(current_game=None)
        upcoming = ((game, scheduled_at(game)) for game in games)
        future = next(((g, s) for g, s in upcoming if s is not None and s > now), None)
        if future is not None:
            game, start = future
            if int(game["id"]) != last_future_id:
                logging.info("Next game %s at %s", game["id"], game["start_time"])
                last_future_id = int(game["id"])
            seconds_away = (start - now).total_seconds()
            if WARMUP_WINDOW[0] <= seconds_away <= WARMUP_WINDOW[1] and warmed_for != int(game["id"]):
                # The key fetch is what game 44 could not complete, so the
                # QuantCo host is resolved here too. Only a *successful* model
                # warm-up counts: the whole point is to fail early enough to try
                # again, so a failure must leave the round unwarmed and let the
                # next poll retry inside the window.
                warm_api_connection()
                if warm_model_connection():
                    warmed_for = int(game["id"])

    last_tick = time.monotonic()
    polls = 0
    worst = PollTiming()
    while True:
        tick = time.monotonic()
        # ``last_poll`` holds the previous iteration's components, so the gap
        # measured here is exactly what those components should add up to.
        if last_poll is not None:
            last_poll.poll_gap_ms = (tick - last_tick) * 1000.0
            allowed_ms = max(POLL_STALL_FLOOR, POLL_STALL_FACTOR * poll_seconds) * 1000.0
            if last_poll.poll_gap_ms > allowed_ms:
                logging.warning("Watcher poll stalled: %s", last_poll.describe())
            polls += 1
            for field in ("poll_gap_ms", "poll_work_ms", "heartbeat_write_ms",
                          "loop_sleep_actual_ms"):
                if getattr(last_poll, field) > getattr(worst, field):
                    setattr(worst, field, getattr(last_poll, field))
            worst.loop_sleep_requested_ms = last_poll.loop_sleep_requested_ms
            if polls % POLL_SUMMARY_EVERY == 0:
                logging.info("Poll health over %d polls, worst of each: %s",
                             POLL_SUMMARY_EVERY, worst.describe())
                worst = PollTiming()
        last_tick = tick

        current = PollTiming(loop_sleep_requested_ms=poll_seconds * 1000.0)
        mark = time.monotonic()
        try:
            poll()
        except (KeyboardInterrupt, SystemExit):
            # Process control stays with the operator and the supervisor.
            raise
        except Exception:
            # Nothing routine -- a malformed schedule row, a resolver failure, a
            # bug in one round -- may end the season. Games 49-58 were lost to a
            # watcher that stopped; the loop must outlive every ordinary fault.
            logging.exception("Watcher poll failed; the loop continues")
        current.poll_work_ms = _elapsed_ms(mark)

        mark = time.monotonic()
        touch_watcher_lease(current_game=None)
        current.heartbeat_write_ms = _elapsed_ms(mark)

        mark = time.monotonic()
        time.sleep(poll_seconds)
        current.loop_sleep_actual_ms = _elapsed_ms(mark)
        last_poll = current


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    bundle = sub.add_parser("setup-cases")
    bundle.add_argument("path", type=Path)
    sub.add_parser("schedule")
    run = sub.add_parser("run")
    run.add_argument("game_id", type=int)
    run.add_argument("--submit", action="store_true")
    local = sub.add_parser(
        "analyze-local",
        help="analyze an already extracted case without QuantCo API calls or submission",
    )
    local.add_argument("game_id", type=int)
    watcher = sub.add_parser("watch")
    watcher.add_argument("--submit", action="store_true")
    watcher.add_argument("--poll-seconds", type=float, default=2.0)
    watcher.add_argument(
        "--status", action="store_true",
        help="report watcher health from the lease file and exit without starting one",
    )
    args = parser.parse_args()
    setup_logging()
    if args.command == "setup-cases":
        extract_bundle(args.path.resolve())
    elif args.command == "schedule":
        for game in list_games():
            print(f"{game['id']:>3}  {game['start_time']}")
    elif args.command == "run":
        run_game(args.game_id, args.submit)
    elif args.command == "analyze-local":
        analyze_local_game(args.game_id)
    elif args.command == "watch":
        if args.status:
            healthy, lines = lease_report()
            for line in lines:
                print(line)
            raise SystemExit(0 if healthy else 1)
        watch(args.submit, args.poll_seconds)


if __name__ == "__main__":
    main()
