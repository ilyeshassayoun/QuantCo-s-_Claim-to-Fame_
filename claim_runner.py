"""QuantCo Claim-to-Fame automated round runner.

Safe defaults: analysis is local/API-backed, but a submission is only sent when
--submit is explicitly supplied.
"""

from __future__ import annotations

import argparse
import atexit
import base64
import io
import json
import logging
import math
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
import historical_retrieval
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
    charge_price: float = Field(ge=0)
    acceptance_limit: float = Field(ge=0)

    @model_validator(mode="after")
    def enforce_safe_values(self) -> "LineDecision":
        # The conservative value is defined as a lower estimate.  Do not let a
        # reversed pair silently become an upward-only pricing error.
        self.conservative_fair_gross = min(
            self.conservative_fair_gross, self.estimated_fair_gross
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


COVERAGE_REVIEW_INSTRUCTIONS = """You are the skeptical coverage auditor for a timed insurance-pricing game.
The first analysis has already been submitted. Review ONLY the listed invoice lines that it priced at zero with low confidence.

The most dangerous error is inventing a link between a narrative-mentioned exclusion and a generic invoice line. Do not assume unrelated or duplicate work must appear on the invoice. A generic labour, material, vehicle, attendance, or trade line remains part of the documented covered repair unless its own wording, trade, quantity, location, chronology, or other concrete evidence ties it to excluded work.

Keep zero only when the line itself is clearly unrelated, excluded, duplicated, administrative/catering, or unsupported. If a line plausibly belongs to the covered repair and there is no concrete contrary evidence, mark it covered or uncertain and related, then estimate a reasonable gross market total. Use the invoice quantity and unit honestly; distinguish repeated/measured units from bundle descriptors. The conservative estimate is a lower plausible value and must not exceed the central estimate.

Return exactly one decision for every requested index and no other indices. Set charge_price and acceptance_limit to zero; the runner derives them after review. Confidence describes confidence in this audit decision. Do not reconsider any unlisted line."""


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


INSTRUCTIONS = """You are an elite German/European property and motor insurance claims expert and repair-cost estimator.
Analyze the policy, reported damage, invoice without prices, and evidence. Return exactly one decision per invoice line, preserving its printed line index/order.
The hidden threshold t is the maximum reasonable GROSS TOTAL for the COMPLETE PRICED SCOPE OF THE LINE including VAT, and is zero for excluded or unrelated work.
Use realistic 2026 regional market pricing. Check coverage, causality, necessity, quantities, labor, materials, VAT, duplicates, upgrades, pre-existing damage, depreciation, and repair-vs-replace. Before pricing a quantity-bearing line, classify its quantity semantics. Multiply quantity by a realistic gross unit rate for genuinely repeated homogeneous units or measurements such as hours, m2, metres, devices, or explicitly repeated tasks. An invoice may instead use an arbitrary "pcs" count on a single bundled service, recovery event, combined repair, delivery, or flat-rate scope; in that situation estimate the described bundle once and do NOT mechanically multiply the count. Resolve ambiguity from the singular/plural wording, narrative, physical evidence, neighbouring lines, and whether multiplication would double-count components. Never replace a clearly large measured quantity with a generic flat-rate guess. Price an equivalent ordinary replacement, never a premium upgrade or an unsupported round-number retail guess. Use exact product/model evidence when present.
For covered/related lines, estimated_fair_gross is your best estimate of t and conservative_fair_gross is a defensible lower estimate. The program derives charge and acceptance limit deterministically, so set their schema fields to zero and spend your effort on accurate coverage and gross estimates.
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


def price_lines(analysis: "CaseAnalysis") -> None:
    for line in analysis.lines:
        if line.coverage == "excluded" or not line.related:
            line.charge_price = MIN_CHARGE
            line.acceptance_limit = 0.0
            continue
        central = line.estimated_fair_gross
        line.charge_price = round(CHARGE_FRACTION * central, 2)
        line.acceptance_limit = round(LIMIT_FRACTION * central, 2)


def analyze_case(
    game_id: int,
    case_dir: Path,
    *,
    use_images: bool = True,
    effort: str | None = None,
    timeout: float = 50.0,
    stage: str = "analysis",
    extra_context: str | None = None,
) -> CaseAnalysis:
    _, openai_key = credentials(require_openai=True)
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
    client = OpenAI(api_key=openai_key, timeout=timeout, max_retries=0)
    model = os.getenv("OPENAI_MODEL", "gpt-5-mini")
    response = client.responses.create(
        model=model,
        instructions=INSTRUCTIONS,
        input=[{"role": "user", "content": content}],
        text={"format": {"type": "json_schema", "name": "case_analysis", "strict": True, "schema": CaseAnalysis.model_json_schema()}},
        reasoning={"effort": effort or os.getenv("OPENAI_EFFORT", "low")},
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
    suffix = "" if stage == "analysis" else f"_{stage}"
    (ARTIFACTS / f"game_{game_id:02d}_analysis{suffix}.json").write_text(
        analysis.model_dump_json(indent=2), encoding="utf-8"
    )
    return analysis


LOW_CONFIDENCE_ZERO = 0.35
REVIEW_RESCUE_CONFIDENCE = 0.60
MAX_COVERAGE_REVIEW_LINES = 6


def coverage_review_candidates(analysis: CaseAnalysis) -> list[LineDecision]:
    """Return only weakly supported zero decisions worth a second look."""
    return [
        line for line in analysis.lines
        if line.confidence < LOW_CONFIDENCE_ZERO
        and (line.coverage == "excluded" or not line.related)
        and line.acceptance_limit == 0
    ]


def merge_coverage_review(
    preliminary: CaseAnalysis,
    review: CaseAnalysis,
    candidate_indices: set[int],
) -> tuple[CaseAnalysis, list[int]]:
    """Apply only high-confidence rescues; a review can never erase a live price."""
    merged = preliminary.model_copy(deep=True)
    positions = {line.index: position for position, line in enumerate(merged.lines)}
    rescued: list[int] = []
    seen: set[int] = set()
    for line in review.lines:
        if line.index in seen:
            raise RuntimeError(f"Coverage review returned duplicate line {line.index}")
        seen.add(line.index)
        if line.index not in candidate_indices or line.index not in positions:
            continue
        if (
            line.coverage != "covered"
            or not line.related
            or line.confidence < REVIEW_RESCUE_CONFIDENCE
            or line.estimated_fair_gross <= 0
            or line.conservative_fair_gross <= 0
        ):
            continue
        merged.lines[positions[line.index]] = line
        rescued.append(line.index)
    price_lines(merged)
    return merged, sorted(rescued)


def review_low_confidence_zeros(
    game_id: int,
    case_dir: Path,
    preliminary: CaseAnalysis,
    *,
    timeout: float,
) -> tuple[CaseAnalysis, list[int]]:
    """Run a text-only audit of suspicious 0/0 lines and merge safe rescues."""
    printed = set(invoice_indices(case_dir))
    candidates = [
        line for line in coverage_review_candidates(preliminary)
        if line.index in printed
    ][:MAX_COVERAGE_REVIEW_LINES]
    if not candidates:
        return preliminary, []

    requested = [line.index for line in candidates]
    prompt = text_context(case_dir)
    prompt += (
        "\n\nLOW-CONFIDENCE ZERO DECISIONS TO AUDIT:\n"
        + json.dumps([line.model_dump() for line in candidates], indent=2)
        + f"\n\nReview exactly these invoice indices: {requested}."
    )
    _, openai_key = credentials(require_openai=True)
    client = OpenAI(api_key=openai_key, timeout=timeout, max_retries=0)
    response = client.responses.create(
        model=os.getenv("OPENAI_MODEL", "gpt-5-mini"),
        instructions=INSTRUCTIONS + "\n\nSECOND-PASS ROLE:\n" + COVERAGE_REVIEW_INSTRUCTIONS,
        input=prompt,
        text={"format": {"type": "json_schema", "name": "coverage_review", "strict": True, "schema": CaseAnalysis.model_json_schema()}},
        reasoning={"effort": "low"},
        max_output_tokens=2000,
        store=False,
    )
    review = CaseAnalysis.model_validate_json(response.output_text)
    returned = [line.index for line in review.lines]
    if sorted(returned) != sorted(requested) or len(returned) != len(set(returned)):
        raise RuntimeError(
            f"Coverage review index mismatch: requested {requested}, returned {returned}"
        )
    merged, rescued = merge_coverage_review(preliminary, review, set(requested))
    ARTIFACTS.mkdir(exist_ok=True)
    (ARTIFACTS / f"game_{game_id:02d}_analysis_coverage_review.json").write_text(
        review.model_dump_json(indent=2), encoding="utf-8"
    )
    (ARTIFACTS / f"game_{game_id:02d}_analysis_reviewed.json").write_text(
        merged.model_dump_json(indent=2), encoding="utf-8"
    )
    return merged, rescued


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


def submit(game_id: int, payload: list[dict]) -> list[dict]:
    with api_session() as session:
        result = checked(session.put(f"{BASE_URL}/api/games/{game_id}/submissions", json=payload, timeout=8), "submit")
    if len(result) != len(payload):
        raise RuntimeError(f"Submission confirmation count mismatch: sent {len(payload)}, received {len(result)}")
    return result


def save_submission_artifact(game_id: int, stage: str, payload: list[dict], elapsed: float) -> None:
    """Preserve the exact live payload separately from repeatable analyses."""
    ARTIFACTS.mkdir(exist_ok=True)
    record = {
        "game_id": game_id,
        "stage": stage,
        "submitted_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(elapsed, 3),
        "model": os.getenv("OPENAI_MODEL", "gpt-5-mini"),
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
ENABLE_COVERAGE_REVIEW = os.getenv("ENABLE_COVERAGE_REVIEW", "true").lower() in {"1", "true", "yes"}
ENABLE_REFINEMENT = os.getenv("ENABLE_REFINEMENT", "false").lower() in {"1", "true", "yes"}


def run_game(game_id: int, do_submit: bool, started: float | None = None) -> None:
    started = time.monotonic() if started is None else started
    elapsed = lambda: time.monotonic() - started

    case_dir = extract_case(game_id, get_key(game_id))
    printed = invoice_indices(case_dir)

    # Insurance against losing the round outright. Game 28 was lost this way: 24s
    # of pre-model latency left only a 30s model budget, the call timed out, and
    # nothing at all was submitted. A missing submission is not neutral - every
    # acceptance limit defaults to zero, so we wrongly reject every fair charge in
    # the field and pay the 1.5x penalty on each.
    #
    # This payload needs no model call, so it lands within a second of the game
    # opening, and it is never worse than submitting nothing: identical zero
    # limits, but a floor charge that can only earn. Any later stage replaces it.
    if printed and do_submit:
        try:
            insurance = [
                {"index": index, "charge_price": MIN_CHARGE, "acceptance_limit": 0.0}
                for index in printed
            ]
            validate_payload(insurance, printed)
            submit(game_id, insurance)
            save_submission_artifact(game_id, "insurance", insurance, elapsed())
            logging.info("INSURANCE game %d: %d lines at %.1fs", game_id, len(insurance), elapsed())
        except Exception:
            logging.exception("Insurance submission failed for game %d; continuing", game_id)

    # The preliminary gets nearly the whole window. A 29-line invoice needs ~38s
    # even text-only, and a preliminary that times out means no submission at all,
    # which is far worse than never refining.
    budget = min(PRELIM_CAP, WINDOW_SECONDS - elapsed() - SUBMIT_RESERVE)
    if budget <= 1:
        raise RuntimeError(f"Only {budget:.1f}s of model budget remains; cannot make a safe submission")
    # Small and medium cases have ample headroom and benefit from the now
    # photo-first image selection. Game 24's 11-line text-only call took 20.7s,
    # leaving enough room for one low-detail photo; larger cases retain the
    # proven fast text-only path.
    try:
        preliminary = analyze_case(
            game_id, case_dir, use_images=len(printed) <= 15, effort="low",
            timeout=budget, stage="prelim",
        )
    except Exception:
        # The model is gone for this round. Rather than leave the flat insurance
        # floor standing, price what we can from comparable settled lines: over
        # the last 15 rounds that earns 231k against the floor's 104k, and it
        # never touches the acceptance limit, so reviewer cost is unchanged.
        logging.exception("Preliminary analysis failed for game %d; pricing from retrieval", game_id)
        if do_submit:
            submit_retrieval_fallback(game_id, case_dir, printed, elapsed())
        return
    payload = payload_for(preliminary, printed)
    validate_payload(payload, printed)
    if do_submit:
        submit(game_id, payload)
        save_submission_artifact(game_id, "prelim", payload, elapsed())
        logging.info("PRELIMINARY game %d: %d lines at %.1fs", game_id, len(payload), elapsed())
    else:
        print(json.dumps(payload, indent=2))
        logging.warning("DRY RUN: preliminary for game %d not submitted", game_id)

    candidates = coverage_review_candidates(preliminary)
    remaining = WINDOW_SECONDS - elapsed()
    if ENABLE_COVERAGE_REVIEW and candidates and remaining >= COVERAGE_REVIEW_MIN_REMAINING:
        try:
            reviewed, rescued = review_low_confidence_zeros(
                game_id,
                case_dir,
                preliminary,
                timeout=min(COVERAGE_REVIEW_CAP, remaining - SUBMIT_RESERVE),
            )
            if rescued:
                reviewed_payload = payload_for(reviewed, printed)
                validate_payload(reviewed_payload, printed)
                if WINDOW_SECONDS - elapsed() < SUBMIT_RESERVE / 2:
                    logging.warning(
                        "Coverage review rescued %s but finished too late (%.1fs); preliminary stands",
                        rescued,
                        elapsed(),
                    )
                elif do_submit:
                    submit(game_id, reviewed_payload)
                    save_submission_artifact(game_id, "coverage_review", reviewed_payload, elapsed())
                    logging.info(
                        "COVERAGE REVIEW game %d rescued lines %s at %.1fs",
                        game_id,
                        rescued,
                        elapsed(),
                    )
                else:
                    print(json.dumps(reviewed_payload, indent=2))
                    logging.warning("DRY RUN: coverage review rescued lines %s", rescued)
            else:
                logging.info("Coverage review confirmed all low-confidence zero lines")
        except Exception:
            logging.exception("Coverage review failed for game %d; preliminary stands", game_id)
    elif candidates:
        logging.info(
            "Skipping coverage review for lines %s: enabled=%s, only %.1fs left",
            [line.index for line in candidates],
            ENABLE_COVERAGE_REVIEW,
            remaining,
        )

    if not ENABLE_REFINEMENT:
        logging.info("Refinement disabled pending evidence of out-of-sample benefit")
        return

    remaining = WINDOW_SECONDS - elapsed()
    if remaining < REFINE_MIN_REMAINING:
        logging.info("Skipping refinement: only %.1fs left", remaining)
        return
    try:
        refined = analyze_case(
            game_id, case_dir, use_images=True, effort="low",
            timeout=remaining - SUBMIT_RESERVE, stage="refined",
        )
        better = payload_for(refined, printed)
        validate_payload(better, printed)
        if WINDOW_SECONDS - elapsed() < SUBMIT_RESERVE / 2:
            logging.warning("Refinement finished too late (%.1fs); keeping preliminary", elapsed())
            return
        if do_submit:
            submit(game_id, better)
            save_submission_artifact(game_id, "refined", better, elapsed())
            logging.info("REFINED game %d: %d lines at %.1fs", game_id, len(better), elapsed())
        else:
            print(json.dumps(better, indent=2))
            logging.warning("DRY RUN: refinement for game %d not submitted", game_id)
    except Exception:
        logging.exception("Refinement failed for game %d; preliminary stands", game_id)


def retrieval_prices(case_dir: Path, printed: list[int],
                     min_similarity: float = 0.15) -> dict[int, float]:
    """Price every line from comparable settled lines, with no model call.

    Used only when the estimator fails. The charge is the median threshold the
    nearest historical matches imply; a line with no confident match keeps the
    flat floor. Building the index parses the completed cases and takes about a
    tenth of a second, so it is affordable inside the submission window.
    """
    import categories as categories_module
    import invoice_lines as invoice_module
    import line_index

    index = line_index.Index(line_index.build())
    parsed = invoice_module.parse(case_dir)
    prices: dict[int, float] = {}
    for position in printed:
        line = parsed.get(position)
        description = line.description if line else ""
        unit = line.unit if line else ""
        quantity = (line.quantity if line and line.quantity else 1.0) or 1.0
        if categories_module.quantity_kind(unit) not in {"measured_area_length", "measured_time"}:
            quantity = 1.0
        result = index.query(description, unit=unit)
        quantiles = result.rate_quantiles(probs=(0.5,))
        if not quantiles or result.similarity < min_similarity:
            prices[position] = MIN_CHARGE
            continue
        prices[position] = max(MIN_CHARGE, round(quantiles[0] * quantity, 2))
    return prices


def submit_retrieval_fallback(game_id: int, case_dir: Path, printed: list[int],
                              elapsed: float) -> None:
    """Replace the insurance payload with retrieval-priced charges."""
    if not printed:
        logging.warning("No printed lines; the insurance payload stands")
        return
    try:
        prices = retrieval_prices(case_dir, printed)
        payload = [
            {"index": position, "charge_price": prices[position], "acceptance_limit": 0.0}
            for position in printed
        ]
        validate_payload(payload, printed)
        submit(game_id, payload)
        save_submission_artifact(game_id, "retrieval", payload, elapsed)
        logging.info("RETRIEVAL FALLBACK game %d: %d lines at %.1fs", game_id, len(payload), elapsed)
    except Exception:
        logging.exception("Retrieval fallback failed for game %d; insurance payload stands", game_id)


def parse_start(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


WATCHER_LOCK = LOGS / "watcher.lock"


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
        return f"{head}{'+dirty' if dirty else ''}" if head else "unknown"
    except Exception:
        return "unknown"


def _process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def acquire_watcher_lease() -> None:
    """Refuse to start a second watcher.

    Two watchers raced on game 28: both decrypted the same case into the same
    directory and called the model together, the budget collapsed, and the round
    was lost. They are also a silent strategy bug, because the last PUT wins and
    the two processes can be running different code.
    """
    LOGS.mkdir(exist_ok=True)
    if WATCHER_LOCK.exists():
        try:
            held = json.loads(WATCHER_LOCK.read_text())
        except Exception:
            held = {}
        pid = int(held.get("pid", 0))
        if pid and pid != os.getpid() and _process_alive(pid):
            raise RuntimeError(
                f"A watcher is already running (pid {pid}, revision "
                f"{held.get('revision', '?')}, started {held.get('started', '?')}). "
                "Stop it before starting another, or delete logs/watcher.lock if it is stale."
            )
        logging.warning("Taking over a stale watcher lease from pid %s", pid or "?")
    WATCHER_LOCK.write_text(json.dumps({
        "pid": os.getpid(),
        "revision": code_revision(),
        "started": datetime.now(timezone.utc).isoformat(),
    }, indent=2), encoding="utf-8")


def release_watcher_lease() -> None:
    try:
        if WATCHER_LOCK.exists() and json.loads(WATCHER_LOCK.read_text()).get("pid") == os.getpid():
            WATCHER_LOCK.unlink()
    except Exception:
        logging.warning("Could not release the watcher lease", exc_info=True)


def watch(do_submit: bool, poll_seconds: float) -> None:
    acquire_watcher_lease()
    atexit.register(release_watcher_lease)
    processed: set[int] = set()
    last_future_id: int | None = None
    logging.info(
        "Watching schedule; submission=%s revision=%s pid=%d",
        do_submit, code_revision(), os.getpid(),
    )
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
            # Measure the window from the game's own start, not from now: the
            # poll loop can already have burned a couple of seconds.
            age = (datetime.now(timezone.utc) - parse_start(game["start_time"])).total_seconds()
            try:
                run_game(game_id, do_submit, started=time.monotonic() - age)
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
