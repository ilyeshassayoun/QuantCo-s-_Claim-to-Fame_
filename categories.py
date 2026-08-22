"""Coarse category tags for invoice lines.

Deliberately broad: with a few hundred observations, narrow categories would be
fitted to noise.  These groups are the ones the payoff actually separates --
fees and disposal behave nothing like drying work or high-value contents.
"""

from __future__ import annotations

import re

RULES = [
    ("fees_admin", r"admin|surcharge|express|freight|shipping|call.?out|travel|vehicle cost|"
                   r"processing|handling fee|catering|expense"),
    ("disposal", r"disposal|waste|skip|container transport|removal of debris|dispose"),
    ("drying", r"drying|dehumidif|dryer|moisture|leak detection|leak localis|leak localiz|"
               r"desiccant|air mover|borehole|cavity"),
    ("electronics", r"laptop|notebook|computer|tv\b|television|monitor|router|console|"
                    r"smartphone|phone|tablet|camera|amplifier|receiver|hi-?fi|speaker|"
                    r"vacuum|appliance|washing machine|dishwasher|fridge|freezer|oven|"
                    r"electronic|circuit|mainboard|display|screen"),
    ("high_value_contents", r"watch|jewel|ring\b|necklace|artwork|painting|antique|sculpture|"
                            r"collection|billiard|piano|designer"),
    ("labor", r"\bhrs?\b|hour|technician|skilled worker|labour|labor|fitter|assembly|"
              r"disassembly|installation|install\b|worker"),
    ("materials", r"laminate|parquet|skirting|til(?:e|ing)|plaster|paint|wallpaper|insulation|"
                  r"screed|flooring|floor covering|fleece|covering|panel|timber|profile"),
    ("contents", r"rug|carpet|furniture|table|chair|sofa|cupboard|wardrobe|bed\b|mattress|"
                 r"curtain|lamp|light|bicycle|bike\b|clothing|shoe"),
    ("upgrade", r"higher-output|larger|premium|upgrade|decorative|chosen for|optional|"
                r"appearance"),
    ("repair_trade", r"repair|replace|reinstate|restore|refinish|seal|weld|pipe|valve|"
                     r"cistern|plumb|electric|roof|window|door|lock"),
    ("cleaning", r"cleaning|clean\b|disinfect|sanitis|sanitiz"),
]


def classify(description: str) -> str:
    text = (description or "").lower()
    for name, pattern in RULES:
        if re.search(pattern, text):
            return name
    return "other"


def quantity_kind(unit: str) -> str:
    """Does the printed quantity multiply the work, or just count a bundle?"""
    u = (unit or "").lower()
    if re.search(r"m²|m2|qm|lfm|\bm\b|metre|meter", u):
        return "measured_area_length"
    if re.search(r"hrs?|hour|std", u):
        return "measured_time"
    if re.search(r"flat|pauschal|lump", u):
        return "flat_rate"
    if re.search(r"pcs|stk|piece|unit|each", u):
        return "count"
    return "unknown"
