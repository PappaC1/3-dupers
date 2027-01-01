import re
from io import StringIO
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Combined Form Scorer", layout="wide")
st.title("Combined Form Scorer")
st.caption("Paste copied tables from Formgrids, Winning Form, and Computaform into separate boxes.")

SAMPLE_FG = """1 HIGHVELD STORM (3) MR 84 LBH 1.2
2 VAAL RUNNER (7) MR 81 LBH 2.4
3 KAROO BREEZE (1) MR 83 LBH 1.6
4 GOLD REEF (11) MR 78 LBH 3.8"""

SAMPLE_WF = """1 | HIGHVELD STORM | 92 | 1 | 2.8
2 | VAAL RUNNER | 86 | 3 | 5.5
3 | KAROO BREEZE | 90 | 2 | 3.6
4 | GOLD REEF | 80 | 4 | 11.0"""

SAMPLE_CF = """1\tHIGHVELD STORM\t94\t88
2\tVAAL RUNNER\t89\t85
3\tKAROO BREEZE\t91\t90
4\tGOLD REEF\t82\t79"""

SAMPLE_CSV = """jurisdiction,meeting,race_no,horse_no,horse,draw,fg_mr,fg_lbh_avg,wf_rating,wf_tip_rank,cf_rating,cf_speed,odds
SA,Turffontein,1,1,HIGHVELD STORM,3,84,1.2,92,1,94,88,2.8
SA,Turffontein,1,2,VAAL RUNNER,7,81,2.4,86,3,89,85,5.5
SA,Turffontein,1,3,KAROO BREEZE,1,83,1.6,90,2,91,90,3.6
SA,Turffontein,1,4,GOLD REEF,11,78,3.8,80,4,82,79,11.0"""

HEADER_ALIASES = {
    "horse_no": {"no", "#", "num", "card", "cloth", "runner"},
    "horse": {"horse", "name", "runner name"},
    "draw": {"dr", "draw", "bar", "barrier", "gate", "stall"},
    "fg_mr": {"mr", "merit", "or"},
    "fg_lbh_avg": {"lbh", "btn", "beaten", "avg lbh"},
    "wf_rating": {"wf", "wfr", "rating", "rtg", "figure"},
    "wf_tip_rank": {"tip", "rank", "sel", "selection", "pos"},
    "cf_rating": {"cf", "cfr", "rating", "rtg"},
    "cf_speed": {"spd", "speed", "sr", "pace"},
    "odds": {"odds", "sp", "fc", "forecast", "price", "dec"},
}

IGNORE_HEADERS = {
    "age", "sex", "a/s", "wt", "wgt", "weight", "kg", "lbs", "jockey",
    "trainer", "stable", "owner", "sire", "dam", "form", "runs", "eq",
    "equip", "headgear", "blinkers", "days", "dsr", "comment", "comments",
}

NOISE_TOKENS = {
    "MR", "LBH", "BTN", "WF", "WFR", "CF", "CFR", "SPD", "SPEED",
    "RTG", "RATING", "TIP", "DR", "DRAW", "ODDS", "SP", "FC", "KG",
    "B", "BL", "P", "CP", "V", "H", "T", "TT", "ES", "E",
}

NUMERIC_COLS = [
    "race_no",
    "horse_no",
    "draw",
    "fg_mr",
    "fg_lbh_avg",
    "wf_rating",
    "wf_tip_rank",
    "cf_rating",
    "cf_speed",
    "odds",
]

AGE_SEX_RE = re.compile(r"^\d{1,2}[BGCMFS]$", re.IGNORECASE)
FRAC_ODDS_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*[/\-]\s*(\d+(?:\.\d+)?)$")
NUM_RE = re.compile(r"^\d+(?:\.\d+)?$")
TOKEN_RE = re.compile(r"\d+(?:\.\d+)?\s*[/\-]\s*\d+(?:\.\d+)?|\(\d+\)|[A-Za-z0-9.']+")


def norm_horse(name: str) -> str:
    cleaned = re.sub(r"\([A-Za-z]{2,4}\)", " ", str(name).upper())
    cleaned = re.sub(r"[^A-Z0-9 ]+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def to_decimal_odds(token: str) -> float | None:
    t = token.strip()
    m = FRAC_ODDS_RE.match(t)
    if m:
        num, den = float(m.group(1)), float(m.group(2))
        return round(1.0 + (num / den), 2) if den > 0 else None
    if NUM_RE.match(t):
        return float(t)
    return None


def detect_header_map(line: str, fields: list[str]) -> dict[int, str] | None:
    if "\t" not in line and "|" not in line:
        return None
    cells = [re.sub(r"\s+", " ", c.strip().lower()) for c in re.split(r"[\t|]+", line)]
    col_map: dict[int, str] = {}
    allowed = {"horse_no", "horse", "draw", *fields}

    for idx, cell in enumerate(cells):
        if cell in IGNORE_HEADERS:
            continue
        for target, aliases in HEADER_ALIASES.items():
            if target in allowed and cell in aliases and target not in col_map.values():
                col_map[idx] = target
                break

    return col_map if ("horse" in col_map.values() and len(col_map) >= 2) else None


def parse_runner_line(
    line: str,
    fields: list[str] | None = None,
    header_map: dict[int, str] | None = None,
) -> dict | None:
    text = line.strip()
    if not text:
        return None

    # 1. Exact column mapping when the copied block included a table header row.
    if header_map and ("\t" in text or "|" in text):
        cells = [c.strip() for c in re.split(r"[\t|]+", text)]
        out: dict = {"horse_no": None, "draw": None, "nums": []}
        horse_raw = ""
        for idx, target in header_map.items():
            if idx >= len(cells):
                continue
            val = cells[idx]
            if target == "horse":
                horse_raw = val
            elif target == "horse_no" and NUM_RE.match(val):
                out["horse_no"] = int(float(val))
            elif target == "draw":
                m = re.search(r"\d+", val)
                out["draw"] = float(m.group(0)) if m else None
            elif target == "odds":
                out["odds"] = to_decimal_odds(val)
            else:
                m = re.search(r"\d+(?:\.\d+)?", val)
                out[target] = float(m.group(0)) if m else pd.NA
        if not horse_raw:
            return None
        out["horse_key"] = norm_horse(horse_raw)
        out["horse"] = horse_raw.upper()
        return out

    if re.match(r"^(no|horse|runner|#)\b", text, re.IGNORECASE):
        return None

    # 2. Headerless fallback: strip age/sex, carried weight (49.0–65.5), jockey/trainer, and headgear.
    if "\t" in text or "|" in text:
        raw_parts = [p.strip() for p in re.split(r"[\t|]+", text) if p.strip()]
    else:
        raw_parts = TOKEN_RE.findall(text)

    horse_no = None
    draw = None
    explicit: dict[str, float] = {}
    name_parts: list[str] = []
    numbers: list[float] = []
    started_name = False
    finished_name = False
    pending_label: str | None = None

    for tok in raw_parts:
        paren = re.fullmatch(r"\((\d+)\)", tok)
        if paren and draw is None:
            draw = float(paren.group(1))
            if started_name:
                finished_name = True
            continue

        if AGE_SEX_RE.match(tok):
            if started_name:
                finished_name = True
            continue

        frac = FRAC_ODDS_RE.match(tok)
        if frac:
            dec = to_decimal_odds(tok)
            if dec is not None:
                explicit["odds"] = dec
            if started_name:
                finished_name = True
            continue

        upper = tok.upper().strip(".,:")
        if upper in NOISE_TOKENS:
            if upper == "MR":
                pending_label = "fg_mr"
            elif upper in {"LBH", "BTN"}:
                pending_label = "fg_lbh_avg"
            elif upper in {"SPD", "SPEED"}:
                pending_label = "cf_speed"
            elif upper == "TIP":
                pending_label = "wf_tip_rank"
            elif upper in {"ODDS", "SP", "FC"}:
                pending_label = "odds"
            if started_name:
                finished_name = True
            continue

        if NUM_RE.match(tok):
            val = float(tok)
            if not started_name and horse_no is None:
                horse_no = int(val)
                continue

            if started_name:
                finished_name = True

            if pending_label:
                explicit[pending_label] = val
                pending_label = None
                continue

            # Ignore typical flat carried weights formatted with a decimal (e.g. 58.0, 54.5, 60.0).
            if "." in tok and 49.0 <= val <= 65.5 and tok.endswith((".0", ".5")):
                continue

            numbers.append(val)
            continue

        if re.search(r"[A-Za-z]", tok):
            if started_name and not finished_name and not numbers and not explicit and draw is None:
                name_parts.append(tok.strip(".,:"))
            elif not started_name:
                name_parts.append(tok.strip(".,:"))
                started_name = True
            else:
                finished_name = True

    horse = " ".join(name_parts).strip()
    if not horse:
        return None

    result: dict = {
        "horse_key": norm_horse(horse),
        "horse": horse.upper(),
        "horse_no": horse_no,
        "draw": draw,
        "nums": numbers,
    }
    result.update(explicit)

    if fields:
        remaining = [f for f in fields if f not in result]
        for idx, col in enumerate(remaining):
            result[col] = numbers[idx] if idx < len(numbers) else pd.NA

    return result


def parse_source_block(text: str, fields: list[str], allow_draw: bool = False) -> pd.DataFrame:
    rows = []
    header_map: dict[int, str] | None = None

    for line in text.splitlines():
        detected = detect_header_map(line, fields)
        if detected:
            header_map = detected
            continue

        parsed = parse_runner_line(line, fields=fields, header_map=header_map)
        if not parsed:
            continue

        row = {
            "horse_key": parsed["horse_key"],
            "horse": parsed["horse"],
            "horse_no": parsed["horse_no"],
        }
        if allow_draw or parsed.get("draw") is not None:
            row["draw"] = parsed.get("draw")
        for col in fields:
            row[col] = parsed.get(col, pd.NA)
        rows.append(row)

    return pd.DataFrame(rows)


def combine_raw_boxes(
    jur: str,
    meeting: str,
    race_no: int,
    fg_text: str,
    wf_text: str,
    cf_text: str,
) -> pd.DataFrame:
    fg_df = parse_source_block(fg_text, ["fg_mr", "fg_lbh_avg"], allow_draw=True)
    wf_df = parse_source_block(wf_text, ["wf_rating", "wf_tip_rank", "odds"])
    cf_df = parse_source_block(cf_text, ["cf_rating", "cf_speed"])

    blocks = [df for df in (fg_df, wf_df, cf_df) if not df.empty]
    if not blocks:
        return pd.DataFrame()

    merged = blocks[0].copy()
    for nxt in blocks[1:]:
        merged = pd.merge(merged, nxt, on="horse_key", how="outer", suffixes=("", "_new"))
        for col in ("horse", "horse_no", "draw"):
            new_col = f"{col}_new"
            if new_col in merged.columns:
