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
                merged[col] = merged[col].combine_first(merged[new_col])
                merged = merged.drop(columns=[new_col])

    merged["jurisdiction"] = jur.strip() or "SA"
    merged["meeting"] = meeting.strip() or "Meeting"
    merged["race_no"] = int(race_no)
    return merged

def min_max(series: pd.Series, higher_is_better: bool = True) -> pd.Series:
    vals = pd.to_numeric(series, errors="coerce")
    if vals.notna().sum() == 0:
        return pd.Series(50.0, index=series.index)
    lo, hi = vals.min(), vals.max()
    if hi == lo:
        return pd.Series(50.0, index=series.index)
    scaled = (vals - lo) / (hi - lo) * 100.0
    if not higher_is_better:
        scaled = 100.0 - scaled
    return scaled.fillna(50.0)


def score_race(group: pd.DataFrame, w_fg: float, w_wf: float, w_cf: float, w_draw: float) -> pd.DataFrame:
    g = group.copy()
    g["fg_score"] = 0.6 * min_max(g["fg_mr"], True) + 0.4 * min_max(g["fg_lbh_avg"], False)
    g["wf_score"] = 0.65 * min_max(g["wf_rating"], True) + 0.35 * min_max(g["wf_tip_rank"], False)
    g["cf_score"] = 0.6 * min_max(g["cf_rating"], True) + 0.4 * min_max(g["cf_speed"], True)
    g["draw_score"] = min_max(g["draw"], False)

    total_w = max(w_fg + w_wf + w_cf + w_draw, 0.0001)
    g["consensus"] = (
        w_fg * g["fg_score"]
        + w_wf * g["wf_score"]
        + w_cf * g["cf_score"]
        + w_draw * g["draw_score"]
    ) / total_w

    odds = pd.to_numeric(g["odds"], errors="coerce")
    g["implied_pct"] = (100.0 / odds).where(odds > 0)
    g = g.sort_values("consensus", ascending=False).reset_index(drop=True)
    g["rank"] = g.index + 1
    return g


def race_points(finish_pos: int, field_size: int, win_sp: float) -> float:
    if finish_pos <= 0:
        return 0.0
    pos = min(max(finish_pos, 1), field_size)
    base = float(field_size - pos + 1)
    return base + (win_sp if pos == 1 else 0.0)


with st.sidebar:
    st.header("Source Weights")
    w_fg = st.slider("Formgrids (MR + LBH)", 0.0, 5.0, 1.5, 0.1)
    w_wf = st.slider("Winning Form (Rating + Tip)", 0.0, 5.0, 1.5, 0.1)
    w_cf = st.slider("Computaform (Rating + Speed)", 0.0, 5.0, 1.5, 0.1)
    w_draw = st.slider("Low Draw Bonus", 0.0, 2.0, 0.3, 0.1)

input_mode = st.radio(
    "Card input",
    ["Three raw boxes", "Paste CSV text", "Upload CSV file"],
    horizontal=True,
)
raw_df = None

if input_mode == "Three raw boxes":
    m1, m2, m3 = st.columns([1, 2, 1])
    jur = m1.selectbox("Region", ["SA", "HK", "UK"])
    meeting = m2.text_input("Meeting", value="Turffontein")
    race_no = m3.number_input("Race #", min_value=1, max_value=20, value=1, step=1)

    c1, c2, c3 = st.columns(3)
    with c1:
        fg_box = st.text_area(
            "Formgrids (No, Horse, (Draw), MR, LBH)",
            value=SAMPLE_FG,
            height=170,
        )
    with c2:
        wf_box = st.text_area(
            "Winning Form (No, Horse, Rating, Tip, Odds)",
            value=SAMPLE_WF,
            height=170,
        )
    with c3:
        cf_box = st.text_area(
            "Computaform (No, Horse, Rating, Speed)",
            value=SAMPLE_CF,
            height=170,
        )
    raw_df = combine_raw_boxes(jur, meeting, int(race_no), fg_box, wf_box, cf_box)
elif input_mode == "Paste CSV text":
    pasted = st.text_area("Paste combined CSV rows", value=SAMPLE_CSV, height=190)
    if pasted.strip():
        raw_df = pd.read_csv(StringIO(pasted.strip()))
else:
    uploaded = st.file_uploader("Upload combined CSV", type=["csv"])
    raw_df = pd.read_csv(uploaded) if uploaded else pd.read_csv(StringIO(SAMPLE_CSV))

if raw_df is not None and not raw_df.empty:
    for col in NUMERIC_COLS:
        if col not in raw_df.columns:
            raw_df[col] = pd.NA
        raw_df[col] = pd.to_numeric(raw_df[col], errors="coerce")

    scored_races = [
        score_race(grp, w_fg, w_wf, w_cf, w_draw)
        for _, grp in raw_df.groupby(["jurisdiction", "meeting", "race_no"], sort=True)
    ]
    results = pd.concat(scored_races, ignore_index=True)

    st.subheader("Card Summary")
    for (jur, mtg, rno), grp in results.groupby(["jurisdiction", "meeting", "race_no"], sort=True):
        top1 = grp.iloc[0]
        top2 = grp.iloc[1] if len(grp) > 1 else None
        no1 = f"#{int(top1['horse_no'])} " if pd.notna(top1["horse_no"]) else ""
        no2 = f"#{int(top2['horse_no'])} " if top2 is not None and pd.notna(top2["horse_no"]) else ""
        backup = f" | Backup: {no2}{top2['horse']}" if top2 is not None else ""
        st.markdown(
            f"**{jur} · {mtg} R{int(rno)}** — Top Pick: **{no1}{top1['horse']}** "
            f"({top1['consensus']:.1f}){backup}"
        )

        show_cols = [
            "rank",
            "horse_no",
            "horse",
            "draw",
            "fg_score",
            "wf_score",
            "cf_score",
            "consensus",
            "odds",
            "implied_pct",
        ]
        st.dataframe(
            grp[show_cols].round(1),
            use_container_width=True,
            hide_index=True,
        )

    with st.expander("Check parsed runner merge"):
        check_cols = [
            "horse_no",
            "horse",
            "draw",
            "fg_mr",
            "fg_lbh_avg",
            "wf_rating",
            "wf_tip_rank",
            "cf_rating",
            "cf_speed",
            "odds",
        ]
        st.dataframe(results[check_cols], use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Multi-Race Points Simulator")
    st.caption(
        "Scores finishing position as (Field Size - Finish + 1), adds decimal SP bonus for winners, "
        "and falls back to the tote favourite (lowest odds) on scratchings."
    )

    sim_c1, sim_c2 = st.columns([2, 1])
    with sim_c1:
        mixed_races = st.multiselect(
            "Use Backup (#2) instead of Top Pick (#1) in selected races (Mixed strategy)",
            options=[
                f"{jur} · {mtg} R{int(rno)}"
                for (jur, mtg, rno), _ in results.groupby(["jurisdiction", "meeting", "race_no"], sort=True)
            ],
        )
    with sim_c2:
        runs = st.slider("Monte Carlo card runs (for expected points)", 200, 3000, 1000, 200)

    race_inputs = []
    for (jur, mtg, rno), grp in results.groupby(["jurisdiction", "meeting", "race_no"], sort=True):
        label = f"{jur} · {mtg} R{int(rno)}"
        top1 = grp.iloc[0]
        top2 = grp.iloc[1] if len(grp) > 1 else top1

        odds_vals = pd.to_numeric(grp["odds"], errors="coerce")
        fav_row = grp.loc[odds_vals.idxmin()] if odds_vals.notna().any() else top1
        field_default = max(len(grp), 8)

        with st.expander(f"{label} — #1 {top1['horse']} vs #2 {top2['horse']}", expanded=False):
            r1, r2, r3, r4 = st.columns(4)
            field_size = r1.number_input(
                "Field size",
                min_value=len(grp),
                max_value=24,
                value=field_default,
                key=f"fs_{label}",
            )
            fin_1 = r2.number_input(
                f"Actual finish: {top1['horse']} (0 = pending)",
                min_value=0,
                max_value=int(field_size),
                value=0,
                key=f"f1_{label}",
            )
            fin_2 = r3.number_input(
                f"Actual finish: {top2['horse']} (0 = pending)",
                min_value=0,
                max_value=int(field_size),
                value=0,
                key=f"f2_{label}",
            )
            sp_override = r4.number_input(
                "Winner SP (decimal)",
                min_value=1.01,
                max_value=200.0,
                value=float(top1["odds"]) if pd.notna(top1["odds"]) and top1["odds"] > 1 else 3.5,
                step=0.1,
                key=f"sp_{label}",
            )
            scr_1 = st.checkbox(
                f"Top Pick scratched (auto-replace with tote fav: {fav_row['horse']})",
                key=f"scr_{label}",
            )

        race_inputs.append(
            {
                "label": label,
                "grp": grp,
                "top1": fav_row if scr_1 else top1,
                "top2": top2,
                "field_size": int(field_size),
                "fin_1": int(fin_1),
                "fin_2": int(fin_2),
                "sp_override": float(sp_override),
                "use_backup_in_mixed": label in mixed_races,
            }
        )

    entered_rows = []
    tot_top1 = tot_top2 = tot_mixed = 0.0
    for item in race_inputs:
        sp1 = float(item["top1"]["odds"]) if pd.notna(item["top1"]["odds"]) else item["sp_override"]
        sp2 = float(item["top2"]["odds"]) if pd.notna(item["top2"]["odds"]) else item["sp_override"]
        p1 = race_points(item["fin_1"], item["field_size"], sp1 if item["fin_1"] == 1 else item["sp_override"])
        p2 = race_points(item["fin_2"], item["field_size"], sp2 if item["fin_2"] == 1 else item["sp_override"])
        pm = p2 if item["use_backup_in_mixed"] else p1

        tot_top1 += p1
        tot_top2 += p2
        tot_mixed += pm
        entered_rows.append(
            {
                "Race": item["label"],
                "Top Pick": item["top1"]["horse"],
                "Top Pick Pts": round(p1, 2),
                "Backup": item["top2"]["horse"],
                "Backup Pts": round(p2, 2),
                "Mixed Pick": "Backup" if item["use_backup_in_mixed"] else "Top Pick",
                "Mixed Pts": round(pm, 2),
            }
        )

    st.dataframe(pd.DataFrame(entered_rows), use_container_width=True, hide_index=True)

    rng = np.random.default_rng(42)
    sim_totals = {
        "Top Pick (#1)": np.zeros(runs),
        "Backup (#2)": np.zeros(runs),
        "Mixed Card": np.zeros(runs),
    }

    for item in race_inputs:
        grp = item["grp"]
        fs = item["field_size"]
        scores = grp["consensus"].fillna(50.0).to_numpy(dtype=float)
        weights = np.exp((scores - scores.max()) / 12.0)
        probs = weights / weights.sum()

        idx1 = int(grp.index.get_loc(item["top1"].name))
        idx2 = int(grp.index.get_loc(item["top2"].name))
        sp1 = float(item["top1"]["odds"]) if pd.notna(item["top1"]["odds"]) else item["sp_override"]

        sp2 = float(item["top2"]["odds"]) if pd.notna(item["top2"]["odds"]) else item["sp_override"]

        for r in range(runs):
            order = rng.choice(len(grp), size=len(grp), replace=False, p=probs)
            pos1 = int(np.where(order == idx1)[0][0]) + 1
            pos2 = int(np.where(order == idx2)[0][0]) + 1
            pts1 = race_points(pos1, fs, sp1)
            pts2 = race_points(pos2, fs, sp2)
            sim_totals["Top Pick (#1)"][r] += pts1
            sim_totals["Backup (#2)"][r] += pts2
            sim_totals["Mixed Card"][r] += pts2 if item["use_backup_in_mixed"] else pts1

    summary_df = pd.DataFrame(
        [
            {
                "Strategy": name,
                "Entered Pts": round(val, 2),
                "Expected Pts": round(float(sim_totals[name].mean()), 1),
                "90th Pct Upside": round(float(np.percentile(sim_totals[name], 90)), 1),
            }
            for name, val in [
                ("Top Pick (#1)", tot_top1),
                ("Backup (#2)", tot_top2),
                ("Mixed Card", tot_mixed),
            ]
        ]
    )
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

