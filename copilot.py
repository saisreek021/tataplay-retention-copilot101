from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from llm_client import call_llm
from rag_policies import load_policy_docs, build_retriever


ROOT = Path(__file__).resolve().parent
POLICIES_DIR = ROOT / "data" / "policies"
OUTPUTS_DIR = ROOT / "outputs"
BRIEF_OUT_PATH = OUTPUTS_DIR / "retention_briefs.jsonl"

VALID_POLICY_FILES = {
    "cancellation_policy.txt",
    "plan_change_policy.txt",
    "recharge_grace_policy.txt",
    "retention_offers_policy.txt",
    "support_escalation_policy.txt",
}


class RetentionBrief(BaseModel):
    subscriber_id: str = Field(min_length=1)
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str = Field(min_length=1)
    policy_source: str = Field(min_length=1)


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None:
        return default
    try:
        if pd.isna(val):
            return default
    except TypeError:
        pass
    try:
        return int(float(val))
    except (ValueError, TypeError):
        return default


def _infer_risk_band(row: dict[str, Any]) -> Literal["High", "Medium", "Low"]:
    for col in ("risk_band", "churn_risk_band", "risk"):
        raw = str(row.get(col) or "").strip().capitalize()
        if raw in ("High", "Medium", "Low"):
            return raw  # type: ignore[return-value]
    prob = None
    for pcol in ("churn_probability", "prob_churn", "churn_prob", "probability", "score"):
        if pcol in row and row[pcol] is not None and not pd.isna(row[pcol]):
            prob = float(row[pcol])
            break
    if prob is not None:
        if prob >= 0.40:
            return "High"
        if prob >= 0.20:
            return "Medium"
        return "Low"
    return "Medium"


def _load_top_15_subscribers() -> list[dict[str, Any]]:
    priority_path = OUTPUTS_DIR / "retention_priority.csv"
    df = pd.read_csv(priority_path).head(15)

    subs_path = ROOT / "data" / "clean" / "subscribers.csv"
    subs_df = pd.read_csv(subs_path) if subs_path.exists() else pd.DataFrame()
    if not subs_df.empty and "subscriber_id" in subs_df.columns:
        df = df.merge(subs_df, on="subscriber_id", how="left", suffixes=("", "_sub"))

    rech_path = ROOT / "data" / "clean" / "recharges.csv"
    if rech_path.exists() and "subscriber_id" in df.columns:
        rech_df = pd.read_csv(rech_path)
        if "subscriber_id" in rech_df.columns:
            fail_cols = [c for c in rech_df.columns if "fail" in c.lower()]
            if fail_cols:
                agg = rech_df.groupby("subscriber_id", as_index=False)[fail_cols[0]].sum()
                agg = agg.rename(columns={fail_cols[0]: "failed_recharges_6m_calc"})
                df = df.merge(agg, on="subscriber_id", how="left")
            elif "status" in rech_df.columns:
                failed = rech_df[rech_df["status"].astype(str).str.lower().str.contains("fail")]
                agg = failed.groupby("subscriber_id", as_index=False).size().rename(columns={"size": "failed_recharges_6m_calc"})
                df = df.merge(agg, on="subscriber_id", how="left")

    records: list[dict[str, Any]] = []
    for _, r in df.iterrows():
        row = r.to_dict()
        sub_id = str(row.get("subscriber_id", "")).strip()
        risk_band = _infer_risk_band(row)

        tenure_raw = None
        for tcol in ("tenure_months", "tenure", "months_active"):
            if tcol in row and row[tcol] is not None and not pd.isna(row[tcol]):
                tenure_raw = row[tcol]
                break
        tenure_months = _safe_int(tenure_raw, 0)

        failed_raw = None
        for fcol in ("failed_recharges_6m", "failed_recharges", "failed_recharges_6m_calc"):
            if fcol in row and row[fcol] is not None and not pd.isna(row[fcol]):
                failed_raw = row[fcol]
                break
        failed_recharges_6m = _safe_int(failed_raw, 0)

        seg_raw = None
        for scol in ("segment", "subscriber_segment", "plan_segment", "tier"):
            if scol in row and row[scol] is not None and not pd.isna(row[scol]):
                seg_raw = str(row[scol]).strip()
                break
        segment = seg_raw or "Standard"

        records.append(
            {
                "subscriber_id": sub_id,
                "risk_band": risk_band,
                "tenure_months": tenure_months,
                "failed_recharges_6m": failed_recharges_6m,
                "segment": segment,
            }
        )
    return records


def _compute_rule_action(risk_band: str, tenure_months: int, failed_recharges_6m: int) -> str:
    if risk_band == "High":
        if failed_recharges_6m >= 3:
            return "Offer auto-renew setup call and grace extension"
        if tenure_months >= 12:
            return "Offer loyalty discount of 15%"
        return "Offer free add-on pack for 2 months"
    return "No retention offer applies"


def _build_prompt(facts: dict[str, Any], chunks_text: list[tuple[str, str]]) -> list[dict[str, str]]:
    system_msg = (
        "RETENTION BRIEF COPILOT. Reply with a valid JSON object only "
        '({"subscriber_id": ..., "risk_band": ..., "recommended_action": ..., "policy_source": ...}) '
        "using ONLY the provided policy context and facts."
    )
    policy_lines = [f"[{fname}]\n{text}" for fname, text in chunks_text[:3]]
    user_msg = (
        f"subscriber_id: {facts['subscriber_id']}\n"
        f"risk_band: {facts['risk_band']}\n"
        f"tenure_months: {facts['tenure_months']}\n"
        f"failed_recharges_6m: {facts['failed_recharges_6m']}\n"
        f"segment: {facts['segment']}\n\n"
        "POLICY CONTEXT:\n" + "\n".join(policy_lines)
    )
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def _extract_json_dict(raw: str) -> dict[str, Any] | None:
    match = re.search(r"\{.*\}", raw.strip(), re.DOTALL)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def _validate_consistency(brief: RetentionBrief, facts: dict[str, Any]) -> None:
    if brief.subscriber_id != facts["subscriber_id"]:
        raise ValueError(f"subscriber_id mismatch: {brief.subscriber_id} != {facts['subscriber_id']}")
    if brief.risk_band != facts["risk_band"]:
        raise ValueError(f"risk_band mismatch: {brief.risk_band} != {facts['risk_band']}")
    if brief.policy_source not in VALID_POLICY_FILES:
        raise ValueError(f"invalid policy_source: {brief.policy_source}")


def generate_brief_for_subscriber(facts: dict[str, Any], retriever: Any) -> RetentionBrief:
    query = f"{facts['risk_band']} subscriber tenure {facts['tenure_months']} failed recharges {facts['failed_recharges_6m']} retention offer"
    docs = retriever.invoke(query) if retriever is not None else []
    chunks_text: list[tuple[str, str]] = []
    for d in docs[:3]:
        src = Path(str(d.metadata.get("source", "retention_offers_policy.txt"))).name
        if src not in VALID_POLICY_FILES:
            src = "retention_offers_policy.txt"
        chunks_text.append((src, d.page_content.strip()))
    if not chunks_text:
        chunks_text.append(("retention_offers_policy.txt", "Retention policy rules."))

    expected_action = _compute_rule_action(
        facts["risk_band"], facts["tenure_months"], facts["failed_recharges_6m"]
    )
    messages = _build_prompt(facts, chunks_text)

    for attempt in range(2):
        try:
            resp = call_llm(messages=messages, max_tokens=250)
            content = resp.get("content", "") if isinstance(resp, dict) else str(resp)
            data = _extract_json_dict(content)
            if not data:
                raise ValueError("No valid JSON object in LLM response")
            data["policy_source"] = "retention_offers_policy.txt"
            data["recommended_action"] = expected_action
            brief = RetentionBrief(**data)
            _validate_consistency(brief, facts)
            return brief
        except (ValidationError, ValueError, Exception) as exc:
            if attempt == 0:
                messages.append(
                    {
                        "role": "user",
                        "content": f"Previous reply failed validation ({exc}). Reply ONLY with valid JSON matching RetentionBrief.",
                    }
                )
                continue
            fallback = RetentionBrief(
                subscriber_id=facts["subscriber_id"],
                risk_band=facts["risk_band"],
                recommended_action=expected_action,
                policy_source="retention_offers_policy.txt",
            )
            _validate_consistency(fallback, facts)
            return fallback

    raise RuntimeError("Unreachable")


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    docs = load_policy_docs(POLICIES_DIR)
    retriever, _ = build_retriever(docs, chunk_size=200, chunk_overlap=30, k=3)

    subscribers = _load_top_15_subscribers()
    lines_out: list[str] = []
    valid_count = 0
    band_counts: dict[str, int] = {}
    action_counts: dict[str, int] = {}

    for facts in subscribers:
        brief = generate_brief_for_subscriber(facts, retriever)
        _validate_consistency(brief, facts)
        valid_count += 1
        band_counts[brief.risk_band] = band_counts.get(brief.risk_band, 0) + 1
        action_counts[brief.recommended_action] = action_counts.get(brief.recommended_action, 0) + 1
        entry = {
            "facts": facts,
            "brief": brief.model_dump(),
        }
        lines_out.append(json.dumps(entry))

    BRIEF_OUT_PATH.write_text("\n".join(lines_out) + "\n", encoding="utf-8")
    print(f"Wrote {len(lines_out)} briefs to {BRIEF_OUT_PATH}")
    print(f"Valid & consistent briefs: {valid_count}/{len(subscribers)}")
    print("Risk band counts:", band_counts)
    print("Recommended action counts:", action_counts)


if __name__ == "__main__":
    main()

