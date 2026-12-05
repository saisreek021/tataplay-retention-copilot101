"""Task 2: Prompt design and few-shot ticket classification with LangChain."""

from pathlib import Path
import pandas as pd
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

import mock_llm
from llm_client import call_llm

VALID_LABELS = {"billing", "signal", "plan_change", "cancellation", "other"}

WEAK_SYSTEM = "TICKET CLASSIFIER. Classify the ticket."

STRONG_ZERO_SHOT_SYSTEM = (
    "TICKET CLASSIFIER.\n"
    "Role: Support ticket classifier for Tata Play.\n"
    "Task: Classify each ticket into one of these exact allowed labels: "
    "billing, signal, plan_change, cancellation, other.\n"
    "Respond with ONLY the label. Do NOT create new labels or add extra text."
)


def _find_csv(filename: str) -> Path:
    """Locate a CSV file in the project or data directories."""
    matches = list(Path(".").rglob(filename))
    matches = [p for p in matches if ".venv" not in p.parts and "anaconda3" not in p.parts]
    if not matches:
        raise FileNotFoundError(f"Could not find {filename}")
    return matches[0]


def _pick_col(df: pd.DataFrame, candidates: list[str], fallback_idx: int) -> str:
    """Return the first matching column name or fallback by positional index."""
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return df.columns[fallback_idx]


def _format_few_shot_examples(df: pd.DataFrame, text_col: str, label_col: str) -> str:
    """Format few-shot examples cleanly for the system prompt."""
    blocks = []
    for _, row in df.iterrows():
        txt = str(row[text_col]).strip()
        lbl = str(row[label_col]).strip()
        blocks.append(f"Ticket: {txt}\nLabel: {lbl}")
    return "\n\n".join(blocks)


def _build_chain(system_prompt: str):
    """Build ChatPromptTemplate | call_llm | StrOutputParser chain."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", "{system_prompt}"),
        ("human", "{ticket_text}"),
    ])

    def _invoke_llm(prompt_value):
        messages = [
            {"role": "system" if msg.type == "system" else "user", "content": msg.content}
            for msg in prompt_value.to_messages()
        ]
        return call_llm(messages, temperature=0.0, max_tokens=20)

    return prompt | _invoke_llm | StrOutputParser()


def _count_429_events(obj) -> int:
    """Best-effort check for rate-limit counter attributes on mock_llm."""
    for attr in ("rate_limit_count", "rate_limited_calls", "calls_429", "total_429"):
        val = getattr(obj, attr, None)
        if isinstance(val, int):
            return val
    return -1


def _evaluate_run(chain, system_prompt: str, tickets_df: pd.DataFrame, text_col: str, target_col: str):
    """Evaluate predictions over readable tickets."""
    preds = []
    valid_count = 0
    correct_count = 0

    for _, row in tickets_df.iterrows():
        raw = chain.invoke({"system_prompt": system_prompt, "ticket_text": str(row[text_col])}).strip()
        label = raw.splitlines()[0].strip().strip("`\"'.,")
        if label in VALID_LABELS:
            valid_count += 1
        if label == str(row[target_col]).strip():
            correct_count += 1
        preds.append(label)

    accuracy = (correct_count / len(tickets_df)) * 100 if len(tickets_df) else 0.0
    return preds, valid_count, accuracy


def main() -> None:
    """Run weak, strong zero-shot, and few-shot classification and save CSV."""
    tickets_path = _find_csv("tickets.csv")
    examples_path = _find_csv("few_shot_examples.csv")

    tickets_df = pd.read_csv(tickets_path)
    text_col = _pick_col(tickets_df, ["ticket_text", "text", "message", "body", "ticket"], 1 if len(tickets_df.columns) > 1 else 0)
    target_col = _pick_col(tickets_df, ["true_category", "category", "label", "true_label"], -1)
    id_col = _pick_col(tickets_df, ["ticket_id", "id"], 0)

    tickets_df = tickets_df[
        tickets_df[text_col].notna()
        & (tickets_df[text_col].astype(str).str.strip() != "")
        & (tickets_df[text_col].astype(str).str.strip() != "...")
        & (tickets_df[text_col].astype(str).str.strip().str.len() >= 15)
    ].reset_index(drop=True)

    few_df = pd.read_csv(examples_path)
    ex_text_col = _pick_col(few_df, ["ticket_text", "text", "message", "body", "ticket"], 0)
    ex_label_col = _pick_col(few_df, ["true_category", "category", "label", "true_label"], -1)

    few_shot_system = (
        f"{STRONG_ZERO_SHOT_SYSTEM}\n\n"
        f"Examples:\n{_format_few_shot_examples(few_df, ex_text_col, ex_label_col)}\n\n"
        "Now classify the next ticket:"
    )

    chain = _build_chain(WEAK_SYSTEM)
    outputs_by_mode = {}

    for mode_name, sys_prompt in [
        ("weak", WEAK_SYSTEM),
        ("zero_shot", STRONG_ZERO_SHOT_SYSTEM),
        ("few_shot", few_shot_system),
    ]:
        mock_llm.reset()
        preds, valid_cnt, acc = _evaluate_run(chain, sys_prompt, tickets_df, text_col, target_col)
        outputs_by_mode[mode_name] = preds
        extra_429 = _count_429_events(mock_llm)
        suffix = f" | 429s: {extra_429}" if extra_429 >= 0 else ""
        print(f"{mode_name:10s} -> valid: {valid_cnt}/{len(tickets_df)} | accuracy: {acc:.2f}%{suffix}")

    Path("outputs").mkdir(exist_ok=True)
    result_df = pd.DataFrame({
        "ticket_id": tickets_df[id_col],
        "true_category": tickets_df[target_col],
        "zero_shot": outputs_by_mode["zero_shot"],
        "few_shot": outputs_by_mode["few_shot"],
    })
    result_df.to_csv("outputs/ticket_classification.csv", index=False)

    errors = result_df[result_df["few_shot"] != result_df["true_category"]]
    print(f"\nFew-shot errors: {len(errors)}")
    for _, r in errors.iterrows():
        src_text = tickets_df.loc[tickets_df[id_col] == r["ticket_id"], text_col].iloc[0]
        print(f"  - {r['ticket_id']}: true={r['true_category']}, pred={r['few_shot']} | {src_text}")


if __name__ == "__main__":
    main()
