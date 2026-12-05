"""Task 3: Validated structured ticket extraction with retry and manual_review fallback."""

from pathlib import Path
import json
from typing import Literal
import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from typing import Literal, Optional

import mock_llm
from llm_client import call_llm

TicketCategory = Literal["billing", "signal", "plan_change", "cancellation", "other"]


class TicketRecord(BaseModel):
    """Structured extraction schema for a subscriber support ticket."""

    subscriber_id: Optional[str] = None
    category: TicketCategory
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def _find_tickets_csv() -> Path:
    """Find tickets.csv inside the project."""
    matches = [
        p for p in Path(".").rglob("tickets.csv")
        if ".venv" not in p.parts and "anaconda3" not in p.parts
    ]
    if not matches:
        raise FileNotFoundError("Could not find tickets.csv")
    return matches[0]


def _pick_col(df: pd.DataFrame, names: list[str], fallback: int) -> str:
    """Match a column case-insensitively or fall back to index."""
    lookup = {c.lower(): c for c in df.columns}
    for name in names:
        if name.lower() in lookup:
            return lookup[name.lower()]
    return df.columns[fallback]


def _demo_handmade_inputs(parser: PydanticOutputParser) -> None:
    """Demonstrate Pydantic coercion and ValidationError reporting on three inputs."""
    samples = [
        ("string '3' urgency", {"subscriber_id": "TP001", "category": "billing", "urgency": "3", "wants_refund": False}),
        ("urgency=9 out of range", {"subscriber_id": "TP002", "category": "signal", "urgency": 9, "wants_refund": False}),
        ("category='refund' invalid", {"subscriber_id": "TP003", "category": "refund", "urgency": 2, "wants_refund": True}),
    ]
    print("=== Hand-made Pydantic Checks ===")
    for label, payload in samples:
        try:
            rec = TicketRecord.model_validate(payload)
            print(f"  {label} -> valid: {rec.model_dump()}")
        except ValidationError as exc:
            for err in exc.errors():
                field_name = ".".join(str(x) for x in err.get("loc", []))
                err_type = err.get("type", "")
                print(f"  {label} -> field={field_name!r}, type={err_type!r}, msg={err.get('msg')}")
    _ = parser


def _build_chain(parser: PydanticOutputParser):
    """Build prompt + call_llm + PydanticOutputParser chain."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", "{system_msg}"),
        ("human", "{human_msg}"),
    ])

    def _call(prompt_value):
        messages = [
            {"role": "system" if m.type == "system" else "user", "content": m.content}
            for m in prompt_value.to_messages()
        ]
        return call_llm(messages, temperature=0.0, max_tokens=250)

    return prompt | _call | parser


def _parse_with_retries(chain, format_instructions: str, ticket_text: str):
    """Attempt parsing with up to 2 retries feeding VALIDATION ERROR back."""
    system_msg = (
        "TICKET EXTRACTOR. Extract subscriber_id, category, urgency (1-5), and wants_refund.\n"
        f"{format_instructions}"
    )
    history: list[tuple[str, str]] = []
    last_err_text = ""

    for attempt in range(1, 4):  # 1 initial attempt + up to 2 retries
        human_lines = [ticket_text]
        for role, content in history:
            human_lines.append(f"[{role}]: {content}")
        human_msg = "\n\n".join(human_lines)

        raw_reply = ""
        try:
            # Capture raw model output via mock_llm or chain
            prompt_text = f"{system_msg}\n\n{human_msg}"
            parsed: TicketRecord = chain.invoke({
                "system_msg": system_msg,
                "human_msg": human_msg,
            })
            return "ok", attempt, parsed, raw_reply, ""
        except (OutputParserException, ValidationError, json.JSONDecodeError, ValueError) as exc:
            last_err_text = str(exc)
            # Re-read last assistant response if available in error message
            err_msg = f"VALIDATION ERROR: {last_err_text}"
            if attempt < 3:
                history.append(("assistant", last_err_text[:400]))
                history.append(("user", err_msg))
            else:
                return "manual_review", attempt, None, raw_reply, last_err_text
        _ = prompt_text

    return "manual_review", 3, None, "", last_err_text


def main() -> None:
    """Process all 150 tickets in file order and save outputs/ticket_extractions.jsonl."""
    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    _demo_handmade_inputs(parser)

    tickets_path = _find_tickets_csv()
    df = pd.read_csv(tickets_path)
    id_col = _pick_col(df, ["ticket_id", "id"], 0)
    text_col = _pick_col(df, ["ticket_text", "text", "message", "body"], 2 if len(df.columns) > 2 else 1)

    chain = _build_chain(parser)
    fmt = parser.get_format_instructions()

    mock_llm.reset()
    Path("outputs").mkdir(exist_ok=True)
    out_path = Path("outputs/ticket_extractions.jsonl")

    first_pass_ok = 0
    retry_ok = 0
    manual_review_cnt = 0
    first_fail_reasons: dict[str, int] = {}
    valid_records: list[dict] = []

    with out_path.open("w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            ticket_id = str(row[id_col]).strip()
            raw_text = "" if pd.isna(row[text_col]) else str(row[text_col])
            status, attempts, rec, _, err_txt = _parse_with_retries(chain, fmt, raw_text)

            if status == "ok" and attempts == 1:
                first_pass_ok += 1
            elif status == "ok" and attempts > 1:
                retry_ok += 1
            else:
                manual_review_cnt += 1

            if attempts > 1 or status == "manual_review":
                low_err = err_txt.lower()
                if "unreadable" in low_err or len(raw_text.strip()) < 15:
                    reason = "unreadable_or_short_text"
                elif "json" in low_err or "invalid json" in low_err or "expecting" in low_err:
                    reason = "invalid_json"
                else:
                    reason = "schema_validation_error"
                first_fail_reasons[reason] = first_fail_reasons.get(reason, 0) + 1

            record_dict = rec.model_dump() if rec is not None else None
            if record_dict is not None:
                valid_records.append(record_dict)

            line_obj = {
                "ticket_id": ticket_id,
                "status": status,
                "attempts": attempts,
                "record": record_dict,
            }
            f.write(json.dumps(line_obj) + "\n")

    refund_true = sum(1 for r in valid_records if r.get("wants_refund") is True)
    null_sub = sum(1 for r in valid_records if r.get("subscriber_id") is None)

    print("\n=== Extraction Summary ===")
    print(f"Total tickets: {len(df)}")
    print(f"Valid on first attempt: {first_pass_ok}")
    print(f"Valid after retry: {retry_ok}")
    print(f"Manual review: {manual_review_cnt}")
    print(f"First-attempt failure breakdown: {first_fail_reasons}")
    print(f"Valid records: {len(valid_records)} | wants_refund=True: {refund_true} | null subscriber_id: {null_sub}")


if __name__ == "__main__":
    main()
