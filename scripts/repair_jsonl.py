import json
import re
from pathlib import Path

IN_PATH = Path("outputs/phase3_n30_coding/llm_outputs_n30.jsonl")
BACKUP_PATH = IN_PATH.with_suffix(".jsonl.bak")


def normalize_quotes(text: str) -> str:
    # Convert curly quotes to straight quotes first so regexes are predictable
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    return text


def repair_unescaped_inner_quotes(raw: str) -> str:
    """
    Best-effort repair for JSON strings containing unescaped double quotes.
    Protects already-escaped \\" sequences, then escapes " that aren't followed
    by structural JSON delimiters (:, ,, }, ], end-of-string).
    """
    s = normalize_quotes(raw)
    # Temporarily mask valid escaped quotes
    s = s.replace('\\"', "__ESCAPED_QUOTE__")

    # Escape " that appear inside string values (heuristic)
    def repl(match: re.Match) -> str:
        quote = match.group(0)
        rest = s[match.end() :]
        next_non_ws = re.match(r"\s*(.)", rest)
        next_ch = next_non_ws.group(1) if next_non_ws else ""
        if next_ch in {":", ",", "}", "]", ""}:
            return quote
        return '\\"'

    s = re.sub(r'"', repl, s)
    s = s.replace("__ESCAPED_QUOTE__", '\\"')
    return s


def main() -> None:
    raw = IN_PATH.read_text(encoding="utf-8-sig")
    BACKUP_PATH.write_text(raw, encoding="utf-8")

    decoder = json.JSONDecoder()
    idx, records = 0, []
    repaired = False

    def parse_stream(text: str) -> list[dict]:
        i, out = 0, []
        while i < len(text):
            m = re.search(r"\S", text[i:])
            if not m:
                break
            i += m.start()
            obj, end = decoder.raw_decode(text[i:])
            out.append(obj)
            i += end
        return out

    try:
        records = parse_stream(raw)
    except json.JSONDecodeError:
        fixed = repair_unescaped_inner_quotes(raw)
        records = parse_stream(fixed)
        repaired = True

    # Write strict 1-line-per-record JSONL
    IN_PATH.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )
    print(f"Backup saved -> {BACKUP_PATH}")
    print(f"Parsed {len(records)} records (repaired_quotes={repaired}).")


if __name__ == "__main__":
    main()