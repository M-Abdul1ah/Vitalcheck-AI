"""
Knowledge-base loader, source-citation matcher, and grounded answer builder.

Reads data/dermatology_kb.txt and joins each condition entry with its
authoritative reference in data/kb_sources.csv (NHS / DermNet).
"""
import csv
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KB_PATH = ROOT / "data" / "dermatology_kb.txt"
SOURCES_PATH = ROOT / "data" / "kb_sources.csv"

INTRO = {
    "en": "Closest matches in our knowledge base for your symptoms. This is general information, not a diagnosis.",
    "ur": "آپ کی علامات سے ملتی جلتی معلومات ہمارے علمی ذخیرے سے۔ یہ عمومی معلومات ہیں، تشخیص نہیں۔",
}
NO_MATCH = {
    "en": (
        "I could not match that to a skin problem. Please describe it: where it is, "
        "how long you have had it, and whether it itches or hurts. If you are worried, please see a doctor."
    ),
    "ur": (
        "میں اسے جلد کے کسی مسئلے سے نہیں ملا سکا۔ براہ کرم بتائیں کہ مسئلہ کہاں ہے، "
        "کتنے عرصے سے ہے اور خارش یا درد ہے یا نہیں۔ فکر ہو تو ڈاکٹر سے ملیں۔"
    ),
}


@lru_cache(maxsize=1)
def load_source_map() -> dict[str, dict[str, str]]:
    """Map normalized KB entry prefix -> {source_name, source_url} from data/kb_sources.csv."""
    if not SOURCES_PATH.exists():
        return {}
    mapping: dict[str, dict[str, str]] = {}
    with SOURCES_PATH.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            entry = (row.get("entry") or "").strip().lower()
            if entry:
                mapping[entry] = {
                    "source_name": (row.get("source_name") or "").strip(),
                    "source_url": (row.get("source_url") or "").strip(),
                }
    return mapping


def _find_source(title: str) -> dict[str, str]:
    """Match a KB entry title (e.g. 'Eczema (atopic dermatitis)') to its CSV citation."""
    smap = load_source_map()
    key = title.strip().lower()
    if key in smap:
        return smap[key]
    base = key.split("(")[0].strip()
    if base in smap:
        return smap[base]
    for entry_key, info in smap.items():
        if key.startswith(entry_key) or entry_key.startswith(base):
            return info
    return {"source_name": "", "source_url": ""}


@lru_cache(maxsize=1)
def load_kb_entries() -> dict[str, dict[str, str]]:
    """Return {lowercase_title: source_dict} for every paragraph in data/dermatology_kb.txt."""
    if not KB_PATH.exists():
        return {}
    blocks = [b.strip() for b in KB_PATH.read_text(encoding="utf-8").split("\n\n") if b.strip()]
    entries: dict[str, dict[str, str]] = {}
    for block in blocks:
        if ":" not in block:
            continue
        title = block.split(":", 1)[0].strip()
        cite = _find_source(title)
        entries[title.lower()] = {
            "title": title,
            "text": block,
            "source_name": cite["source_name"],
            "source_url": cite["source_url"],
        }
    return entries


def to_sources(chunks: list[str]) -> list[dict[str, str]]:
    """Convert raw KB text chunks into source dicts enriched with citations."""
    out: list[dict[str, str]] = []
    for c in chunks:
        title = c.split(":", 1)[0].strip() if ":" in c else c[:40].strip()
        cite = _find_source(title)
        out.append({
            "title": title,
            "text": c,
            "source_name": cite["source_name"],
            "source_url": cite["source_url"],
        })
    return out


def lookup_titles(titles: list[str]) -> list[dict[str, str]]:
    """Fetch exact KB entries with citations for a list of KB titles (preserving order, deduplicated)."""
    kb = load_kb_entries()
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for t in titles:
        if not t:
            continue
        key = t.strip().lower()
        if key in kb and key not in seen:
            seen.add(key)
            out.append(dict(kb[key]))
    return out


def build_answer(sources: list[dict[str, str]], lang: str = "en") -> str:
    """Build a grounded answer from KB matches without inventing facts."""
    lang = "ur" if lang == "ur" else "en"
    if not sources:
        return NO_MATCH[lang]
    lines = [INTRO[lang], ""]
    for s in sources:
        rest = s["text"].split(":", 1)[-1].strip() if ":" in s["text"] else s["text"].strip()
        first = rest.split(". ")[0].rstrip(".") + "."
        lines.append(f"- **{s['title']}**: {first}")
    return "\n".join(lines)
