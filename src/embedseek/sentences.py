"""Hand-written example sentences for the warm start, read from a markdown file (sentences/example_sentences.md).

Format: one `## ` heading per predicate that contains the predicate's column name (e.g. "## `card_arrival`"),
followed by `- ` bullet lines, the main sentence first. Lines still starting with "TODO" are placeholders:
refused unless `allow_todo` (smoke tests only).
"""
import re
from pathlib import Path

N_SENTENCES = 5


def load_sentences(path: Path, labels: list[str], allow_todo: bool = False) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {}
    current = None
    for line in Path(path).read_text().splitlines():
        if line.startswith("## "):
            current = line[3:]
            sections[current] = []
        elif current is not None and (item := re.match(r"\s*(?:-|\d+\.)\s+(.*)", line)):
            sections[current].append(item.group(1).strip())   # "- text" or "1. text"

    out = {}
    for label in labels:
        pattern = re.compile(rf"(?<![\w]){re.escape(label)}(?![\w])")
        found = [h for h in sections if pattern.search(h)]
        if len(found) != 1:
            raise ValueError(f"{path}: expected one '## ' heading naming `{label}`, found {len(found)}")
        sents = sections[found[0]]
        if len(sents) != N_SENTENCES:
            raise ValueError(f"{path}: `{label}` has {len(sents)} sentences, expected {N_SENTENCES}")
        todo = [s for s in sents if s.upper().startswith("TODO")]
        if todo and not allow_todo:
            raise ValueError(f"{path}: `{label}` still has {len(todo)} TODO placeholder(s); "
                             "fill them in, or pass --allow-todo for a smoke test")
        if len(set(sents)) != len(sents):
            raise ValueError(f"{path}: `{label}` has duplicate sentences")
        out[label] = sents
    return out
