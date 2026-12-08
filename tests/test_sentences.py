"""Example-sentence file parsing (src/embedseek/sentences.py) and the shipped template."""
from pathlib import Path

import pytest

from embedseek.sentences import load_sentences

NEW_LABELS = ["negative", "card_arrival", "pending_card_payment", "transfer_not_received_by_recipient",
              "wrong_exchange_rate_for_cash_withdrawal"]


def write(tmp_path, text):
    p = tmp_path / "s.md"
    p.write_text(text)
    return p


def section(name, sents):
    return f"## `{name}` (description)\n\n" + "".join(f"- {s}\n" for s in sents) + "\n"


def test_reads_sections_in_order(tmp_path):
    p = write(tmp_path, section("card_arrival", list("abcde")) + section("negative", list("vwxyz")))
    got = load_sentences(p, ["negative", "card_arrival"])
    assert got == {"negative": list("vwxyz"), "card_arrival": list("abcde")}


def test_reads_numbered_items(tmp_path):
    text = "## Banking77: `card_arrival`\n\nIntro line.\n\n" + "".join(f"{i}. s{i}\n" for i in range(1, 6)) + "\n*Variety:* x\n"
    assert load_sentences(write(tmp_path, text), ["card_arrival"])["card_arrival"] == [f"s{i}" for i in range(1, 6)]


def test_heading_match_is_whole_word(tmp_path):
    # "card_arrival" must not match a heading for "card_arrival_extra", and vice versa.
    p = write(tmp_path, section("card_arrival_extra", list("abcde")))
    with pytest.raises(ValueError, match="found 0"):
        load_sentences(p, ["card_arrival"])


def test_refuses_todo_unless_allowed(tmp_path):
    p = write(tmp_path, section("negative", ["TODO main", "b", "c", "d", "e"]))
    with pytest.raises(ValueError, match="TODO"):
        load_sentences(p, ["negative"])
    assert load_sentences(p, ["negative"], allow_todo=True)["negative"][0] == "TODO main"


@pytest.mark.parametrize("sents, msg", [(list("abcd"), "4 sentences"), (list("abcdd"), "duplicate")])
def test_refuses_wrong_count_or_duplicates(tmp_path, sents, msg):
    with pytest.raises(ValueError, match=msg):
        load_sentences(write(tmp_path, section("negative", sents)), ["negative"])


def test_shipped_file_has_every_new_predicate():
    path = Path(__file__).resolve().parents[1] / "sentences" / "example_sentences.md"
    got = load_sentences(path, NEW_LABELS, allow_todo=True)
    assert set(got) == set(NEW_LABELS)
