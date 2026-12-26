import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))
import ketewa_twi as tm


def test_clean_text_keeps_twi_letters_and_tidies_quotes():
    assert tm.clean_text("  Ɛte  sɛn?\n") == "Ɛte sɛn?"
    assert tm.clean_text("Ɔbaa no ‘kɔɔ’ fie") == "Ɔbaa no 'kɔɔ' fie"
    # composed and decomposed forms come out the same
    assert tm.clean_text("é") == tm.clean_text("é")


def test_normalize_for_wer():
    assert tm.normalize_for_wer("Mepa wo kyɛw, ma me nsuo!") == "mepa wo kyɛw ma me nsuo"


def test_find_text_column():
    assert tm.find_text_column(["audio", "transcription", "speaker"]) == "transcription"
    assert tm.find_text_column(["audio", "sentence"]) == "sentence"
    assert tm.find_text_column(["audio", "path"]) is None


def test_find_pair_columns():
    _, a, b = tm.find_pair_columns({"Twi": "Ɛte sɛn?", "English": "How are you?"})
    assert (a, b) == ("Twi", "English")
    row, a, b = tm.find_pair_columns({"translation": {"tw": "Ɛte sɛn?", "en": "How are you?"}})
    assert (row[a], row[b]) == ("Ɛte sɛn?", "How are you?")
    assert tm.find_pair_columns({"text": "x", "label": 1})[1] is None


def test_language_slot_is_what_the_page_asks_for():
    page = (Path(__file__).resolve().parent.parent / "web" / "index.html").read_text(encoding="utf-8")
    assert f"opts = {{ language: '{tm.LANGUAGE_TOKEN}', task: 'transcribe'" in page


def test_clean_text_fixes_lookalike_letters():
    # Cyrillic ԑ and small-capital ᴐ, as typed in some GhanaNLP sentences
    assert tm.clean_text("Sԑ wopԑ sԑ wobᴐ") == "Sɛ wopɛ sɛ wobɔ"


def test_load_mt_data_uses_named_columns_and_holds_out_human_test_pairs(monkeypatch):
    import types
    human = [{"id": i, "text": f"Twi {i}", "label": f"English {i}", "Comments": None} for i in range(30)]
    big = [{"twi": f"Twi {i}", "english": f"English {i}"} for i in range(20, 80)]   # overlaps the human set

    class Stream(list):
        def shuffle(self, **_):
            return self

        def take(self, n):
            return Stream(self[:n])

    def load_dataset(name, config=None, split=None, streaming=False):
        return {"train": human} if name == "human" else Stream(big)

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=load_dataset))
    specs = [{"name": "human", "twi": "text", "en": "label", "test": True},
             {"name": "big", "twi": "twi", "en": "english", "stream": True, "max_rows": 50, "noncommercial": True}]
    train, test = tm.load_mt_data(test_size=10, datasets_list=specs)
    assert len(test) == 10 and all(p["twi"] in {h["text"] for h in human} for p in test)
    assert not {p["twi"] for p in test} & {p["twi"] for p in train}
    assert len(train) == 20 + 50 - sum(1 for p in test if int(p["twi"].split()[1]) >= 20)

    monkeypatch.setattr(tm, "NONCOMMERCIAL_OK", False)
    train, test = tm.load_mt_data(test_size=10, datasets_list=specs)
    assert len(train) == 20 and len(test) == 10


def _write_csv(path, text):
    path.write_text(text, encoding="utf-8")
    return path


def test_load_approved_pairs_cleans_and_drops_bad_rows(tmp_path):
    p = _write_csv(tmp_path / "approved.csv",
                   "\ufeffTwi,English\n"
                   "Me ho yԑ ,I am fine.\n"
                   "Me ho yɛ,I am fine.\n"          # same pair once cleaned
                   ",Missing Twi\n"
                   "Ɛte sɛn?,\n"
                   + "a" * 400 + ",too long\n"
                   "Bra ha,Come here.\n")
    assert tm.load_approved_pairs(p) == [{"twi": "Me ho yɛ", "en": "I am fine."}, {"twi": "Bra ha", "en": "Come here."}]
    with pytest.raises(ValueError):
        tm.load_approved_pairs(_write_csv(tmp_path / "bad.csv", "source,target\na,b\n"))


def test_find_approved_csv(tmp_path):
    assert tm.find_approved_csv(tmp_path / "missing") is None
    (tmp_path / "a").mkdir()
    _write_csv(tmp_path / "a" / "other.csv", "x,y\n1,2\n")
    assert tm.find_approved_csv(tmp_path) is None
    (tmp_path / "b").mkdir()
    good = _write_csv(tmp_path / "b" / "pairs.csv", "twi,english\nBra ha,Come here.\n")
    assert tm.find_approved_csv(tmp_path) == good


def test_load_mt_data_keeps_approved_pairs_out_of_the_test_set_and_through_trimming(monkeypatch):
    import types
    human = [{"text": f"Twi {i}", "label": f"English {i}"} for i in range(30)]
    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=lambda *a, **k: {"train": human}))
    specs = [{"name": "human", "twi": "text", "en": "label", "test": True}]
    base_train, test = tm.load_mt_data(test_size=10, datasets_list=specs)
    t = test[0]
    approved = [{"twi": "Kasa 1", "en": "Kasa one"}, {"twi": "Kasa 2", "en": "Kasa two"},
                {"twi": t["twi"].upper(), "en": "different"},     # Twi side is a test sentence
                {"twi": "Kasa 3", "en": t["en"]}]                  # English side is a test sentence
    train, test2 = tm.load_mt_data(test_size=10, datasets_list=specs, max_pairs=12, approved=approved, approved_repeat=3)
    assert test2 == test                                           # the test set doesn't change
    kasa = [p for p in train if p["twi"].startswith("Kasa")]
    assert len(kasa) == 6 and {p["twi"] for p in kasa} == {"Kasa 1", "Kasa 2"}
    assert len(train) == 12                                        # trimmed, but every approved copy kept
    assert not {p["twi"] for p in test} & {p["twi"] for p in train}
    assert tm.load_mt_data(test_size=10, datasets_list=specs)[0] == base_train   # no file: unchanged
