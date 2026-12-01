from app.export import cards_to_anki_tsv, note_to_markdown, quiz_to_markdown


def test_note_to_markdown_sections_and_status():
    md = note_to_markdown("Bio", [
        {"text": "Cells contain DNA", "status": "accepted", "section": "Cells"},
        {"text": "Wrong fact", "status": "rejected", "section": "Cells"},
        {"text": "Maybe fact", "status": "pending", "section": "Plants"},
    ])
    assert "## Cells" in md and "## Plants" in md
    assert "Wrong fact" not in md and "Maybe fact _(unverified)_" in md
    assert "Maybe" not in note_to_markdown("Bio", [
        {"text": "Maybe fact", "status": "pending"}], include_pending=False)


def test_anki_tsv_escapes_tabs():
    tsv = cards_to_anki_tsv([{"front": "a\tb", "back": "c"}])
    assert tsv.count("\n") == 1 and '"a\tb"' in tsv


def test_quiz_markdown_answers():
    md = quiz_to_markdown([{"question": "Q?", "options": ["x", "y"], "answer_index": 1}])
    assert "B. y" in md and "1-B" in md
