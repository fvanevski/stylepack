from stylepack.text import narrative_chunks


def test_narrative_chunking_respects_heading_boundary():
    text = "# One\n\n" + ("word " * 220) + "\n\n# Two\n\n" + ("other " * 220)
    chunks = narrative_chunks(
        text,
        min_words=50,
        target_words=150,
        max_words=260,
        preserve_headings=True,
    )
    assert len(chunks) >= 2
    assert any("# One" in c.text for c in chunks)
    assert any("# Two" in c.text for c in chunks)
    assert all(c.char_end > c.char_start for c in chunks)
