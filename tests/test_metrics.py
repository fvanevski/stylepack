from stylepack.metrics import analyze_mechanics


def test_mechanics_detects_dialogue_and_sentence_lengths():
    text = 'She waited.\n\n"You knew that," he said.\n\nShe nodded slowly.'
    m = analyze_mechanics(text)
    assert m.words > 0
    assert m.sentences.count >= 3
    assert 0 < m.dialogue_word_ratio < 1
    assert 0 < m.dialogue_paragraph_ratio < 1
    assert m.adverb_ly_per_1000_words > 0
