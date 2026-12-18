from evalharness.text import contains_phrase, content_tokens, split_sentences, support, word_count


def test_split_sentences_handles_bullets_and_prose():
    text = "Plan:\n- Morning: run. Then rest!\n* Evening: walk the dog."
    assert split_sentences(text) == ["Plan:", "Morning: run.", "Then rest!", "Evening: walk the dog."]


def test_content_tokens_drop_stopwords_and_light_stem():
    assert content_tokens("The runs and the walking") == {"run", "walk"}


def test_contains_phrase_is_order_insensitive_with_coverage():
    assert contains_phrase("Bacho needs his walk", "bacho")
    assert contains_phrase("vacation on 14-15 March", "14-15 March")
    assert contains_phrase("marathon in April", "half marathon", min_coverage=0.5)
    assert not contains_phrase("marathon in April", "half marathon", min_coverage=1.0)


def test_support_is_share_of_claim_words_in_evidence():
    assert support("long run on Saturday", "long runs are on Saturday mornings") == 1.0
    assert support("dentist at 4 pm", "long runs are on Saturday mornings") == 0.0
    assert support("", "anything") == 1.0


def test_word_count():
    assert word_count("It's a two-day trip.") == 5
