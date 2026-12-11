"""Cleaning tests from CHAT_DATA.md section 1.7."""

from __future__ import annotations

from keyboard_model.clean import (
    clean_document,
    clean_irc_lines,
    contains_pii,
    looks_english,
)
from keyboard_model.config import Source


def make_source(**overrides) -> Source:
    values = dict(
        name="test",
        kind="jsonl",
        licence="CC0-1.0",
        attribution="test",
        tokens=1,
        path="fixture.jsonl",
    )
    values.update(overrides)
    return Source(**values)


IRC = """[10:00] <alice> hello bob, how are you doing today?
[10:01] <bob> I'm good, thanks. See https://example.com/page for the notes.
[10:02] <alice> mail me at alice@example.com when you can
[10:03] <bob> call 555-123-4567 instead
[10:04] <alice> hello bob, how are you doing today?
[10:05] *** carol has joined #test
[10:06] <dave> je suis allé à la plage avec mes amis
[10:07] <alice> bob: try this now
[10:08] <bob> <EMAIL_ADDRESS> is the marker left by scrubbing
[10:09] <alice> I will try it after lunch and let you know how it goes
"""


def test_irc_cleaning_drops_pii_system_duplicates_and_nicks():
    lines = clean_irc_lines(IRC)
    joined = "\n".join(lines)

    assert "hello bob, how are you doing today?" in lines
    assert lines.count("hello bob, how are you doing today?") == 1
    assert "try this now" in lines
    assert any("I will try it after lunch" in line for line in lines)

    assert "http" not in joined
    assert "alice@example.com" not in joined
    assert "555-123-4567" not in joined
    assert "<EMAIL_ADDRESS>" not in joined
    assert "has joined" not in joined
    assert "je suis" not in joined
    assert "<alice>" not in joined
    assert "alice:" not in joined


def test_english_heuristic():
    assert looks_english("I will be there at six, see you then")
    assert not looks_english("je suis allé à la plage avec mes amis")
    assert not looks_english("Ich bin heute mit dem Fahrrad zur Arbeit gefahren")


def test_irc_strips_a_leading_nickname_followed_by_a_comma():
    lines = clean_irc_lines(
        "[10:00] <wxl> it's looking like rain today\n"
        "[10:01] <alice> wxl, it's looking like rain today\n"
        "[10:02] <bob> well, that is fine with me"
    )
    assert "it's looking like rain today" in lines
    assert "wxl, it's looking like rain today" not in lines
    # A comma after an ordinary first word must not lose the word.
    assert any(line.startswith("well, that is fine") for line in lines)


def test_forum_cleaning_drops_mentions_and_signatures():
    source = make_source(clean="forum", min_chars=0)
    text = (
        "The setting is under Preferences, thanks @alice for the pointer.\n"
        "That worked for me too.\n"
        "-- Bob"
    )
    cleaned = clean_document(text, source)
    assert cleaned is not None
    assert "@alice" not in cleaned
    assert "The setting is under Preferences" in cleaned
    assert "That worked for me too." in cleaned
    assert "Bob" not in cleaned


def test_web_cleaning_removes_urls_and_duplicate_lines():
    source = make_source(clean="web", min_chars=0)
    text = (
        "A line that appears twice.\n"
        "A line that appears twice.\n"
        "\n"
        "Visit https://example.com or write to help@example.org for details.\n"
    )
    cleaned = clean_document(text, source)
    assert cleaned is not None
    assert cleaned.count("A line that appears twice.") == 1
    assert "https://example.com" not in cleaned
    assert "help@example.org" not in cleaned
    assert "Visit" in cleaned


def test_placeholder_drops_the_document():
    source = make_source(clean="web", min_chars=0)
    assert clean_document("Some text <EMAIL_ADDRESS> more text", source) is None
    assert contains_pii("write to a@b.example")
    assert contains_pii("see https://example.com")
    assert contains_pii("call 555-123-4567")


def test_chat_pii_drops_turns_and_keeps_the_conversation():
    source = make_source(clean="oasst", min_chars=0)
    text = (
        "USER: hello there, how are you?\n"
        "ASSISTANT: I'm fine. Write to me at a@b.example.\n"
        "ASSISTANT: The weather is nice today, and I went for a walk."
    )
    cleaned = clean_document(text, source)
    assert cleaned is not None
    assert "hello there" in cleaned
    assert "a@b.example" not in cleaned
    assert "USER:" not in cleaned
    assert "ASSISTANT:" not in cleaned


def test_transcript_drops_non_english():
    source = make_source(clean="transcript", min_chars=0)
    assert clean_document("Bonjour, je suis très content de vous voir ici.", source) is None
    assert (
        clean_document(
            "This is an English transcript with enough words to look like speech, "
            "and it should be kept because it is ordinary English prose.",
            source,
        )
        is not None
    )


def test_transcript_drops_placeholder_lines():
    source = make_source(clean="transcript", min_chars=0)
    text = (
        "This is a normal English sentence that stays in the transcript. "
        "It has enough words to look like speech.\n"
        "Call us at <PHONE_NUMBER> for the offer.\n"
        "This second normal sentence also stays in the transcript."
    )
    cleaned = clean_document(text, source)
    assert cleaned is not None
    assert "<PHONE_NUMBER>" not in cleaned
    assert "Call us" not in cleaned
    assert "This is a normal English sentence" in cleaned
    assert "This second normal sentence" in cleaned
