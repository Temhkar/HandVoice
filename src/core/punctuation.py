"""
Automatic punctuation for fingerspelled text.

Fingerspelling gives raw ALL-CAPS words with no punctuation, e.g.
    "LETS USE TECHNOLOGIES TO IMPROVE LIVES NOT WAR"
`punctuate()` turns that into
    "Let's use technologies to improve lives, not war."
so the TTS voice gets natural intonation (pauses at commas, rising pitch on
questions) and the screen shows readable text.

It is a small rule-based formatter: offline, instant and predictable. It
handles capitalization, common apostrophe-less contractions, the pronoun "I",
commas before contrast words and after greetings, and question vs. statement
endings. It does not try to understand grammar; for richer punctuation a
transformer punctuation model could be dropped in behind the same function.
"""

import re

# Contractions people fingerspell without the apostrophe. Words that are also
# ordinary words ("ill", "well", "were", "id", "its", "hell", "wed", "shell")
# are deliberately left out.
CONTRACTIONS = {
    "im": "I'm", "ive": "I've", "youre": "you're", "youve": "you've",
    "youll": "you'll", "hes": "he's", "shes": "she's", "theyre": "they're",
    "theyve": "they've", "theyll": "they'll", "weve": "we've", "thats": "that's",
    "whats": "what's", "wheres": "where's", "whos": "who's", "hows": "how's",
    "theres": "there's", "dont": "don't", "doesnt": "doesn't", "didnt": "didn't",
    "cant": "can't", "couldnt": "couldn't", "wont": "won't", "wouldnt": "wouldn't",
    "shouldnt": "shouldn't", "isnt": "isn't", "arent": "aren't", "wasnt": "wasn't",
    "werent": "weren't", "havent": "haven't", "hasnt": "hasn't", "hadnt": "hadn't",
    "mustnt": "mustn't", "aint": "ain't", "yall": "y'all",
}

# "lets" is "let's" when it opens a sentence ("Let's go"), otherwise the verb
# ("she lets me").
SENTENCE_START_CONTRACTIONS = {"lets": "Let's"}

QUESTION_STARTERS = {
    "who", "what", "when", "where", "why", "how", "which", "whose", "whom",
    "is", "are", "am", "was", "were", "do", "does", "did", "can", "could",
    "will", "would", "should", "shall", "may", "might", "must", "have", "has",
    "had", "isn't", "aren't", "don't", "doesn't", "didn't", "can't", "won't",
    "wouldn't", "shouldn't", "couldn't", "haven't", "hasn't", "what's",
    "where's", "who's", "how's",
}

# Words that open a sentence and are followed by a comma: "Hello, I am ...".
INTRO_WORDS = {
    "hello", "hi", "hey", "yes", "yeah", "okay", "ok", "sorry", "however",
    "finally", "unfortunately", "honestly",
}
# Ambiguous openers ("no problem", "please help", "well done") are left out,
# and no comma is added when the next word continues the phrase ("sorry for").
_INTRO_BLOCKERS = {"for", "to", "about", "of", "with", "and", "or", "but"}

# A comma goes before these when they join two parts of a sentence.
CONTRAST_WORDS = {"but", "yet", "however", "although", "though",
                  "instead", "otherwise"}

# "not" after these is plain negation ("do not", "is not"), so no comma.
# After anything else it marks a contrast: "improve lives, not war".
NEGATION_HOSTS = {
    "is", "are", "am", "was", "were", "be", "been", "being", "do", "does",
    "did", "can", "could", "will", "would", "should", "shall", "may", "might",
    "must", "have", "has", "had", "why", "or", "if", "whether", "and", "but",
    "i", "you", "we", "they", "he", "she", "it", "to", "of", "need", "want",
    "please", "just", "still", "really", "certainly", "probably",
}

# A closing "please" gets a comma: "Help me, please."
_TRAILING_POLITE = {"please"}


def _fix_word(word: str, at_sentence_start: bool) -> str:
    lw = word.lower()
    if at_sentence_start and lw in SENTENCE_START_CONTRACTIONS:
        return SENTENCE_START_CONTRACTIONS[lw]
    if lw in CONTRACTIONS:
        return CONTRACTIONS[lw]
    if lw == "i":
        return "I"
    return lw


def _capitalize(word: str) -> str:
    return word[:1].upper() + word[1:]


def _punctuate_sentence(words: list) -> str:
    """Punctuate one sentence given as a list of raw words."""
    words = [_fix_word(w, i == 0) for i, w in enumerate(words)]
    if not words:
        return ""
    lower = [w.lower() for w in words]
    n = len(words)

    out = []
    for i, word in enumerate(words):
        lw = lower[i]
        prev = lower[i - 1] if i > 0 else None

        needs_comma = False
        if 1 < i < n - 1:
            # Before a contrast word with words on both sides of it:
            # "tired, but happy", "improve lives, not war".
            if lw in CONTRAST_WORDS:
                needs_comma = True
            elif lw == "not" and prev not in NEGATION_HOSTS:
                needs_comma = True
        elif i == n - 1 and n > 2 and lw in _TRAILING_POLITE:
            needs_comma = True  # "Help me, please."
        if needs_comma and not out[-1].endswith(","):
            out[-1] += ","

        # Names cannot be recognised in general, but the word after
        # "name is" / "called" / "named" almost always is one.
        if (prev in ("called", "named")
                or (i > 1 and lower[i - 2] == "name" and prev == "is")):
            word = _capitalize(word)

        out.append(word)

        # After an opening greeting / interjection: "Hello, my name is ...".
        if i == 0 and n > 1 and lw in INTRO_WORDS \
                and lower[1] not in _INTRO_BLOCKERS | CONTRAST_WORDS:
            out[-1] += ","

    out[0] = _capitalize(out[0])
    end = "?" if lower[0] in QUESTION_STARTERS and n > 1 else "."
    return " ".join(out) + end


def punctuate(text: str) -> str:
    """
    Format raw fingerspelled text for display and speech.

    Existing sentence breaks (".", "?", "!") are respected; each piece is
    punctuated on its own. Returns "" for empty input.
    """
    pieces = re.split(r"(?<=[.?!])\s*", text.strip())
    sentences = []
    for piece in pieces:
        explicit_end = piece[-1] if piece and piece[-1] in "?!" else None
        words = re.sub(r"[^A-Za-z' ]+", " ", piece).split()
        if not words:
            continue
        sentence = _punctuate_sentence(words)
        if explicit_end:  # keep a mark the user typed themselves
            sentence = sentence[:-1] + explicit_end
        sentences.append(sentence)
    return " ".join(sentences)
