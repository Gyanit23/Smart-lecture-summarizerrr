"""Small, dependency-free NLP helpers (no model/corpus downloads needed)."""
import re

STOPWORDS = set(
    """a about above after again against all also am an and any are as at be because been before
    being below between both but by can cannot could did do does doing down during each few for from
    further had has have having he her here hers him his how i if in into is it its itself just me
    more most my no nor not of off on once only or other our ours out over own same she should so
    some such than that the their theirs them then there these they this those through to too under
    until up very was we were what when where which while who whom why will with would you your
    yours however therefore thus hence like many much may might must often usually every get gets got
    make makes made use uses using say said says see seen well way ways thing things lot really
    actually basically don't doesn't isn't aren't can't won't it's that's there's""".split()
)

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-']*|\d+")
_ABBR_RE = re.compile(r"\b(?:e\.g|i\.e|vs|dr|mr|mrs|ms|prof|fig)\.", re.IGNORECASE)
_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]*[A-Z0-9])")


def clean_text(text: str) -> str:
    return " ".join((text or "").split())


def content_words(text: str) -> list[str]:
    """Lower-cased meaningful words (stop-words, numbers and 1-2 letter tokens removed)."""
    words = []
    for tok in _TOKEN_RE.findall(text):
        w = re.sub(r"'s$", "", tok.lower().strip("'-"))
        if len(w) > 2 and w not in STOPWORDS and not w.isdigit():
            words.append(w)
    return words


def split_sentences(text: str) -> list[str]:
    sentences: list[str] = []
    for para in re.split(r"\n\s*\n", (text or "").replace("\r", "\n")):
        para = " ".join(para.split())
        if not para:
            continue
        para = _ABBR_RE.sub(lambda m: m.group(0).replace(".", "<dot>"), para)
        for s in _BOUNDARY_RE.split(para):
            s = s.replace("<dot>", ".").strip()
            if s:
                sentences.append(s)
    # Speech-to-text output without punctuation: fall back to fixed-size chunks.
    if len(sentences) == 1 and len(sentences[0].split()) > 40:
        words = sentences[0].split()
        sentences = [" ".join(words[i : i + 22]) for i in range(0, len(words), 22)]
    return sentences


def lcfirst(s: str) -> str:
    return s[:1].lower() + s[1:] if s else s
