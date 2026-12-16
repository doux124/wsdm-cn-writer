"""Deterministic text checks for notes.

The URL extractor mirrors X's open-source evaluator
(twitter/communitynotes evaluator/url_evaluator.py), so anything that evaluator would treat as a
URL is also treated as a URL here. That matters because the evaluator checks EVERY URL-like token
for HTTP 200, so a stray "said.The" or "Node.js" in the note body would count as a broken link.
"""

from __future__ import annotations

import html
import re
import unicodedata
from typing import Dict, List, Tuple
from urllib.parse import urlparse

# Same pattern as X's evaluator (scheme optional, www optional, domain, 2+ letter TLD, path).
_EVAL_URL_RE = re.compile(
    r"""
    (?:https?://)?
    (?:www\.)?
    [\w\-._~%]+
    \.[a-zA-Z]{2,}
    (?:/[^\s]*)?
    """,
    re.VERBOSE,
)
_STRIP_TRAILING = ".,;:!?)]}\"'"
_HTTP_URL_RE = re.compile(r"https?://\S+")

MAX_NOTE_CHARS = 280  # X limit, URLs not counted
DEFAULT_TARGET_CHARS = 250  # our own safety margin

_BANNED_OPENERS = (
    "community note",
    "note:",
    "this post is misleading",
    "this claim is false",
    "this is false",
    "fact check",
    "fact-check:",
    "misleading.",
)
_OPINION_LABELS = (
    "is opinion",
    "is largely opinion",
    "expresses opinion",
    "as opinion",
    "the poster's view",
    "the poster's opinion",
)
_FIRST_PERSON_UPPER = re.compile(r"\b(I'm|I've|I'd|I)\b(?![.\-])")  # not "World War I." edge cases
_FIRST_PERSON_ANY = re.compile(r"\b(we|we're|we've|our|ours|my|mine|me)\b", re.I)


class _FirstPerson:
    @staticmethod
    def search(text: str):
        return _FIRST_PERSON_UPPER.search(text) or _FIRST_PERSON_ANY.search(text)


_FIRST_PERSON = _FirstPerson()
_AI_SELF_REFERENCE = re.compile(
    r"\b(as an ai|language model|i cannot|i can't browse|my search|my research|i found)\b", re.I
)


def unescape(text: str) -> str:
    return html.unescape(text)


def evaluator_url_tokens(text: str) -> List[List[str]]:
    """URL-like tokens exactly as X's evaluator extracts them (with stripped variants)."""
    out = []
    for match in _EVAL_URL_RE.findall(unescape(text)):
        variants = [match]
        stripped = match.rstrip(_STRIP_TRAILING)
        if stripped != match:
            variants.append(stripped)
        out.append(variants)
    return out


def http_urls(text: str) -> List[str]:
    return [u.rstrip(_STRIP_TRAILING) for u in _HTTP_URL_RE.findall(text)]


def strip_urls(text: str) -> str:
    return _HTTP_URL_RE.sub("", text)


def counted_length(text: str) -> int:
    """Length as X counts it for the 280 limit: URLs are not counted.

    We conservatively count each URL as 1 character (X's own collaborative generator does this).
    """
    n_urls = len(_HTTP_URL_RE.findall(text))
    return sum(_char_weight(c) for c in strip_urls(text).strip()) + n_urls


def _char_weight(ch: str) -> int:
    """twitter-text weighting: Latin, Greek, Cyrillic etc. count 1; CJK and most other scripts count 2."""
    o = ord(ch)
    if o <= 0x10FF or 0x2000 <= o <= 0x200D or 0x2010 <= o <= 0x201F or 0x2032 <= o <= 0x2037:
        return 1
    return 2


def domain_of(url: str) -> str:
    try:
        host = urlparse(url).netloc.lower()
    except ValueError:
        return ""
    if host.startswith("www."):
        host = host[4:]
    return host


_HOME_PATHS = {"", "index.html", "index.htm", "index.php", "home", "en", "es", "pt", "fr", "de", "ja", "ko"}


def is_homepage_url(url: str) -> bool:
    """A site's front page (no article path, no query): it cannot support a specific claim.
    2026-12-15: live note 2132769778809106668 cited only the front page of the site the post promoted."""
    try:
        u = urlparse(url)
    except ValueError:
        return False
    return not u.query and u.path.strip("/").lower() in _HOME_PATHS


def assemble_note(body: str, urls: List[str]) -> str:
    """Note body, blank line, then one URL per line (the layout X's own writer uses)."""
    body = normalise_body(body)
    return body + "\n\n" + "\n".join(urls)


def normalise_body(body: str) -> str:
    body = unicodedata.normalize("NFKC", body).strip()
    body = body.replace("**", "").replace("__", "")
    body = re.sub(r"[ \t]+", " ", body)
    # Remove any URLs the model put in the body: URLs are appended from verified evidence only.
    body = strip_urls(body)
    body = re.sub(r"\(\s*\)|\[\s*\]", "", body)
    body = re.sub(r"[ \t]{2,}", " ", body)
    body = re.sub(r"\s+([.,;:])", r"\1", body)
    return body.strip()


def _has_emoji(text: str) -> bool:
    for ch in text:
        cat = unicodedata.category(ch)
        if cat == "So" or 0x1F000 <= ord(ch) <= 0x1FAFF or 0x2600 <= ord(ch) <= 0x27BF:
            return True
    return False


def lint_note(body: str, urls: List[str], target_chars: int = DEFAULT_TARGET_CHARS) -> Tuple[bool, List[str]]:
    """Return (ok, problems). Hard failures make ok False."""
    problems: List[str] = []
    text = assemble_note(body, urls)
    clean_body = normalise_body(body)

    if not urls:
        problems.append("no_url")
    if not clean_body:
        problems.append("empty_body")
    n = counted_length(text)
    if n > MAX_NOTE_CHARS:
        problems.append(f"too_long:{n}")
    elif n > target_chars:
        problems.append(f"over_target:{n}")
    if "#" in clean_body:
        problems.append("hashtag")
    if "@" in clean_body:
        problems.append("mention")
    if _has_emoji(clean_body):
        problems.append("emoji")
    low = clean_body.lower()
    if any(low.startswith(p) for p in _BANNED_OPENERS):
        problems.append("banned_opener")
    if any(p in low for p in _OPINION_LABELS):
        problems.append("opinion_label")
    if _FIRST_PERSON.search(clean_body):
        problems.append("first_person")
    if _AI_SELF_REFERENCE.search(clean_body):
        problems.append("ai_self_reference")
    # Any URL-like token in the body that X's evaluator would try to fetch.
    stray = [v[0] for v in evaluator_url_tokens(clean_body)]
    if stray:
        problems.append("url_like_token_in_body:" + ",".join(stray[:3]))
    if len(set(urls)) != len(urls):
        problems.append("duplicate_url")

    hard = [p for p in problems if not p.startswith("over_target")]
    return (len(hard) == 0, problems)


def quote_found(quote: str, source_text: str, min_len: int = 12) -> bool:
    """Cheap hallucination guard: does a short quote (normalised) appear in the source text?"""

    def norm(s: str) -> str:
        s = unicodedata.normalize("NFKC", s).lower()
        s = re.sub(r"[‘’“”\"'`]", "", s)
        return re.sub(r"\s+", " ", s).strip()

    q = norm(quote)
    if len(q) < min_len:
        return False
    src = norm(source_text)
    if q in src:
        return True
    # tolerate light paraphrase at the edges: check the middle 70% of the quote
    cut = max(1, int(len(q) * 0.15))
    core = q[cut:-cut] if len(q) > 2 * cut + min_len else q
    return core in src


_MEDIA_NOUN = r"(?:image|images|photo|photos|picture|pictures|pic|video|videos|clip|footage|screenshot|screenshots|frame|frames)"
_MEDIA_DESCRIPTION = re.compile(
    r"\b(?:the|this|these|that|those)\s+" + _MEDIA_NOUN + r"\s+(?:clearly\s+|actually\s+)?(?:shows?|showed|depicts?"
    r"|appears?\s+to\s+show|is\s+of|are\s+of|does\s+not\s+show|doesn't\s+show|do\s+not\s+show|don't\s+show"
    r"|contains?|features?|captures?)\b"
    r"|\b(?:in|from)\s+the\s+" + _MEDIA_NOUN + r"\b"
    r"|\b(?:shown|seen|visible|pictured|depicted)\s+(?:in|on)\s+the\s+" + _MEDIA_NOUN + r"\b",
    re.I)


def describes_media(body: str) -> bool:
    """True if the note says what the post's photo or video shows (2026-12-05).

    Used only when the drafting model never saw the media: the shadow chain's Groq Qwen (no vision) wrote
    "The images show Tom Holland wearing a suit jacket..." about images it was never given. Statements that
    sources make about the media ("The video is AI-generated", "This photo is from 2019") do not match.
    """
    return bool(_MEDIA_DESCRIPTION.search(body or ""))


# 2026-12-13: notes whose main point is that something has NOT (yet) happened or been confirmed. Both of our Not Helpful
# notes rest on absence or pending status (Massie "the bill is not named BAAJA"; Vasco "Al-Hilal has not yet approved
# the loan deal", rated CRNH within ~12 h as the transfer moved on), and the mining found "there is no" / "no credible
# reports" openers at 5-7% CRH, the lowest of any opener. Such statements also go stale within hours.
_PENDING_STATUS = re.compile(r"""(?ix)
    \bnot\s+yet\b | \b(?:has|have|had)\s+yet\s+to\b | \byet\s+to\s+be\b
  | \b(?:has|have|had|was|were|is|are)\s+not\s+(?:yet\s+)?(?:been\s+)?(?:officially\s+)?
      (?:confirmed|announced|approved|finali[sz]ed|completed|signed|released|verified)\b
  | \b(?:hasn't|haven't|hadn't|wasn't|weren't|isn't|aren't)\s+(?:yet\s+)?(?:been\s+)?(?:officially\s+)?
      (?:confirmed|announced|approved|finali[sz]ed|completed|signed|released|verified)\b
  | \bno\s+(?:official|credible|reliable|public)\s+(?:confirmation|announcement|statement|reports?|sources?|evidence|records?)\b
  | \bno\s+(?:\w+\s+){0,6}?(?:has|have|had)\s+(?:yet\s+)?been\s+(?:officially\s+|publicly\s+)?
      (?:confirmed|announced|approved|finali[sz]ed|completed|signed|released|verified|published|made\s+public)\b
  | \bno\s+confirmation\b | \bunconfirmed\b
  | \bthere\s+(?:is|are|was|were|has\s+been)\s+no\s+(?:evidence|records?|reports?|official|confirmation|indication)\b
  | \bainda\s+n[ãa]o\b | \bn[ãa]o\s+h[áa]\s+confirma[çc][ãa]o\b | \bsem\s+confirma[çc][ãa]o\b
  | \bn[ãa]o\s+(?:foi|foram)\s+(?:oficialmente\s+)?(?:confirmad|anunciad)\w*
  | \ba[úu]n\s+no\b | \btodav[íi]a\s+no\b | \bno\s+hay\s+confirmaci[óo]n\b | \bsin\s+confirmaci[óo]n\b
  | \bno\s+(?:ha|han)\s+sido\s+(?:oficialmente\s+)?(?:confirmad|anunciad)\w*
  | \bpas\s+encore\b | \baucune\s+confirmation\b | \bnoch\s+nicht\b | \bkeine\s+best[äa]tigung\b
  | \bnon\s+ancora\b | \bhen[üu]z\b
  | まだ | 発表されていない | 確認されていない | 未確認 | 公式発表はな | 公式な発表はな
""")
_FIRST_SENTENCE = re.compile(r"^.*?(?:[.!?](?=\s|$)|[。！？]|$)", re.S)


def leads_with_pending_status(body: str) -> bool:
    """True if the note's FIRST sentence (its main point) says something has not happened, not yet been confirmed or
    announced, or that there is no evidence or report. A note that leads with a concrete fact ("These images are
    AI-generated. ... have not announced a pregnancy.") does not match."""
    m = _FIRST_SENTENCE.match((body or "").strip())
    return bool(m and _PENDING_STATUS.search(m.group(0)))


def snowflake_ms(snowflake_id: str | int) -> int:
    """Milliseconds since epoch encoded in an X snowflake ID (posts and notes)."""
    return (int(snowflake_id) >> 22) + 1288834974657


def summarise_problems(problems: List[str]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for p in problems:
        key = p.split(":")[0]
        out[key] = out.get(key, 0) + 1
    return out
