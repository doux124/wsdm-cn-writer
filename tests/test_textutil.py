from cnwriter.textutil import (assemble_note, counted_length, evaluator_url_tokens, lint_note, normalise_body,
                               quote_found, snowflake_ms)


def test_counted_length_ignores_urls():
    text = assemble_note("Short body.", ["https://example.com/a/very/long/path/that/is/not/counted"])
    assert counted_length(text) == len("Short body.") + 1


def test_lint_accepts_clean_note():
    ok, problems = lint_note("The eclipse lasts about 82 minutes, according to the space agency.",
                             ["https://science.example.gov/x"])
    assert ok, problems


def test_lint_rejects_hashtag_mention_emoji_first_person():
    for body, key in [("Fake news #hoax", "hashtag"), ("Ask @someone about it", "mention"),
                      ("This is wrong \U0001F602", "emoji"), ("We found that it is wrong.", "first_person")]:
        ok, problems = lint_note(body, ["https://a.example.com"])
        assert not ok and any(p.startswith(key) for p in problems), (body, problems)


def test_lint_rejects_banned_opener_and_opinion_label():
    ok, p = lint_note("This post is misleading. The bridge is open.", ["https://a.example.com"])
    assert not ok and "banned_opener" in p
    ok, p = lint_note("The tax claim is opinion, but the numbers are off.", ["https://a.example.com"])
    assert not ok and "opinion_label" in p


def test_lint_flags_url_like_tokens_the_evaluator_would_fetch():
    # "said.The" (missing space) and "Node.js" look like URLs to X's evaluator regex
    ok, p = lint_note("Officials said.The bridge is open.", ["https://a.example.com"])
    assert not ok and any(x.startswith("url_like_token_in_body") for x in p)


def test_lint_requires_url_and_length():
    ok, p = lint_note("No link here.", [])
    assert not ok and "no_url" in p
    ok, p = lint_note("x" * 300, ["https://a.example.com"])
    assert not ok and any(x.startswith("too_long") for x in p)


def test_normalise_strips_urls_and_markdown():
    assert normalise_body("**Bold** claim https://evil.example.com here") == "Bold claim here"


def test_evaluator_tokens_match_x_regex_behaviour():
    toks = evaluator_url_tokens("See https://apnews.com/article/x. Also reuters.com")
    flat = [v for vs in toks for v in vs]
    assert "https://apnews.com/article/x" in flat and "reuters.com" in flat


def test_quote_found():
    src = "Totality will last about 82 minutes, officials said."
    assert quote_found("will last about 82 minutes", src)
    assert not quote_found("the dam failed due to sabotage", src)


def test_snowflake_ms():
    # 2026 snowflakes decode to 2026 timestamps
    ms = snowflake_ms("1993456789012345601")
    assert 1.75e12 < ms < 1.85e12


def test_describes_media_flags_what_the_media_shows_only():
    from cnwriter.textutil import describes_media
    for body in ("The images show Tom Holland wearing a suit jacket and shirt, not shirtless.",
                 "This video shows a 2023 flood, not this week's storm.",
                 "The photo does not show the president.",
                 "The man seen in the video is a local actor.",
                 "In the clip, the crowd is in Madrid."):
        assert describes_media(body), body
    for body in ("The video is AI-generated. Lil Wayne's team confirmed the footage is fake.",
                 "This photo is from 2019, not 2026, according to Reuters.",
                 "The total lunar eclipse on December 1, 2026 lasts about 82 minutes, not three days.",
                 ""):
        assert not describes_media(body), body


def test_leads_with_pending_status():
    # 2026-12-13: both Not Helpful notes rested on absence or pending status
    from cnwriter.textutil import leads_with_pending_status as f
    assert f("Vasco and the player's camp have agreed, but Al-Hilal has not yet approved the loan deal, ESPN reported.")
    assert f("A Justiça concedeu liminar, mas não há confirmação de acordo com o Flamengo. O clube monitora a situação.")
    assert f("No official announcement states that fans will be ejected. The tour page contains no such rule.")
    assert f("There is no evidence that the mayor resigned. He spoke at a council meeting on 3 Dec.")
    assert f("公式発表はなく、まだ確認されていない。")
    # 2026-12-16: "no X has been released" (the JEPA note) is the same kind of claim
    assert f("As of December 14, 2026, no code or model weights have been released for the claimed JEPA solution.")
    assert f("No date has been officially announced for the album.")
    # a concrete fact first passes, even with an absence statement later
    assert not f("These images are AI-generated. Taylor Swift and Travis Kelce have not announced a pregnancy.")
    assert not f("Titanium dioxide (E171) was banned in the EU from August 7, 2022, not 2028.")
    assert not f("The video shows a campus debate, not a shooting. The claim that he was killed is false.")
    assert not f("The images show a 2019 protest in Paris; no one was arrested at the event.")
    assert not f("")


def test_is_homepage_url():
    from cnwriter.textutil import is_homepage_url
    for u in ("https://vendedorquenoduerme.vercel.app/", "https://example.com", "https://www.example.com/en/",
              "https://example.com/index.html"):
        assert is_homepage_url(u), u
    for u in ("https://theancientsky.com/science/ai-money-bot-scams/", "https://example.com/?p=123",
              "https://www.pyramidsolver.com/anomalies/149"):
        assert not is_homepage_url(u), u
