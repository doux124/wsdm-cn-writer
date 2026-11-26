from cnwriter.fetch import extract_text, is_citable_domain


def test_extract_text_keeps_article_drops_chrome():
    html = """<html><head><title>T</title><meta property="og:title" content="Real title">
    <meta property="article:published_time" content="2026-11-20T10:00:00Z"></head>
    <body><nav>Home | World | Sports</nav><script>var x = 1;</script>
    <article><p>Officials said the bridge reopened on Monday after a two-day inspection found no structural damage.</p>
    <p>Short.</p></article><footer>Copyright</footer></body></html>"""
    title, text, date = extract_text(html)
    assert title == "Real title" and date == "2026-11-20"
    assert "bridge reopened on Monday" in text
    assert "Home | World" not in text and "var x" not in text and "Copyright" not in text


def test_citable_domain_filter():
    avoid = ["x.com", "facebook.com"]
    assert not is_citable_domain("https://x.com/a/status/1", avoid)
    assert not is_citable_domain("https://m.facebook.com/post", avoid)
    assert is_citable_domain("https://apnews.com/article/1", avoid)
