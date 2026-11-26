"""Mine X's public Community Notes snapshot for what makes AI-written notes reach CRH.

Inputs (public, no login): https://ton.twimg.com/birdwatch-public-data/YYYY/MM/DD/<table>/<table>-00000.zip
  notes, noteStatusHistory, userEnrollment (unzipped TSVs).
AI writers are the participants whose enrollmentState is 'apiEarnedIn'.

Usage:
  nice python mining/mine_cn_data.py --raw ../data/raw/2026-11-24 --out ../data/derived \
      --start 2026-06-01 --end 2026-11-08

Writes summary tables as CSV/JSON to --out. Note text stays local (never committed): X content and
the Community Notes data may be used for prompts/in-context examples, but not to train models.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import duckdb


def ms(date_str: str) -> int:
    return int(datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", default="2026-06-01")
    ap.add_argument("--end", default="2026-11-08", help="exclude recent notes whose status is not settled")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--memory", default="3GB")
    ap.add_argument("--reuse", action="store_true", help="reuse tables already loaded into cn.duckdb")
    args = ap.parse_args()

    raw = Path(args.raw)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    db = duckdb.connect(str(out / "cn.duckdb"))
    db.execute(f"SET threads={args.threads}; SET memory_limit='{args.memory}'; SET preserve_insertion_order=false;")

    def tsv(name: str) -> str:
        return (f"read_csv('{raw / (name + '-00000.tsv')}', delim='\t', header=true, quote='', escape='', "
                f"all_varchar=true, ignore_errors=true, parallel=false, max_line_size=10000000)")

    lo, hi = ms(args.start), ms(args.end)
    have = {r[0] for r in db.execute("SELECT table_name FROM information_schema.tables").fetchall()}
    if not (args.reuse and "f2" in have):
        load(db, tsv, lo, hi)
    n_ai = db.execute("SELECT COUNT(*) FROM ai").fetchone()[0]
    print("AI writers:", n_ai)
    analyse(db, out, n_ai, args)


def load(db, tsv, lo, hi):
    print("loading enrolment...")
    db.execute(f"""CREATE OR REPLACE TABLE ai AS
        SELECT participantId FROM {tsv('userEnrollment')} WHERE enrollmentState = 'apiEarnedIn'""")
    print("loading notes in window...")
    db.execute(f"""CREATE OR REPLACE TABLE n AS
        SELECT noteId, noteAuthorParticipantId AS author, CAST(createdAtMillis AS BIGINT) AS created_ms,
               tweetId, classification, summary, isMediaNote,
               misleadingFactualError, misleadingManipulatedMedia, misleadingOutdatedInformation,
               misleadingMissingImportantContext, misleadingUnverifiedClaimAsFact, misleadingSatire, misleadingOther
        FROM {tsv('notes')}
        WHERE TRY_CAST(createdAtMillis AS BIGINT) BETWEEN {lo} AND {hi}""")
    print("notes in window:", db.execute("SELECT COUNT(*) FROM n").fetchone()[0])

    print("loading status history...")
    db.execute(f"""CREATE OR REPLACE TABLE s AS
        SELECT noteId, currentStatus, firstNonNMRStatus,
               TRY_CAST(timestampMillisOfFirstNonNMRStatus AS BIGINT) AS first_non_nmr_ms,
               lockedStatus, currentDecidedBy
        FROM {tsv('noteStatusHistory')}
        WHERE TRY_CAST(createdAtMillis AS BIGINT) BETWEEN {lo} AND {hi}""")

    db.execute("""CREATE OR REPLACE TABLE f AS
        SELECT n.*, COALESCE(s.currentStatus, 'MISSING') AS status, s.first_non_nmr_ms, s.lockedStatus,
               (n.author IN (SELECT participantId FROM ai)) AS is_ai,
               regexp_replace(n.summary, 'https?://\\S+', '', 'g') AS body,
               len(regexp_extract_all(n.summary, 'https?://\\S+')) AS n_urls,
               ((TRY_CAST(n.tweetId AS HUGEINT) >> 22) + 1288834974657) AS post_ms
        FROM n LEFT JOIN s USING (noteId)""")
    db.execute("""CREATE OR REPLACE TABLE f2 AS SELECT *,
            length(trim(body)) AS body_len,
            (created_ms - post_ms) / 3600000.0 AS hours_after_post,
            CASE WHEN first_non_nmr_ms IS NOT NULL THEN (first_non_nmr_ms - created_ms)/3600000.0 END AS hours_to_status,
            status = 'CURRENTLY_RATED_HELPFUL' AS crh,
            status = 'CURRENTLY_RATED_NOT_HELPFUL' AS crnh
        FROM f""")



def analyse(db, out, n_ai, args):
    results = {}

    def q(name: str, sql: str):
        df = db.execute(sql).df()
        df.to_csv(out / f"{name}.csv", index=False)
        results[name] = df
        print(f"\n== {name}\n{df.to_string(max_rows=60, max_colwidth=60)}")
        return df

    q("overall_by_author_type", """
        SELECT is_ai, COUNT(*) notes, AVG(crh::INT) crh_rate, AVG(crnh::INT) crnh_rate,
               AVG((status='NEEDS_MORE_RATINGS')::INT) nmr_rate, COUNT(DISTINCT author) writers
        FROM f2 GROUP BY is_ai""")
    q("ai_by_classification", """
        SELECT classification, COUNT(*) notes, AVG(crh::INT) crh_rate, AVG(crnh::INT) crnh_rate
        FROM f2 WHERE is_ai GROUP BY 1 ORDER BY 2 DESC""")
    q("ai_by_month", """
        SELECT strftime(to_timestamp(created_ms/1000), '%Y-%m') AS mon, COUNT(*) notes,
               AVG(crh::INT) crh_rate, AVG(crnh::INT) crnh_rate, COUNT(DISTINCT author) writers
        FROM f2 WHERE is_ai GROUP BY 1 ORDER BY 1""")
    q("ai_by_length", """
        SELECT (body_len // 40) * 40 AS len_bucket, COUNT(*) notes, AVG(crh::INT) crh_rate, AVG(crnh::INT) crnh_rate
        FROM f2 WHERE is_ai AND classification='MISINFORMED_OR_POTENTIALLY_MISLEADING'
        GROUP BY 1 ORDER BY 1""")
    q("human_by_length", """
        SELECT (body_len // 40) * 40 AS len_bucket, COUNT(*) notes, AVG(crh::INT) crh_rate, AVG(crnh::INT) crnh_rate
        FROM f2 WHERE NOT is_ai AND classification='MISINFORMED_OR_POTENTIALLY_MISLEADING'
        GROUP BY 1 ORDER BY 1""")
    q("ai_by_url_count", """
        SELECT LEAST(n_urls, 5) n_urls, COUNT(*) notes, AVG(crh::INT) crh_rate, AVG(crnh::INT) crnh_rate
        FROM f2 WHERE is_ai AND classification='MISINFORMED_OR_POTENTIALLY_MISLEADING' GROUP BY 1 ORDER BY 1""")
    q("ai_by_latency", """
        SELECT CASE WHEN hours_after_post < 1 THEN 'a <1h' WHEN hours_after_post < 3 THEN 'b 1-3h'
                    WHEN hours_after_post < 6 THEN 'c 3-6h' WHEN hours_after_post < 12 THEN 'd 6-12h'
                    WHEN hours_after_post < 24 THEN 'e 12-24h' WHEN hours_after_post < 72 THEN 'f 1-3d'
                    ELSE 'g >3d' END AS latency, COUNT(*) notes, AVG(crh::INT) crh_rate, AVG(crnh::INT) crnh_rate
        FROM f2 WHERE is_ai AND classification='MISINFORMED_OR_POTENTIALLY_MISLEADING' GROUP BY 1 ORDER BY 1""")
    q("ai_time_to_status", """
        SELECT status, COUNT(*) n, quantile_cont(hours_to_status, 0.5) median_h, quantile_cont(hours_to_status, 0.9) p90_h
        FROM f2 WHERE is_ai AND hours_to_status IS NOT NULL GROUP BY 1""")
    q("ai_by_tag", """
        SELECT tag, COUNT(*) notes, AVG(crh::INT) crh_rate, AVG(crnh::INT) crnh_rate FROM (
          SELECT crh, crnh, UNNEST([
            CASE WHEN misleadingFactualError='1' THEN 'factual_error' END,
            CASE WHEN misleadingManipulatedMedia='1' THEN 'manipulated_media' END,
            CASE WHEN misleadingOutdatedInformation='1' THEN 'outdated_information' END,
            CASE WHEN misleadingMissingImportantContext='1' THEN 'missing_important_context' END,
            CASE WHEN misleadingUnverifiedClaimAsFact='1' THEN 'disputed_claim_as_fact' END,
            CASE WHEN misleadingSatire='1' THEN 'misinterpreted_satire' END,
            CASE WHEN misleadingOther='1' THEN 'other' END]) AS tag
          FROM f2 WHERE is_ai AND classification='MISINFORMED_OR_POTENTIALLY_MISLEADING')
        WHERE tag IS NOT NULL GROUP BY 1 ORDER BY 2 DESC""")
    q("ai_by_media_note", """
        SELECT isMediaNote, COUNT(*) notes, AVG(crh::INT) crh_rate, AVG(crnh::INT) crnh_rate
        FROM f2 WHERE is_ai GROUP BY 1""")

    # Domains (first URL domain and any-URL domain)
    db.execute("""CREATE OR REPLACE TABLE dom AS
        SELECT noteId, crh, crnh, is_ai, lower(regexp_replace(d, '^www\\.', '')) AS domain
        FROM (SELECT noteId, crh, crnh, is_ai,
                     UNNEST(regexp_extract_all(summary, 'https?://([^/\\s?#]+)', 1)) AS d
              FROM f2 WHERE classification='MISINFORMED_OR_POTENTIALLY_MISLEADING')""")
    q("ai_domains", """
        SELECT domain, COUNT(DISTINCT noteId) notes, AVG(crh::INT) crh_rate, AVG(crnh::INT) crnh_rate
        FROM dom WHERE is_ai GROUP BY 1 HAVING COUNT(DISTINCT noteId) >= 150 ORDER BY 2 DESC LIMIT 80""")
    q("human_domains", """
        SELECT domain, COUNT(DISTINCT noteId) notes, AVG(crh::INT) crh_rate, AVG(crnh::INT) crnh_rate
        FROM dom WHERE NOT is_ai GROUP BY 1 HAVING COUNT(DISTINCT noteId) >= 150 ORDER BY 2 DESC LIMIT 60""")

    # Phrasing features (body only)
    feats = {
        "opens_according_to": "^\\s*according to",
        "opens_the_video_image": "^\\s*(the|this) (video|image|photo|clip|picture|footage)",
        "opens_this_post": "^\\s*this (post|claim|tweet)",
        "opens_there_is_no": "^\\s*there is no",
        "hedge_appears": "\\b(appears|appear to|seems|likely|reportedly)\\b",
        "no_evidence": "\\bno (evidence|record|credible)",
        "ai_generated": "\\b(ai[- ]generated|generated by ai|deepfake|digitally (altered|created))\\b",
        "old_recycled": "\\b(from 20[0-2][0-9]|recycled|old (video|footage|photo)|years ago|not recent)\\b",
        "satire_parody": "\\b(satire|satirical|parody|joke account)\\b",
        "has_number": "[0-9]",
        "has_percent": "[0-9]%|percent",
        "has_quote_marks": "[\"“”]",
        "mentions_official_data": "\\b(data|statistics|census|bureau|report)\\b",
        "attributes_source": "\\b(according to|reported|reports|states|said|confirmed|shows)\\b",
        "first_person": "\\b(i|we|our|my)\\b",
        "note_not_needed": "^\\s*(note not needed|nnn)\\b",
        "multi_sentence": "\\.\\s+[A-Z]",
    }
    rows = []
    for name, rx in feats.items():
        r = db.execute(f"""
            SELECT regexp_matches(lower(body), '{rx}') AS has, COUNT(*) n, AVG(crh::INT) crh, AVG(crnh::INT) crnh
            FROM f2 WHERE is_ai AND classification='MISINFORMED_OR_POTENTIALLY_MISLEADING' GROUP BY 1""").fetchall()
        d = {bool(h): (n, c, nh) for h, n, c, nh in r}
        y, nn = d.get(True, (0, None, None)), d.get(False, (0, None, None))
        rows.append({"feature": name, "n_with": y[0], "crh_with": y[1], "crnh_with": y[2],
                     "n_without": nn[0], "crh_without": nn[1], "crnh_without": nn[2]})
    import pandas as pd
    feat_df = pd.DataFrame(rows)
    feat_df.to_csv(out / "ai_phrasing_features.csv", index=False)
    print("\n== ai_phrasing_features\n" + feat_df.to_string())

    topics = {
        "us_politics": "\\b(trump|biden|harris|vance|democrat|republican|gop|congress|senate|election|ballot|maga)\\b",
        "immigration": "\\b(immigra|migrant|ice|deport|border|asylum)",
        "israel_gaza_iran": "\\b(israel|gaza|hamas|idf|iran|hezbollah|palestin)",
        "russia_ukraine": "\\b(russia|ukrain|putin|zelensk|kremlin)",
        "health_vaccines": "\\b(vaccin|covid|cdc|fda|cancer|autism|measles)",
        "crime_violence": "\\b(shooting|shot|killed|murder|police|arrest|stabb)",
        "economy": "\\b(inflation|gdp|tariff|jobs report|unemployment|stock|economy|price)",
        "sports": "\\b(nfl|nba|fifa|football|soccer|match|goal|player)\\b",
        "celebrity_entertainment": "\\b(actor|singer|celebrity|movie|album|concert)\\b",
        "science_climate": "\\b(climate|temperature|nasa|space|earthquake|hurricane|weather)\\b",
        "ai_tech": "\\b(chatgpt|openai|grok|elon|tesla|spacex|ai model)\\b",
        "media_provenance": "\\b(video|image|photo|footage|clip)\\b",
    }
    trows = []
    for name, rx in topics.items():
        r = db.execute(f"""
            SELECT COUNT(*) n, AVG(crh::INT), AVG(crnh::INT) FROM f2
            WHERE is_ai AND classification='MISINFORMED_OR_POTENTIALLY_MISLEADING'
              AND regexp_matches(lower(body), '{rx}')""").fetchone()
        trows.append({"topic": name, "n": r[0], "crh_rate": r[1], "crnh_rate": r[2]})
    topic_df = pd.DataFrame(trows).sort_values("n", ascending=False)
    topic_df.to_csv(out / "ai_topics.csv", index=False)
    print("\n== ai_topics\n" + topic_df.to_string())

    q("ai_top_writers", """
        SELECT author[:10] AS writer, COUNT(*) notes, SUM(crh::INT) crh, AVG(crh::INT) crh_rate, AVG(crnh::INT) crnh_rate,
               quantile_cont(body_len, 0.5) med_len, AVG(n_urls) avg_urls,
               quantile_cont(hours_after_post, 0.5) med_hours_after_post
        FROM f2 WHERE is_ai GROUP BY author HAVING COUNT(*) >= 200 ORDER BY crh DESC LIMIT 25""")
    q("ai_openers", """
        SELECT lower(array_to_string(list_slice(string_split(trim(body), ' '), 1, 3), ' ')) AS opener,
               COUNT(*) n, AVG(crh::INT) crh_rate, AVG(crnh::INT) crnh_rate
        FROM f2 WHERE is_ai AND classification='MISINFORMED_OR_POTENTIALLY_MISLEADING'
        GROUP BY 1 HAVING COUNT(*) >= 300 ORDER BY 2 DESC LIMIT 40""")
    q("posts_with_any_crh_vs_ai_notes", """
        WITH p AS (SELECT tweetId, MAX(crh::INT) any_crh, COUNT(*) n_notes, SUM(is_ai::INT) n_ai
                   FROM f2 GROUP BY tweetId)
        SELECT (n_ai > 0) has_ai_note, COUNT(*) posts, AVG(any_crh) any_crh_rate, AVG(n_notes) avg_notes
        FROM p GROUP BY 1""")

    # Exemplars (local only): CRH and CRNH AI notes, sampled
    ex = db.execute("""
        SELECT noteId, tweetId, status, body_len, n_urls, summary FROM f2
        WHERE is_ai AND classification='MISINFORMED_OR_POTENTIALLY_MISLEADING' AND status IN
              ('CURRENTLY_RATED_HELPFUL','CURRENTLY_RATED_NOT_HELPFUL')
        USING SAMPLE reservoir(4000 ROWS) REPEATABLE (7)""").df()
    with open(out / "exemplars_ai_local.jsonl", "w") as fh:
        for rec in ex.to_dict(orient="records"):
            fh.write(json.dumps(rec, default=str) + "\n")
    print(f"\nwrote {len(ex)} exemplar rows (local only)")

    summary = {k: v.to_dict(orient="records") for k, v in results.items()}
    summary["phrasing_features"] = feat_df.to_dict(orient="records")
    summary["topics"] = topic_df.to_dict(orient="records")
    summary["n_ai_writers"] = n_ai
    summary["window"] = [args.start, args.end]
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print("done")


if __name__ == "__main__":
    main()
