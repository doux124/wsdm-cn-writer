"""Rating-tag analysis for AI-written notes, from one public ratings shard.

Answers: how often do raters say "note not needed" (NNN) or other Not Helpful reasons on AI notes,
and which Helpful reasons drive CRH. Needs the f2 table built by mine_cn_data.py (cn.duckdb).

  nice python mining/ratings_tags.py --ratings ../data/raw/2026-11-24/ratings-00008.tsv --db ../data/derived/cn.duckdb
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb

NH = ["notHelpfulOther", "notHelpfulIncorrect", "notHelpfulSourcesMissingOrUnreliable",
      "notHelpfulOpinionSpeculationOrBias", "notHelpfulMissingKeyPoints", "notHelpfulOutdated",
      "notHelpfulHardToUnderstand", "notHelpfulArgumentativeOrBiased", "notHelpfulOffTopic",
      "notHelpfulSpamHarassmentOrAbuse", "notHelpfulIrrelevantSources", "notHelpfulOpinionSpeculation",
      "notHelpfulNoteNotNeeded"]
HP = ["helpfulOther", "helpfulInformative", "helpfulClear", "helpfulEmpathetic", "helpfulGoodSources",
      "helpfulUniqueContext", "helpfulAddressesClaim", "helpfulImportantContext", "helpfulUnbiasedLanguage"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratings", required=True)
    ap.add_argument("--db", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = Path(args.out or Path(args.db).parent)
    db = duckdb.connect(args.db)
    db.execute("SET threads=2; SET memory_limit='3GB'; SET preserve_insertion_order=false;")
    cols = ", ".join(["noteId", "helpfulnessLevel"] + HP + NH)
    print("loading ratings for AI notes...")
    db.execute(f"""CREATE OR REPLACE TABLE r AS
        SELECT {cols} FROM read_csv('{args.ratings}', delim='\t', header=true, quote='', escape='',
                                    all_varchar=true, ignore_errors=true, parallel=false)
        WHERE noteId IN (SELECT noteId FROM f2 WHERE is_ai)""")
    print("ratings rows on AI notes:", db.execute("SELECT COUNT(*) FROM r").fetchone()[0])
    db.execute("""CREATE OR REPLACE TABLE rr AS SELECT r.*, f2.status FROM r JOIN f2 USING (noteId)""")

    def show(name, sql):
        df = db.execute(sql).df()
        df.to_csv(out / f"{name}.csv", index=False)
        print(f"\n== {name}\n{df.to_string()}")

    show("ai_ratings_levels", """SELECT status, helpfulnessLevel, COUNT(*) n FROM rr GROUP BY 1,2 ORDER BY 1,2""")
    nh_sum = ", ".join(f"AVG(({c}='1')::INT) AS {c[len('notHelpful'):]}" for c in NH)
    show("ai_not_helpful_reasons_share", f"""SELECT status, COUNT(*) n_not_helpful_ratings, {nh_sum}
        FROM rr WHERE helpfulnessLevel='NOT_HELPFUL' GROUP BY 1""")
    hp_sum = ", ".join(f"AVG(({c}='1')::INT) AS {c[len('helpful'):]}" for c in HP)
    show("ai_helpful_reasons_share", f"""SELECT status, COUNT(*) n_helpful_ratings, {hp_sum}
        FROM rr WHERE helpfulnessLevel='HELPFUL' GROUP BY 1""")
    # Note level: share of rated AI notes where 'note not needed' is the most common Not Helpful reason
    show("ai_nnn_note_level", """
        WITH t AS (SELECT noteId, status, COUNT(*) n,
                     SUM((helpfulnessLevel='NOT_HELPFUL')::INT) nh,
                     SUM((notHelpfulNoteNotNeeded='1')::INT) nnn,
                     SUM((notHelpfulIncorrect='1')::INT) inc,
                     SUM((notHelpfulMissingKeyPoints='1')::INT) mkp,
                     SUM((notHelpfulSourcesMissingOrUnreliable='1')::INT) src,
                     SUM((notHelpfulOpinionSpeculation='1' OR notHelpfulOpinionSpeculationOrBias='1')::INT) op
                   FROM rr GROUP BY 1,2)
        SELECT status, COUNT(*) notes, AVG(n) avg_ratings,
               AVG((nnn > 0)::INT) share_any_nnn,
               AVG((nnn >= GREATEST(inc, mkp, src, op) AND nnn > 0)::INT) share_nnn_top_reason,
               AVG(nnn * 1.0 / NULLIF(n, 0)) avg_nnn_per_rating
        FROM t GROUP BY 1""")


if __name__ == "__main__":
    main()
