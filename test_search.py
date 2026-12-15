import os
import tempfile
import unittest

os.environ.setdefault("SOYBRARY_DATA_DIR", tempfile.mkdtemp(prefix="soybrary-test-"))

import library  # noqa: E402
import search  # noqa: E402

POSTS = [
    # id, tags, variant, subvariant, uploader
    (1, "gapejak smug glasses", "cobson", None, "anon1"),
    (2, "gapejak angry", "chudjak", "hdr", "anon2"),
    (3, "pointing text", "cobson", "wide", "soyteen"),
    (4, "big_boy stubble", None, None, "anon1"),
    (5, "coal", "markiplier", None, "poster3"),
]


def seed(db):
    for pid, tags, variant, subvariant, uploader in POSTS:
        db.save_post(pid, "completed", tags=tags, variant=variant,
                     subvariant=subvariant, uploader=uploader,
                     mime_type="image/png", extension="png")
    db.save_post(99, "failed", tags="gapejak")


class SearchTestCase(unittest.TestCase):
    def setUp(self):
        self.db = library.Database(":memory:")
        seed(self.db)
        self.conn = self.db.conn
        search.invalidate_counts()

    def tearDown(self):
        self.db.close()

    def ids(self, q, use_like=False):
        plan = search.build_like_query(q) if use_like else search.build_query(q, self.conn)
        rows = self.conn.execute(plan.select_sql, plan.params).fetchall()
        total = self.conn.execute(plan.count_sql, plan.params).fetchone()[0]
        self.assertEqual(total, len(rows))
        return {row[0] for row in rows}


class TestParseTerms(unittest.TestCase):
    def test_classifies_terms(self):
        self.assertEqual(
            search.parse_terms("gapejak variant:cobson subvariant:hdr 1234"),
            [("general", "gapejak"), ("variant", "cobson"),
             ("subvariant", "hdr"), ("id", "1234")])

    def test_bare_prefix_is_a_general_term(self):
        self.assertEqual(search.parse_terms("variant:"), [("general", "variant:")])

    def test_empty_query(self):
        self.assertEqual(search.parse_terms("   "), [])

    def test_digits_beyond_the_id_range_are_text(self):
        # SQLite ids are signed 64-bit; a longer digit run can only be tag text,
        # and casting it to an id raises OverflowError out of sqlite3.
        for term in ("9" * 40, str(2 ** 63)):
            self.assertEqual(search.parse_terms(term), [("general", term)], term)

    def test_largest_representable_id_is_still_an_id(self):
        term = str(2 ** 63 - 1)
        self.assertEqual(search.parse_terms(term), [("id", term)])

    def test_digits_int_cannot_parse_are_text(self):
        # str.isdigit() accepts characters int() rejects, such as superscripts.
        for term in ("²", "³"):
            self.assertEqual(search.parse_terms(term), [("general", term)], term)


class TestQueryResults(SearchTestCase):
    def test_empty_query_returns_completed_posts(self):
        self.assertEqual(self.ids(""), {1, 2, 3, 4, 5})

    def test_excludes_unfinished_posts(self):
        self.assertNotIn(99, self.ids("gapejak"))

    def test_general_tag(self):
        self.assertEqual(self.ids("gapejak"), {1, 2})

    def test_is_case_insensitive(self):
        self.assertEqual(self.ids("GaPeJaK"), self.ids("gapejak"))

    def test_terms_are_anded(self):
        self.assertEqual(self.ids("gapejak glasses"), {1})

    def test_variant_prefix(self):
        self.assertEqual(self.ids("variant:cobson"), {1, 3})

    def test_subvariant_prefix(self):
        self.assertEqual(self.ids("subvariant:hdr"), {2})

    def test_uploader(self):
        self.assertEqual(self.ids("anon1"), {1, 4})

    def test_id_term_matches_post_id(self):
        self.assertEqual(self.ids("3"), {3})


    def test_underscored_tag(self):
        self.assertEqual(self.ids("big_boy"), {4})

    def test_no_match(self):
        self.assertEqual(self.ids("nothinghere"), set())

    def test_newest_first(self):
        plan = search.build_query("", self.conn)
        rows = self.conn.execute(plan.select_sql, plan.params).fetchall()
        self.assertEqual([r[0] for r in rows], [5, 4, 3, 2, 1])

    def test_fts_results_ordered_newest_first(self):
        plan = search.build_query("gapejak", self.conn)
        rows = self.conn.execute(plan.select_sql, plan.params).fetchall()
        self.assertEqual([r[0] for r in rows], [2, 1])

    def test_matches_like_behaviour(self):
        for q in ("gapejak", "variant:cobson", "anon1", "gapejak glasses", "coal"):
            self.assertEqual(self.ids(q), self.ids(q, use_like=True), q)

    def test_never_returns_rows_the_scan_would_not(self):
        for q in ("gapejak", "3", "anon", "cob", "apejak", "big"):
            self.assertLessEqual(self.ids(q), self.ids(q, use_like=True), q)



class TestExactSearch(SearchTestCase):
    def test_exact_tags_and_types(self):
        self.db.save_post(6, "completed", tags="video", extension="mp4", uploader="Alice Smith")
        self.db.save_post(7, "completed", tags="video_games", extension="webm", uploader="alice")
        self.assertEqual(self.ids("video"), {6})
        self.assertEqual(self.ids("video_games"), {7})
        self.assertEqual(self.ids("mp4"), {6})
        self.assertEqual(self.ids("webm"), {7})
        self.assertEqual(self.ids("gape"), set())
        self.assertEqual(self.ids("apejak"), set())
        self.assertEqual(self.ids("tag:video"), {6})

    def test_id_and_uploader(self):
        self.db.save_post(6, "completed", tags="123", uploader="Alice Smith")
        self.assertEqual(self.ids("6"), {6})
        self.assertEqual(self.ids("id:6"), {6})
        self.assertEqual(self.ids('uploader:"alice smith"'), {6})
        self.assertEqual(self.ids('"alice smith"'), {6})
        self.assertEqual(self.ids("uploader:anon1"), {1, 4})
        self.assertEqual(self.ids("id:" + "9" * 40), set())

    def test_update_replaces_terms(self):
        self.db.save_post(1, "completed", tags="fresh", extension="mp4")
        self.assertEqual(self.ids("gapejak"), {2})
        self.assertEqual(self.ids("mp4"), {1})
        self.db.save_post(1, "failed")
        self.assertEqual(self.ids("mp4"), set())

    def test_index_is_used_for_values(self):
        plan = search.build_query("gapejak", self.conn)
        steps = [r[-1] for r in self.conn.execute("EXPLAIN QUERY PLAN " + plan.select_sql, plan.params)]
        self.assertTrue(any("SEARCH post_terms USING PRIMARY KEY" in step for step in steps), steps)

    def test_special_inputs_are_safe(self):
        for q in ("9" * 40, "²", 'quote"inside', "!!!", "*", "tag*"):
            self.assertIsInstance(self.ids(q), set)

    def test_existing_library_is_backfilled(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "legacy.db")
            db = library.Database(path)
            db.save_post(12, "completed", tags="video_games", extension="mp4", uploader="Alice")
            db.conn.execute("UPDATE posts SET tags='video_games' WHERE id=12")
            db.conn.execute("DELETE FROM library_meta WHERE key='terms_version'")
            db.conn.execute("DELETE FROM post_terms")
            db.conn.commit()
            db.close()
            db = library.Database(path)
            try:
                plan = search.build_query("mp4 uploader:alice", db.conn)
                self.assertEqual([r[0] for r in db.conn.execute(plan.select_sql, plan.params)], [12])
                self.assertEqual(db.conn.execute("SELECT tags FROM posts WHERE id=12").fetchone()[0],
                                 "video_games mp4")
            finally:
                db.close()


class TestCountCache(unittest.TestCase):
    def setUp(self):
        search.invalidate_counts()

    def tearDown(self):
        search.invalidate_counts()

    def test_roundtrip(self):
        self.assertIsNone(search.cached_count("fts:x"))
        search.store_count("fts:x", 12)
        self.assertEqual(search.cached_count("fts:x"), 12)

    def test_invalidate(self):
        search.store_count("fts:x", 12)
        search.invalidate_counts()
        self.assertIsNone(search.cached_count("fts:x"))

    def test_cache_is_bounded(self):
        for i in range(search.COUNT_CACHE_LIMIT + 5):
            search.store_count(f"fts:{i}", i)
        self.assertLessEqual(len(search._count_cache), search.COUNT_CACHE_LIMIT)



class TestTagIndex(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="soybrary-tags-")
        self.path = os.path.join(self.dir, "tags.db")
        self.db = library.Database(self.path)
        seed(self.db)
        self.index = search.TagIndex()
        self.index.build(self.path)

    def tearDown(self):
        self.db.close()

    def test_prefix_match(self):
        self.assertEqual(set(self.index.prefix_search("gape")), {"gapejak"})

    def test_ranked_by_frequency(self):
        results = self.index.prefix_search("c")
        self.assertEqual(results[0], "cobson")  # 2 posts, ahead of "coal"
        self.assertIn("coal", results)

    def test_variants_indexed_with_and_without_prefix(self):
        self.assertIn("variant:cobson", self.index.prefix_search("variant:"))
        self.assertIn("cobson", self.index.prefix_search("cob"))

    def test_subvariants_indexed(self):
        self.assertIn("subvariant:hdr", self.index.prefix_search("subvariant:h"))

    def test_limit_is_respected(self):
        self.assertLessEqual(len(self.index.prefix_search("", limit=3)), 3)

    def test_unknown_prefix(self):
        self.assertEqual(self.index.prefix_search("zzz"), [])

    def test_ignores_unfinished_posts(self):
        self.db.save_post(500, "failed", tags="neverindexed")
        self.index.build(self.path)
        self.assertEqual(self.index.prefix_search("neverindexed"), [])


if __name__ == "__main__":
    unittest.main()
