"""Exact catalog search and tag suggestions."""
import bisect
import logging
import re
import sqlite3
import threading
from dataclasses import dataclass
from typing import Optional

import library

logger = logging.getLogger(__name__)
POST_FIELDS = ("id", "width", "height", "extension", "mime_type", "tags", "variant",
               "subvariant", "uploader", "date_uploaded")
MAX_POST_ID = 2 ** 63 - 1
_QUALIFIERS = {"id", "tag", "variant", "subvariant", "uploader"}


def _is_post_id(term: str) -> bool:
    if not term.isascii() or not term.isdecimal() or len(term) > 19:
        return False
    return int(term) <= MAX_POST_ID


def parse_terms(q: str) -> list[tuple[str, str]]:
    """Split on whitespace, allowing quoted values such as uploader:"name here"."""
    terms = []
    for token in re.findall(r'(?:[^\s"]+|"[^"]*(?:"|$))+', q or ""):
        key, sep, value = token.partition(":")
        if sep and key.lower() in _QUALIFIERS and value:
            kind = key.lower()
        else:
            kind, value = ("id" if _is_post_id(token) else "general"), token
        if len(value) >= 2 and value[0] == value[-1] == '"':
            value = value[1:-1]
        if value:
            terms.append((kind, value))
    return terms


@dataclass
class CatalogQuery:
    select_sql: str
    count_sql: str
    params: list
    used_fts: bool
    cache_key: str


def build_query(q: str, conn: sqlite3.Connection) -> CatalogQuery:
    """Each term matches a complete indexed value. Terms are combined with AND."""
    conditions, params = ["p.status = 'completed'"], []
    for kind, value in parse_terms(q):
        if kind == "id":
            if _is_post_id(value):
                conditions.append("p.id = ?")
                params.append(int(value))
            else:
                conditions.append("0")
        else:
            conditions.append("p.id IN (SELECT post_id FROM post_terms WHERE value = ?" +
                              (" AND kind = ?" if kind != "general" else "") + ")")
            params.append(value.casefold())
            if kind != "general":
                params.append(kind)
    fields = ", ".join("p." + field for field in POST_FIELDS)
    where = " AND ".join(conditions)
    return CatalogQuery(
        f"SELECT {fields} FROM posts p WHERE {where} ORDER BY p.id DESC",
        f"SELECT COUNT(*) FROM posts p WHERE {where}",
        params, False, "exact:" + (q or "").strip(),
    )


def build_like_query(q: str) -> CatalogQuery:
    """Compatibility entry point with the same exact matching semantics."""
    return build_query(q, None)


# ── Result counts ─────────────────────────────────────────────────────────────
# Counting matches means visiting every match, so the totals that drive
# pagination are cached until the library changes.
_count_cache: dict[str, int] = {}
_count_lock = threading.Lock()
COUNT_CACHE_LIMIT = 512


def cached_count(key: str) -> Optional[int]:
    with _count_lock:
        return _count_cache.get(key)


def store_count(key: str, total: int):
    with _count_lock:
        if len(_count_cache) >= COUNT_CACHE_LIMIT:
            _count_cache.clear()
        _count_cache[key] = total


def invalidate_counts():
    with _count_lock:
        _count_cache.clear()


# ── Tag suggestions ───────────────────────────────────────────────────────────
class TagIndex:
    """Alphabetically sorted tag list plus post counts, for autocomplete.

    Rebuilt in the background so a scrape finishing never stalls a keystroke.
    """

    def __init__(self):
        self._sorted: list[str] = []
        self._freq: dict[str, int] = {}
        self._lock = threading.Lock()
        self._building = False
        self.dirty = True

    def _scan(self, conn: sqlite3.Connection) -> dict[str, int]:
        counts: dict[str, int] = {}
        for (row,) in conn.execute(
                "SELECT tags FROM posts WHERE status = 'completed' AND tags IS NOT NULL"):
            for tok in row.split():
                t = tok.lower()
                counts[t] = counts.get(t, 0) + 1

        for column in ("variant", "subvariant"):
            for (row,) in conn.execute(
                    f"SELECT {column} FROM posts WHERE status = 'completed'"
                    f" AND {column} IS NOT NULL"):
                for tok in row.split(","):
                    t = tok.strip().lower()
                    if not t:
                        continue
                    # Indexed twice: bare for plain search, prefixed so that
                    # "variant:" autocompletes only within that category.
                    counts[f"{column}:{t}"] = counts.get(f"{column}:{t}", 0) + 1
                    counts[t] = counts.get(t, 0) + 1
        for (name,) in conn.execute(
                "SELECT uploader FROM posts WHERE status = 'completed' AND uploader IS NOT NULL"):
            name = name.strip().lower()
            if name:
                value = f'uploader:"{name}"' if any(c.isspace() for c in name) else f"uploader:{name}"
                counts[value] = counts.get(value, 0) + 1
        return counts

    def build(self, db_path=None):
        with self._lock:
            if self._building:
                return
            self._building = True
        try:
            logger.info("Building tag index...")
            conn = sqlite3.connect(str(db_path or library.DB_PATH), timeout=10.0)
            try:
                counts = self._scan(conn)
            finally:
                conn.close()
            ordered = sorted(counts.keys())
            with self._lock:
                self._freq = counts
                self._sorted = ordered
                self.dirty = False
            logger.info("Tag index built with %d unique tags", len(ordered))
        except sqlite3.Error as e:
            logger.warning("Tag index build failed: %s", e)
        finally:
            with self._lock:
                self._building = False

    def prefix_search(self, prefix: str, limit: int = 20) -> list[str]:
        """Tags starting with `prefix`, most used first."""
        if self.dirty and not self._sorted:
            self.build()
        with self._lock:
            tags, freq = self._sorted, self._freq
        p = prefix.lower()
        lo = bisect.bisect_left(tags, p)
        matches = []
        for i in range(lo, len(tags)):
            tag = tags[i]
            if not tag.startswith(p):
                break
            matches.append(tag)
        matches.sort(key=lambda t: -freq.get(t, 0))
        return matches[:limit]


tag_index = TagIndex()
