"""lsb-0010-01: note links, level 0 ("lazy graph"), release 3.1.0.

The level 0 mechanics is checked without transport (the delivery in memory_get/REST —
the next statement): KNN over the FULL note vector (`SearchService.similar_notes`,
without a namespace filter) and the cutoffs/output shape of `LinksService.related`
(FR-1.1…FR-1.6):

* links come only from OTHER namespaces (the own node is excluded);
* the LINK_TOP cap (3) and the sorting by descending closeness;
* the LINK_LAZY_THRESHOLD threshold — the boundary is inclusive; below the threshold a candidate does not pass
  (where the test raises it above the default, LINK_COSINE_THRESHOLD is raised
  with it — the 3.1.0 invariant: the lazy threshold is not above the link threshold);
* the note itself and the soft-deleted ones are excluded; a note of a deleted node is excluded;
* a note without a vector (`vector_status='pending'`) gives an empty list without an error
  (the absence of links is not an error and not a reason for a hint);
* a note without links → an empty list;
* an item is exactly {id, title, namespace, chars}, `chars` = len(full text);
* the KNN goes WITHOUT a namespace filter: a note far by node but close by vector
  is found.

Vectors are set explicitly (`app.storage.vectors`) — the cosines are deterministic, without
network and without LLM (this code has no models at all).
"""

from __future__ import annotations

import pytest

from app.config import get_settings
from app.services import build_services
from app.services.links import LinksService
from app.services.namespaces import NamespaceService
from app.services.search import SearchService
from app.storage import vectors
from app.storage.db import init_db, session

DIM = 8  # a small dimension: the cosines are set explicitly by vector
SOURCE = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def _vec(cosine: float) -> list[float]:
    """A unit vector with the given cosine to SOURCE (the second dimension)."""
    return [cosine, (1.0 - cosine * cosine) ** 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


# (id, title, namespace, text, vector | None, deleted_at)
NOTES = [
    (1, "Source", "default", "исходная заметка про реестр", SOURCE, None),
    (2, "Closest", "work", "ближайшая заметка", _vec(1.0), None),
    (3, "Mid", "projects", "средняя заметка", _vec(0.8), None),
    (4, "Low", "work", "низкая близость", _vec(0.6), None),
    (5, "Zero", "projects", "нулевая близость", _vec(0.0), None),
    (6, "SameNode", "default", "заметка того же узла", _vec(1.0), None),
    (7, "GhostNode", "ghost", "заметка удалённого узла", _vec(1.0), None),
    (8, "Trashed", "work", "заметка в корзине", _vec(1.0), "2026-01-01T00:00:00Z"),
    (9, "Pending", "default", "заметка без вектора", None, None),
    (10, "Second", "work", "вторая по близости", _vec(0.9), None),
    (11, "Third", "projects", "третья по близости", _vec(0.7), None),
]


@pytest.fixture
def seeded(monkeypatch: pytest.MonkeyPatch):
    """A DB with the work/projects nodes (default — the system one) and notes with vectors."""
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    get_settings.cache_clear()
    init_db(get_settings())
    settings = get_settings()
    namespaces = NamespaceService(settings)
    namespaces.create("work", "Рабочие заметки.")
    namespaces.create("projects", "Личные проекты.")
    with session(settings) as conn:
        for note_id, title, namespace, text, vector, deleted in NOTES:
            conn.execute(
                "INSERT INTO notes "
                "(id, title, text, namespace, vector_status, deleted_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    note_id,
                    title,
                    text,
                    namespace,
                    "ok" if vector is not None else "pending",
                    deleted,
                ),
            )
            if vector is not None:
                vectors.upsert(conn, note_id, vector, namespace)
    return settings


def _links(monkeypatch: pytest.MonkeyPatch, **env: str) -> LinksService:
    """LinksService on the overridden environment (threshold/pool/cap)."""
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    settings = get_settings()
    return LinksService(settings, search=SearchService(settings))


class TestRelatedLevel0:
    """`LinksService.related` — level 0 (KNN + cutoffs + output shape)."""

    def test_other_namespaces_only_and_ceiling(
        self, seeded, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The own node is excluded; the cap is 3; the order is by descending closeness."""
        related = _links(monkeypatch).related(1)
        # Candidates ≥ 0.50: 2/10/3/11/4; 6 (the same node), 7 (a deleted node),
        # 8 (trash) are cut off; the cap leaves the three closest in order.
        assert [item["id"] for item in related] == [2, 10, 3]
        assert all(item["namespace"] != "default" for item in related)

    def test_far_by_node_close_by_vector_is_found(
        self, seeded, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The source is in default, the close one is in projects: the KNN without a namespace filter
        (a filter by the default subtree would have returned nothing)."""
        ids = [item["id"] for item in _links(monkeypatch).related(1, limit=10)]
        assert 3 in ids  # namespace=projects, cosine 0.8

    def test_threshold_boundary_is_inclusive(
        self, seeded, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A candidate exactly at the threshold (cosine 1.0 at threshold 1.0) stays."""
        related = _links(
            monkeypatch, LINK_LAZY_THRESHOLD="1.0", LINK_COSINE_THRESHOLD="1.0"
        ).related(1)
        assert [item["id"] for item in related] == [2]

    def test_candidate_below_threshold_is_dropped(
        self, seeded, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Threshold 0.85: 3 (0.8) and below do not pass, 10 (0.9) passes."""
        related = _links(
            monkeypatch, LINK_LAZY_THRESHOLD="0.85", LINK_COSINE_THRESHOLD="0.85"
        ).related(1)
        assert [item["id"] for item in related] == [2, 10]

    def test_item_shape_and_chars(
        self, seeded, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An item is exactly {id, title, namespace, chars}; chars = len(text)."""
        related = _links(monkeypatch).related(1)
        closest = related[0]
        assert set(closest) == {"id", "title", "namespace", "chars"}
        assert closest["id"] == 2
        assert closest["title"] == "Closest"
        assert closest["namespace"] == "work"
        assert closest["chars"] == len("ближайшая заметка")

    def test_pending_source_gives_empty_without_error(
        self, seeded, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A note without a ready vector — an empty list, without an error."""
        assert _links(monkeypatch).related(9) == []

    def test_no_links_gives_empty(
        self, seeded, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No candidates above the threshold (threshold 1.0, nobody has a cosine of 1.0)."""
        assert _links(
            monkeypatch, LINK_LAZY_THRESHOLD="1.0", LINK_COSINE_THRESHOLD="1.0"
        ).related(5) == []

    def test_limit_lowers_but_never_raises_ceiling(
        self, seeded, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`limit` lowers the cap, but does not raise it above LINK_TOP (FR-1.1)."""
        assert len(_links(monkeypatch).related(1, limit=2)) == 2
        assert len(_links(monkeypatch).related(1, limit=10)) == 3


class TestSimilarNotes:
    """`SearchService.similar_notes` — KNN over the full note vector."""

    def test_returns_close_active_candidates_without_namespace_filter(
        self, seeded, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without a namespace filter, descending; the note itself and trash are cut off."""
        search = _links(monkeypatch)._search
        results = search.similar_notes(1, 20, 0.50)
        ids = [note_id for note_id, _ in results]
        # 6/7 — from other nodes (there is no namespace filter); 8 — trash, 5 — below the threshold.
        assert set(ids) == {2, 3, 4, 6, 7, 10, 11}
        assert 1 not in ids  # the note itself
        assert 8 not in ids  # soft-deleted
        assert 5 not in ids  # below the threshold (cosine 0.0)
        cosines = [cosine for _, cosine in results]
        assert cosines == sorted(cosines, reverse=True)
        assert {note_id for note_id, cosine in results if cosine == 1.0} == {2, 6, 7}

    def test_threshold_is_inclusive(
        self, seeded, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A candidate with a cosine of exactly 1.0 at threshold 1.0 stays."""
        results = _links(monkeypatch)._search.similar_notes(1, 20, 1.0)
        assert {note_id for note_id, _ in results} == {2, 6, 7}

    def test_pool_caps_results(self, seeded, monkeypatch: pytest.MonkeyPatch) -> None:
        results = _links(monkeypatch)._search.similar_notes(1, 2, 0.50)
        assert len(results) == 2

    def test_pending_and_unknown_note_give_empty(
        self, seeded, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No vector / no note — an empty list, without an error (FR-1.5)."""
        search = _links(monkeypatch)._search
        assert search.similar_notes(9, 20, 0.50) == []
        assert search.similar_notes(999, 20, 0.50) == []


def test_build_services_wires_shared_search(
    test_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """`build_services` puts LinksService on top of the shared search instance."""
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    get_settings.cache_clear()
    services = build_services(get_settings())
    assert isinstance(services.links, LinksService)
    assert services.links._search is services.search
