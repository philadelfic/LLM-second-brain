"""Writing the notes (Phase 8, Stage 1): save/update are instant, the vectorization is background.

Phase 3 → Phase 8: save/update no longer encode the text synchronously. The row
is written at once with vector_status='pending', and notes_vec is caught up by the background worker
(process_pending, the pending_vector queue). The fake embedder in the synchronous path
is not called at all (it is checked with a counter of the calls); the cosine dedup at
the moment of the write is gone (it moved to the background dedup of Stage 2) — the close but not
verbatim texts are both saved. Only the verbatim
duplicate is cut off synchronously (SQL/FTS) — it works without Ollama too. The save answer — no warning:
the vectorization is always in the background, and not "deferred because of a failure".

lsb-0001-01 (FR-1.1): the full vector of a note is built by the concatenation
title+text (the format f"{title}\n{text}"); a note without a title (legacy,
title IS NULL) is encoded with the plain text.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time

import pytest
from fakes import FailingEmbedder, HashEmbedder, cosine, vectorize_notes

from app.config import get_settings
from app.services.dedup import DEDUP_HINT
from app.services.notes import NoteService
from app.services.worker import BackgroundWorker
from app.storage import vectors
from app.storage.db import init_db, session


@pytest.fixture
def dim8(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings


def notes_with(dim8, embedder) -> NoteService:
    return NoteService(dim8, embedder)


@pytest.fixture
def fast_dim8(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """Like dim8, but with PENDING_RETRY_SEC=0 — a live loop of the worker without the pauses."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    monkeypatch.setenv("PENDING_RETRY_SEC", "0")
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings


# --- save: an instant write without the vectorization (Phase 8, Stage 1) ----------------


def test_save_returns_contract_without_embed(dim8) -> None:
    """Phase 8: save writes the text immediately, the encoder is not called at all."""
    embedder = FailingEmbedder()
    notes = notes_with(dim8, embedder)
    result = notes.save("Заметка о мгновенной записи")
    assert {"id", "stored", "summary_pending"} <= set(result)  # no warning (+ №28 namespace_hint)
    assert embedder.calls == []  # the synchronous embed is gone (an acceptance criterion)
    with session(dim8) as conn:
        row = conn.execute("SELECT * FROM notes WHERE id = 1").fetchone()
        assert row["vector_status"] == "pending"
        assert vectors.get_vector(conn, 1) is None  # there is no vector
        assert vectors.count(conn) == 0


def test_save_pending_then_worker_vectorizes(dim8) -> None:
    """The pending_vector queue is alive: the worker brings the note to 'ok'.

    A note without a title (the legacy path, title IS NULL): it is encoded with the plain
    text — the guard `title IS ?` passes NULL (lsb-0001 FR-1.1)."""
    notes = notes_with(dim8, HashEmbedder(8))
    text = "Заметка, которую довекторизует воркер"
    notes.save(text)
    assert BackgroundWorker(dim8, HashEmbedder(8)).process_pending() == 1
    with session(dim8) as conn:
        row = conn.execute("SELECT * FROM notes WHERE id = 1").fetchone()
        assert row["vector_status"] == "ok"
        assert vectors.get_vector(conn, 1) == pytest.approx(
            HashEmbedder(8).embed(text), abs=1e-6
        )


def test_save_with_title_vectorizes_from_title_plus_text(dim8) -> None:
    """lsb-0001 FR-1.1: the full vector of a note WITH a title is built by the
    concatenation title+text (the format f"{title}\n{text}"); without a title —
    the plain text (see test_save_pending_then_worker_vectorizes)."""
    notes = notes_with(dim8, HashEmbedder(8))
    title = "Название заметки"
    text = "Заметка с названием для фонового вектора"
    saved = notes.save(text, title=title)
    assert saved["stored"] is True
    assert vectorize_notes(dim8, HashEmbedder(8)) == 1
    with session(dim8) as conn:
        row = conn.execute(
            "SELECT * FROM notes WHERE id = ?", (saved["id"],)
        ).fetchone()
        assert row["vector_status"] == "ok"
        assert vectors.get_vector(conn, saved["id"]) == pytest.approx(
            HashEmbedder(8).embed(f"{title}\n{text}"), abs=1e-6
        )


def test_update_marks_pending_without_embed(dim8) -> None:
    """Phase 8: update does not encode synchronously — pending, without a vector, the background catches up."""
    embedder = FailingEmbedder()
    notes = notes_with(dim8, embedder)
    notes.save("Текст до правки")
    embedder.calls.clear()
    assert notes.update(1, "Текст после правки") == {
        "id": 1,
        "updated": True,
        "summary_pending": True,
    }
    assert embedder.calls == []  # update does not call the encoder
    with session(dim8) as conn:
        row = conn.execute("SELECT * FROM notes WHERE id = 1").fetchone()
        assert row["vector_status"] == "pending"
        assert vectors.get_vector(conn, 1) is None


def test_update_pending_then_worker_vectorizes(dim8) -> None:
    """The re-vectorization after an update — background: the worker writes the vector of the new text.

    An update without a title does not touch the title (title IS NULL stays) — the vector
    is built by the plain text (lsb-0001 FR-1.1)."""
    notes = notes_with(dim8, HashEmbedder(8))
    notes.save("Старый текст заметки")
    vectorize_notes(dim8, HashEmbedder(8))
    notes.update(1, "Полностью новый текст")
    assert vectorize_notes(dim8, HashEmbedder(8)) == 1
    with session(dim8) as conn:
        row = conn.execute("SELECT * FROM notes WHERE id = 1").fetchone()
        assert row["vector_status"] == "ok"
        assert vectors.get_vector(conn, 1) == pytest.approx(
            HashEmbedder(8).embed("Полностью новый текст"), abs=1e-6
        )


def test_embedding_availability_no_longer_changes_save(dim8) -> None:
    """The availability of Ollama does not affect the contract of the write anymore: the answer is the same,
    as with a live encoder; the note simply stands in the queue (NFR-3)."""
    broken = notes_with(dim8, FailingEmbedder())
    result = broken.save("Заметка без сервера векторизации")
    assert {"id", "stored", "summary_pending"} <= set(result)  # no warning (+ №28 namespace_hint)
    with session(dim8) as conn:
        row = conn.execute("SELECT * FROM notes WHERE id = 1").fetchone()
        assert row["vector_status"] == "pending"
        assert vectors.get_vector(conn, 1) is None


# --- the dedup in the synchronous path ---------------------------------------------------


def test_save_offline_verbatim_duplicate_rejected(dim8) -> None:
    """A verbatim duplicate is cut off synchronously — SQL/FTS without the vectorization."""
    notes = notes_with(dim8, FailingEmbedder())
    notes.save("Дословное повторение единственное")
    second = notes.save("Дословное повторение единственное")
    assert second["duplicated"] is True
    assert second["id"] == 1
    assert second["hint"] == DEDUP_HINT


def test_save_offline_normalized_duplicate_rejected(dim8) -> None:
    """Almost verbatim: the case/spaces are dissolved by the normalization."""
    notes = notes_with(dim8, FailingEmbedder())
    notes.save("Ежедневный  бэкап\nкластера запускается ночью")
    second = notes.save("ежедневный бэкап кластера запускается ночью")
    assert second["duplicated"] is True


def test_save_no_cosine_dedup_close_texts_both_saved(dim8) -> None:
    """The cosine dedup has gone into the background (Stage 2): the close but not verbatim texts
    are both saved. The precondition: the HashEmbedder would give the pair a cosine ≥
    DEDUP_SIMILARITY — the old save would have cut off the second one, the new one does not."""
    first_text = "Ежедневный бэкап кластера запускается ночью"
    second_text = "Ежедневный бэкап кластер запускается ночью"
    embedder = HashEmbedder(8)
    # the precondition: the old cosine dedup would have caught it (0.9487 ≥ 0.92)...
    assert cosine(embedder.embed(first_text), embedder.embed(second_text)) >= 0.92
    notes = notes_with(dim8, embedder)
    first = notes.save(first_text)
    second = notes.save(second_text)  # the word dedup does not catch it
    assert "duplicated" not in second
    assert second["id"] == first["id"] + 1


def test_save_offline_deleted_text_can_be_recreated(dim8) -> None:
    """The trash is not deduped: created → deleted → created again — a new note."""
    notes = notes_with(dim8, FailingEmbedder())
    notes.save("Заметка, которая будет удалена")
    notes.delete(1)
    result = notes.save("Заметка, которая будет удалена")
    assert "duplicated" not in result
    assert result["id"] == 2


# --- update: the edge cases (independent of the vectorization) -----------------------


def test_update_unknown_id_does_not_call_embedder(dim8) -> None:
    """A non-existent id: a soft answer; the encoder is not called (Phase 8 — and
    even on a success it would not have been called, but here it is visible at the edge of a failure)."""
    embedder = FailingEmbedder()
    notes = NoteService(dim8, embedder)
    result = notes.update(999, "Никуда не пишем")
    assert result["updated"] is False
    assert embedder.calls == []  # the encoding did not even start


def test_update_ghost_id_after_race_writes_nothing(dim8) -> None:
    """The note was deleted between the check and the UPDATE: the answer is not found, nothing is written."""
    notes = notes_with(dim8, HashEmbedder(8))
    notes.save("Единственная")
    # A simulation of the race: we delete BEFORE the update (the exists-check passes before all
    # the subsequent operations only within this test).
    notes.delete(1)
    result = notes.update(1, "Худой текст")
    assert result["updated"] is False
    with session(dim8) as conn:
        assert conn.execute("SELECT COUNT(*) FROM notes WHERE text = ?",
                            ("Худой текст",)).fetchone()[0] == 0


def test_deleted_update_rejected(dim8) -> None:
    notes = notes_with(dim8, HashEmbedder(8))
    notes.save("Удалим и не обновим")
    notes.delete(1)
    assert notes.update(1, "Любой")["updated"] is False


# --- the worker catches up the queue in a live loop (for the completeness of Stage 1) ----------------


@pytest.mark.asyncio
async def test_run_vectorizes_saved_note(fast_dim8) -> None:
    """The loop of the worker catches up the pending_vector records (save → background → 'ok')."""
    notes = notes_with(fast_dim8, FailingEmbedder())
    notes.save("текст для живого цикла векторизации")
    worker = BackgroundWorker(fast_dim8, HashEmbedder(8))
    task = asyncio.create_task(worker.run())
    status = None
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        with session(fast_dim8) as conn:
            status = conn.execute(
                "SELECT vector_status FROM notes WHERE id = 1"
            ).fetchone()[0]
        if status == "ok":
            break
        await asyncio.sleep(0.01)
    worker.stop()
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    assert status == "ok"


# --- pool 3: the atomicity of the write (the TOCTOU-verbatim dedup + the reset of the vector) ---


def test_concurrent_save_same_text_single_stored(dim8) -> None:
    """Pool 3: the TOCTOU race is dead — two parallel saves of one text
    give exactly one stored and one duplicated; in the DB there is one active row.

    Earlier find_by_text was OUTSIDE the INSERT transaction: both threads could pass
    the check and INSERT. Now the dedup and the write are one BEGIN IMMEDIATE
    (the writers are serialized by busy_timeout): the second one sees the already
    inserted row and answers duplicated — a verbatim duplicate is impossible.
    """
    notes = notes_with(dim8, HashEmbedder(8))
    text = "единственный конкурентный дословный текст для гонки"
    barrier = threading.Barrier(2)  # both start at the same time
    results: list[dict] = []

    def _save() -> None:
        barrier.wait()
        results.append(notes.save(text))

    threads = [threading.Thread(target=_save) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    stored = [r for r in results if r.get("stored") is True]
    duplicated = [r for r in results if r.get("duplicated") is True]
    assert len(stored) == 1 and len(duplicated) == 1
    with session(dim8) as conn:
        active = conn.execute(
            "SELECT COUNT(*) FROM notes "
            "WHERE deleted_at IS NULL AND text = ?",
            (text,),
        ).fetchone()[0]
    assert active == 1


def test_update_drops_stale_full_vector(dim8) -> None:
    """Pool 3: an update resets the FULL vector too (notes_vec) — in the pending window
    the note takes part only in the FTS search (ARCH §3.3), the stale vector over the
    old text feeds neither the search nor the cosine dedup; the catch-up by the worker
    returns the vector of the new text with the status ok.
    """
    notes = notes_with(dim8, HashEmbedder(8))
    old = "первый текст уникальный единственный до правки"
    new = "полностью новый текст после апдейта заметки"
    notes.save(old)
    assert vectorize_notes(dim8, HashEmbedder(8)) == 1  # there is a vector
    with session(dim8) as conn:
        assert vectors.get_vector(conn, 1) == pytest.approx(
            HashEmbedder(8).embed(old), abs=1e-6
        )
    assert notes.update(1, new)["updated"] is True
    with session(dim8) as conn:
        row = conn.execute(
            "SELECT vector_status FROM notes WHERE id = 1"
        ).fetchone()
        assert row["vector_status"] == "pending"
        assert vectors.get_vector(conn, 1) is None  # the full vector is reset
        assert vectors.count(conn) == 0  # there are 0 rows in notes_vec for this id
    assert vectorize_notes(dim8, HashEmbedder(8)) == 1  # the catch-up by the worker
    with session(dim8) as conn:
        row = conn.execute(
            "SELECT vector_status FROM notes WHERE id = 1"
        ).fetchone()
        assert row["vector_status"] == "ok"
        assert vectors.get_vector(conn, 1) == pytest.approx(
            HashEmbedder(8).embed(new), abs=1e-6
        )

