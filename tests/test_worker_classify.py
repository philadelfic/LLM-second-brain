"""Grooming (Phase 10, Step 4): classification of default notes in the worker.

After a default note (not yet classified) is summarized, the worker
marks it (domain_hint/subdomain_hint/confidence + classified_at) and, on
high confidence, auto-moves it into an existing node. Default notes only,
one pass (classified_at; a repeat — after memory_update, v2.1.1),
a classifier failure does not corrupt the data.
"""

from __future__ import annotations

import logging

import pytest
from fakes import FailingEmbedder, FixedClassifier, FixedSummarizer, HashEmbedder

from app.config import get_settings
from app.services.classifier import Classification
from app.services.namespaces import NamespaceService
from app.services.notes import NoteService
from app.services.worker import BackgroundWorker
from app.storage.db import init_db, session


@pytest.fixture
def settings(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings


def _save_default(settings, text: str) -> int:
    notes = NoteService(settings, FailingEmbedder())
    return notes.save(text)["id"]


def _row(settings, note_id: int):
    with session(settings) as conn:
        return conn.execute(
            "SELECT namespace, hint_path, confidence, "
            "classified_at, vector_status, summary_status FROM notes "
            "WHERE id = ?",
            (note_id,),
        ).fetchone()


def _worker(settings, classifier) -> BackgroundWorker:
    return BackgroundWorker(
        settings, HashEmbedder(8), FixedSummarizer(), classifier=classifier
    )


class MidMoveClassifier(FixedClassifier):
    """Fake grooming race (pool 6): while the classification runs, the operator
    moves the note into a node (update with namespace='work') — the background
    must not override the operator's move (guard `namespace='default'` in WHERE)."""

    def __init__(self, notes: NoteService, note_id: int) -> None:
        super().__init__(Classification("work", 0.95))
        self._notes = notes
        self._note_id = note_id

    def classify(self, text: str, known_nodes: list) -> Classification:
        self._notes.update(self._note_id, text, namespace="work")
        return super().classify(text, known_nodes)


class TestClassifyDefault:
    def test_auto_move_into_existing_domain(self, settings) -> None:
        """High confidence + a registered domain → the move goes to the root."""
        NamespaceService(settings).create("work", "Рабочие заметки.")
        nid = _save_default(settings, "заметка про рабочие процессы")
        classifier = FixedClassifier(Classification("work", 0.95))
        worker = _worker(settings, classifier)
        assert worker.process_summary_pending() == 1
        row = _row(settings, nid)
        assert row["namespace"] == "work"
        assert row["hint_path"] == "work"
        assert row["confidence"] == 0.95
        assert row["classified_at"] is not None
        assert row["vector_status"] == "pending"  # re-encoding into the new partition
        assert len(classifier.calls) == 1

    def test_auto_move_into_existing_leaf(self, settings) -> None:
        """hint_path matched a registered leaf → into the leaf."""
        NamespaceService(settings).create("work", "Рабочие заметки.")
        NamespaceService(settings).create("work/sbos2020", "СУБО 2020: сервисы HR.")
        nid = _save_default(settings, "СУБО 2020: реестр зарплат")
        classifier = FixedClassifier(Classification("work/sbos2020", 0.9))
        worker = _worker(settings, classifier)
        worker.process_summary_pending()
        assert _row(settings, nid)["namespace"] == "work/sbos2020"

    def test_low_confidence_stays_in_default(self, settings) -> None:
        """confidence < NAMESPACE_AUTO_MOVE_MIN_CONFIDENCE (0.80) → no move."""
        NamespaceService(settings).create("work", "Рабочие заметки.")
        nid = _save_default(settings, "неуверенная заметка")
        classifier = FixedClassifier(Classification("work", 0.5))
        worker = _worker(settings, classifier)
        worker.process_summary_pending()
        row = _row(settings, nid)
        assert row["namespace"] == "default"
        assert row["hint_path"] == "work"  # the markup is preserved
        assert row["classified_at"] is not None

    def test_new_subdomain_stays_in_default(self, settings) -> None:
        """A new leaf (not registered) → stays in default (the trigger of Step 5)."""
        NamespaceService(settings).create("work", "Рабочие заметки.")
        nid = _save_default(settings, "специфичная тема без узла")
        classifier = FixedClassifier(Classification("work/newleaf", 0.9))
        worker = _worker(settings, classifier)
        worker.process_summary_pending()
        row = _row(settings, nid)
        assert row["namespace"] == "default"
        assert row["hint_path"] == "work/newleaf"
        assert row["classified_at"] is not None

    def test_general_note_stays_in_default(self, settings) -> None:
        """A general note (null hints) → stays in default, honestly general."""
        nid = _save_default(settings, "общий конспект без домена")
        classifier = FixedClassifier(Classification(None, 0.1))
        worker = _worker(settings, classifier)
        worker.process_summary_pending()
        row = _row(settings, nid)
        assert row["namespace"] == "default"
        assert row["hint_path"] is None
        assert row["classified_at"] is not None

    def test_non_default_note_not_classified(self, settings) -> None:
        """A nested note (not default) is not re-classified (§5.7)."""
        NamespaceService(settings).create("work", "Рабочие заметки.")
        notes = NoteService(settings, FailingEmbedder())
        nid = notes.save("уже в work", namespace="work")["id"]
        classifier = FixedClassifier(Classification("work", 0.9))
        worker = _worker(settings, classifier)
        worker.process_summary_pending()
        assert classifier.calls == []  # the classifier was not called
        assert _row(settings, nid)["classified_at"] is None

    def test_classifier_failure_keeps_unclassified(self, settings) -> None:
        """Classifier failure: the note stays in default, classified_at is not
        set — the repeat comes after memory_update (anti-looping §5.7)."""
        NamespaceService(settings).create("work", "Рабочие заметки.")
        nid = _save_default(settings, "заметка при недоступном классификаторе")
        classifier = FixedClassifier(fail=True)
        worker = _worker(settings, classifier)
        worker.process_summary_pending()
        row = _row(settings, nid)
        assert row["namespace"] == "default"
        assert row["classified_at"] is None
        assert row["hint_path"] is None

    def test_classifier_failure_does_not_break_batch(self, settings) -> None:
        """A classifier failure (ClassificationError) does not break the batch: the summaries
        of all notes reached 'ok', the classification is deferred (pool 2)."""
        NamespaceService(settings).create("work", "Рабочие заметки.")
        nid1 = _save_default(settings, "первая заметка партии")
        nid2 = _save_default(settings, "вторая заметка партии")
        classifier = FixedClassifier(fail=True)
        worker = _worker(settings, classifier)
        assert worker.process_summary_pending() == 2  # both are summarized
        for nid in (nid1, nid2):
            row = _row(settings, nid)
            assert row["summary_status"] == "ok"
            assert row["classified_at"] is None  # the classification is deferred
            assert row["namespace"] == "default"

    def test_classified_note_not_reclassified(self, settings) -> None:
        """classified_at — anti-looping: a repeated run does not touch it."""
        NamespaceService(settings).create("work", "Рабочие заметки.")
        nid = _save_default(settings, "заметка для повторного прогона")
        classifier = FixedClassifier(Classification("work", 0.9))
        worker = _worker(settings, classifier)
        worker.process_summary_pending()
        assert len(classifier.calls) == 1
        # Repeated run: the summary is already ok, the classification is not repeated.
        assert worker.process_summary_pending() == 0
        assert len(classifier.calls) == 1


class TestGroomingAtomicityP6:
    """Pool 6: the grooming is a single UPDATE (markup + auto-move), the guard
    namespace='default', the target is computed before the transaction, the log is written only on a real move."""

    def test_operator_move_not_overwritten_by_worker(
        self, settings, caplog
    ) -> None:
        """An operator who moved a default note (namespace='work') inside the grooming
        window is not moved by the background (guard `namespace='default'` → rowcount 0) —
        and no classified_moved log is written (only on a real move)."""
        NamespaceService(settings).create("work", "Рабочие заметки.")
        nid = _save_default(settings, "заметка, которую оператор уложил в полёте")
        notes = NoteService(settings, FailingEmbedder())
        classifier = MidMoveClassifier(notes, nid)
        worker = _worker(settings, classifier)
        with caplog.at_level(logging.INFO, logger="app"):
            worker.process_summary_pending()
        row = _row(settings, nid)
        assert row["namespace"] == "work"  # the background did not override the operator's move
        moved = [
            r
            for r in caplog.records
            if getattr(r, "event", None) == "classified_moved"
        ]
        assert moved == []  # no background move (rowcount 0) — and no log

    def test_target_failure_writes_no_markup(self, settings) -> None:
        """A failure to compute the auto-move target (a non-slug domain_hint →
        NamespaceValidationError from _auto_move_target) writes neither the markup
        nor classified_at into the DB — the target node is counted BEFORE the
        transaction ("a classifier failure = not marked", clarifications of pool 2/6)."""
        nid = _save_default(settings, "заметка с мусорной разметкой классификатора")
        classifier = FixedClassifier(Classification("Работа", 0.9))
        worker = _worker(settings, classifier)
        worker.process_summary_pending()
        row = _row(settings, nid)
        assert row["namespace"] == "default"
        assert row["classified_at"] is None
        assert row["hint_path"] is None
        assert row["confidence"] is None

    def test_classified_moved_logged_once_on_real_move(self, settings, caplog) -> None:
        """The classified_moved log — exactly one entry, only on an actual move;
        the markup and namespace/vector_status are written with one UPDATE."""
        NamespaceService(settings).create("work", "Рабочие заметки.")
        nid = _save_default(settings, "заметка для проверки лога переезда")
        classifier = FixedClassifier(Classification("work", 0.95))
        worker = _worker(settings, classifier)
        with caplog.at_level(logging.INFO, logger="app"):
            assert worker.process_summary_pending() == 1
        moved = [
            r
            for r in caplog.records
            if getattr(r, "event", None) == "classified_moved"
        ]
        assert len(moved) == 1
        assert moved[0].note_id == nid and moved[0].namespace == "work"
        row = _row(settings, nid)
        assert row["namespace"] == "work"
        assert row["vector_status"] == "pending"  # re-encoding into the new partition


class TestRepeatAfterUpdate:
    """v2.1.1: memory_update restarts the whole background chain of the note —
    including the repeated classification of default notes (§5.7: "a repeat only
    after memory_update"; before v2.1.1 classified_at was not reset, so a repeat
    was possible only after a classifier failure)."""

    def test_update_resets_classification_marks(self, settings) -> None:
        """update resets classified_at and the hints with one UPDATE — together with
        summary/vector (the whole chain restarts)."""
        NamespaceService(settings).create("work", "Рабочие заметки.")
        nid = _save_default(settings, "заметка про рабочие процессы")
        worker = _worker(settings, FixedClassifier(Classification("work", 0.5)))
        worker.process_summary_pending()
        assert _row(settings, nid)["classified_at"] is not None  # there was a markup

        notes = NoteService(settings, FailingEmbedder())
        notes.update(nid, "обновлённый текст заметки")
        row = _row(settings, nid)
        assert row["classified_at"] is None
        assert row["hint_path"] is None
        assert row["confidence"] is None
        assert row["vector_status"] == "pending"   # re-vectorization (Phase 8)
        assert row["summary_status"] == "pending"  # re-summarization (mode "B")

    def test_update_repeats_classification_and_move(self, settings) -> None:
        """A full repeat after update: re-summarization → classification →
        the auto-move by the NEW markup; the anti-looping is preserved
        (without a new update there is no repeated pass)."""
        NamespaceService(settings).create("work", "Рабочие заметки.")
        nid = _save_default(settings, "общая заметка без домена")
        first = FixedClassifier(Classification(None, 0.1))
        worker = _worker(settings, first)
        worker.process_summary_pending()
        row = _row(settings, nid)
        assert row["classified_at"] is not None and row["namespace"] == "default"

        # the text became domain-specific — the operator updated the note
        NoteService(settings, FailingEmbedder()).update(
            nid, "заметка теперь про рабочие процессы"
        )
        second = FixedClassifier(Classification("work", 0.95))
        worker2 = _worker(settings, second)
        assert worker2.process_summary_pending() == 1  # re-summarization
        assert len(second.calls) == 1                  # repeated classification
        row = _row(settings, nid)
        assert row["namespace"] == "work"             # the new auto-move
        assert row["classified_at"] is not None
        # anti-looping: without a new update the classification is not repeated
        assert worker2.process_summary_pending() == 0
        assert len(second.calls) == 1
