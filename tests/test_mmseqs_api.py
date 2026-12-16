"""Tests for the typed MMseqs2 API (Database, search, cluster, ...).

Unit tests run without MMseqs2 installed; integration tests are skipped
when the ``mmseqs`` executable is unavailable.
"""

import os
import shutil
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pandas as pd

import biotools.sequence.mmseqs as mmseqs_module

from biotools.sequence.mmseqs import (
    Database,
    Hit,
    SearchResults,
    _HIT_FIELDS,
    _database_files_complete,
    _file_cache_key,
    _managed_database_path,
    _parse_hit_line,
    best_per_group,
    cluster,
    convertalis,
    createdb,
    search,
)

MMSEQS_AVAILABLE = shutil.which("mmseqs") is not None

_QUERY_FASTA = """>seqA
MKTAYIAKQRQISFVKSHFSRQ
>seqB
GILGFVFTLTVPSER
"""

_TARGET_FASTA = """>seqA_dup
MKTAYIAKQRQISFVKSHFSRQ
>seqC
MKTAYIAKQRQISFVKSHFSRQX
>unrelated
AAAAAAAAAAAAAAAAAAAA
"""

# Three near-identical copies plus two distinct sequences, used for
# clustering tests.
_CLUSTER_FASTA = """>alpha_1
MKTAYIAKQRQISFVKSHFSRQLEALQRL
>alpha_2
MKTAYIAKQRQISFVKSHFSRLEALQRLK
>alpha_3
MKTAYIAKQRQISFVKSHFSRQLEALQ
>beta_1
GILGFVFTLTVPSERWQHLADRIK
>beta_2
GILGFVFTLTVPSERWQHLADQIK
"""

_PDB_QUERY_FASTA = """>sp|P12345|PROT_ECOLI Some description here
MKVLAALLILGPLLFVTLVA
"""

_PDB_TARGET_FASTA = """>sp|P12345|PROT_ECOLI Some description here
MKVLAALLILGPLLFVTLVA
>sp|Q9XYZ1|OTHER_HUMAN another desc
MNTPKKAVLILGVLLFCVLAM
"""

_HIT_LINE = (
    "seqA\tseqA_dup\t1.0\t22\t0\t0\t1\t22\t22\t1\t22\t22\t"
    "1.0\t1.0\t3.9e-14\t44.0"
)


def _make_hit(**overrides: object) -> Hit:
    values: dict[str, Any] = dict(
        query="q1",
        target="t1",
        fident=1.0,
        alnlen=20,
        mismatch=0,
        gapopen=0,
        qstart=1,
        qend=20,
        qlen=20,
        tstart=1,
        tend=20,
        tlen=20,
        qcov=1.0,
        tcov=1.0,
        evalue=1e-10,
        bits=40.0,
    )
    values.update(overrides)
    return Hit(**values)  # type: ignore[arg-type]


class HitParsingTests(unittest.TestCase):
    def test_parse_hit_line_maps_fields(self) -> None:
        hit = _parse_hit_line(_HIT_LINE)
        self.assertIsInstance(hit, Hit)
        self.assertEqual(hit.query, "seqA")
        self.assertEqual(hit.target, "seqA_dup")
        self.assertAlmostEqual(hit.fident, 1.0)
        self.assertEqual(hit.alnlen, 22)
        self.assertEqual(hit.mismatch, 0)
        self.assertEqual(hit.qstart, 1)
        self.assertEqual(hit.qlen, 22)
        self.assertAlmostEqual(hit.qcov, 1.0)
        self.assertAlmostEqual(hit.evalue, 3.9e-14)
        self.assertAlmostEqual(hit.bits, 44.0)

    def test_parse_hit_line_wrong_field_count_raises(self) -> None:
        with self.assertRaises(ValueError):
            _parse_hit_line("only\tthree\tcolumns")

    def test_hit_field_order_matches_format_columns(self) -> None:
        # The convertalis template must stay positionally aligned with the
        # dataclass fields used by _parse_hit_line.
        self.assertEqual(len(_HIT_FIELDS), 16)
        self.assertEqual(_HIT_FIELDS[0], "query")
        self.assertEqual(_HIT_FIELDS[1], "target")


class BestPerGroupTests(unittest.TestCase):
    def test_selects_highest_bitscore_per_group(self) -> None:
        hits = [
            _make_hit(target="t1", bits=10.0),
            _make_hit(target="t2", bits=50.0),
            _make_hit(target="t1", bits=30.0),
        ]
        result = best_per_group(hits, key="target", by="bits")
        self.assertEqual(len(result), 2)
        by_target = {hit.target: hit for hit in result}
        self.assertEqual(by_target["t1"].bits, 30.0)
        self.assertEqual(by_target["t2"].bits, 50.0)

    def test_tie_break_field_decides(self) -> None:
        hits = [
            _make_hit(target="t1", bits=40.0, fident=0.5),
            _make_hit(target="t1", bits=40.0, fident=0.9),
        ]
        result = best_per_group(hits, key="target", by="bits",
                                tie_break="fident")
        self.assertEqual(len(result), 1)
        self.assertAlmostEqual(result[0].fident, 0.9)

    def test_equal_values_keep_first_hit(self) -> None:
        first = _make_hit(target="t1", bits=40.0, fident=0.5)
        second = _make_hit(target="t1", bits=40.0, fident=0.5)
        result = best_per_group([first, second], key="target")
        self.assertEqual(result, [first])

    def test_invalid_field_raises(self) -> None:
        with self.assertRaises(ValueError):
            best_per_group([], key="no_such_field")
        with self.assertRaises(ValueError):
            best_per_group([], by="nope")
        with self.assertRaises(ValueError):
            best_per_group([], tie_break="nope")


class ValidationTests(unittest.TestCase):
    def test_database_rejects_incomplete_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                Database(Path(tmp) / "missing_db")

    def test_missing_mmseqs_binary_raises(self) -> None:
        with patch("shutil.which", return_value=None):
            with self.assertRaises(FileNotFoundError):
                createdb("q.fasta")
            with self.assertRaises(FileNotFoundError):
                search("q.fasta", "t.fasta")
            with self.assertRaises(FileNotFoundError):
                cluster("q.fasta")


@unittest.skipUnless(MMSEQS_AVAILABLE, "MMseqs2 is not installed")
class DatabaseIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.query_fasta = self.root / "query.fasta"
        self.target_fasta = self.root / "target.fasta"
        self.query_fasta.write_text(_QUERY_FASTA)
        self.target_fasta.write_text(_TARGET_FASTA)
        self.query_db = createdb(self.query_fasta)
        self.target_db = createdb(self.target_fasta)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_createdb_from_path(self) -> None:
        self.assertEqual(len(self.query_db), 2)
        self.assertEqual(self.query_db.headers, ("seqA", "seqB"))
        self.assertEqual(self.query_db.ids, (0, 1))

    def test_createdb_from_iterable_and_cache_reuse(self) -> None:
        pairs = iter([("itA", "MKTA"), ("itB", "GILGFVFTL")])
        db = createdb(pairs)
        self.assertEqual(db.headers, ("itA", "itB"))
        # Same content again reuses the cached database.
        again = createdb([("itA", "MKTA"), ("itB", "GILGFVFTL")])
        self.assertEqual(again.path, db.path)

    def test_createdb_explicit_path(self) -> None:
        db_path = self.root / "explicit" / "db"
        db = createdb(self.query_fasta, db_path)
        self.assertEqual(db.path, db_path)
        self.assertEqual(len(db), 2)

    def test_createdb_missing_file_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            createdb(self.root / "nope.fasta")

    def test_accessors(self) -> None:
        self.assertEqual(self.query_db.header(0), "seqA")
        self.assertTrue(self.query_db.contains("seqA"))
        self.assertTrue(self.query_db.contains(1))
        self.assertFalse(self.query_db.contains("missing"))
        self.assertEqual(
            self.query_db.sequence("seqB"), "GILGFVFTLTVPSER"
        )
        self.assertEqual(
            self.query_db.sequence(0), "MKTAYIAKQRQISFVKSHFSRQ"
        )
        self.assertEqual(self.query_db.lookup["seqA"], 0)
        with self.assertRaises(KeyError):
            self.query_db.sequence("missing")
        # Integer access uses internal database keys; an unknown key is a
        # KeyError like every other unknown identifier.
        with self.assertRaises(KeyError):
            self.query_db.sequence(99)

    def test_subset_preserves_source_order(self) -> None:
        # Input order is reversed; the subset keeps source order.
        subset = self.query_db.subset(["seqB", "seqA"])
        self.assertEqual(subset.headers, ("seqA", "seqB"))
        self.assertEqual(len(subset), 2)
        self.assertEqual(
            subset.sequence("seqB"), "GILGFVFTLTVPSER"
        )

    def test_subset_mixes_ids_and_names_and_dedupes(self) -> None:
        subset = self.query_db.subset([1, "seqA", 0])
        self.assertEqual(subset.headers, ("seqA", "seqB"))

    def test_subset_empty_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.query_db.subset([])


@unittest.skipUnless(MMSEQS_AVAILABLE, "MMseqs2 is not installed")
class SearchIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.query_fasta = self.root / "query.fasta"
        self.target_fasta = self.root / "target.fasta"
        self.query_fasta.write_text(_QUERY_FASTA)
        self.target_fasta.write_text(_TARGET_FASTA)
        self.query_db = createdb(self.query_fasta)
        self.target_db = createdb(self.target_fasta)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_search_returns_hits_with_full_headers(self) -> None:
        results = search(self.query_db, self.target_db, evalue=1e-3)
        self.assertIsInstance(results, SearchResults)
        hits = list(results)
        self.assertTrue(hits)
        self.assertTrue(all(isinstance(hit, Hit) for hit in hits))
        pairs = {(hit.query, hit.target) for hit in hits}
        self.assertIn(("seqA", "seqA_dup"), pairs)
        self.assertIn(("seqA", "seqC"), pairs)
        # Identical sequences must report full identity.
        exact = next(
            hit for hit in hits
            if hit.query == "seqA" and hit.target == "seqA_dup"
        )
        self.assertAlmostEqual(exact.fident, 1.0)
        self.assertAlmostEqual(exact.qcov, 1.0)
        self.assertAlmostEqual(exact.tcov, 1.0)

    def test_search_is_iterable_more_than_once(self) -> None:
        results = search(self.query_db, self.target_db, evalue=1e-3)
        first = list(results)
        second = list(results)
        self.assertEqual(len(first), len(second))
        self.assertGreater(len(first), 0)

    def test_search_accepts_paths_and_iterables(self) -> None:
        results = search(
            self.query_fasta,
            [("inline", "MKTAYIAKQRQISFVKSHFSRQ")],
            evalue=1e-3,
        )
        hits = list(results)
        self.assertTrue(hits)
        self.assertEqual(hits[0].target, "inline")

    def test_search_min_seq_id_filters(self) -> None:
        strict = search(
            self.query_db, self.target_db, evalue=1e-3, min_seq_id=0.99
        )
        loose = search(self.query_db, self.target_db, evalue=1e-3)
        self.assertLessEqual(len(list(strict)), len(list(loose)))

    def test_to_dataframe(self) -> None:
        results = search(self.query_db, self.target_db, evalue=1e-3)
        assert isinstance(results, SearchResults)
        frame = results.to_dataframe()
        self.assertIsInstance(frame, pd.DataFrame)
        self.assertEqual(list(frame.columns), list(_HIT_FIELDS))
        self.assertEqual(len(frame), len(list(search(
            self.query_db, self.target_db, evalue=1e-3
        ))))

    def test_to_tsv_default_and_custom_format(self) -> None:
        results = search(self.query_db, self.target_db, evalue=1e-3)
        assert isinstance(results, SearchResults)
        default_tsv = self.root / "hits.tsv"
        results.to_tsv(default_tsv)
        self.assertTrue(default_tsv.exists())
        self.assertGreater(default_tsv.stat().st_size, 0)
        # Default export carries every Hit field as one column (no header row;
        # convertalis emits data rows only).
        default_rows = [
            line for line in default_tsv.read_text().splitlines() if line
        ]
        self.assertTrue(default_rows)
        for line in default_rows:
            self.assertEqual(len(line.split("\t")), len(_HIT_FIELDS))

        # A custom column template narrows the output to just those columns.
        custom_tsv = self.root / "custom.tsv"
        results.to_tsv(custom_tsv, format="query,target,evalue")
        custom_rows = [
            line for line in custom_tsv.read_text().splitlines() if line
        ]
        self.assertTrue(custom_rows)
        for line in custom_rows:
            self.assertEqual(len(line.split("\t")), 3)

    def test_unique_targets_returns_one_hit_per_target(self) -> None:
        best = search(
            self.query_db, self.target_db, evalue=1e-3, unique_targets=True
        )
        self.assertIsInstance(best, list)
        self.assertTrue(all(isinstance(hit, Hit) for hit in best))
        targets = [hit.target for hit in best]
        self.assertEqual(len(targets), len(set(targets)))

    def test_pdb_style_headers_stay_full(self) -> None:
        query_fasta = self.root / "pdb_q.fasta"
        target_fasta = self.root / "pdb_t.fasta"
        query_fasta.write_text(_PDB_QUERY_FASTA)
        target_fasta.write_text(_PDB_TARGET_FASTA)
        query = createdb(query_fasta)
        target = createdb(target_fasta)
        results = search(query, target, evalue=10)
        assert isinstance(results, SearchResults)
        hits = list(results)
        self.assertTrue(hits)
        for hit in hits:
            # Never the parsed accession, always the full header.
            self.assertNotEqual(hit.target, "P12345")
            self.assertIn("sp|", hit.target)


@unittest.skipUnless(MMSEQS_AVAILABLE, "MMseqs2 is not installed")
class ClusterIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        fasta = self.root / "clusters.fasta"
        fasta.write_text(_CLUSTER_FASTA)
        self.db = createdb(fasta)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_members_and_representatives(self) -> None:
        result = cluster(self.db, min_seq_id=0.6, cov=0.5)
        members = result.members
        # Every sequence is a member of exactly one cluster.
        all_members = [m for group in members.values() for m in group]
        self.assertEqual(sorted(all_members), sorted(self.db.headers))
        # Representatives are a subset of the members and distinct.
        reps = result.representatives.headers
        self.assertEqual(len(reps), len(members))
        for rep in reps:
            self.assertIn(rep, members)
        # The alpha and beta groups must not merge at 60% identity.
        for rep, group in members.items():
            if rep.startswith("alpha"):
                self.assertTrue(all(m.startswith("alpha") for m in group))
            else:
                self.assertTrue(all(m.startswith("beta") for m in group))

    def test_representative_sequences_and_exports(self) -> None:
        result = cluster(self.db, min_seq_id=0.6, cov=0.5)
        reps = result.representatives
        self.assertEqual(len(reps), len(result.members))
        fasta_out = self.root / "reps.fasta"
        result.to_fasta(fasta_out)
        self.assertTrue(fasta_out.exists())
        text = fasta_out.read_text()
        for rep in result.representatives.headers:
            self.assertIn(f">{rep}", text)
        tsv_out = self.root / "reps.tsv"
        result.to_tsv(tsv_out)
        lines = tsv_out.read_text().splitlines()
        self.assertEqual(len(lines), len(self.db))
        for line in lines:
            rep, member = line.split("\t")
            self.assertIn(member, result.members[rep])

    def test_high_threshold_makes_singletons(self) -> None:
        result = cluster(self.db, min_seq_id=1.0, cov=1.0)
        # No two test sequences are identical, so every sequence is its own
        # representative.
        self.assertEqual(len(result.members), len(self.db))


@unittest.skipUnless(MMSEQS_AVAILABLE, "MMseqs2 is not installed")
class ConvertalisEscapeHatchTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        query = self.root / "query.fasta"
        target = self.root / "target.fasta"
        query.write_text(_QUERY_FASTA)
        target.write_text(_TARGET_FASTA)
        self.query_db = createdb(query)
        self.target_db = createdb(target)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _result_db(self) -> Path:
        import subprocess

        result_db = self.root / "result"
        subprocess.run(
            [
                "mmseqs", "search",
                str(self.query_db.path), str(self.target_db.path),
                str(result_db), str(self.root),
                "--alignment-mode", "3", "-v", "1",
            ],
            check=True,
            capture_output=True,
        )
        return result_db

    def test_convertalis_returns_tsv_text(self) -> None:
        result_db = self._result_db()
        text = convertalis(
            result_db,
            "query,target,fident",
            query_db=self.query_db,
            target_db=self.target_db,
        )
        # Raw convertalis output: data rows only (no header), one row per hit,
        # narrowed to the requested columns.
        lines = [line for line in text.splitlines() if line]
        self.assertTrue(lines)
        for line in lines:
            self.assertEqual(len(line.split("\t")), 3)
        queries = {line.split("\t")[0] for line in lines}
        self.assertIn("seqA", queries)

    def test_convertalis_requires_database_objects(self) -> None:
        # Bypasses the declared type on purpose to exercise the runtime guard.
        result_db = self._result_db()
        bad_query_db = str(self.query_db.path)
        with self.assertRaises(TypeError):
            convertalis(
                result_db,
                query_db=bad_query_db,  # type: ignore[arg-type]
                target_db=self.target_db,
            )

    def test_convertalis_rejects_missing_result_db(self) -> None:
        with self.assertRaises(FileNotFoundError):
            convertalis(
                self.root / "missing",
                query_db=self.query_db,
                target_db=self.target_db,
            )


@unittest.skipUnless(MMSEQS_AVAILABLE, "MMseqs2 is not installed")
class ReviewRegressionTests(unittest.TestCase):
    """Regression tests for the consolidated review findings R1-R5."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    # -- R1: subsets keep source keys; identifiers resolve unambiguously --

    def test_subset_keeps_source_keys(self) -> None:
        fasta = self.root / "q.fasta"
        fasta.write_text(">first\nAAAA\n>second\nCCCC\n>third\nGGGG\n")
        db = createdb(fasta)
        subset = db.subset(["first", "third"])
        # The subset keeps the source database keys, not fresh positions.
        self.assertEqual(subset.ids, (0, 2))
        self.assertEqual(subset.headers, ("first", "third"))
        # Integer access uses the real keys and returns the right record.
        self.assertEqual(subset.sequence(2), "GGGG")
        self.assertEqual(subset.sequence("third"), "GGGG")
        # Unknown keys and unknown names fail the same way (KeyError).
        with self.assertRaises(KeyError):
            subset.sequence(99)
        with self.assertRaises(KeyError):
            subset.sequence("missing")

    def test_duplicate_parsed_names_are_rejected(self) -> None:
        fasta = self.root / "dup.fasta"
        fasta.write_text(
            ">shared desc one\nAAAA\n>shared desc two\nCCCC\n"
        )
        db = createdb(fasta)
        # The parsed name is ambiguous and must not silently pick one.
        with self.assertRaises(ValueError):
            db.sequence("shared")
        self.assertFalse(db.contains("shared"))
        # Full headers stay unambiguous.
        self.assertEqual(db.sequence("shared desc one"), "AAAA")
        self.assertEqual(db.sequence("shared desc two"), "CCCC")
        # The lookup mapping omits ambiguous names.
        self.assertNotIn("shared", db.lookup)
        self.assertIn("shared desc one", db.lookup)

    # -- R2: alignment counters come from the backtrace --

    def test_gapped_alignment_reports_exact_counters(self) -> None:
        query = self.root / "q.fasta"
        target = self.root / "t.fasta"
        query.write_text(">q\nACDEFGHIKLMNPQRSTVWY\n")
        target.write_text(">t\nACDEFGHIKLMNPQRSVWY\n")
        hits = list(search(createdb(query), createdb(target), evalue=10))
        self.assertEqual(len(hits), 1)
        hit = hits[0]
        # The target lacks one residue: exactly one gap opening and no
        # mismatches, reported exactly from the alignment backtrace rather
        # than derived from alignment lengths.
        self.assertEqual(hit.gapopen, 1)
        self.assertEqual(hit.mismatch, 0)
        self.assertAlmostEqual(hit.fident, 19 / 20, places=3)

    # -- R3: clustering keys on full headers --

    def test_cluster_keeps_colliding_parsed_names_distinct(self) -> None:
        fasta = self.root / "collide.fasta"
        fasta.write_text(
            ">shared desc one\nMKVLAALLILGPLLFVTLVA\n"
            ">shared desc two\nMNTPKKAVLILGVLLFCVLAM\n"
        )
        db = createdb(fasta)
        result = cluster(db, min_seq_id=0.6, cov=0.5)
        all_members = [
            member for group in result.members.values()
            for member in group
        ]
        # Both full headers appear exactly once; the colliding parsed name
        # "shared" does not replace them.
        self.assertEqual(sorted(all_members), sorted(db.headers))
        for representative in result.members:
            self.assertIn(representative, db.headers)

    # -- R5: repeated searches may share one working directory --

    def test_two_searches_share_one_tmp_directory(self) -> None:
        query = self.root / "q.fasta"
        target = self.root / "t.fasta"
        query.write_text(_QUERY_FASTA)
        target.write_text(_TARGET_FASTA)
        query_db = createdb(query)
        target_db = createdb(target)
        shared = self.root / "shared-tmp"
        shared.mkdir()
        first = search(query_db, target_db, evalue=1e-3, tmp=shared)
        second = search(query_db, target_db, evalue=1e-3, tmp=shared)
        first_hits = [(hit.query, hit.target) for hit in first]
        second_hits = [(hit.query, hit.target) for hit in second]
        self.assertTrue(first_hits)
        self.assertEqual(first_hits, second_hits)

    def test_uniprot_accessions_resolve_in_nested_subsets(self) -> None:
        db = createdb([
            ("sp|P12345|FIRST description", "MKTA"),
            ("tr|Q9XYZ1|SECOND description", "GILGFVFTL"),
        ], self.root / "accessions")
        self.assertEqual(db.sequence("P12345"), "MKTA")
        self.assertEqual(db.lookup["Q9XYZ1"], 1)
        subset = db.subset(["Q9XYZ1"])
        self.assertEqual(subset.ids, (1,))
        self.assertTrue(subset.contains("Q9XYZ1"))
        self.assertFalse(subset.contains("P12345"))
        self.assertEqual(subset.subset(["Q9XYZ1"]).sequence(1), "GILGFVFTL")
        # Duplicate MMseqs2 accessions must remain ambiguous.
        duplicate = createdb([
            ("sp|P12345|FIRST description", "MKTA"),
            ("tr|P12345|SECOND description", "GILGFVFTL"),
        ], self.root / "duplicate-accessions")
        with self.assertRaises(ValueError):
            duplicate.sequence("P12345")
        self.assertNotIn("P12345", duplicate.lookup)

    def test_search_and_cluster_create_working_parents(self) -> None:
        db = createdb([("protein", "MKTAYIAKQRQISFVKSHFSRQ")])
        search_tmp = self.root / "new" / "search"
        results = search(db, db, tmp=search_tmp, threads=1)
        self.assertEqual([(h.query, h.target) for h in results],
                         [("protein", "protein")])
        cluster_tmp = self.root / "new" / "cluster"
        result = cluster(db, tmp=cluster_tmp, threads=1)
        self.assertEqual(result.members, {"protein": ["protein"]})

    def test_direct_results_in_shared_directory_keep_own_hits(self) -> None:
        seq = "MKTAYIAKQRQISFVKSHFSRQ"
        query = createdb([("query", seq)])
        target = createdb([("other", seq)])
        handles = []
        for index, target_db in enumerate((query, target)):
            original = search(query, target_db, threads=1)
            result_path = self.root / f"result{index}"
            for artifact in original._result_db.parent.glob("search_result*"):
                suffix = artifact.name[len("search_result"):]
                shutil.copyfile(artifact, str(result_path) + suffix)
            handles.append(SearchResults(query, target_db, result_path))
        first = list(handles[0])
        self.assertEqual([(h.query, h.target) for h in first],
                         [("query", "query")])
        self.assertEqual([(h.query, h.target) for h in handles[1]],
                         [("query", "other")])
        self.assertEqual(list(handles[0]), first)
        self.assertNotEqual(handles[0]._tsv_path, handles[1]._tsv_path)

    def test_failed_conversion_can_be_retried(self) -> None:
        db = createdb([("protein", "MKTAYIAKQRQISFVKSHFSRQ")])
        results = search(db, db, threads=1)
        def fail_conversion(args):
            Path(args[4]).write_text("partial output")
            raise RuntimeError("interrupted conversion")
        with patch.object(mmseqs_module, "_run_mmseqs", side_effect=fail_conversion):
            with self.assertRaises(RuntimeError):
                list(results)
        self.assertIsNone(results._tsv_path)
        self.assertEqual([(h.query, h.target) for h in results],
                         [("protein", "protein")])

    def test_existing_explicit_destination_is_never_overwritten(self) -> None:
        destination = self.root / "explicit"
        original = createdb([("first", "MKTA")], destination)
        for rebuild in (False, True):
            with self.subTest(rebuild=rebuild):
                with self.assertRaises(FileExistsError):
                    createdb([("second", "GILGFVFTL")], destination,
                             rebuild=rebuild)
                self.assertEqual(original.sequence("first"), "MKTA")
        incomplete = self.root / "incomplete"
        Path(f"{incomplete}.index").write_text("partial")
        with self.assertRaises(FileExistsError):
            createdb([("second", "GILGFVFTL")], incomplete)

    def test_explicit_destination_may_share_the_fasta_stem(self) -> None:
        fasta = self.root / "protein.fasta"
        fasta.write_text(">protein\nMKTA\n")
        db = createdb(fasta, self.root / "protein")
        self.assertEqual(db.sequence("protein"), "MKTA")


@unittest.skipUnless(MMSEQS_AVAILABLE, "MMseqs2 is not installed")
class CacheManagementTests(unittest.TestCase):
    """Behaviour of the managed cache around builds and repairs."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self._cache_env = patch.dict(os.environ, {
            "XDG_CACHE_HOME": str(self.root / "cache")
        })
        self._cache_env.start()
        self.addCleanup(self._cache_env.stop)
        self.fasta = self.root / "db.fasta"
        self.fasta.write_text(">seqA\nMKTA\n>seqB\nGILGFVFTL\n")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_rebuild_recreates_managed_database(self) -> None:
        first = createdb(self.fasta)
        second = createdb(self.fasta, rebuild=True)
        self.assertNotEqual(first.path, second.path)
        self.assertEqual(second.headers, ("seqA", "seqB"))
        self.assertEqual(first.sequence("seqA"), "MKTA")
        self.assertEqual(createdb(self.fasta).path, second.path)

    def test_incomplete_cache_entry_is_rebuilt(self) -> None:
        db = createdb(self.fasta)
        # Simulate an interrupted earlier build: the index is missing.
        Path(f"{db.path}.index").unlink()
        repaired = createdb(self.fasta)
        self.assertNotEqual(repaired.path, db.path)
        self.assertEqual(repaired.headers, ("seqA", "seqB"))

    def test_failed_build_does_not_publish_partial_database(self) -> None:
        def exploding_createdb(source, db_path, threads):
            Path(f"{db_path}.index").write_text("0\n")
            raise RuntimeError("boom")

        with patch(
            "biotools.sequence.mmseqs._run_createdb", exploding_createdb
        ):
            with self.assertRaises(RuntimeError):
                createdb(self.fasta)
        managed = _managed_database_path(_file_cache_key(self.fasta))
        self.assertFalse(_database_files_complete(managed))

    @unittest.skipIf(mmseqs_module.fcntl is None, "Requires POSIX cache locking")
    def test_concurrent_creators_reuse_one_complete_generation(self) -> None:
        barrier = threading.Barrier(2)
        def create_together():
            barrier.wait(timeout=10)
            return createdb(self.fasta)
        with patch.object(mmseqs_module, "_run_createdb",
                          wraps=mmseqs_module._run_createdb) as build:
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(create_together) for _ in range(2)]
                handles = [future.result(timeout=30) for future in futures]
        self.assertEqual(build.call_count, 1)
        self.assertEqual(handles[0].path, handles[1].path)
        for handle in handles:
            self.assertEqual(handle.headers, ("seqA", "seqB"))
            self.assertEqual(handle.sequence("seqA"), "MKTA")

    def test_rebuild_keeps_existing_handles_on_previous_generation(self) -> None:
        original = createdb(self.fasta)
        stamp = self.fasta.stat()
        key = _file_cache_key(self.fasta)
        self.fasta.write_text(">newA\nGILG\n>newB\nMKTAFVFTL\n")
        os.utime(self.fasta, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        self.assertEqual(_file_cache_key(self.fasta), key)
        updated = createdb(self.fasta, rebuild=True)
        self.assertNotEqual(updated.path, original.path)
        self.assertEqual(updated.headers, ("newA", "newB"))
        # Neither headers nor sequences were loaded before the rebuild.
        self.assertEqual(original.headers, ("seqA", "seqB"))
        self.assertEqual(original.sequence("seqA"), "MKTA")
        self.assertEqual(updated.sequence("newA"), "GILG")

    def test_interrupted_publication_never_mixes_generations(self) -> None:
        old = ">aaa\nMKTA\n>bbbbbb\nGILGFVFTL\n"
        new = ">aaaaaa\nGILGFVFTL\n>bbb\nMKTA\n"
        self.assertEqual(len(old), len(new))
        real_replace = os.replace
        for stage in ("generation", "before-pointer", "after-pointer"):
            with self.subTest(stage=stage):
                fasta = self.root / f"{stage}.fa"
                fasta.write_text(old)
                stamp = fasta.stat()
                first = createdb(fasta)
                key = _file_cache_key(fasta)
                fasta.write_text(new)
                os.utime(fasta, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
                self.assertEqual(_file_cache_key(fasta), key)
                def interrupted_replace(src, dst):
                    destination = Path(dst)
                    if stage == "generation" and destination.name.startswith("generation-"):
                        raise OSError("interrupted generation move")
                    if destination.name == "current":
                        if stage == "before-pointer":
                            raise OSError("interrupted pointer switch")
                        real_replace(src, dst)
                        raise OSError("interrupted after pointer switch")
                    return real_replace(src, dst)
                with patch.object(mmseqs_module.os, "replace",
                                  side_effect=interrupted_replace):
                    with self.assertRaises(OSError):
                        createdb(fasta, rebuild=True)
                self.assertTrue(_database_files_complete(
                    _managed_database_path(key), require_headers=True))
                # A subsequent caller sees a complete old or new generation.
                with patch.object(mmseqs_module, "_run_createdb",
                                  side_effect=AssertionError("unexpected rebuild")):
                    reused = createdb(fasta)
                expected = ("aaaaaa", "bbb") if stage == "after-pointer" else ("aaa", "bbbbbb")
                self.assertEqual(reused.headers, expected)
                self.assertEqual(reused.sequence(expected[0]),
                                 "GILGFVFTL" if stage == "after-pointer" else "MKTA")
                self.assertEqual(first.headers, ("aaa", "bbbbbb"))
                self.assertEqual(first.sequence("aaa"), "MKTA")


if __name__ == "__main__":
    unittest.main()
