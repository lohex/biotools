"""Tests for MMseqs2 sequence-similarity searches."""

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from biotools.sequence import mmseqs_search
from biotools.sequence.mmseqs import _RESULT_COLUMNS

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


def _fake_mmseqs(output_lines: list[str]):
    """Return a subprocess.run stand-in writing ``output_lines`` to the
    MMseqs2 result file given as the fifth command argument."""

    def run(command, **kwargs):
        result_file = Path(command[4])
        result_file.write_text("".join(line + "\n" for line in output_lines))

    return run


class MmseqsSearchParsingTests(unittest.TestCase):
    def test_named_hits_are_parsed_and_normalized(self) -> None:
        fake_output = [
            "seqA\tseqA_dup\t1.000\t22\t0\t0\t1\t22\t1\t22"
            "\t3.883e-14\t44",
            "seqA\tseqC\t0.954545\t22\t1\t0\t1\t22\t1\t22"
            "\t3.281e-13\t42",
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            query = Path(tmp_dir) / "query.fasta"
            target = Path(tmp_dir) / "target.fasta"
            query.write_text(_QUERY_FASTA)
            target.write_text(_TARGET_FASTA)

            with patch(
                "biotools.sequence.mmseqs.subprocess.run",
                side_effect=_fake_mmseqs(fake_output),
            ) as run_mock, patch("shutil.which", return_value="mmseqs"):
                results = mmseqs_search(
                    query, target, tmp_dir=tmp_dir, verbose=False
                )

        self.assertEqual(list(results.columns), _RESULT_COLUMNS)
        self.assertEqual(len(results), 2)
        self.assertEqual(results.iloc[0]["query"], "seqA")
        self.assertEqual(results.iloc[0]["target"], "seqA_dup")
        self.assertAlmostEqual(results.iloc[0]["identity"], 100.0)
        self.assertAlmostEqual(results.iloc[0]["e-value"], 3.883e-14)
        self.assertEqual(results.iloc[0]["bitscore"], 44.0)
        self.assertEqual(results.iloc[0]["alignment-length"], 22)
        self.assertAlmostEqual(
            results.iloc[1]["identity"], 95.4545, places=3
        )

        command = run_mock.call_args.args[0]
        self.assertEqual(command[:2], ["mmseqs", "easy-search"])
        self.assertIn("--format-output", command)
        self.assertIn("-e", command)

    def test_legacy_percent_identity_is_normalized(self) -> None:
        fake_output = [
            "q1\tt1\t95.4\t22\t1\t0\t1\t22\t1\t22\t1e-10\t40",
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            query = Path(tmp_dir) / "query.fasta"
            target = Path(tmp_dir) / "target.fasta"
            query.write_text(_QUERY_FASTA)
            target.write_text(_TARGET_FASTA)

            with patch(
                "biotools.sequence.mmseqs.subprocess.run",
                side_effect=_fake_mmseqs(fake_output),
            ), patch("shutil.which", return_value="mmseqs"):
                results = mmseqs_search(
                    query, target, tmp_dir=tmp_dir, verbose=False
                )

        self.assertAlmostEqual(results.iloc[0]["identity"], 95.4)

    def test_numeric_names_pass_through_unchanged(self) -> None:
        # Names reported by MMseqs2 are passed through unchanged; they are
        # not resolved against the FASTA headers. (qheader/theader output
        # can contain parsed names that differ from full headers.)
        fake_output = [
            "0\t0\t1.0\t10\t0\t0\t1\t10\t1\t10\t1e-10\t40",
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            query = Path(tmp_dir) / "query.fasta"
            target = Path(tmp_dir) / "target.fasta"
            query.write_text(">first header\nAAAA\n>second header\nCCCC\n")
            target.write_text(">only target\nGGGG\n")

            with patch(
                "biotools.sequence.mmseqs.subprocess.run",
                side_effect=_fake_mmseqs(fake_output),
            ), patch("shutil.which", return_value="mmseqs"):
                results = mmseqs_search(
                    query, target, tmp_dir=tmp_dir, verbose=False
                )

        self.assertEqual(results.iloc[0]["query"], "0")
        self.assertEqual(results.iloc[0]["target"], "0")

    def test_malformed_output_line_raises(self) -> None:
        fake_output = ["only\tthree\tcolumns"]
        with tempfile.TemporaryDirectory() as tmp_dir:
            query = Path(tmp_dir) / "query.fasta"
            target = Path(tmp_dir) / "target.fasta"
            query.write_text(_QUERY_FASTA)
            target.write_text(_TARGET_FASTA)

            with patch(
                "biotools.sequence.mmseqs.subprocess.run",
                side_effect=_fake_mmseqs(fake_output),
            ), patch("shutil.which", return_value="mmseqs"):
                with self.assertRaises(ValueError):
                    mmseqs_search(query, target, tmp_dir=tmp_dir, verbose=False)

    def test_missing_mmseqs_binary_raises(self) -> None:
        with patch("shutil.which", return_value=None):
            with self.assertRaises(FileNotFoundError):
                mmseqs_search("q.fasta", "t.fasta", verbose=False)


@unittest.skipUnless(MMSEQS_AVAILABLE, "MMseqs2 is not installed")
class MmseqsSearchIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.query = Path(self._tmp.name) / "query.fasta"
        self.target = Path(self._tmp.name) / "target.fasta"
        self.query.write_text(_QUERY_FASTA)
        self.target.write_text(_TARGET_FASTA)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_finds_similar_sequences(self) -> None:
        results = mmseqs_search(
            self.query, self.target, min_identity=0.5, verbose=False
        )

        self.assertIsInstance(results, pd.DataFrame)
        self.assertEqual(list(results.columns), _RESULT_COLUMNS)

        self_exact = results[
            (results["query"] == "seqA") & (results["target"] == "seqA_dup")
        ]
        self.assertEqual(len(self_exact), 1)
        self.assertAlmostEqual(self_exact.iloc[0]["identity"], 100.0)

        similar = results[results["query"] == "seqA"]["target"].tolist()
        self.assertIn("seqC", similar)
        self.assertNotIn("unrelated", similar)

    def test_empty_result_keeps_columns(self) -> None:
        unrelated = Path(self._tmp.name) / "unrelated.fasta"
        unrelated.write_text(">solo\nMLLLLLLLLLLLLLLLLL\n")

        results = mmseqs_search(
            self.query, unrelated, evalue=1e-30, verbose=False
        )

        self.assertIsInstance(results, pd.DataFrame)
        self.assertEqual(list(results.columns), _RESULT_COLUMNS)
        self.assertEqual(len(results), 0)

    def test_options_are_forwarded(self) -> None:
        results = mmseqs_search(
            self.query,
            self.target,
            evalue=1e-5,
            min_alignment_length=10,
            sensitivity=5.7,
            threads=1,
            verbose=False,
        )
        self.assertEqual(len(results), 2)

    def test_full_headers_pass_through(self) -> None:
        # R4: qheader/theader report the full FASTA header verbatim; the
        # wrapper must not resolve or rewrite reported names.
        query = Path(self._tmp.name) / "pdb_query.fasta"
        target = Path(self._tmp.name) / "pdb_target.fasta"
        header = "sp|P12345|PROT_ECOLI Some description here"
        query.write_text(f">{header}\nMKVLAALLILGPLLFVTLVA\n")
        target.write_text(f">{header}\nMKVLAALLILGPLLFVTLVA\n")

        results = mmseqs_search(query, target, verbose=False)

        self.assertEqual(len(results), 1)
        self.assertEqual(results.iloc[0]["query"], header)
        self.assertEqual(results.iloc[0]["target"], header)


if __name__ == "__main__":
    unittest.main()
