"""MMseqs2 sequence-similarity search helpers.

This module provides two layers:

* :func:`mmseqs_search` — a simple FASTA-in/DataFrame-out convenience wrapper
  around ``mmseqs easy-search`` for one-off searches.
* A typed, lazy API built on persistent MMseqs2 databases: :class:`Database`,
  :func:`createdb`, :func:`search`, :class:`SearchResults`, :class:`Hit`,
  :func:`cluster`, :class:`ClusterResult`, :func:`best_per_group`, and the
  expert escape hatch :func:`convertalis`.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import shutil
import subprocess
import tempfile
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass
from os import PathLike
from pathlib import Path
from types import MappingProxyType
from typing import Any
from uuid import uuid4

try:  # POSIX-only; the managed cache degrades to lock-free on others.
    import fcntl
except ImportError:  # pragma: no cover - Windows and friends
    fcntl = None  # type: ignore[assignment]

import pandas as pd

logger = logging.getLogger(__name__)

# Column order requested from ``mmseqs easy-search`` via --format-output.
# ``qheader``/``theader`` report the full FASTA headers, so sequence names
# that happen to look like numbers are never mistaken for internal IDs.
_FORMAT_COLUMNS = (
    "qheader,theader,fident,alnlen,mismatch,gapopen,"
    "qstart,qend,tstart,tend,evalue,bits"
)

_RESULT_COLUMNS = [
    "query",
    "target",
    "identity",
    "e-value",
    "bitscore",
    "alignment-length",
    "query-start",
    "query-end",
    "target-start",
    "target-end",
]


def mmseqs_search(
    query_fasta: str | PathLike[str],
    target_fasta: str | PathLike[str],
    *,
    evalue: float = 1e-3,
    min_identity: float | None = None,
    min_alignment_length: int | None = None,
    sensitivity: float | None = None,
    threads: int | None = None,
    tmp_dir: str | PathLike[str] | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Search two FASTA files against each other with MMseqs2.

    Runs ``mmseqs easy-search`` and returns the reported alignments as a
    pandas DataFrame. The temporary MMseqs2 working directory is removed
    afterwards unless ``tmp_dir`` is given.

    Args:
        query_fasta: FASTA file with the query sequences.
        target_fasta: FASTA file with the target sequences.
        evalue: Maximum E-value reported by MMseqs2.
        min_identity: Minimum sequence identity as a fraction between 0 and 1.
        min_alignment_length: Minimum alignment length in residues.
        sensitivity: MMseqs2 sensitivity ``-s``; higher values are slower but
            more sensitive. MMseqs2 picks its own default when omitted.
        threads: Number of CPU threads; MMseqs2 uses all cores when omitted.
        tmp_dir: Directory for MMseqs2 working files; a temporary directory
            that is removed afterwards is used when omitted.
        verbose: Log the search and the number of reported hits.

    Returns:
        One row per reported alignment with the columns ``query``,
        ``target``, ``identity`` (percentage), ``e-value``, ``bitscore``,
        ``alignment-length``, ``query-start``, ``query-end``,
        ``target-start``, and ``target-end``.

    Raises:
        FileNotFoundError: If the ``mmseqs`` executable is not installed.
        subprocess.CalledProcessError: If the MMseqs2 search fails.
        ValueError: If an MMseqs2 output line has an unexpected format.
    """
    _require_mmseqs()

    # Report MMseqs2 errors only; biotools logs its own progress messages.
    options = ["-v", "1", "--format-output", _FORMAT_COLUMNS, "-e", str(evalue)]
    if min_identity is not None:
        options += ["--min-seq-id", str(min_identity)]
    if min_alignment_length is not None:
        options += ["--min-aln-len", str(min_alignment_length)]
    if sensitivity is not None:
        options += ["-s", str(sensitivity)]
    if threads is not None:
        options += ["--threads", str(threads)]

    if tmp_dir is None:
        with tempfile.TemporaryDirectory() as tmp_root:
            result_file = Path(tmp_root) / "mmseqs_results.tsv"
            return _execute_search(
                query_fasta,
                target_fasta,
                result_file,
                tmp_root,
                options,
                verbose,
            )

    result_file = Path(tmp_dir) / "mmseqs_results.tsv"
    return _execute_search(
        query_fasta,
        target_fasta,
        result_file,
        tmp_dir,
        options,
        verbose,
    )


def _require_mmseqs() -> None:
    """Raise ``FileNotFoundError`` when the MMseqs2 executable is missing."""
    if shutil.which("mmseqs") is None:
        raise FileNotFoundError(
            "MMseqs2 was not found on PATH. Install it, for example with "
            "'conda install -c bioconda mmseqs2'."
        )


def _execute_search(
    query_fasta: str | PathLike[str],
    target_fasta: str | PathLike[str],
    result_file: Path,
    tmp_root: str | PathLike[str],
    options: list[str],
    verbose: bool,
) -> pd.DataFrame:
    """Run ``mmseqs easy-search`` and parse its tabular result file."""
    if verbose:
        logger.info(
            "Searching %s against %s with MMseqs2",
            query_fasta,
            target_fasta,
        )
    subprocess.run(
        [
            "mmseqs",
            "easy-search",
            str(query_fasta),
            str(target_fasta),
            str(result_file),
            str(tmp_root),
            *options,
        ],
        check=True,
    )
    results = _convert_output_to_df(result_file)
    if verbose:
        logger.info("MMseqs2 search returned %d hits", len(results))
    return results


def _convert_output_to_df(result_file: str | PathLike[str]) -> pd.DataFrame:
    """Convert MMseqs2 tabular output into a pandas DataFrame.

    The ``qheader``/``theader`` columns requested in :data:`_FORMAT_COLUMNS`
    carry the full FASTA headers, so names are passed through unchanged --
    including names that consist only of digits.
    """
    rows: list[dict[str, str | float]] = []
    expected_fields = len(_FORMAT_COLUMNS.split(","))

    with open(result_file) as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            fields = line.split("\t")
            if len(fields) != expected_fields:
                raise ValueError(
                    "Unexpected MMseqs2 output line: "
                    f"{line!r}"
                )
            (
                query,
                target,
                fident,
                alignment_length,
                _mismatch,
                _gap_open,
                query_start,
                query_end,
                target_start,
                target_end,
                evalue,
                bitscore,
            ) = fields

            identity = float(fident)
            if identity > 1.0:  # Older releases report percent directly.
                identity /= 100.0

            rows.append(
                {
                    "query": query,
                    "target": target,
                    "identity": identity * 100.0,
                    "e-value": float(evalue),
                    "bitscore": float(bitscore),
                    "alignment-length": int(alignment_length),
                    "query-start": int(query_start),
                    "query-end": int(query_end),
                    "target-start": int(target_start),
                    "target-end": int(target_end),
                }
            )

    return pd.DataFrame(rows, columns=_RESULT_COLUMNS)


def _read_fasta_headers(fasta_path: str | PathLike[str]) -> list[str]:
    """Read the FASTA header lines of ``fasta_path`` in input order."""
    headers: list[str] = []
    with open(fasta_path) as fp:
        for line in fp:
            line = line.strip()
            if line.startswith(">"):
                headers.append(line[1:])
    return headers


# ---------------------------------------------------------------------------
# Typed MMseqs2 API
# ---------------------------------------------------------------------------

# convertalis column template for :class:`Hit`. ``qheader``/``theader`` are
# used instead of ``query``/``target`` because MMseqs2 reports parsed sequence
# names (e.g. ``P12345``) in the latter, while the former carry the full FASTA
# header, which is what the public API promises to expose.
_HIT_FORMAT_COLUMNS = (
    "qheader,theader,fident,alnlen,mismatch,gapopen,"
    "qstart,qend,qlen,tstart,tend,tlen,qcov,tcov,evalue,bits"
)

# ``mmseqs search`` defaults to ``--alignment-mode 2``, which does not compute
# sequence identity, so ``fident``/``mismatch`` come back wrong. Mode 3 (the
# default of ``mmseqs easy-search``) adds ``seq.id`` and yields correct
# identity/coverage values. Mode 3 alone still discards the alignment
# backtrace, which ``mismatch``/``gapopen`` need, so :func:`search` also
# passes ``-a 1`` to keep the backtrace in the result database.
_SEARCH_ALIGNMENT_MODE = 3

# Field order matching :data:`_HIT_FORMAT_COLUMNS`.
_HIT_FIELDS: tuple[str, ...] = (
    "query",
    "target",
    "fident",
    "alnlen",
    "mismatch",
    "gapopen",
    "qstart",
    "qend",
    "qlen",
    "tstart",
    "tend",
    "tlen",
    "qcov",
    "tcov",
    "evalue",
    "bits",
)

_HIT_INT_FIELDS = frozenset(
    {
        "alnlen",
        "mismatch",
        "gapopen",
        "qstart",
        "qend",
        "qlen",
        "tstart",
        "tend",
        "tlen",
    }
)
_HIT_FLOAT_FIELDS = frozenset({"fident", "qcov", "tcov", "evalue", "bits"})


@dataclass(frozen=True)
class Hit:
    """A single MMseqs2 alignment row.

    ``query`` and ``target`` are FASTA headers (never MMseqs2-internal keys
    or parsed accessions).

    Coordinate and unit conventions:

    * ``qstart``/``qend`` and ``tstart``/``tend`` are 1-based, inclusive
      alignment endpoints on the query and target sequences.
    * ``fident`` is the sequence identity of the aligned region as a
      fraction in ``0`` to ``1``; ``qcov``/``tcov`` are the covered
      fractions of query and target, also in ``0`` to ``1``.
    * ``mismatch`` and ``gapopen`` are exact counters of mismatched aligned
      positions and opened gaps, derived from the alignment backtrace that
      :func:`search` stores via ``mmseqs search -a 1``.
    """

    query: str
    target: str
    fident: float
    alnlen: int
    mismatch: int
    gapopen: int
    qstart: int
    qend: int
    qlen: int
    tstart: int
    tend: int
    tlen: int
    qcov: float
    tcov: float
    evalue: float
    bits: float


def _run_mmseqs(args: list[str]) -> None:
    """Run an ``mmseqs`` subcommand, reporting only MMseqs2 errors.

    Raises:
        FileNotFoundError: If the ``mmseqs`` executable is not installed.
        subprocess.CalledProcessError: If the command exits non-zero.
    """
    _require_mmseqs()
    subprocess.run(["mmseqs", *args, "-v", "1"], check=True)


def _cache_root() -> Path:
    """Directory used to persist managed MMseqs2 databases."""
    base = os.environ.get("XDG_CACHE_HOME")
    root = Path(base) if base else Path.home() / ".cache"
    return root / "biotools" / "mmseqs"


def _managed_database_path(key: str) -> Path:
    """Return the path through the current-generation pointer for ``key``."""
    root = _cache_root()
    root.mkdir(parents=True, exist_ok=True)
    return root / f"{key}.cache" / "current" / "db"


def _database_files_complete(path: Path, require_headers: bool = False) -> bool:
    """Whether ``path`` looks like a complete MMseqs2 database.

    Checks the data file(s), the index, and the ``.dbtype`` marker. Handles
    single-file databases (``path``) and sharded databases (``path.0``,
    ``path.1``, ...). MMseqs2 writes one index for the whole database
    (``path.index``), including sharded ones, and one ``.dbtype`` marker.
    ``require_headers`` additionally demands the header database
    (``path_h`` with its own index) that sequence databases created from
    FASTA carry; result databases do not have one.
    """
    data_files: list[Path] = []
    if path.exists():
        data_files.append(path)
    else:
        part = 0
        while Path(f"{path}.{part}").exists():
            data_files.append(Path(f"{path}.{part}"))
            part += 1
    if not data_files:
        return False
    if not Path(f"{path}.index").exists():
        return False
    if not Path(f"{path}.dbtype").exists():
        return False
    if require_headers:
        if not Path(f"{path}_h").exists():
            return False
        if not Path(f"{path}_h.index").exists():
            return False
    return True


def _read_index_keys(path: Path) -> list[int]:
    """Read the internal database keys of ``path`` in database order.

    MMseqs2 stores the keys in the database index file (``path.index``;
    one index covers the whole database, also when sharded). Keys are *not*
    necessarily zero-based or contiguous: subsets and other derived
    databases keep the keys of their source sequences. The order of the
    returned keys matches the order in which ``convert2fasta`` emits the
    sequences.
    """
    keys: list[int] = []
    index_file = Path(f"{path}.index")
    if not index_file.exists():
        return keys
    with open(index_file) as fp:
        for line in fp:
            fields = line.split()
            if fields:
                keys.append(int(fields[0]))
    return keys


def _parse_hit_line(line: str) -> Hit:
    """Parse one tab-separated ``convertalis`` line into a :class:`Hit`."""
    fields = line.rstrip("\n").split("\t")
    if len(fields) != len(_HIT_FIELDS):
        raise ValueError(f"Unexpected MMseqs2 hit line: {line!r}")
    values: dict[str, Any] = {}
    for name, raw in zip(_HIT_FIELDS, fields):
        if name in _HIT_INT_FIELDS:
            values[name] = int(raw)
        elif name in _HIT_FLOAT_FIELDS:
            values[name] = float(raw)
        else:
            values[name] = raw
    return Hit(**values)


def _validate_hit_field(name: str) -> None:
    if name not in _HIT_FIELDS:
        raise ValueError(
            f"Unknown MMseqs2 hit field {name!r}; choose from "
            f"{list(_HIT_FIELDS)}"
        )


def _read_first_sequence(fasta_path: Path) -> str:
    """Read the sequence of the single FASTA record at ``fasta_path``."""
    sequence: list[str] = []
    seen_header = False
    with open(fasta_path) as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if seen_header:
                    break
                seen_header = True
                continue
            sequence.append(line)
    if not seen_header:
        raise ValueError(f"No FASTA record found in {fasta_path}")
    return "".join(sequence)


def _write_fasta(pairs: Iterable[tuple[str, str]], path: Path) -> None:
    """Write ``(header, sequence)`` pairs as FASTA to ``path``."""
    with open(path, "w") as fp:
        for header, sequence in pairs:
            fp.write(f">{header}\n{sequence}\n")


class Database:
    """Path-backed handle to an MMseqs2 sequence database.

    Opening a database is lazy: no sequences are loaded until they are
    requested. Sequence names exposed by the public API are FASTA headers;
    MMseqs2-internal database keys are only exposed through :attr:`ids` and
    integer lookups.

    Internal keys are *not* necessarily zero-based or contiguous: databases
    created by :meth:`subset` or :func:`cluster` keep the keys of their
    source sequences. Integer arguments therefore refer to database keys,
    not to positions in :attr:`headers`.

    A database created by :meth:`subset` (or by :func:`cluster` for the
    representative database) lives in a temporary directory that is kept
    alive for as long as this handle is referenced and removed afterwards.
    Use an explicit path with :func:`createdb` when a database should
    outlive the handle.
    """

    def __init__(self, path: str | PathLike[str]) -> None:
        self._path = Path(path)
        if not _database_files_complete(self._path, require_headers=True):
            raise FileNotFoundError(
                f"Not a complete MMseqs2 database: {self._path}"
            )
        self._headers: tuple[str, ...] | None = None
        self._keys: tuple[int, ...] | None = None
        # Full headers and parsed names may each identify several keys.
        # Inherited lookup files are filtered against this database's keys.
        self._headers_to_keys: dict[str, list[int]] | None = None
        self._parsed_to_keys: dict[str, list[int]] | None = None
        # Holds a TemporaryDirectory for temporary-backed databases so the
        # backing files survive as long as this handle is referenced.
        self._keepalive: Any = None

    @property
    def path(self) -> Path:
        """Path of the MMseqs2 database."""
        return self._path

    def __len__(self) -> int:
        return len(self.ids)

    def __repr__(self) -> str:
        return f"Database({str(self._path)!r})"

    @property
    def ids(self) -> tuple[int, ...]:
        """Internal MMseqs2 database keys, in database order.

        These are the keys MMseqs2 stores in the database index; they are
        not necessarily zero-based or contiguous (subsets keep the keys of
        their source sequences). Integer lookups accept these keys.
        """
        if self._keys is None:
            self._keys = tuple(_read_index_keys(self._path))
        return self._keys

    @property
    def headers(self) -> tuple[str, ...]:
        """FASTA headers of all sequences, in database order."""
        if self._headers is None:
            self._headers = self._load_headers()
        return self._headers

    def _load_headers(self) -> tuple[str, ...]:
        with tempfile.TemporaryDirectory() as tmp:
            fasta = Path(tmp) / "headers.fasta"
            _run_mmseqs(["convert2fasta", str(self._path), str(fasta)])
            return tuple(_read_fasta_headers(fasta))

    def _keyed_headers(self) -> tuple[tuple[int, str], ...]:
        """Pair each internal key with its FASTA header, in database order."""
        keys = self.ids
        headers = self.headers
        if len(keys) != len(headers):
            raise RuntimeError(
                f"Database {self._path} reports {len(keys)} keys but "
                f"{len(headers)} headers; the database may be corrupted."
            )
        return tuple(zip(keys, headers))

    def _name_lookups(
        self,
    ) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
        """Return ``(full header -> keys, parsed name -> keys)`` mappings.

        Values are lists because the same name can belong to several
        sequences; callers decide how to treat ambiguity.
        """
        if self._headers_to_keys is None:
            headers_to_keys: dict[str, list[int]] = {}
            parsed_to_keys: dict[str, list[int]] = {}
            for key, header in self._keyed_headers():
                headers_to_keys.setdefault(header, []).append(key)
                tokens = header.split()
                if tokens:
                    parsed_to_keys.setdefault(tokens[0], []).append(key)
            lookup_path = Path(f"{self._path}.lookup")
            if lookup_path.exists():
                present_keys = set(self.ids)
                with open(lookup_path) as fp:
                    for line in fp:
                        fields = line.rstrip("\n").split("\t")
                        if len(fields) < 2:
                            continue
                        key = int(fields[0])
                        if key in present_keys:
                            matches = parsed_to_keys.setdefault(fields[1], [])
                            if key not in matches:
                                matches.append(key)
            self._headers_to_keys = headers_to_keys
            self._parsed_to_keys = parsed_to_keys
        return self._headers_to_keys, self._parsed_to_keys  # type: ignore[return-value]

    @property
    def lookup(self) -> MappingProxyType:
        """Read-only mapping from sequence name to internal database key.

        The mapping contains full FASTA headers and, where unambiguous, the
        parsed names MMseqs2 derives from them. Names shared by several
        sequences are omitted because a mapping cannot represent them
        uniquely. Intended for debugging and interoperability; prefer
        :meth:`sequence`, :meth:`contains`, and :meth:`subset`, which
        accept either form and reject ambiguous names explicitly.
        """
        headers_to_keys, parsed_to_keys = self._name_lookups()
        mapping: dict[str, int] = {}
        for name, keys in headers_to_keys.items():
            if len(keys) == 1:
                mapping[name] = keys[0]
            else:
                logger.debug(
                    "Omitting ambiguous name %r (%d sequences) from lookup",
                    name,
                    len(keys),
                )
        for name, keys in parsed_to_keys.items():
            if name in mapping:
                continue
            if len(keys) == 1:
                mapping[name] = keys[0]
        return MappingProxyType(mapping)

    def header(self, sequence_key: int) -> str:
        """FASTA header stored under internal database key ``sequence_key``.

        Raises:
            KeyError: If no sequence carries the key.
        """
        if isinstance(sequence_key, bool) or not isinstance(sequence_key, int):
            raise TypeError(
                "Sequence key must be an int, got "
                f"{type(sequence_key).__name__}"
            )
        position = self._key_position(sequence_key)
        return self.headers[position]

    def _key_position(self, sequence_key: int) -> int:
        """Index of ``sequence_key`` within :attr:`ids`, or raise KeyError."""
        keys = self.ids
        for position, key in enumerate(keys):
            if key == sequence_key:
                return position
        raise KeyError(
            f"Database key {sequence_key} is not in database {self._path}"
        )

    def contains(self, name_or_id: str | int) -> bool:
        """Whether exactly one sequence is identified by the argument.

        Accepts internal keys, full FASTA headers, and parsed names. Names
        shared by several sequences are reported as not contained, because
        they cannot select a single record unambiguously.
        """
        try:
            self._resolve(name_or_id)
        except (KeyError, ValueError):
            return False
        return True

    def sequence(self, name_or_id: str | int) -> str:
        """Sequence string for an internal key, FASTA header, or parsed name.

        Raises:
            KeyError: If no sequence matches.
            ValueError: If the identifier matches several sequences.
        """
        key = self._resolve(name_or_id)
        return self._fetch_sequence(key)

    def _fetch_sequence(self, key: int) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            keys = tmp_path / "keys.txt"
            keys.write_text(f"{key}\n")
            subset = tmp_path / "single"
            _run_mmseqs(
                [
                    "createsubdb",
                    str(keys),
                    str(self._path),
                    str(subset),
                    "--id-mode",
                    "0",
                ]
            )
            fasta = tmp_path / "sequence.fasta"
            _run_mmseqs(["convert2fasta", str(subset), str(fasta)])
            return _read_first_sequence(fasta)

    def subset(self, names_or_ids: Iterable[str | int]) -> Database:
        """Create a database holding exactly the given sequences.

        Selection may mix internal keys, full FASTA headers, and parsed
        names; duplicates are collapsed and ambiguous names are rejected.
        The new database preserves the sequence order of this database and
        keeps the internal keys of the selected sequences. The result lives
        in a temporary directory that is kept alive while the returned
        handle is referenced.
        """
        keys: list[int] = []
        seen: set[int] = set()
        for item in names_or_ids:
            key = self._resolve(item)
            if key not in seen:
                seen.add(key)
                keys.append(key)
        if not keys:
            raise ValueError(
                "subset() requires at least one sequence name or ID"
            )
        keys.sort()

        keepalive = tempfile.TemporaryDirectory()
        db_path = Path(keepalive.name) / "subset"
        keys_file = Path(keepalive.name) / "keys.txt"
        keys_file.write_text("".join(f"{key}\n" for key in keys))
        _run_mmseqs(
            [
                "createsubdb",
                str(keys_file),
                str(self._path),
                str(db_path),
                "--id-mode",
                "0",
            ]
        )
        database = Database(db_path)
        database._keepalive = keepalive
        return database

    def _find_keys(self, name_or_id: str | int) -> list[int]:
        """All database keys matching a key, full header, or parsed name."""
        if isinstance(name_or_id, bool):
            raise TypeError("Sequence key must be an int, not a bool")
        if isinstance(name_or_id, int):
            return [name_or_id] if name_or_id in self.ids else []
        if not isinstance(name_or_id, str):
            raise TypeError(
                "Sequence identifier must be a str or int, got "
                f"{type(name_or_id).__name__}"
            )
        headers_to_keys, parsed_to_keys = self._name_lookups()
        matches = headers_to_keys.get(name_or_id)
        if matches:
            return list(matches)
        return list(parsed_to_keys.get(name_or_id, ()))

    def _resolve(self, name_or_id: str | int) -> int:
        """Resolve a key, header, or parsed name to one database key.

        Raises:
            KeyError: If nothing matches.
            ValueError: If the identifier matches several sequences.
        """
        matches = self._find_keys(name_or_id)
        if not matches:
            raise KeyError(
                f"Sequence {name_or_id!r} is not in database {self._path}"
            )
        if len(matches) > 1:
            raise ValueError(
                f"Sequence identifier {name_or_id!r} matches "
                f"{len(matches)} sequences in database {self._path}; use a "
                "full FASTA header or an internal key to select one "
                "unambiguously."
            )
        return matches[0]


class SearchResults:
    """Lazy, iterable collection of :class:`Hit` objects.

    Iteration streams hits from the MMseqs2 result database; the full hit set
    is never materialized in memory unless :meth:`to_dataframe` is called.
    The object keeps its query/target databases, the result database, and the
    temporary working files alive for as long as it is referenced. Each
    instance converts its result database into its own TSV file, so several
    result objects may share one working directory without collisions.
    """

    def __init__(
        self,
        query_db: Database,
        target_db: Database,
        result_db: str | PathLike[str],
        owners: Sequence[Any] = (),
    ) -> None:
        self._query_db = query_db
        self._target_db = target_db
        self._result_db = Path(result_db)
        # Holds TemporaryDirectory objects so working files survive while
        # results are still being consumed.
        self._owners = list(owners)
        self._tsv_path: Path | None = None

    def __iter__(self) -> Iterator[Hit]:
        tsv_path = self._ensure_tsv()
        with open(tsv_path) as fp:
            for line in fp:
                if not line.strip():
                    continue
                yield _parse_hit_line(line)

    def _ensure_tsv(self) -> Path:
        if self._tsv_path is None:
            # A private directory also isolates directly constructed result
            # handles whose databases have the same parent directory.
            with tempfile.TemporaryDirectory(
                prefix="mmseqs-hits-", dir=self._result_db.parent
            ) as tmp:
                partial_path = Path(tmp) / "hits.tsv"
                _run_mmseqs(
                    [
                        "convertalis",
                        str(self._query_db.path),
                        str(self._target_db.path),
                        str(self._result_db),
                        str(partial_path),
                        "--format-output",
                        _HIT_FORMAT_COLUMNS,
                    ]
                )
                # Give each instance its own cache and publish only success.
                tsv_path = self._result_db.parent / f"hits-{uuid4().hex}.tsv"
                os.replace(partial_path, tsv_path)
                self._tsv_path = tsv_path
        return self._tsv_path

    def to_dataframe(self) -> pd.DataFrame:
        """Materialize all hits as a DataFrame with one column per
        :class:`Hit` field."""
        rows = [asdict(hit) for hit in self]
        return pd.DataFrame(rows, columns=list(_HIT_FIELDS))

    def to_tsv(
        self,
        path: str | PathLike[str],
        format: str | None = None,
    ) -> None:
        """Write the hits as TSV to ``path``.

        Args:
            path: Destination file.
            format: Optional ``convertalis`` ``--format-output`` column
                template. Defaults to the columns backing :class:`Hit`.
        """
        destination = Path(path)
        if format is None:
            shutil.copyfile(self._ensure_tsv(), destination)
        else:
            _run_mmseqs(
                [
                    "convertalis",
                    str(self._query_db.path),
                    str(self._target_db.path),
                    str(self._result_db),
                    str(destination),
                    "--format-output",
                    format,
                ]
            )


class ClusterResult:
    """Outcome of :func:`cluster`: representatives plus memberships.

    The representative database and membership mapping reference FASTA
    headers. The representative database is kept alive while this result is
    referenced.
    """

    def __init__(
        self,
        source: Database,
        members: dict[str, list[str]],
        representatives: Database,
    ) -> None:
        self._source = source
        self._members = members
        self._representatives = representatives

    @property
    def members(self) -> dict[str, list[str]]:
        """Mapping of representative name to its member names."""
        return self._members

    @property
    def representatives(self) -> Database:
        """Database of cluster representative sequences."""
        return self._representatives

    def to_fasta(self, path: str | PathLike[str]) -> None:
        """Write the representative sequences as FASTA."""
        _run_mmseqs(
            [
                "convert2fasta",
                str(self._representatives.path),
                str(path),
            ]
        )

    def to_tsv(self, path: str | PathLike[str]) -> None:
        """Write the representative-to-member mapping as TSV."""
        with open(path, "w") as fp:
            for representative, member_list in self._members.items():
                for member in member_list:
                    fp.write(f"{representative}\t{member}\n")


@contextlib.contextmanager
def _cache_lock(key: str) -> Iterator[None]:
    """Serialize database creation for one managed cache key.

    Uses an advisory ``flock`` where available. On platforms without
    ``fcntl`` creation proceeds without the lock; single-process use is
    unaffected either way.
    """
    lock_path = _cache_root() / f"{key}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+") as lock_file:
        if fcntl is not None:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        yield


def _publish_staged_database(staging_root: Path, db_path: Path) -> None:
    """Publish a complete generation by atomically replacing its pointer.

    Generation files are never replaced individually. Readers pin the resolved
    path under the cache lock, so old handles keep using their old generation
    even when another caller rebuilds the same cache entry. Retained
    generations must not be deleted while handles may still use them.
    """
    entry = db_path.parent.parent
    entry.mkdir(parents=True, exist_ok=True)
    generation = entry / f"generation-{uuid4().hex}"
    os.replace(staging_root, generation)
    pointer = entry / f".current-{uuid4().hex}"
    try:
        pointer.symlink_to(generation.name, target_is_directory=True)
        os.replace(pointer, entry / "current")
    finally:
        pointer.unlink(missing_ok=True)


def _createdb_managed(
    source: Path,
    db_path: Path,
    threads: int | None,
) -> None:
    """Build a private generation and publish it only once complete.

    A failed publication leaves either the previous generation or the new
    complete one selected. An unreferenced generation may remain after an
    interruption, but no reader can observe a mixture of generations.
    """
    staging_root = Path(
        tempfile.mkdtemp(prefix=".staging-", dir=str(_cache_root()))
    )
    try:
        staged_db = staging_root / "db"
        _run_createdb(source, staged_db, threads)
        if not _database_files_complete(staged_db, require_headers=True):
            raise RuntimeError(
                "MMseqs2 did not produce a complete database for "
                f"{db_path}"
            )
        _publish_staged_database(staging_root, db_path)
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)


def _explicit_database_exists(path: Path) -> bool:
    """Whether the destination prefix already has database artifacts."""
    for child in path.parent.iterdir():
        if not child.name.startswith(path.name):
            continue
        suffix = child.name[len(path.name):]
        if (
            suffix in ("", ".index", ".dbtype", ".lookup", ".source")
            or suffix.startswith("_h")
            or (suffix.startswith(".") and suffix[1:].isdigit())
        ):
            return True
    return False


def createdb(
    seqs: str | PathLike[str] | Iterable[tuple[str, str]],
    path: str | PathLike[str] | None = None,
    *,
    threads: int | None = None,
    rebuild: bool = False,
) -> Database:
    """Create an MMseqs2 sequence database.

    Args:
        seqs: FASTA file path, or an iterable of ``(header, sequence)`` pairs.
        path: Destination database path. When omitted, a managed location is
            used: file inputs are cached by resolved path, size, and mtime,
            and iterable inputs by content, so repeated calls reuse the same
            database. Managed cache entries are created under a lock and
            published as complete generations via an atomic pointer switch.
            Existing handles keep their generation across rebuilds. Any missing
            parent directories are created for an explicit ``path``; existing
            destination database artifacts raise ``FileExistsError``.
        threads: Number of CPU threads; MMseqs2 uses all cores when omitted.
        rebuild: Ignore an existing managed cache entry and rebuild it from
            the current input. Use this after the input file changed without
            its path, size, or mtime changing. Only applies to managed
            cache locations. Existing explicit destinations are rejected
            regardless of this flag.

    Returns:
        A :class:`Database` handle for the created database.
    """
    _require_mmseqs()

    # Resolve the input to a concrete FASTA path, staging iterables to a
    # temporary file when necessary.
    staged: tuple[Any, Path] | None = None
    if isinstance(seqs, (str, PathLike)):
        source = Path(seqs)
        if not source.exists():
            raise FileNotFoundError(f"FASTA file not found: {source}")
    else:
        staged = _stage_iterable(seqs)
        source = staged[1]

    try:
        if path is not None:
            db_path = Path(path)
            db_path.parent.mkdir(parents=True, exist_ok=True)
            if _explicit_database_exists(db_path):
                raise FileExistsError(
                    f"Database destination already exists: {db_path}"
                )
            _run_createdb(source, db_path, threads)
            return Database(db_path)

        key = (
            _file_cache_key(source)
            if staged is None
            else _content_cache_key(source)
        )
        db_path = _managed_database_path(key)
        with _cache_lock(key):
            # Re-check inside the lock: another process may have created the
            # database while this one waited.
            complete = _database_files_complete(db_path, require_headers=True)
            if rebuild or not complete:
                _createdb_managed(source, db_path, threads)
            # Resolve under the lock: this handle must stay on this generation.
            return Database(db_path.resolve(strict=True))
    finally:
        if staged is not None:
            shutil.rmtree(staged[0].name, ignore_errors=True)


def search(
    query_db: Database | str | PathLike[str] | Iterable[tuple[str, str]],
    target_db: Database | str | PathLike[str] | Iterable[tuple[str, str]],
    *,
    min_seq_id: float | None = None,
    cov: float | None = None,
    cov_mode: int = 0,
    max_seqs: int | None = None,
    evalue: float | None = None,
    threads: int | None = None,
    tmp: str | PathLike[str] | None = None,
    unique_targets: bool = False,
    best_by: str = "bits",
    tie_break: str = "fident",
) -> SearchResults | list[Hit]:
    """Search one MMseqs2 database against another.

    Args:
        query_db: Query :class:`Database`, FASTA path, or iterable of
            ``(header, sequence)`` pairs.
        target_db: Target database, path, or sequence iterable.
        min_seq_id: Minimum sequence identity (fraction 0-1).
        cov: Minimum coverage fraction (see ``cov_mode``).
        cov_mode: MMseqs2 ``--cov-mode`` (0-5); mode 0 requires the
            coverage fraction to hold for both query and target.
        max_seqs: Maximum results per query passing the prefilter.
        evalue: Maximum E-value to report.
        threads: Number of CPU threads.
        tmp: Working directory; a temporary directory removed afterwards is
            used when omitted. Each search creates its own subdirectory
            inside it, so repeated searches may share one directory. Files
            inside an explicit ``tmp`` persist while the returned results are
            referenced; materialized Hit objects do not retain these files.
        unique_targets: Reduce to one hit per target via :func:`best_per_group`
            instead of returning the full hit list.
        best_by: Field maximized when ``unique_targets`` is set.
        tie_break: Field used to break ties when ``unique_targets`` is set.

    Returns:
        Lazy :class:`SearchResults`, or a ``list[Hit]`` of best-per-target
        hits when ``unique_targets`` is true.

    Notes:
        The search stores the alignment backtrace (``mmseqs search -a 1``)
        so that :attr:`Hit.mismatch` and :attr:`Hit.gapopen` are exact
        counters; this increases the size of the result database on disk.
    """
    _require_mmseqs()
    query = _as_database(query_db)
    target = _as_database(target_db)
    _validate_hit_field(best_by)
    _validate_hit_field(tie_break)

    # Every search gets its own working subdirectory, so repeated searches
    # may share the same ``tmp`` directory without name collisions. The
    # subdirectory is removed with the results once nothing references them
    # any more.
    tmp_owner: Any = None
    if tmp is None:
        tmp_owner = tempfile.TemporaryDirectory()
        base_dir = tmp_owner.name
    else:
        Path(tmp).mkdir(parents=True, exist_ok=True)
        base_dir = str(tmp)
    work_owner = tempfile.TemporaryDirectory(
        prefix="mmseqs-search-", dir=base_dir
    )
    work_dir = Path(work_owner.name)

    result_db = work_dir / "search_result"
    args = [
        "search",
        str(query.path),
        str(target.path),
        str(result_db),
        str(work_dir),
        "--alignment-mode",
        str(_SEARCH_ALIGNMENT_MODE),
        # Keep the alignment backtrace so convertalis can compute exact
        # mismatch/gapopen counters; mode 3 alone discards it.
        "-a",
        "1",
    ]
    if evalue is not None:
        args += ["-e", str(evalue)]
    if min_seq_id is not None:
        args += ["--min-seq-id", str(min_seq_id)]
    if cov is not None:
        args += ["-c", str(cov)]
    if cov_mode:
        args += ["--cov-mode", str(cov_mode)]
    if max_seqs is not None:
        args += ["--max-seqs", str(max_seqs)]
    if threads is not None:
        args += ["--threads", str(threads)]
    _run_mmseqs(args)
    logger.info("MMseqs2 search of %s against %s finished", query.path, target.path)

    owners = [owner for owner in (tmp_owner, work_owner) if owner is not None]
    results = SearchResults(query, target, result_db, owners=owners)
    if unique_targets:
        return best_per_group(
            results, key="target", by=best_by, tie_break=tie_break
        )
    return results


def cluster(
    query_db: Database | str | PathLike[str] | Iterable[tuple[str, str]],
    *,
    min_seq_id: float = 0.9,
    cov: float = 1.0,
    threads: int | None = None,
    tmp: str | PathLike[str] | None = None,
) -> ClusterResult:
    """Cluster a database and resolve representative memberships.

    Wraps ``mmseqs cluster``, ``createtsv --full-header``, and
    ``result2repseq``. Members and representatives are keyed by full FASTA
    header; the membership mapping is resolved from the full headers, so
    sequences whose parsed names collide stay distinct. Sequences sharing
    an identical full header cannot be told apart in the mapping.

    ``cov`` is passed to ``mmseqs cluster`` without ``--cov-mode``, i.e.
    with MMseqs2's default mode 0: the fraction must hold for the coverage
    of both the representative and the member.

    Args:
        query_db: Database (or path/sequence iterable) to cluster.
        min_seq_id: Minimum sequence identity between cluster members.
        cov: Minimum coverage fraction required for both cluster
            representatives and members (MMseqs2 ``--cov-mode`` 0).
        threads: Number of CPU threads.
        tmp: Working directory; a temporary directory removed afterwards is
            used when omitted. The clustering itself runs in a private
            subdirectory that is removed before this function returns, even
            when ``tmp`` is given explicitly.

    Returns:
        A :class:`ClusterResult` with `.representatives` and `.members`.
    """
    _require_mmseqs()
    source = _as_database(query_db)

    tmp_owner: Any = None
    if tmp is None:
        tmp_owner = tempfile.TemporaryDirectory()
        base_dir = tmp_owner.name
    else:
        Path(tmp).mkdir(parents=True, exist_ok=True)
        base_dir = str(tmp)
    # Private subdirectory per call: repeated cluster() calls may share the
    # same tmp directory without name collisions.
    work_owner = tempfile.TemporaryDirectory(
        prefix="mmseqs-cluster-", dir=base_dir
    )
    work_dir = Path(work_owner.name)

    try:
        cluster_db = work_dir / "cluster_result"
        args = [
            "cluster",
            str(source.path),
            str(cluster_db),
            str(work_dir),
            "--min-seq-id",
            str(min_seq_id),
            "-c",
            str(cov),
        ]
        if threads is not None:
            args += ["--threads", str(threads)]
        _run_mmseqs(args)

        tsv_path = work_dir / "clusters.tsv"
        # --full-header makes createtsv report the full FASTA headers
        # instead of the parsed names, which can collide between distinct
        # sequences.
        _run_mmseqs(
            [
                "createtsv",
                str(source.path),
                str(source.path),
                str(cluster_db),
                str(tsv_path),
                "--full-header",
                "1",
            ]
        )

        members = _read_cluster_members(tsv_path, source)

        rep_keepalive = tempfile.TemporaryDirectory()
        representatives_path = Path(rep_keepalive.name) / "representatives"
        _run_mmseqs(
            [
                "result2repseq",
                str(source.path),
                str(cluster_db),
                str(representatives_path),
            ]
        )
        representatives = Database(representatives_path)
        representatives._keepalive = rep_keepalive
    finally:
        # The cluster database and TSV are not needed after parsing; remove
        # them from both managed and user-provided working directories.
        shutil.rmtree(work_dir, ignore_errors=True)

    logger.info(
        "Clustered %s into %d clusters", source.path, len(members)
    )
    return ClusterResult(source, members, representatives)


def _read_cluster_members(tsv_path: Path, source: Database) -> dict[str, list[str]]:
    """Parse a ``createtsv --full-header`` membership TSV.

    Full headers are quoted by MMseqs2 when they contain whitespace; the
    quotes are stripped here. Every reported header must exist in the
    clustered database, otherwise the output is rejected instead of being
    silently passed through.
    """
    known_headers = set(source.headers)
    members: dict[str, list[str]] = {}
    with open(tsv_path) as fp:
        for line in fp:
            line = line.rstrip("\n")
            if not line:
                continue
            fields = line.split("\t")
            if len(fields) != 2:
                raise ValueError(
                    f"Unexpected createtsv line: {line!r}"
                )
            representative = _unquote_createtsv_field(fields[0])
            member = _unquote_createtsv_field(fields[1])
            for header in (representative, member):
                if header not in known_headers:
                    raise RuntimeError(
                        "createtsv reported header "
                        f"{header!r} which is not in database {source.path}; "
                        "the clustering output cannot be trusted."
                    )
            members.setdefault(representative, []).append(member)
    return members


def _unquote_createtsv_field(field: str) -> str:
    """Strip the quoting ``createtsv --full-header`` adds around headers.

    MMseqs2 wraps a full header in double quotes when it contains
    whitespace. FASTA headers containing double quotes are rejected by
    ``mmseqs createdb``, so a leading quote always marks quoting.
    """
    if len(field) >= 2 and field.startswith('"') and field.endswith('"'):
        return field[1:-1]
    return field


def best_per_group(
    hits: Iterable[Hit],
    *,
    key: str = "target",
    by: str = "bits",
    tie_break: str = "fident",
) -> list[Hit]:
    """Reduce hits to the best one per group.

    Args:
        hits: Iterable of :class:`Hit` objects (streamed, not materialized).
        key: Hit field defining the group (e.g. ``"target"``).
        by: Hit field maximized within each group. Note that the field is
            always *maximized*: ``by="evalue"`` selects the worst E-value
            per group, so use ``"bits"`` or ``"fident"`` for meaningful
            results.
        tie_break: Hit field used to break ties; the first hit wins when both
            values are equal.

    Returns:
        One :class:`Hit` per group, in first-seen group order.
    """
    _validate_hit_field(key)
    _validate_hit_field(by)
    _validate_hit_field(tie_break)

    best: dict[Any, Hit] = {}
    for hit in hits:
        group = getattr(hit, key)
        candidate = (getattr(hit, by), getattr(hit, tie_break))
        current = best.get(group)
        if current is None or candidate > (
            getattr(current, by),
            getattr(current, tie_break),
        ):
            best[group] = hit
    return list(best.values())


def convertalis(
    result_db: str | PathLike[str],
    format: str | None = None,
    *,
    query_db: Database,
    target_db: Database,
) -> str:
    """Expert escape hatch: raw ``convertalis`` TSV output as text.

    Normal workflows should use :class:`SearchResults`, which exposes the same
    fields as typed objects. This exists for debugging and for interoperating
    with tools that expect raw ``convertalis`` output.

    Args:
        result_db: Path to an MMseqs2 result database.
        format: Optional ``convertalis`` ``--format-output`` column template.
        query_db: Query database the result was produced from.
        target_db: Target database the result was produced from.

    Returns:
        The convertalis output as a string.
    """
    _require_mmseqs()
    if not isinstance(query_db, Database) or not isinstance(target_db, Database):
        raise TypeError("query_db and target_db must be Database objects")
    result_path = Path(result_db)
    if not _database_files_complete(result_path):
        raise FileNotFoundError(
            f"Not a complete MMseqs2 result database: {result_path}"
        )
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "convertalis.tsv"
        args = [
            "convertalis",
            str(query_db.path),
            str(target_db.path),
            str(result_path),
            str(out),
        ]
        if format is not None:
            args += ["--format-output", format]
        _run_mmseqs(args)
        return out.read_text()


def _as_database(
    value: Database | str | PathLike[str] | Iterable[tuple[str, str]],
) -> Database:
    """Coerce a Database, path, or sequence iterable into a Database."""
    if isinstance(value, Database):
        return value
    return createdb(value)


def _run_createdb(
    seqs: str | PathLike[str] | Iterable[tuple[str, str]],
    db_path: Path,
    threads: int | None,
) -> None:
    """Run ``mmseqs createdb``; ``seqs`` must already be a file path."""
    if not isinstance(seqs, (str, PathLike)):
        raise TypeError("createdb expected a staged FASTA path here")
    args = ["createdb", str(seqs), str(db_path)]
    if threads is not None:
        args += ["--threads", str(threads)]
    _run_mmseqs(args)


def _stage_iterable(
    pairs: Iterable[tuple[str, str]],
) -> tuple[Any, Path]:
    """Write ``(header, sequence)`` pairs to a temporary FASTA file.

    Returns ``(TemporaryDirectory, fasta_path)``; the caller owns cleanup.
    """
    keepalive = tempfile.TemporaryDirectory()
    fasta = Path(keepalive.name) / "input.fasta"
    count = 0
    with open(fasta, "w") as fp:
        for header, sequence in pairs:
            fp.write(f">{header}\n{sequence}\n")
            count += 1
    if count == 0:
        raise ValueError("No sequences provided to createdb()")
    return keepalive, fasta


def _file_cache_key(path: Path) -> str:
    """Cache key for a file, based on its resolved path, size, and mtime."""
    stat = path.stat()
    digest = hashlib.sha256()
    digest.update(str(path.resolve()).encode())
    digest.update(str(stat.st_size).encode())
    digest.update(str(stat.st_mtime_ns).encode())
    return digest.hexdigest()


def _content_cache_key(path: Path) -> str:
    """Cache key for a file, based on its content."""
    digest = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
