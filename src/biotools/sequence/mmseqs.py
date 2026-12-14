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

import hashlib
import logging
import os
import shutil
import subprocess
import tempfile
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from os import PathLike
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

# Column order requested from ``mmseqs easy-search`` via --format-output.
_FORMAT_COLUMNS = (
    "query,target,fident,alnlen,mismatch,gapopen,"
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
    results = _convert_output_to_df(
        result_file, query_fasta, target_fasta
    )
    if verbose:
        logger.info("MMseqs2 search returned %d hits", len(results))
    return results


def _convert_output_to_df(
    result_file: str | PathLike[str],
    query_fasta: str | PathLike[str],
    target_fasta: str | PathLike[str],
) -> pd.DataFrame:
    """Convert MMseqs2 tabular output into a pandas DataFrame.

    Numeric sequence identifiers produced by older MMseqs2 releases are
    resolved to the FASTA headers at the corresponding input positions.
    """
    header_cache: dict[str, list[str]] = {}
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

            query = _resolve_sequence_name(query, query_fasta, header_cache)
            target = _resolve_sequence_name(target, target_fasta, header_cache)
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


def _resolve_sequence_name(
    value: str,
    fasta_path: str | PathLike[str],
    header_cache: dict[str, list[str]],
) -> str:
    """Resolve one MMseqs2 sequence identifier to a readable name.

    Current MMseqs2 releases report sequence names directly. Older releases
    report zero-based positions in the input FASTA; those are resolved to the
    corresponding FASTA headers.
    """
    if not value.isdigit():
        return value

    key = str(fasta_path)
    if key not in header_cache:
        header_cache[key] = _read_fasta_headers(fasta_path)
    headers = header_cache[key]
    return _resolve_id(value, headers)


def _read_fasta_headers(fasta_path: str | PathLike[str]) -> list[str]:
    """Read the FASTA header lines of ``fasta_path`` in input order."""
    headers: list[str] = []
    with open(fasta_path) as fp:
        for line in fp:
            line = line.strip()
            if line.startswith(">"):
                headers.append(line[1:])
    return headers


def _resolve_id(value: str, headers: list[str]) -> str:
    """Resolve a numeric MMseqs2 sequence ID to the FASTA header at its
    zero-based position, passing non-numeric names through unchanged."""
    if not value.isdigit():
        return value
    index = int(value)
    if not 0 <= index < len(headers):
        raise ValueError(
            f"MMseqs2 sequence index {value} is outside the input "
            f"database with {len(headers)} sequences."
        )
    return headers[index]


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
# identity/coverage values.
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

    ``query`` and ``target`` are FASTA headers (never MMseqs2-internal IDs or
    parsed accessions). ``fident``, ``qcov`` and ``tcov`` are fractions in the
    range ``0`` to ``1``.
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
    """Return (and ensure the parent of) a managed database path for ``key``."""
    root = _cache_root()
    root.mkdir(parents=True, exist_ok=True)
    return root / key


def _database_files_complete(path: Path) -> bool:
    """Whether ``path`` looks like a complete MMseqs2 database.

    Handles both single-file databases (``path``) and sharded databases
    (``path.0``, ``path.1``, ...).
    """
    has_data = path.exists() or Path(f"{path}.0").exists()
    return has_data and Path(f"{path}.index").exists()


def _count_sequences(path: Path) -> int:
    """Return the number of sequences in the database at ``path``."""
    index_path = Path(f"{path}.index")
    if not index_path.exists():
        raise FileNotFoundError(
            f"MMseqs2 database index not found: {index_path}"
        )
    count = 0
    with open(index_path) as fp:
        for line in fp:
            if line.strip():
                count += 1
    return count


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
    MMseqs2-internal numeric IDs are an implementation detail.

    A database created by :meth:`subset` (or by :func:`cluster` for the
    representative database) lives in a temporary directory that is kept alive
    for as long as this handle is referenced and removed afterwards. Use an
    explicit path with :func:`createdb` when a database should outlive the
    handle.
    """

    def __init__(self, path: str | PathLike[str]) -> None:
        self._path = Path(path)
        if not _database_files_complete(self._path):
            raise FileNotFoundError(
                f"Not a complete MMseqs2 database: {self._path}"
            )
        self._headers: tuple[str, ...] | None = None
        self._name_to_id: dict[str, int] | None = None
        # Holds a TemporaryDirectory for temporary-backed databases so the
        # backing files survive as long as this handle is referenced.
        self._keepalive: Any = None

    @property
    def path(self) -> Path:
        """Path of the MMseqs2 database."""
        return self._path

    def __len__(self) -> int:
        return _count_sequences(self._path)

    def __repr__(self) -> str:
        return f"Database({str(self._path)!r})"

    @property
    def ids(self) -> tuple[int, ...]:
        """Internal MMseqs2 IDs (zero-based sequence positions)."""
        return tuple(range(len(self)))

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

    @property
    def lookup(self) -> MappingProxyType:
        """Read-only mapping from sequence name to internal ID.

        The mapping prefers full FASTA headers and falls back to the parsed
        names MMseqs2 stores in its ``.lookup`` file. Intended for debugging
        and interoperability; prefer :meth:`sequence`, :meth:`contains`, and
        :meth:`subset`, which accept either form.
        """
        return MappingProxyType(dict(self._name_to_id_map()))

    def header(self, sequence_id: int) -> str:
        """FASTA header at internal ID ``sequence_id``."""
        headers = self.headers
        if not 0 <= sequence_id < len(headers):
            raise IndexError(
                f"Sequence ID {sequence_id} is outside the database with "
                f"{len(headers)} sequences."
            )
        return headers[sequence_id]

    def contains(self, name_or_id: str | int) -> bool:
        """Whether a FASTA header, parsed name, or internal ID is present."""
        try:
            self._resolve(name_or_id)
        except (KeyError, IndexError, ValueError):
            return False
        return True

    def sequence(self, name_or_id: str | int) -> str:
        """Sequence string for a FASTA header, parsed name, or internal ID."""
        position = self._resolve(name_or_id)
        return self._fetch_sequence(position)

    def _fetch_sequence(self, position: int) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            keys = tmp_path / "keys.txt"
            keys.write_text(f"{position}\n")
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

        Selection may mix FASTA headers, parsed names, and internal IDs;
        duplicates are collapsed. The new database preserves the sequence
        order of this database. The result lives in a temporary directory
        that is kept alive while the returned handle is referenced.
        """
        positions: list[int] = []
        seen: set[int] = set()
        for item in names_or_ids:
            position = self._resolve(item)
            if position not in seen:
                seen.add(position)
                positions.append(position)
        if not positions:
            raise ValueError(
                "subset() requires at least one sequence name or ID"
            )
        positions.sort()

        keepalive = tempfile.TemporaryDirectory()
        db_path = Path(keepalive.name) / "subset"
        keys = Path(keepalive.name) / "keys.txt"
        keys.write_text("".join(f"{position}\n" for position in positions))
        _run_mmseqs(
            [
                "createsubdb",
                str(keys),
                str(self._path),
                str(db_path),
                "--id-mode",
                "0",
            ]
        )
        database = Database(db_path)
        database._keepalive = keepalive
        return database

    def _resolve(self, name_or_id: str | int) -> int:
        """Resolve a name or internal ID to a zero-based position."""
        if isinstance(name_or_id, bool):
            raise TypeError("Sequence ID must be an int, not a bool")
        if isinstance(name_or_id, int):
            if not 0 <= name_or_id < len(self):
                raise IndexError(
                    f"Sequence ID {name_or_id} is outside the database with "
                    f"{len(self)} sequences."
                )
            return name_or_id
        if not isinstance(name_or_id, str):
            raise TypeError(
                "Sequence identifier must be a str or int, got "
                f"{type(name_or_id).__name__}"
            )
        mapping = self._name_to_id_map()
        try:
            return mapping[name_or_id]
        except KeyError:
            raise KeyError(
                f"Sequence {name_or_id!r} is not in database {self._path}"
            ) from None

    def _name_to_id_map(self) -> dict[str, int]:
        if self._name_to_id is None:
            mapping: dict[str, int] = {}
            for position, header in enumerate(self.headers):
                mapping[header] = position
            for name, position in (self._read_lookup() or {}).items():
                mapping.setdefault(name, position)
            self._name_to_id = mapping
        return self._name_to_id

    def _read_lookup(self) -> dict[str, int] | None:
        lookup_path = Path(f"{self._path}.lookup")
        if not lookup_path.exists():
            return None
        result: dict[str, int] = {}
        try:
            with open(lookup_path) as fp:
                for line in fp:
                    line = line.rstrip("\n")
                    if not line.strip():
                        continue
                    parts = line.split("\t")
                    if len(parts) < 2:
                        continue
                    result[parts[1]] = int(parts[0])
        except (OSError, ValueError):
            return None
        # Reject stale lookups (e.g. a subset DB inherits its parent's).
        if result and max(result.values()) >= len(self):
            return None
        return result


class SearchResults:
    """Lazy, iterable collection of :class:`Hit` objects.

    Iteration streams hits from the MMseqs2 result database; the full hit set
    is never materialized in memory unless :meth:`to_dataframe` is called.
    The object keeps its query/target databases and temporary working files
    alive for as long as it is referenced.
    """

    def __init__(
        self,
        query_db: Database,
        target_db: Database,
        result_db: str | PathLike[str],
        tmp_owner: Any = None,
    ) -> None:
        self._query_db = query_db
        self._target_db = target_db
        self._result_db = Path(result_db)
        # Holds a TemporaryDirectory so working files survive while results
        # are still being consumed.
        self._tmp_owner = tmp_owner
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
            self._tsv_path = self._result_db.parent / "mmseqs_hits.tsv"
            _run_mmseqs(
                [
                    "convertalis",
                    str(self._query_db.path),
                    str(self._target_db.path),
                    str(self._result_db),
                    str(self._tsv_path),
                    "--format-output",
                    _HIT_FORMAT_COLUMNS,
                ]
            )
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


def createdb(
    seqs: str | PathLike[str] | Iterable[tuple[str, str]],
    path: str | PathLike[str] | None = None,
    *,
    threads: int | None = None,
) -> Database:
    """Create an MMseqs2 sequence database.

    Args:
        seqs: FASTA file path, or an iterable of ``(header, sequence)`` pairs.
        path: Destination database path. When omitted, a managed location is
            used: file inputs are cached by path/size/mtime and iterable
            inputs by content, so repeated calls reuse the same database. Any
            missing parent directories are created for an explicit ``path``.
        threads: Number of CPU threads; MMseqs2 uses all cores when omitted.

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
            _run_createdb(source, db_path, threads)
            return Database(db_path)

        key = (
            _file_cache_key(source)
            if staged is None
            else _content_cache_key(source)
        )
        db_path = _managed_database_path(key)
        if not _database_files_complete(db_path):
            _run_createdb(source, db_path, threads)
        return Database(db_path)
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
        cov_mode: MMseqs2 ``--cov-mode`` (0-4).
        max_seqs: Maximum results per query passing the prefilter.
        evalue: Maximum E-value to report.
        threads: Number of CPU threads.
        tmp: Working directory; a temporary directory removed afterwards is
            used when omitted.
        unique_targets: Reduce to one hit per target via :func:`best_per_group`
            instead of returning the full hit list.
        best_by: Field maximized when ``unique_targets`` is set.
        tie_break: Field used to break ties when ``unique_targets`` is set.

    Returns:
        Lazy :class:`SearchResults`, or a ``list[Hit]`` of best-per-target
        hits when ``unique_targets`` is true.
    """
    _require_mmseqs()
    query = _as_database(query_db)
    target = _as_database(target_db)
    _validate_hit_field(best_by)
    _validate_hit_field(tie_break)

    tmp_owner: Any = None
    if tmp is None:
        tmp_owner = tempfile.TemporaryDirectory()
        tmp_path = Path(tmp_owner.name)
    else:
        tmp_path = Path(tmp)

    result_db = tmp_path / "search_result"
    args = [
        "search",
        str(query.path),
        str(target.path),
        str(result_db),
        str(tmp_path),
        "--alignment-mode",
        str(_SEARCH_ALIGNMENT_MODE),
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

    results = SearchResults(query, target, result_db, tmp_owner=tmp_owner)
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

    Wraps ``mmseqs cluster``, ``createtsv``, and ``result2repseq``. Members
    and representatives are keyed by FASTA header.

    Args:
        query_db: Database (or path/sequence iterable) to cluster.
        min_seq_id: Minimum sequence identity between cluster members.
        cov: Minimum coverage of the representative by each member.
        threads: Number of CPU threads.
        tmp: Working directory; a temporary directory removed afterwards is
            used when omitted.

    Returns:
        A :class:`ClusterResult` with `.representatives` and `.members`.
    """
    _require_mmseqs()
    source = _as_database(query_db)

    tmp_owner: Any = None
    if tmp is None:
        tmp_owner = tempfile.TemporaryDirectory()
        tmp_path = Path(tmp_owner.name)
    else:
        tmp_path = Path(tmp)

    cluster_db = tmp_path / "cluster_result"
    args = [
        "cluster",
        str(source.path),
        str(cluster_db),
        str(tmp_path),
        "--min-seq-id",
        str(min_seq_id),
        "-c",
        str(cov),
    ]
    if threads is not None:
        args += ["--threads", str(threads)]
    _run_mmseqs(args)

    tsv_path = tmp_path / "clusters.tsv"
    _run_mmseqs(
        [
            "createtsv",
            str(source.path),
            str(source.path),
            str(cluster_db),
            str(tsv_path),
        ]
    )

    members: dict[str, list[str]] = {}
    with open(tsv_path) as fp:
        for line in fp:
            line = line.rstrip("\n")
            if not line:
                continue
            representative, member = line.split("\t")
            rep_header = _resolve_name_to_header(representative, source)
            member_header = _resolve_name_to_header(member, source)
            members.setdefault(rep_header, []).append(member_header)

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

    logger.info(
        "Clustered %s into %d clusters", source.path, len(members)
    )
    return ClusterResult(source, members, representatives)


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
        by: Hit field maximized within each group.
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


def _resolve_name_to_header(name: str, db: Database) -> str:
    """Resolve an MMseqs2-reported name to the database's FASTA header."""
    try:
        position = db._resolve(name)
    except (KeyError, IndexError, ValueError):
        return name
    return db.headers[position]
