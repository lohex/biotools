# Sequence module

[Back to the main README](../../README.md) · [Documentation overview](../README.md)

## Inhaltsverzeichnis

- [Installation and external tools](#installation-and-external-tools)
- [Global protein alignment](#global-protein-alignment)
  - [Aligned sequences](#aligned-sequences)
  - [Score, identity, and similarity](#score-identity-and-similarity)
  - [Gap penalties](#gap-penalties)
- [FASTA files](#fasta-files)
  - [Write FASTA](#write-fasta)
  - [Read FASTA](#read-fasta)
- [Local BLAST searches](#local-blast-searches)
- [MMseqs2 similarity searches](#mmseqs2-similarity-searches)
- [Compatibility imports](#compatibility-imports)

`biotools.sequence` provides small helpers for protein-sequence alignment,
simple FASTA files, local protein BLAST databases, and MMseqs2 similarity
searches.

## Installation and external tools

Sequence alignment and FASTA support are included in the base installation:

```bash
python -m pip install -e .
```

Local BLAST workflows additionally require the NCBI BLAST+ executables
`makeblastdb` and `blastp` on `PATH`. MMseqs2 similarity searches require the
`mmseqs` executable on `PATH`, for example via
`conda install -c bioconda mmseqs2`.

## Global protein alignment

The alignment helpers use Biotite's standard protein substitution matrix and
return the first optimal global alignment.

### Aligned sequences

```python
from biotools.sequence import global_alignment_seqs

sequence_a = "MKTAYIAKQRQISFVKSHFSRQ"
sequence_b = "MKTAYIAKQRTISFVKSHFSRQ"

aligned_a, aligned_b = global_alignment_seqs(sequence_a, sequence_b)
print(aligned_a)
print(aligned_b)
```

The returned strings contain `-` characters for alignment gaps.

### Score, identity, and similarity

```python
from biotools.sequence import (
    global_alignment_identity,
    global_alignment_score,
    global_alignment_similarity,
)

score = global_alignment_score(sequence_a, sequence_b)
identity = global_alignment_identity(sequence_a, sequence_b)
similarity = global_alignment_similarity(sequence_a, sequence_b)

print(score)
print(f"Identity: {identity:.1f}%")
print(f"Similarity: {similarity:.1f}%")
```

Identity counts exact matches and is normalized by the ungapped length of the
first sequence. Similarity considers aligned, non-gap residue pairs similar
when their score in Biotite's standard protein substitution matrix is
positive.

### Gap penalties

All four alignment functions accept the same `gap_penalty` argument. The
default is the affine penalty `(-10, -1)` for gap opening and extension. A
single integer selects a linear penalty:

```python
aligned_a, aligned_b = global_alignment_seqs(
    sequence_a,
    sequence_b,
    gap_penalty=(-12, -2),
)
```

## FASTA files

The FASTA helpers use mappings whose keys are complete header strings without
the leading `>`.

### Write FASTA

```python
from biotools.sequence import dict_to_fasta

dict_to_fasta(
    {
        "protein_a": "MKTAYIAKQRQISFVKSHFSRQ",
        "protein_b description": "GILGFVFTLTVPSER",
    },
    "proteins.fasta",
)
```

Each sequence is written as one line in insertion order.

### Read FASTA

```python
from biotools.sequence import fasta_to_dict

sequences = fasta_to_dict("proteins.fasta")
print(sequences["protein_a"])
```

Wrapped input sequences are joined into a single string. Empty lines are
ignored.

## Local BLAST searches

`BlastSearch` creates a local protein database when its index is absent and
reuses it on later calls:

```python
from biotools.sequence import BlastSearch

database = BlastSearch(
    input_fasta="proteins.fasta",
    db_name="proteins",
    description="Example protein database",
)
hits = database.search(
    "query.fasta",
    evalue=1e-10,
    min_coverage=0.9,
)
print(hits)
```

`min_coverage` accepts either a fraction such as `0.9` or a percentage such
as `90`. Results are returned as a pandas `DataFrame`; the current parser is
intended for database identifiers in the PDB-style format expected by the
project and retains hits above 50% sequence identity.

## MMseqs2 similarity searches

`mmseqs_search()` searches two FASTA files against each other with
[MMseqs2](https://github.com/soedinglab/mmseqs2) and returns the reported
alignments as a pandas `DataFrame`:

```python
from biotools.sequence import mmseqs_search

hits = mmseqs_search(
    "query.fasta",
    "target.fasta",
    evalue=1e-5,
    min_identity=0.5,
)
print(hits)
```

Each row is one alignment with the columns `query`, `target`, `identity`
(percentage), `e-value`, `bitscore`, `alignment-length`, `query-start`,
`query-end`, `target-start`, and `target-end`. The `query` and `target`
columns carry the full FASTA headers exactly as reported by MMseqs2. The
function runs `mmseqs easy-search`, removes its temporary working directory
afterwards, and raises `FileNotFoundError` when `mmseqs` is not installed.

Optional arguments control the search: `min_alignment_length` filters short
alignments, `sensitivity` maps to the MMseqs2 `-s` value, `threads` limits the
CPU cores, and `tmp_dir` keeps the MMseqs2 working files in a persistent
directory instead of a temporary one. Pass `verbose=False` to suppress
progress logging.

## Typed MMseqs2 API

For workflows that reuse databases, cluster sequences, or need typed hit
objects instead of a `DataFrame`, `biotools.sequence` also exposes a typed
MMseqs2 layer: `createdb()`, `search()`, `cluster()`, `best_per_group()`, a
`convertalis()` escape hatch, and the `Database`, `Hit`, `SearchResults`, and
`ClusterResult` types. All names in results are full FASTA headers, never
MMseqs2-internal numeric IDs.

```python
from biotools.sequence import createdb, search, cluster

query = createdb("query.fasta")          # path or iterable of (header, seq)
target = createdb("target.fasta")

results = search(query, target, evalue=1e-5, min_seq_id=0.5)
for hit in results:                      # lazy, streaming Hit objects
    print(hit.target, hit.fident, hit.evalue)

frame = results.to_dataframe()           # or results.to_tsv("hits.tsv")
```

`createdb()` accepts a FASTA path or an iterable of `(header, sequence)`
pairs. Without an explicit `path` it stores the database in a managed cache
keyed by file path/size/mtime or by content, so repeated calls reuse the same
database; pass `rebuild=True` to rebuild a managed cache entry from the
current input. Cache entries are built as complete generations and selected
by an atomic pointer switch. Existing handles retain their original generation
across rebuilds; `Database.path` identifies that generation. Previous
generations are retained while they may still be in use; automatic cache
cleanup is not provided. The generation layout uses filesystem symlinks.
Older flat cache entries are left in place and regenerated in the new layout
on first use. Explicit destination paths reject existing database artifacts
with `FileExistsError`, including when `rebuild=True` is passed.
`Database` exposes `len()`, `headers`, `ids`, `lookup`,
`header()`, `contains()`, `sequence()`, and `subset()`. Subset databases keep
the internal keys of their source sequences; integer access therefore uses
database keys (see `ids`), and names shared by several sequences are rejected
as ambiguous instead of silently resolving to one record. MMseqs2 accessions
from `.lookup` (for example `P12345` for a UniProt header) are accepted when
unambiguous; inherited lookup entries for keys outside a subset are ignored.

`search()` returns a lazy `SearchResults`; iterate it for `Hit` objects, call
`to_dataframe()`/`to_tsv()` to serialize, or pass `unique_targets=True` to get
only the best hit per target. Searches keep the alignment backtrace, so
`Hit.mismatch` and `Hit.gapopen` are exact counters. Each search runs in a
private working subdirectory, so repeated searches may share one `tmp`
directory. Missing `tmp` parents are created for searches and clustering.
Directly constructed `SearchResults` also use separate TSV caches when their
result databases share a directory.
`best_per_group(hits, key=..., by=..., tie_break=...)` reduces any hit list
to one entry per group. `cluster()` returns a `ClusterResult` with
`.members`, `.representatives`, `to_fasta()`, and `to_tsv()`; memberships are
keyed by full FASTA headers, so sequences with colliding parsed names stay
distinct. `convertalis(result_db, format, query_db=..., target_db=...)`
is an expert escape hatch that returns raw `convertalis` TSV text.

## Compatibility imports

The preferred public imports come from `biotools.sequence`. The historical
`biotools.seqtools` module remains a compatibility facade for existing code.
