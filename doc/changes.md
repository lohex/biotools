# Changes

This file groups changes by package version. Record ongoing work under
`Unreleased`; when the package version changes, move those entries into a
dated version section and leave `Unreleased` ready for new work.

## Unreleased

## 0.10.1 - 2026-12-16

### Added

- Added `TODOS/mmseqs_python_api_review_consolidated.md`, consolidating
  MMseqs2 API review findings, reproduced correctness failures, remaining
  risks, and regression-test acceptance criteria.
- Added `mmseqs_search()` to `biotools.sequence` for FASTA-versus-FASTA
  similarity searches with MMseqs2, returning alignments as a pandas
  DataFrame with identity, E-value, bitscore, alignment length, and start/end
  positions.
- Added the planning document `TODOS/mmseqs_python_api.md`, defining the
  target MMseqs2 Python API (`Database`, `Hit`, `SearchResults`,
  `ClusterResult`, `createdb`, `cluster`, `search`, `subset`,
  `best_per_group`) as an evolution of `mmseqs_search()`.
- Added the typed MMseqs2 API to `biotools.sequence`: `createdb()`,
  `search()`, `cluster()`, `best_per_group()`, and a `convertalis()` escape
  hatch, plus the `Database`, `Hit`, `SearchResults`, and `ClusterResult`
  types. Search results are lazy, iterable `Hit` objects carrying full FASTA
  headers (never MMseqs2-internal IDs), with `to_dataframe()`/`to_tsv()`
  export; `createdb()` accepts FASTA paths or iterables of sequence pairs and
  caches managed databases by content.

### Changed

- Organized the changelog into dated package-version sections and clarified
  the versioning instructions for future updates.

### Fixed

- MMseqs2 follow-up fixes: managed cache rebuilds publish complete generations
  through an atomic pointer switch and keep existing handles on their original
  generation, preventing mixed data/index files after interrupted publication.
  Older flat cache entries are regenerated in the new layout on first use.
- Restored MMseqs2 accession lookup, including UniProt accessions in nested
  subsets, by filtering inherited lookup entries against actual database keys.
- Direct `SearchResults` instances use independent TSV caches and can retry
  failed conversions; searches and clustering create missing `tmp` parents.
- Explicit database destinations now reject existing database artifacts with
  `FileExistsError`, including with `rebuild=True`, instead of overwriting them.
- Added regression coverage for publication interruptions before and after the
  cache pointer switch, retained database handles, accession ambiguity, shared
  result directories, conversion retry, and explicit destination protection.
- MMseqs2 API review fixes: `Database.subset()` results keep the internal
  keys of their source sequences, integer access uses those keys, unknown
  identifiers raise `KeyError`, and parsed names shared by several sequences
  are rejected as ambiguous instead of silently resolving to one record.
- `search()` now keeps the MMseqs2 alignment backtrace, so `Hit.mismatch`
  and `Hit.gapopen` report exact counters instead of length-derived
  estimates.
- `cluster()` resolves memberships from full FASTA headers
  (`createtsv --full-header`) and validates them against the clustered
  database, so sequences whose parsed names collide stay distinct.
- `mmseqs_search()` requests `qheader`/`theader` columns and passes reported
  names through unchanged instead of resolving them against FASTA headers.
- Repeated `search()` calls may share one `tmp` directory: each search runs
  in a private working subdirectory, so result databases and TSV files no
  longer collide.
- The managed database cache is hardened: builds are serialized per cache
  key, staged, and published only when complete; incomplete cache entries
  are rebuilt on reuse. `createdb()` gained a `rebuild=True` option to force
  a rebuild of a managed cache entry.

## 0.9.1 - 2026-09-29

### Added

- Added streaming DCD/XTC contact-frequency analysis across all eight contact
  types, with once-prepared topology, per-frame residue-pair deduplication,
  periodic-image handling, fixed denominators, and fail-fast frame validation.

## 0.8.1 - 2026-09-29

### Added

- Added `plot_trajectory()` to the MD API for animated DCD/XTC visualization
  with a matching PDB topology, frame selection, and a configurable frame limit.

### Changed

- Clarified the repository versioning rule: each user-requested commit raises
  the subversion by exactly one; pushing that commit does not raise it again.

## 0.7.1 - 2026-09-28

### Added

- Extended interactive contact views with display-frame virtual mediator points
  for water bridges, escaped title and subtitle, exclusion and diagnostic notes,
  and separate residue-label universes per chain.

### Changed

- Documented the new public contact-view options and marked the biotools tasks
  complete in the pMHC viewer extension plan; pMHCdb integration remains open.

## 0.5.1 - 2026-09-28

### Changed

- Stopped tracking temporary Playwright browser-inspection logs and snapshots;
  ignore `.playwright-cli/` so future test artifacts stay local.

## 0.3.1 - 2026-09-27

### Added

- Added a top-level Hide/Show controls button to collapse the contact-view
  controller while preserving contact visibility, highlights, and open lists.
- Extended browser regression coverage for collapsing and reopening contact
  controls using mouse and keyboard, preserving viewer state and expanded lists.
- Added an executable 1BRS interactions notebook covering typed contact
  analysis, aggregation, distance and interaction matrices, interactive 3D
  contact filtering, and standalone HTML export.
- Added `plot_structure_contacts()` with typed contact geometry, grouped
  dashed connections, aromatic planes, water bridges, synchronized pair/type
  controls, residue labels, view presets, and standalone interactive HTML.
- Added a `patch_wireframe=True` overlay that draws the MSMS triangle grid
  only on selected surface patches; the molecular-surface notebook now uses a
  coarser mesh and distinct patch colors for a clearer three-patch view.
- Added a PDB2PQR/APBS backend for linearized or nonlinear, solvent- and
  ion-screened Poisson--Boltzmann potentials interpolated onto surface meshes.
- Added an integrated colorbar for scalar-field molecular-surface plots and a
  `patch=` option to render one connected patch with continuous colormap colors.
- Added an optional OpenMM adapter that assigns per-atom force-field charges,
  adds missing hydrogens in memory, validates surface-to-structure atom
  alignment, and forwards all charge sites to Coulomb surface mapping.
- Reworked the molecular-surface notebook to download PDB entry 1CRN and
  demonstrate hydrophobic patches and OpenMM-derived surface potential on a
  real protein rather than a synthetic one-atom-per-residue model.
- Added MSMS-backed triangulated solvent-excluded surfaces with stable atom
  mappings, hydrophobic and Coulomb-potential vertex fields, connected surface
  patches, deterministic label colors, area-uniform point/normal sampling, and
  interactive py3Dmol structure/mesh/normal visualization.
- Added an implementation TODO for optimized trajectory analysis of all eight
  contact types, electrostatics with and without OpenMM, and direct
  electrostatic/Lennard-Jones interaction-energy scores.
- Added fixed-length NVT/NPT production runs with DCD or XTC trajectories,
  CSV thermodynamics reporting, periodic checkpoints, continuation support,
  and structured result metadata.
- Added a typed, serializable contact-analysis API with stable atom identities,
  named criterion profiles, structured roles and geometry, preparation
  diagnostics, coverage, and reproducibility hashes.
- Added deterministic local orientation, proposal, geometric refinement, and
  independent re-evaluation of single-water bridges without an external
  hydration dependency.
- Added an optional fixed-solute, rigid-water OpenMM energy-refinement backend
  with explicit parameterization and nonfinite-energy failures.
- Added a complete interaction reference covering all eight interaction types,
  their calculations, thresholds, refinements, aggregation, and migration
  behavior.

### Changed

- Included the existing Playwright console log and UI snapshot from the
  contact-view inspection.
- Replaced the planned ProLIF integration in the peptide–MHC workflow with
  biotools contact detectors and the planned native trajectory/occupancy API;
  limited ProLIF references to optional external benchmarking and literature.
- Translated the trajectory-analysis and peptide–MHC planning documents in
  `TODOS/` into English, preserving their examples, equations, and requirements.
- Updated the contact/water implementation plan status to distinguish existing
  functionality from outstanding acceptance criteria and scientific validation.
- Added a package-versioning rule in `AGENTS.md`: increment the subversion for
  every commit and every push; when the user explicitly announces a new version,
  increment the major version and reset the subversion to zero instead.
- Documented the collapsible contact sidebar in the structure guide and
  refreshed the standalone 1BRS HTML example and interactions notebook outputs.
- Clarified in `AGENTS.md` that every new feature and bug fix must be documented
  under `Unreleased` in `doc/changes.md` before committing or pushing.
- Made the interactions notebook use the existing default stick display for
  amino acids participating in visible contacts without an explicit option.
- Reordered contact-view controls with Views first and separated contact lists,
  explicit expansion buttons, residue-pair descriptions, and independent
  visibility/highlight toggles supporting multiple highlighted contacts.
- Translated the interactions notebook into English and added a demonstration
  of simultaneous highlights and visible-contact residue sticks.
- Made MD pipeline stages accept preceding result objects directly, with
  configurable automatic selection between coordinates, XML States, and
  configuration-verified checkpoints.
- Refined contact chemistry and geometry: topology-derived termini and
  covalent exclusions, explicit thiolate/disulfide handling, van der Waals gap
  and clash reporting, separate tryptophan rings, ring planarity and projection
  checks, directional cation-pi filtering, and explicit water-bridge evidence.
- Extended compatibility contact records with named/unit-bearing geometry,
  structured roles and criteria, quality flags, aggregation counts and distance
  statistics, and the applied rule profile.
- Simplified the built-in contact profile names to `refined` and `legacy`.
- Clarified optional dependency installation and documented exactly when
  existing or missing water bridges are evaluated, how both local-refinement
  backends score candidates, and why neither requires a complete solvent box.

### Fixed

- Fixed active-contact sticks selecting no atoms for residues with a blank
  insertion code, with browser checks for visibility and stick removal.
- Added compatibility with both upstream and Ubuntu/Debian FreeSASA CLI depth
  options and JSON structure keys without masking unrelated FreeSASA errors.

## 0.1.1 - 2026-08-10

This is the first tagged GitHub release of `biotools`.

### Added

- Added geometric interchain and intrachain contact characterization for
  hydrogen bonds, salt bridges, hydrophobic and van der Waals contacts,
  aromatic interactions, cation-pi candidates, and water bridges.
- Added residue distance and interaction matrices with intrachain and
  interchain Matplotlib heatmaps.
- Added direct DSSP integration with secondary-structure strings, relative and
  absolute SASA, and temporary compatibility records for generated PDB files.
- Added FreeSASA-based per-residue and per-chain SASA plus two-chain buried
  interaction-surface analysis.
- Added RCSB structure metadata retrieval.
- Added OpenMM preparation, minimization, NVT/NPT equilibration, gentle NVT
  heating, convergence monitoring, continuation files, optimizer restarts, and
  diagnostic plots.

### Changed

- Set the minimum supported Python version to 3.11.
- Made CUDA-heavy molecular-dynamics dependencies optional through the `md`
  extra and added a CPU-only OpenMM topology backend through `contacts`.
- Added Matplotlib to the base installation for structural plots.
- Split structure and sequence functionality into focused packages while
  retaining `pdbtools`, `seqtools`, and `mdtools` compatibility imports.
- Reorganized the documentation into module guides and introduced the new
  interaction-analysis logo.

### Fixed

- Fixed protein alignment similarity scoring by using Biotite's
  `SubstitutionMatrix.get_score()` API.
