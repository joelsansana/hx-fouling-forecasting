# Data

Two kinds of data live here:

| Directory      | Tracked | Contents                                                      |
| -------------- | ------- | ------------------------------------------------------------- |
| `data/raw/`    | **no**  | Proprietary plant exports and the original derived artefacts |
| `data/synthetic/` | yes | Synthetic raw-schema frames produced by `hxfouling synthetic` |

## `data/raw/` — proprietary, not distributed

The plant data are proprietary and are **never committed** (`.gitignore`,
`.gitattributes`, and a pre-commit type guard enforce this). They are owned by
the data provider and cannot be shared publicly; the public repository ships
only the synthetic generator. The tables below record provenance so a
collaborator with a copy of the exports can verify they have the same files.

All exports are 30-second plant historian extracts (`TS` index, UTC-naive),
one row per timestamp, 14 data columns plus the index.

| File                                      | Rows     | Period (first → last `TS`)       | sha256 (first 16) |
| ----------------------------------------- | -------- | -------------------------------- | ----------------- |
| `Dataset2_HX-A_Coimbra.csv`               | 961 778  | 2019-01-01 00:00:00 → 2019-11-30 23:58:30 | `059db398aa93181c` |
| `Dataset2_HX-B_Coimbra.csv`               | 961 778  | 2019-01-01 00:00:00 → 2019-11-30 23:58:30 | `45b567700004a324` |
| `Dataset2_HX-B_Coimbra_truncated_drive_copy.csv` | 508 690 | 2019-01-01 00:00:00 → 2019-06-26 16:09:30 | `3336455821d27e6d` |
| `Dataset2_HX-A_Coimbra_Apr21_Jul21.csv`   | 348 474  | 2021-04-01 00:00:00 → 2021-07-30 23:59:30 | `823daf5b202114b4` |
| `Dataset2_HX-A_Coimbra_clean.csv`         | 157 268  | 2019-01-02 11:30:30 → 2019-11-27 22:59:00 | `fe6cd768b76ef784` |
| `Dataset2_HX-B_Coimbra_clean.csv`         | 139 169  | 2019-01-02 16:36:30 → 2019-11-27 11:22:30 | `fdc03675f2dd74cf` |
| `Dataset2_HX-A_Coimbra_clean_resample.csv`| 8 837   | 2019-01-06 04:10:00 → 2019-11-20 00:30:00 | `55771706ee21b92c` |
| `Dataset2_HX-B_Coimbra_clean_resample.csv`| 8 209   | 2019-01-02 16:30:00 → 2019-11-27 11:20:00 | `76b5d562fc9710bf` |
| `Dataset2_HX-A_features.csv`              | 722      | batch-level, derived from the resampled frame | `a1e6847589b7a6fb` |
| `Dataset2_HX-B_features.csv`              | 713      | batch-level, derived from the resampled frame | `697d27bf9827db96` |

Full digests are produced by `sha256sum data/raw/*.csv`. The `_clean`,
`_clean_resample` and `_features` files are the original derived artefacts
that the port regresses against (`hxfouling regression --hx A|B`).

**Provenance note (HX-B).** The raw HX-B export that ships with the research
code bundle is a **half-year export** (508 690 rows, ending 2019-06-26), too
short to have produced the shipped B artefacts, which run until 2019-11-27.
It is kept for the record as `Dataset2_HX-B_Coimbra_truncated_drive_copy.csv`
(byte-identical to the bundle's file, same header). The complete export — the
one the artefacts were made from — is in the project's data bundle
(961 778 rows, through 2019-11-30; identical header); it was imported with
`cp -n` after checking its row count and last timestamp, and both copies
were verified by `sha256sum` against their sources. Run on the complete export,
the original code reproduces the shipped B artefacts **byte-identically**
(`clean`, `clean_resample`) and within floating-point noise (`features`), and
the port matches the shipped artefacts at floating-point noise over the whole
period (`reports/regression_b.md`, private).

The `Apr21_Jul21` export is an orphan: nothing in the research code reads it
and its product-id column is empty; it is kept alongside for completeness.
The `.xlsx` summary workbook in the source bundle is ignored.

## `data/synthetic/` — tracked

`hx_a_raw.csv` (and `hx_b_raw.csv`) are produced by the generator in
`hxfouling.synthetic` with a fixed seed. They follow the raw schema exactly,
carry a planted linear fouling trend per campaign (slope documented in the
generator docstring), reset at every cleaning, and use small integer product
ids. See `hxfouling synthetic --help`.

A second stand-in, `hxfouling.synthetic.make_synthetic_resampled`, is generated
in memory (not tracked): a resampled-schema frame whose dP follows the
mechanistic core, used where the research code reads the resampled frame and the
batch features directly (the hybrid strategies; `docs/hybrid.md`).
