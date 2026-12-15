# Prompt for a coding agent: generate FluxIT metadata from my records

> This is the second half of a prompt. Write the first half yourself: what
> format your station metadata is in, where the files are, what you know
> about the station. Then paste what follows, and give the agent this
> folder — or the FluxIT repository, which contains it — and, if it is to
> run the validator, a Python environment with the package installed.

---

Produce FluxIT's metadata for the station described above: a base file, a
change log and, if corrections are needed, an overrides file. Work as
follows.

**Read first.** `README.md` in this folder: the model and every section of
the files. Then the four reference files beside it: `metadata_reference.ini`
declares every key with a comment on each; `changes_reference_long.csv` and
`changes_reference_wide.csv` are one history in the two log formats;
`overrides_reference.csv` is the correction layer. The instrument registry —
which `model` names exist and what each requires you to declare — is in
`docs/CONFIG.md` under "Supported instrument models" and in
`docs/INSTRUMENT_REGISTRY.md`; the gases a variable name may carry are the
`[species.*]` sections of `src/fluxit/species.ini`.

**Deliver.**

1. A generator script that reads my records and writes the files, so they
   can be regenerated when my records change. Do not hand-write the files.
2. The files it produced: `metadata.ini`, `changes.csv` (the long format
   unless I said otherwise) and `overrides.csv` only if one was needed.
3. The validator's report on them, verbatim:
   `python -m fluxit.validate_metadata --base metadata.ini --changes changes.csv --changes-format long [--overrides overrides.csv --overrides-format long]`.
   Done means zero errors, and every `transition` and
   `transition-structural` line in the report matched against my history.
   The validator needs the FluxIT package (`uv sync` in the repository, or
   `pip install`); if you cannot run it, say so and do not call the files
   valid.

**Rules of evidence.** Everything in the files comes from my records or
from my answers. Nothing is invented.

- The base is the station's **earliest** state in my records, not its
  current one. Every later event is a dated row, UTC, ISO 8601
  (`2024-03-15T10:00:00Z`), in time order. A row cannot remove a key and
  cannot describe the past; read `README.md` §1 and §3 before writing one.
- A figure you do not have is a key you leave out. Never zero, never a
  round number, never a neighbour's value: the validator names what is
  missing and I supply it. This holds for instrument specifications
  (`path_length`, `path_width`, `hpath_length`, `response_time`),
  separations, tube geometry, delays and heights.
- `model` is a registry name. If my records name an instrument the registry
  does not list, use `custom` or a `generic_*` model and declare its
  specifications from my records only; ask when they are not there.
- Units are declared, not guessed. If my records do not say what unit a
  channel is in, ask.
- A diagnostic channel needs a `diag_rule`. If the registry entry supplies
  none and my records do not say what the status word means, ask.
- One handle per instrument **role**. A replacement keeps the handle and is
  a dated change of `id`, `model` and, for an analyser with a curve, the
  `calibration.*` keys.
- Dates are the UTC instant the new state first applied to the data. If my
  records give a day without a time, or a local time, ask which.

**Ask before writing** whatever my description did not settle, as one list
of questions, then wait: whether file-name times are local standard time or
UTC, and mark the start or the end of a file; the file-name template; the
UTC offset (standard time, no daylight time); the sampling frequency and
the file duration; which physical instrument plays which role; each
raw-file layout the record has seen, and from when.

**Report** in this order: the questions you could not resolve; the
generator; the files; the validator's output; every assumption you made.
That last list should be empty, or every entry in it should be one of my
answers.
