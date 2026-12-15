# Named and positioned biomet measurements

`biomet_catalogue.biomet_variables()` is the shared authoring/ingestion
catalogue: 46 named physical measurements, calibration fields and established
aliases. It adds the missing physical codes from ICOS raw meteorological data
format **20240119, Table 1**, including WTD, WCP, radiometer body temperatures,
below-canopy PPFD_OUT, throughfall, stemflow, CBH/RBH and G_SF/G_ISCAL.

Authority: Sabbatini, Op de Beeck & Papale, *ICOS Ecosystem Instructions for
Raw Data Format for Meteorological Measurements*, [DOI 10.18160/tpp4-4smp](https://doi.org/10.18160/tpp4-4smp).
The ICOS BADM INFO dictionary and FAQs describe metadata fields such as
BM_VARIABLE_H_V_R, not a replacement list of measured time-series codes.
Position indices are identities; physical depths/heights belong to metadata.

A UI searches code and physical meaning, drafts units from declared headers
or explicit naming/range evidence, and asks the user to confirm. Different
depth labels draft distinct vertical indices, leaving the original source
column names in the saved mapping. Explicit ignored columns survive reload.

All biomet source readers retain measured indexed/positioned columns at native
cadence, with per-channel units; statistic/count companions remain excluded.
Base unit/type resolution strips all H/V/R indices while retaining exact
declaration precedence. New distance quantities use metres, wetness fractions
use dimensionless SI, calibration sensitivity uses V*m^2/W, and calibration
flags use dimensionless units. The unit parser accepts explicit `1`.

No sensor is averaged or promoted into a bare primary. Existing Campbell/GHG
first-position naming conventions remain in place; additional sensors survive
beside them. Runtime biomet keeps distinct summaries; core flux equations keep
their existing named-primary lookups. A revised biomet ingestion signature
causes the next requested onboard to reread a source previously ingested by the
dropping reader. It does not wipe a store or change raw reduction recipes.

This catalogue is measured-variable support, not a BADM submission editor or
an implementation of instrument-unit calibration/QC rules. Names outside the
named catalogue are not silently assigned a physical meaning.
