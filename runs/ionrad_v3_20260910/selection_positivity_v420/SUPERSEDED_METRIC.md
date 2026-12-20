# v4.2.0 superseded

The inverse-propensity correlation results in this directory are withdrawn.
The implementation ranked observations without incorporating their unequal
inverse-selection weights and only then calculated a weighted Pearson
correlation. That is not the weighted Spearman coefficient required here.

Equal-weight results elsewhere in the project are unaffected. The corrected
audit uses weighted empirical-CDF midranks and an independent simulation seed:

`runs/ionrad_v3_20260910/selection_positivity_v4201/selection_positivity_audit_v4201.json`

The original artifacts are retained solely for provenance.
