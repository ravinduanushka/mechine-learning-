# Archived notebooks (pipeline v1, progress evaluation)

These notebooks produced the results shown at the progress evaluation. They are
kept for the record only. They are **superseded** by the notebooks in
`notebooks/` because v1 had errors that change the cohort and the results:

* wear time was read from `PAXAISMD` (80 Hz samples in idle-sleep mode), not
  `PAXWWMD` (valid wake-wear minutes), and partial days 1 and 9 were allowed;
* participants with unmeasured label components were counted as "normal";
* the fasting-subsample and pregnancy exclusions were missing;
* features were computed on an averaged "typical day" instead of per valid day;
* only 3 of the 8 proposed classifiers were trained.

They read files that now live in `data/processed/legacy_v1/`, so they no longer
run as they are.
