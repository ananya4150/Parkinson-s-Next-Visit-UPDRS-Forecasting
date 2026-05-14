# Dataset Documentation

This document explains the structure, shape, and contents of the primary dataset tensors extracted for training time-series prediction models.

## `data_features.npy` (Input Tensors $X$)

**Shape:** `(37292, 10, 65)`
- **`37292` (Samples / Batch Size):** The total number of valid chronological sequence pairings extracted across all patients.
- **`10` (Sequence Length / Time Steps):** Our maximum look-back window. It contains up to 10 sequential, chronological visits for a patient. If a sequence is naturally shorter than 10 steps, the early time-steps are padded with `0`s (Zero-Padding) to maintain tensor dimensions.
- **`65` (Features / Variables):** The number of variables tracked at each exact time step. 

**Contents:**
The `65` features contain a combination of the following:
* **Demographics:** Baseline numeric traits (e.g., `SEX`, `ENROLL_AGE`).
* **UPDRS Sub-scores:** The exact integer values for every single component measured in the questionnaire:
	* **Part I:** 7 items + `NP1PTOT`
	* **Part II:** 13 items + `NP2PTOT`
	* **Part III:** 33 items + `NP3TOT`
	* **Part IV:** 6 items + `NP4TOT`
* **Handling of Missing Data:** For intra-patient data (e.g. they skipped a survey one month), the variable is **Forward-Filled** utilizing their last known recorded score. Any variables missing prior to their first assessment are inputted as `0`. 

---

## `data_labels.npy` (Target Tensors $Y$)

**Shape:** `(37292,)`
- **`37292` (Samples):** Matches the exact length of the features matrix 1:1.

**Contents:**
This contains a 1-dimensional array representing the **Future Disability Score** at exactly time $t+1$.
- **Metric (`TOTAL_UPDRS`):** This is an engineered target variable representing the absolute sum of all four primary categories (`NP1PTOT` + `NP2PTOT` + `NP3TOT` + `NP4TOT`).
- **Scale:** The raw integer output ranges from `0` to `260`. 
	* `0` indicates no relative disability.
	* `260` indicates absolute severe total disability.
- **Predictive Shift:** For any input sequence of visits `[visit_1, visit_2, visit_3]` in the features matrix, the corresponding label will specifically be their calculated target `TOTAL_UPDRS` taken exactly at `visit_4`.
