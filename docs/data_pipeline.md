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

In simple words: 

Based on the `dataset_extractor.py` script, the flat database tables are transformed into a 3D "Time-Series Window" format. 

Because we are dealing with patients taking tests on multiple different dates, models like LSTMs need the data structured chronologically as a sequence of events. Here is a breakdown of how the tables become `data_features.npy` and `data_labels.npy`:

### 1. Flattening into a Unified Timeline
First, the script takes all the disparate tables (UPDRS Parts 1, 2, 3, 4) and joins them with the static patient demographics based on Patient ID (`PATNO`) and Date (`INFODT`). At this point, the data is a standard 2D table where every row represents **one patient on one specific date**. 
If a patient missed a part of the test on a certain date, the script "forward-fills" that missing info—meaning it assumes their score from their previous visit carried over.

### 2. Creating Time-Series "Windows" (The 3D Structure)
To predict a patient's future progression, the model needs to look at their history. The code loops chronological over each patient's visits to construct "windows" of time:
* **The Target (`Y`):** For any given visit (e.g., Visit 3), the target label is the patient's total score (`TOTAL_UPDRS`) at Visit 3.
* **The Features (`X`):** To predict that Visit 3 score, the features will be the sequence of **all prior visits** (Visit 1 and Visit 2). The script repeats this rolling window logic for every successive visit the patient had.

### 3. Padding and Truncating to 10 Time Steps
Neural networks require the input sequence lengths to be strictly uniform. The code enforces a `MAX_SEQ_LEN = 10`. This means all historical sequences are forced into exactly 10 "time steps":
* **Not enough history (< 10 visits):** If we are predicting Visit 3 using earlier visits (Visit 1 and Visit 2), the array is artificially padded with 8 blank rows of `0`s at the beginning.
* **Too much history (> 10 visits):** The sequence is truncated to only include the 10 most recent visits.

### Final Shapes of the Arrays
When you load the `.npy` files, here is what the data structure represents:

* **`data_features.npy` (X array): `(Samples, 10, Variables)`**
  This is a 3D Tensor containing all the historical features.
  * **Dim 1 (`Samples`)**: The total number of predictable events across all patients combined. (e.g., A patient with 5 total visits will generate 4 separate sequence samples: predicting V2 from V1, predicting V3 from V1-V2, etc.)
  * **Dim 2 (`10`)**: The number of time steps (history length), which is forced to be 10 via padding/truncation.
  * **Dim 3 (`Variables`)**: The total number of columns/attributes we track (age, sex, and all individual UPDRS scores from each of those previous visits).

* **`data_labels.npy` (Y array): `(Samples,)`**
   This is a 1D Array. For every 3D history sequence in `data_features.npy`, there is exactly one value here: the actual total progression score (`TOTAL_UPDRS`) at the *next* time step that the model is trying to predict.