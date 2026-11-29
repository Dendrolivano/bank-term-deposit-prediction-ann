# CSE 475 Final Project — Implementation Plan (for the coding agent)

> **Agent: read this whole file before doing anything.** It is the single source of truth for
> this project: what to build, in what order, which rules are non-negotiable, and what "done"
> looks like for each step. If anything here conflicts with the course handout
> (`CSE475_Final_Project_Handout.pdf/.docx`, if present in this folder), the handout wins — flag
> the conflict to the student.

---

## 0. How we work together (read first)

The course requires that **all submitted modeling code is written, understood, and fully
commented by the student**, and that the student can explain every computational decision.
So the agent works as a pair-programmer, not a ghost-writer:

1. **One notebook section at a time.** Never fill multiple sections in one go.
2. **Before writing code**, state in 2–4 sentences what the section will do and why.
3. **After writing code**, explain each significant line/block in plain language and point out
   which handout "Explain" question it answers.
4. **Wait for the student to run the cell and confirm** before moving to the next section.
5. **Never invent results.** All numbers in markdown explanations must come from the student's
   actual cell outputs. Leave `[fill in from output]` placeholders until the outputs exist.
6. **Draft markdown explanations as suggestions**; the student edits them into their own words.
7. If the student asks "why", answer the concept — don't just change the code.

---

## 1. Project at a glance

| Item | Value |
|---|---|
| Course | CSE 475 — Final Project "From Data to Generalization" |
| Student | Vladimir Pak |
| Task type | **Binary classification** |
| Dataset | Bank Marketing — https://www.kaggle.com/datasets/janiobachmann/bank-marketing-dataset |
| Original source | Moro, Cortez & Rita (2014), UCI Bank Marketing |
| Data file | `data/bank.csv` — expected shape **(11162, 17)**, no NaN values |
| Target | `deposit` ("yes"/"no") → encode **yes = 1 (positive class)**, no = 0 |
| Prediction question | Using only information known **before** the phone call, will the client subscribe to a term deposit? |
| Framework | scikit-learn (`LogisticRegression`, `MLPClassifier`) |
| Grading split | Milestone 1 = 30% · Milestone 2 = 70% |
| Required prose | 500–750 words of explanation across the whole notebook |

### Columns

| Group | Columns | Type |
|---|---|---|
| Client | `age`, `balance` | numeric |
| Client | `job`, `marital`, `education`, `default`, `housing`, `loan` | categorical |
| Last contact | `day` | numeric |
| Last contact | `contact`, `month` | categorical |
| Last contact | **`duration`** | numeric — **DROP (leakage)** |
| History | `campaign`, `pdays`, `previous` | numeric |
| History | `poutcome` | categorical |
| Target | `deposit` | yes/no |

---

## 2. Environment & files

```
<project root>/
├── CSE475_Final_Project_Vladimir_Pak.ipynb   ← THE deliverable (work only here)
├── CSE475_Final_Project_Starter.ipynb         ← original starter, do NOT edit
├── ann_helpers.py                             ← course-provided, do NOT edit
├── requirements.txt                           ← course-provided
├── PROJECT_PLAN.md                            ← this file
├── README.md
├── .gitignore                                 ← excludes .venv/, data/, tokens, checkpoints
└── data/bank.csv                              ← not committed to git
```

- Python **any version**, virtual env in `.venv/`, packages from `requirements.txt`
  (numpy ≥1.24, pandas ≥2.0, matplotlib ≥3.7, scikit-learn ≥1.3, jupyterlab ≥4.0).
- Notebook kernel must be the `.venv` interpreter.
- Do not add new dependencies without asking.

### Provided helpers (`ann_helpers.py`) — visualization only

```python
plot_learning_curves(loss_histories)                     # dict: label -> list of loss values (e.g. model.loss_curve_)
plot_model_comparison(results, metric_name="...")        # dict: label -> float score
plot_confusion_matrix(y_true, y_pred, labels=None)       # use labels=[0, 1]
plot_regression_predictions(y_true, y_pred)              # NOT used (classification project)
```
They never split data, train models, or select models — our code does that.

---

## 3. Non-negotiable rules (guardrails)

1. **Drop `duration`** from features. It is only known after the call ends (UCI documentation
   says it should be discarded for realistic prediction). Explain this in the notebook.
2. **Fixed seed:** `SEED = 314`, used for every split and every model (`random_state=SEED`).
3. **Stratified 60/20/20 split** (train / validation / test), created once and reused everywhere.
4. **Fit preprocessing on training rows only**; only `.transform()` validation (and later test).
5. **Test set is untouched until Section 10.** No `.predict` / `.score` / plots on `X_test`
   before then. Model selection uses validation data only.
6. **No tuning after seeing test results.** If the test score is disappointing, discuss it.
7. **Controlled comparisons:** same data partitions, preprocessing, seed, optimizer,
   learning rate, and `max_iter` across compared models — change only the variable under study.
8. **Positive class is stated** wherever precision / recall / F1 appear (`pos_label=1` = "yes").
9. **Do not silence ConvergenceWarnings** by raising `max_iter` for only one model; if they
   appear, keep the budget equal and mention it in the text.
10. **Do not edit** `ann_helpers.py` or the original starter notebook.
11. **Never commit** `data/`, `.venv/`, `kaggle.json`, `access_token`, or `.env`.

---

## 4. Code conventions

### Comment style (graded)
Comments explain **purpose**: what the operation receives, what it produces, and how it
contributes to learning or evaluation. Not every line — every *consequential* line.

```python
# Train the network using the training observations.
# The optimizer adjusts connection weights and biases
# to reduce the model's training objective (log-loss).
small_ann.fit(X_train_p, y_train)
```
Bad: `# fit model`

### Shared names (keep consistent across sections)

| Name | Meaning |
|---|---|
| `SEED` | 314 |
| `df` | raw DataFrame |
| `X`, `y` | features (without `deposit`, `duration`) and 0/1 target |
| `X_train, X_val, X_test`, `y_train, y_val, y_test` | raw partitions |
| `numeric_cols`, `categorical_cols` | column lists (below) |
| `make_preprocessor()` | returns a fresh, unfitted `ColumnTransformer` |
| `preprocessor` | fitted on `X_train` |
| `X_train_p`, `X_val_p` | transformed arrays |
| `build_ann(hidden_layers, alpha=1e-4)` | returns an unfitted `MLPClassifier` with fixed settings |
| `count_params(model)` | total trainable parameters of a fitted MLP |
| `evaluate(model, X, y)` | dict of accuracy / precision / recall / F1 (pos_label=1) |
| `results` | list/DataFrame of all validation results recorded so far |

```python
numeric_cols = ["age", "balance", "day", "campaign", "pdays", "previous"]
categorical_cols = ["job", "marital", "education", "default", "housing",
                    "loan", "contact", "month", "poutcome"]
```

### Fixed training settings for every ANN
`activation="relu"`, `solver="adam"`, `learning_rate_init=0.001`, `max_iter=300`,
`random_state=SEED`, `early_stopping=False`, default `batch_size`.
Only `hidden_layer_sizes` (Section 6) or `alpha` (Section 8) changes.

---

## 5. Expected values (sanity checks)

| Check | Expected |
|---|---|
| `df.shape` | (11162, 17) |
| Target balance | ≈ 47% yes / 53% no |
| Split sizes | train ≈ 6,697 · val ≈ 2,232 · test ≈ 2,233 |
| Features after dropping target + duration | 15 |
| Transformed width | **50** = 6 numeric + 44 one-hot (job 12, marital 3, education 4, default 2, housing 2, loan 2, contact 3, month 12, poutcome 4) |
| Small ANN `(8,)` | coefs `(50,8)`,`(8,1)` · intercepts `(8,)`,`(1,)` · **417** params |
| Wider ANN `(32,)` | **1,665** params = (50+1)·32 + (32+1)·1 |
| Deeper ANN `(32,16)` | **2,177** params = 51·32 + 33·16 + 17·1 |
| Dev set (train+val) for final refit | ≈ 8,929 rows |

If a check fails, stop and investigate before continuing (most likely: wrong file version,
`duration` not dropped, or encoder fit on the wrong data).

---

## 6. MILESTONE 1 — Build a working ML system (30%)

Notebook sections follow the starter's numbering.

### Header cell (top of notebook, markdown)
- [ ] Title, student name, Kaggle URL, original-source citation.
- [ ] "How to reproduce": Python 3.12.8, `pip install -r requirements.txt`, place `bank.csv` in `data/`, Restart & Run All.
- [ ] Design-decisions table: seed, target/positive class, dropped `duration` (why), feature lists, "unknown" kept as a category, `pdays = -1` meaning, split, preprocessing, baseline, architectures, hyperparameter under study, test-set rule.

### Imports cell
- [ ] Keep starter imports; add `train_test_split`, `ColumnTransformer`, `StandardScaler`,
      `OneHotEncoder`, `LogisticRegression`, `MLPClassifier`, metric functions. Define `SEED = 314`.

### Section 1 — Kaggle dataset and prediction task
Code:
- [ ] Load `data/bank.csv`; print `df.shape`, `df.head()`, `df.info()`.
- [ ] Missing values: `df.isna().sum()` (expect 0) **and** count of `"unknown"` per categorical column.
- [ ] `df["deposit"].value_counts(normalize=True)`.
- [ ] Identify numeric vs categorical columns (dtypes).
Explain (markdown):
- [ ] What one observation represents (one client contacted in a phone campaign).
- [ ] What is predicted and why it is meaningful (targeting calls; cost of wasted calls vs missed customers).
- [ ] Why `duration` is excluded (leakage: known only after the call).
- [ ] Original feature count: 16 → 15 used.

### Section 2 — Feature preparation and data splits
Code:
- [ ] `X = df.drop(columns=["deposit", "duration"])`; `y = (df["deposit"] == "yes").astype(int)`.
- [ ] Split: `train_test_split(X, y, test_size=0.4, stratify=y, random_state=SEED)` → then split the 40% in half (stratified) into val/test.
- [ ] Print partition sizes and class proportions per partition.
- [ ] `make_preprocessor()` = `ColumnTransformer([("num", StandardScaler(), numeric_cols), ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols)])`.
- [ ] `preprocessor = make_preprocessor()`; `X_train_p = preprocessor.fit_transform(X_train)`; `X_val_p = preprocessor.transform(X_val)`.
- [ ] Print `X_train_p.shape` (expect `(…, 50)`); optionally list `preprocessor.get_feature_names_out()`.
Explain:
- [ ] How preprocessing changed the representation (15 columns → 50 numeric inputs; scaling + one-hot).
- [ ] How many inputs each observation gives the network (50).
- [ ] Why fit on training only; why test stays separate; why stratify.
- [ ] Handling of `"unknown"` and `pdays = -1`.

### Section 3 — Conventional baseline
Code:
- [ ] `baseline = LogisticRegression(max_iter=1000, random_state=SEED)`; fit on `X_train_p, y_train`.
- [ ] `evaluate()` helper returning accuracy, precision, recall, F1 (`pos_label=1`, `zero_division=0`).
- [ ] Report train and validation metrics; append to `results`.
Explain:
- [ ] Baseline performance; positive class = "yes".
- [ ] What the ANN must improve on to justify extra complexity.

### Section 4 — First ANN and parameter inspection
Code:
- [ ] `build_ann(hidden_layers, alpha=1e-4)` with the fixed settings from §4.
- [ ] `small_ann = build_ann((8,))` — comment: *architecture defined here*.
- [ ] `small_ann.fit(X_train_p, y_train)` — comment: *weights/biases updated here*.
- [ ] `small_ann.predict(...)` on train and val — comment: *learned parameters used here*.
- [ ] Print `[w.shape for w in small_ann.coefs_]`, `[b.shape for b in small_ann.intercepts_]`, `count_params(small_ann)` (expect 417).
- [ ] Show the hand calculation P = (n_in + 1)·n_out per layer: 408 + 9 = 417.
- [ ] Record `small_ann.loss_curve_` for later.
Explain:
- [ ] Where architecture is defined; which call updates weights; which call predicts.
- [ ] How weight-matrix shapes match 50 → 8 → 1.
- [ ] What happens to parameter count with more hidden neurons (e.g. 32 → 1,665).

### Section 5 — Initial comparison and interpretation
Code:
- [ ] Table (DataFrame): Model | Train acc | Val acc | Train F1 | Val F1 for Logistic Regression and Small ANN (8,).
- [ ] Optional: `plot_model_comparison({...}, metric_name="Validation F1 (positive = yes)")`.
Explain:
- [ ] Does the ANN improve validation performance? Size of train–val gap? Is the complexity useful so far?
- [ ] **End with one question for Milestone 2**, e.g. "Will a wider or deeper network improve validation F1, or only widen the train/validation gap?"

### Milestone 1 — Definition of done
- [ ] Restart Kernel → Run All succeeds; all outputs visible.
- [ ] All sanity checks in §5 match (or deviations explained).
- [ ] Every consequential line commented per §4 style.
- [ ] Each section has its markdown explanation.
- [ ] Test set never evaluated.
- [ ] Unused Milestone 1 `# TODO` placeholders removed (Milestone 2 sections kept).
- [ ] `git commit -m "Milestone 1 complete"` and push.

---

## 7. MILESTONE 2 — Investigate and evaluate (70%)

### Section 6 — Compare three architectures
Code:
- [ ] Markdown **prediction before running**: will width/depth improve validation performance?
- [ ] `architectures = {"Small ANN": (8,), "Wider ANN": (32,), "Deeper ANN": (32, 16)}`.
- [ ] Loop: `build_ann(layers)` → `.fit(X_train_p, y_train)` → store model, `loss_curve_`, weight shapes, `count_params`, train/val accuracy & F1.
- [ ] Table: Model | Hidden layers | Parameters | Train acc | Val acc | Train F1 | Val F1.
- [ ] Print weight-matrix shapes for each network.
Explain:
- [ ] What changed computationally when wider (more units in one transformation) vs deeper (an additional learned transformation).
- [ ] Parameter counts (417 / 1,665 / 2,177) and that parameter count is a **confounder** for depth.
- [ ] Did extra capacity improve validation? Did the prediction match?

### Section 7 — Visualize architecture evidence
- [ ] `plot_learning_curves({name: model.loss_curve_ ...})`.
- [ ] `plot_model_comparison(val_f1_dict, metric_name="Validation F1 (positive = yes)")`.
- [ ] One or two sentences interpreting each plot.

### Section 8 — One controlled hyperparameter experiment: L2 regularization `alpha`
- [ ] Markdown: question + prediction (e.g. "Stronger L2 will shrink the train–val gap; too strong will underfit").
- [ ] Fixed architecture: **Wider ANN (32,)** (change only if Section 6 suggests a better candidate; state why).
- [ ] Values: `alpha ∈ [1e-4, 1e-2, 1.0]`; everything else identical.
- [ ] Table: alpha | Train acc | Val acc | Train F1 | Val F1 | Train–Val F1 gap.
- [ ] `plot_learning_curves` for the three alphas.
- [ ] Explain what the evidence shows about learning; if little difference, explain that honestly.
- (Alternative only if the student chooses: `learning_rate_init ∈ [0.001, 0.01, 0.1]`.)

### Section 9 — Diagnose and select
- [ ] Diagnose **one** consequential pattern (most likely: larger networks raise training scores without raising validation → overfitting). Cite the specific numbers; state what remains uncertain (single seed; depth vs parameter-count confound; possible feature limits once `duration` is removed).
- [ ] Select final configuration (architecture + alpha) from **validation evidence only**, weighing performance, training behavior, and complexity. Prefer the smaller model if gains are negligible. Name alternatives considered.
- [ ] Record the choice in a variable, e.g. `FINAL_LAYERS`, `FINAL_ALPHA`.

### Section 10 — Final held-out evaluation (first and only use of the test set)
- [ ] `X_dev = pd.concat([X_train, X_val])`, `y_dev = pd.concat([y_train, y_val])` (~8,929 rows).
- [ ] `final_pre = make_preprocessor()`; `X_dev_p = final_pre.fit_transform(X_dev)`; `X_test_p = final_pre.transform(X_test)`.
- [ ] Refit final ANN: `build_ann(FINAL_LAYERS, alpha=FINAL_ALPHA).fit(X_dev_p, y_dev)`.
- [ ] Refit baseline the same way: `LogisticRegression(max_iter=1000, random_state=SEED).fit(X_dev_p, y_dev)`.
- [ ] Test metrics for **both**: accuracy, precision, recall, F1 (positive = yes).
- [ ] `plot_confusion_matrix(y_test, final_ann_test_pred, labels=[0, 1])` (optionally baseline too).
- [ ] Explain: How well did the ANN generalize? Did it beat the baseline? What does this establish (and not establish)?

### Section 11 — Prediction trace and conclusion
Code:
- [ ] Pick one test client: `client = X_test.iloc[[i]]`.
- [ ] Show original features → `final_pre.transform(client)` (shape `(1, 50)`, matches input layer) → `final_ann.predict_proba(...)[0, 1]` → `final_ann.predict(...)` → actual `y_test.iloc[i]`.
- [ ] Do not refit anything on this example.
Conclusion (markdown):
- [ ] Did architecture or alpha meaningfully affect performance?
- [ ] Did the ANN beat the baseline on test?
- [ ] Limitations:
  - This Kaggle file is ~47% "yes"; the full UCI data (45,211 rows) is ~11.7% "yes" → this version appears class-balanced, so real-world precision would be lower.
  - Data from a Portuguese bank, 2008–2010 (financial crisis) → distribution shift risk today.
  - Removing `duration` caps achievable accuracy (but is required for honest pre-call prediction).
  - Cost asymmetry: false positive = wasted call; false negative = missed customer.
- [ ] One monitoring idea (e.g. track monthly precision of the called list and the subscription rate; alert on drift in input distributions).
- [ ] Distinguish what experiments demonstrated vs what remains uncertain.

### Milestone 2 — Definition of done
- [ ] All three architectures compared with parameter counts and weight shapes.
- [ ] One controlled hyperparameter experiment with ≥2 values.
- [ ] One diagnosed finding with evidence and stated uncertainty.
- [ ] Final model chosen before test evaluation.
- [ ] Test metrics + confusion matrix for ANN and baseline on the same test rows.
- [ ] Prediction trace shown end-to-end.
- [ ] Conclusion with limitations + monitoring idea.
- [ ] Total explanatory prose ≈ 500–750 words.
- [ ] Restart & Run All clean; outputs visible; `git commit -m "Final submission"` and push.

---

## 8. Known pitfalls

| Pitfall | Fix |
|---|---|
| `ConvergenceWarning` from MLP | Expected at `max_iter=300`; keep equal across models; mention in text |
| Transformed width ≠ 50 | Check `duration` dropped; encoder fit on `X_train`; correct CSV |
| Sparse matrix output | Use `OneHotEncoder(sparse_output=False)` (sklearn ≥1.2) |
| Index mismatch after `pd.concat` | Fine for fitting; use `.iloc` for the trace example |
| F1 looks wrong | Ensure `pos_label=1` and `y` is 0/1 ints |
| Results change between runs | Missing `random_state=SEED` somewhere |
| Accidentally used test data early | Remove the cell; re-run from top; never report those numbers |

---

## 9. Git checkpoints

1. `M1: load + inspect data`
2. `M1: split + preprocessing`
3. `M1: baseline + first ANN + parameter inspection`
4. `Milestone 1 complete`
5. `M2: architecture comparison + plots`
6. `M2: alpha experiment`
7. `M2: diagnosis + selection`
8. `M2: final test evaluation + trace + conclusion`
9. `Final submission`

Commit the notebook **with outputs**. Never commit `data/` or credentials.
