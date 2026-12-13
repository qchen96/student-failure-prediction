---
title: "Early Identification of Students at Risk of Failing: A Comparison of Regularized Linear Models, Kernel SVMs, and Neural Networks"
subtitle: "CS677 Machine Learning — Final Project"
author: "Qian Chen"
date: "December 2026"
---

# 1. Introduction

Schools that can flag struggling students *early* can offer tutoring, counselling, or extra support while there is still time to change the outcome. Once first-term grades are available, spotting at-risk students is easy. The harder and more useful question is whether we can do it **at the start of the year**, before any grades exist.

**Prediction question.** *Using only a student's background (demographics, family situation, study habits, past class failures, and absences), can we predict whether they will fail their final Portuguese-language grade?* This is a binary classification problem with an imbalanced positive class ("fail").

We compare a majority-class baseline with four learned models from the course: L2- and L1-regularized logistic regression, an RBF-kernel SVM, and a one-hidden-layer neural network. We tune each model's hyperparameters by cross-validation on the training data only and evaluate it once on a held-out test set. We then use validation and learning curves to explain the results in terms of the bias–complexity tradeoff, regularization, and sample size.

# 2. Data

**Source.** *Student Performance* dataset, UCI Machine Learning Repository (Cortez & Silva, 2008). It was collected in 2005–2006 from school reports and questionnaires at two Portuguese secondary schools, Gabriel Pereira (GP) and Mousinho da Silveira (MS). We use the Portuguese-language course file, `student-por.csv`: **649 students × 33 columns**, with no missing values and no duplicate rows. (The repository also contains a smaller mathematics file of 395 students, which we did not use.)

**Features (30 inputs).** 13 binary attributes (e.g. sex, urban/rural address, extra school support, family support, paid classes, internet at home, wants higher education, in a romantic relationship); 4 nominal attributes (mother's job, father's job, reason for choosing the school, guardian); and 13 integer/ordinal attributes (age 15–22; mother's and father's education 0–4; travel time 1–4; weekly study time 1–4; number of past class failures 0–3; quality of family relations, free time, going out, weekday and weekend alcohol use, and health, each 1–5; and absences 0–32).

**Label.** The final grade G3 is on a 0–20 scale, and a grade below 10 is a fail in Portugal. We define `fail = 1` if G3 < 10. This gives **100 failing students (15.4%) and 549 passing (84.6%)**, so the classes are imbalanced (Fig. 1a).

**Removing period grades.** The dataset also contains first- and second-period grades G1 and G2, which correlate with G3 at *r* = 0.83 and 0.92. We **exclude them**: an early-warning model must work before any grades exist, and including them would make the problem nearly trivial (Section 4.5 quantifies this).

**Preprocessing.** Binary and nominal attributes are one-hot encoded; binary ones become a single 0/1 column. Numeric and ordinal attributes are standardized to zero mean and unit variance, so the RBF kernel distance and the L1/L2 penalties treat all features on the same scale. This yields **43 input features**. All preprocessing sits inside a scikit-learn `Pipeline`, so the encoder and scaler are refit on the training portion of every cross-validation fold. No statistics from validation or test data leak into training.

![Exploratory view of the data. (a) Distribution of the final grade, with the fail threshold. (b) Fail rate increases sharply with the number of past class failures. (c) Fail rate is much higher at school MS and among students who do not plan to pursue higher education.](figures/fig1_data.png){width=84%}

# 3. Methods

**Train/test split.** A stratified random split puts 80% of students (519, including 80 failing) in a training set and 20% (130, including 20 failing) in a **held-out test set**. The test set is not used for training, tuning, or any modelling decision. It is used once, to produce Table 3 and Appendix Table A1.

**Models.**

| Model | Description | Hyperparameters tuned (grid) |
|---|---|---|
| Majority baseline | Always predicts "pass" | — |
| Stratified random | Predicts "fail" with probability 0.154 | — |
| LogReg (L2) | Logistic regression, ridge penalty | C ∈ {10⁻⁶, …, 10²} (17 values, log scale) |
| LogReg (L1) | Logistic regression, lasso penalty (sparse) | C ∈ {10⁻²·⁵, …, 10¹} (15 values) |
| SVM (RBF) | Soft-margin kernel SVM | C ∈ {0.003,…,100} × γ ∈ {0.0001,…,1} (10 × 9) |
| MLP | 1 hidden ReLU layer, Adam, L2 weight decay α | hidden units ∈ {2,…,64} × α ∈ {10⁻⁴,…,100} (6 × 8) |

Table: Models compared. C is the inverse regularization strength; γ is the inverse RBF kernel width.

**Handling class imbalance.** Logistic regression and the SVM use `class_weight="balanced"`, which weights each failing student about 5.5× more heavily in the loss. Scikit-learn's MLP has no class weights, so it is trained on a copy of the training fold in which the failing class is randomly oversampled to balance the classes. This oversampling happens inside each fit, so it only ever touches training folds.

**Tuning.** We tune hyperparameters by grid search with **5-fold stratified cross-validation repeated 3 times** (15 fits per setting) on the 519 training students. With only about 64 failing students in each training fold, a single 5-fold split gave noticeably noisy estimates, and repeating it reduces that noise. The selection criterion is **F1 on the fail class**. F1 balances *recall* (the share of failing students we catch) against *precision* (the share of flagged students who really fail). It ignores the large number of easy true negatives that inflate accuracy.

**Metrics.** For training and test data we report accuracy, balanced accuracy (the mean of the per-class recalls), precision, recall, F1, and ROC-AUC. ROC-AUC is threshold-free: it measures how well a model *ranks* students by risk. The test set contains only 20 failing students, so we also compute 95% bootstrap confidence intervals (1,000 resamples of the test set) for test F1 and AUC.

**Curves.** *Validation curves* plot training and validation F1 against one hyperparameter. *Learning curves* plot them against training-set size, from 10% to 100% of the training folds. Both use only the training set.

# 4. Results

## 4.1 Model selection by cross-validation

| Model | Selected hyperparameters | CV F1 (mean ± sd) |
|---|---|---|
| LogReg (L2) | C = 3.2 × 10⁻⁴ | **0.511 ± 0.073** |
| LogReg (L1) | C = 0.01 (1 non-zero feature) | 0.511 ± 0.110 |
| SVM (RBF) | C = 0.1, γ = 0.01 | 0.499 ± 0.097 |
| MLP | 8 hidden units, α = 30 | 0.494 ± 0.063 |

Table: Best hyperparameters and cross-validated F1 on the training set (5 × 3 repeated stratified CV).

All four learned models reach nearly the same CV F1 (0.49–0.51). The differences are much smaller than the fold-to-fold standard deviations (0.06–0.11). Notably, every model selected one of its **most strongly regularized** settings.

## 4.2 Training vs. test performance

| Model | Train Acc | Train F1 | Test Acc | Test Bal. Acc | Test Prec. | Test Recall | Test F1 | Test AUC |
|---|---|---|---|---|---|---|---|---|
| Majority baseline | 0.846 | 0.000 | **0.846** | 0.500 | 0.000 | 0.00 | 0.000 | 0.500 |
| Stratified random | 0.736 | 0.189 | 0.715 | 0.443 | 0.053 | 0.05 | 0.051 | 0.443 |
| LogReg (L2) | 0.800 | 0.527 | 0.769 | **0.680** | 0.344 | 0.55 | **0.423** | 0.742 |
| LogReg (L1) | 0.846 | 0.512 | 0.831 | 0.634 | **0.438** | 0.35 | 0.389 | 0.631 |
| SVM (RBF) | 0.832 | 0.558 | 0.800 | 0.657 | 0.375 | 0.45 | 0.409 | **0.770** |
| MLP | 0.780 | 0.513 | 0.731 | 0.677 | 0.308 | **0.60** | 0.407 | 0.742 |

Table: Training and held-out test performance of the tuned models (test set: 130 students, 20 failing). Precision, recall, and F1 refer to the fail class.

The majority baseline has the **highest test accuracy (84.6%)** but catches no failing students at all (F1 = 0, balanced accuracy 0.5). Every learned model has *lower* accuracy than this baseline but much better balanced accuracy, recall, F1, and AUC. This is the expected tradeoff when the rare class is up-weighted, and it shows why accuracy is the wrong yardstick here.

L2 logistic regression has the best test F1 (0.42) and balanced accuracy (0.68): it catches 11 of the 20 failing students while flagging 21 of the 110 passing students (Fig. 2b). The SVM ranks students slightly better (AUC 0.77), and the MLP has the highest recall (0.60). The bootstrap intervals (Appendix Table A1) overlap almost completely, so **no learned model is significantly better than another**. All of them, however, are clearly better than both baselines. Train and test numbers are close for every model (for example, L2 train F1 is 0.53 and test F1 is 0.42), so the tuned models are not badly overfitted.

![(a) ROC curves of the tuned models on the held-out test set. (b) Confusion matrix of the tuned L2 logistic regression on the test set.](figures/fig2_roc_cm.png){width=66%}

## 4.3 Validation curves: the effect of model complexity and regularization

![Validation curves (mean ± 1 sd over 15 CV folds; dotted line = best validation score). (a) L2 logistic regression vs. C. (b) RBF SVM vs. γ at C = 10. (c) MLP vs. number of hidden units with almost no weight decay. (d) MLP with 64 hidden units vs. weight decay α.](figures/fig3_validation_curves.png){width=74%}

![L1 logistic regression. (a) Validation F1 and number of non-zero coefficients as C varies. (b) Coefficients of the sparse model at C = 0.1 (positive = higher risk of failing).](figures/fig4_l1.png){width=82%}

## 4.4 Learning curves: the effect of sample size

![Learning curves of the three tuned models (mean ± 1 sd over 15 CV folds).](figures/fig5_learning_curves.png){width=92%}

## 4.5 Supplementary experiment: adding early grades

| Inputs to L2 logistic regression | CV F1 | Test F1 | Test Recall | Test Precision | Test AUC |
|---|---|---|---|---|---|
| Background only (main study) | 0.511 | 0.423 | 0.55 | 0.344 | 0.742 |
| Background + G1 | 0.675 | 0.642 | 0.85 | 0.515 | 0.891 |
| Background + G1 + G2 | 0.722 | 0.706 | 0.90 | 0.581 | 0.936 |

Table: Effect of adding period grades (same split and tuning procedure).

# 5. Discussion

**Which model works best, and why?** The simplest learned model, **L2-regularized logistic regression, is as good as anything else**. It has the best test F1 and balanced accuracy and is statistically tied with the SVM and MLP. The more flexible models do not win, for two reasons:

* *The signal is roughly linear and concentrated in a few features.* Past failures, the school attended, and plans for higher education each shift the fail rate a lot (Fig. 1b–c). The tuned SVM uses a small γ (a wide kernel, which gives a nearly linear boundary), and the tuned MLP uses heavy weight decay, so both end up close to the linear solution.
* *The data are limited and noisy.* Only 80 failing students are available for training, and background information cannot fully determine a grade, because effort, teaching, and events during the year also matter. The Bayes error is therefore high, and extra model capacity mainly fits noise.

**Overfitting and underfitting: the bias–complexity tradeoff.** The validation curves (Fig. 3) show the textbook picture.

* *Logistic regression (Fig. 3a).* As C grows (weaker regularization), training F1 rises from 0.52 to 0.60 while validation F1 falls from 0.51 to 0.46. This is a widening generalization gap: overfitting. The validation optimum lies at very strong regularization (C ≈ 10⁻⁴). There the weights are shrunk almost to zero and the model essentially scores students by how far they lie in the direction separating the two class means. That is a low-variance estimator with few effective degrees of freedom. At the far left (C ≤ 3 × 10⁻⁶) both curves drop together: the weights are shrunk so much that the model underfits.
* *RBF SVM (Fig. 3b and Appendix Fig. A1).* γ controls kernel width and hence the complexity of the hypothesis class. At C = 10 the γ curve is an inverted U. At γ = 10⁻⁵ the kernel is so wide that the model predicts a single class and both curves are at 0 (underfitting); validation F1 peaks near γ = 10⁻⁴; raising γ further drives training F1 to 1.0 (every training point inside its own narrow bump: memorization) while validation F1 collapses to about 0. The heatmap shows both failure modes. The upper-right region (large C, large γ) has a perfect training fit and almost no validation performance, which is high variance. The bottom rows (C ≤ 0.03), and small C combined with small γ, collapse to a near-constant prediction on both training and validation data, which is high bias. The best region is a band of moderate C (0.1–30) and small-to-moderate γ; the selected C = 0.1, γ = 0.01 lies inside the searched grid. In margin terms, a small C means a *soft, wide margin*: the SVM accepts many margin violations instead of bending the boundary around individual students, and with noisy labels this generalizes better.
* *Neural network (Fig. 3c–d).* With almost no weight decay, an MLP with 16 or more hidden units reaches training F1 = 1.00 while validation F1 stays around 0.40–0.43. More hidden units add capacity but no generalization. Weight decay is the more effective control. Raising α from 10⁻⁴ to 30 lowers training F1 from 1.00 to 0.55 and raises validation F1 from 0.41 to 0.49, which nearly closes the gap. Beyond α ≈ 30, both curves fall (underfitting). Regularization trades a little bias for a large reduction in variance.

**Sparsity (L1).** The L1 path (Fig. 4a) shows that a model using *a single feature*, the number of past class failures, already achieves CV F1 = 0.51, matching every other model. Adding features one by one as C increases leaves validation F1 flat or slightly lower. At C = 0.1 the sparse model keeps 11 features (Fig. 4b). The largest risk factors are attending school MS (+1.14) and past failures (+0.66), followed by absences, free time, and weekend alcohol use. The strongest protective factor is wanting to pursue higher education (−0.84), followed by weekly study time and extracurricular activities. These features agree with the exploratory analysis. This suggests that, given the available inputs, most of the predictable signal is concentrated in a few variables. The one-feature model has a low test AUC (0.63) because it can only rank students into four groups (0–3 past failures).

**Sample complexity.** The learning curves (Fig. 5; end points in Appendix Table A2) explain why more model complexity does not help.

* For *logistic regression*, training and validation F1 have **converged** (0.52 vs. 0.51) by about 300 examples, and the validation curve is nearly flat. This is the high-bias, low-variance regime. The hypothesis class is small, so it needs few examples (consistent with VC/PAC sample-complexity bounds that grow with the capacity of the class), and more data of the same kind would not improve it much. Improvement would require *better features*, not more rows.
* For the *MLP*, the gap shrinks from 0.31 (n = 41) to 0.05 (n = 415) and validation F1 is still slowly rising. The richer class needs more data to pin down its parameters, as theory predicts for a model with more effective degrees of freedom.
* The *SVM* learning curve has an interesting shape. With fewer than about 150 examples it predicts almost nobody as failing (F1 ≈ 0.1–0.2), and it only becomes competitive above about 200 examples. The reason is that in the SVM objective ½‖w‖² + C Σ ξᵢ, the data term grows with the number of examples while the penalty does not. A fixed small C (0.1) therefore acts as *very* strong regularization on a small sample. The effective amount of regularization depends on n.

**How much is predictable from background alone?** The supplementary experiment (Table 4) puts the main result in context. Adding the first-period grade G1 raises test AUC from 0.74 to 0.89 and recall from 55% to 85%. Background data gives a useful but coarse *first screen*: AUC ≈ 0.75, and students flagged by the L2 model fail at a rate of 34%, 2.2× the base rate of 15%. Once a single real grade is available, prediction becomes far more accurate. In practice, a two-stage early-warning system would make sense: screen at enrolment with the background model, then re-screen after the first term.

**Limitations.** (1) The test set contains only 20 failing students, so test metrics have wide confidence intervals (F1 ±0.17), and differences between the learned models are not statistically meaningful. (2) All models classify at the default threshold. A deployed system should choose the threshold from the relative costs of a missed failing student and an unnecessary intervention. (3) The data cover two schools, one subject, and one year (Portugal, 2005–2006), so the results may not transfer elsewhere. (4) The features include sex, family background, and address, so a model used to allocate support should be audited for unequal error rates across groups. (5) Binarizing the 0–20 grade discards information. The 15 students with G3 = 0 probably dropped out, which is a different phenomenon from barely failing.

**Next steps.** Tune the decision threshold for a target recall such as 80%. Try tree ensembles, which can capture interactions such as school × past failures. Model G3 directly with regularized regression. Add the mathematics file as extra training data. Use nested CV for a less noisy model comparison.

# 6. Conclusion

We asked whether students at risk of failing Portuguese could be identified from background information alone. All four learned models (L2 and L1 logistic regression, RBF-SVM, and MLP) beat the majority baseline, which is 85% accurate but useless because it never flags anyone. The best models reached a test F1 of about 0.42, balanced accuracy of about 0.68, and ROC-AUC of 0.74–0.77, catching roughly half of the failing students. Strongly regularized **logistic regression performed as well as the more complex models**. The validation curves show the reason: flexible models (large γ, many hidden units, weak penalties) quickly overfit the roughly 80 failing training students. The learning curves show the linear model has already converged, so its performance is limited by the information in the features rather than by sample size or model capacity. In this setting regularization and simplicity were the right choices. Adding just one early grade lifts performance substantially, so better features matter more than better models here.

# References

1. P. Cortez and A. Silva. "Using Data Mining to Predict Secondary School Student Performance." In *Proc. 5th Future Business Technology Conference (FUBUTEC 2008)*, pp. 5–12, Porto, Portugal, 2008.
2. P. Cortez. *Student Performance* [Dataset]. UCI Machine Learning Repository, 2008. <https://archive.ics.uci.edu/dataset/320/student+performance>. DOI: 10.24432/C5TG7T.
3. F. Pedregosa et al. "Scikit-learn: Machine Learning in Python." *Journal of Machine Learning Research*, 12:2825–2830, 2011.
4. S. Shalev-Shwartz and S. Ben-David. *Understanding Machine Learning: From Theory to Algorithms.* Cambridge University Press, 2014.

**Use of AI tools.** Claude (Anthropic) was used to help write and debug the analysis code in the accompanying notebook and to draft parts of this report's text. All numbers, tables, and figures were produced by running the notebook. I checked the results and the reasoning, and I revised the text.

**Code and data.** The notebook `final_project.ipynb` reproduces every result. It runs from top to bottom and downloads the dataset automatically from the UCI link above if `data/student-por.csv` is not present.

# Appendix A. Supplementary tables and figures

| Model | Test F1 95% CI | Test AUC 95% CI |
|---|---|---|
| LogReg (L2) | [0.24, 0.57] | [0.62, 0.86] |
| LogReg (L1) | [0.17, 0.58] | [0.53, 0.74] |
| SVM (RBF) | [0.22, 0.60] | [0.66, 0.87] |
| MLP | [0.24, 0.56] | [0.62, 0.85] |

Table: (A1) Bootstrap 95% confidence intervals on the held-out test set (1,000 resamples).

| Model | Train F1 at n = 41 | Val. F1 at n = 41 | Train F1 at n = 415 | Val. F1 at n = 415 |
|---|---|---|---|---|
| LogReg (L2) | 0.67 | 0.44 | 0.52 | 0.51 |
| SVM (RBF) | 0.13 | 0.12 | 0.54 | 0.50 |
| MLP | 0.73 | 0.42 | 0.55 | 0.50 |

Table: (A2) Learning-curve end points (mean F1 over 15 CV folds).

![(A1) SVM grid search over (C, γ): mean training F1 (left) and validation F1 (right) over 15 CV folds. Upper right: overfitting; bottom rows (C ≤ 0.03) and small C with small γ: underfitting (near-constant predictions).](figures/fig3b_svm_heatmap.png){width=80%}
