# CLAUDE_ANALYSIS_AND_IMPROVEMENT_PLAN.md

**Manuscript:** _Clinically-Guided Hybrid Attention Fusion for Explainable Skin Lesion Diagnosis: A Multi-Center Benchmark on Swin Transformer V2_
**Repository audited:** `github.com/fahiiim/Thesis` (default branch, cloned 2026-11-23)
**Scope:** every file in `src/`, `scripts/`, the root `run_*.py`, the training notebook, `paper/main.tex`, `Response_to_Reviewers.md`, `JOURNAL_EXPERIMENT_TRACKER.md` and all CSVs in `outputs/tables/`.

> **How to read this document.** Every claim is labelled with its evidence:
> **[CODE]** = read in the repository (file:line given); **[RUN]** = I executed it against a real torchvision `swin_v2_b` graph (CPU, random or synthetic weights/data, because the checkpoint and datasets are not in the repository); **[HYP]** = a hypothesis you must confirm on your data with the script named. I could not run anything on your checkpoint, so no number in this document is a prediction of your results.

> **Path mapping.** The prompt names `src/models/swin_xai.py`, `src/features/clinical_saliency.py`, `src/pipeline/cg_haf_engine.py` and `src/utils/color_constancy.py`. These files do not exist. The actual implementations are `src/xai/gcw.py`, `src/xai/csm.py`, `src/xai/fusion.py`, and Shades-of-Gray lives inside `run_external_validation.py:69`. New code therefore follows the repository's real layout:

| Requested                              | Delivered (new file, legacy files untouched for A/B comparison)                                                                                                                                                                                          |
| -------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `src/models/swin_xai.py`               | `src/xai/token_cam.py` (Swin-TCAM + activation-only ablation + LayerNorm diagnostic)                                                                                                                                                                     |
| `src/features/clinical_saliency.py`    | `src/xai/csm_v2.py` (Stolz-aligned CSM-v2)                                                                                                                                                                                                               |
| `src/pipeline/cg_haf_engine.py`        | `src/xai/gated_fusion.py` (EG-HAF + leakage bound)                                                                                                                                                                                                       |
| `src/utils/calibration.py`             | `src/utils/calibration.py`                                                                                                                                                                                                                               |
| `src/pipeline/test_time_adaptation.py` | `src/pipeline/test_time_adaptation.py`                                                                                                                                                                                                                   |
| (new)                                  | `src/evaluation/rigor.py`, `src/utils/data_v2.py`, `scripts/audit_data_integrity.py`, `scripts/diagnose_gcw_layernorm.py`, `scripts/run_sanity_v2.py`, `scripts/calibrate_internal.py`, `scripts/run_external_tta.py`, `scripts/run_xai_benchmark_v2.py` |

---

# Section 1: Executive Summary & Critical Architectural Audit

## 1.1 Bottom line

The revision fixed the narrative-direction errors the reviewer flagged, and the trivial-baseline table is a real improvement. In its current state, though, the paper has **three problems that a second-round reviewer at JBHI/TMI/MedIA can verify from the public repository alone**. Each is sufficient for rejection, and all are fixable:

1. **The manuscript is a merge of two drafts.** `paper/main.tex` contains two abstracts back to back (lines ~66–68), two `\caption`s per float, and duplicated subsection headings (e.g. `\subsection{Adebayo Cascading Randomization Sanity Check}` and `\subsection{Expanded Adebayo Sanity Check…}`). It also has two conclusions. The _old_ abstract and conclusion still state the claims that `Response_to_Reviewers.md` says were retracted: "significantly outperforming Stage-4 Grad-CAM (p = 3.30×10⁻²¹)", that Grad-CAM "fail[s] basic parameter-randomization sanity checks", "CG-HAF decorrelates … to r = −0.0073", "91.43% external pointing", and "10,015 official segmentations". **[CODE]**
2. **The methods section describes a different algorithm from the code.** The most serious instance is Swin-GCW. The paper (Eqs. after line 262) and the reviewer response (Critique 2.2) define it as Grad-CAM, `ReLU(Σ_k α_k F_k)` with β = 0.3. `src/xai/gcw.py:133-149` never multiplies by activations: it computes coherence-weighted `|∂y/∂A|`, averages stages 0.5/0.5, then blurs. The reviewer's question about head randomisation was answered with an explanation of an algorithm that is not the one you ran (full list in 1.3). **[CODE]**
3. **Swin-GCW's insensitivity has a precise cause that the paper misattributes.** At Stage 4 the gradient reaching token _p_ is `(1/P)·J_LN(A_p)ᵀ ∇_z y`. The LayerNorm Jacobian scales it by `1/σ_p`, the token's own standard deviation, which is a _forward-only_ statistic. `|∂y/∂A|` is therefore essentially a map of `1/σ_p`, whatever the head or class. **[RUN]** On a real `swin_v2_b` graph, `scripts/diagnose_gcw_layernorm.py` gives Spearman(legacy GCW Stage-4, 1/σ_p) = **1.000**, head-randomised r = **0.998**, distractor-class r = **0.9999**. Those match your Table 3 values (0.993, 0.993) almost exactly. **[HYP]** On the trained checkpoint I expect > 0.8. Run the script: a single number then settles the mechanism.

Beyond these, there are four further issues that are likely to change your headline numbers. You need to check them before re-running anything else (Section 6, P0):

4. **The "best" checkpoint is actually the last epoch.** In the notebook, `self.best_model_state = self.model.state_dict().copy()` is a _shallow_ copy. `state_dict()` tensors share storage with the parameters, so later optimizer steps overwrite the "best" snapshot, and `load_state_dict(best)` restores the final weights. **[CODE]** (notebook `EnhancedTrainer.train`)
5. **Doubled class rebalancing plus hand-tuned boosts.** A `WeightedRandomSampler` with balanced weights _and_ `CrossEntropyLoss(weight=balanced)` are both active. MEL/BKL weights are further multiplied by `(0.984/acc)^1.5`, where `acc` comes from a previous run's _validation_ confusion matrix. With both mechanisms, the effective training prior is roughly ∝ 1/n². That fits Table 1 exactly: NV recall 0.69 while BKL/MEL precision are 0.47/0.53. It also explains most of the ECE of 19.66% (the confidences in `sample_xai_metrics.csv` sit at 0.999x). **[CODE] + [HYP]**
6. **Possible train/test overlap or preprocessing mismatch.** Training read `skin-cancer-mnist10000-ham-augmented-dataset/base_dir/{train_dir,val_dir}`. The test set is a 45% stratified sample of all HAM10000 (4,500/10,015, per-class ratio ≈ 0.45 everywhere). Unless `train_dir` excluded those 4,500 images and their lesions, train and test overlap. Separately, the tracker says evaluation "switched from pre-segmented black cutouts to unsegmented" images. If the _training_ folder holds cutouts, the test cohort is out of distribution, and that would explain why validation accuracy was ≈ 0.95 while test accuracy is 0.77. **[HYP]** `scripts/audit_data_integrity.py` answers both questions in minutes.
7. **The "MSKCC / ViDIR (New York)" cohort is mislabelled.** `run_external_validation.py:138` selects `ISIC_0000000–ISIC_0024305`, which is the pre-HAM ISIC archive. That archive mixes several contributors (MSK, but also e.g. SONIC and UDA collections). It is not one New York centre, and ViDIR is the Vienna group that _produced HAM10000_. The cohort must be renamed "ISIC archive (pre-2018, mixed sources)" and described as such. **[CODE]**

## 1.2 Strengths worth keeping

- The trivial-baseline panel (Random, Center-Gaussian, Sobel, Otsu, Grad-CAM+CSM). The Center-Gaussian result (97.14% pointing) is the most valuable finding in the paper. Section 5 shows how to build on it.
- Candid reporting of the external collapse (MEL recall 21.7%) and the colour-constancy trade-off.
- GPU-batched perturbation evaluation (`benchmark_multi_maps_batched`) is a sound engineering base.
- Public code. This is also why problems 1–3 _will_ be found.

## 1.3 Paper ↔ code discrepancy register **[CODE]**

| #   | Paper (`main.tex`)                                                                                                | Code                                                                                                                                           | Fix                                                      |
| --- | ----------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------- | ----------------------------------------------- | ---------------------------------------------- |
| 1   | GCW = Grad-CAM `ReLU(Σ α F)`, β=0.3                                                                               | `gcw.py`: coherence-weighted `                                                                                                                 | ∂y/∂A                                                    | `, no activations, 0.5/0.5, Gaussian blur 11/σ2 | Replace with Swin-TCAM and describe it exactly |
| 2   | Window M = 7                                                                                                      | torchvision `swin_v2_b`: window 8 (at 224 px the 7×7 Stage-4 grid is padded)                                                                   | State 8; consider 256 px input (pre-training resolution) |
| 3   | Polarity: edge vs centre luminance                                                                                | `csm.py:59-72`: centre _distance_ of FG vs BG and FG fraction > 0.55; plus a vignette branch                                                   | Describe it, or replace with CSM-v2 border-contact rule  |
| 4   | M_A point reflection                                                                                              | `csm.py:116-118`: mean of vertical and horizontal flips about the centroid                                                                     | Use principal axes (CSM-v2)                              |
| 5   | M_B = morphological band                                                                                          | `csm.py:142`: `                                                                                                                                | ∇I                                                       | × (0.2·mask + band)`                            | Describe the gradient weighting                |
| 6   | M_C: RGB variance, 7×7, × mask                                                                                    | `csm.py:150-170`: **HSV** variance, 15×15, × soft dilated ROI. Linear variance of OpenCV hue wraps at 0/180, i.e. exactly at red/vascular hues | Local colour-class entropy (CSM-v2)                      |
| 7   | M_D: Gaussian of distance to centroid                                                                             | `csm.py:176`: distance transform to the _boundary_                                                                                             | Replace D with differential structures                   |
| 8   | w = (0.25, 0.35, 0.25, 0.15)                                                                                      | `config.yaml`/`csm.py`: (1.0, 1.2, 0.9, 1.0)                                                                                                   | Use TDS-share weights (CSM-v2)                           |
| 9   | Deletion: "neutral gray"                                                                                          | `xai_benchmarks.py:145`: Gaussian blur σ=10                                                                                                    | Report both; see 2.6                                     |
| 10  | Training: 10 epochs, lr 1e-4, wd 1e-2 (_second_ paragraph) / lr 5e-5 cosine (_first_ paragraph); "AMP throughout" | Notebook: 15 epochs + early stopping, lr 1e-4, wd 1e-4, StepLR(10, 0.5), batch 8, **no AMP**                                                   | State exactly what produced the checkpoint               |
| 11  | Adebayo "down to Stage 0", He init                                                                                | `run_expanded_sanity_and_lambda.py:84`: never randomises `features.2/4/6` (PatchMerging) or `backbone.norm`; LayerNorm reset to 1/0            | `scripts/run_sanity_v2.py`                               |
| 12  | Bootstrap 1,000 resamples                                                                                         | `run_expanded_benchmarks.py:46`: 2,000, unseeded (CIs not reproducible)                                                                        | Seeded `bootstrap_ci`                                    |
| 13  | "Swin V2 has no convolutional layers" (Response 2.2)                                                              | `features[0][0]` is a 4×4 stride-4 `Conv2d` patch embedding                                                                                    | Rephrase: "no convolutional _stages_"                    |
| 14  | Resize                                                                                                            | Table 1: PIL bilinear (torchvision). Benchmarks: `cv2.resize` linear. Sanity: PIL `.resize` (bicubic default)                                  | One preprocessing function (`src/utils/data_v2.py`)      |

## 1.4 Experimental-design defects that reviewers will raise

| Defect                                                 | Evidence                                                                                                                                                                                            | Consequence                                                                                                                                                                                                                                        |
| ------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| λ tuned on a subset of the evaluation cohort           | `run_eval_pipeline.py` takes the first 10 per class; `run_expanded_benchmarks.py` the first 20 per class of the same CSV ordering                                                                   | Optimistic λ; select hyperparameters on a disjoint split                                                                                                                                                                                           |
| `head()` sampling, not random                          | all benchmark scripts                                                                                                                                                                               | Cohort depends on CSV order; use a seeded `stratified()`                                                                                                                                                                                           |
| "Statistical equivalence" from p = 0.1046              | Response 1.1 / abstract                                                                                                                                                                             | Non-significance ≠ equivalence. **[RUN]** Reconstructing the paired distribution from your own CI [−0.0143, +0.0291], TOST only passes at margin **≥ 0.03** deletion AUC. That is larger than the 0.0187 CG-HAF-vs-GCW effect you call significant |
| λ-sweep "Pareto frontier" is tautological              | `run_expanded_sanity_and_lambda.py:194-195`: CSM is identical in both arms, so r → 1 as λ → 1 by construction. For an additive mix, r is a closed-form function of the variance ratio (Section 2.4) | Present it as a predicted curve, not a discovery                                                                                                                                                                                                   |
| Pointing game on binary maps                           | `metrics.py:26` `np.argmax` returns the first raster-order maximum, i.e. the top-left pixel of a binary mask's boundary                                                                             | "Otsu alone" pointing (59%) measures boundary overlap, not pointing; use tie-aware pointing                                                                                                                                                        |
| Fixed Top-20% IoU                                      | IoU is capped by `min(0.2, a)/max(0.2, a)` for lesion area fraction _a_                                                                                                                             | Rewards a fixed blob size, which favours Center-Gaussian (45.8%); use area-matched IoU / AUPRC                                                                                                                                                     |
| Deletion on saturated softmax, 10 steps, blur baseline | `sample_xai_metrics.csv`: VASC deletion AUC ≈ 0.99999 for 8 of 10 images, because blurring does not remove redness                                                                                  | Faithfulness is uninformative for colour-defined classes; use log-odds, patch-level MoRF/LeRF, SRG, two baselines                                                                                                                                  |
| CSM contains a centre prior                            | `csm.py:59-72, 84-91`: polarity and component selection weighted by distance to the image centre                                                                                                    | CSM's localisation partly re-encodes the photographer bias you diagnose; ablate it                                                                                                                                                                 |
| Sample sizes                                           | Sanity N = 14, λ N = 70, XAI N = 140, while Tschandl masks exist for **all** test images                                                                                                            | Run on the full 4,500 (feasible: Section 4)                                                                                                                                                                                                        |
| Requested sanity controls not delivered                | Response 2.3 claims "all requested controls", but independent randomisation, multiple seeds and the activation-only ablation are absent                                                             | Delivered by `run_sanity_v2.py`                                                                                                                                                                                                                    |
| SoG choice made on the test set                        | `run_external_validation.py:172-176` picks Raw vs SoG by test macro-AUC                                                                                                                             | Fix the choice a priori                                                                                                                                                                                                                            |
| BCN "balanced" N = 420 by `head(60)`                   | multiple images per lesion possible                                                                                                                                                                 | One image per `lesion_id` (ISIC 2019 metadata)                                                                                                                                                                                                     |
| +14% MSKCC accuracy                                    | macro-F1 only 0.178 → 0.194                                                                                                                                                                         | Mostly a prior/NV-shift effect, not discrimination; report balanced accuracy                                                                                                                                                                       |
| Additional geometric shift                             | HAM 600×450 is squashed to 224² (4:3 distortion), BCN 1024² is not                                                                                                                                  | The pipeline itself adds a shift; use parity preprocessing                                                                                                                                                                                         |

## 1.5 Why "Major Revision" and what converts it

The reviewer's core objection was that the explanation is **not demonstrably the model's**: a model-independent prior is mixed in additively, the neural branch ignores the head, and localisation metrics are confounded by centring. The revision acknowledged each point but changed neither the method nor the protocol. To get an unequivocal accept you need to:

1. make the neural branch class- and parameter-sensitive (Swin-TCAM);
2. replace additive fusion with a fusion that **cannot create saliency the model does not have** and whose prior leakage is bounded (EG-HAF);
3. evaluate on the full cohort with centring-controlled and baseline-robust metrics, pre-registered equivalence margins and multiplicity control;
4. fix classifier calibration and the prior distortion before any external claim;
5. make text and code identical.

No change guarantees acceptance at a given journal. With items 1–5 completed, JBHI or MedIA are realistic targets. TMI will additionally expect either a reader study or a second backbone (Section 5.4).

---

# Section 2: Methodological Advancements (Equations & Theory)

## 2.1 Diagnosis: why `|∂y/∂A|` on Swin V2 is class-insensitive

torchvision's head is `z = (1/P) Σ_p LN(A_p)`, `y = h(z)`. For token `A_p ∈ ℝ^C` with mean μ_p, standard deviation σ_p and normalised `â_p = (A_p − μ_p)/σ_p`:

$$\frac{\partial y}{\partial A_p} = \frac{1}{P}\,\frac{1}{\sigma_p}\Big(I - \tfrac{1}{C}\mathbf{1}\mathbf{1}^\top - \tfrac{1}{C}\hat a_p \hat a_p^\top\Big)\,(\gamma \odot \nabla_z y).$$

The bracket is a projection that changes only slowly across tokens, so `‖∂y/∂A_p‖ ≈ κ(∇_z y)/σ_p`. The head (and the class) enters only through the global scalar κ, which min-max normalisation removes. GCW's channel "coherence" weights are computed from the same gradients, so they inherit this. Hence r(head-randomised) ≈ 0.99 and r(distractor) ≈ 0.99. This is not a property of "forward spatial activations dominating channel pooling", which is the Response's explanation. **[RUN]** Spearman(GCW-S4, 1/σ_p) = 1.000 on a real `swin_v2_b` graph.

## 2.2 Class-discriminative token attribution (Swin-TCAM)

**Stage 4, post-norm tokens.** Let `t_p = LN(A_p)` (the output of `backbone.norm`). Since `∂y/∂t_p = (1/P)∇_z y` for all _p_, Grad-CAM at this point is

$$\mathrm{CAM}_4(p) = \mathrm{ReLU}\big(\langle \alpha, t_p\rangle\big),\quad \alpha = \tfrac{1}{P}\nabla_z s_c,\qquad \sum_p \langle\alpha, t_p\rangle = \langle \nabla_z s_c, z\rangle,$$

so the map is an **exact additive decomposition of the first-order Taylor term** of the score at the pooled feature (completeness). This is the principled place for Grad-CAM on Swin, and it differs from your Stage-4 baseline, which hooks the _pre_-norm tokens.

**Stage 3, LayerCAM** (Jiang et al., IEEE TIP 2021) on `features[5]`: `CAM_3(p) = ReLU(Σ_k ReLU(g_{p,k}) A_{p,k})`. Element-wise positive gradients keep spatial detail where channel-averaged weights fail.

**Class-contrastive target.** Differentiate the log-odds

$$s_c = z_c - \log\sum_{k\neq c} e^{z_k},\qquad \nabla s_c = \nabla z_c - \sum_{k\ne c}\tilde p_k \nabla z_k,\ \ \tilde p_k = \tfrac{e^{z_k}}{\sum_{j\ne c}e^{z_j}}.$$

Evidence shared by all classes cancels, so target and distractor maps differ by construction. The map is `M_TCAM = (1−β)·norm(up(CAM_4)) + β·norm(up(CAM_3))`. **[RUN]** On a random-weight graph, class-sensitivity r = 0.36 (legacy 0.9999) and head-randomised r = 0.20 (legacy 0.998).

_Honest novelty statement for the paper:_ Swin-TCAM combines known components placed correctly. Present the LayerNorm analysis (2.1) and the completeness property as the contribution, not "a new CAM".

## 2.3 Algorithmic differential structures (Stolz-aligned CSM-v2)

The reviewer already noted that Stolz's dermoscopic D is **Differential structures**. CSM-v2 implements all four Stolz criteria and their scores:

| Criterion                     | Score | Algorithm (`src/xai/csm_v2.py`)                                                                                                                                                                                                                                                                                                                 | Spatial map                                           |
| ----------------------------- | ----- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------- | ------------------------------------------------- | ------------------------------- | ----------------------------------------------------------------------------------- | ---------------------------------------------- |
| **A** asymmetry               | 0–2   | Rotate the lesion to its principal axes (second moments). Per axis: shape asymmetry `                                                                                                                                                                                                                                                           | M ⊕ flip(M)                                           | /2                                                | M                               | ` > τ_A, or colour asymmetry (L1 between the halves' Stolz-colour histograms) > τ_c | Union of shape-XOR and colour-XOR, mapped back |
| **B** border                  | 0–8   | 8 octants around the centroid; per octant, median `                                                                                                                                                                                                                                                                                             | ∇L\*                                                  | /σ_skin` along the contour > τ_B ⇒ abrupt cut-off | Contour band × octant sharpness |
| **C** colour                  | 1–6   | Nearest CIELAB prototype among {white, red, light-brown, dark-brown, blue-grey, black}, ΔE < 22; present if ≥ 2% of the lesion                                                                                                                                                                                                                  | Local colour-class entropy (no circular-hue artefact) |
| **D** differential structures | 1–5   | **Dots/globules:** scale-normalised LoG maxima, σ ∈ {1, 1.5} / {2.5, 3.5}. **Pigment network:** Hessian dark ridges (λ₂ > 0, \|λ₁\| < λ₂/2) covering ≥ 6% with ≥ 4 enclosed holes (mesh). **Branched streaks:** ridge pixels in the outer 30% with \|cos(θ_ridge − θ_radial)\| > 0.8. **Structureless:** pigmented and local std < τ over ≥ 10% | Sum of present-structure maps                         |

**TDS-share weighting** replaces the hand-tuned weights:

$$\mathrm{TDS} = 1.3A + 0.1B + 0.5C + 0.5D,\qquad \mathbf M_{\mathrm{CSM}} = \sum_{k\in\{A,B,C,D\}} \frac{w_k s_k}{\mathrm{TDS}}\ \widehat{\mathbf M}_k .$$

Each component's map is weighted by its share of _this lesion's_ Stolz score. The weights are Stolz's and need no further justification.

**Segmentation without deep networks.** The pipeline is: FOV mask (dark border-connected regions) → DullRazor hair removal → flat-field correction by normalised convolution → choose the channel among {darkness, a*, blue-darkness, PCA-1} that maximises Otsu separability η = σ²_B/σ²_T (a* rescues erythematous AKIEC) → polarity and component choice by **border contact** (no centre prior) → GrabCut seeded by Otsu → reliability `q = IoU(Otsu, GrabCut)`. **[RUN]** On synthetic lesions with vignettes, hair and off-centre placement, CSM-v2 gives IoU 0.96–0.99. Legacy CSM gives **0.09** whenever a dark vignette is present: its `border_strip < 15` branch returns the whole field of view as the lesion. That is a concrete mechanism for your "severe vignetting" failures.

**Validation obligations** (otherwise the clinical claims are unsupported). All τ are uncalibrated. **[RUN]** On synthetic noise, B and D saturate (B = 8, D = 5). Before reporting any score:

1. **ISIC 2018 Task 2** provides expert pixel masks for pigment network, negative network, streaks, milia-like cysts and globules on 2,594 images. Fit τ on half and report per-structure Dice/AUPRC on the other half. Those images are disjoint from HAM10000 training.
2. **derm7pt** (Kawahara et al., IEEE JBHI 2019) provides case-level 7-point criteria (streaks, dots/globules, pigment network, blue-whitish veil, regression). Report detector AUC per criterion.
3. **Clinical signal check:** AUC of algorithmic TDS alone for MEL vs NV on HAM. If it is near 0.5, the prior is not "clinically grounded" in any measurable sense.
4. Keep the scope caveat: ABCD applies to melanocytic lesions. EG-HAF down-weights the prior for non-melanocytic predictions (2.4).

## 2.4 Evidence-Gated Hybrid Attention Fusion (EG-HAF) and its guarantees

**Definition.**
$$\mathbf M = (\mathbf N + \varepsilon)\odot \mathbf g,\qquad \mathbf g = 1-\kappa+\kappa\,\mathbf P,\qquad \kappa = \kappa_{\max}\cdot q\cdot c_{\hat y},$$
where N is the neural map, P the prior, q the CSM-v2 reliability, `c_ŷ` the applicability of ABCD to the explained class (1 for MEL/NV, 0.5 BKL, 0.25 AKIEC/BCC/DF, 0 VASC; report these as engineering choices), and ε = 0.01.

**Proposition 1 (no evidence, no explanation).** `(1−κ)(N+ε) ≤ M ≤ N+ε` pointwise. The prior can attenuate model evidence by at most a factor (1−κ) and can never create saliency where the model has none. _Proof:_ g ∈ [1−κ, 1]. ∎
The additive rule `(1−λ)N + λP` violates this: where N = 0, M = λP.

**Proposition 2 (bounded prior leakage; deterministic).** Let `a = log(N+ε)`, `b = log(N'+ε)` for any second neural map N′ (randomised model _or_ another target class), `s = log g`, and σ_a, σ_b, σ_s their pixel standard deviations. Then

$$\big|\,r(\log \mathbf M,\log \mathbf M') - r(a,b)\,\big| \le \underbrace{\frac{\sigma_s(\sigma_a+\sigma_b+\sigma_s)}{(\sigma_a-\sigma_s)(\sigma_b-\sigma_s)}}_{\text{leak}} + \underbrace{\max\!\Big(\tfrac{\sigma_a\sigma_b}{(\sigma_a-\sigma_s)(\sigma_b-\sigma_s)}-1,\ 1-\tfrac{\sigma_a\sigma_b}{(\sigma_a+\sigma_s)(\sigma_b+\sigma_s)}\Big)}_{\text{scale}},$$

which equals `4ρ/(1−ρ)²` with ρ = σ_s/σ_a when σ_a = σ_b. Popoviciu gives σ_s ≤ ½ log(1/(1−κ)), so κ bounds ρ.
_Proof sketch:_ `Cov(a+s, b+s) = Cov(a,b) + Cov(a,s) + Cov(s,b) + σ_s²`. Bound the three prior terms by Cauchy–Schwarz (≤ σ_aσ_s + σ_bσ_s + σ_s²). Bound the denominators by `(σ_a−σ_s)(σ_b−σ_s) ≤ √(Var(a+s)Var(b+s)) ≤ (σ_a+σ_s)(σ_b+σ_s)`. No independence assumption is needed, so the bound holds for every image. ∎

**Consequence.** The fused map passes or fails the Adebayo test (and the class-sensitivity test, Proposition 3) _exactly as its neural component does_, up to a margin set by κ. This is the formal answer to Critique 2.1.

**Corollary (your Table 4 is predictable).** For additive fusion, the same algebra in the linear domain gives ρ_λ = λσ_P / ((1−λ)σ_N). This grows without bound as λ → 1, so the monotone climb from −0.34 to +1 follows from the variance ratio alone. Plot predicted against observed instead of calling it a discovered frontier (`convex_leakage_rho` in `gated_fusion.py`).

**[RUN] Monte-Carlo check** (300 smooth random fields, trained map correlated 0.5 with the prior, randomised map independent):

| κ   | mean \|r_fused − r_neural\| (log-Pearson) | max   | mean bound | violations | Spearman (full randomisation) EG-HAF | Spearman convex λ = 0.5 |
| --- | ----------------------------------------- | ----- | ---------- | ---------- | ------------------------------------ | ----------------------- |
| 0.2 | 0.064                                     | 0.123 | 0.451      | 0/300      | **+0.084**                           | +0.631                  |
| 0.5 | 0.214                                     | 0.404 | 2.30       | 0/300      | +0.258                               | +0.635                  |
| 0.8 | 0.437                                     | 0.782 | ∞          | 0/300      | +0.483                               | +0.637                  |

The bound is valid but loose (an earlier independence-based version _was_ violated 98 times out of 300 at κ = 0.2, so I replaced it). Use it as a guarantee for small κ, and choose κ empirically: the largest κ whose full-randomisation r stays within δ = 0.1 of the neural map's on a _calibration_ split, never on the evaluation cohort.

**Why not learned / cross-attention fusion.** Training a gate on expert lesion masks makes the localisation evaluation against the same masks circular. A gate trained to maximise deletion faithfulness collapses to the neural map (κ → 0). Cross-attention between N and P adds parameters with no supervision signal that is not circular. The per-image adaptivity that is defensible is already in κ = κ*max·q·c*ŷ: trust the prior less when its segmentation is unreliable or the class is not melanocytic. If reviewers ask for a "learned" variant, report the faithfulness-optimised κ map as an ablation and show that it converges towards κ ≈ 0.

## 2.5 Calibration and prior correction (theory)

With class-balanced sampling _and_ weighted CE, the network approximates `p_eff(y|x) ∝ p(x|y) π_eff(y)` with π_eff ≈ uniform·w ∝ 1/n. Bayes-consistent correction to the deployment prior π is `z′ = z − log π_eff + log π`, a per-class bias. Temperature scaling alone cannot do this. **[RUN]** In a simulation it lowers top-label ECE but leaves accuracy and class-wise ECE unchanged. Fit **BCTS** `z/T + b` (Alexandari et al., ICML 2020) on a lesion-disjoint calibration split, then choose the operating point explicitly:

- **Calibrated Bayes decision** (`bayes_decision` with a MEL miss-cost matrix), or
- **Sensitivity-constrained MEL threshold** fitted on the calibration split to a pre-registered MEL sensitivity (e.g. the current 0.83, or 0.85).

This separates _calibration_ (probabilities you can report) from _triage policy_ (sensitivity you can defend). ECE < 5% is plausible after BCTS but is not guaranteed; report the measured value with a CI.

## 2.6 Faithfulness and centring theory for the benchmark

- **Symmetric Relevance Gain** `SRG = AUC_LeRF − AUC_MoRF` (Blücher et al., 2024) on the target **log-odds** at 16×16-patch granularity. Out-of-distribution effects of the baseline hit both orders and cancel to first order. Report blur and mean-colour baselines; ROAD (Rong et al., ICML 2022) is a further option.
- **De-centred counterfactual.** For each test image take a real-pixel crop (70% of the short side) that keeps the whole lesion but maximises the offset of its centre. **[RUN]** Center-Gaussian pointing drops from 1.00 to 0.00 on a synthetic case. A faithful map must follow the lesion. This turns the photographer-bias observation into a _test_.
- **Equivalence** uses TOST with a margin fixed before the run (proposal: 0.1 nats of SRG; fix it before the run), and Holm correction over all method × metric × view tests.

---

# Section 3: Exact Code Implementation & Drop-in Refactorings

All files below are on disk in the cloned repository and were executed as described in **Testing status** (3.9). Nothing was overwritten, so legacy and v2 results can be compared in the same tables.

## 3.1 `src/xai/token_cam.py` — Swin-TCAM, activation-only ablation, LayerNorm diagnostic

```python
"""
Class-discriminative token attribution for torchvision Swin Transformer V2 (Swin-TCAM).

Replaces the legacy |dy/dA| "gradient coherence" map (src/xai/gcw.py), whose spatial
structure at Stage 4 is dominated by the LayerNorm Jacobian factor 1/sigma_p of each token
(a forward-only statistic). That is why the legacy map survives classifier-head
randomisation (r ~ 0.99) and is nearly identical for target and distractor classes.

Design:
  * Stage 4: Grad-CAM on the *post-LayerNorm* tokens (output of ``backbone.norm``). Because
    torchvision pools tokens with a plain average after this norm, the gradient is identical
    for every token, and sum_p cam_raw(p) = <grad_z y, z> exactly (first-order completeness
    w.r.t. the pooled feature z).
  * Stage 3: LayerCAM (Jiang et al., TIP 2021) on ``backbone.features[5]``:
    ReLU( sum_k ReLU(g_k(p)) * A_k(p) ).
  * Target: log-odds  s_c = z_c - logsumexp_{k != c} z_k  (default). Its gradient is
    dz_c - sum_{k!=c} p~_k dz_k, i.e. class-contrastive by construction.

Works on batches (B > 1) in eval mode; each sample's map depends only on its own score
because the network has no cross-sample interaction at inference (BatchNorm1d in eval).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

TargetMode = Literal["logit", "logodds", "logprob"]
StageFusion = Literal["mean", "geometric"]


def class_score(logits: torch.Tensor, target: torch.Tensor, mode: TargetMode) -> torch.Tensor:
    """Per-sample scalar score to differentiate. logits: (B, K); target: (B,) long."""
    logits32 = logits.float()
    selected = logits32.gather(1, target[:, None]).squeeze(1)
    if mode == "logit":
        return selected
    if mode == "logprob":
        return selected - torch.logsumexp(logits32, dim=1)
    if mode == "logodds":
        own = F.one_hot(target, num_classes=logits32.shape[1]).bool()
        others = logits32.masked_fill(own, float("-inf"))
        return selected - torch.logsumexp(others, dim=1)
    raise ValueError(f"Unknown target mode: {mode}")


class _Tap:
    """Captures a module's forward output and the gradient flowing into it (tensor hook)."""

    def __init__(self, module: nn.Module) -> None:
        self.act: Optional[torch.Tensor] = None
        self.grad: Optional[torch.Tensor] = None
        self._handle = module.register_forward_hook(self._forward)

    def _forward(self, _m: nn.Module, _i: tuple, out: torch.Tensor) -> None:
        self.act = out.detach()
        if out.requires_grad:
            out.register_hook(self._backward)

    def _backward(self, grad: torch.Tensor) -> None:
        self.grad = grad.detach()

    def remove(self) -> None:
        self._handle.remove()


def _minmax(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Per-sample min-max over the last two dims. x: (B, H, W)."""
    flat = x.flatten(1)
    lo = flat.min(dim=1).values[:, None, None]
    hi = flat.max(dim=1).values[:, None, None]
    return (x - lo) / (hi - lo + eps)


@dataclass
class TokenCAMResult:
    fused: torch.Tensor      # (B, H, W) in [0, 1]
    stage3: torch.Tensor     # (B, H, W) in [0, 1]
    stage4: torch.Tensor     # (B, H, W) in [0, 1]
    target: torch.Tensor     # (B,) long
    probs: torch.Tensor      # (B, K) float32


class SwinTokenCAM:
    """Class-discriminative hierarchical attribution for ``EnhancedSwinTransformer``.

    Expects ``model.backbone`` to be a torchvision ``SwinTransformer`` (``features``, ``norm``).
    """

    def __init__(
        self,
        model: nn.Module,
        stage3_index: int = 5,
        beta: float = 0.5,
        target_mode: TargetMode = "logodds",
        stage_fusion: StageFusion = "mean",
    ) -> None:
        if not 0.0 <= beta <= 1.0:
            raise ValueError("beta must be in [0, 1]")
        self.model = model
        self.stage3_module = model.backbone.features[stage3_index]
        self.norm_module = model.backbone.norm
        self.beta = beta
        self.target_mode = target_mode
        self.stage_fusion = stage_fusion

    def __call__(
        self,
        x: torch.Tensor,
        target: Optional[torch.Tensor] = None,
        target_mode: Optional[TargetMode] = None,
    ) -> TokenCAMResult:
        mode = target_mode or self.target_mode
        self.model.eval()
        tap3, tap4 = _Tap(self.stage3_module), _Tap(self.norm_module)
        try:
            with torch.enable_grad():
                inp = x.detach().requires_grad_(False)
                logits = self.model(inp)
                if target is None:
                    target = logits.argmax(dim=1)
                target = target.to(logits.device).long()
                score = class_score(logits, target, mode)
                self.model.zero_grad(set_to_none=True)
                score.sum().backward()
        finally:
            tap3.remove()
            tap4.remove()
        if tap3.grad is None or tap4.grad is None or tap3.act is None or tap4.act is None:
            raise RuntimeError("Hooks did not capture activations/gradients; check model layout.")

        h, w = x.shape[-2:]
        # torchvision Swin stages are channels-last: (B, H_s, W_s, C).
        a4, g4 = tap4.act.float(), tap4.grad.float()
        alpha4 = g4.mean(dim=(1, 2), keepdim=True)                      # (B, 1, 1, C)
        cam4 = F.relu((a4 * alpha4).sum(dim=-1))                         # (B, 7, 7)

        a3, g3 = tap3.act.float(), tap3.grad.float()
        cam3 = F.relu((F.relu(g3) * a3).sum(dim=-1))                     # (B, 14, 14)

        up4 = _minmax(F.interpolate(cam4[:, None], size=(h, w), mode="bilinear", align_corners=False)[:, 0])
        up3 = _minmax(F.interpolate(cam3[:, None], size=(h, w), mode="bilinear", align_corners=False)[:, 0])

        if self.stage_fusion == "mean":
            fused = (1.0 - self.beta) * up4 + self.beta * up3
        else:
            fused = (up4 + 1e-6) ** (1.0 - self.beta) * (up3 + 1e-6) ** self.beta
        probs = torch.softmax(logits.detach().float(), dim=1)
        return TokenCAMResult(_minmax(fused), up3, up4, target.detach(), probs)


def token_layernorm_inverse_scale(model: nn.Module, x: torch.Tensor, stage_index: int = 7) -> torch.Tensor:
    """Diagnostic: per-token 1/sigma_p of the tokens entering ``backbone.norm`` (B, H_s, W_s).

    Under the LayerNorm-Jacobian hypothesis, the legacy GCW Stage-4 map is a monotone function
    of this forward-only quantity; see scripts/diagnose_gcw_layernorm.py.
    """
    store: dict[str, torch.Tensor] = {}
    handle = model.backbone.features[stage_index].register_forward_hook(
        lambda _m, _i, o: store.__setitem__("a", o.detach().float())
    )
    try:
        with torch.no_grad():
            model.eval()
            model(x)
    finally:
        handle.remove()
    eps = float(model.backbone.norm.eps)
    var = store["a"].var(dim=-1, unbiased=False)
    return 1.0 / torch.sqrt(var + eps)


@torch.no_grad()
def activation_only_map(model: nn.Module, x: torch.Tensor, stage3_index: int = 5, beta: float = 0.5) -> torch.Tensor:
    """Reviewer-requested ablation: same pipeline as SwinTokenCAM with all gradients replaced by 1.

    High correlation between this map and an attribution map means the attribution is dominated by
    forward activations rather than by class-specific gradients.
    """
    store: dict[str, torch.Tensor] = {}
    h3 = model.backbone.features[stage3_index].register_forward_hook(lambda _m, _i, o: store.__setitem__("a3", o.float()))
    h4 = model.backbone.norm.register_forward_hook(lambda _m, _i, o: store.__setitem__("a4", o.float()))
    try:
        model.eval()
        model(x)
    finally:
        h3.remove()
        h4.remove()
    h, w = x.shape[-2:]
    cam4 = F.relu(store["a4"].mean(dim=-1))
    cam3 = F.relu(store["a3"].sum(dim=-1))
    up4 = _minmax(F.interpolate(cam4[:, None], size=(h, w), mode="bilinear", align_corners=False)[:, 0])
    up3 = _minmax(F.interpolate(cam3[:, None], size=(h, w), mode="bilinear", align_corners=False)[:, 0])
    return _minmax((1.0 - beta) * up4 + beta * up3)
```

## 3.2 `src/xai/csm_v2.py` — Stolz-aligned clinical prior with robust segmentation

```python
"""
Clinical Saliency Mask v2 (CSM-v2): Stolz-aligned dermoscopic ABCD prior without deep segmentation.

Changes w.r.t. src/xai/csm.py
  Segmentation
    * Field-of-view (FOV) mask: dark regions connected to the image border (dermatoscope vignette)
      are excluded from every statistic (Otsu, illuminant, colour, texture).
    * DullRazor-style hair removal (black-hat + inpainting).
    * Flat-field illumination correction by normalised convolution inside the FOV.
    * Channel selection by Otsu separability eta = sigma_B^2 / sigma_T^2 over {darkness, a*, blue-darkness,
      PCA-1}; a* captures erythematous AKIEC / VASC borders that grey-level Otsu misses.
    * Polarity and component choice use *border contact*, not distance to the image centre, so the
      prior no longer hard-codes the photographer centring bias.
    * GrabCut refinement seeded by the Otsu mask; quality q = IoU(Otsu, GrabCut) in [0, 1].
  ABCD (Stolz et al. 1994; TDS = 1.3 A + 0.1 B + 0.5 C + 0.5 D)
    * A: shape + colour asymmetry about the two *principal* axes (score 0-2).
    * B: abrupt pigment cut-off in 8 octants (score 0-8).
    * C: presence of the six Stolz colours via CIELAB prototypes (score 1-6); spatial map is the
      local colour-class entropy (no circular-hue variance artefact).
    * D: *Differential structures* (score 1-5): pigment network (Hessian dark ridges forming meshes),
      dots and globules (scale-normalised LoG), branched streaks (radially aligned peripheral ridges),
      structureless areas (low-texture pigmented regions).
    * Spatial prior = sum_k (c_k s_k / TDS) * M_k  -- each component's map weighted by its share of
      this lesion's TDS, so the weights are Stolz's, not hand-tuned.

All thresholds are image-size dependent (defaults are for 224 x 224 inputs of ~10x dermoscopy) and
MUST be calibrated on expert attribute annotations (ISIC 2018 Task 2 masks, derm7pt) before any
clinical claim; see CLAUDE_ANALYSIS_AND_IMPROVEMENT_PLAN.md, Section 2.3.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

EPS = 1e-8

# Approximate CIELAB prototypes (L* in [0,100], a*, b*) for the six Stolz colours.
# Initial values only: refit by k-means on expert colour annotations before reporting C scores.
STOLZ_COLOURS_LAB: dict[str, tuple[float, float, float]] = {
    "white": (88.0, 0.0, 5.0),
    "red": (50.0, 45.0, 20.0),
    "light_brown": (60.0, 14.0, 28.0),
    "dark_brown": (35.0, 14.0, 20.0),
    "blue_gray": (45.0, -3.0, -12.0),
    "black": (15.0, 2.0, 2.0),
}


@dataclass
class CSMConfig:
    dark_fov_threshold: int = 25
    hair_kernel: int = 9
    hair_threshold: int = 12
    flatfield_sigma_frac: float = 0.25
    grabcut_iters: int = 4
    min_lesion_frac: float = 0.01
    asym_shape_tau: float = 0.12
    asym_colour_tau: float = 0.25
    border_abrupt_tau: float = 2.5
    colour_max_delta_e: float = 22.0
    colour_min_frac: float = 0.02
    dot_sigmas: tuple[float, ...] = (1.0, 1.5)
    globule_sigmas: tuple[float, ...] = (2.5, 3.5)
    blob_tau: float = 6.0
    min_dots: int = 3
    min_globules: int = 2
    ridge_sigmas: tuple[float, ...] = (1.0, 1.5)
    ridge_tau: float = 3.0
    network_min_frac: float = 0.06
    network_min_holes: int = 4
    streak_min_frac: float = 0.03
    structureless_tau: float = 4.0
    structureless_min_frac: float = 0.10
    tds_weights: tuple[float, float, float, float] = (1.3, 0.1, 0.5, 0.5)


@dataclass
class CSMResult:
    saliency: np.ndarray
    components: dict[str, np.ndarray]
    lesion_mask: np.ndarray
    fov_mask: np.ndarray
    quality: float
    scores: dict[str, float] = field(default_factory=dict)
    channel: str = ""


def _norm01(x: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    x = x.astype(np.float32)
    vals = x[mask > 0] if mask is not None and np.any(mask) else x
    lo, hi = float(vals.min()), float(vals.max())
    out = (x - lo) / (hi - lo + EPS)
    out = np.clip(out, 0.0, 1.0)
    return out * (mask > 0) if mask is not None else out


def _largest_component(mask: np.ndarray, score_fn=None) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return mask.astype(np.uint8)
    scores = [score_fn(labels == i, stats[i]) if score_fn else stats[i, cv2.CC_STAT_AREA] for i in range(1, n)]
    return (labels == (1 + int(np.argmax(scores)))).astype(np.uint8)


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fills interior holes; pads first so flooding works even if the lesion touches a corner."""
    m = cv2.copyMakeBorder((mask > 0).astype(np.uint8) * 255, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood = m.copy()
    cv2.floodFill(flood, np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8), (0, 0), 255)
    filled = (m | cv2.bitwise_not(flood)) > 0
    return filled[1:-1, 1:-1].astype(np.uint8)


def _inner_ring(region: np.ndarray, width: int) -> np.ndarray:
    """Pixels of ``region`` within ``width`` px of its boundary, treating the image edge as boundary."""
    padded = cv2.copyMakeBorder(region.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    eroded = cv2.erode(padded, np.ones((2 * width + 1, 2 * width + 1), np.uint8))[1:-1, 1:-1]
    return (region > 0) & (eroded == 0)


def _otsu_in_mask(channel: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """Returns (threshold, separability eta) computed only over mask pixels."""
    vals = channel[mask > 0].astype(np.uint8).reshape(-1, 1)
    if vals.size < 50 or vals.min() == vals.max():
        return 127.0, 0.0
    t, _ = cv2.threshold(vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    v = vals.astype(np.float32).ravel()
    lo, hi = v[v <= t], v[v > t]
    if lo.size == 0 or hi.size == 0:
        return float(t), 0.0
    w0, w1 = lo.size / v.size, hi.size / v.size
    eta = w0 * w1 * (lo.mean() - hi.mean()) ** 2 / (v.var() + EPS)
    return float(t), float(eta)


def _hessian_eigs(img: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale-normalised Hessian eigenvalues (l1 <= l2) and the orientation of the l1-eigenvector."""
    g = cv2.GaussianBlur(img, (0, 0), sigma)
    dxx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3) * sigma ** 2
    dyy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3) * sigma ** 2
    dxy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=3) * sigma ** 2
    tmp = np.sqrt((dxx - dyy) ** 2 + 4 * dxy ** 2)
    l1 = 0.5 * (dxx + dyy - tmp)
    l2 = 0.5 * (dxx + dyy + tmp)
    # Direction along a dark line = eigenvector of the smaller-magnitude eigenvalue (l1 here).
    theta_line = 0.5 * np.arctan2(2 * dxy, dxx - dyy) + np.pi / 2
    return l1, l2, theta_line


class ClinicalSaliencyMaskV2:
    """Stolz-aligned clinical prior. Call ``generate(rgb_uint8)``."""

    def __init__(self, config: CSMConfig | None = None) -> None:
        self.cfg = config or CSMConfig()

    # ------------------------------------------------------------------ preprocessing
    def fov_mask(self, rgb: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        dark = (gray < self.cfg.dark_fov_threshold).astype(np.uint8)
        n, labels = cv2.connectedComponents(dark, connectivity=8)
        border_labels = set(np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])))
        outside = np.isin(labels, [lbl for lbl in border_labels if lbl != 0])
        fov = (~outside).astype(np.uint8)
        fov = cv2.erode(fov, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        return fov if fov.mean() > 0.2 else np.ones_like(gray, np.uint8)

    def remove_hair(self, rgb: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (self.cfg.hair_kernel, self.cfg.hair_kernel))
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k)
        hair = (blackhat > self.cfg.hair_threshold).astype(np.uint8)
        frac = hair.mean()
        if frac < 0.002 or frac > 0.25:
            return rgb
        hair = cv2.dilate(hair, np.ones((3, 3), np.uint8))
        return cv2.inpaint(rgb, hair, 3, cv2.INPAINT_TELEA)

    def flatfield_lab(self, rgb: np.ndarray, fov: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        lum = lab[..., 0]
        sigma = self.cfg.flatfield_sigma_frac * min(rgb.shape[:2])
        f = fov.astype(np.float32)
        bg = cv2.GaussianBlur(lum * f, (0, 0), sigma) / (cv2.GaussianBlur(f, (0, 0), sigma) + EPS)
        lab[..., 0] = np.clip(lum / (bg + EPS) * float(lum[fov > 0].mean()), 0, 255)
        return lab

    # ------------------------------------------------------------------ segmentation
    def segment(self, rgb: np.ndarray, lab: np.ndarray, fov: np.ndarray) -> tuple[np.ndarray, float, str]:
        h, w = fov.shape
        candidates: dict[str, np.ndarray] = {
            "darkness": 255.0 - lab[..., 0],
            "redness_a": lab[..., 1],
            "blue_darkness": 255.0 - rgb[..., 2].astype(np.float32),
        }
        pix = lab[fov > 0].reshape(-1, 3)
        if pix.shape[0] > 10:
            mu = pix.mean(0)
            _, _, vt = np.linalg.svd(pix - mu, full_matrices=False)
            pc1 = (lab.reshape(-1, 3) - mu) @ vt[0]
            pc1 = pc1.reshape(h, w)
            # Orient PC1 so that higher = darker.
            if np.corrcoef(pc1[fov > 0], candidates["darkness"][fov > 0])[0, 1] < 0:
                pc1 = -pc1
            candidates["pca1"] = pc1
        ring = _inner_ring(fov, 4)

        best: tuple[float, np.ndarray, str] = (-1.0, np.zeros_like(fov), "")
        for name, ch in candidates.items():
            ch8 = (_norm01(ch, fov) * 255).astype(np.uint8)
            t, eta = _otsu_in_mask(ch8, fov)
            hi = ((ch8 > t) & (fov > 0)).astype(np.uint8)
            lo = ((ch8 <= t) & (fov > 0)).astype(np.uint8)
            # Lesion = side with less contact with the FOV boundary (skin surrounds the lesion).
            contact_hi = hi[ring].mean() if ring.any() else 0.0
            contact_lo = lo[ring].mean() if ring.any() else 1.0
            cand = hi if contact_hi <= contact_lo else lo
            if eta > best[0]:
                best = (eta, cand, name)
        eta, otsu, channel = best

        k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        otsu = cv2.morphologyEx(cv2.morphologyEx(otsu, cv2.MORPH_OPEN, k7), cv2.MORPH_CLOSE, k7)

        def score(comp: np.ndarray, stats: np.ndarray) -> float:
            contact = comp[ring].mean() if ring.any() else 0.0
            return float(stats[cv2.CC_STAT_AREA]) * (1.0 - contact)

        otsu = _fill_holes(_largest_component(otsu, score))
        if otsu.sum() < self.cfg.min_lesion_frac * fov.sum():
            return otsu, 0.0, channel

        refined = self._grabcut(rgb, otsu, fov)
        inter = float((refined & otsu).sum())
        union = float((refined | otsu).sum()) + EPS
        quality = inter / union
        return refined, quality, channel

    def _grabcut(self, rgb: np.ndarray, init: np.ndarray, fov: np.ndarray) -> np.ndarray:
        gc = np.full(init.shape, cv2.GC_PR_BGD, np.uint8)
        far = cv2.dilate(init, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) == 0
        gc[far] = cv2.GC_BGD
        gc[fov == 0] = cv2.GC_BGD
        gc[init > 0] = cv2.GC_PR_FGD
        core = cv2.erode(init, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        gc[core > 0] = cv2.GC_FGD
        if not (gc == cv2.GC_BGD).any() or not ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).any():
            return init
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(rgb, gc, None, bgd, fgd, self.cfg.grabcut_iters, cv2.GC_INIT_WITH_MASK)
        except cv2.error:
            return init
        out = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8)
        out = _fill_holes(_largest_component(out))
        return out if out.sum() > 0 else init

    # ------------------------------------------------------------------ colour classes
    def colour_classes(self, lab: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        """Nearest-prototype colour label per lesion pixel (-1 = unassigned) and area fractions."""
        lab_std = np.stack([lab[..., 0] * 100.0 / 255.0, lab[..., 1] - 128.0, lab[..., 2] - 128.0], -1)
        protos = np.array(list(STOLZ_COLOURS_LAB.values()), np.float32)
        d = np.linalg.norm(lab_std[..., None, :] - protos[None, None], axis=-1)
        cls = d.argmin(-1)
        cls[(d.min(-1) > self.cfg.colour_max_delta_e) | (mask == 0)] = -1
        area = max(int(mask.sum()), 1)
        fracs = {name: float((cls == i).sum()) / area for i, name in enumerate(STOLZ_COLOURS_LAB)}
        return cls, fracs

    # ------------------------------------------------------------------ Stolz components
    def _principal_frame(self, mask: np.ndarray) -> np.ndarray:
        m = cv2.moments(mask.astype(np.float32))
        cx, cy = m["m10"] / (m["m00"] + EPS), m["m01"] / (m["m00"] + EPS)
        theta = 0.5 * np.degrees(np.arctan2(2 * m["mu11"], m["mu20"] - m["mu02"]))
        h, w = mask.shape
        rot = cv2.getRotationMatrix2D((cx, cy), theta, 1.0)
        rot[0, 2] += w / 2.0 - cx
        rot[1, 2] += h / 2.0 - cy
        return rot

    def asymmetry(self, mask: np.ndarray, cls: np.ndarray) -> tuple[np.ndarray, float]:
        h, w = mask.shape
        rot = self._principal_frame(mask)
        inv = cv2.invertAffineTransform(rot)
        m_r = cv2.warpAffine(mask.astype(np.float32), rot, (w, h), flags=cv2.INTER_NEAREST)
        c_r = cv2.warpAffine((cls + 1).astype(np.float32), rot, (w, h), flags=cv2.INTER_NEAREST)
        area = m_r.sum() + EPS
        yy, xx = np.mgrid[0:h, 0:w]
        halves = ((np.flipud, yy < h / 2.0), (np.fliplr, xx < w / 2.0))  # major axis, minor axis
        score, xor_total = 0.0, np.zeros_like(m_r)
        for flip, half in halves:
            xor = np.abs(m_r - flip(m_r))
            shape_asym = xor.sum() / (2 * area)
            side_1 = (m_r > 0) & half
            side_2 = (m_r > 0) & ~half
            hist_1 = np.bincount(c_r[side_1].astype(int), minlength=7)[1:].astype(np.float32)
            hist_2 = np.bincount(c_r[side_2].astype(int), minlength=7)[1:].astype(np.float32)
            colour_asym = 0.5 * np.abs(hist_1 / (hist_1.sum() + EPS) - hist_2 / (hist_2.sum() + EPS)).sum()
            colour_xor = ((c_r != flip(c_r)) & (m_r > 0) & (flip(m_r) > 0)).astype(np.float32)
            if shape_asym > self.cfg.asym_shape_tau or colour_asym > self.cfg.asym_colour_tau:
                score += 1.0
            xor_total += xor + 0.5 * colour_xor
        back = cv2.warpAffine(xor_total, inv, (w, h), flags=cv2.INTER_LINEAR)
        return cv2.GaussianBlur(back, (0, 0), 2.0), score

    def border(self, lab: np.ndarray, mask: np.ndarray, skin: np.ndarray) -> tuple[np.ndarray, float]:
        lum = cv2.GaussianBlur(lab[..., 0], (0, 0), 1.0)
        grad = np.hypot(cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3))
        skin_std = float(lum[skin > 0].std()) if skin.any() else float(lum.std())
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return np.zeros_like(lum), 0.0
        pts = max(contours, key=cv2.contourArea)[:, 0, :]
        m = cv2.moments(mask.astype(np.float32))
        cx, cy = m["m10"] / (m["m00"] + EPS), m["m01"] / (m["m00"] + EPS)
        ang = (np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx) + np.pi) / (2 * np.pi)
        octant = np.minimum((ang * 8).astype(int), 7)
        sharp = grad[pts[:, 1], pts[:, 0]] / (skin_std + EPS)
        octant_sharp = np.array([np.median(sharp[octant == k]) if np.any(octant == k) else 0.0 for k in range(8)])
        score = float((octant_sharp > self.cfg.border_abrupt_tau).sum())
        band = cv2.dilate(mask, np.ones((7, 7), np.uint8)) - cv2.erode(mask, np.ones((7, 7), np.uint8))
        bmap = np.zeros_like(lum)
        ys, xs = np.nonzero(band)
        a_band = (np.arctan2(ys - cy, xs - cx) + np.pi) / (2 * np.pi)
        bmap[ys, xs] = octant_sharp[np.minimum((a_band * 8).astype(int), 7)] * grad[ys, xs] / (skin_std + EPS)
        return cv2.GaussianBlur(bmap, (0, 0), 2.0), score

    def colour(self, cls: np.ndarray, fracs: dict[str, float], mask: np.ndarray) -> tuple[np.ndarray, float]:
        present = [i for i, n in enumerate(STOLZ_COLOURS_LAB) if fracs[n] >= self.cfg.colour_min_frac]
        score = float(max(len(present), 1))
        onehot = np.stack([(cls == i).astype(np.float32) for i in range(len(STOLZ_COLOURS_LAB))], 0)
        local = np.stack([cv2.GaussianBlur(c, (0, 0), 4.0) for c in onehot], 0)
        p = local / (local.sum(0, keepdims=True) + EPS)
        entropy = -(p * np.log(p + EPS)).sum(0)
        return entropy * mask, score

    def differential_structures(self, lab: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, float, dict[str, float]]:
        lum = lab[..., 0].astype(np.float32)
        inside = mask > 0
        area = max(int(inside.sum()), 1)
        maps: dict[str, np.ndarray] = {}
        present: dict[str, float] = {}

        def blobs(sigmas: tuple[float, ...]) -> tuple[np.ndarray, int]:
            resp = np.max([s ** 2 * cv2.Laplacian(cv2.GaussianBlur(lum, (0, 0), s), cv2.CV_32F) for s in sigmas], 0)
            peaks = (resp == cv2.dilate(resp, np.ones((5, 5), np.uint8))) & (resp > self.cfg.blob_tau) & inside
            return cv2.GaussianBlur(peaks.astype(np.float32), (0, 0), max(sigmas) * 1.5), int(peaks.sum())

        maps["dots"], n_dots = blobs(self.cfg.dot_sigmas)
        maps["globules"], n_glob = blobs(self.cfg.globule_sigmas)
        present["dots"] = float(n_dots >= self.cfg.min_dots)
        present["globules"] = float(n_glob >= self.cfg.min_globules)

        ridge = np.zeros_like(lum)
        theta = np.zeros_like(lum)
        for s in self.cfg.ridge_sigmas:
            l1, l2, th = _hessian_eigs(lum, s)
            # Dark line on brighter background: large positive l2, small |l1|.
            r = np.where((l2 > 0) & (np.abs(l1) < 0.5 * l2), l2, 0.0)
            upd = r > ridge
            ridge[upd], theta[upd] = r[upd], th[upd]
        ridge_bin = ((ridge > self.cfg.ridge_tau) & inside).astype(np.uint8)
        holes = 0
        contours, hier = cv2.findContours(ridge_bin, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hier is not None:
            holes = int((hier[0][:, 3] >= 0).sum())
        net_frac = ridge_bin.sum() / area
        present["pigment_network"] = float(net_frac >= self.cfg.network_min_frac and holes >= self.cfg.network_min_holes)
        maps["pigment_network"] = ridge * inside

        dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
        periphery = inside & (dist < 0.3 * (dist.max() + EPS))
        m = cv2.moments(mask.astype(np.float32))
        cx, cy = m["m10"] / (m["m00"] + EPS), m["m01"] / (m["m00"] + EPS)
        yy, xx = np.mgrid[0:lum.shape[0], 0:lum.shape[1]]
        radial = np.arctan2(yy - cy, xx - cx)
        aligned = np.abs(np.cos(theta - radial)) > 0.8
        streak_px = (ridge_bin > 0) & aligned & periphery
        present["streaks"] = float(streak_px.sum() / area >= self.cfg.streak_min_frac)
        maps["streaks"] = cv2.GaussianBlur(streak_px.astype(np.float32) * ridge, (0, 0), 1.5)

        mean = cv2.blur(lum, (15, 15))
        local_std = np.sqrt(np.maximum(cv2.blur(lum * lum, (15, 15)) - mean * mean, 0.0))
        skin_l = float(lum[~inside].mean()) if (~inside).any() else float(lum.mean())
        flat = inside & (local_std < self.cfg.structureless_tau) & (lum < skin_l - 10.0)
        present["structureless"] = float(flat.sum() / area >= self.cfg.structureless_min_frac)
        maps["structureless"] = cv2.GaussianBlur(flat.astype(np.float32), (0, 0), 3.0)

        score = float(max(sum(present.values()), 1.0))
        d_map = sum(_norm01(maps[k]) * present[k] for k in maps) if sum(present.values()) > 0 else _norm01(ridge * inside)
        return np.asarray(d_map, np.float32) * mask, score, present

    # ------------------------------------------------------------------ public API
    def generate(self, rgb: np.ndarray, binary_mask: np.ndarray | None = None) -> CSMResult:
        if rgb.dtype != np.uint8 or rgb.ndim != 3:
            raise ValueError("rgb must be uint8 (H, W, 3)")
        fov = self.fov_mask(rgb)
        clean = self.remove_hair(rgb)
        lab = self.flatfield_lab(clean, fov)
        if binary_mask is None:
            mask, quality, channel = self.segment(clean, lab, fov)
        else:
            mask, quality, channel = (binary_mask > 0).astype(np.uint8), 1.0, "external"
        if mask.sum() < 10:
            zero = np.zeros(mask.shape, np.float32)
            return CSMResult(zero, {}, mask, fov, 0.0, {"TDS": 0.0}, channel)
        skin = ((fov > 0) & (cv2.dilate(mask, np.ones((15, 15), np.uint8)) == 0)).astype(np.uint8)

        cls, fracs = self.colour_classes(lab, mask)
        m_a, s_a = self.asymmetry(mask, cls)
        m_b, s_b = self.border(lab, mask, skin)
        m_c, s_c = self.colour(cls, fracs, mask)
        m_d, s_d, d_present = self.differential_structures(lab, mask)

        wa, wb, wc, wd = self.cfg.tds_weights
        contrib = np.array([wa * s_a, wb * s_b, wc * s_c, wd * s_d], np.float32)
        tds = float(contrib.sum())
        share = contrib / (tds + EPS)
        comps = {"A": _norm01(m_a), "B": _norm01(m_b), "C": _norm01(m_c), "D": _norm01(m_d)}
        saliency = sum(share[i] * comps[k] for i, k in enumerate("ABCD"))
        saliency = _norm01(np.asarray(saliency, np.float32)) * (fov > 0)

        scores = {"A": s_a, "B": s_b, "C": s_c, "D": s_d, "TDS": tds}
        scores.update({f"D_{k}": v for k, v in d_present.items()})
        scores.update({f"C_{k}": v for k, v in fracs.items()})
        return CSMResult(saliency.astype(np.float32), comps, mask, fov, float(quality), scores, channel)
```

## 3.3 `src/xai/gated_fusion.py` — EG-HAF with Proposition-2 bound

```python
"""
Evidence-Gated Hybrid Attention Fusion (EG-HAF).

    M = N * g,   g = 1 - kappa + kappa * P,   kappa = kappa_max * q * c_y      (pointwise)

  N      neural attribution in [0, 1] (e.g. Swin-TCAM)
  P      clinical prior in [0, 1] (e.g. CSM-v2 saliency)
  q      prior reliability in [0, 1] (CSM-v2 segmentation quality)
  c_y    class applicability of the ABCD prior for the explained class (1 for melanocytic classes)

Properties (proofs in CLAUDE_ANALYSIS_AND_IMPROVEMENT_PLAN.md, Section 2.4):
  (P1) No evidence, no explanation:   (1 - kappa)(N + eps) <= M <= N + eps  (before max-rescaling).  The prior can attenuate model evidence by
       at most a factor (1 - kappa) and can never create saliency where the model has none.
  (P2) Bounded prior leakage (deterministic, Cauchy-Schwarz only).  With a floor eps, log M = a + s where
       a = log(N + eps), s = log g, sigma_s <= (1/2) log(1/(1 - kappa)) (Popoviciu).  For ANY second map
       M' = (N' + eps) g sharing the same prior (randomised model, or another target class), with
       b = log(N' + eps):
           | r(log M, log M') - r(a, b) |  <=  leak + scale,
           leak  = sigma_s (sigma_a + sigma_b + sigma_s) / ((sigma_a - sigma_s)(sigma_b - sigma_s))
           scale = max( sigma_a sigma_b / ((sigma_a - sigma_s)(sigma_b - sigma_s)) - 1,
                        1 - sigma_a sigma_b / ((sigma_a + sigma_s)(sigma_b + sigma_s)) )
       which reduces to 4 rho / (1 - rho)^2 for sigma_a = sigma_b, rho = sigma_s / sigma_a.
       So the fused map passes/fails the Adebayo test exactly as its neural component does, up to a
       margin that kappa controls.
  (P3) The same bound applies to target-vs-distractor maps, so the prior cannot erase class sensitivity.

The legacy convex fusion (1 - lambda) N + lambda P violates P1 (the prior adds saliency independent of
the model) and its leakage term rho = lambda sigma_P / ((1 - lambda) sigma_N) is unbounded as lambda -> 1,
which is exactly the monotone Table-4 curve.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

EPS = 1e-6

# Applicability of the (melanocytic) ABCD prior per explained class. Engineering default, report as such.
DEFAULT_CLASS_APPLICABILITY: dict[str, float] = {
    "mel": 1.0, "nv": 1.0, "bkl": 0.5, "akiec": 0.25, "bcc": 0.25, "df": 0.25, "vasc": 0.0,
}


def leakage_bound(sigma_a: float, sigma_s: float, sigma_b: float | None = None) -> float:
    """Deterministic bound on |r(log M, log M') - r(log N_eps, log N'_eps)| (Proposition 2)."""
    sigma_b = sigma_a if sigma_b is None else sigma_b
    if sigma_s >= min(sigma_a, sigma_b):
        return float("inf")
    d_min = (sigma_a - sigma_s) * (sigma_b - sigma_s)
    d_max = (sigma_a + sigma_s) * (sigma_b + sigma_s)
    leak = sigma_s * (sigma_a + sigma_b + sigma_s) / d_min
    scale = max(sigma_a * sigma_b / d_min - 1.0, 1.0 - sigma_a * sigma_b / d_max)
    return float(leak + scale)


def kappa_for_leakage(delta: float, sigma_a: float) -> float:
    """Largest kappa with worst-case leakage 4 rho / (1 - rho)^2 <= delta (symmetric case).

    sigma_a: typical pixel std of log(N + eps) for the neural map (estimate on a calibration split).
    """
    if not 0.0 < delta < 1.0:
        raise ValueError("delta must be in (0, 1)")
    # delta (1 - rho)^2 = 4 rho  ->  delta rho^2 - (2 delta + 4) rho + delta = 0, smaller root.
    b = 2.0 * delta + 4.0
    rho = (b - math.sqrt(b * b - 4.0 * delta * delta)) / (2.0 * delta)
    sigma_s_max = rho * sigma_a
    return float(1.0 - math.exp(-2.0 * sigma_s_max))


def convex_leakage_rho(lmbda: float, sigma_n: float, sigma_p: float) -> float:
    """rho for the legacy additive fusion; explains the monotone full-randomisation curve of Table 4."""
    if lmbda >= 1.0:
        return float("inf")
    return lmbda * sigma_p / ((1.0 - lmbda) * sigma_n + EPS)


@dataclass
class FusionOutput:
    fused: np.ndarray
    gate: np.ndarray
    kappa: float


class EvidenceGatedFusion:
    def __init__(
        self,
        kappa_max: float = 0.5,
        class_applicability: dict[str, float] | None = None,
        use_quality: bool = True,
        floor: float = 0.01,
    ) -> None:
        if not 0.0 <= kappa_max < 1.0:
            raise ValueError("kappa_max must be in [0, 1)")
        self.kappa_max = kappa_max
        self.floor = floor
        self.class_applicability = class_applicability or DEFAULT_CLASS_APPLICABILITY
        self.use_quality = use_quality

    def effective_kappa(self, class_name: str | None, quality: float | None) -> float:
        c = 1.0 if class_name is None else float(self.class_applicability.get(class_name, 0.0))
        q = 1.0 if (quality is None or not self.use_quality) else float(np.clip(quality, 0.0, 1.0))
        return self.kappa_max * c * q

    def fuse(
        self,
        neural: np.ndarray,
        prior: np.ndarray,
        class_name: str | None = None,
        quality: float | None = None,
        renormalise: bool = True,
    ) -> FusionOutput:
        if neural.shape != prior.shape:
            raise ValueError(f"shape mismatch {neural.shape} vs {prior.shape}")
        n = np.clip(neural.astype(np.float32), 0.0, 1.0)
        p = np.clip(prior.astype(np.float32), 0.0, 1.0)
        kappa = self.effective_kappa(class_name, quality)
        gate = (1.0 - kappa) + kappa * p
        fused = (n + self.floor) * gate          # exact: log M = log(N + floor) + log g
        if renormalise:
            fused = fused / (fused.max() + EPS)  # pure scaling: preserves ranks and log-domain Pearson.
        return FusionOutput(fused.astype(np.float32), gate.astype(np.float32), kappa)


def log_domain_stats(neural: np.ndarray, gate: np.ndarray, floor: float = 0.01) -> tuple[float, float]:
    """(sigma_a, sigma_s) for reporting the Proposition-2 bound per image; use the fusion's floor."""
    return float(np.log(neural + floor).std()), float(np.log(gate).std())
```

## 3.4 `src/utils/calibration.py` — TS / BCTS / vector scaling, ECE family, decision rules, clustered bootstrap

```python
"""
Post-hoc calibration, prior correction and clinically constrained decision rules.

Fit ONLY on a split that is disjoint from the reported test set (e.g. the training-time validation
folder, lesion-disjoint).  Never fit on the 4,500-image test cohort.

  * TemperatureScaling          z / T                       (Guo et al., ICML 2017)
  * BiasCorrectedTemperature    z / T + b                   (BCTS; Alexandari et al., ICML 2020)
      The bias b absorbs the prior distortion introduced by class-balanced sampling *and* class-weighted
      CE (applied together in the training notebook), which is the main source of the NV under-prediction
      and the 19.66% ECE.
  * VectorScaling               diag(w) z + b
  * Metrics: top-label ECE (equal-width), adaptive ECE (equal-mass), class-wise ECE, NLL, Brier.
  * Decisions: Bayes decision under a cost matrix, and a melanoma threshold that guarantees a target
    sensitivity on the calibration split.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- scalers
class _Scaler(nn.Module):
    def forward(self, logits: torch.Tensor) -> torch.Tensor:  # pragma: no cover - abstract
        raise NotImplementedError

    @torch.no_grad()
    def probs(self, logits: np.ndarray | torch.Tensor) -> np.ndarray:
        z = torch.as_tensor(logits, dtype=torch.float32)
        return torch.softmax(self.forward(z), dim=1).numpy()


class TemperatureScaling(_Scaler):
    def __init__(self) -> None:
        super().__init__()
        self.log_t = nn.Parameter(torch.zeros(1))

    @property
    def temperature(self) -> float:
        return float(self.log_t.exp())

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.log_t.exp()


class BiasCorrectedTemperature(_Scaler):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.log_t = nn.Parameter(torch.zeros(1))
        self.bias = nn.Parameter(torch.zeros(num_classes))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.log_t.exp() + self.bias


class VectorScaling(_Scaler):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.log_w = nn.Parameter(torch.zeros(num_classes))
        self.bias = nn.Parameter(torch.zeros(num_classes))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits * self.log_w.exp() + self.bias


def fit_scaler(
    scaler: _Scaler,
    logits: np.ndarray,
    labels: np.ndarray,
    l2_bias: float = 1e-3,
    max_iter: int = 500,
) -> _Scaler:
    """Minimises NLL (+ tiny L2 on biases) with L-BFGS. logits: (N, K) float, labels: (N,) int."""
    z = torch.as_tensor(logits, dtype=torch.float32)
    y = torch.as_tensor(labels, dtype=torch.long)
    opt = torch.optim.LBFGS(scaler.parameters(), lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = F.cross_entropy(scaler(z), y)
        for name, p in scaler.named_parameters():
            if "bias" in name:
                loss = loss + l2_bias * (p ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return scaler


# --------------------------------------------------------------------------- metrics
def _bins_equal_width(conf: np.ndarray, n_bins: int) -> list[np.ndarray]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    return [idx == b for b in range(n_bins)]


def _bins_equal_mass(conf: np.ndarray, n_bins: int) -> list[np.ndarray]:
    order = np.argsort(conf, kind="stable")
    out = []
    for chunk in np.array_split(order, n_bins):
        m = np.zeros(conf.shape[0], bool)
        m[chunk] = True
        out.append(m)
    return out


def ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15, adaptive: bool = False) -> float:
    conf = probs.max(1)
    correct = (probs.argmax(1) == labels).astype(np.float64)
    bins = _bins_equal_mass(conf, n_bins) if adaptive else _bins_equal_width(conf, n_bins)
    return float(sum(m.mean() * abs(correct[m].mean() - conf[m].mean()) for m in bins if m.any()))


def classwise_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    k = probs.shape[1]
    vals = []
    for c in range(k):
        p = probs[:, c]
        y = (labels == c).astype(np.float64)
        bins = _bins_equal_width(p, n_bins)
        vals.append(sum(m.mean() * abs(y[m].mean() - p[m].mean()) for m in bins if m.any()))
    return float(np.mean(vals))


def nll(probs: np.ndarray, labels: np.ndarray) -> float:
    return float(-np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)).mean())


def brier(probs: np.ndarray, labels: np.ndarray) -> float:
    onehot = np.eye(probs.shape[1])[labels]
    return float(((probs - onehot) ** 2).sum(1).mean())


def reliability_table(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> list[dict[str, float]]:
    conf = probs.max(1)
    correct = (probs.argmax(1) == labels).astype(np.float64)
    rows = []
    for b, m in enumerate(_bins_equal_width(conf, n_bins)):
        if m.any():
            rows.append({"bin": b, "count": int(m.sum()), "confidence": float(conf[m].mean()),
                         "accuracy": float(correct[m].mean())})
    return rows


def calibration_report(probs: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float((probs.argmax(1) == labels).mean()),
        "balanced_accuracy": float(np.mean([(probs.argmax(1)[labels == c] == c).mean()
                                            for c in np.unique(labels)])),
        "ece_15": ece(probs, labels, 15),
        "adaptive_ece_15": ece(probs, labels, 15, adaptive=True),
        "classwise_ece_15": classwise_ece(probs, labels, 15),
        "nll": nll(probs, labels),
        "brier": brier(probs, labels),
    }


# --------------------------------------------------------------------------- decisions
def bayes_decision(probs: np.ndarray, cost: np.ndarray) -> np.ndarray:
    """argmin_j sum_i p_i C[i, j]; C[i, j] = cost of predicting j when truth is i."""
    return (probs @ cost).argmin(1)


def melanoma_cost_matrix(num_classes: int, mel_index: int, miss_cost: float = 5.0) -> np.ndarray:
    c = 1.0 - np.eye(num_classes)
    c[mel_index, :] *= miss_cost
    c[mel_index, mel_index] = 0.0
    return c


@dataclass
class SensitivityThreshold:
    class_index: int
    threshold: float
    achieved_sensitivity: float

    def apply(self, probs: np.ndarray) -> np.ndarray:
        pred = probs.argmax(1)
        pred[probs[:, self.class_index] >= self.threshold] = self.class_index
        return pred


def fit_sensitivity_threshold(
    probs: np.ndarray, labels: np.ndarray, class_index: int, target_sensitivity: float = 0.85
) -> SensitivityThreshold:
    """Largest threshold on p(class) whose sensitivity on the calibration split is >= target."""
    pos = np.sort(probs[labels == class_index, class_index])
    if pos.size == 0:
        raise ValueError("no positives of the requested class in calibration split")
    k = int(np.floor((1.0 - target_sensitivity) * pos.size))
    thr = float(pos[min(k, pos.size - 1)])
    achieved = float((probs[labels == class_index, class_index] >= thr).mean())
    return SensitivityThreshold(class_index, thr, achieved)


# --------------------------------------------------------------------------- uncertainty
def bootstrap_ci(
    metric: Callable[[np.ndarray], float],
    n: int,
    groups: Optional[Sequence] = None,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Percentile CI of metric(indices). If ``groups`` (e.g. lesion_id) is given, resample clusters."""
    rng = np.random.default_rng(seed)
    point = metric(np.arange(n))
    if groups is None:
        draws = [metric(rng.integers(0, n, n)) for _ in range(n_boot)]
    else:
        groups = np.asarray(groups)
        uniq, inv = np.unique(groups, return_inverse=True)
        members = [np.nonzero(inv == g)[0] for g in range(len(uniq))]
        draws = []
        for _ in range(n_boot):
            pick = rng.integers(0, len(uniq), len(uniq))
            draws.append(metric(np.concatenate([members[g] for g in pick])))
    lo, hi = np.nanpercentile(np.asarray(draws, float), [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(point), float(lo), float(hi)
```

## 3.5 `src/pipeline/test_time_adaptation.py` — parity preprocessing, masked SoG, AdaBN, EM, prior-aware LN-TTA, dihedral TTA

```python
"""
Test-time domain mitigation for zero-shot transfer (BCN_20000, ISIC-archive cohorts) without retraining.

Ordered from cheapest / safest to most invasive; evaluate as a cumulative ablation:
  1. Acquisition-parity preprocessing: crop the circular dermatoscope field of view (FOV) and resize with
     preserved aspect ratio. HAM10000 (600x450) is squashed to 224x224 in the current pipeline while BCN
     (1024x1024, large black vignette) is not, so the *pipeline itself* injects a geometric shift.
  2. FOV-masked Shades-of-Gray: estimate the illuminant only over FOV pixels. The current GPU SoG averages
     the black vignette into the Minkowski mean, biasing the illuminant on BCN.
  3. AdaBN on the classifier head's BatchNorm1d (target statistics; no gradients).
  4. EM label-shift correction (Saerens et al., 2002) on calibrated probabilities (BCTS first).
  5. Prior-aware entropy minimisation on LayerNorm affine parameters (TENT/SAR-style): reliable-sample
     filtering, entropy loss + KL(mean prediction || EM-estimated prior) to prevent collapse into NV,
     automatic reset on collapse.
  6. Dihedral test-time augmentation (8 flips/rotations; dermoscopy has no canonical orientation).

All steps are transductive on the unlabelled target pool; report them as such.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Iterable, Iterator, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# --------------------------------------------------------------------------- 1. preprocessing parity
def fov_bbox(rgb: np.ndarray, dark_threshold: int = 25, min_frac: float = 0.3) -> tuple[int, int, int, int]:
    """Bounding box (y0, y1, x0, x1) of non-vignette pixels; full image if no vignette."""
    gray = rgb.mean(axis=2)
    rows = np.nonzero((gray > dark_threshold).mean(axis=1) > 0.05)[0]
    cols = np.nonzero((gray > dark_threshold).mean(axis=0) > 0.05)[0]
    h, w = gray.shape
    if rows.size == 0 or cols.size == 0:
        return 0, h, 0, w
    y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    if (y1 - y0) * (x1 - x0) < min_frac * h * w:
        return 0, h, 0, w
    # Inscribed square of the FOV circle removes the dark corners entirely.
    cy, cx, r = (y0 + y1) / 2, (x0 + x1) / 2, min(y1 - y0, x1 - x0) / 2
    if (gray[[y0, y0, y1 - 1, y1 - 1], [x0, x1 - 1, x0, x1 - 1]] < dark_threshold).all():
        r = r / math.sqrt(2.0)
    return int(max(cy - r, 0)), int(min(cy + r, h)), int(max(cx - r, 0)), int(min(cx + r, w))


def parity_resize(rgb: np.ndarray, size: int = 224, crop_fov: bool = True) -> np.ndarray:
    """FOV crop -> resize shorter side -> centre crop. Apply the SAME function to internal test data."""
    import cv2

    if crop_fov:
        y0, y1, x0, x1 = fov_bbox(rgb)
        rgb = rgb[y0:y1, x0:x1]
    h, w = rgb.shape[:2]
    s = size / min(h, w)
    rgb = cv2.resize(rgb, (max(size, round(w * s)), max(size, round(h * s))), interpolation=cv2.INTER_AREA)
    h, w = rgb.shape[:2]
    top, left = (h - size) // 2, (w - size) // 2
    return rgb[top:top + size, left:left + size]


# --------------------------------------------------------------------------- 2. masked Shades-of-Gray
def masked_shades_of_gray(
    x: torch.Tensor, p: float = 6.0, gamma: float = 2.2, dark: float = 0.08, normalise: bool = True
) -> torch.Tensor:
    """x: (B, 3, H, W) in [0, 1]. Illuminant from FOV pixels only (luminance > ``dark``)."""
    lin = x.clamp(1e-6, 1.0).pow(gamma)
    fov = (x.mean(dim=1, keepdim=True) > dark).float()
    denom = fov.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
    e = ((lin.pow(p) * fov).sum(dim=(2, 3), keepdim=True) / denom).pow(1.0 / p)
    e = e / (e.norm(dim=1, keepdim=True) + 1e-8) * math.sqrt(3.0)
    out = (lin / (e + 1e-8)).clamp(0.0, 1.0).pow(1.0 / gamma)
    out = out * fov + x * (1.0 - fov)
    if normalise:
        out = (out - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)
    return out


# --------------------------------------------------------------------------- 3. AdaBN on the head
@torch.no_grad()
def adabn_head(model: nn.Module, batches: Iterable[torch.Tensor], device: torch.device) -> nn.Module:
    """Returns a copy whose classifier BatchNorm layers use target-domain statistics."""
    adapted = copy.deepcopy(model).eval()
    bns = [m for m in adapted.classifier.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    for bn in bns:
        bn.reset_running_stats()
        bn.momentum = None  # cumulative average
        bn.train()
    for x in batches:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            adapted(x.to(device, non_blocking=True))
    for bn in bns:
        bn.eval()
    return adapted


# --------------------------------------------------------------------------- 4. EM label shift
def em_label_shift(
    probs: np.ndarray, source_prior: np.ndarray, max_iter: int = 200, tol: float = 1e-6
) -> tuple[np.ndarray, np.ndarray]:
    """Saerens-Latinne-Decaestecker EM. ``probs`` must be calibrated w.r.t. ``source_prior``.

    Returns (adjusted probabilities, estimated target prior).
    """
    src = np.clip(source_prior, 1e-8, None)
    tgt = src.copy()
    for _ in range(max_iter):
        w = probs * (tgt / src)[None]
        post = w / w.sum(1, keepdims=True)
        new = post.mean(0)
        if np.abs(new - tgt).max() < tol:
            tgt = new
            break
        tgt = new
    w = probs * (tgt / src)[None]
    return w / w.sum(1, keepdims=True), tgt


# --------------------------------------------------------------------------- 5. LN entropy adaptation
@dataclass
class EntropyTTAConfig:
    lr: float = 1e-4
    momentum: float = 0.9
    reliable_entropy_frac: float = 0.4   # keep samples with H < frac * ln K (SAR uses 0.4)
    prior_weight: float = 1.0
    reset_entropy_floor: float = 0.05    # reset if EMA entropy collapses below this (nats)
    steps_per_batch: int = 1
    include_head_bn: bool = True


def layernorm_parameters(model: nn.Module, include_head_bn: bool = True) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    for m in model.modules():
        if isinstance(m, nn.LayerNorm) or (include_head_bn and isinstance(m, nn.BatchNorm1d)):
            params += [p for p in (m.weight, m.bias) if p is not None]
    return params


class PriorAwareEntropyTTA:
    """Online adaptation of normalisation affine parameters; model stays in eval mode (BN uses stats)."""

    def __init__(self, model: nn.Module, target_prior: Optional[np.ndarray], device: torch.device,
                 config: EntropyTTAConfig | None = None) -> None:
        self.cfg = config or EntropyTTAConfig()
        self.device = device
        self.model = model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.params = layernorm_parameters(self.model, self.cfg.include_head_bn)
        for p in self.params:
            p.requires_grad_(True)
        self.opt = torch.optim.SGD(self.params, lr=self.cfg.lr, momentum=self.cfg.momentum)
        self.prior = None if target_prior is None else torch.as_tensor(target_prior, dtype=torch.float32, device=device)
        self._state = copy.deepcopy(self.model.state_dict())
        self._opt_state = copy.deepcopy(self.opt.state_dict())
        self._ema_entropy: Optional[float] = None
        self.resets = 0

    def reset(self) -> None:
        self.model.load_state_dict(self._state)
        self.opt.load_state_dict(self._opt_state)
        self._ema_entropy = None
        self.resets += 1

    def step(self, x: torch.Tensor) -> torch.Tensor:
        """Adapts on batch x (normalised) and returns post-update logits for x."""
        x = x.to(self.device, non_blocking=True)
        k = None
        for _ in range(self.cfg.steps_per_batch):
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                logits = self.model(x)
            logp = F.log_softmax(logits.float(), dim=1)
            p = logp.exp()
            k = p.shape[1]
            ent = -(p * logp).sum(1)
            reliable = ent < self.cfg.reliable_entropy_frac * math.log(k)
            if reliable.sum() == 0:
                break
            loss = ent[reliable].mean()
            if self.prior is not None and self.cfg.prior_weight > 0:
                mean_p = p.mean(0).clamp_min(1e-8)
                loss = loss + self.cfg.prior_weight * (mean_p * (mean_p.log() - self.prior.clamp_min(1e-8).log())).sum()
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
            e = float(ent.mean().detach())
            self._ema_entropy = e if self._ema_entropy is None else 0.9 * self._ema_entropy + 0.1 * e
            if self._ema_entropy < self.cfg.reset_entropy_floor:
                self.reset()
        with torch.no_grad(), torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                                             enabled=self.device.type == "cuda"):
            return self.model(x).float()


# --------------------------------------------------------------------------- 6. dihedral TTA
def dihedral_views(x: torch.Tensor) -> Iterator[torch.Tensor]:
    for k in range(4):
        r = torch.rot90(x, k, dims=(2, 3))
        yield r
        yield torch.flip(r, dims=(3,))


@torch.no_grad()
def dihedral_logits(model: nn.Module, x: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Mean of log-probabilities over the 8 dihedral views (geometric-mean ensemble)."""
    x = x.to(device, non_blocking=True)
    acc = None
    for v in dihedral_views(x):
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            lp = F.log_softmax(model(v).float(), dim=1)
        acc = lp if acc is None else acc + lp
    return acc / 8.0
```

## 3.6 `src/evaluation/rigor.py` and `src/utils/data_v2.py`

```python
"""
Statistical and metric upgrades for the XAI benchmark.

  * tost_paired / holm: equivalence testing (non-significance is not equivalence) and FWER control.
  * area_matched_iou, saliency_auprc: localisation metrics that do not reward a fixed 20% area.
  * pointing_hit_tie_aware: argmax ties (binary maps such as "Otsu alone") resolved in expectation;
    np.argmax returns the first (top-left) maximum, which biases the current pointing game.
  * decentred_crop: real-pixel counterfactual that moves the lesion away from the image centre,
    neutralising the photographer-centring confound (Center-Gaussian collapses, faithful maps follow).
  * patch_flipping: MoRF / LeRF curves at 16x16-patch granularity on the target log-odds, with the
    Symmetric Relevance Gain SRG = AUC_LeRF - AUC_MoRF (robust to the baseline's own OOD effect).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from sklearn.metrics import average_precision_score


# --------------------------------------------------------------------------- statistics
@dataclass
class TOSTResult:
    mean_diff: float
    ci90_low: float
    ci90_high: float
    p_lower: float
    p_upper: float
    p_tost: float
    equivalent: bool


def tost_paired(x: np.ndarray, y: np.ndarray, margin: float, alpha: float = 0.05) -> TOSTResult:
    """Two one-sided paired t-tests for |mean(x - y)| < margin (margin pre-registered!)."""
    d = np.asarray(x, float) - np.asarray(y, float)
    n = d.size
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
    t_lo = (m + margin) / se
    t_hi = (m - margin) / se
    p_lo = 1.0 - stats.t.cdf(t_lo, n - 1)
    p_hi = stats.t.cdf(t_hi, n - 1)
    q = stats.t.ppf(1 - alpha, n - 1)
    p = max(p_lo, p_hi)
    return TOSTResult(float(m), float(m - q * se), float(m + q * se), float(p_lo), float(p_hi), float(p), bool(p < alpha))


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


# --------------------------------------------------------------------------- localisation
def area_matched_iou(attr: np.ndarray, mask: np.ndarray) -> float:
    """IoU of the top-|mask| attributed pixels with the mask (threshold adapts to lesion size)."""
    k = int((mask > 0).sum())
    if k == 0:
        return float("nan")
    flat = attr.ravel()
    jitter = np.random.default_rng(0).random(flat.size) * 1e-9  # deterministic tie-break
    top = np.zeros(flat.size, bool)
    top[np.argpartition(-(flat + jitter), k - 1)[:k]] = True
    m = mask.ravel() > 0
    return float((top & m).sum() / (top | m).sum())


def saliency_auprc(attr: np.ndarray, mask: np.ndarray) -> float:
    m = (mask.ravel() > 0).astype(int)
    if m.min() == m.max():
        return float("nan")
    return float(average_precision_score(m, attr.ravel()))


def pointing_hit_tie_aware(attr: np.ndarray, mask: np.ndarray, rtol: float = 1e-6) -> float:
    mx = attr.max()
    peaks = attr >= mx - rtol * max(abs(mx), 1.0)
    return float((mask[peaks] > 0).mean())


def decentred_crop(
    rgb: np.ndarray, mask: np.ndarray, rng: np.random.Generator, size_frac: float = 0.7,
    out: int = 224, tries: int = 200,
) -> Optional[tuple[np.ndarray, np.ndarray, float]]:
    """Square crop (side = size_frac * min(H, W)) that keeps the whole lesion but places it as far from
    the crop centre as possible. Returns (rgb_224, mask_224, normalised lesion-centre offset) or None."""
    h, w = mask.shape
    s = int(size_frac * min(h, w))
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    if y1 - y0 >= s or x1 - x0 >= s:
        return None
    cy, cx = ys.mean(), xs.mean()
    best = None
    for _ in range(tries):
        top = int(rng.integers(max(0, y1 - s + 1), min(y0, h - s) + 1)) if min(y0, h - s) >= max(0, y1 - s + 1) else None
        left = int(rng.integers(max(0, x1 - s + 1), min(x0, w - s) + 1)) if min(x0, w - s) >= max(0, x1 - s + 1) else None
        if top is None or left is None:
            return None
        off = np.hypot(cy - (top + s / 2), cx - (left + s / 2)) / (s / 2)
        if best is None or off > best[2]:
            best = (top, left, off)
    top, left, off = best
    crop = cv2.resize(rgb[top:top + s, left:left + s], (out, out), interpolation=cv2.INTER_AREA)
    mcrop = cv2.resize(mask[top:top + s, left:left + s].astype(np.uint8), (out, out), interpolation=cv2.INTER_NEAREST)
    return crop, mcrop, float(off)


# --------------------------------------------------------------------------- faithfulness
Baseline = Literal["blur", "mean", "noise"]


def _baseline(x: torch.Tensor, kind: Baseline, seed: int = 0) -> torch.Tensor:
    if kind == "blur":
        return F.avg_pool2d(F.pad(x, (10, 10, 10, 10), mode="reflect"), 21, stride=1)
    if kind == "mean":
        return x.mean(dim=(2, 3), keepdim=True).expand_as(x)
    g = torch.Generator(device=x.device).manual_seed(seed)
    return torch.randn(x.shape, generator=g, device=x.device, dtype=x.dtype) * x.std() + x.mean()


@torch.no_grad()
def patch_flipping(
    model: nn.Module, x: torch.Tensor, maps: dict[str, np.ndarray], target: int,
    patch: int = 16, steps: int = 14, baseline: Baseline = "blur",
) -> dict[str, dict[str, float]]:
    """x: (1, 3, H, W) normalised. Score = target log-odds. Returns per-method MoRF/LeRF AUC and SRG.

    AUCs integrate the log-odds DROP relative to the clean image (nats); MoRF and LeRF share both endpoints,
    so SRG = AUC_LeRF - AUC_MoRF needs no per-image normalisation (range-normalisation explodes when the
    clean-to-baseline range is ~0).
    """
    model.eval()
    _, _, h, w = x.shape
    gh, gw = h // patch, w // patch
    base = _baseline(x, baseline)
    batch, order = [], []
    for name, m in maps.items():
        pm = torch.as_tensor(m, dtype=torch.float32)[None, None]
        pscore = F.avg_pool2d(pm, patch).flatten()  # (gh*gw,)
        rank = torch.argsort(pscore, descending=True)
        for direction in ("morf", "lerf"):
            idx = rank if direction == "morf" else rank.flip(0)
            for st in range(steps + 1):
                k = round(st * gh * gw / steps)
                keep = torch.ones(gh * gw)
                keep[idx[:k]] = 0.0
                mask = F.interpolate(keep.view(1, 1, gh, gw), size=(h, w), mode="nearest").to(x.device)
                batch.append(x * mask + base * (1 - mask))
            order.append((name, direction))
    xb = torch.cat(batch, 0)
    dev = x.device
    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        logits = torch.cat([model(c) for c in xb.split(64)], 0).float()
    own = F.one_hot(torch.tensor([target], device=dev), logits.shape[1]).bool().expand_as(logits)
    score = logits[:, target] - torch.logsumexp(logits.masked_fill(own, float("-inf")), 1)
    score = score.cpu().numpy().reshape(len(order), steps + 1)
    out: dict[str, dict[str, float]] = {}
    xs = np.linspace(0, 1, steps + 1)
    for (name, direction), curve in zip(order, score):
        out.setdefault(name, {})[f"{direction}_auc"] = float(np.trapezoid(curve - curve[0], xs))
    for name in out:  # MoRF drops faster (more negative AUC) for faithful maps -> SRG > 0
        out[name]["srg"] = out[name]["lerf_auc"] - out[name]["morf_auc"]
    return out
```

```python
"""Shared loading helpers for the v2 scripts (one preprocessing function for every cohort)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd
import torch

from src.pipeline.test_time_adaptation import parity_resize

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def load_rgb(path: Path | str) -> np.ndarray:
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def preprocess(rgb: np.ndarray, size: int = 224, mode: str = "legacy") -> np.ndarray:
    """'legacy' = squash-resize used by the current scripts; 'parity' = FOV crop + aspect-preserving crop."""
    if mode == "legacy":  # identical to torchvision Resize((224, 224)) on PIL, as used for Table 1
        from PIL import Image
        return np.asarray(Image.fromarray(rgb).resize((size, size), Image.Resampling.BILINEAR))
    if mode == "parity":
        return parity_resize(rgb, size)
    raise ValueError(mode)


def to_tensor(rgb224: np.ndarray, normalise: bool = True) -> torch.Tensor:
    x = rgb224.astype(np.float32) / 255.0
    if normalise:
        x = (x - MEAN) / STD
    return torch.from_numpy(x).permute(2, 0, 1).contiguous()


def stratified(df: pd.DataFrame, per_class: int, seed: int, label_col: str = "dx") -> pd.DataFrame:
    """Random (not head()) class-stratified sample; classes with fewer rows are taken whole."""
    parts = [g.sample(n=min(per_class, len(g)), random_state=seed) for _, g in df.groupby(label_col)]
    return pd.concat(parts).reset_index(drop=True)


def load_mask(path: Path | str, size: int = 224, mode: str = "legacy", rgb_shape: Optional[tuple] = None) -> np.ndarray:
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(path)
    m3 = np.repeat(((m > 127).astype(np.uint8) * 255)[..., None], 3, axis=2)
    if mode == "parity":
        return (parity_resize(m3, size, crop_fov=False)[..., 0] > 127).astype(np.uint8)
    return (cv2.resize(m3[..., 0], (size, size), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8)
```

## 3.7 Runnable experiment scripts (full source in the repository)

| Script                              | Purpose                                                                                                                                | Key outputs                                     |
| ----------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------- |
| `scripts/audit_data_integrity.py`   | Image-, lesion- and near-duplicate (dihedral dHash) overlap between `train_dir`/`val_dir` and the test CSV; black-border cutout check  | `outputs/tables/audit_data_integrity.json`      |
| `scripts/diagnose_gcw_layernorm.py` | Tests Section 2.1 on the trained checkpoint                                                                                            | `diagnose_gcw_layernorm.csv`                    |
| `scripts/calibrate_internal.py`     | Fits TS/BCTS/VS on `val_dir`, reports on the 4,500 test images with lesion-grouped CIs, saves MEL thresholds                           | `outputs/calibration/*`                         |
| `scripts/run_sanity_v2.py`          | Cascading + independent randomisation of all 12 blocks, seeds, class sensitivity (all classes and runner-up), activation-only ablation | `sanity_v2_*.csv`, `class_sensitivity_v2_*.csv` |
| `scripts/run_external_tta.py`       | Cumulative ablation A→H on BCN or the ISIC archive with lesion-grouped CIs                                                             | `external_tta_{cohort}.csv`                     |
| `scripts/run_xai_benchmark_v2.py`   | Full-cohort benchmark, centred + de-centred, AM-IoU/AUPRC/tie-aware pointing, SRG × 2 baselines, Holm, TOST                            | `xai_benchmark_v2_*.csv`                        |

## 3.8 Minimal bug fixes to existing files (apply even if you adopt nothing else)

```python
# kaggle notebook, EnhancedTrainer.train — the "best" model is currently the last epoch
import copy
self.best_model_state = copy.deepcopy(self.model.state_dict())        # was: state_dict().copy()

# src/evaluation/metrics.py — tie-aware pointing (binary maps)
from src.evaluation.rigor import pointing_hit_tie_aware as pointing_game_hit  # replaces np.argmax version

# run_expanded_benchmarks.py — reproducible CIs
from src.utils.calibration import bootstrap_ci                          # seeded; supports lesion clusters

# run_external_validation.py:143 — correct cohort name
("ISIC archive (pre-2018, mixed sources)", df_mskcc)
# and fix SoG vs Raw a priori instead of lines 172-176 (no test-set selection)
```

## 3.9 Testing status (what was and was not verified)

Environment: CPU, torch 2.15.0 / torchvision 0.29.2 / OpenCV 5.1, real `swin_v2_b` architecture via `EnhancedSwinTransformer`.

| Component                                                                 | Test                                                                    | Result                                                                                                                                                                                                                                                                                                                     |
| ------------------------------------------------------------------------- | ----------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Swin-TCAM, LN diagnostic                                                  | random-weight model, 4 random images                                    | runs; legacy↔1/σ r = 1.000; TCAM class-sens. 0.36 vs legacy 0.9999                                                                                                                                                                                                                                                         |
| CSM-v2                                                                    | 5 synthetic lesions (vignette / no vignette / off-centre / red / plain) | IoU 0.96–0.99, 40–60 ms per image (CPU); scores uncalibrated                                                                                                                                                                                                                                                               |
| EG-HAF                                                                    | P1 exact check; 900 Monte-Carlo trials                                  | P1 holds; bound 0 violations                                                                                                                                                                                                                                                                                               |
| Calibration                                                               | simulated prior-distorted classifier                                    | BCTS/VS restore accuracy; TS alone does not                                                                                                                                                                                                                                                                                |
| EM label shift                                                            | simulated calibrated vs uncalibrated posteriors                         | calibrated: acc 0.851 → 0.905; uncalibrated: 0.851 → 0.783 (run BCTS first)                                                                                                                                                                                                                                                |
| TTA (AdaBN, LN-TTA, dihedral)                                             | random-weight model                                                     | runs; 54,528 adapted parameters; running stats update                                                                                                                                                                                                                                                                      |
| `audit_data_integrity.py`, `calibrate_internal.py`, `run_external_tta.py` | synthetic data tree in repo layout, random checkpoint                   | run end to end; planted leak detected                                                                                                                                                                                                                                                                                      |
| `run_sanity_v2.py`, `run_xai_benchmark_v2.py`                             | same synthetic tree                                                     | both run end to end (7 images, 1 seed; centred + de-centred views; Holm + TOST tables written). Synthetic data and random weights, so the values are meaningless; after this run I fixed the SRG normalisation in rigor.py (range-normalisation exploded when the range was ~0) and re-checked patch_flipping in isolation |
| Anything on **your** checkpoint/data, CUDA, bf16 numerics, VRAM           | —                                                                       | **not tested**. Run the P0 items first                                                                                                                                                                                                                                                                                     |

---

# Section 4: GPU Resource Optimization & Execution Plan on RTX 5070 (12.82 GB)

## 4.1 Settings

```python
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
AUTOCAST = dict(device_type="cuda", dtype=torch.bfloat16)  # Blackwell: bf16, no GradScaler needed
# Swin V2's cosine attention + learnable logit scale is stable in bf16; avoid fp16 for TTA backward passes.
```

Measure, don't trust: wrap each script's first batch with `torch.cuda.reset_peak_memory_stats()` and `torch.cuda.max_memory_allocated()`, then halve the batch if the peak exceeds 11 GB.

## 4.2 Batch sizes and estimated runtimes

Runtimes are order-of-magnitude **estimates** for SwinV2-B (≈ 88 M parameters, ~15 GFLOPs at 224²) on an RTX 5070. Calibrate them with the first log line of each run.

| Job                                                                                | Grad?                               | Batch / precision           | Peak VRAM (est.)   | Est. runtime                                                             |
| ---------------------------------------------------------------------------------- | ----------------------------------- | --------------------------- | ------------------ | ------------------------------------------------------------------------ |
| `audit_data_integrity.py`                                                          | –                                   | CPU                         | –                  | 2–10 min                                                                 |
| `diagnose_gcw_layernorm.py` (70 images)                                            | yes, bs 1                           | bf16                        | < 3 GB             | 2 min                                                                    |
| `calibrate_internal.py` (~1k val + 4,500 test)                                     | no                                  | bs 64 bf16                  | ~3 GB              | 2–4 min                                                                  |
| `run_sanity_v2.py` (210 images × 3 seeds)                                          | yes, bs 1                           | fp32 for attribution        | ~3 GB              | 1.5–3 h (class-sensitivity loop dominates; `--seeds 0` for a first pass) |
| `run_xai_benchmark_v2.py` (all masked test images, 2 views, 2 baselines, 14 steps) | yes + 660 forward passes per image  | bf16, forward chunk 64      | ~6 GB              | 6–10 h; stratified `--per_class 100` ≈ 1.5 h                             |
| `run_external_tta.py` BCN full (≈ 12k)                                             | rows A–F no-grad; G LN-TTA backward | bs 32 / TTA bs 16 bf16      | ~9 GB at TTA bs 16 | 30–60 min                                                                |
| Optional retraining (4.3), 256 px                                                  | yes                                 | bs 16 × accumulation 4 bf16 | ~10–11 GB (verify) | ~2–3 h per 30-epoch fold                                                 |

Attribution maps are computed in fp32 inside the scripts (they call `.float()` on activations and gradients). Keep `autocast` off for attribution backward passes, otherwise sanity-check correlations change with the precision.

## 4.3 Optional retraining recipe (only if the P0 audit fails)

If the audit shows leakage, a cutout/unsegmented mismatch, or you want the fixes in the model itself, retrain once instead of patching. These are the changes relative to the notebook:

```python
# Lesion-grouped split (sklearn.model_selection.StratifiedGroupKFold on lesion_id); test = held-out lesions.
# Input 256 px (Swin_V2_B IMAGENET1K_V1 resolution); FOV-masked SoG applied to train AND test.
# Rebalancing: ONE mechanism. Plain shuffling + logit-adjusted CE (Menon et al., ICLR 2021):
def logit_adjusted_ce(logits, y, log_prior, tau=1.0):
    return torch.nn.functional.cross_entropy(logits + tau * log_prior, y)   # log_prior: (K,) train log-frequencies
# Optimiser: AdamW, layer-wise LR decay 0.85 (head 1e-3, top stage 1e-4 ...), wd 0.05, 5% warm-up + cosine,
# 30 epochs, EMA(0.999) of weights, drop_path 0.2, bf16 autocast, batch 16 x grad-accum 4.
for step, (x, y) in enumerate(loader):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = logit_adjusted_ce(model(x.cuda(non_blocking=True)), y.cuda(), log_prior) / 4
    loss.backward()
    if (step + 1) % 4 == 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True); sched.step(); ema.update(model)
# Select checkpoints on balanced accuracy of the validation fold; save with copy.deepcopy(state_dict()).
```

Report 3 seeds × 5 folds with mean ± SD. A single seed is a standard reviewer objection.

---

# Section 5: Revised Manuscript Strategy (Paper Narrative & Tables)

## 5.1 Thesis of the revised paper

> _Explanations that mix clinical priors into neural attributions must be shown to remain the model's explanations. We (i) show that gradient-magnitude attributions on post-LayerNorm transformers are class- and parameter-insensitive by construction, (ii) introduce an evidence-gated fusion that provably cannot create saliency the model lacks and whose prior leakage is bounded, and (iii) give a centring-controlled, baseline-robust evaluation protocol for dermoscopy XAI._

That is a method-plus-audit contribution. It is also what your data can support.

## 5.2 Section-by-section changes

- **Abstract:** delete the old abstract entirely. Report numbers only after the re-runs. Remove "rigorously passing", "superior localisation", "external pointing 91.43%", "10,015 segmentations" (all evaluation uses ≤ 4,500 masks). Name the cohort "ISIC archive", not "MSKCC/ViDIR".
- **Introduction:** three contributions as in 5.1. Cite the dataset-bias literature you build on (Bissoto et al., CVPRW 2019 and 2020; Winkler et al., JAMA Dermatology 2019 on skin markings) so that the centring finding is positioned rather than overclaimed.
- **Methods:** Swin-TCAM (2.2, including the LN analysis 2.1), CSM-v2 with Stolz scores (2.3), EG-HAF with Propositions 1–2 (2.4), calibration (2.5), TTA (Section 3.5). Every equation must match the code (discrepancy register 1.3).
- **Experimental setup:** exact training recipe of the checkpoint, the audit result, lesion-disjoint splits, a priori preprocessing, hyperparameters (β, κ, τ) selected on calibration splits, and pre-registered margins.
- **Results:** Tables 1–7 below.
- **Discussion:** "localisation is necessary but not sufficient". The prior's value is shown by the de-centred test and the Stolz-structure alignment, not by raw energy.
- **Limitations:** ABCD scope, phototype distribution, no reader study (unless done), transductive TTA.

## 5.3 Revised tables

| Table | Content                                                                                                                                                                                           | Source                                                        |
| ----- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------- |
| 1     | Internal HAM test (lesion-disjoint), uncalibrated vs BCTS vs BCTS + MEL threshold: BA, MEL sens./spec., macro-AUC, ECE / adaptive ECE / class-wise ECE / NLL / Brier, with 95% lesion-grouped CIs | `calibrate_internal.py`                                       |
| 2     | XAI benchmark, **centred** view, full cohort: pointing (tie-aware), energy, AM-IoU, AUPRC, SRG-blur, SRG-mean; Random/Center-Gaussian/CSM rows kept                                               | `run_xai_benchmark_v2.py`                                     |
| 3     | Same, **de-centred** view, with Δ(centred → de-centred) per method; Center-Gaussian should collapse                                                                                               | same                                                          |
| 4     | Sanity: cascading + independent (12 blocks), seeds, CIs; activation-only r; class sensitivity (all classes / runner-up)                                                                           | `run_sanity_v2.py`                                            |
| 5     | κ sweep on a calibration split: full-randomisation r (observed vs Prop. 2 bound), class-sensitivity r, SRG, AM-IoU; plus additive-λ curve with its closed-form prediction                         | `run_sanity_v2.py` / `run_xai_benchmark_v2.py` with `--kappa` |
| 6     | CSM-v2 validation: segmentation IoU vs Tschandl by class (v1 vs v2); structure-detector Dice/AUC on ISIC 2018 Task 2 and derm7pt; TDS AUC MEL vs NV                                               | new small script on the same modules                          |
| 7     | External A→H ablation (BCN, ISIC archive): BA, macro-AUC, MEL AUC, MEL sensitivity at the calibrated threshold with specificity, ECE, CIs                                                         | `run_external_tta.py`                                         |

Statistical reporting: Wilcoxon with Holm correction; TOST for any equivalence claim (margin stated in Methods); effect sizes with CIs. With N ≈ 4,500 almost everything will be "significant", so discuss effect sizes.

## 5.4 Positioning centring bias and border regularisation

- **Centring bias.** Do not present it as a breakthrough. Present it as a **measured confound plus a remedy**: Table 3 shows which methods survive de-centring. If Grad-CAM loses more under de-centring than EG-HAF, that is a strong, falsifiable result in your favour. If not, report it anyway; the protocol is still a contribution.
- **"Border-margin regularisation as a clinical advantage"** is only defensible with evidence. Test it: (a) per class, compare the _pure neural_ map's energy in the GT border band (dilate − erode of the Tschandl mask) for MEL vs NV. If the model itself puts more evidence on MEL borders, the prior _aligns_ with model evidence. (b) Report the overlap of EG-HAF with expert streak/network masks (ISIC 2018 Task 2) against Grad-CAM. Without (a) or (b), drop the claim. Reviewers read "turning a weakness into an advantage" as spin.
- **Shortcut-detection test** (Adebayo et al., ICLR 2022). Fine-tune head + Stage 4 for one epoch with a synthetic ink-mark patch planted in MEL training images. Then measure the share of attribution energy on the patch for each method. EG-HAF attenuates it by at most (1 − κ) (Proposition 1); additive fusion can hide it. This is a direct, quantitative answer to "does the prior mask model failures?"
- **Reader study (TMI-level).** Three or more dermatologists, 100 cases, blinded randomised panels (EG-HAF, Grad-CAM, Grad-CAM + CSM additive, random). Outcomes: plausibility Likert, forced choice, and _simulatability_ (can they predict the model's class from the map?). Report Krippendorff's α.

---

# Section 6: Actionable Step-by-Step Execution Checklist

### P0 — before any re-run (1–2 days)

- [ ] `python scripts/audit_data_integrity.py …`. If there is leakage or a cutout mismatch, retrain per 4.3 and stop treating Table 1 as valid.
- [ ] Fix the shallow-copy bug; record which epoch the existing checkpoint actually is.
- [ ] `python scripts/diagnose_gcw_layernorm.py`. This confirms or refutes Section 2.1 on your checkpoint.
- [ ] Remove all duplicated paragraphs, captions, headings, abstract and conclusion from `main.tex`. Diff the result against `Response_to_Reviewers.md`.
- [ ] Rename the "MSKCC / ViDIR" cohort. Freeze the SoG / Raw choice a priori.
- [ ] Pre-register in a dated file: TOST margin, MEL target sensitivity, κ/β selection split, primary metrics.

### P1 — calibration and methods (2–4 days)

- [ ] `scripts/calibrate_internal.py` → new Table 1.
- [ ] Calibrate CSM-v2 thresholds on ISIC 2018 Task 2 (fit half / test half) and derm7pt → Table 6.
- [ ] Select β (TCAM) and κ_max (EG-HAF) on a calibration split of ~300 HAM images _excluded_ from all reported XAI tables.

### P2 — re-run benchmarks (2–3 days of GPU time, mostly unattended)

- [ ] `scripts/run_sanity_v2.py --per_class 30 --seeds 0 1 2` → Tables 4–5.
- [ ] `scripts/run_xai_benchmark_v2.py --per_class 0` → Tables 2–3 (TOST + Holm).
- [ ] `scripts/run_external_tta.py --cohort bcn` and `--cohort archive` (full and `--per_class 60` lesion-unique) → Table 7.
- [ ] Optional: shortcut-detection experiment; second backbone (ConvNeXt-B via timm) to show the protocol generalises.

### P3 — paper regeneration (2–3 days)

- [ ] Rewrite per Section 5. Tables are generated from the CSVs only, never typed by hand.
- [ ] Update the discrepancy register to all-✓. Add a "Reproducibility" paragraph mapping every table to a script and commit hash.
- [ ] Write a new point-by-point response for each original critique: what changed, the new evidence, and where in the paper it appears.
