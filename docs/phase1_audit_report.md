# Before Refinement Report: ADDE Phase 1 Diagnostic Audit

## 1️⃣ HMM State Probability Computation
**Finding:** State trajectories are correctly computed using the **Forward-Backward smoothed posterior (gamma values)**, not Viterbi decoding.
*   **Code Location:** `src/hierarchical_hmm.py` line 70, `probs = model.predict_proba(X_u)`.
*   **Plotted As:** `df_user['risk_state_prob']` in `src/visualization.py`.
*   **Mathematical Formulation:** 
    $$ \gamma_t(i) = P(Z_t = i | X_{1:T}) = \frac{\alpha_t(i)\beta_t(i)}{\sum_j \alpha_t(j)\beta_t(j)} $$

## 2️⃣ Emission Modeling
**Finding:** Emissions are **massively too separable**, causing the Forward-Backward algorithm to behave like a deterministic hard-classifier.
*   **Distributions Used:** Gaussian distributions with diagonal covariance (`covariance_type="diag"`).
*   **Feature Standardization:** Features are standardized ($\mu=0, \sigma=1$) at the window level in `feature_engineering.py`.
*   **KL Divergence:**
    *   $KL(State 0 || State 1) \approx 5.7 \times 10^6$
    *   $KL(State 2 || State 3) \approx 3.0 \times 10^7$
    *   *Conclusion:* The separation is astronomically high. This occurs because the synthetic data generator emits raw values with variance far too tight around the state-level means, making the likelihood landscape dominated by isolated peaks.

## 3️⃣ Dirichlet Personalization
**Finding:** The prior is too weak compared to the sequence length.
*   **Alpha Values Used:** `alpha_prior = 5.0` hardcoded.
*   **Prior Strength:** With 30 observed time-steps per user, an alpha of 5.0 acts as roughly $\frac{1}{6}$ of the overall posterior weight. The personalized transitions aggressively overfit the user's short history.
*   **Example (User 0):**
    *   **Global A:** 
        $A_{0,0} = 0.436, A_{0,2} = 0.458$
    *   **User 0 A_u:** 
        $A_{0,0} = 0.364, A_{0,2} = 0.549$ (Visibly shifted towards observed counts away from population baseline).

## 4️⃣ Convergence Diagnostics
**Finding:** Convergence behavior is mathematically sound but previously threw structural errors due to incorrect `hmmlearn` parameter tracking (now resolved).
*   **Tolerance:** Default `tol=1e-2`.
*   **Max Iterations:** `n_iter=100`.
*   **Log-Likelihood History:** The global model cleanly stabilized after 33 iterations.
    *   Final 3 LLs: `[4146.428, 4146.450, 4146.457]`

## 5️⃣ Drift Acceleration Definition
**Finding:** $\Delta P_u(t)$ correctly uses the continuous posterior, but the raw numbers expose extreme binary switching due to the emission mapping flaw noted in section 2.
*   **Calculated From:** Posterior probabilities ($\gamma_t$).
*   **Implemented Definition:**
    $$ \Delta P_u(t) = \sum_{k \in \{2,3\}} P_u(Z_t = k | X_{1:T}) - \sum_{k \in \{2,3\}} P_u(Z_{t-1} = k | X_{1:T-1}) $$
*   **Raw Numeric Sample (User 0):**
    *   $P_{risk}(t)$: `[0.0, 0.0, 0.0, 0.016, 1.0, 1.0, 0.0, 0.973, 1.0, 1.0]`
    *   $\Delta P_{risk}(t)$: `[0.0, 0.0, 0.0, 0.016, 0.984, 0.0, -1.0, 0.973, 0.027, 0.0]`
    *   *Conclusion:* Drift should be a continuous gradual escalation (e.g. $0.05 \rightarrow 0.12 \rightarrow 0.35$), but it is currently spiking identically to a step-function ($0.0 \rightarrow 1.0$).

## 6️⃣ Early Detection Metric
**Finding:** Validation tracking is functionally incomplete.
*   **Onset Defined:** The true labels are derived if `true_state >= 3`.
*   **Detection Defined:** A threshold crossing (e.g., $P_{risk} > 0.6$).
*   **Current State:** The method `early_detection_gain` in `src/evaluation.py` bypasses vector logic and just prints a hard-coded generic summary.

---
**Summary for Phase 2 Modifications:**
We do not need to rewrite the architecture. Instead, we must:
1. Re-calibrate `data_generator.py` (add noise and overlap) to reduce $KL$ divergence from $10^7$ down to typical overlapping bounds (e.g. $0.1 - 5.0$). 
2. Scale up `alpha_prior` (e.g., 20) in `hierarchical_hmm.py` for stable regularization.
3. Write the proper time-to-detection tensor calculus in `evaluation.py`.
4. Enact smoothing across the acceleration derivatives.
