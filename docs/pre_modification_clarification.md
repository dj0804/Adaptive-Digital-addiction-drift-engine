# Pre-Modification Clarification Sheet: ADDE Synthetic Generator

Before applying the Phase 2 modifications, the following diagnostic details map the current behavior of the synthetic data engine.

## A. State Generation Logic

**Generation Order:** Hidden states are generated **first** via a true Markov process, and then behavioral features are sampled **conditionally** on those states. 

**Code Reference (`src/data_generator.py`):**
1. **Markov State Generation:**
```python
    def _simulate_user_states(self, profile):
        A = self._generate_transition_matrix(profile)
        states = [1] # Always start healthy
        for _ in range(self.t_windows - 1):
            curr_state = states[-1]
            next_state = np.random.choice(self.states, p=A[curr_state-1])
            states.append(next_state)
        return states
```
2. **Conditional Emission Simulation:**
```python
    for t_idx, state in enumerate(states):
        params = self.emission_params[state]
        # Number of sessions in this day based on state
        n_sessions = int(np.clip(np.random.normal(params['freq_mean'], params['freq_std']), 1, 100))
        # ... conditional generation of scroll_velocity and actions ...
```
The design is structurally sound for HMM modeling, as it follows the true generative assumption of $X_t \sim P(X | Z_t)$.

## B. Emission Parameterization

Below are the numerical definitions for the conditionally generated variables `session_frequency` and `scroll_velocity`.

| State | $\mu_{freq}$ | $\sigma_{freq}$ | $\mu_{scroll}$ | $\sigma_{scroll}$ (derived) |
| --- | --- | --- | --- | --- |
| 1. Healthy | 3 | 1 | 10 | 2.0 ($10 \times 0.2$) |
| 2. Reinforcement | 8 | 2 | 20 | 4.0 ($20 \times 0.2$) |
| 3. Compulsive | 15 | 3 | 35 | 7.0 ($35 \times 0.2$) |
| 4. Addictive | 25 | 5 | 55 | 11.0 ($55 \times 0.2$) |

**Pairwise Standardized Mean Distance for `session_frequency`:**
$$ d_{ij} = \frac{|\mu_i - \mu_j|}{\sqrt{\sigma_i^2 + \sigma_j^2}} $$
*   $d_{12} = \frac{|3 - 8|}{\sqrt{1^2 + 2^2}} = \frac{5}{2.236} = 2.236$
*   $d_{23} = \frac{|8 - 15|}{\sqrt{2^2 + 3^2}} = \frac{7}{3.605} = 1.94$
*   $d_{34} = \frac{|15 - 25|}{\sqrt{3^2 + 5^2}} = \frac{10}{5.830} = 1.71$
*   $d_{14} = \frac{|3 - 25|}{\sqrt{1^2 + 5^2}} = \frac{22}{\sqrt{26}} = 4.31$

While $d_{ij}$ is relatively reasonable for raw numbers, because multiple dimensions combined scale the log-likelihood (and because sample sizes inflate precision), the aggregate multivariate distance creates the massive $10^7$ KL divergence identified in Phase 1. 

## C. Temporal Dependence

**Finding:** The features currently DO NOT contain temporal inertia (AR(1) behavior). They reset independently at each time step.

Every time window generates `n_sessions` and `scroll_velocity` strictly from the normal distribution of the current state:
```python
n_sessions = int(np.clip(np.random.normal(params['freq_mean'], params['freq_std']), 1, 100))
```
There is no $X_t = \rho X_{t-1} + \epsilon_t$ structure implemented yet. This is why the HMM posteriors snap immediately $0 \rightarrow 1$ without realistic psychological momentum smoothing the observable features.

## D. Noise Structure

**Finding:** Additive state-agnostic noise is **NOT** included.

*   The noise is heteroscedastic across states (e.g., standard deviation grows from 1 to 5 for frequency depending on the state).
*   However, there is no underlying baseline variance $\eta \sim \mathcal{N}(0, \sigma^2_{global})$ representing generic human unpredictability across all features. Every variance is tightly bound to its hidden state.

---
**Conclusion:** We must proceed to Step 2 to add AR(1) autoregression to features, inject state-agnostic stochastic noise, and deliberately overlap the emission parameters to reduce multivariate KL distance.
