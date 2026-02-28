# Mathematical Formulation of ADDE

## 1. Feature Space
For a user $u$ at time window $t$:
- Session frequency $F_t = N_t$
- Gap volatility $V_t = \text{Var}(\Delta \tau)$, where $\Delta \tau$ is the inter-session time.
- Scroll acceleration $A_t = \frac{\Delta v}{\Delta t}$
- Night engagement ratio $N_t = \frac{1}{N_t} \sum_{i=1}^{N_t} I(\text{session}_i \text{ is night})$
- Behavioral entropy $H_t = -\sum p(h) \log p(h)$
- Reinforcement Intensity $I_t$: Support of loop rule (e.g., `watch_reel` $\rightarrow$ `watch_reel`) derived via FP-Growth.

## 2. Archetype Clustering (Gaussian Mixture Model)
We model the distribution of aggregated user features $X$ as a mixture of $K$ Gaussians representing probabilistic behavioral archetypes:
$$P(X_u) = \sum_{k=1}^K \pi_k \mathcal{N}(X_u | \mu_k, \Sigma_k)$$
where $\pi_k$ is the prior probability of archetype $k$. We use Expecation-Maximization to infer $P(k|X_u)$, providing a "soft" cluster assignment crucial for capturing psychological states that possess overlapping symptomatology.

## 3. Hierarchical Bayesian Hidden Markov Model
Let $Z_t \in \{1, 2, 3, 4\}$ denote the discrete hidden psychological states:
1: Healthy Engagement
2: Reinforcement Phase
3: Compulsive Formation
4: Addictive Drift

### Prior Definition
We establish a global transition matrix $A$, parameterized by empirical population data. For personalization, the user-specific transition matrix $A_u$ acts as a random variable drawn from a Dirichlet distribution:
$$A_u \sim \text{Dirichlet}(A \cdot \alpha + N_{transitions\_observed})$$
This prior ensures that users with sparse data default to population momentum, while users exhibiting localized rapid drift dynamically override the prior.

### Inference
State estimation is achieved via the Forward-Backward algorithm, outputting the posterior state probability:
$$\gamma_t(i) = P(Z_t = i | X_{1:T}) = \frac{\alpha_t(i)\beta_t(i)}{\sum_j \alpha_t(j)\beta_t(j)}$$

Viterbi decoding extracts the Maximum A Posteriori (MAP) trajectory of drift state:
$$Z^*_{1:T} = \text{argmax}_{Z} P(Z_{1:T}, X_{1:T} | \Theta)$$

## 4. Drift Acceleration Metric
Detecting momentum is more critical than static probability for early intervention.
- **First-order acceleration**: $\Delta P_u(t) = P(Z_t \in \{3,4\} | X_{1:t}) - P(Z_{t-1} \in \{3,4\} | X_{1:t-1})$
- **Second-order acceleration**: $\Delta^2 P_u(t) = \Delta P_u(t) - \Delta P_u(t-1)$

This formulation acts akin to a physical kinematic system, predicting incoming addictive locking well before the absolute condition probability $P \ge 0.5$ is strictly breached.

## 5. Explainable Risk Ensemble
Risk of entering state 4 is evaluated via an AdaBoost combination of weak learners taking $[X_u, \gamma, \Delta P_u, \text{Archetype Probs}]$ as input. It emits a unified continuous risk score bounded $[0, 1]$. SHAP values provide additive mathematical feature attributions back to the specific UI event (e.g. `scroll_acceleration` $+0.15$ risk).
