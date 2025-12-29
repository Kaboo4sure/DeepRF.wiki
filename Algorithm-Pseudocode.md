# ✅ Algorithm Pseudocode


## Algorithm 1 — Train Deep Ensemble for RUL Uncertainty
Input:
D = {(x_i, y_i)} i=1..N # training dataset (features, true RUL)
M # number of ensemble models
base_network f(·; θ) # MLP predictor
epochs, batch_size, optimizer

Output:
Ensemble {f_m(·; θ_m)} m=1..M
Scaler / normalization params

Procedure:

Fit scaler on training features; scale all x_i

For m = 1..M do:
a. Initialize θ_m randomly (different random seed)
b. Train f_m on D using MSE loss:
minimize (1/N) Σ_i || f_m(x_i; θ_m) - y_i ||^2
c. Save trained θ_m

Return saved ensemble models and scaler


---

## Algorithm 2 — Compute Uncertainty and Risk from Ensemble
Input:
Ensemble {f_m} m=1..M
State features x_t (sensors + load)
RUL_min

Output:
μ_RUL,t # mean predicted RUL
σ_RUL,t # uncertainty (std of predictions)
p_unsafe,t # risk estimate

Procedure:

For m = 1..M:
y_m ← f_m(x_t)

μ_RUL,t ← (1/M) Σ_m y_m

σ_RUL,t ← sqrt( (1/M) Σ_m (y_m - μ_RUL,t)^2 )

p_unsafe,t ← (1/M) Σ_m 𝟙[ y_m < RUL_min ]

Return (μ_RUL,t, σ_RUL,t, p_unsafe,t)


---

## Algorithm 3 — Environment Step with Risk Feedback (CMDP)
Input:
Current latent degradation x_t
Action a_t ∈ {do_nothing, inspect, minor_repair, replace}
Degradation dynamics params
Costs (operate, action, failure penalty)
Ensemble model + risk threshold RUL_min

Output:
Next state s_{t+1}
Reward r_t
Constraint cost c_t = p_unsafe,t
done flag

Procedure:

Apply maintenance action:
if a_t == minor_repair: x_t ← max(0, x_t - δ)
if a_t == replace: x_t ← 0
(inspect may only add cost; optional uncertainty reduction later)

Propagate degradation:
x_{t+1} ← x_t + drift(load) + process_noise

Generate sensor observations from x_{t+1}:
sensors_{t+1} ← g(x_{t+1}, load, noise)

Compute ensemble outputs:
(μ_RUL, σ_RUL, p_unsafe) ← EnsemblePredict(sensors_{t+1}, load)

Form observation:
s_{t+1} ← [sensors_{t+1}, load, μ_RUL, σ_RUL]

Compute reward:
r_t ← -(C_operate + C_action(a_t) + C_failure * 𝟙[x_{t+1} ≥ x_fail])

Set constraint cost:
c_t ← p_unsafe

done ← (x_{t+1} ≥ x_fail) or (t == max_steps)

Return (s_{t+1}, r_t, c_t, done)


---

## Algorithm 4 — PPO-Lagrangian for Safe Policy Optimization
Input:
CMDP environment (returns reward r_t and cost c_t)
Policy π(a|s; θ)
Value network V(s; φ)
Cost value network V_c(s; ψ)
Cost limit C_limit
Learning rates α_θ, α_φ, α_ψ, α_λ
PPO clipping parameter ε
Discount γ, GAE parameter λ_GAE

Output:
Safe policy π(a|s; θ)

Initialize:
θ, φ, ψ randomly
Lagrange multiplier λ ≥ 0

Repeat for each iteration k = 1..K:

Collect trajectories using current policy π_θ:
store (s_t, a_t, r_t, c_t, logπ_θ(a_t|s_t))

Compute returns and advantages:
A_r ← GAE( rewards r_t, V_φ, γ, λ_GAE )
A_c ← GAE( costs c_t, V_c, γ, λ_GAE )

Form combined advantage:
A ← A_r - λ * A_c

PPO policy update:
maximize clipped objective:
L(θ) = E[ min( ρ_t A, clip(ρ_t,1-ε,1+ε) A ) ]
where ρ_t = π_θ(a_t|s_t) / π_θ_old(a_t|s_t)

Update value functions:
φ ← argmin E[(V_φ(s_t) - R_t)^2]
ψ ← argmin E[(V_c(s_t) - C_t)^2]

Update Lagrange multiplier (dual ascent):
λ ← max(0, λ + α_λ (J_c - C_limit))
where J_c is average episodic cost
Return π(a|s; θ)