 PPO-Lagrangian for Safe Policy Optimization
```
Input:
    CMDP environment (returns r_t, c_t)
    Policy π(a|s; θ)
    Value network V(s; φ)
    Cost value network V_c(s; ψ)
    Cost limit C_limit
    Learning rates α_θ, α_φ, α_ψ, α_λ
    PPO clip parameter ε
    Discount factor γ
    GAE parameter λ_GAE

Output:
    Safe policy π(a|s; θ)

Initialize:
    θ, φ, ψ randomly
    Lagrange multiplier λ ≥ 0

Procedure:
    for iteration k = 1 to K do
        Collect trajectories using π_θ
        Store (s_t, a_t, r_t, c_t, log π_θ(a_t|s_t))

        Compute advantages:
            A_r ← GAE(r_t, V_φ, γ, λ_GAE)
            A_c ← GAE(c_t, V_c, γ, λ_GAE)

        Combined advantage:
            A ← A_r − λ · A_c

        PPO policy update:
            Maximize
            E[min(ρ_t A,
                  clip(ρ_t, 1−ε, 1+ε) A)]
            where ρ_t = π_θ(a_t|s_t) / π_old(a_t|s_t)

        Value updates:
            φ ← argmin E[(V_φ(s_t) − R_t)²]
            ψ ← argmin E[(V_c(s_t) − C_t)²]

        Dual update:
            λ ← max(0, λ + α_λ (J_c − C_limit))
    end for

Return π(a|s; θ)
```