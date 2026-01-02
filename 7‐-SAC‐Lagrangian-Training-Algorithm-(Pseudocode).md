SAC‐Lagrangian Training Algorithm (Pseudocode)
```text
Initialize policy πθ
Initialize Q-networks Qφ1, Qφ2
Initialize target networks Q̄φ1, Q̄φ2
Initialize replay buffer D
Initialize Lagrange multiplier λ ≥ 0

for episode = 1 to N do
    Reset environment
    Observe initial state s₀

    for t = 0 to T do
        Sample action aₜ ~ πθ(aₜ | sₜ)
        Execute action aₜ
        Observe:
            reward rₜ
            cost cₜ = p_unsafe(t)
            next state sₜ₊₁

        Store transition (sₜ, aₜ, rₜ, cₜ, sₜ₊₁) in replay buffer D

        if |D| > batch_size then
            Sample minibatch from D

            # Critic update (reward)
            yᵣ = r + γ · (min(Q̄φ1, Q̄φ2) + α · H(π))

            # Critic update (cost)
            y𝚌 = c + γ · C̄

            Update Qφ1, Qφ2 using:
                (yᵣ − λ · y𝚌)

            # Actor update
            Update πθ to maximize:
                E[ Qφ(s, a)
                  − λ · C(s, a)
                  + α · H(π) ]

            # Dual (Lagrange multiplier) update
            λ ← max(0, λ + α_λ · (Ĵ𝚌 − d))

            # Target network update
            Q̄ ← τ · Q + (1 − τ) · Q̄
        end if
    end for
end for
```