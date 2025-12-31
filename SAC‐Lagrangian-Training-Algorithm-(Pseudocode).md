
Initialize policy πθ, Q-networks Qφ1, Qφ2
Initialize target networks Q̄φ1, Q̄φ2
Initialize replay buffer D
Initialize Lagrange multiplier λ ≥ 0

for episode = 1 to N do
    reset environment
    observe initial state s0

    for t = 0 to T do
        sample action at ~ πθ(at | st)
        execute action at
        observe rt, ct = p_unsafe(t), st+1
        store (st, at, rt, ct, st+1) in D

        if |D| > batch_size then
            sample minibatch from D

            # Critic update (reward)
            y_r = r + γ (min(Q̄1, Q̄2) + α H(π))

            # Critic update (cost)
            y_c = c + γ C̄

            update Qφ1, Qφ2 using y_r − λ y_c

            # Actor update
            update πθ to maximize:
                E[Qφ(s,a) − λ C(s,a) + α H(π)]

            # Dual update
            λ ← max(0, λ + αλ (Ĵ_c − d))

            # Target networks
            soft-update Q̄ ← τQ + (1−τ)Q̄
        end if
    end for
end for
