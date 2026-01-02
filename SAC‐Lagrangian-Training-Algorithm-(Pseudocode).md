Initialize policy pi_theta
Initialize Q-networks Q_phi1, Q_phi2
Initialize target networks Qbar_phi1, Qbar_phi2
Initialize replay buffer D
Initialize Lagrange multiplier lambda >= 0

for episode = 1 to N do
    Reset environment
    Observe initial state s0

    for t = 0 to T do
        Sample action_hook a_t ~ pi_theta(a_t | s_t)
        Execute action a_t
        Observe:
            reward r_t
            cost c_t = p_unsafe(t)
            next state s_{t+1}

        Store transition (s_t, a_t, r_t, c_t, s_{t+1}) in replay buffer D

        if |D| > batch_size then
            Sample minibatch from D

            # Critic update (reward)
            y_r = r + gamma * (min(Qbar_phi1, Qbar_phi2) + alpha * H(pi))

            # Critic update (cost)
            y_c = c + gamma * C_bar

            Update Q_phi1, Q_phi2 using:
                (y_r - lambda * y_c)

            # Actor update
            Update pi_theta to maximize:
                E[ Q_phi(s, a)
                   - lambda * C(s, a)
                   + alpha * H(pi) ]

            # Dual (Lagrange multiplier) update
            lambda = max(0, lambda + alpha_lambda * (Jc_hat - d))

            # Target network update
            Qbar = tau * Q + (1 - tau) * Qbar
        end if
    end for
end for
