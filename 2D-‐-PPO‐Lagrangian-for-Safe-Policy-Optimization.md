Algorithm 4: PPO-Lagrangian for Safe Policy Optimization
```
Input:
    CMDP environment returning reward r_t and cost c_t
    Policy pi(a | s; theta)
    Value network V(s; phi)
    Cost value network V_c(s; psi)
    Cost limit C_limit
    Learning rates alpha_theta, alpha_phi, alpha_psi, alpha_lambda
    PPO clip parameter epsilon
    Discount factor gamma
    GAE parameter lambda_GAE

Output:
    Safe policy pi(a | s; theta)

Initialize:
    Policy parameters theta
    Value parameters phi
    Cost value parameters psi
    Lagrange multiplier lambda >= 0

Procedure:
    for iteration k = 1 to K do
        Collect trajectories using current policy pi_theta
        Store (s_t, a_t, r_t, c_t, log_pi_t)

        Compute reward advantages A_r using GAE
        Compute cost advantages A_c using GAE

        Form combined advantage:
            A = A_r - lambda * A_c

        PPO policy update:
            Maximize E[ min(rho_t * A,
                            clip(rho_t, 1-epsilon, 1+epsilon) * A) ]
            where rho_t = pi_theta(a_t | s_t) / pi_old(a_t | s_t)

        Update value networks:
            phi = argmin E[(V(s_t) - R_t)^2]
            psi = argmin E[(V_c(s_t) - C_t)^2]

        Update Lagrange multiplier:
            lambda = max(0, lambda + alpha_lambda * (J_c - C_limit))
    end for

    Return pi(a | s; theta)

```
