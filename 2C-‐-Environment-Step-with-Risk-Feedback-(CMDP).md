Algorithm 2C: Environment Step with Risk Feedback (CMDP)
```
Input:
    Current degradation state x_t
    Action a_t in {do_nothing, inspect, minor_repair, replace}
    Degradation dynamics parameters
    Cost parameters (operation, action, failure)
    Ensemble model and RUL_min threshold

Output:
    Next state s_t_plus_1
    Reward r_t
    Constraint cost c_t = p_unsafe_t
    Done flag

Procedure:
    Apply maintenance action:
        if a_t == minor_repair:
            x_t = max(0, x_t - delta)
        if a_t == replace:
            x_t = 0

    Propagate degradation:
        x_t_plus_1 = x_t + drift(load) + process_noise

    Generate sensor observations:
        sensors_t_plus_1 = g(x_t_plus_1, load, noise)

    Compute ensemble predictions:
        (mu_RUL, sigma_RUL, p_unsafe) = EnsemblePredict(sensors_t_plus_1, load)

    Form next state:
        s_t_plus_1 = [sensors_t_plus_1, load, mu_RUL, sigma_RUL]

    Compute reward:
        r_t = - (C_operate + C_action(a_t)
                 + C_failure * indicator(x_t_plus_1 >= x_fail))

    Set constraint cost:
        c_t = p_unsafe

    done = (x_t_plus_1 >= x_fail) or (t == max_steps)

    Return (s_t_plus_1, r_t, c_t, done)
```

