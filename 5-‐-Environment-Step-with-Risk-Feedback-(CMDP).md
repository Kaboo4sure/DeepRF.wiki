
Environment Step with Risk Feedback (CMDP)

```
Input:
    Current degradation state x_t
    Action a_t ∈ {do_nothing, inspect, minor_repair, replace}
    Degradation dynamics
    Cost parameters
    Ensemble model
    RUL_min

Output:
    Next state s_{t+1}
    Reward r_t
    Constraint cost c_t = p_unsafe,t
    Done flag

Procedure:
    if a_t == minor_repair then
        x_t ← max(0, x_t − δ)
    end if

    if a_t == replace then
        x_t ← 0
    end if

    Propagate degradation:
        x_{t+1} ← x_t + drift(load) + process_noise

    Generate observations:
        sensors_{t+1} ← g(x_{t+1}, load, noise)

    Compute ensemble outputs:
        (μ_RUL, σ_RUL, p_unsafe) ← EnsemblePredict(sensors_{t+1})

    Form next state:
        s_{t+1} ← [sensors_{t+1}, load, μ_RUL, σ_RUL]

    Compute reward:
        r_t ← −(C_operate + C_action(a_t)
                + C_failure · 𝟙[x_{t+1} ≥ x_fail])

    Set constraint cost:
        c_t ← p_unsafe

    done ← (x_{t+1} ≥ x_fail) or (t == max_steps)

Return (s_{t+1}, r_t, c_t, done)
```