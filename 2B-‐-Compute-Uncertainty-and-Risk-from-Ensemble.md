Algorithm 2B: Compute Uncertainty and Risk from Ensemble
```
Input:
    Ensemble {f_m} for m = 1..M
    State features x_t (sensor readings + load)
    RUL_min                          # minimum acceptable RUL

Output:
    mu_RUL_t                         # mean predicted RUL
    sigma_RUL_t                      # uncertainty (standard deviation)
    p_unsafe_t                       # probability of unsafe operation

Procedure:
    for m = 1 to M do
        y_m = f_m(x_t)
    end for

    mu_RUL_t = (1/M) * sum_m y_m
    sigma_RUL_t = sqrt( (1/M) * sum_m (y_m - mu_RUL_t)^2 )

    p_unsafe_t = (1/M) * sum_m indicator(y_m < RUL_min)

    Return (mu_RUL_t, sigma_RUL_t, p_unsafe_t)
```