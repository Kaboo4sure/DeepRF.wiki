Compute Uncertainty and Risk from Ensemble
```
Input:
    Ensemble {f_m}_{m=1..M}
    State features x_t
    RUL_min

Output:
    μ_RUL,t          # mean predicted RUL
    σ_RUL,t          # prediction uncertainty
    p_unsafe,t       # risk estimate

Procedure:
    for m = 1 to M do
        y_m ← f_m(x_t)
    end for

    μ_RUL,t ← (1/M) Σ_m y_m
    σ_RUL,t ← sqrt( (1/M) Σ_m (y_m − μ_RUL,t)² )
    p_unsafe,t ← (1/M) Σ_m 𝟙[y_m < RUL_min]

Return (μ_RUL,t, σ_RUL,t, p_unsafe,t)
```