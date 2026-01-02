
Algorithm 2A: Train Deep Ensemble for RUL Uncertainty

Input:
    D = {(x_i, y_i)}_{i=1..N}          # training dataset
    M                                 # number of ensemble models
    base network f(x; θ)              # MLP predictor
    epochs, batch_size, optimizer

Output:
    Ensemble {f_m(x; θ_m)}_{m=1..M}
    Feature scaler parameters

Initialize:
    Fit scaler on training features
    Normalize all x_i

Procedure:
    for m = 1 to M do
        Initialize θ_m randomly (different seed)
        Train f_m by minimizing:
            (1/N) Σ_i || f_m(x_i; θ_m) − y_i ||²
        Save trained θ_m
    end for

Return ensemble models and scaler
```