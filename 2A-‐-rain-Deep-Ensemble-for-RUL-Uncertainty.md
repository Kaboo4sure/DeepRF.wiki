Algorithm 1: Train Deep Ensemble for RUL Uncertainty
```
Input:
    D = {(x_i, y_i)} for i = 1..N        # training dataset (features, true RUL)
    M                                 # number of ensemble models
    base_network f(x; theta)           # MLP predictor
    epochs, batch_size, optimizer

Output:
    Ensemble {f_m(x; theta_m)} for m = 1..M
    Feature scaler parameters

Procedure:
    Fit scaler on training features
    Scale all x_i using fitted scaler

    for m = 1 to M do
        Initialize parameters theta_m with different random seed
        Train f_m on D by minimizing MSE loss:
            (1/N) * sum_i || f_m(x_i; theta_m) - y_i ||^2
        Save trained parameters theta_m
    end for

    Return ensemble models and scaler
```