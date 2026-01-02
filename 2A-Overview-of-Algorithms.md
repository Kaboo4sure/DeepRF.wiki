This section presents the core algorithms used in this project, organized to reflect the full modeling and decision-making pipeline for safe predictive maintenance under uncertainty.

The algorithms are intentionally ordered from data-driven health modeling, through risk-aware environment dynamics, to constrained reinforcement learning for control. Together, they describe how raw sensor data is transformed into uncertainty estimates, how safety risk is embedded into the environment, and how a learning agent optimizes maintenance decisions while respecting safety constraints.

Specifically:

Algorithms 2 and 3 define the uncertainty modeling layer, where a deep ensemble is trained to estimate Remaining Useful Life (RUL) along with predictive uncertainty and risk.

Algorithm 4 defines the constrained Markov Decision Process (CMDP) environment, showing how degradation dynamics, maintenance actions, rewards, and safety costs are generated at each time step.

Algorithm 5 describes a baseline constrained policy optimization method (PPO-Lagrangian) used for comparison.

Algorithm 6 (introduced later) presents the primary contribution of this work: a discrete SAC-Lagrangian agent that directly optimizes long-term reward while enforcing probabilistic safety constraints.

All algorithms are provided in pseudocode form, closely aligned with their corresponding implementations, and are intended to be read together as a complete system rather than in isolation.