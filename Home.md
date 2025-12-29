Welcome to Safe and Uncertainty-Aware Deep Reinforcement Learning for Predictive Maintenance
Table of Contents

Purpose and Motivation

Research Objectives

Problem Formulation

System Architecture Overview

Data Strategy

Uncertainty Modeling

Risk Quantification

Reinforcement Learning Formulation

Environment Design

Training Methodology

Evaluation and Testing Plan

Expected Contributions

Reproducibility and Project Structure

Purpose and Motivation

Predictive Maintenance (PdM) aims to optimize maintenance decisions by anticipating equipment degradation and failure. Traditional PdM approaches often rely on supervised Remaining Useful Life (RUL) prediction models that provide point estimates but fail to account for uncertainty and operational risk.

In real industrial settings, maintenance decisions must be:

Uncertainty-aware (sensor noise, model uncertainty, unknown operating conditions)

Risk-sensitive (avoiding catastrophic failures)

Sequential and adaptive (decisions over time)

This research proposes a Safe and Uncertainty-Aware Deep Reinforcement Learning (DRL) framework that explicitly integrates:

Probabilistic RUL estimation

Risk quantification

Safety-constrained policy optimization

Research Objectives

The primary objectives of this research are:

Quantify uncertainty in RUL prediction using probabilistic learning models.

Quantify operational risk based on predicted failure likelihood.

Incorporate uncertainty and risk directly into RL state and constraints.

Learn maintenance policies that balance cost, availability, and safety.

Provide a reproducible and extensible framework suitable for industrial PdM applications.

Problem Formulation

We model predictive maintenance as a Constrained Markov Decision Process (CMDP).

State
𝑠
𝑡
=
[
sensors
𝑡
,
 
load
𝑡
,
 
𝜇
𝑅
𝑈
𝐿
,
𝑡
,
 
𝜎
𝑅
𝑈
𝐿
,
𝑡
]
s
t
	​

=[sensors
t
	​

, load
t
	​

, μ
RUL,t
	​

, σ
RUL,t
	​

]

Where:

sensors_t: noisy health indicators

load_t: operating regime

μ_RUL,t: predicted mean RUL

σ_RUL,t: predicted uncertainty in RUL

Action Space

Discrete maintenance actions:

0: Do nothing

1: Inspect

2: Minor repair

3: Replace

Reward Function

The reward is defined as negative operational cost:

𝑟
𝑡
=
−
(
𝐶
𝑜
𝑝
𝑒
𝑟
𝑎
𝑡
𝑒
+
𝐶
𝑎
𝑐
𝑡
𝑖
𝑜
𝑛
+
𝐶
𝑓
𝑎
𝑖
𝑙
𝑢
𝑟
𝑒
⋅
1
𝑓
𝑎
𝑖
𝑙
𝑢
𝑟
𝑒
)
r
t
	​

=−(C
operate
	​

+C
action
	​

+C
failure
	​

⋅1
failure
	​

)
Constraint (Safety / Risk)

A constraint cost captures failure risk:

𝑐
𝑡
=
𝑝
𝑢
𝑛
𝑠
𝑎
𝑓
𝑒
,
𝑡
c
t
	​

=p
unsafe,t
	​


The policy must satisfy:

𝐸
[
∑
𝑡
𝑐
𝑡
]
≤
𝐶
𝑙
𝑖
𝑚
𝑖
𝑡
E[
t
∑
	​

c
t
	​

]≤C
limit
	​

System Architecture Overview
+---------------------+
|  Degradation Model  |
+----------+----------+
           |
           v
+---------------------+
|  Sensor Simulation  |
+----------+----------+
           |
           v
+-----------------------------+
|  RUL Ensemble Predictor     |
|  (PyTorch Deep Ensemble)    |
+----------+------------------+
           |
           v
+-----------------------------+
|  State Augmentation         |
|  [sensors, load, μ, σ]      |
+----------+------------------+
           |
           v
+-----------------------------+
|  Safe RL Agent (PPO)        |
|  Reward + Constraint        |
+----------+------------------+
           |
           v
+-----------------------------+
|  Maintenance Decision       |
+-----------------------------+

Data Strategy
1. Simulated Data (Primary Training)

A turbofan-like degradation simulator generates:

Latent degradation trajectory

Noisy sensor observations

Ground-truth RUL

This allows:

Controlled uncertainty

Large-scale RL training

Repeatable experiments

2. Real Benchmark Data (Validation)

NASA C-MAPSS dataset is used to:

Validate RUL prediction quality

Compare uncertainty behavior

Ensure research credibility

Uncertainty Modeling
Why Uncertainty?

Point predictions are insufficient for maintenance decisions. Uncertainty enables:

Risk-aware decision making

Conservative behavior under ambiguity

Safer policies

Method: Deep Ensemble (PyTorch)

We train an ensemble of neural networks:

𝑅
𝑈
𝐿
^
(
𝑚
)
(
𝑠
)
,
𝑚
=
1
,
…
,
𝑀
RUL
^
(m)
(s),m=1,…,M

Mean and uncertainty:

𝜇
𝑅
𝑈
𝐿
=
1
𝑀
∑
𝑚
𝑅
𝑈
𝐿
^
(
𝑚
)
μ
RUL
	​

=
M
1
	​

m
∑
	​

RUL
^
(m)
𝜎
𝑅
𝑈
𝐿
=
1
𝑀
∑
𝑚
(
𝑅
𝑈
𝐿
^
(
𝑚
)
−
𝜇
𝑅
𝑈
𝐿
)
2
σ
RUL
	​

=
M
1
	​

m
∑
	​

(
RUL
^
(m)
−μ
RUL
	​

)
2
	​


This captures epistemic uncertainty, scalable to large datasets.

Risk Quantification

Risk is defined as the probability of unsafe operation:

𝑝
𝑢
𝑛
𝑠
𝑎
𝑓
𝑒
=
𝑃
(
𝑅
𝑈
𝐿
<
𝑅
𝑈
𝐿
𝑚
𝑖
𝑛
)
p
unsafe
	​

=P(RUL<RUL
min
	​

)

Estimated empirically from ensemble predictions:

𝑝
𝑢
𝑛
𝑠
𝑎
𝑓
𝑒
≈
1
𝑀
∑
𝑚
=
1
𝑀
1
[
𝑅
𝑈
𝐿
^
(
𝑚
)
<
𝑅
𝑈
𝐿
𝑚
𝑖
𝑛
]
p
unsafe
	​

≈
M
1
	​

m=1
∑
M
	​

1[
RUL
^
(m)
<RUL
min
	​

]

This value is:

Continuous

Differentiable in expectation

Directly usable as a CMDP constraint cost

Reinforcement Learning Formulation

We use PPO with Lagrangian relaxation.

Objective
max
⁡
𝜋
𝐸
𝜋
[
∑
𝑡
𝑟
𝑡
]
π
max
	​

E
π
	​

[
t
∑
	​

r
t
	​

]
Subject to:
𝐸
𝜋
[
∑
𝑡
𝑐
𝑡
]
≤
𝐶
𝑙
𝑖
𝑚
𝑖
𝑡
E
π
	​

[
t
∑
	​

c
t
	​

]≤C
limit
	​

Lagrangian Form:
𝐿
(
𝜋
,
𝜆
)
=
𝐸
[
∑
𝑡
(
𝑟
𝑡
−
𝜆
𝑐
𝑡
)
]
+
𝜆
𝐶
𝑙
𝑖
𝑚
𝑖
𝑡
L(π,λ)=E[
t
∑
	​

(r
t
	​

−λc
t
	​

)]+λC
limit
	​


Where:

𝜆
λ is updated via dual ascent

Ensures adaptive risk control

Environment Design

The Gymnasium environment includes:

Latent degradation dynamics

Sensor noise

Action-dependent state transitions

Real-time uncertainty inference

Risk-aware feedback

Observation vector:

[s1, s2, s3, s4, load, μ_RUL, σ_RUL]


Info dictionary includes:

{
  "p_unsafe": float,
  "constraint_cost": float,
  "x_true": float,
  "failed": bool
}

Training Methodology

Generate simulated degradation episodes

Train ensemble RUL predictor

Integrate uncertainty into RL state

Train PPO-Lagrangian agent

Adjust λ to enforce safety constraint

Evaluate learned policies

Evaluation and Testing Plan
Performance Metrics

Average cumulative reward (cost efficiency)

Failure rate

Mean constraint cost

λ convergence behavior

Risk Metrics

Probability of unsafe operation

Constraint violation rate

Cost vs risk trade-off

Baselines

Reactive maintenance

Threshold-based RUL policy

RL without uncertainty

RL without safety constraints

Expected Contributions

A unified framework for uncertainty-aware and safe PdM

A scalable risk quantification method for RL

A reproducible CMDP environment for PdM research

Empirical insights into uncertainty-driven maintenance policies

Reproducibility and Project Structure
pdm_safe_rl/
├── src/
│   ├── data/
│   │   ├── train_ensemble_sim.py
│   │   └── predict_rul_ensemble.py
│   ├── env/
│   │   ├── maintenance_env.py
│   │   └── test_env.py
│   └── rl/
│       └── train_ppo_lagrangian.py
├── models/
│   └── ensemble_rul_sim/
├── runs/
├── docs/
└── README.md

Summary

This research establishes a principled pathway from uncertainty modeling → risk quantification → safe reinforcement learning for predictive maintenance. By embedding probabilistic reasoning directly into the RL loop, the framework moves beyond accuracy-focused PdM toward trustworthy, deployable decision-making systems.
