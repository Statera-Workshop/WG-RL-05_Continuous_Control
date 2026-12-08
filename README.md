# WG-RL-05 Continuous_Control

> Reinforcement-learning working group (Statera-Workshop) · Book: Vol30 Ch03 · Environments: HalfCheetah, InvertedPendulum, MountainCarContinuous

DDPG, TD3 and SAC with PER and n-step combinations.

Model information in this README is generated from the working-group model list (Excel); each pseudocode block is copied from the header of its code file.

## Models

| ID | Algorithm | Parent → change | Code (one file per environment) | Status | WikiDocs | Book |
|---|---|---|---|---|---|---|
| F09 | DDPG | E04 + DPG → deterministic actor, OU noise, soft target update | [HalfCheetah](HalfCheetah/F09_DDPG.py)<br>[InvertedPendulum](InvertedPendulum/F09_DDPG.py)<br>[MountainCarContinuous](MountainCarContinuous/F09_DDPG.py) | Done | F-48, F(Gym)-03 | V30 03_01 |
| F10 | TD3 | F09 → twin critics, delayed actor, target smoothing | [HalfCheetah](HalfCheetah/F10_TD3.py)<br>[InvertedPendulum](InvertedPendulum/F10_TD3.py)<br>[MountainCarContinuous](MountainCarContinuous/F10_TD3.py) | Done | F-49, F(Gym)-04 | V30 03_02 |
| F11 | SAC (2018, value network) | F09 → stochastic policy + entropy, V/V_targ | [HalfCheetah](HalfCheetah/F11_SAC_2018.py)<br>[InvertedPendulum](InvertedPendulum/F11_SAC_2018.py)<br>[MountainCarContinuous](MountainCarContinuous/F11_SAC_2018.py) | Done | F-50.1/50.2 | V30 03_03 |
| F12 | SAC (2019) | F11 (F10) → twin Q targets, automatic temperature | [HalfCheetah](HalfCheetah/F12_SAC.py)<br>[InvertedPendulum](InvertedPendulum/F12_SAC.py)<br>[MountainCarContinuous](MountainCarContinuous/F12_SAC.py) | Done | F-50.3, F(Gym)-05 | V30 03_03 |
| F13 | DDPG + PER | F09 → prioritized replay | [MountainCarContinuous](MountainCarContinuous/F13_DDPG_PER.py) | Done |  | V30 03_05 |
| F14 | DDPG + n-step | F09 → n-step returns | [MountainCarContinuous](MountainCarContinuous/F14_DDPG_n_step.py) | Done |  | V30 03_05 |
| F15 | DDPG + PER + n-step | F09 → prioritized replay + n-step returns | [MountainCarContinuous](MountainCarContinuous/F15_DDPG_PER_n_step.py) | Done |  | V30 03_05 |

7 of 7 models have code.

## Results (report seeds 10-14)

| Run | Seeds | Solved | Mean solved episode | Final 100-episode mean | Other metrics (mean) |
|---|---|---|---|---|---|
| DDPG_HalfCheetah | 5 | 5/5 | 283 | 6629.477 | - |
| DDPG_InvertedPendulum | 5 | 0/5 | - | 18.474 | - |
| DDPG_MountainCarContinuous | 5 | 5/5 | 104 | 92.736 | - |
| DDPG_PER_MountainCarContinuous | 5 | 3/5 | 105 | 51.722 | - |
| DDPG_PER_n_step_MountainCarContinuous | 5 | 5/5 | 112 | 92.696 | - |
| DDPG_n_step_MountainCarContinuous | 5 | 5/5 | 101 | 92.809 | - |
| SAC_2018_HalfCheetah | 5 | 5/5 | 187 | 10822.652 | - |
| SAC_2018_InvertedPendulum | 5 | 5/5 | 1101 | 989.714 | - |
| SAC_2018_MountainCarContinuous | 5 | 2/5 | 346 | 19.317 | - |
| SAC_HalfCheetah | 5 | 5/5 | 160 | 10541.546 | - |
| SAC_InvertedPendulum | 5 | 5/5 | 1187 | 982.928 | - |
| SAC_MountainCarContinuous | 5 | 0/5 | - | -0.786 | - |
| TD3_HalfCheetah | 5 | 5/5 | 187 | 8986.592 | - |
| TD3_InvertedPendulum | 5 | 5/5 | 1345 | 996.170 | - |
| TD3_MountainCarContinuous | 5 | 0/5 | - | -1.020 | - |

Source: results/summary.csv; curves: results/curves/

## How to run (Windows 10, Anaconda Prompt)

```
conda activate rl
cd WG-RL-05_Continuous_Control
python <Environment>\<ID>_<Algorithm>.py --seed 10
```

Each run writes `runs/<Algorithm>_<Environment>/seed<k>/` (`summary.json`, a CSV log, `curve.png`). A finished run is skipped when started again.

## Code conventions

- One file per algorithm and environment; no imports from other project modules.
- `# [PC] ...` comments inside `train()` are the matching pseudocode lines, in pseudocode order.
- Only `terminated` ends the bootstrap target; time-limit truncation (`truncated`) bootstraps. The seed is given at the first reset only.
- Judgment: 100-episode moving average of training returns >= the Gymnasium `reward_threshold` (FrozenLake uses `is_slippery=False`).
- The files are generated from shared blocks by `tools/build_single.py` in WG-RL-13; edit the generator, not the files.

## Pseudocode

One indentation level = 4 spaces; ◀ marks a line changed relative to the parent algorithm.

### F09 DDPG

Parent: E04 + DPG · Change: deterministic actor, OU noise, soft target update

```text
Input  : actor μ(s; θ), critic Q(s, a; φ)
Target : μ(s; θ_targ), Q(s, a; φ_targ),  θ_targ ← θ,  φ_targ ← φ
Parameters : actor learning rate α_θ, critic learning rate α_φ, τ, γ, |B|
Initialize replay memory D to capacity N
total_step ← 0,  initial_random_steps ← S
trial_step ← T
Initialize the exploration noise process 𝒩 (Ornstein-Uhlenbeck)
for episode = 1, M do
    done ← False
    Reset the environment and observe s_1   (seed only at the first episode)
    for t = 1, T do   (or while not done)
        if total_step < S then a random action, else a_t ← clip(μ(s_t; θ) + 𝒩_t, a_low, a_high)
        Execute a_t in the environment
        Observe r_t, s' and d_t   (d_t = 1 only if s' is terminal)
        Store (s_t, a_t, r_t, s', d_t) in D
        s ← s'
        if |D| ≥ |B| and total_step > S then
            for j = 1, (number of updates) do
                Sample a random minibatch B = {(s, a, r, s', d)} from D
                y ← r + γ (1 − d) Q(s', μ(s'; θ_targ); φ_targ)
                Reset gradients dθ, dφ ← 0
                Update the critic by one gradient descent step on (1/|B|) Σ (Q(s, a; φ) − y)²
                Update the actor by one gradient ascent step on (1/|B|) Σ Q(s, μ(s; θ); φ)
                φ_targ ← τ φ + (1 − τ) φ_targ,   θ_targ ← τ θ + (1 − τ) θ_targ   (soft target update)
            end for
        end if
    end for
end for
```

### F10 TD3

Parent: F09 · Change: twin critics, delayed actor, target smoothing

```text
Input  : actor μ(s; θ), critics Q_1(s, a; φ_1), Q_2(s, a; φ_2)   ◀
Target : μ(s; θ_targ), Q_i(s, a; φ_targ,i),  θ_targ ← θ,  φ_targ,i ← φ_i   ◀
Parameters : α_θ, α_φ, τ, γ, |B|, target noise σ, noise clip c, policy_update_freq d   ◀
Initialize replay memory D to capacity N
total_step ← 0,  initial_random_steps ← S
trial_step ← T
Exploration noise ε ~ N(0, σ_explore)   (Gaussian)   ◀
for episode = 1, M do
    done ← False
    Reset the environment and observe s_1   (seed only at the first episode)
    for t = 1, T do   (or while not done)
        if total_step < S then a random action, else a_t ← clip(μ(s_t; θ) + ε, a_low, a_high)   ◀
        Execute a_t in the environment
        Observe r_t, s' and d_t   (d_t = 1 only if s' is terminal)
        Store (s_t, a_t, r_t, s', d_t) in D
        s ← s'
        if |D| ≥ |B| and total_step > S then
            for j = 1, (number of updates) do
                Sample a random minibatch B = {(s, a, r, s', d)} from D
                ã ← clip(μ(s'; θ_targ) + clip(ε, −c, c), a_low, a_high),   y ← r + γ (1 − d) min_i Q_i(s', ã; φ_targ,i)   ◀
                Reset gradients dθ, dφ_1, dφ_2 ← 0   ◀
                Update both critics on (1/|B|) Σ (Q_i(s, a; φ_i) − y)²,  i = 1, 2   ◀
                if total_step mod d = 0 then   ◀
                    Update the actor by one gradient ascent step on (1/|B|) Σ Q_1(s, μ(s; θ); φ_1)   ◀
                    φ_targ,i ← τ φ_i + (1 − τ) φ_targ,i,   θ_targ ← τ θ + (1 − τ) θ_targ   ◀
                end if   ◀
            end for
        end if
    end for
end for
```

### F11 SAC (2018, value network)

Parent: F09 · Change: stochastic policy + entropy, V/V_targ

```text
Input  : stochastic policy π(a | s; θ), critics Q_1(s, a; φ_1), Q_2(s, a; φ_2), state value V(s; ψ)   ◀
Target : V(s; ψ_targ),  ψ_targ ← ψ   (no actor or Q targets)   ◀
Parameters : α_θ, α_φ, α_ψ, τ, γ, |B|, fixed temperature α   ◀
Initialize replay memory D to capacity N
total_step ← 0,  initial_random_steps ← S
trial_step ← T
for episode = 1, M do
    done ← False
    Reset the environment and observe s_1   (seed only at the first episode)
    for t = 1, T do   (or while not done)
        if total_step < S then a random action, else sample a_t ~ π(· | s_t; θ)   ◀
        Execute a_t in the environment
        Observe r_t, s' and d_t   (d_t = 1 only if s' is terminal)
        Store (s_t, a_t, r_t, s', d_t) in D
        s ← s'
        if |D| ≥ |B| and total_step > S then
            for j = 1, (number of updates) do
                Sample a random minibatch B = {(s, a, r, s', d)} from D
                y_q ← r + γ (1 − d) V(s'; ψ_targ),   y_v ← min_i Q_i(s, ã) − α log π(ã | s; θ),  ã ~ π(· | s; θ)   ◀
                Reset gradients dθ, dφ ← 0
                Update Q_1, Q_2 on (Q_i(s, a) − y_q)²  and  V on (V(s; ψ) − y_v)²   ◀
                Update the actor on (1/|B|) Σ [α log π(ã | s; θ) − Q_1(s, ã)]   ◀
                ψ_targ ← τ ψ + (1 − τ) ψ_targ   (soft target update)   ◀
            end for
        end if
    end for
end for
```

### F12 SAC (2019)

Parent: F11 (F10) · Change: twin Q targets, automatic temperature

```text
Input  : stochastic policy π(a | s; θ),  a = tanh(u),  u ~ N(μ_θ(s), σ_θ(s));  critics Q_1, Q_2   ◀
Target : Q_i(s, a; φ_targ,i),  φ_targ,i ← φ_i   (no actor target)   ◀
Parameters : α_θ, α_φ, τ, γ, |B|, temperature α = exp(log α) (learned), H_target = −|A|, d   ◀
Initialize replay memory D to capacity N
total_step ← 0,  initial_random_steps ← S
trial_step ← T
for episode = 1, M do
    done ← False
    Reset the environment and observe s_1   (seed only at the first episode)
    for t = 1, T do   (or while not done)
        if total_step < S then a random action, else sample a_t ~ π(· | s_t; θ)   ◀
        Execute a_t in the environment
        Observe r_t, s' and d_t   (d_t = 1 only if s' is terminal)
        Store (s_t, a_t, r_t, s', d_t) in D
        s ← s'
        if |D| ≥ |B| and total_step > S then
            for j = 1, (number of updates) do
                Sample a random minibatch B = {(s, a, r, s', d)} from D
                ã' ~ π(· | s'; θ),   y ← r + γ (1 − d) [min_i Q_i(s', ã'; φ_targ,i) − α log π(ã' | s'; θ)]   ◀
                Reset gradients dθ, dφ_1, dφ_2 ← 0   ◀
                Update both critics on (1/|B|) Σ (Q_i(s, a; φ_i) − y)²,  i = 1, 2   ◀
                if total_step mod d = 0 then   ◀
                    Update the actor on (1/|B|) Σ [α log π(ã | s; θ) − min_i Q_i(s, ã; φ_i)],  ã ~ π(· | s; θ)   ◀
                    Update the temperature on − log α · (log π(ã | s) + H_target)   ◀
                    φ_targ,i ← τ φ_i + (1 − τ) φ_targ,i   (critics only)   ◀
                end if   ◀
            end for
        end if
    end for
end for
```

### F13 DDPG + PER

Parent: F09 · Change: prioritized replay

```text
Input  : actor μ(s; θ), critic Q(s, a; φ)
Target : μ(s; θ_targ), Q(s, a; φ_targ),  θ_targ ← θ,  φ_targ ← φ
Parameters : α_θ, α_φ, τ, γ, |B|, α_p, β_0, ε_p   ◀
Initialize prioritized replay memory D to capacity N (sum tree),  p_max ← 1   ◀
total_step ← 0,  initial_random_steps ← S
trial_step ← T
Initialize the exploration noise process 𝒩 (Ornstein-Uhlenbeck)
for episode = 1, M do
    done ← False
    Reset the environment and observe s_1   (seed only at the first episode)
    for t = 1, T do   (or while not done)
        if total_step < S then a random action, else a_t ← clip(μ(s_t; θ) + 𝒩_t, a_low, a_high)
        Execute a_t in the environment
        Observe r_t, s' and d_t   (d_t = 1 only if s' is terminal)
        Store (s_t, a_t, r_t, s', d_t) in D with priority p_max   ◀
        s ← s'
        β ← β_0 + (1 − β_0) · min(total_step / num_steps, 1)   ◀
        if |D| ≥ |B| and total_step > S then
            for j = 1, (number of updates) do
                Sample a minibatch B from D with P(j) ∝ p_j^α and weights w_j = (N · P(j))^(−β) / max_i w_i   ◀
                y ← r + γ (1 − d) Q(s', μ(s'; θ_targ); φ_targ)
                Reset gradients dθ, dφ ← 0
                Update the critic on (1/|B|) Σ_j w_j (Q(s_j, a_j; φ) − y_j)²   ◀
                Update the actor by one gradient ascent step on (1/|B|) Σ Q(s, μ(s; θ); φ)
                φ_targ ← τ φ + (1 − τ) φ_targ,   θ_targ ← τ θ + (1 − τ) θ_targ   (soft target update)
                p_j ← δ_j² + ε_p   ◀
            end for
        end if
    end for
end for
```

### F14 DDPG + n-step

Parent: F09 · Change: n-step returns

```text
Input  : actor μ(s; θ), critic Q(s, a; φ)
Target : μ(s; θ_targ), Q(s, a; φ_targ),  θ_targ ← θ,  φ_targ ← φ
Parameters : α_θ, α_φ, τ, γ, |B|, n   ◀
Initialize replay memory D to capacity N and an n-step deque of length n   ◀
total_step ← 0,  initial_random_steps ← S
trial_step ← T
Initialize the exploration noise process 𝒩 (Ornstein-Uhlenbeck)
for episode = 1, M do
    done ← False
    Reset the environment and observe s_1   (seed only at the first episode)
    for t = 1, T do   (or while not done)
        if total_step < S then a random action, else a_t ← clip(μ(s_t; θ) + 𝒩_t, a_low, a_high)
        Execute a_t in the environment
        Observe r_t, s' and d_t   (d_t = 1 only if s' is terminal)
        Push into the n-step deque; store (s_t, a_t, G_t, s_{t+k}, d_{t+k}, γ^k) in D   (flush at episode end)   ◀
        s ← s'
        if |D| ≥ |B| and total_step > S then
            for j = 1, (number of updates) do
                Sample a random minibatch B = {(s, a, r, s', d)} from D
                y ← G + γ^k (1 − d) Q(s_{+k}, μ(s_{+k}; θ_targ); φ_targ)   ◀
                Reset gradients dθ, dφ ← 0
                Update the critic by one gradient descent step on (1/|B|) Σ (Q(s, a; φ) − y)²
                Update the actor by one gradient ascent step on (1/|B|) Σ Q(s, μ(s; θ); φ)
                φ_targ ← τ φ + (1 − τ) φ_targ,   θ_targ ← τ θ + (1 − τ) θ_targ   (soft target update)
            end for
        end if
    end for
end for
```

### F15 DDPG + PER + n-step

Parent: F09 · Change: prioritized replay + n-step returns

```text
Input  : actor μ(s; θ), critic Q(s, a; φ)
Target : μ(s; θ_targ), Q(s, a; φ_targ),  θ_targ ← θ,  φ_targ ← φ
Parameters : α_θ, α_φ, τ, γ, |B|, n, α_p, β_0, ε_p   ◀
Initialize prioritized replay memory D to capacity N and an n-step deque of length n   ◀
total_step ← 0,  initial_random_steps ← S
trial_step ← T
Initialize the exploration noise process 𝒩 (Ornstein-Uhlenbeck)
for episode = 1, M do
    done ← False
    Reset the environment and observe s_1   (seed only at the first episode)
    for t = 1, T do   (or while not done)
        if total_step < S then a random action, else a_t ← clip(μ(s_t; θ) + 𝒩_t, a_low, a_high)
        Execute a_t in the environment
        Observe r_t, s' and d_t   (d_t = 1 only if s' is terminal)
        Push into the n-step deque; store (s_t, a_t, G_t, s_{t+k}, d_{t+k}, γ^k) in D with priority p_max   ◀
        s ← s'
        β ← β_0 + (1 − β_0) · min(total_step / num_steps, 1)   ◀
        if |D| ≥ |B| and total_step > S then
            for j = 1, (number of updates) do
                Sample a minibatch B from D with P(j) ∝ p_j^α and weights w_j = (N · P(j))^(−β) / max_i w_i   ◀
                y ← G + γ^k (1 − d) Q(s_{+k}, μ(s_{+k}; θ_targ); φ_targ)   ◀
                Reset gradients dθ, dφ ← 0
                Update the critic on (1/|B|) Σ_j w_j (Q(s_j, a_j; φ) − y_j)²   ◀
                Update the actor by one gradient ascent step on (1/|B|) Σ Q(s, μ(s; θ); φ)
                φ_targ ← τ φ + (1 − τ) φ_targ,   θ_targ ← τ θ + (1 − τ) θ_targ   (soft target update)
                p_j ← δ_j² + ε_p   ◀
            end for
        end if
    end for
end for
```

## Sources

- Table of contents: WikiDocs 7888 (Deep Learning Bible, reinforcement learning)
- Model list: RL_Model_List.xlsx

## License

MIT (see LICENSE).
