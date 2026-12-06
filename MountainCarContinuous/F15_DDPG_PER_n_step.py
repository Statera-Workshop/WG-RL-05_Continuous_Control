# -*- coding: utf-8 -*-
"""F15. DDPG + PER + n-step  ·  MountainCarContinuous   (단일 파일: 다른 모듈을 import하지 않음)

계보     : DDPG  →  DDPG + PER + n-step
바뀐 것   : PER + n-step
게임     : MountainCarContinuous-v0 
실행     : python MountainCarContinuous/F15_DDPG_PER_n_step.py --seed 10          (결과: runs/DDPG_PER_n_step_MountainCarContinuous/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — DDPG + PER + n-step   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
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
"""

import argparse
import csv
import itertools
import json
import os
import random
import time
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


NAME = "DDPG_PER_n_step_MountainCarContinuous"
ENV_ID = "MountainCarContinuous-v0"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=300000, warmup=2000, hidden=256, lr_actor=0.0003,
    lr_critic=0.001, gamma=0.99, tau=0.005, batch_size=256,
    buffer_size=100000, eval_interval=10000, eval_episodes=10, ou_theta=0.15,
    ou_sigma=0.2, per_alpha=0.6, per_beta0=0.4, n_step=3,
)

# ======================================================================
# 공통 도구 (의사코드 밖): 환경, 시드, 장치, 성공 판정, 관측 인코더, 기록·판정
# ======================================================================
def make_env():
    return gym.make(ENV_ID, **ENV_KWARGS)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(prefer):
    """cuda를 요청했는데 없으면 조용히 CPU로 바꾸지 않고 멈춘다."""
    if prefer == "auto":
        prefer = "cuda" if torch.cuda.is_available() else "cpu"
    if prefer.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("device=cuda was requested but CUDA is not available")
    return torch.device(prefer)


def is_success(terminated, reward):
    """MountainCar·Acrobot·Taxi: 목표 도달 = terminated."""
    return bool(terminated)


class ObsEncoder(nn.Module):
    """연속 관측 → observation_space의 low/high로 [-1, 1] 정규화. 범위가 ±∞인 차원은 그대로 둔다."""

    def __init__(self, space):
        super().__init__()
        low = torch.as_tensor(space.low, dtype=torch.float32)
        high = torch.as_tensor(space.high, dtype=torch.float32)
        finite = torch.isfinite(low) & torch.isfinite(high)
        self.register_buffer("center", torch.where(finite, (high + low) / 2, torch.zeros_like(low)))
        self.register_buffer("scale", torch.where(finite, (high - low) / 2, torch.ones_like(low)))
        self.out_dim = int(space.shape[0])

    def forward(self, x):
        return (x.float() - self.center) / self.scale


def to_t(x, device, dtype=torch.float32):
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


class Recorder:
    """train.csv / eval.csv / summary.json / curve.png. 판정은 학습 episode 이동 평균."""

    def __init__(self, out_dir, name, seed, window=100):
        os.makedirs(out_dir, exist_ok=True)
        self.out_dir, self.name, self.seed, self.window = out_dir, name, seed, window
        self.threshold = gym.spec(ENV_ID).reward_threshold
        self.returns, self.evals = [], []
        self.solved_episode = self.solved_step = self.first_success_step = None
        self.t0 = time.time()
        self.f_train = open(os.path.join(out_dir, "train.csv"), "w", newline="", encoding="utf-8")
        self.w_train = csv.writer(self.f_train)
        self.w_train.writerow(["step", "episode", "return", "length", "success", "ma"])
        print(f"[run] {name} env={ENV_ID} {ENV_KWARGS} seed={seed} threshold={self.threshold} out={out_dir}", flush=True)

    def episode(self, step, ret, length, success):
        self.returns.append(ret)
        ep = len(self.returns) - 1
        if success and self.first_success_step is None:
            self.first_success_step = step
        ma = float(np.mean(self.returns[-self.window:])) if len(self.returns) >= self.window else None
        if ma is not None and self.threshold is not None and self.solved_episode is None and ma >= self.threshold:
            self.solved_episode, self.solved_step = ep, step
        self.w_train.writerow([step, ep, round(ret, 4), length, int(success), "" if ma is None else round(ma, 4)])
        if ep % 100 == 0:
            self.f_train.flush()
            print(f"[ep {ep}] step={step} return={ret:.2f} ma={ma} solved={self.solved_episode}", flush=True)

    def evaluate(self, act_greedy, step, n_episodes):
        env = make_env()
        rets, succ = [], 0
        for k in range(n_episodes):
            s, _ = env.reset(seed=self.seed + 10_000 + k)
            ret = 0.0
            while True:
                s, r, terminated, truncated, _ = env.step(act_greedy(s))
                ret += float(r)
                if terminated or truncated:
                    succ += int(is_success(terminated, r))
                    break
            rets.append(ret)
        self.evals.append((step, float(np.mean(rets)), succ / n_episodes))
        env.close()

    def close(self):
        self.f_train.close()
        with open(os.path.join(self.out_dir, "eval.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["step", "eval_return_mean", "eval_success_rate"])
            w.writerows(self.evals)
        r = np.asarray(self.returns, dtype=float)
        last = r[-self.window:] if len(r) else np.zeros(1)
        summary = dict(name=self.name, env=ENV_ID, env_kwargs=ENV_KWARGS, seed=self.seed, threshold=self.threshold,
                       episodes=len(r), solved=self.solved_episode is not None, solved_episode=self.solved_episode,
                       solved_step=self.solved_step, first_success_step=self.first_success_step,
                       final_mean=float(last.mean()), final_std=float(last.std()),
                       eval_last=self.evals[-1] if self.evals else None, wall_sec=round(time.time() - self.t0, 1))
        with open(os.path.join(self.out_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 2, figsize=(12, 4))
            ax[0].plot(r, alpha=0.3, label="return")
            if len(r) >= self.window:
                ax[0].plot(np.arange(self.window - 1, len(r)), np.convolve(r, np.ones(self.window) / self.window, "valid"), label="ma100")
            if self.threshold is not None:
                ax[0].axhline(self.threshold, color="k", ls="--", lw=0.8)
            ax[0].set_title(f"{self.name} seed{self.seed}")
            ax[0].legend()
            if self.evals:
                e = np.asarray(self.evals)
                ax[1].plot(e[:, 0], e[:, 1], label="greedy eval return")
                ax[1].legend()
            fig.tight_layout()
            fig.savefig(os.path.join(self.out_dir, "curve.png"), dpi=100)
            plt.close(fig)
        except Exception as ex:
            print(f"[plot] skipped: {ex}")
        print(f"[done] solved={summary['solved']} solved_episode={self.solved_episode} "
              f"final_mean={summary['final_mean']:.3f} wall={summary['wall_sec']}s", flush=True)
        print("RL_RUN_END status=ok", flush=True)


# ======================================================================
# Replay memory D  (terminated만 종료로 저장, disc = γ^k = bootstrap 할인)
# ======================================================================
class ReplayBuffer:
    def __init__(self, obs_space, act_shape, act_dtype, size, gamma, seed):
        obs_shape, obs_dtype = obs_space.shape, np.float32
        self.obs = np.zeros((size, *obs_shape), dtype=obs_dtype)
        self.next_obs = np.zeros((size, *obs_shape), dtype=obs_dtype)
        self.act = np.zeros((size, *act_shape), dtype=act_dtype)
        self.rew = np.zeros(size, dtype=np.float32)
        self.done = np.zeros(size, dtype=np.float32)
        self.disc = np.full(size, gamma, dtype=np.float32)
        self.demo = np.zeros(size, dtype=bool)
        self.max_size, self.ptr, self.size, self.n_demo = size, 0, 0, 0
        self.rng = np.random.default_rng(seed)

    def store(self, obs, act, rew, next_obs, done, disc, demo=False):
        if demo:                                  # 시연은 앞쪽 [0, n_demo)에 영구 보관
            i = self.n_demo
            self.n_demo += 1
            self.ptr = self.n_demo
        else:
            i = self.ptr
            self.ptr = self.ptr + 1 if self.ptr + 1 < self.max_size else self.n_demo
        self.obs[i], self.act[i], self.rew[i] = obs, act, rew
        self.next_obs[i], self.done[i], self.disc[i], self.demo[i] = next_obs, done, disc, demo
        self.size = min(self.size + 1, self.max_size)
        self._on_store(i)

    def _on_store(self, i):
        pass

    def _batch(self, idx):
        return dict(obs=self.obs[idx], act=self.act[idx], rew=self.rew[idx], next_obs=self.next_obs[idx],
                    done=self.done[idx], disc=self.disc[idx], demo=self.demo[idx], idx=idx,
                    weights=np.ones(len(idx), dtype=np.float32))

    def sample(self, batch_size, beta=None):
        return self._batch(self.rng.integers(0, self.size, size=batch_size))

    def __len__(self):
        return self.size


class PrioritizedReplayBuffer(ReplayBuffer):
    """비례 우선순위 P(j) = p_j^α / Σ_i p_i^α (sum/min tree). 새 transition은 p_max."""

    def __init__(self, *args, alpha=0.6, eps_prior=1e-6, eps_demo=0.0):
        super().__init__(*args)
        self.alpha, self.eps_prior, self.eps_demo, self.max_prio = alpha, eps_prior, eps_demo, 1.0
        self.tn = 1
        while self.tn < self.max_size:
            self.tn *= 2
        self.sum_tree = np.zeros(2 * self.tn)
        self.min_tree = np.full(2 * self.tn, np.inf)

    def _set(self, i, value):
        j = i + self.tn
        self.sum_tree[j] = self.min_tree[j] = value
        j //= 2
        while j >= 1:
            self.sum_tree[j] = self.sum_tree[2 * j] + self.sum_tree[2 * j + 1]
            self.min_tree[j] = min(self.min_tree[2 * j], self.min_tree[2 * j + 1])
            j //= 2

    def _on_store(self, i):
        self._set(i, self.max_prio ** self.alpha)

    def _find(self, mass):
        j = 1
        while j < self.tn:
            if mass <= self.sum_tree[2 * j]:
                j = 2 * j
            else:
                mass -= self.sum_tree[2 * j]
                j = 2 * j + 1
        return min(j - self.tn, self.size - 1)

    def sample(self, batch_size, beta=0.4):
        total = self.sum_tree[1]
        seg = total / batch_size
        idx = np.array([self._find((k + self.rng.random()) * seg) for k in range(batch_size)])
        p = self.sum_tree[idx + self.tn] / total
        p_min = self.min_tree[1] / total
        out = self._batch(idx)
        out["weights"] = ((p * self.size) ** (-beta) / (p_min * self.size) ** (-beta)).astype(np.float32)
        return out

    def update_priorities(self, idx, prios):
        prios = np.asarray(prios, dtype=np.float64) + self.eps_prior + self.eps_demo * self.demo[idx]
        for i, p in zip(idx, prios):
            self._set(int(i), float(p) ** self.alpha)
        self.max_prio = max(self.max_prio, float(prios.max()))


def pop_n_step(n_deque, n_step, gamma, flush):
    """n-step deque에서 (s_t, a_t, G_t, s_{t+k}, d_{t+k}, γ^k)를 꺼낸다.
    flush=True(episode 끝: 종료든 절단이든)면 남은 꼬리를 모두 꺼내 다음 episode와 섞이지 않게 한다."""
    def make():
        G, k = 0.0, 0
        for (_, _, r, s2, d) in n_deque:
            G += (gamma ** k) * r
            k += 1
            last_s2, last_d = s2, d
            if d or k >= n_step:
                break
        return n_deque[0][0], n_deque[0][1], G, last_s2, last_d, gamma ** k
    out = []
    if len(n_deque) >= n_step:
        out.append(make())
        n_deque.popleft()
    while flush and n_deque:
        out.append(make())
        n_deque.popleft()
    return out


# ======================================================================
# 신경망 정의 (의사코드 Input). 행동은 [-1, 1]로 학습하고 실행 때 행동 범위로 바꾼다.
# ======================================================================
class Actor(nn.Module):
    """결정적 정책 μ(s;θ) ∈ [-1, 1]."""

    def __init__(self, obs_space, act_dim, hidden):
        super().__init__()
        self.enc = ObsEncoder(obs_space)
        out = act_dim
        self.body = nn.Sequential(nn.Linear(self.enc.out_dim, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, out))

    def forward(self, x):
        return torch.tanh(self.body(self.enc(x)))


class Critic(nn.Module):
    def __init__(self, obs_space, act_dim, hidden):
        super().__init__()
        self.enc = ObsEncoder(obs_space)
        self.body = nn.Sequential(nn.Linear(self.enc.out_dim + act_dim, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x, a):
        return self.body(torch.cat([self.enc(x), a], dim=-1)).squeeze(-1)


class OUNoise:
    """Ornstein-Uhlenbeck 탐색 noise (episode마다 0으로)."""

    def __init__(self, size, theta, sigma, rng):
        self.theta, self.sigma, self.rng = theta, sigma, rng
        self.x = np.zeros(size, dtype=np.float32)

    def reset(self):
        self.x[:] = 0.0

    def sample(self):
        self.x += self.theta * (-self.x) + self.sigma * self.rng.standard_normal(self.x.shape)
        return self.x.astype(np.float32)


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = CFG
    seed_everything(seed)
    env = make_env()
    env.action_space.seed(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    act_dim = int(env.action_space.shape[0])
    low, high = env.action_space.low, env.action_space.high
    to_env = lambda a: (low + (a + 1.0) * 0.5 * (high - low)).astype(np.float32)     # [-1, 1] → 행동 범위
    from_env = lambda a: (2.0 * (np.asarray(a, np.float32) - low) / (high - low) - 1.0).astype(np.float32)
    H = cfg["hidden"]
    n_critics = 1

    # [PC] Input  : actor μ(s; θ), critic Q(s, a; φ)
    actor = Actor(env.observation_space, act_dim, H).to(device)
    critics = nn.ModuleList([Critic(env.observation_space, act_dim, H) for _ in range(n_critics)]).to(device)
    # [PC] Target : μ(s; θ_targ), Q(s, a; φ_targ),  θ_targ ← θ,  φ_targ ← φ
    actor_targ = Actor(env.observation_space, act_dim, H).to(device)
    actor_targ.load_state_dict(actor.state_dict())
    critics_targ = nn.ModuleList([Critic(env.observation_space, act_dim, H) for _ in range(n_critics)]).to(device)
    critics_targ.load_state_dict(critics.state_dict())
    # [PC] Parameters : α_θ, α_φ, τ, γ, |B|, n, α_p, β_0, ε_p
    wd = 0.0
    opt_actor = optim.Adam(actor.parameters(), lr=cfg["lr_actor"], weight_decay=wd)
    opt_critic = optim.Adam(critics.parameters(), lr=cfg["lr_critic"], weight_decay=wd)
    gamma, tau, batch_size, warmup = cfg["gamma"], cfg["tau"], cfg["batch_size"], cfg["warmup"]
    beta = cfg["per_beta0"]
    n_step = cfg["n_step"]
    # [PC] Initialize prioritized replay memory D to capacity N and an n-step deque of length n
    memory = PrioritizedReplayBuffer(env.observation_space, (act_dim,), np.float32, cfg["buffer_size"], gamma, seed,
                                     alpha=cfg["per_alpha"])
    n_deque = deque()
    # [PC] total_step ← 0,  initial_random_steps ← S
    total_step, update_cnt = 0, 0
    # [PC] trial_step ← T
    T = env.spec.max_episode_steps
    rng = np.random.default_rng(seed + 11)
    # [PC] Initialize the exploration noise process 𝒩 (Ornstein-Uhlenbeck)
    noise = OUNoise(act_dim, cfg["ou_theta"], cfg["ou_sigma"], rng)

    @torch.no_grad()
    def act_greedy(s_obs):
        return to_env(actor(to_t([s_obs], device))[0].cpu().numpy())

    next_eval = cfg["eval_interval"]
    # [PC] for episode = 1, M do
    for episode in itertools.count(1):
        if total_step >= total_steps:
            break
        # [PC] done ← False
        done, ep_return, ep_len = False, 0.0, 0
        # [PC] Reset the environment and observe s_1   (seed only at the first episode)
        s, _ = env.reset(seed=seed) if episode == 1 else env.reset()
        noise.reset()
        # [PC] for t = 1, T do   (or while not done)
        for t in range(1, T + 1):
            # [PC] if total_step < S then a random action, else a_t ← clip(μ(s_t; θ) + 𝒩_t, a_low, a_high)
            if total_step < warmup:
                a = rng.uniform(-1.0, 1.0, act_dim).astype(np.float32)
            else:
                with torch.no_grad():
                    a = actor(to_t([s], device))[0].cpu().numpy()
                    a = np.clip(a + noise.sample(), -1, 1).astype(np.float32)
            # [PC] Execute a_t in the environment
            s2, r, terminated, truncated, _ = env.step(to_env(a))
            # [PC] Observe r_t, s' and d_t   (d_t = 1 only if s' is terminal)
            d = float(terminated)
            done = terminated or truncated
            total_step += 1
            ep_return += float(r)
            ep_len += 1
            # [PC] Push into the n-step deque; store (s_t, a_t, G_t, s_{t+k}, d_{t+k}, γ^k) in D with priority p_max
            n_deque.append((s, a, float(r), s2, d))
            for (o, aa, G, o2, dd, disc) in pop_n_step(n_deque, n_step, gamma, flush=done):
                memory.store(o, aa, G, o2, dd, disc)
            # [PC] s ← s'
            s = s2
            # [PC] β ← β_0 + (1 − β_0) · min(total_step / num_steps, 1)
            beta = cfg["per_beta0"] + (1.0 - cfg["per_beta0"]) * min(total_step / total_steps, 1.0)
            # [PC] if |D| ≥ |B| and total_step > S then
            if len(memory) >= batch_size and total_step > warmup:
                # [PC] for j = 1, (number of updates) do
                for _ in range(1):
                    # [PC] Sample a minibatch B from D with P(j) ∝ p_j^α and weights w_j = (N · P(j))^(−β) / max_i w_i
                    b = memory.sample(batch_size, beta)
                    s_, a_, s2_ = to_t(b["obs"], device), to_t(b["act"], device), to_t(b["next_obs"], device)
                    r_, d_, disc_, w_ = (to_t(b[k], device) for k in ("rew", "done", "disc", "weights"))
                    # [PC] y ← G + γ^k (1 − d) Q(s_{+k}, μ(s_{+k}; θ_targ); φ_targ)
                    with torch.no_grad():
                        q_next = critics_targ[0](s2_, actor_targ(s2_))
                        y = r_ + disc_ * (1 - d_) * q_next
                    # [PC] Reset gradients dθ, dφ ← 0
                    opt_critic.zero_grad()
                    # [PC] Update the critic on (1/|B|) Σ_j w_j (Q(s_j, a_j; φ) − y_j)²
                    td_sq = sum((c(s_, a_) - y) ** 2 for c in critics)
                    (w_ * td_sq).mean().backward()
                    opt_critic.step()
                    update_cnt += 1
                    actor_q = None
                    if True:                                  # DDPG: 매 갱신마다 actor 갱신 (지연 없음)
                        # [PC] Update the actor by one gradient ascent step on (1/|B|) Σ Q(s, μ(s; θ); φ)
                        actor_q = critics[0](s_, actor(s_))
                        loss_actor = -(w_ * actor_q).mean()
                        opt_actor.zero_grad()
                        loss_actor.backward()
                        opt_actor.step()
                        # [PC] φ_targ ← τ φ + (1 − τ) φ_targ,   θ_targ ← τ θ + (1 − τ) θ_targ   (soft target update)
                        with torch.no_grad():
                            for t_p, p in zip(actor_targ.parameters(), actor.parameters()):
                                t_p.mul_(1 - tau).add_(p, alpha=tau)
                            for t_p, p in zip(critics_targ.parameters(), critics.parameters()):
                                t_p.mul_(1 - tau).add_(p, alpha=tau)
                    # [PC] p_j ← δ_j² + ε_p
                    prio = td_sq.detach()
                    memory.update_priorities(b["idx"], prio.cpu().numpy())
            if done or total_step >= total_steps:
                break
        rec.episode(total_step, ep_return, ep_len, is_success(terminated, r))
        if total_step >= next_eval:
            rec.evaluate(act_greedy, total_step, cfg["eval_episodes"])
            next_eval += cfg["eval_interval"]
    env.close()
    torch.save({"actor": actor.state_dict(), "critics": critics.state_dict()}, os.path.join(out_dir, "model.pt"))
    rec.close()


# ======================================================================
# 실행
# ======================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None, help="environment step budget (default: CFG['total_steps'])")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    out = os.path.join(args.out, NAME, f"seed{args.seed}")
    if os.path.exists(os.path.join(out, "summary.json")):
        print(f"[skip] already finished: {out}")
        print("RL_RUN_END status=skipped")
    else:
        train(args.seed, args.steps or CFG["total_steps"], out, args.device, NAME)

