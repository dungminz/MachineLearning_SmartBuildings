"""Two-Stage Residual RL Trainer (Expert Critic Warm-Start + Residual PPO).

Stage 1 (Imitation / Value Warm-Start):
  Rolls out Zonal v17 across multiple buildings & weather strips to collect
  expert trajectories and pre-trains the permutation-invariant Critic V(s).
  This prevents noisy early PPO updates from degrading the strong Zonal baseline.

Stage 2 (Residual PPO Fine-Tuning):
  Fine-tunes entity-centric residual actors (ZoneNet, AhuNet, WaterNet) with
  zero-initialized output layers so step 0 == Zonal v17.
  Exports pure-NumPy weights to `residual_weights.npz` for evaluate.py & Kaggle.

Run synthetic verification:
  python train_residual_rl.py --synthetic --epochs 3

Run on starter-kit scenarios:
  python train_residual_rl.py --epochs 20 --steps-per-ep 2016 --out residual_weights.npz
"""

import argparse
import math
import os
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from residual_rl_policy import (
    AHU_FEAT_DIM,
    WATER_FEAT_DIM,
    ZONE_FEAT_DIM,
    ResidualRLPolicy,
)


# ------------------------------------------------------------------ Network
class EntityResidualActorCritic(nn.Module):
    """Variable-size building Actor-Critic (shared weights per zone & AHU)."""

    def __init__(self, hidden_z: int = 32, hidden_a: int = 32, hidden_w: int = 16):
        super().__init__()
        # Actors (exact same architecture as pure-NumPy inference in ResidualRLPolicy)
        self.z_fc1 = nn.Linear(ZONE_FEAT_DIM, hidden_z)
        self.z_fc2 = nn.Linear(hidden_z, 2)

        self.a_fc1 = nn.Linear(AHU_FEAT_DIM, hidden_a)
        self.a_fc2 = nn.Linear(hidden_a, 3)

        self.w_fc1 = nn.Linear(WATER_FEAT_DIM, hidden_w)
        self.w_fc2 = nn.Linear(hidden_w, 2)

        # Zero-init output heads => initial residual == 0 (exact Zonal v17!)
        for head in (self.z_fc2, self.a_fc2, self.w_fc2):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

        # Learnable log-stds (start small for gentle exploration around Zonal)
        self.log_std_z = nn.Parameter(torch.full((2,), -1.8))
        self.log_std_a = nn.Parameter(torch.full((3,), -1.8))
        self.log_std_w = nn.Parameter(torch.full((2,), -1.8))

        # Permutation-invariant Critic: DeepSets mean+max pool over zones & AHUs
        self.v_z_enc = nn.Linear(ZONE_FEAT_DIM, 32)
        self.v_a_enc = nn.Linear(AHU_FEAT_DIM, 32)
        self.v_head = nn.Sequential(
            nn.Linear(32 * 2 + 32 + WATER_FEAT_DIM, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def actor_means(self, zf: torch.Tensor, af: torch.Tensor, wf: torch.Tensor):
        mu_z = torch.tanh(self.z_fc2(torch.tanh(self.z_fc1(zf))))
        mu_a = torch.tanh(self.a_fc2(torch.tanh(self.a_fc1(af))))
        mu_w = torch.tanh(self.w_fc2(torch.tanh(self.w_fc1(wf))))
        return mu_z, mu_a, mu_w

    def value(self, zf: torch.Tensor, af: torch.Tensor, wf: torch.Tensor) -> torch.Tensor:
        hz = torch.tanh(self.v_z_enc(zf))
        z_mean = hz.mean(dim=0)
        z_max = hz.max(dim=0).values
        ha = torch.tanh(self.v_a_enc(af))
        a_mean = ha.mean(dim=0)
        feat = torch.cat([z_mean, z_max, a_mean, wf], dim=-1)
        return self.v_head(feat).squeeze(-1)

    def sample_and_eval(
        self,
        zf: torch.Tensor,
        af: torch.Tensor,
        wf: torch.Tensor,
        zm: torch.Tensor,
        am: torch.Tensor,
        wm: torch.Tensor,
        actions: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ):
        mu_z, mu_a, mu_w = self.actor_means(zf, af, wf)
        std_z = torch.exp(torch.clamp(self.log_std_z, -3.5, -0.5))
        std_a = torch.exp(torch.clamp(self.log_std_a, -3.5, -0.5))
        std_w = torch.exp(torch.clamp(self.log_std_w, -3.5, -0.5))

        dist_z = torch.distributions.Normal(mu_z, std_z)
        dist_a = torch.distributions.Normal(mu_a, std_a)
        dist_w = torch.distributions.Normal(mu_w, std_w)

        if actions is None:
            az = torch.clamp(dist_z.rsample(), -1.0, 1.0)
            aa = torch.clamp(dist_a.rsample(), -1.0, 1.0)
            aw = torch.clamp(dist_w.rsample(), -1.0, 1.0)
        else:
            az, aa, aw = actions

        # Mask inactive actuators out of log_prob & entropy
        lp_z = (dist_z.log_prob(az).sum(dim=-1) * zm).sum()
        lp_a = (dist_a.log_prob(aa).sum(dim=-1) * am).sum()
        lp_w = (dist_w.log_prob(aw).sum(dim=-1) * wm[0]).sum()
        n_active = torch.clamp(zm.sum() + am.sum() + wm.sum(), min=1.0)
        log_prob = (lp_z + lp_a + lp_w) / n_active

        ent_z = (dist_z.entropy().sum(dim=-1) * zm).sum()
        ent_a = (dist_a.entropy().sum(dim=-1) * am).sum()
        ent_w = (dist_w.entropy().sum(dim=-1) * wm[0]).sum()
        entropy = (ent_z + ent_a + ent_w) / n_active

        l2_reg = (
            ((mu_z ** 2).sum(dim=-1) * zm).sum()
            + ((mu_a ** 2).sum(dim=-1) * am).sum()
            + ((mu_w ** 2).sum(dim=-1) * wm[0]).sum()
        ) / n_active

        val = self.value(zf, af, wf)
        return (az, aa, aw), log_prob, entropy, val, l2_reg

    def export_numpy_weights(self, path: str) -> None:
        """Save actor weights to .npz for zero-dependency NumPy inference."""
        np.savez(
            path,
            z_w1=self.z_fc1.weight.detach().cpu().numpy().astype(np.float32),
            z_b1=self.z_fc1.bias.detach().cpu().numpy().astype(np.float32),
            z_w2=self.z_fc2.weight.detach().cpu().numpy().astype(np.float32),
            z_b2=self.z_fc2.bias.detach().cpu().numpy().astype(np.float32),
            a_w1=self.a_fc1.weight.detach().cpu().numpy().astype(np.float32),
            a_b1=self.a_fc1.bias.detach().cpu().numpy().astype(np.float32),
            a_w2=self.a_fc2.weight.detach().cpu().numpy().astype(np.float32),
            a_b2=self.a_fc2.bias.detach().cpu().numpy().astype(np.float32),
            w_w1=self.w_fc1.weight.detach().cpu().numpy().astype(np.float32),
            w_b1=self.w_fc1.bias.detach().cpu().numpy().astype(np.float32),
            w_w2=self.w_fc2.weight.detach().cpu().numpy().astype(np.float32),
            w_b2=self.w_fc2.bias.detach().cpu().numpy().astype(np.float32),
        )


# --------------------------------------------------------- Environment Hook
class SyntheticBuildingEnv:
    """Fast synthetic HVAC env for smoke-testing variable K/V generalization."""

    def __init__(self, n_ahu: int = 2, zones_per_ahu: int = 6, oat_base: float = 270.0):
        self.n_ahu = n_ahu
        self.nz = n_ahu * zones_per_ahu
        self.oat_base = oat_base
        obs_names, assign, zai = [], {}, {}
        cont_idx = 0
        temp_idx, press_idx, recirc_idx = [], [], []
        for a in range(n_ahu):
            temp_idx.append(cont_idx); cont_idx += 1
            press_idx.append(cont_idx); cont_idx += 1
            recirc_idx.append(cont_idx); cont_idx += 1
        water_idx = [cont_idx]; cont_idx += 1
        press_idx.append(cont_idx); cont_idx += 1

        for a in range(n_ahu):
            ahu_key = f"ahu_{a+1}"
            assign[ahu_key] = []
            obs_names.append(f"ahs_ahu_{a+1}_supply_air_flowrate_sensor")
            for r in range(zones_per_ahu):
                zid = a * zones_per_ahu + r + 1
                assign[ahu_key].append(f"room_{zid}")
                vav = f"VAV_{zid}"
                obs_names.append(f"{vav}_zone_air_temperature_sensor")
                obs_names.append(f"{vav}_supply_air_flowrate_setpoint")
                zai[vav] = {
                    "supply_air_damper_percentage_command": cont_idx,
                    "reheat_valve_percentage_command": cont_idx + 1,
                }
                cont_idx += 2

        obs_names += [
            "ahs_ahu_1_outside_air_temperature_sensor",
            "hws_supply_water_temperature_sensor",
            "comfort_mode_now",
            "num_occupants",
            "hod_sin_000", "hod_cos_000", "dow_sin_000", "dow_cos_000",
        ]
        self.obs_names = obs_names
        self.idx = {n: i for i, n in enumerate(obs_names)}
        self.meta = {
            "n_continuous_action": cont_idx,
            "n_discrete_action": n_ahu + 1,
            "observation_field_names": obs_names,
            "observation_normalization_metadata": {
                "zone_air_temperature_sensor": {"sample_mean": 295.0, "sample_std": 5.0}
            },
            "comfort_temp_window": (294.15, 297.15),
            "eco_temp_window": (288.15, 303.15),
            "morning_start_hour": 7.0,
            "evening_start_hour": 19.0,
            "temp_indices": temp_idx,
            "pressure_indices": press_idx,
            "recirculation_indices": recirc_idx,
            "water_indices": water_idx,
            "ahu_zone_assignments": assign,
            "zone_action_indices": zai,
        }
        self.action_spec = None
        self.temps = np.full(self.nz, 295.0)
        self.step_count = 0

    def reset(self) -> np.ndarray:
        self.temps = np.full(self.nz, 294.5)
        self.step_count = 0
        return self._make_obs()

    def _make_obs(self) -> np.ndarray:
        hour = (self.step_count * 5 / 60.0) % 24.0
        day = int((self.step_count * 5 / 60.0) // 24.0) % 7
        cm = 1.0 if (day < 5 and 7.0 <= hour < 19.0) else 0.0
        occ = 15.0 if (cm > 0.5 and hour < 17.0) else 0.0
        obs = np.zeros(len(self.obs_names), dtype=np.float64)
        for a in range(self.n_ahu):
            obs[self.idx[f"ahs_ahu_{a+1}_supply_air_flowrate_sensor"]] = 3.0
        for z in range(self.nz):
            obs[self.idx[f"VAV_{z+1}_zone_air_temperature_sensor"]] = (self.temps[z] - 295.0) / 5.0
            obs[self.idx[f"VAV_{z+1}_supply_air_flowrate_setpoint"]] = 1.2
        obs[self.idx["ahs_ahu_1_outside_air_temperature_sensor"]] = (
            self.oat_base + 5.0 * math.sin(2.0 * math.pi * hour / 24.0)
        )
        obs[self.idx["hws_supply_water_temperature_sensor"]] = 340.0
        obs[self.idx["comfort_mode_now"]] = cm
        obs[self.idx["num_occupants"]] = occ
        obs[self.idx["hod_sin_000"]] = math.sin(2.0 * math.pi * hour / 24.0)
        obs[self.idx["hod_cos_000"]] = math.cos(2.0 * math.pi * hour / 24.0)
        obs[self.idx["dow_sin_000"]] = math.sin(2.0 * math.pi * day / 7.0)
        obs[self.idx["dow_cos_000"]] = math.cos(2.0 * math.pi * day / 7.0)
        return obs

    def step(self, action: dict[str, np.ndarray]) -> tuple[np.ndarray, float, bool]:
        cont = action["continuous_action"]
        disc = action["discrete_action"]
        hour = (self.step_count * 5 / 60.0) % 24.0
        day = int((self.step_count * 5 / 60.0) // 24.0) % 7
        cm = day < 5 and 7.0 <= hour < 19.0
        oat = self.oat_base + 5.0 * math.sin(2.0 * math.pi * hour / 24.0)
        # Simplified thermal dynamics + energy/comfort reward
        energy_cost = 0.0
        for a in range(self.n_ahu):
            if disc[a] > 0:
                energy_cost += 0.02 * (0.5 + 0.5 * float(cont[self.meta["pressure_indices"][a]]))
        for z in range(self.nz):
            vav = f"VAV_{z+1}"
            d_cmd = 0.5 * (float(cont[self.meta["zone_action_indices"][vav]["supply_air_damper_percentage_command"]]) + 1.0)
            r_cmd = 0.5 * (float(cont[self.meta["zone_action_indices"][vav]["reheat_valve_percentage_command"]]) + 1.0)
            a = z // (self.nz // self.n_ahu)
            if disc[a] > 0:
                q_net = d_cmd * (r_cmd * 1.4 - 0.6)
                energy_cost += 0.005 * d_cmd * r_cmd
            else:
                q_net = 0.0
            self.temps[z] += 0.04 * (oat - self.temps[z]) + 0.6 * q_net + (0.05 if cm else 0.0)
        lo, hi = (294.15, 297.15) if cm else (288.15, 303.15)
        viol = np.maximum(0.0, lo - self.temps) + np.maximum(0.0, self.temps - hi)
        reward = -(0.12 * float(np.mean(viol)) + energy_cost)
        self.step_count += 1
        return self._make_obs(), reward, False


def load_starter_kit_env(building: str, weather: str) -> Any:
    """Adapter for the Kaggle Smart Buildings 2026 starter-kit simulator.

    Inspects `smart_buildings.evaluate` / `run_environment` to load a scenario.
    If your starter-kit version uses a different loader name, plug it in here.
    """
    from smart_buildings import evaluate as sb_eval  # type: ignore

    for fn_name in ("load_environment", "make_env", "create_environment"):
        if hasattr(sb_eval, fn_name):
            return getattr(sb_eval, fn_name)(building, weather)
    raise RuntimeError(
        "Update `load_starter_kit_env()` in train_residual_rl.py with the env "
        "loader function from `smart_buildings/evaluate.py`."
    )


# ------------------------------------------------------- Rollout & PPO Step
def collect_trajectory(
    env: Any,
    model: EntityResidualActorCritic,
    steps: int,
    use_residual: bool = True,
    device: str = "cpu",
) -> tuple[list[dict[str, Any]], float]:
    """Run one episode on `env`; if `use_residual=False`, runs pure Zonal v17."""
    obs = env.reset()
    if hasattr(obs, "observation"):  # tf_agents TimeStep compatibility
        obs = obs.observation
    policy = ResidualRLPolicy(env.meta, env.action_spec, weights_path=None)

    traj = []
    total_r = 0.0
    model.eval()
    for _ in range(steps):
        base_act = policy.base.get_action(obs)
        zf, af, wf, masks = policy.extract_features(obs, base_act)

        zf_t = torch.from_numpy(zf).to(device)
        af_t = torch.from_numpy(af).to(device)
        wf_t = torch.from_numpy(wf).to(device)
        zm_t = torch.from_numpy(masks["zone_mask"]).to(device)
        am_t = torch.from_numpy(masks["ahu_mask"]).to(device)
        wm_t = torch.from_numpy(masks["water_mask"]).to(device)

        with torch.no_grad():
            if use_residual:
                (az, aa, aw), lp, _, val, _ = model.sample_and_eval(
                    zf_t, af_t, wf_t, zm_t, am_t, wm_t
                )
                act = policy.apply_residual(
                    base_act,
                    az.cpu().numpy(),
                    aa.cpu().numpy(),
                    aw.cpu().numpy(),
                    masks,
                )
            else:
                val = model.value(zf_t, af_t, wf_t)
                az = torch.zeros((zf.shape[0], 2), device=device)
                aa = torch.zeros((af.shape[0], 3), device=device)
                aw = torch.zeros((2,), device=device)
                lp = torch.tensor(0.0, device=device)
                act = base_act

        step_out = env.step(act)
        if len(step_out) == 3:
            next_obs, r, done = step_out
        else:  # Gymnasium 5-tuple or TimeStep
            next_obs, r, done = step_out[0], float(step_out[1]), bool(step_out[2])

        traj.append(
            dict(
                zf=zf, af=af, wf=wf,
                zm=masks["zone_mask"], am=masks["ahu_mask"], wm=masks["water_mask"],
                az=az.cpu().numpy(), aa=aa.cpu().numpy(), aw=aw.cpu().numpy(),
                log_prob=float(lp.item()),
                val=float(val.item()),
                r=float(r),
                done=bool(done),
            )
        )
        total_r += float(r)
        obs = next_obs
        if done:
            break
    return traj, total_r


def compute_gae(traj: list[dict[str, Any]], gamma: float = 0.99, lam: float = 0.95):
    gae = 0.0
    next_v = 0.0
    for tr in reversed(traj):
        delta = tr["r"] + gamma * next_v * (1.0 - float(tr["done"])) - tr["val"]
        gae = delta + gamma * lam * (1.0 - float(tr["done"])) * gae
        tr["adv"] = gae
        tr["ret"] = gae + tr["val"]
        next_v = tr["val"]


def train(args: argparse.Namespace) -> None:
    device = "cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu"
    model = EntityResidualActorCritic().to(device)

    if args.synthetic:
        envs = [
            SyntheticBuildingEnv(n_ahu=2, zones_per_ahu=6, oat_base=265.0),
            SyntheticBuildingEnv(n_ahu=3, zones_per_ahu=8, oat_base=305.0),
        ]
    else:
        envs = [load_starter_kit_env("building_train_1", "fairbanks_1")]

    # ---------------- Stage 1: Expert Trajectory Collection & Critic Warm-Start
    print("[Stage 1] Collecting Zonal v17 expert trajectories for Critic warm-start...")
    expert_data = []
    base_returns = []
    for env in envs:
        traj, ret = collect_trajectory(env, model, steps=args.steps_per_ep, use_residual=False, device=device)
        compute_gae(traj)
        expert_data.extend(traj)
        base_returns.append(ret)
    print(f"[Stage 1] Zonal v17 baseline mean return: {np.mean(base_returns):.4f}")

    critic_params = list(model.v_z_enc.parameters()) + list(model.v_a_enc.parameters()) + list(model.v_head.parameters())
    opt_critic = torch.optim.Adam(critic_params, lr=3e-3)
    model.train()
    for ep in range(args.critic_warmup_epochs):
        np.random.shuffle(expert_data)
        losses = []
        opt_critic.zero_grad()
        for i, tr in enumerate(expert_data):
            v = model.value(
                torch.from_numpy(tr["zf"]).to(device),
                torch.from_numpy(tr["af"]).to(device),
                torch.from_numpy(tr["wf"]).to(device),
            )
            loss = F.mse_loss(v, torch.tensor(tr["ret"], dtype=torch.float32, device=device)) / args.minibatch
            loss.backward()
            losses.append(loss.item() * args.minibatch)
            if (i + 1) % args.minibatch == 0 or (i + 1) == len(expert_data):
                nn.utils.clip_grad_norm_(critic_params, 1.0)
                opt_critic.step()
                opt_critic.zero_grad()
        print(f"  Critic warm-up epoch {ep+1}/{args.critic_warmup_epochs} | MSE={np.mean(losses):.5f}")

    # ---------------- Stage 2: Residual PPO Fine-Tuning
    print("[Stage 2] Residual PPO fine-tuning...")
    actor_params = [p for n, p in model.named_parameters() if not n.startswith("v_")]
    optimizer = torch.optim.Adam(
        [
            {"params": actor_params, "lr": args.actor_lr},
            {"params": critic_params, "lr": args.critic_lr},
        ]
    )
    best_return = float(np.mean(base_returns))
    model.export_numpy_weights(args.out)

    for epoch in range(1, args.epochs + 1):
        batch = []
        ep_returns = []
        for env in envs:
            traj, ret = collect_trajectory(env, model, steps=args.steps_per_ep, use_residual=True, device=device)
            compute_gae(traj)
            batch.extend(traj)
            ep_returns.append(ret)

        advs = np.array([t["adv"] for t in batch], dtype=np.float32)
        adv_mean, adv_std = float(advs.mean()), float(advs.std() + 1e-8)

        model.train()
        for _ in range(args.ppo_iters):
            np.random.shuffle(batch)
            optimizer.zero_grad()
            for i, tr in enumerate(batch):
                zf_t = torch.from_numpy(tr["zf"]).to(device)
                af_t = torch.from_numpy(tr["af"]).to(device)
                wf_t = torch.from_numpy(tr["wf"]).to(device)
                zm_t = torch.from_numpy(tr["zm"]).to(device)
                am_t = torch.from_numpy(tr["am"]).to(device)
                wm_t = torch.from_numpy(tr["wm"]).to(device)
                acts = (
                    torch.from_numpy(tr["az"]).to(device),
                    torch.from_numpy(tr["aa"]).to(device),
                    torch.from_numpy(tr["aw"]).to(device),
                )
                _, new_lp, ent, val, l2_reg = model.sample_and_eval(
                    zf_t, af_t, wf_t, zm_t, am_t, wm_t, actions=acts
                )
                ratio = torch.exp(new_lp - tr["log_prob"])
                adv_n = (tr["adv"] - adv_mean) / adv_std
                surr1 = ratio * adv_n
                surr2 = torch.clamp(ratio, 1.0 - args.clip, 1.0 + args.clip) * adv_n
                pi_loss = -torch.min(surr1, surr2)
                v_loss = F.mse_loss(val, torch.tensor(tr["ret"], dtype=torch.float32, device=device))
                loss = (pi_loss + 0.5 * v_loss - args.ent_coef * ent + args.l2_coef * l2_reg) / args.minibatch
                loss.backward()
                if (i + 1) % args.minibatch == 0 or (i + 1) == len(batch):
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    optimizer.step()
                    optimizer.zero_grad()

        mean_ret = float(np.mean(ep_returns))
        saved_tag = ""
        if mean_ret >= best_return:
            best_return = mean_ret
            model.export_numpy_weights(args.out)
            saved_tag = " [SAVED BEST]"
        print(f"Epoch {epoch:02d}/{args.epochs} | mean_return={mean_ret:.4f} (base={np.mean(base_returns):.4f}){saved_tag}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true", help="Run on built-in synthetic envs")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--critic-warmup-epochs", type=int, default=3)
    parser.add_argument("--steps-per-ep", type=int, default=288)
    parser.add_argument("--ppo-iters", type=int, default=2)
    parser.add_argument("--minibatch", type=int, default=32)
    parser.add_argument("--actor-lr", type=float, default=1e-4)
    parser.add_argument("--critic-lr", type=float, default=5e-4)
    parser.add_argument("--clip", type=float, default=0.15)
    parser.add_argument("--ent-coef", type=float, default=0.002)
    parser.add_argument("--l2-coef", type=float, default=0.01)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out", type=str, default="residual_weights.npz")
    train(parser.parse_args())
