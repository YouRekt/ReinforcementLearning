"""Analyze and visualize leader communication in a trained MAPPO checkpoint.

1. Causal ablation (1000 unseen episodes vs heuristic prey):
   - normal leader messages,
   - muted messages (followers always receive [1, 0, 0, 0], i.e. constant symbol 0),
   - random messages (followers receive a random one-hot symbol each step).
   Leader's own movement stays unchanged so any difference comes purely from followers reading messages.
2. Message semantics in a specific run (`comm_meaning.pdf`):
   - 2D prey position relative to arena when leader sends each symbol 0..3,
   - counterfactual expected movement vector of blind follower predators (when prey are hidden in forests)
     as a function of received symbol 0..3.
3. Single-episode communication strip + timeline (`comm_episode.pdf`).

  uv run python scripts/analyze_comm.py runs/v2_mappo_s0/final.pt
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.distributions import Categorical

from eval_baselines import EVAL_SEED0, num, pct
from worldcomm import ADVERSARY, GOOD, LEADER, EpisodeStats, make_env, role_of, summarize
from worldcomm.env import N_MOVES, N_SAY, split_leader_action
from worldcomm.mappo import Agents
from worldcomm.plotting import COLORS, INK, MUTED, style_axes
from worldcomm.policies import MOVE_DIRS, HeuristicPolicy
from worldcomm.render import caught_agents, load_font, render_world

ROOT = Path(__file__).resolve().parents[1]
MSG_COLORS = [COLORS[0], COLORS[1], COLORS[2], COLORS[3]]
MSG_RGB = [(42, 120, 214), (235, 104, 52), (27, 175, 122), (98, 80, 214)]


def load_agents(ckpt_path: str | Path) -> Agents:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ag = Agents(ck["agents"], ck["obs_dims"], ck["act_dims"], ck["state_dim"], ck["hidden"], ck["roles"],
                ck.get("n_layers", 2))
    ag.actors.load_state_dict(ck["actors"])
    ag.actors.eval()
    return ag


def make_comm_adv_policy(ag: Agents, mode: str = "normal", seed: int = 0, deterministic: bool = False):
    """Adversary team policy with optional intervention on followers' received message obs[-4:]."""
    rng = np.random.default_rng(seed)

    def policy(obs: dict) -> dict:
        mod = {}
        if mode == "random":
            s = int(rng.integers(N_SAY))
            vec = np.eye(N_SAY, dtype=np.float32)[s]
        elif mode == "muted":
            vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)  # constant say=0, like heuristic
        else:
            vec = None
        for a, o in obs.items():
            arr = np.asarray(o, dtype=np.float32).copy()
            if vec is not None and role_of(a) == ADVERSARY and np.any(arr[-N_SAY:] != 0):
                arr[-N_SAY:] = vec
            mod[a] = arr[None]
        out = {}
        for r in (LEADER, ADVERSARY):
            acts, _ = ag.act(r, mod, deterministic=deterministic)
            out.update({a: int(acts[0, i]) for i, a in enumerate(ag.members[r])})
        return out

    return policy


def _ablation_job(job):
    torch.set_num_threads(1)
    mode, idx, ck_str, episodes = job
    ag = load_agents(ck_str)
    env = make_env()
    adv_pol = make_comm_adv_policy(ag, mode=mode, seed=100 + idx)
    good_pol = HeuristicPolicy(seed=2)
    recs, f_catch = [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=EVAL_SEED0 + ep)
        st = EpisodeStats()
        st.reset(env)
        while env.agents:
            adv_obs = {a: o for a, o in obs.items() if role_of(a) != GOOD}
            good_obs = {a: o for a, o in obs.items() if role_of(a) == GOOD}
            actions = {**adv_pol(adv_obs), **good_pol(good_obs)}
            obs, rew, _, _, _ = env.step(actions)
            st.step(env, actions, rew)
        fin = st.finish()
        recs.append(fin)
        if fin["hidden_frac"] > 0.25:
            f_catch.append(fin["catches"])
    env.close()
    return mode, summarize(recs), (float(np.mean(f_catch)) if f_catch else 0.0)


def run_ablation(ckpts: list[Path], episodes: int, procs: int = 6) -> list[dict]:
    modes = [
        ("normal", "normalne komunikaty lidera"),
        ("muted", "wyciszone (stały komunikat 0)"),
        ("random", "losowy komunikat w każdym kroku"),
    ]
    jobs = [(mode, idx, str(ck), episodes) for mode, _ in modes for idx, ck in enumerate(ckpts)]
    with Pool(min(procs, len(jobs))) as pool:
        outs = pool.map(_ablation_job, jobs)
    results = []
    for mode, label in modes:
        sub = [(s, fc) for m, s, fc in outs if m == mode]
        mean = {k: float(np.mean([s[k] for s, _ in sub]))
                for k in ("adv_return", "catches", "caught", "say_entropy")}
        mean["forest_catches"] = float(np.mean([fc for _, fc in sub]))
        results.append({"mode": mode, "label": label, "n_seeds": len(ckpts), **mean})
        print(f"{mode:8s}: return={mean['adv_return']:.2f}  catches={mean['catches']:.2f}  "
              f"caught={100*mean['caught']:.1f}%  forest_catches={mean['forest_catches']:.2f}")
    return results


def write_comm_table(rows: list[dict], path: Path):
    lines = [
        "% generated by scripts/analyze_comm.py - do not edit",
        "\\begin{tabular}{@{}lrrrr@{}}",
        "\\toprule",
        "tryb komunikacji & nagroda drap. & złapania / epizod & epiz. ze złapaniem & złapania (ofiara w lesie) \\\\",
        "\\midrule",
    ]
    for r in rows:
        lines.append(
            f"{r['label']} & {num(r['adv_return'])} & {num(r['catches'], 2)} & "
            f"{pct(r['caught'])} & {num(r['forest_catches'], 2)} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    print("saved", path)


def analyze_semantics(ag: Agents, good_ag: Agents | None, episodes: int = 400):
    """Collect sender conditions and blind-follower counterfactual responses for one checkpoint."""
    env = make_env()
    adv_pol = make_comm_adv_policy(ag, mode="normal", seed=7)
    good_pol = (lambda obs: {a: int(good_ag.act(GOOD, {k: v[None] for k, v in obs.items()})[0][0, i])
                             for i, a in enumerate(good_ag.members[GOOD])}) if good_ag else HeuristicPolicy(seed=2)

    prey_pos_by_say: list[list[np.ndarray]] = [[] for _ in range(N_SAY)]
    prey_rel_leader: list[list[np.ndarray]] = [[] for _ in range(N_SAY)]
    prey_hidden_by_say: list[list[bool]] = [[] for _ in range(N_SAY)]
    blind_obs_samples: list[tuple[int, np.ndarray]] = []  # (member_idx, follower obs when both prey hidden)

    # In default layout (1 obstacle, 2 food, 2 forests, 4 adv, 2 good):
    # follower obs has other_pos at [14:24], where last 2 agents [20:24] are the 2 good agents!
    prey_slice = slice(20, 24)

    for ep in range(episodes):
        obs, _ = env.reset(seed=EVAL_SEED0 + 5000 + ep)
        world = env.unwrapped.world
        while env.agents:
            # Record blind follower states BEFORE step
            for m_idx, name in enumerate(ag.members[ADVERSARY]):
                o = np.asarray(obs[name], dtype=np.float32)
                if np.allclose(o[prey_slice], 0.0) and len(blind_obs_samples) < 4000:
                    blind_obs_samples.append((m_idx, o.copy()))

            adv_obs = {a: o for a, o in obs.items() if role_of(a) != GOOD}
            good_obs = {a: o for a, o in obs.items() if role_of(a) == GOOD}
            actions = {**adv_pol(adv_obs), **good_pol(good_obs)}

            lead = next(a for a in world.agents if getattr(a, "leader", False))
            goods = [a for a in world.agents if not a.adversary]
            _, say = split_leader_action(actions[lead.name])
            nearest = min(goods, key=lambda g: np.linalg.norm(g.state.p_pos - lead.state.p_pos))
            in_forest = any(np.linalg.norm(g.state.p_pos - f.state.p_pos) < g.size + f.size
                            for g in goods for f in world.forests)
            prey_pos_by_say[say].append(nearest.state.p_pos.copy())
            prey_rel_leader[say].append((nearest.state.p_pos - lead.state.p_pos).copy())
            prey_hidden_by_say[say].append(in_forest)

            obs, *_ = env.step(actions)
    env.close()

    # Counterfactual probing on blind follower observations
    cf_dirs = np.zeros((N_SAY, 2), dtype=float)
    cf_probs = np.zeros((N_SAY, N_MOVES), dtype=float)
    if blind_obs_samples:
        n_m = len(ag.members[ADVERSARY])
        xs = []
        for m_idx, o in blind_obs_samples:
            one_id = np.eye(n_m, dtype=np.float32)[m_idx]
            xs.append(np.concatenate([o, one_id]))
        base_x = np.stack(xs)  # (N, obs + id), note comm is at o[-4:], i.e. before id!
        comm_start = ag.obs_dims[ag.members[ADVERSARY][0]] - N_SAY
        with torch.no_grad():
            for s in range(N_SAY):
                x = base_x.copy()
                x[:, comm_start:comm_start + N_SAY] = np.eye(N_SAY, dtype=np.float32)[s]
                logits = ag.actors[ADVERSARY](torch.as_tensor(x, dtype=torch.float32, device=ag.device))
                probs = Categorical(logits=logits).probs.cpu().numpy()  # (N, 5)
                cf_probs[s] = probs.mean(0)
                cf_dirs[s] = probs.mean(0) @ MOVE_DIRS  # expected 2D move vector

    return prey_pos_by_say, prey_rel_leader, prey_hidden_by_say, cf_dirs, cf_probs


def plot_semantics(prey_pos, prey_rel, prey_hid, cf_dirs, cf_probs, out_pdf: Path, out_png: Path):
    total = sum(len(v) for v in prey_pos)
    fig, axes = plt.subplots(1, 3, figsize=(8.8, 3.1), dpi=160)

    # Panel 1: Mean prey position in arena + scatter cloud per message
    ax = axes[0]
    ax.axhline(0, color="#e1e0d9", lw=0.7)
    ax.axvline(0, color="#e1e0d9", lw=0.7)
    rect = plt.Rectangle((-1, -1), 2, 2, fill=False, edgecolor="#b5b4a9", lw=1.0, ls="--")
    ax.add_patch(rect)
    for s in range(N_SAY):
        pts = np.array(prey_pos[s]) if len(prey_pos[s]) else np.zeros((0, 2))
        frac = 100.0 * len(pts) / max(total, 1)
        if len(pts):
            sub = pts[::max(1, len(pts) // 250)]
            ax.scatter(sub[:, 0], sub[:, 1], s=6, alpha=0.14, color=MSG_COLORS[s], edgecolors="none")
            mu = pts.mean(0)
            ax.scatter([mu[0]], [mu[1]], s=65, color=MSG_COLORS[s], edgecolors="white", lw=1.2, zorder=5,
                       label=f"kom. {s} ({frac:.0f}%)")
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.25, 1.25)
    ax.set_aspect("equal", adjustable="box")
    style_axes(ax, "Pozycja ofiary przy nadaniu kom.", "y areny", xlabel="x areny")
    ax.legend(fontsize=6.8, frameon=False, loc="lower left", ncol=2)

    # Panel 2: Mean direction from leader to prey vs blind-follower counterfactual move vector
    ax = axes[1]
    ax.axhline(0, color="#e1e0d9", lw=0.7)
    ax.axvline(0, color="#e1e0d9", lw=0.7)
    lim = 0.45
    for s in range(N_SAY):
        if len(prey_rel[s]):
            rel = np.array(prey_rel[s]).mean(0)
            # normalize to comparable visual scale if needed
            norm_rel = rel / (np.linalg.norm(rel) + 1e-8) * min(np.linalg.norm(rel), 0.38)
            ax.annotate("", xy=norm_rel, xytext=(0, 0),
                        arrowprops=dict(arrowstyle="->", color=MSG_COLORS[s], lw=1.5, ls="--", alpha=0.75))
        mv = cf_dirs[s]
        if np.linalg.norm(mv) > 1e-4:
            ax.annotate("", xy=mv, xytext=(0, 0),
                        arrowprops=dict(arrowstyle="-|>", color=MSG_COLORS[s], lw=2.3))
            ax.text(mv[0] * 1.15, mv[1] * 1.15, f"{s}", fontsize=8, fontweight="bold",
                    color=MSG_COLORS[s], ha="center", va="center")
    lim = max(0.25, float(np.abs(cf_dirs).max()) * 1.45, 0.38)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal", adjustable="box")
    style_axes(ax, "Reakcja drapieżnika (ofiara w lesie)", "ruch góra / dół", xlabel="ruch lewo / prawo")
    ax.plot([], [], color=MUTED, lw=2.0, label="średni ruch drapieżnika")
    ax.plot([], [], color=MUTED, lw=1.3, ls="--", label="kierunek lider → ofiara")
    ax.legend(fontsize=6.5, frameon=False, loc="lower right")

    # Panel 3: Follower action distribution per message when prey hidden
    ax = axes[2]
    move_labels = ["stój", "lewo", "prawo", "dół", "góra"]
    x = np.arange(N_MOVES)
    w = 0.19
    for s in range(N_SAY):
        ax.bar(x + (s - 1.5) * w, 100 * cf_probs[s], width=w, color=MSG_COLORS[s], label=f"kom. {s}")
    ax.set_xticks(x)
    ax.set_xticklabels(move_labels, fontsize=7.5)
    ax.set_ylim(0, max(28.0, float(100 * cf_probs.max()) * 1.28))
    style_axes(ax, "Rozkład akcji na sam komunikat", "prawdopodobieństwo (%)", xlabel="akcja ruchu drapieżnika")
    ax.legend(fontsize=6.8, frameon=False, loc="upper right", ncol=2)

    fig.tight_layout()
    for target in (out_pdf, out_png):
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target)
        print("saved", target)


def plot_single_episode(ag: Agents, good_ag: Agents | None, out_pdf: Path, out_png: Path, ep_seed: int | None = None):
    """Pick an episode with forest hiding + catches and plot frame strip + step-by-step message timeline."""
    env = make_env()
    adv_pol = make_comm_adv_policy(ag, mode="normal", deterministic=True)
    good_pol = (lambda obs: {a: int(good_ag.act(GOOD, {k: v[None] for k, v in obs.items()}, deterministic=True)[0][0, i])
                             for i, a in enumerate(good_ag.members[GOOD])}) if good_ag else HeuristicPolicy(seed=2)

    best_seed, best_score = (ep_seed or 0), -1e9
    candidates = [ep_seed] if ep_seed is not None else list(range(EVAL_SEED0, EVAL_SEED0 + 60))
    for s in candidates:
        obs, _ = env.reset(seed=s)
        st = EpisodeStats()
        st.reset(env)
        says = []
        while env.agents:
            adv_obs = {a: o for a, o in obs.items() if role_of(a) != GOOD}
            good_obs = {a: o for a, o in obs.items() if role_of(a) == GOOD}
            actions = {**adv_pol(adv_obs), **good_pol(good_obs)}
            lead = next(a for a in actions if role_of(a) == LEADER)
            says.append(split_leader_action(actions[lead])[1])
            obs, rew, _, _, _ = env.step(actions)
            st.step(env, actions, rew)
        fin = st.finish()
        # Prefer episodes where prey enter forests, catches happen, and leader uses >= 2 distinct symbols
        score = (2.0 * (fin["catches"] > 0) + min(fin["catches"], 5) * 0.4
                 + 4.0 * fin["hidden_frac"] + 1.5 * len(set(says)))
        if score > best_score:
            best_score, best_seed = score, s

    # Replay best_seed and capture frames + step metadata
    obs, _ = env.reset(seed=best_seed)
    world = env.unwrapped.world
    font_b = load_font(22)
    frames = [render_world(world, 420, caught_agents(world), view=1.3)]
    says, hidden_steps, catch_steps = [], [], []
    while env.agents:
        adv_obs = {a: o for a, o in obs.items() if role_of(a) != GOOD}
        good_obs = {a: o for a, o in obs.items() if role_of(a) == GOOD}
        actions = {**adv_pol(adv_obs), **good_pol(good_obs)}
        lead_ag = next(a for a in world.agents if getattr(a, "leader", False))
        _, say = split_leader_action(actions[lead_ag.name])
        obs, _ = env.step(actions)[:2]
        c_set = caught_agents(world)
        in_f = any(np.linalg.norm(g.state.p_pos - f.state.p_pos) < g.size + f.size
                   for g in world.agents if not g.adversary for f in world.forests)
        says.append(say)
        hidden_steps.append(in_f)
        catch_steps.append(len(c_set) > 0)

        # Annotate leader badge with current message color & digit
        img = Image.fromarray(render_world(world, 420, c_set, view=1.3))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle([10, 10, 148, 42], radius=6, fill=MSG_RGB[say])
        d.text((79, 26), f"komunikat {say}", fill="white", anchor="mm", font=font_b)
        frames.append(np.asarray(img))
    env.close()

    # Compose matplotlib figure: top = 5 frames, bottom = timeline t=1..T
    T = len(says)
    idx = np.linspace(1, T, 5).astype(int)
    fig = plt.figure(figsize=(8.8, 3.5), dpi=160)
    gs = fig.add_gridspec(2, 5, height_ratios=[2.4, 1.0], hspace=0.28, wspace=0.06)
    for k, t_i in enumerate(idx):
        ax = fig.add_subplot(gs[0, k])
        ax.imshow(frames[t_i])
        ax.set_title(f"t = {t_i}", fontsize=8.5, color=INK)
        ax.axis("off")

    ax_t = fig.add_subplot(gs[1, :])
    steps = np.arange(1, T + 1)
    for t_i, s in zip(steps, says):
        ax_t.bar(t_i, 1.0, width=0.86, color=MSG_COLORS[s], edgecolor="white", lw=0.4)
        ax_t.text(t_i, 0.5, str(s), ha="center", va="center", color="white", fontsize=7.5, fontweight="bold")
    for t_i, hid in zip(steps, hidden_steps):
        if hid:
            ax_t.plot(t_i, 1.16, marker="s", markersize=5, color="#3c9d4e")
    for t_i, cat in zip(steps, catch_steps):
        if cat:
            ax_t.plot(t_i, 1.32, marker="*", markersize=7, color="#b01c1c")
    ax_t.plot([], [], marker="s", ls="none", color="#3c9d4e", label="ofiara w lesie")
    ax_t.plot([], [], marker="*", ls="none", color="#b01c1c", label="złapanie")
    ax_t.set_xlim(0.3, T + 0.7)
    ax_t.set_ylim(0, 1.62)
    ax_t.set_yticks([])
    ax_t.set_xticks(steps)
    style_axes(ax_t, f"Przebieg komunikatów lidera w pojedynczym epizodzie (seed = {best_seed})", "", xlabel="krok epizodu t")
    ax_t.grid(False)
    ax_t.legend(fontsize=7, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.02), ncol=2)

    for target in (out_pdf, out_png):
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, bbox_inches="tight")
        print("saved", target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoints", nargs="+", help="one or more MAPPO checkpoints (first is used for single-run plots)")
    p.add_argument("--episodes", type=int, default=500, help="episodes per ablation mode")
    p.add_argument("--ep-seed", type=int, default=None, help="specific episode seed for single-run visualization")
    p.add_argument("--table", default="presentation/generated/comm_table.tex")
    p.add_argument("--meaning-pdf", default="presentation/figures/comm_meaning.pdf")
    p.add_argument("--meaning-png", default="docs/figures/comm_meaning.png")
    p.add_argument("--episode-pdf", default="presentation/figures/comm_episode.pdf")
    p.add_argument("--episode-png", default="docs/figures/comm_episode.png")
    args = p.parse_args()
    torch.set_num_threads(1)

    ckpts = [Path(c) for c in args.checkpoints]
    rows = run_ablation(ckpts, args.episodes)
    (ROOT / "results" / "comm").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "comm" / "ablation.json").write_text(json.dumps(rows, indent=2))
    write_comm_table(rows, ROOT / args.table)

    ag = load_agents(ckpts[0])
    good_ag = ag if GOOD in ag.roles else None
    prey_pos, prey_rel, prey_hid, cf_dirs, cf_probs = analyze_semantics(ag, good_ag, episodes=min(args.episodes, 400))
    plot_semantics(prey_pos, prey_rel, prey_hid, cf_dirs, cf_probs,
                   ROOT / args.meaning_pdf, ROOT / args.meaning_png)
    plot_single_episode(ag, good_ag, ROOT / args.episode_pdf, ROOT / args.episode_png, ep_seed=args.ep_seed)


if __name__ == "__main__":
    main()
