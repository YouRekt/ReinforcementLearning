"""Interactive live demo of simple_world_comm for Checkpoint 2 presentation.

Displays the arena in real time together with team returns, catches, a color-coded badge
for the leader's current message (0..3), and a live step-by-step communication timeline.

Controls in the window:
  Space : pause / resume
  Right : step one frame (while paused)
  N     : start next episode (next seed)
  M     : toggle muting leader's messages to follower predators (live ablation!)
  Q/Esc : quit

Examples:
  uv run python scripts/live_demo.py --adv mappo:runs/v2_mappo_s0/final.pt --good mappo:runs/v2_mappo_s0/final.pt
  uv run python scripts/live_demo.py --adv mappo:runs/v2_mappo_s0/final.pt --good heuristic --fps 4
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from PIL import Image, ImageDraw

from worldcomm import ADVERSARY, GOOD, LEADER, EpisodeStats, make_env, role_of
from worldcomm.env import MOVE_NAMES, N_SAY, split_leader_action
from worldcomm.plotting import COLORS, INK, MUTED
from worldcomm.policies import make_policy
from worldcomm.render import caught_agents, load_font, render_world

MSG_RGB = [(42, 120, 214), (235, 104, 52), (27, 175, 122), (98, 80, 214)]


def short_label(spec: str) -> str:
    if spec == "random":
        return "losowa"
    if spec == "heuristic":
        return "heurystyczna"
    if spec.startswith("mappo:"):
        return f"MAPPO ({spec.split(':', 1)[1]})"
    return spec


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--adv", default="heuristic", help="predator policy: random | heuristic | mappo:<ckpt.pt>")
    p.add_argument("--good", default="heuristic", help="prey policy: random | heuristic | mappo:<ckpt.pt>")
    p.add_argument("--seed", type=int, default=500_000_000, help="starting episode seed")
    p.add_argument("--fps", type=float, default=4.0, help="playback frames per second")
    p.add_argument("--num-forests", type=int, default=2)
    p.add_argument("--max-cycles", type=int, default=25)
    args = p.parse_args()

    env_kw = {"num_forests": args.num_forests, "max_cycles": args.max_cycles}
    counts = {"num_forests": args.num_forests}
    env = make_env(**env_kw)
    adv_pol = make_policy(args.adv, env, seed=1, **counts)
    good_pol = make_policy(args.good, env, seed=2, **counts)
    font_b = load_font(22)

    state = {
        "seed": args.seed,
        "obs": None,
        "stats": EpisodeStats(),
        "says": [],
        "hidden": [],
        "catches_step": [],
        "paused": False,
        "step_once": False,
        "muted": False,
        "hold_frames": 0,
    }

    def reset_episode(seed: int):
        state["seed"] = seed
        state["obs"], _ = env.reset(seed=seed)
        state["stats"] = EpisodeStats()
        state["stats"].reset(env)
        state["says"] = []
        state["hidden"] = []
        state["catches_step"] = []
        state["hold_frames"] = 0

    reset_episode(args.seed)

    fig = plt.figure("MPE2 Simple World Comm — Live Demo", figsize=(9.6, 6.2), dpi=120)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.55, 1.0], height_ratios=[4.2, 1.15], hspace=0.22, wspace=0.12)
    ax_map = fig.add_subplot(gs[0, 0])
    ax_info = fig.add_subplot(gs[0, 1])
    ax_time = fig.add_subplot(gs[1, :])

    def step_sim():
        if not env.agents:
            state["hold_frames"] += 1
            if state["hold_frames"] >= max(2, int(args.fps)):
                reset_episode(state["seed"] + 1)
            return

        obs = state["obs"]
        adv_obs = {}
        for a, o in obs.items():
            if role_of(a) != GOOD:
                arr = np.asarray(o, dtype=np.float32).copy()
                if state["muted"] and role_of(a) == ADVERSARY and np.any(arr[-N_SAY:] != 0):
                    arr[-N_SAY:] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
                adv_obs[a] = arr
        good_obs = {a: o for a, o in obs.items() if role_of(a) == GOOD}
        actions = {**adv_pol(adv_obs), **good_pol(good_obs)}

        lead = next(a for a in actions if role_of(a) == LEADER)
        move, say = split_leader_action(int(actions[lead]))
        obs, rew, _, _, _ = env.step(actions)
        state["obs"] = obs
        state["stats"].step(env, actions, rew)

        world = env.unwrapped.world
        in_f = any(np.linalg.norm(g.state.p_pos - f.state.p_pos) < g.size + f.size
                   for g in world.agents if not g.adversary for f in world.forests)
        state["says"].append((move, say))
        state["hidden"].append(in_f)
        state["catches_step"].append(len(caught_agents(world)) > 0)

    def draw_all(_frame_idx):
        if not state["paused"] or state["step_once"]:
            step_sim()
            state["step_once"] = False

        world = env.unwrapped.world
        img = Image.fromarray(render_world(world, 560, caught_agents(world), view=1.35))
        if state["says"]:
            _, say = state["says"][-1]
            d = ImageDraw.Draw(img)
            badge = "WYCISZONY (0)" if state["muted"] else f"komunikat {say}"
            col = (120, 120, 120) if state["muted"] else MSG_RGB[say]
            d.rounded_rectangle([12, 12, 195, 46], radius=7, fill=col)
            d.text((103, 29), badge, fill="white", anchor="mm", font=font_b)

        ax_map.clear()
        ax_map.imshow(np.asarray(img))
        ax_map.axis("off")
        ax_map.set_title(f"Plansza (seed = {state['seed']})   krok {state['stats'].steps} / {args.max_cycles}",
                         fontsize=10, color=INK)

        ax_info.clear()
        ax_info.axis("off")
        st = state["stats"]
        last_move, last_say = state["says"][-1] if state["says"] else (0, 0)
        in_f_now = state["hidden"][-1] if state["hidden"] else False
        lines = [
            ("Drapieżnicy:", short_label(args.adv), "#a62626"),
            ("  średnia nagroda:", f"{st.team_return(True):+.1f}", INK),
            ("Ofiary:", short_label(args.good), "#267a34"),
            ("  średnia nagroda:", f"{st.team_return(False):+.1f}", INK),
            ("", "", INK),
            ("Złapania w epizodzie:", f"{st.catches}", INK),
            ("Ofiara w lesie teraz:", "TAK (ukryta!)" if in_f_now else "nie", "#267a34" if in_f_now else MUTED),
            ("Ruch lidera:", MOVE_NAMES[last_move] if state["says"] else "—", INK),
            ("Komunikat lidera:",
             f"{last_say}  {'[WYCISZONY]' if state['muted'] else ''}" if state["says"] else "—",
             COLORS[last_say]),
            ("", "", INK),
            ("Sterowanie:", "", MUTED),
            ("  [Spacja] pauza   [→] +1 krok", "", MUTED),
            ("  [N] nowy seed   [M] wycisz kom.", "", MUTED),
        ]
        y = 0.96
        for k, v, col in lines:
            ax_info.text(0.02, y, k, fontsize=9.5, fontweight="bold" if not k.startswith(" ") else "normal",
                         color=col, transform=ax_info.transAxes, va="top")
            if v:
                ax_info.text(0.56, y, v, fontsize=9.5, color=col, transform=ax_info.transAxes, va="top")
            y -= 0.072

        ax_time.clear()
        T = args.max_cycles
        for idx, (_, s) in enumerate(state["says"], start=1):
            col = "#8c8c8c" if state["muted"] else COLORS[s]
            ax_time.bar(idx, 1.0, width=0.84, color=col)
            ax_time.text(idx, 0.5, str(s), ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        for idx, hid in enumerate(state["hidden"], start=1):
            if hid:
                ax_time.plot(idx, 1.18, marker="s", markersize=5, color="#267a34")
        for idx, cat in enumerate(state["catches_step"], start=1):
            if cat:
                ax_time.plot(idx, 1.35, marker="*", markersize=8, color="#a62626")
        ax_time.set_xlim(0.3, T + 0.7)
        ax_time.set_ylim(0, 1.52)
        ax_time.set_yticks([])
        ax_time.set_xticks(range(1, T + 1))
        ax_time.set_xlabel("krok epizodu (zielony kwadrat = ofiara w lesie, gwiazdka = złapanie)", fontsize=8.5,
                           color=MUTED)
        for sp in ("top", "right", "left"):
            ax_time.spines[sp].set_visible(False)

    def on_key(event):
        if event.key == " ":
            state["paused"] = not state["paused"]
        elif event.key == "right":
            state["paused"] = True
            state["step_once"] = True
        elif event.key in ("n", "N"):
            reset_episode(state["seed"] + 1)
        elif event.key in ("m", "M"):
            state["muted"] = not state["muted"]
        elif event.key in ("q", "Q", "escape"):
            plt.close(fig)

    fig.canvas.mpl_connect("key_press_event", on_key)
    _anim = FuncAnimation(fig, draw_all, interval=int(1000 / max(args.fps, 0.5)), cache_frame_data=False)
    plt.show()
    env.close()


if __name__ == "__main__":
    main()
