"""荷物の成功マップ:追加質量 6通り × 重心の前後ずれ 5通り = 30条件を、1回の実行でまとめて評価する。

使い方(参考リポのフォルダで実行):  python sweep.py EXP CKPT
荷物は「胴体リンクに質量を足し、重心をずらす」数値の近似(箱の形・慣性・衝突は入らない)。
成功 = 回転300〜420度 かつ 0.75秒以降に胴体が接地しない かつ 最終高さ0.2m超。
出力: 表示と results/successmap_EXP_CKPT.csv(列: mass_kg, shift_m, success, rotation_deg)
"""
import csv
import itertools
import os
import sys

import torch

sys.path.insert(0, os.getcwd())
import genesis as gs  # noqa: E402
import train_backflip as T  # noqa: E402
from reward_wrapper import Backflip  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

exp, ckpt = sys.argv[1], int(sys.argv[2])
dev = os.environ.get('DEV') or ('cuda:0' if torch.cuda.is_available() else 'cpu')
gs.init(backend=gs.gpu if dev.startswith('cuda') else gs.cpu, logging_level='warning')
masses = [0, 2, 4, 6, 8, 10]                # 追加質量 [kg]
shifts = [-0.06, -0.03, 0.0, 0.03, 0.06]    # 重心の前後ずれ [m](+が前)
grid = list(itertools.product(masses, shifts))
n = len(grid)
env_cfg, obs_cfg, reward_cfg, command_cfg = T.get_cfgs()
env = Backflip(num_envs=n, env_cfg=env_cfg, obs_cfg=obs_cfg, reward_cfg=reward_cfg,
               command_cfg=command_cfg, show_viewer=False, eval=True, debug=False)
ids = torch.arange(n)
m = torch.tensor([[g[0]] for g in grid], dtype=torch.float, device=gs.device)
c = torch.zeros(n, 1, 3, device=gs.device)
c[:, 0, 0] = torch.tensor([g[1] for g in grid], device=gs.device)
env.rigid_solver.set_links_mass_shift(m, [1], ids)   # 評価では乱数化が切られるので手で設定する
env.rigid_solver.set_links_COM_shift(c, [1], ids)


class A:
    exp_name, max_iterations = exp, 1


cfg = T.get_train_cfg(A)
cfg['runner']['record_interval'] = -1
runner = OnPolicyRunner(env, cfg, f'logs/{exp}', device=dev)
runner.load(f'logs/{exp}/model_{ckpt}.pt')
policy = runner.get_inference_policy(device=dev)

env.reset()
obs = env.get_observations()
angle = torch.zeros(n, device=gs.device)
base_hit = torch.zeros(n, dtype=torch.bool, device=gs.device)
base_idx = env.termination_contact_link_indices
with torch.no_grad():
    for k in range(100):
        obs = env.step(policy(obs))[0]
        angle += -env.base_ang_vel[:, 1] * env.dt * 57.3
        f = env.link_contact_forces[:, base_idx, :].norm(dim=-1).amax(dim=1)
        if (k + 1) * env.dt > 0.75:
            base_hit |= f > 1.0
h = env.base_pos[:, 2]
ok = (angle > 300) & (angle < 420) & (~base_hit) & (h > 0.2)
print('成功=O 失敗=x (行:追加質量kg / 列:重心の前後ずれm)')
print('      ' + ' '.join(f'{s:+.2f}' for s in shifts))
for i, mm in enumerate(masses):
    row = [('O' if ok[i * len(shifts) + j] else 'x') + f'{angle[i * len(shifts) + j].item():4.0f}' for j in range(len(shifts))]
    print(f'{mm:3d}kg ' + ' '.join(row))
print('成功', int(ok.sum()), '/', n, ' (数字=最終の回転角[度])')
os.makedirs('results', exist_ok=True)
with open(f'results/successmap_{exp}_{ckpt}.csv', 'w', newline='') as fp:
    wr = csv.writer(fp)
    wr.writerow(['mass_kg', 'shift_m', 'success', 'rotation_deg'])
    for i, (mm, ss) in enumerate(grid):
        wr.writerow([mm, ss, int(ok[i]), round(angle[i].item())])
