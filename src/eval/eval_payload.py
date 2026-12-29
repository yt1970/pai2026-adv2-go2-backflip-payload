"""学習済みモデルを評価して動画を保存する(荷物なし、または質量・衝突つきの箱を載せて)。

使い方(参考リポのフォルダで実行):
  python eval_payload.py EXP CKPT [MASS_KG SHIFT_M]
    MASS_KG を省略または 0 にすると荷物なし。SHIFT_M は箱による重心の前後ずれ(+が前)。
出力: logs/EXP_CKPT[_mMASS_sSHIFT_solid].mp4 と、箱ありのとき .npz(毎フレームの位置・姿勢)
最後に「回転・最終高さ・胴体接触」を1行で表示する。
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch

_tl = torch.load
torch.load = lambda *a, **k: _tl(*a, **{**k, 'map_location': 'cpu' if not torch.cuda.is_available() else None})
sys.path.insert(0, os.getcwd())
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'payload'))
import genesis as gs  # noqa: E402
import payload_urdf  # noqa: E402
import train_backflip as T  # noqa: E402
from reward_wrapper import Backflip  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

exp, ckpt = sys.argv[1], int(sys.argv[2])
mass = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
shift = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
dev = os.environ.get('DEV') or ('cuda:0' if torch.cuda.is_available() else 'cpu')
gs.init(backend=gs.gpu if dev.startswith('cuda') else gs.cpu, logging_level='warning')
env_cfg, obs_cfg, reward_cfg, command_cfg = T.get_cfgs()

geom = None
if mass > 0:
    env_cfg['urdf_path'] = payload_urdf.install(mass, shift, 'go2_payload.urdf')
    geom = payload_urdf.box_geometry(mass, shift)

env = Backflip(num_envs=1, env_cfg=env_cfg, obs_cfg=obs_cfg, reward_cfg=reward_cfg,
               command_cfg=command_cfg, show_viewer=False, eval=True, debug=False)
print('total mass:', round(sum(float(l.get_mass()) for l in env.robot.links), 1), 'kg')


class A:
    exp_name, max_iterations = exp, 1


cfg = T.get_train_cfg(A)
cfg['runner']['record_interval'] = -1
runner = OnPolicyRunner(env, cfg, f'logs/{exp}', device=dev)
runner.load(f'logs/{exp}/model_{ckpt}.pt')
policy = runner.get_inference_policy(device=dev)

env.reset()
obs = env.get_observations()
env.start_recording(record_internal=False)
angle, hit, POS, QUAT = 0.0, False, [], []
with torch.no_grad():
    for k in range(100):  # 50Hz x 2秒
        obs = env.step(policy(obs))[0]
        POS.append(env.base_pos[0].cpu().numpy().copy())
        QUAT.append(env.base_quat[0].cpu().numpy().copy())
        angle += -env.base_ang_vel[0, 1].item() * env.dt * 57.3
        f = env.link_contact_forces[0, env.termination_contact_link_indices, :].norm(dim=-1).max().item()
        if (k + 1) * env.dt > 0.75 and f > 1.0:
            hit = True
out = f'logs/{exp}_{ckpt}.mp4' if mass <= 0 else f'logs/{exp}_{ckpt}_m{mass:g}_s{shift:+.2f}_solid.mp4'
env.stop_recording(out)
if geom:
    np.savez(out.replace('.mp4', '.npz'), pos=np.array(POS), quat=np.array(QUAT), d=geom['d'], cz=geom['cz'], sz=geom['sz'])
print(f"saved {out} 回転={angle:.0f}度 最終高さ={env.base_pos[0, 2].item():.2f}m 胴体接触={'あり' if hit else 'なし'}")
