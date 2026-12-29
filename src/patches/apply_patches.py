#!/usr/bin/env python
"""参考リポ(ziyanx02/Genesis-backflip)に、この課題の変更を当てる(何度実行しても同じ結果)。

使い方:  python apply_patches.py 参考リポのフォルダ STAGE
STAGE は前の段階の変更を含む(累積):
  base   録画の無効化(wandb.Video のエラー回避)だけ
  land   + 足裏での着地の加点(feet_landing +10)、接触の減点(collision -5)、高さの減点を強化(-10 → -50)
  stand  + 着地後に立つ姿勢へ戻る報酬(stand_up +20, default_pose_landing -1)
  wide   + 荷物の範囲を広げる(追加質量 0〜10kg、重心の前後 ±6cm)
  box10  stand までの報酬 + 10kg の箱(+6cm 相当)を固定した URDF で学習する設定
"""
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'payload'))
import payload_urdf  # noqa: E402

FEET_LANDING = '''
    def _reward_feet_landing(self):
        t = self.episode_length_buf * self.dt
        on = self.link_contact_forces[:, self.feet_link_indices, 2] > 1.0
        return on.float().mean(dim=1) * (t > 1.3)
'''
STAND_UP = '''
    def _reward_stand_up(self):
        t = self.episode_length_buf * self.dt
        on = (self.link_contact_forces[:, self.feet_link_indices, 2] > 1.0).float().mean(dim=1)
        h = torch.exp(-torch.square((self.base_pos[:, 2] - 0.3) / 0.08))
        return h * on * (t > 1.5)

    def _reward_default_pose_landing(self):
        t = self.episode_length_buf * self.dt
        diff = torch.sum(torch.square(self.dof_pos - self.default_dof_pos), dim=1)
        return diff * (t > 1.5)
'''
COM_SCALE_LINE = "com_displacement[:, :, 1:] /= 6.0  # xだけ広く、y・zは±1cm"
COM_ORIG_LINE = "# com_displacement[:, :, 0] -= 0.02"


class Repo:
    def __init__(self, root):
        self.root = Path(root)
        self.files = {n: (self.root / n).read_text() for n in ('train_backflip.py', 'reward_wrapper.py', 'locomotion_env.py')}

    def must_replace(self, name, old, new):
        assert old in self.files[name], f'{name} に想定した行がありません: {old[:60]}'
        self.files[name] = self.files[name].replace(old, new, 1)

    def set_range(self, key, lo, hi):
        s = self.files['train_backflip.py']
        pat = re.compile(r"('%s':\s*)\[[^\]]*\]" % re.escape(key))
        assert pat.search(s), f'{key} が見つかりません'
        self.files['train_backflip.py'] = pat.sub(lambda m: f'{m.group(1)}[{lo}, {hi}]', s, 1)

    def save(self):
        for n, s in self.files.items():
            (self.root / n).write_text(s)


def stage_base(r):
    t = r.files['train_backflip.py']
    r.files['train_backflip.py'] = t.replace("'record_interval': 50", "'record_interval': -1")


def stage_land(r):
    if '_reward_feet_landing' not in r.files['reward_wrapper.py']:
        r.files['reward_wrapper.py'] += FEET_LANDING
    if "'feet_landing'" not in r.files['train_backflip.py']:
        r.must_replace('train_backflip.py', "'height_control': -10.0,",
                       "'height_control': -50.0,\n            'collision': -5.0,\n            'feet_landing': 10.0,")


def stage_stand(r):
    if '_reward_stand_up' not in r.files['reward_wrapper.py']:
        r.files['reward_wrapper.py'] += STAND_UP
    if "'stand_up'" not in r.files['train_backflip.py']:
        r.must_replace('train_backflip.py', "'feet_landing': 10.0,",
                       "'feet_landing': 10.0,\n            'stand_up': 20.0,\n            'default_pose_landing': -1.0,")


def stage_wide(r):
    r.set_range('added_mass_range', 0., 10.)
    r.set_range('com_displacement_range', -0.06, 0.06)
    if COM_SCALE_LINE not in r.files['locomotion_env.py']:
        r.must_replace('locomotion_env.py', COM_ORIG_LINE, COM_SCALE_LINE)


def stage_box10(r, mass=10.0, shift=0.06, genesis_dir=None):
    if COM_SCALE_LINE in r.files['locomotion_env.py']:  # wide の重心の拡大は戻す
        r.must_replace('locomotion_env.py', COM_SCALE_LINE, COM_ORIG_LINE)
    urdf = payload_urdf.install(mass, shift, 'go2_payload10.urdf', genesis_dir)
    r.files['train_backflip.py'] = re.sub(r"('urdf_path':\s*)'[^']*'", lambda m: f"{m.group(1)}'{urdf}'",
                                          r.files['train_backflip.py'], 1)
    r.set_range('added_mass_range', -1., 1.)
    r.set_range('com_displacement_range', -0.01, 0.01)


ORDER = ['base', 'land', 'stand', 'wide', 'box10']

if __name__ == '__main__':
    root, stage = sys.argv[1], sys.argv[2]
    assert stage in ORDER, f'STAGE は {ORDER} のどれか'
    repo = Repo(root)
    seq = ['base', 'land', 'stand'] + (['wide'] if stage == 'wide' else ['box10'] if stage == 'box10' else [])
    seq = [s for s in seq if ORDER.index(s) <= ORDER.index(stage)]
    for s in seq:
        {'base': stage_base, 'land': stage_land, 'stand': stage_stand, 'wide': stage_wide, 'box10': stage_box10}[s](repo)
    repo.save()
    print('patched:', ' -> '.join(seq))
