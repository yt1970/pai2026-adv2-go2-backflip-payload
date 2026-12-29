"""箱に付いてくる「10kg」の札を動画に描く(箱の3次元位置を毎フレーム画面に投影する)。

使い方:  python draw_tag.py 入力.mp4 入力.npz 出力.mp4 "10kg"
入力.npz は eval_payload.py が保存する。カメラは locomotion_env.py の _render_headless と同じ配置
(ロボットの位置 +(-1,-1,0.5) から、位置 +(0,0,-0.1) を見る、視野40度)。
日本語の文字を出すには fonts-noto-cjk が必要。
"""
import os
import sys

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

src, npz, dst, text = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
FONT = next((p for p in ['/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc',
                         '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'] if os.path.exists(p)), None)
z = np.load(npz)
pos, quat = z['pos'], z['quat']
d, cz, sz = float(z['d']), float(z['cz']), float(z['sz'])
FOV = np.deg2rad(40)


def rot(q):
    w, x, y, zq = q
    return np.array([[1 - 2 * (y * y + zq * zq), 2 * (x * y - w * zq), 2 * (x * zq + w * y)],
                     [2 * (x * y + w * zq), 1 - 2 * (x * x + zq * zq), 2 * (y * zq - w * x)],
                     [2 * (x * zq - w * y), 2 * (y * zq + w * x), 1 - 2 * (x * x + y * y)]])


def project(P, X, W, H):
    C = P + np.array([-1, -1, 0.5])
    T = P + np.array([0, 0, -0.1])
    f = T - C
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    v = X - C
    xc, yc, zc = v @ r, v @ u, v @ f
    foc = (H / 2) / np.tan(FOV / 2)
    return W / 2 + foc * xc / zc, H / 2 - foc * yc / zc


rd = imageio.get_reader(src)
fps = rd.get_meta_data().get('fps', 50)
w = imageio.get_writer(dst, fps=fps, codec='libx264', macro_block_size=1)
for k, f in enumerate(rd):
    k = min(k, len(pos) - 1)
    im = Image.fromarray(f)
    dr = ImageDraw.Draw(im)
    H, W = f.shape[:2]
    R = rot(quat[k])
    top = pos[k] + R @ np.array([d, 0, cz + sz / 2])
    tag = pos[k] + R @ np.array([d, 0, cz + sz / 2 + 0.09])
    (ux, uy), (tx, ty) = project(pos[k], top, W, H), project(pos[k], tag, W, H)
    font = ImageFont.truetype(FONT, max(14, W // 16), index=0) if FONT else ImageFont.load_default()
    bb = dr.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    dr.line((ux, uy, tx, ty), fill=(255, 140, 0), width=2)
    dr.rectangle((tx - tw / 2 - 5, ty - th - 8, tx + tw / 2 + 5, ty + 2), fill=(255, 140, 0))
    dr.text((tx - tw / 2, ty - th - 6 - bb[1]), text, fill=(0, 0, 0), font=font)
    w.append_data(np.asarray(im))
w.close()
print('ok', dst)
