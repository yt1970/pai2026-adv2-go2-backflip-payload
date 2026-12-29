"""提出動画を組み立てる(文字カード・表・通常/スロー再生・倍速表示)。

使い方:  python make_video.py クリップのフォルダ 出力.mp4
クリップのフォルダに必要なファイル:
  base_1000.mp4 / land_1300.mp4 / stand_1600.mp4 / wide_2100_m10_s+0.06_solid_tag.mp4 / box10_2400_m10_s+0.06_solid_tag.mp4
日本語の文字を出すには fonts-noto-cjk が必要(Colab: apt-get install -y fonts-noto-cjk)。
"""
import os, sys, numpy as np, imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont
D = sys.argv[1].rstrip('/') + '/' if len(sys.argv) > 1 else 'media/'   # 4本のクリップのあるフォルダ
OUT = sys.argv[2] if len(sys.argv) > 2 else 'final_video.mp4'
FPS = 30; W, H = 1280, 720
FP = next(p for p in ['/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc', '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'] if os.path.exists(p))
def font(sz): return ImageFont.truetype(FP, sz, index=0)
BG = (16, 22, 34); FG = (240, 240, 240); ACC = (255, 160, 40); DIM = (150, 165, 185)

def wrap(dr, text, f, maxw):
    lines, cur = [], ''
    for ch in text:
        if dr.textlength(cur + ch, font=f) > maxw and cur:
            lines.append(cur); cur = ch
        else: cur += ch
    return lines + ([cur] if cur else [])

def card_img(title, lines, foot=None):
    im = Image.new('RGB', (W, H), BG); dr = ImageDraw.Draw(im)
    ft, fb = font(54), font(34)
    y = 120
    for t in wrap(dr, title, ft, W - 200):
        dr.text((100, y), t, font=ft, fill=ACC); y += 74
    y += 30
    for ln in lines:
        for k, t in enumerate(wrap(dr, ln, fb, W - 240)):
            dr.text((100, y), t, font=fb, fill=FG); y += 50
        y += 12
    if foot: dr.text((100, H - 70), foot, font=font(26), fill=DIM)
    return np.asarray(im)

def clip_frame(fr, title, sub, badge):
    im = Image.new('RGB', (W, H), BG); dr = ImageDraw.Draw(im)
    big = Image.fromarray(fr).resize((640, 640), Image.LANCZOS); im.paste(big, (30, 40))
    dr.text((700, 60), title, font=font(46), fill=ACC)
    y = 150
    for ln in sub:
        for t in wrap(dr, ln, font(29), 560):
            dr.text((700, y), t, font=font(29), fill=FG); y += 42
        y += 10
    fb = font(34); tw = dr.textlength(badge, font=fb)
    dr.rounded_rectangle((700, H - 120, 700 + tw + 40, H - 60), 12, fill=(0, 0, 0), outline=ACC, width=3)
    dr.text((720, H - 114), badge, font=fb, fill=ACC)
    return np.asarray(im)


GREEN = (120, 220, 140); RED = (255, 125, 125)
def table_card(title, headers, rows, widths, foot=None, fs=25, rh=46):
    im = Image.new('RGB', (W, H), BG); dr = ImageDraw.Draw(im)
    dr.text((60, 36), title, font=font(42), fill=ACC)
    x0, y = 60, 120; f = font(fs); fh = font(fs - 2)
    xs = [x0]
    for wd in widths: xs.append(xs[-1] + wd)
    dr.rectangle((x0 - 10, y - 6, xs[-1] + 10, y + rh - 8), fill=(40, 52, 72))
    for j, hd in enumerate(headers): dr.text((xs[j] + 8, y), hd, font=fh, fill=DIM)
    y += rh
    for r in rows:
        for j, cell in enumerate(r):
            col = FG
            if j == len(r) - 1:
                col = GREEN if str(cell).startswith('+') else RED
                tw = dr.textlength(str(cell), font=f); dr.text((xs[j + 1] - tw - 10, y), str(cell), font=f, fill=col)
            else:
                dr.text((xs[j] + 8, y), str(cell), font=f, fill=col)
        dr.line((x0 - 10, y + rh - 6, xs[-1] + 10, y + rh - 6), fill=(45, 58, 80), width=1)
        y += rh
    if foot: dr.text((60, H - 62), foot, font=font(26), fill=ACC)
    return np.asarray(im)

def title_card(text):
    im = Image.new('RGB', (W, H), BG); dr = ImageDraw.Draw(im); f = font(72)
    tw = dr.textlength(text, font=f)
    dr.text(((W - tw) / 2, H / 2 - 50), text, font=f, fill=ACC)
    return np.asarray(im)

w = imageio.get_writer(OUT, fps=FPS, codec='libx264', macro_block_size=1, quality=8)
def hold(img, sec):
    for _ in range(int(sec * FPS)): w.append_data(img)
def play(fn, title, sub, slow=0.25):
    rd = imageio.get_reader(D + fn); src_fps = rd.get_meta_data().get('fps', 50) or 50
    fr = [f for f in rd]; n = len(fr)
    for label, sp in [('通常速度', 1.0), (f'×{slow:g}倍 スロー再生', slow)]:
        total = int(n / src_fps / sp * FPS)
        for k in range(total):
            i = min(n - 1, int(k * sp * src_fps / FPS))
            w.append_data(clip_frame(fr[i], title, sub, label))
        for _ in range(int(0.4 * FPS)): w.append_data(clip_frame(fr[-1], title, sub, label))

hold(card_img('Go2 のバク宙 × 荷物', ['荷物の質量と重心を変えても、バク宙できるか', '強化学習(PPO)+物理シミュレーター Genesis'], '松尾研 Physical AI2026講座応用編2 最終課題'), 4)
play('base_1000.mp4', '① 荷物なし・失敗', ['参考リポの設定のまま学習(PPO 1000回)', '回るが、肘で着地して立てない'])
hold(title_card('元の報酬設計(参考リポ)'), 3)
hold(table_card('元の報酬(参考リポ):2秒の動作を時間で区切って採点', ['時間', '加点・減点する内容', '重み'],
    [('0〜0.5秒(踏み切り前)', '足が地面から浮くと減点', '-30'), ('0.5〜0.75秒', '上向きの速さに加点', '+20'),
     ('0.5〜1.0秒', '後ろ回りの回転の速さに加点', '+5'), ('全体', '目標の姿勢(0.5〜1.0秒で1回転)とのずれ', '-1'),
     ('0.4秒まで・1.4秒以降', '胴体の高さが0.3mからずれると減点', '-10'), ('全体', '横への傾き', '-10'),
     ('全体', 'ひねり回転', '-1'), ('全体', '足が体の中心線から左右に離れる', '-1'),
     ('全体', '左右非対称な動き', '-0.1'), ('全体', '急な動きの変化', '-0.001')],
    [330, 720, 150], '「成功したら加点」はなく、着地は1.4秒以降の高さと姿勢の採点で間接的に教えている'), 9)
hold(title_card('見直した報酬設計 ①:着地'), 3)
hold(table_card('見直し①:足から着地させる(報酬の項目 10 → 12)', ['時間', '追加・変更した内容', '重み'],
    [('1.3秒以降', '足裏が地面に着いていると加点(新規)', '+10'), ('全体', '肘など体の接触を減点(新規)', '-5'),
     ('0.4秒まで・1.4秒以降', '胴体の高さのずれの減点を強化', '-10 → -50')],
    [330, 720, 150], '肘で着地していた原因を直す変更(PPO 追加300回、合計1300回)'), 8)
play('land_1300.mp4', '見直し①の結果・荷物なし', ['着地の報酬を足した後(PPO 合計1300回)', '4本の足で着地できたが、姿勢が低く腕立て伏せの下の位置のまま', '→ 立ち上がる報酬が必要だと分かった'])
hold(title_card('見直した報酬設計 ②:立ち上がり'), 3)
hold(table_card('見直し②:着地のあと立たせる(報酬の項目 12 → 14)', ['時間', '追加・変更した内容', '重み'],
    [('1.5秒以降', '胴体が高さ0.3m付近で、足が着いていると加点(新規)', '+20'), ('1.5秒以降', '基本の立つ姿勢からの関節のずれを減点(新規)', '-1')],
    [330, 720, 150], '低い姿勢のままだった原因を直す変更(PPO 追加300回、合計1600回)'), 8)
play('stand_1600.mp4', '② 荷物なし・成功', ['報酬の見直し後(PPO 合計1600回)', '回って、4本の足で立つ'])
hold(card_img('荷物(10kg)を乗せたら?', ['追加質量0〜10kg、重心の前後±6cmを変えて学習', 'PPO 追加500回(合計2100回)', '数値の荷物での成功率:23/30 → 28/30'], '成功 = 回転300〜420度・0.75秒以降に胴体が接地しない・最終高さ0.2m超'), 7)
play('wide_2100_m10_s+0.06_solid_tag.mp4', '③ 荷物10kg・失敗', ['wide 2100(PPO合計2100回)', '本物の箱(衝突あり)10kg、重心+6cm', '数値の荷物では成功でも、箱では高さが足りず頭から落ちる'])
hold(card_img('箱に合わせた追加の強化学習', ['10kgの箱を固定して、PPO 追加300回(合計2400回)'], None), 5)
play('box10_2400_m10_s+0.06_solid_tag.mp4', '④ 荷物10kg・成功', ['回転362度、最終高さ0.30m', '胴体の接地なし'])
hold(card_img('シミュレーターで考慮した物理条件', [
    '質量・重心:追加質量0〜10kg、重心の前後±6cmを学習中にランダム化',
    'モーター:位置制御(PD)のトルク。上限は股関節・太もも 23.7N·m膝 35.55N·m。ゲイン±20%、指令の遅れ0.02秒',
    '重力:9.81 m/s²(ばらつきなし)',
    '再現していないもの:速度に応じたトルク低下、発熱、脚や箱の破損(剛体)'], '重い荷物での「高さ不足」は、トルク上限が一因の可能性がある(未検証)'), 10)
hold(card_img('まとめ', ['荷物なしで成功 → 荷物10kgで失敗 → 荷物を条件に入れて再学習 → 成功', '重さ・重心・モーターの上限を考えることで、報酬設計と学習の条件が決まった', 'この動画に倍速はありません。スロー再生は画面に明記しています'], None), 6)
w.close(); print('ok', OUT)
