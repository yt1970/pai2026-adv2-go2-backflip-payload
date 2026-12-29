"""荷物の箱を Go2 の胴体に固定した URDF を作る(質量・慣性・衝突つき)。

箱は胴体リンクの上面(高さ 0.057m)に載せる。胴体リンクの重心が `shift` [m] だけ前後に
ずれるように、箱の前後位置 d を計算する。
  d = shift * (BASE_MASS + mass) / mass
"""
import importlib.util
import os

BASE_MASS = 6.921  # Go2 の base リンクの質量 [kg]
URDF_REL = 'urdf/go2/urdf/go2.urdf'


def find_genesis_dir():
    spec = importlib.util.find_spec('genesis')  # import せずに場所だけ調べる
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError('genesis が見つかりません')
    return list(spec.submodule_search_locations)[0]


def box_geometry(mass, shift):
    sz = 0.04 + 0.012 * mass
    return dict(d=shift * (BASE_MASS + mass) / mass, sx=0.24, sy=0.16, sz=sz, cz=0.057 + sz / 2)


def payload_link_xml(mass, shift):
    g = box_geometry(mass, shift)
    d, sx, sy, sz, cz = g['d'], g['sx'], g['sy'], g['sz'], g['cz']
    ixx, iyy, izz = mass / 12 * (sy**2 + sz**2), mass / 12 * (sx**2 + sz**2), mass / 12 * (sx**2 + sy**2)
    return f"""
  <link name="payload">
    <inertial><origin xyz="{d} 0 {cz}" rpy="0 0 0"/><mass value="{mass}"/>
      <inertia ixx="{ixx}" ixy="0" ixz="0" iyy="{iyy}" iyz="0" izz="{izz}"/></inertial>
    <visual><origin xyz="{d} 0 {cz}" rpy="0 0 0"/><geometry><box size="{sx} {sy} {sz}"/></geometry>
      <material name="payload_mat"><color rgba="1 0.55 0 1"/></material></visual>
    <collision><origin xyz="{d} 0 {cz}" rpy="0 0 0"/><geometry><box size="{sx} {sy} {sz}"/></geometry></collision>
  </link>
  <joint name="payload_joint" type="fixed"><parent link="base"/><child link="payload"/><origin xyz="0 0 0" rpy="0 0 0"/></joint>
"""


def install(mass, shift, out_name, genesis_dir=None):
    """箱つき URDF を Genesis のアセットに書き出し、env_cfg['urdf_path'] に入れる相対パスを返す。"""
    genesis_dir = genesis_dir or find_genesis_dir()
    src = os.path.join(genesis_dir, 'assets', URDF_REL)
    dst = os.path.join(os.path.dirname(src), out_name)
    with open(src) as f:
        txt = f.read()
    with open(dst, 'w') as f:
        f.write(txt.replace('</robot>', payload_link_xml(mass, shift) + '</robot>'))
    return 'urdf/go2/urdf/' + out_name
