#!/usr/bin/env python3
"""
福州大学《计算机网络》实验二 / 实验三 / 实验五 批量生成器 (build_exp235.py)
严格遵循 PLOTTER_MEMORY.md 全部规范：
  - 个人信息：计算机网络 / 计科 / 2024 / 崔良睿海（日期 year/month/day 全部留空！）
  - H3C Comware V7 完整配置命令零遗漏
  - 左页下半区原尺寸 1:1 大字手绘拓扑图（SW 方框+四向十字箭头，主机方框+V，路由器圆+×）
  - 防糊舒展大字（5.4mm + aspect_x=1.04 + 复杂字 1.08x）+ 同字不同形 + 随机不同风格划掉
  - 固定写死 Z = -15.00 mm + 3.0/3.4/4.2 mm 防拖墨抬笔 + 开头自动安全抬笔 G28 X Y
"""

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

sys.path.insert(0, "/Users/link/Downloads/打印机/plotter")
import vyper_plotter as vp
import fzu_template as fzu
import build_fzu_exp7 as exp7
import build_exp7_left_page as lp
import build_exp7_right_page as rp

Polyline = np.ndarray


def _link(polys: List[Polyline], p1: Tuple[float, float], p2: Tuple[float, float], pad1: float, pad2: float, offset_perp: float = 0.0):
    x1, y1 = p1
    x2, y2 = p2
    d = math.hypot(x2 - x1, y2 - y1)
    if d <= pad1 + pad2 + 0.5:
        return
    ux, uy = (x2 - x1) / d, (y2 - y1) / d
    px, py = -uy * offset_perp, ux * offset_perp
    polys.append(np.array([
        [x1 + ux * pad1 + px, y1 + uy * pad1 + py],
        [x2 - ux * pad2 + px, y2 - uy * pad2 + py],
    ], dtype=float))


def _router(polys: List[Polyline], cx: float, cy: float, r: float = 3.8):
    polys.append(exp7._circle(cx, cy, r, 20))
    d = r * 0.48
    polys.append(np.array([[cx - d, cy - d], [cx + d, cy + d]], dtype=float))
    polys.append(np.array([[cx - d, cy + d], [cx + d, cy - d]], dtype=float))


# ==============================================================================
# 1. 实验二拓扑图（任务三：PCA/PCB — SWA ==双Trunk== SWB — PCD/PCE）
# ==============================================================================
def build_exp2_topology() -> List[Polyline]:
    polys: List[Polyline] = []
    sw_w, sw_h = 8.6, 6.8
    host_w, host_h = 6.8, 5.8

    swa = (76.0, 48.0)
    swb = (142.0, 48.0)
    pca = (36.0, 64.0)
    pcb = (36.0, 31.0)
    pcd = (182.0, 64.0)
    pce = (182.0, 31.0)

    polys.extend(exp7._sw_icon(*swa, sw_w, sw_h))
    polys.extend(exp7._sw_icon(*swb, sw_w, sw_h))
    for pos in (pca, pcb, pcd, pce):
        polys.extend(exp7._host_icon(*pos, host_w, host_h))

    # SWA <-> SWB 双链路冗余（STP 防环）
    _link(polys, swa, swb, 4.4, 4.4, offset_perp=+1.6)
    _link(polys, swa, swb, 4.4, 4.4, offset_perp=-1.6)
    _link(polys, pca, swa, 3.8, 4.6)
    _link(polys, pcb, swa, 3.8, 4.6)
    _link(polys, pcd, swb, 3.8, 4.6)
    _link(polys, pce, swb, 3.8, 4.6)

    # 全部大字标注（中文 5.2mm / 英文 4.2~4.5mm）
    polys.extend(exp7._label("SWA", swa[0], swa[1] - 9.0, 4.5))
    polys.extend(exp7._label("SWB", swb[0], swb[1] - 9.0, 4.5))
    polys.extend(exp7._label("Trunk (双链路STP)", 109.0, 53.5, 4.5))
    polys.extend(exp7._label("VLAN10/20", 109.0, 40.0, 4.2))
    polys.extend(exp7._label("PCA 10.0.0.x", pca[0] + 6.0, pca[1] + 5.2, 4.2))
    polys.extend(exp7._label("VLAN10", pca[0], pca[1] - 8.2, 4.2))
    polys.extend(exp7._label("PCB (VLAN20)", pcb[0] + 4.0, pcb[1] - 8.2, 4.2))
    polys.extend(exp7._label("PCD 10.0.0.y", pcd[0] - 6.0, pcd[1] + 5.2, 4.2))
    polys.extend(exp7._label("VLAN10", pcd[0], pcd[1] - 8.2, 4.2))
    polys.extend(exp7._label("PCE (VLAN20)", pce[0] - 4.0, pce[1] - 8.2, 4.2))
    return polys


# ==============================================================================
# 2. 实验三拓扑图（RTA(lo0) — SW3/SW4 — SW1/SW2 — PC1~PC4）
# ==============================================================================
def build_exp3_topology() -> List[Polyline]:
    polys: List[Polyline] = []
    r_rt = 3.8
    sw_w, sw_h = 8.2, 6.4
    host_w, host_h = 6.4, 5.4

    rta = (108.0, 69.0)
    sw3 = (72.0, 53.5)
    sw4 = (144.0, 53.5)
    sw1 = (72.0, 36.5)
    sw2 = (144.0, 36.5)
    pcs = [
        ("PC1 V10", (36.0, 20.5), sw1),
        ("PC2 V20", (82.0, 20.5), sw1),
        ("PC3 V10", (134.0, 20.5), sw2),
        ("PC4 V20", (180.0, 20.5), sw2),
    ]

    _router(polys, *rta, r_rt)
    for sw in (sw3, sw4, sw1, sw2):
        polys.extend(exp7._sw_icon(*sw, sw_w, sw_h))
    for lbl, pos, sw in pcs:
        polys.extend(exp7._host_icon(*pos, host_w, host_h))
        _link(polys, sw, pos, 3.8, 3.3)
        polys.extend(exp7._label(lbl, pos[0], pos[1] - 7.8, 4.2))

    _link(polys, rta, sw3, r_rt, 4.4)
    _link(polys, rta, sw4, r_rt, 4.4)
    _link(polys, sw3, sw4, 4.2, 4.2)
    _link(polys, sw3, sw1, 3.3, 3.3)
    _link(polys, sw4, sw2, 3.3, 3.3)
    _link(polys, sw3, sw2, 4.8, 4.8)
    _link(polys, sw4, sw1, 4.8, 4.8)

    polys.extend(exp7._label("RTA (lo0:192.168.10.1)", 108.0, 74.2, 4.2))
    polys.extend(exp7._label(".20.0/24", 76.0, 63.5, 4.0))
    polys.extend(exp7._label(".30.0/24", 140.0, 63.5, 4.0))
    polys.extend(exp7._label("SW3(V10主)", 48.0, 52.5, 4.3))
    polys.extend(exp7._label("SW4(V20主)", 168.0, 52.5, 4.3))
    polys.extend(exp7._label("SW1", 57.0, 35.5, 4.2))
    polys.extend(exp7._label("SW2", 159.0, 35.5, 4.2))
    polys.extend(exp7._label("MSTP + VRRP", 108.0, 56.0, 4.0))
    return polys


# ==============================================================================
# 3. 实验五拓扑图（任务二：私网 PCA/PCB — SWA — RTB — RT1 — RT2 — PC3）
# ==============================================================================
def build_exp5_topology() -> List[Polyline]:
    polys: List[Polyline] = []
    r_rt = 3.8
    sw_w, sw_h = 8.4, 6.6
    host_w, host_h = 6.6, 5.6

    pca = (32.0, 62.0)
    pcb = (32.0, 34.0)
    swa = (66.0, 48.0)
    rtb = (104.0, 48.0)
    rt1 = (142.0, 62.0)
    rt2 = (180.0, 48.0)
    pc3 = (156.0, 22.0)

    polys.extend(exp7._sw_icon(*swa, sw_w, sw_h))
    for r in (rtb, rt1, rt2):
        _router(polys, *r, r_rt)
    for h in (pca, pcb, pc3):
        polys.extend(exp7._host_icon(*h, host_w, host_h))

    _link(polys, pca, swa, 3.8, 4.5)
    _link(polys, pcb, swa, 3.8, 4.5)
    _link(polys, swa, rtb, 4.3, r_rt)
    _link(polys, rtb, rt1, r_rt, r_rt)
    _link(polys, rt1, rt2, r_rt, r_rt)
    _link(polys, rt2, pc3, r_rt, 3.6)

    polys.extend(exp7._label("私网(默认路由)", 56.0, 71.0, 5.0))
    polys.extend(exp7._label("公网 OSPF Area 0", 150.0, 71.0, 4.6))
    polys.extend(exp7._label("PCA .40.1", 34.0, 66.8, 4.0))
    polys.extend(exp7._label("PCB .30.1", 34.0, 25.0, 4.0))
    polys.extend(exp7._label("SWA", 66.0, 38.8, 4.2))
    polys.extend(exp7._label("10.0.10.0", 85.0, 51.5, 3.8))
    polys.extend(exp7._label("RTB(NAT)", 104.0, 38.5, 4.2))
    polys.extend(exp7._label("RT1", 142.0, 53.5, 4.2))
    polys.extend(exp7._label("RT2", 180.0, 38.5, 4.2))
    polys.extend(exp7._label("PC3 20.0.30.1", 156.0, 13.5, 4.2))
    return polys


# ==============================================================================
# 三个实验的完整报告内容（日期全部留空！H3C Comware V7 命令零遗漏！）
# ==============================================================================
COMMON_HEADER = {
    "subject": "计算机网络",
    "major": "计算机科学与技术",
    "grade": "2024",
    "student_id": "",
    "class_name": "",
    "group": "",
    "name": "崔良睿海",
    "year": "",
    "month": "",
    "day": "",
    "partner": "",
}

EXPERIMENTS = [
    {
        "id": "exp2",
        "seed1": 2102,
        "seed2": 2202,
        "topo_fn": build_exp2_topology,
        "title": "实验2 交换表、VLAN与生成树 (H3C)",
        "purpose": (
            "1. 掌握 H3C 交换机 MAC 地址转发表自学习与数据帧转发机制；\n"
            "2. 掌握基于端口的 VLAN 划分、Trunk 干道及生成树 STP 防环配置。"
        ),
        "instruments": "PC 机（PCA/PCB/PCD/PCE）、H3C 交换机 SWA/SWB、双绞线及管理控制平台。",
        "principle": (
            "1. MAC自学习: 按源MAC学入接口,未知单播泛洪,已知单播转发。\n"
            "2. VLAN隔离: Access属单VLAN, Trunk透传多VLAN;同通不同不通。\n"
            "3. STP防环: 双链冗余选举根桥并阻塞冗余口,主链断自动切换。"
        ),
        "right_page": (
            "一、实验二 H3C 完整配置与验证命令\n"
            "1. PC检查(CMD): win+R -> cmd -> ipconfig /all -> ping 10.0.0.30\n"
            "2. 交换机基础与改名(SWA/SWB):\n"
            "   sys -> sysname SWA(SWB) -> display interface brief\n"
            "   int G1/0/x -> display this -> port link-mode bridge -> quit\n"
            "   display mac-address / reset mac-address (查看/清空交换表)\n"
            "3. 任务二 基于端口VLAN与Trunk配置(SWA/SWB):\n"
            "   sys -> vlan 10 -> quit -> vlan 20 -> quit\n"
            "   int G1/0/1->port link-type access->port access vlan 10\n"
            "   int G1/0/2->port link-type access->port access vlan 20\n"
            "   int G1/0/3->port link-type trunk->port trunk permit vlan all\n"
            "   display interface brief / display vlan (确认PVID与类型)\n"
            "   结论: 相同VLAN终端可以通信, 不同VLAN终端不能通信\n"
            "4. 任务三 双链路回路与STP防环(SWA/SWB):\n"
            "   int G1/0/4->port link-type trunk->port trunk permit vlan all\n"
            "   sys->stp global enable->stp mode rstp->display stp brief\n"
            "   角色状态: ROOT/DESI->FORWARDING, ALTE->DISCARDING\n"
            "   可靠性: int G1/0/x(ROOT口)->shutdown->阻塞口切换仍连通\n"
            "5. 常用: 回系统视图 quit / 查历史命令 上下方向键 / save"
        ),
    },
    {
        "id": "exp3",
        "seed1": 2103,
        "seed2": 2203,
        "topo_fn": build_exp3_topology,
        "title": "实验3 MSTP、VRRP与静态路由 (H3C)",
        "purpose": (
            "1. 掌握 H3C 企业网 VLAN 划分、MSTP 多实例负载均衡与根桥指定；\n"
            "2. 掌握 VRRP 网关冗余备份及三层静态路由实现全网互通。"
        ),
        "instruments": "PC1~PC4、H3C 接入交换机 SW1/SW2、三层交换机 SW3/SW4、路由器 RTA 及 HCL。",
        "principle": (
            "1. MSTP分流: 域hello修订1,实例10绑V10(SW3根),实例20绑V20(SW4根)。\n"
            "2. VRRP冗余: 组1(.10.254,SW3主)、组2(.20.254,SW4主)双活备份。\n"
            "3. 静态路由: SW3/SW4与RTA互配静态路由,实现PC直达LoopBack0。"
        ),
        "right_page": (
            "一、实验三 H3C 完整配置与验证命令\n"
            "1. VLAN与Trunk(SW1~4): sys -> vlan 10 -> quit -> vlan 20\n"
            "   [SW1/2] int G1/0/1 -> port link-type access -> port access vlan 10\n"
            "   [SW1/2] int G1/0/2 -> port link-type access -> port access vlan 20\n"
            "   [互联口] port link-type trunk -> port trunk permit vlan all\n"
            "2. MSTP域与根桥(SW1~SW4全域配置完全一致):\n"
            "   stp global enable -> stp region-configuration -> region-name hello\n"
            "   revision-level 1 -> instance 10 vlan 10 -> instance 20 vlan 20\n"
            "   active region-configuration -> quit -> display stp brief\n"
            "   [SW3] stp instance 10 root primary  [SW4] stp instance 20 root primary\n"
            "3. VRRP双活网关(SW3/SW4):\n"
            "   [SW3] int Vlan-int 10 -> ip add 10.0.10.252 24 -> vrrp vrid 1\n"
            "   virtual-ip 10.0.10.254 -> priority 120 (Vlan20:.20.252 vip .254)\n"
            "   [SW4] int Vlan-int 20 -> ip add 10.0.20.253 24 -> vrrp vrid 2\n"
            "   virtual-ip 10.0.20.254 -> priority 120 (Vlan10:.10.253 vip .254)\n"
            "4. 三层口、LoopBack0与静态路由(SW3/SW4/RTA):\n"
            "   [SW3/4] int G1/0/4 -> port link-mode route -> ip add 192.168.20(30).2 24\n"
            "   [RTA] G0/0:.20.1/24 G0/1:.30.1/24 -> int Lo0 -> ip add 192.168.10.1 32\n"
            "   [SW3/4] ip route-static 192.168.10.1 32 192.168.20(30).1\n"
            "   [RTA] ip route-static 10.0.10.0 24 192.168.20.2 (10.0.20.0->.30.2)\n"
            "   验证: display vrrp verbose / display ip routing-table / ping"
        ),
    },
    {
        "id": "exp5",
        "seed1": 2105,
        "seed2": 2205,
        "topo_fn": build_exp5_topology,
        "title": "实验5 RIPv2、OSPF与NAT配置 (H3C)",
        "purpose": (
            "1. 掌握 H3C 动态路由 RIPv2 与单区域 OSPF (Area 0) 路由配置与查看；\n"
            "2. 掌握静态默认路由及出口路由器 ACL + Easy IP 实现私网访问公网。"
        ),
        "instruments": "PC 机（PCA/PCB/PC3/PCD）、三层交换机 SWA、路由器 RTB/RT1/RT2 及 HCL 平台。",
        "principle": (
            "1. RIPv2: 关闭汇总后宣告主类网段,实现SWA与RTB无类子网动态学习。\n"
            "2. OSPF Area 0: 公网互学路由,RTB不宣告私网实现内外路由隔离。\n"
            "3. 默认路由+Easy IP: 私网默认指RTB,出口ACL 2000+nat outbound出网。"
        ),
        "right_page": (
            "一、任务一 RIPv2动态路由配置(SWA/RTB)\n"
            "1. 接口路由模式与IP: display interface brief / display ip int brief\n"
            "   [SWA] int G1/0/1 -> port link-mode route -> ip add 10.0.30.254 24\n"
            "   [SWA] int G1/0/2 -> port link-mode route -> ip add 10.0.50.1 24\n"
            "   [RTB] G0/0:10.0.50.2/24  G0/1:10.0.40.254/24\n"
            "2. 启动RIPv2: [SWA/RTB] rip 1 -> version 2 -> undo summary\n"
            "   network 10.0.0.0 -> display ip routing-table -> ping 连通\n"
            "二、任务二 OSPF单区域 + 静态默认路由 + Easy IP\n"
            "3. 接口IP配置(SWA三口均设 port link-mode route):\n"
            "   [SWA] G1/0/1:.40.254  G1/0/2:.30.254  G1/0/3:10.0.10.1/24\n"
            "   [RTB] G0/0:10.0.10.2/24  G0/1:20.0.10.1/24\n"
            "   [RT1] G0/0:20.0.10.2/24  G0/1:20.0.20.1/24\n"
            "   [RT2] G0/1:20.0.20.2/24  G0/2:20.0.30.254/24\n"
            "4. 静态默认路由: [SWA] ip route-static 0.0.0.0 0 10.0.10.2\n"
            "   [RTB] ip route-static 0.0.0.0 0 10.0.10.1\n"
            "5. 公网OSPF Area 0 (注意: RTB严禁宣告私网10.x网段!):\n"
            "   [RTB] ospf 1 router-id 3.3.3.3 -> area 0 -> net 20.0.10.0 0.0.0.255\n"
            "   [RT1] ospf 1 router-id 1.1.1.1 -> area 0 -> net .10.0/.20.0 0.0.0.255\n"
            "   [RT2] ospf 1 router-id 2.2.2.2 -> area 0 -> net .20.0/.30.0 0.0.0.255\n"
            "6. Easy IP NAT(RTB): acl basic 2000 -> rule 0 permit source 10.0.30.0\n"
            "   0.0.0.255 -> rule 1 permit source 10.0.40.0 0.0.0.255\n"
            "   [RTB] int G0/1 -> nat outbound 2000 -> dis acl 2000 / dis cur"
        ),
    },
]


def build_one(exp: dict, cal: dict):
    eid = exp["id"]
    ref = cal["machine_home_ref"]
    affine_xy = np.asarray(ref["affine_xy_3x2"], dtype=float)
    fixed_z_down = float(cal.get("fixed_z_down", -15.0))
    ox, oy = [float(v) for v in cal.get("xy_offset_mm", [0.0, 0.0])]
    p1 = ref["p1_major_left"]
    sx, sy = float(cal["sx"]), float(cal["sy"])
    cdx, cdy = float(cal["dx"]), float(cal["dy"])

    # ---------- Page 1 (Left Page) ----------
    data1 = dict(COMMON_HEADER)
    data1.update({
        "title": exp["title"],
        "purpose": exp["purpose"],
        "instruments": exp["instruments"],
        "principle": exp["principle"],
        "right_page": "",
    })
    orig_loader = fzu.load_fzu_paper_calibration
    orig_purp = dict(fzu.PURPOSE_BOX)
    orig_inst = dict(fzu.INSTRUMENTS_BOX)
    orig_princ = dict(fzu.PRINCIPLE_BOX)
    fzu.load_fzu_paper_calibration = lambda: {"sx": 1.0, "sy": 1.0, "dx": 0.0, "dy": 0.0, "calibrated": False}
    try:
        fzu.PURPOSE_BOX.update(dict(first_x=49.5, x0=21.0, x1=202.0, y_start=169.5, y_min=155.0, line_pitch=8.2))
        fzu.INSTRUMENTS_BOX.update(dict(first_x=49.5, x0=21.0, x1=202.0, y_start=148.5, y_min=131.0, line_pitch=8.2))
        fzu.PRINCIPLE_BOX.update(dict(first_x=21.0, x0=21.0, x1=202.0, y_start=121.0, y_min=76.0, line_pitch=8.6))
        left_tpl, _, meta1 = fzu.build_fzu_report_polylines(
            data1, font_key="pen", body_font_mm=6.2, humanize=0.50, seed=exp["seed1"], typos_left=2, typos_right=0
        )
    finally:
        fzu.PURPOSE_BOX.update(orig_purp)
        fzu.INSTRUMENTS_BOX.update(orig_inst)
        fzu.PRINCIPLE_BOX.update(orig_princ)
        fzu.load_fzu_paper_calibration = orig_loader

    for w in meta1["warnings"]:
        print(f"  [{eid} P1 警告] {w}")

    topo_tpl = exp["topo_fn"]()
    all_tpl1 = left_tpl + topo_tpl

    left_a4 = []
    for p in all_tpl1:
        q = p.copy()
        q[:, 0] = q[:, 0] * sx + cdx
        q[:, 1] = 297.0 - (297.0 - q[:, 1]) * sy + cdy
        left_a4.append(q)
    out_png1 = f"/Users/link/Downloads/打印机/plotter/preview_fzu_{eid}_page1.png"
    lp.render_page1_only_preview(left_a4, out_png1, cal)

    mapped1 = []
    for p in all_tpl1:
        if len(p) < 2:
            continue
        p_s = vp.simplify_polyline(p, 0.10)
        xy = np.hstack([p_s, np.ones((len(p_s), 1))]) @ affine_xy
        xy[:, 0] += ox
        xy[:, 1] += oy
        mapped1.append(xy)
    mpts1 = np.vstack(mapped1)
    assert 2.0 <= mpts1[:, 0].min() and mpts1[:, 0].max() <= 235.0 and 0.0 <= mpts1[:, 1].min() and mpts1[:, 1].max() <= 240.0, (
        f"{eid} P1 超界: X=[{mpts1[:,0].min():.1f},{mpts1[:,0].max():.1f}] Y=[{mpts1[:,1].min():.1f},{mpts1[:,1].max():.1f}]"
    )
    gcode1, st1 = vp.polylines_to_gcode_plane(
        mapped1, fixed_z=fixed_z_down, home_xy_first=True,
        short_lift=3.0, normal_lift=3.4, long_lift=4.2, finish_z=fixed_z_down + 10.0,
        draw_speed=3200.0, travel_speed=4800.0, z_speed=960.0, z_accel=150,
        park_xy=(float(p1[0]) + ox, float(p1[1]) + oy),
    )
    out_gc1 = Path(f"/Users/link/Downloads/打印机/plotter/fzu_{eid}_page1_fast.gcode")
    out_gc1.write_text("\n".join(gcode1) + "\n", encoding="utf-8")
    print(f"[{eid} 第一面 OK] X=[{mpts1[:,0].min():.1f},{mpts1[:,0].max():.1f}] Y=[{mpts1[:,1].min():.1f},{mpts1[:,1].max():.1f}] | {st1['strokes']} 笔 | ~{st1['est_sec']/60:.1f} min -> {out_gc1.name}")

    # ---------- Page 2 (Right Page) ----------
    orig_box = dict(fzu.RIGHT_PAGE_BOX)
    fzu.load_fzu_paper_calibration = lambda: {"sx": 1.0, "sy": 1.0, "dx": 0.0, "dy": 0.0, "calibrated": False}
    try:
        # 大号清晰防糊字号：exp2 用 6.0mm（横向1.08+复杂字1.08x 达 6.5mm），其余用 5.6mm
        p2_size = 6.0 if eid == "exp2" else 5.6
        p2_pitch = 8.6 if eid == "exp2" else 8.2
        fzu.RIGHT_PAGE_BOX.update(dict(first_x=215.0, x0=215.0, x1=419.0, y_start=260.0, y_min=50.0, line_pitch=p2_pitch))
        _, right_tpl, meta2 = fzu.build_fzu_report_polylines(
            {"right_page": exp["right_page"]}, font_key="pen", body_font_mm=p2_size, humanize=0.50, seed=exp["seed2"], typos_left=0, typos_right=3
        )
    finally:
        fzu.RIGHT_PAGE_BOX.update(orig_box)
        fzu.load_fzu_paper_calibration = orig_loader

    for w in meta2["warnings"]:
        print(f"  [{eid} P2 警告] {w}")

    right_a4 = []
    for p in right_tpl:
        q = p.copy()
        q[:, 0] = (q[:, 0] - 210.0) * sx + cdx
        q[:, 1] = 297.0 - (297.0 - q[:, 1]) * sy + cdy
        right_a4.append(q)
    out_png2 = f"/Users/link/Downloads/打印机/plotter/preview_fzu_{eid}_page2.png"
    rp.render_page2_only_preview(right_a4, out_png2, cal)

    mapped2 = []
    for p in right_tpl:
        if len(p) < 2:
            continue
        p_s = vp.simplify_polyline(np.column_stack([p[:, 0] - 210.0, p[:, 1]]), 0.10)
        xy = np.hstack([p_s, np.ones((len(p_s), 1))]) @ affine_xy
        xy[:, 0] += ox
        xy[:, 1] += oy
        mapped2.append(xy)
    mpts2 = np.vstack(mapped2)
    assert 0.0 <= mpts2[:, 0].min() and mpts2[:, 0].max() <= 235.0 and 0.0 <= mpts2[:, 1].min() and mpts2[:, 1].max() <= 242.0, (
        f"{eid} P2 超界: X=[{mpts2[:,0].min():.1f},{mpts2[:,0].max():.1f}] Y=[{mpts2[:,1].min():.1f},{mpts2[:,1].max():.1f}]"
    )
    gcode2, st2 = vp.polylines_to_gcode_plane(
        mapped2, fixed_z=fixed_z_down, home_xy_first=True,
        short_lift=3.0, normal_lift=3.4, long_lift=4.2, finish_z=fixed_z_down + 10.0,
        draw_speed=3200.0, travel_speed=4800.0, z_speed=960.0, z_accel=150,
        park_xy=(float(p1[0]) + ox, float(p1[1]) + oy),
    )
    out_gc2 = Path(f"/Users/link/Downloads/打印机/plotter/fzu_{eid}_page2_fast.gcode")
    out_gc2.write_text("\n".join(gcode2) + "\n", encoding="utf-8")
    print(f"[{eid} 第二面 OK] X=[{mpts2[:,0].min():.1f},{mpts2[:,0].max():.1f}] Y=[{mpts2[:,1].min():.1f},{mpts2[:,1].max():.1f}] | {st2['strokes']} 笔 | ~{st2['est_sec']/60:.1f} min -> {out_gc2.name}")


def main():
    cal = json.loads(Path("/Users/link/Downloads/打印机/plotter/fzu_paper_calibration.json").read_text(encoding="utf-8"))
    for exp in EXPERIMENTS:
        print(f"\n========== 生成 {exp['id'].upper()}: {exp['title']} ==========")
        build_one(exp, cal)


if __name__ == "__main__":
    main()
