"""Moving-camera registration for the Vyper. All distances are machine mm."""
import base64
import io
import json
import math
import re
import secrets
import subprocess
from pathlib import Path
import threading
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SIZE = (1280, 720)
CENTER = np.array(SIZE) / 2
HALF = 64
SEARCH = 96


def require(test, msg):
    if not test:
        raise ValueError(msg)


def gray(jpeg):
    with Image.open(io.BytesIO(jpeg)) as im:
        require(im.size == SIZE, "镜头分辨率变化，请重新标定")
        return np.asarray(im.convert("L")).copy()


def fit_camera(tip, samples):
    """Four views of one stationary mark. XY(mark) = carriage XY + B @ [du,dv,1]."""
    require(len(samples) == 4, "同一点需要四次采样")
    poses = np.array([s["pose"] for s in samples], float)
    uv = np.array([s["uv"] for s in samples], float) - CENTER
    require(np.ptp(poses[:, 2]) < .06, "四次拍照必须保持同一 Z")
    require(np.linalg.svd(poses[:, :2] - poses[:, :2].mean(0), compute_uv=False)[1] >= 3,
            "请沿 X、Y 两个方向分别移动至少 5 mm")
    design = np.column_stack([uv, np.ones(4)])
    delta = np.asarray(tip[:2]) - poses[:, :2]
    b = np.linalg.lstsq(design, delta, rcond=None)[0].T
    scales = np.linalg.svd(b[:, :2], compute_uv=False)
    residual = np.linalg.norm(design @ b.T - delta, axis=1).max()
    require(.005 < scales.min() and scales.max() < .3 and scales.max()/scales.min() < 2.2,
            "标定比例异常，请确认四次都点中同一个标志")
    require(residual < .18 and np.linalg.norm(b[:, 2]) < 100, "标定残差或笔尖偏移过大，请重采")
    return dict(matrix=b.tolist(), z=float(poses[:, 2].mean()), residual=float(residual))


def world(cal, pose, uv):
    return np.asarray(pose[:2]) + np.asarray(cal["matrix"]) @ np.r_[np.asarray(uv)-CENTER, 1]


def patch_at(img, uv):
    x, y = uv
    require(HALF+SEARCH <= x <= SIZE[0]-HALF-SEARCH and HALF+SEARCH <= y <= SIZE[1]-HALF-SEARCH,
            "请选取内框中的特征")
    tile = img[y-HALF:y+HALF, x-HALF:x+HALF]
    require(tile.std() > 10, "特征对比度太低，请选择清晰的字或不对称角标")
    return tile


def match(img, uv, template):
    """Zero-mean normalized correlation. Reject edges and competing peaks."""
    x, y = uv
    h = HALF+SEARCH
    roi = img[y-h:y+h, x-h:x+h].astype(float)
    t = template.astype(float) - template.mean()
    n = HALF*2
    def sums(a):
        v = np.pad(a, ((1,0),(1,0))).cumsum(0).cumsum(1)
        return v[n:, n:] - v[:-n, n:] - v[n:, :-n] + v[:-n, :-n]
    power = np.maximum(sums(roi**2) - sums(roi)**2/(n*n), 0)
    corr = np.fft.irfft2(np.fft.rfft2(roi)*np.fft.rfft2(t, s=roi.shape, axes=(0,1)).conj())
    score = corr[:power.shape[0], :power.shape[1]] / np.sqrt(np.maximum(power*(t*t).sum(), 1))
    j, i = np.unravel_index(score.argmax(), score.shape)
    best = float(score[j, i])
    require(best >= .78 and max(abs(i-SEARCH), abs(j-SEARCH)) < SEARCH-2,
            f"定位标志丢失或超出搜索范围（匹配 {best:.2f}）")
    score[max(0,j-10):j+11, max(0,i-10):i+11] = -1
    require(best-score.max() > .06, "特征重复，无法唯一定位，请换用不同的角标")
    return np.array([i-SEARCH, j-SEARCH]), best


def rigid(src, dst):
    a, b = np.asarray(src), np.asarray(dst)
    x, y = a.mean(0), b.mean(0)
    require(np.linalg.svd(a-x, compute_uv=False)[1] >= 15, "三个标志请分散放置，避免共线")
    u, _, vt = np.linalg.svd((a-x).T @ (b-y))
    r = vt.T @ u.T
    offset = y-r@x
    angle = math.degrees(math.atan2(r[1,0], r[0,0]))
    err = np.linalg.norm(a@r.T+offset-b, axis=1).max()
    require(np.linalg.det(r)>0 and abs(angle) <= 1.5 and err <= .25 and
            np.linalg.norm(a-b,axis=1).max() <= 4, "纸张偏移、旋转或三点残差超限，重新固定后复核")
    return r, offset, dict(angle=round(angle,3), residual=round(float(err),3),
                            shift=np.round(y-x,3).tolist())


def blank_pixels(before, paths, cal, station):
    """Verify there is enough visible blank paper at the expected stroke positions."""
    b = np.array(cal["matrix"])
    inverse = np.linalg.inv(b[:, :2])
    mask = Image.new("L", SIZE)
    draw = ImageDraw.Draw(mask)
    for path in paths:
        uv = (np.array(path)-station-b[:,2])@inverse.T+CENTER
        require(np.all((uv > 40) & (uv < np.array(SIZE)-40)), "目标笔迹超出相机可视范围")
        draw.line([tuple(p) for p in uv], fill=1, width=1)
    yy, xx = np.nonzero(np.asarray(mask))
    valid = before[yy,xx] > 95
    require(valid.sum() >= max(12, .6*len(xx)), "可检测的空白纸面不足")
    return yy[valid], xx[valid]


def ink(before, after, paths, cal, station):
    """Look for newly darkened pixels along expected lines, not existing printed rules."""
    yy, xx = blank_pixels(before, paths, cal, station)
    b = np.array(cal["matrix"])
    inverse = np.linalg.inv(b[:, :2])
    scale = np.linalg.norm(inverse,axis=0).mean()
    change = before.astype(np.int16)-after
    illumination = np.median(change[::8,::8])
    require(abs(illumination)<28 and np.mean(np.abs(change[::4,::4]-illumination)>40)<.18,
            "曝光或背景变化过大，检查镜头、纸张")
    # Blur the difference image to give the middle of a pen line a higher score.
    delta = np.clip(change-illumination-15, 0, 255).astype('uint8')
    blurred = np.asarray(Image.fromarray(delta).filter(ImageFilter.GaussianBlur(float(max(1.,.12*scale)))))
    limit = min(35, max(4,round(.9*scale)))
    take = slice(None,None,max(1,len(xx)//450))
    scores = np.array([[blurred[yy[take]+j,xx[take]+i].mean() for i in range(-limit,limit+1)]
                       for j in range(-limit,limit+1)])
    j, i = np.unravel_index(scores.argmax(), scores.shape)
    dx, dy = int(i)-limit, int(j)-limit
    coverage = float((blurred[yy+dy,xx+dx]>14).mean())
    require(coverage >= .72 and scores.max()>24, f"疑似断墨或漏写，笔迹覆盖 {coverage:.0%}，请人工复核")
    # A short missing stroke can be hidden by a high whole-group score.
    for path in paths:
        uv=(np.asarray(path)-station-b[:,2])@inverse.T+CENTER
        xy=np.concatenate([np.linspace(a,c,max(2,int(np.linalg.norm(c-a)))) for a,c in zip(uv,uv[1:])])
        x,y=np.rint(xy).astype(int).T
        clean=before[y,x]>95
        if clean.sum() >= 6:
            require(np.mean(blurred[y[clean]+dy,x[clean]+dx]>14) >= .55,
                    "疑似单笔漏写，请复核本组，不自动补写")
    error = b[:,:2] @ [dx, dy]
    require(max(abs(dx),abs(dy))<limit and np.linalg.norm(error) <= .55, "笔迹偏差超限，检查松动或纸张移动")
    peaks = np.argwhere(scores >= scores.max()*.95)
    # A single straight stroke cannot determine displacement along its tangent.
    certain = np.linalg.norm(np.ptp(peaks,axis=0)) < .38*scale
    return error, dict(coverage=round(coverage,3), error=np.round(error,3).tolist(), certain=bool(certain))


def strokes(text):
    """Compile only the fixed-Z XY paths. Never forward uploaded machine commands."""
    result, current, start = [], None, None
    down, up = None, None
    absolute = metric = False
    for no, raw in enumerate(text.splitlines(),1):
        line = raw.partition(';')[0].strip().upper()
        if not line:
            continue
        why = f"第 {no} 行不符合固定 Z、绝对坐标写字格式"
        if line == "G21":
            metric=True
            continue
        if line == "G90":
            absolute=True
            continue
        if re.fullmatch(r'M211 S0|M201( [XYZ][0-9.]+)+|M400|M300( [SP][0-9.]+)+|G28 X Y',line):
            require(current is None and (not line.startswith('G28') or not result),why)
            continue
        parts = line.split()
        require(metric and absolute and parts[0] in ('G0','G1') and len(parts)>1,why)
        values = {}
        for field in parts[1:]:
            require(re.fullmatch(r'[XYZF]-?\d+(\.\d+)?',field) and field[0] not in values,why)
            values[field[0]]=float(field[1:])
        values.pop('F',None)
        if set(values)=={'Z'}:
            z = values['Z']
            if parts[0]=='G0':
                if current is not None:
                    require(len(current)>1 and z>=down+1,why)
                    result.append(current)
                    current=None
                    start=None
                up=z
            else:
                require(current is None and start is not None and up is not None and up>=z+1,why)
                if down is None:
                    down=z
                require(abs(z-down)<.001,why)
                current=[start]
        else:
            require(set(values)=={'X','Y'},why)
            p=[values['X'],values['Y']]
            require(min(p)>=0 and max(p)<=245,why)
            if parts[0]=='G0':
                require(current is None and up is not None,why)
                start=p
            else:
                require(current is not None,why)
                current.append(p)
    require(result and current is None,"没有完整笔画或文件末尾未抬笔")
    return result


def power_ok():
    tool = Path("/usr/bin/vcgencmd")
    if not tool.exists():
        return None
    try:
        result = subprocess.check_output([str(tool), "get_throttled"], timeout=1, text=True)
        return (int(result.strip().split("=")[-1], 16) & 1) == 0
    except (OSError, ValueError, subprocess.SubprocessError):
        return False


class Vision:
    def __init__(self, camera, serial, jobs, directory):
        self.camera, self.serial, self.jobs = camera, serial, jobs
        self.directory = directory
        self.lock = threading.RLock()
        self.owner = None
        self.busy = False
        self.stop_flag = threading.Event()
        self.pause_flag = threading.Event()
        self.frames = {}
        self.state = {"phase":"待机"}
        self.ticket = None
        self.power = power_ok
        self.last_power = 0.0
        self.power_state = None

    def profile(self, key):
        require(key in ('fzu_1','fzu_2','a4_1','a4_2'), "请选择纸张和页码")
        path = self.directory / (key+'.json')
        return path, json.loads(path.read_text()) if path.exists() else {"samples":[], "marks":[]}

    def _voltage(self, force=False):
        if force or time.monotonic()-self.last_power > 2:
            self.power_state=self.power()
            self.last_power=time.monotonic()
        return self.power_state

    def auto_profile(self):
        path = self.directory / "automatic.json"
        return path, json.loads(path.read_text()) if path.exists() else {}

    def status(self, key):
        with self.lock:
            _, p = self.profile(key)
            return dict(automatic=self.auto_profile()[1],busy=self.busy, state=self.state, power=self._voltage(), tip=p.get("tip"), samples=len(p["samples"]),
                        marks=[m["xy"] for m in p["marks"]], cal=p.get("cal"), revision=p.get("revision"))

    def _send(self, cmd):
        require(not self.stop_flag.is_set(), "已停止")
        reply = self.serial.send_gcode(cmd, timeout=45)
        require(any(v.lower().startswith("ok") for v in reply.splitlines()) and
                "error:" not in reply.lower(), "主板未确认 "+cmd)
        return reply

    def _pose(self):
        self._send("M400")
        line = self._send("M114")
        match_xyz = re.search(r"X:([-\d.]+)\s+Y:([-\d.]+)\s+Z:([-\d.]+)", line)
        require(match_xyz,"主板未返回 XYZ")
        return [float(v) for v in match_xyz.groups()]

    def _frame(self):
        cam = self.camera
        cam.ensure_started()
        with cam.cond:
            seq, settled = cam.frame_seq, time.monotonic()+.32
            require(cam.cond.wait_for(lambda: cam.frame_seq >= seq+4 and cam.frame_time >= settled, 7),
                    "摄像头没有新画面")
            return cam.latest_frame

    def _record(self, key, data):
        path, p = self.profile(key)
        op=data["op"]
        if op in ("reset","tip"):
            p={"marks":[],"samples":[]}
            if op=="tip":
                p['tip']=self._pose()
        else:
            entry=self.frames.get(data.get("token"))
            require(entry and time.monotonic()-entry[0]<180 and entry[1]==key, "照片已过期，请重新拍照")
            _,_,pose,jpeg=entry
            uv=[int(data["u"]),int(data["v"])]
            require(0<=uv[0]<1280 and 0<=uv[1]<720,"点击位置超出图像")
            if op=='sample':
                require("tip" in p and len(p["samples"])<4,"请先记录笔尖或重新开始")
                x,y=uv
                region=gray(jpeg)[max(0,y-36):y+36,max(0,x-36):x+36]
                require(region.std()>10 and np.mean(region>95)>.25,"请点清晰、有白色背景的标记")
                p["samples"].append(dict(uv=uv,pose=pose))
                if len(p["samples"])==4:
                    p['cal']=fit_camera(p['tip'],p['samples'])
            elif op=='mark':
                require("cal" in p and abs(p["cal"]["z"]-pose[2])<.06, "请回到标定拍照高度")
                im=gray(jpeg)
                tile=patch_at(im,uv)
                match(im,uv,tile)
                xy=world(p["cal"],pose,uv)
                require(all(np.linalg.norm(xy-m['xy'])>25 for m in p['marks']),"标志相距至少 25 mm")
                require(len(p['marks'])<3,"请先重置纸张基准")
                p['marks'].append(dict(pose=pose,uv=uv,xy=xy.tolist(),tile=base64.b64encode(tile.tobytes()).decode()))
                if len(p['marks'])==3:
                    pts=[m['xy'] for m in p['marks']]
                    rigid(pts,pts)
            else:
                raise ValueError("未知操作")
            self.frames.pop(data['token'],None)
        self._save(path,p)

    def _save(self,path,p):
        self.ticket=None
        p["revision"]=secrets.token_hex(8)
        self.directory.mkdir(exist_ok=True)
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(p,allow_nan=False))
        tmp.replace(path)

    def stop(self):
        self.stop_flag.set()
        self.serial.emergency_stop()

    def _report(self, **updates):
        with self.lock:
            self.state = {**self.state, **updates}

    def command(self, data):
        key,op=data.get("key"),data["op"]
        if op=="stop":
            if self.busy:
                self.stop()
            return {}
        if op=="pause":
            self.pause_flag.set()
            return {}
        with self.lock:
            require(not self.busy and not self.jobs.active and not self.jobs.paused and not (self.jobs.thread and self.jobs.thread.is_alive()),"请先结束当前任务")
            self.busy=True
            self.owner=threading.current_thread()
            self.stop_flag.clear()
            self.pause_flag.clear()
        started=False
        try:
            path,p=self.profile(key)
            if op=="capture":
                pose=self._pose()
                jpeg=self._frame()
                require(np.max(np.abs(np.subtract(self._pose(),pose)))<.04,"拍摄中发生移动")
                token=secrets.token_hex(12)
                im=gray(jpeg)
                central=im[160:-160:4,160:-160:4]
                bright=float(np.mean(central>95))
                warning=("画面偏暗或没有白纸，请铺纸并补光。" if bright < .4 else
                         "对比度不足，请将清晰角标放入框内。" if central.std()<10 else "")
                self.frames={token:(time.monotonic(),key,pose,jpeg)}
                return dict(token=token,pose=pose,warning=warning,image=base64.b64encode(jpeg).decode())
            if op in ("tip","reset","mark","sample","clearMarks","undo"):
                require(data.get("revision")==p.get("revision"), "数据已更新，请刷新")
                if op=="clearMarks":
                    p["marks"]=[]
                    self._save(path,p)
                elif op=="undo":
                    if p["marks"]:
                        p["marks"].pop()
                    elif p["samples"]:
                        p["samples"].pop()
                        p.pop("cal",None)
                    self._save(path,p)
                else:
                    self._record(key,data)
                self.state={"phase":"基准已更新"}
                return {}
            if op in ("autoCal","autoScan","autoWrite","autoPlan"):
                _,p=self.auto_profile()
                require(data.get("autoRevision")==p.get("revision"),"自动标定已变化，请刷新")
                p.update(auto=key,marks=[])
                require(op=="autoCal" or "cal" in p,"请先用废纸完成自动标定")
                if op in ("autoCal","autoScan"):
                    require(data.get("confirmed") is True and self._voltage(True) is True,"请确认归零、净空和供电")
                    fz=None
                    if op=="autoCal":
                        fz=float(data["fixedZ"])
                        require(-30<=fz<=50 and data.get("scrap") is True,"请确认废纸和实测书写高度")
                    self.ticket=None
                    self.state=dict(phase="准备自动测量",key=key)
                    worker=threading.Thread(target=self._run,args=(op,p,[],fz,None,None),daemon=True)
                    self.owner=worker
                    worker.start()
                    started=True
                    return {}
            else:
                require(op in ("plan","check","write"),"未知操作")
                require(len(p["marks"])==3 and data.get('revision')==p.get('revision'),"基准不完整或已更新")
            cal=p['cal']
            paths=strokes(data["text"])
            require(isinstance(data.get("first",1),int),"起始笔序应为整数")
            n=int(data.get("first",1))-1
            require(0<=n<len(paths),"起始笔序超出范围")
            level=data["level"]
            require(level in ("paper","ink","correct"),"检测方式无效")
            fz=float(data['fixedZ'])
            require(-30<=fz<=50 and 2<=cal['z']-fz<=10, "拍照 Z 必须高于书写 Z 2 至 10 mm")
            arr=np.vstack(paths[n:])
            require(np.isfinite(arr).all() and arr.min()>=0 and arr.max()<=245,"轨迹超界")
            if p.get('auto'):
                require(abs(fz-cal['down'])<.06,"书写 Z 与自动标定不一致，请核对或重做标定")
                if key!='fzu_1':
                    require(arr[:,0].min()>=16 and arr[:,0].max()<=224 and arr[:,1].max()<=234,
                            "文件不在标准纸面内，请按左上角 X15 Y235 排版并保留 1 mm 边距")
            groups=self._groups(paths,n,cal,level)
            summary=dict(total=len(paths),groups=len(groups),bbox=np.round([arr.min(0),arr.max(0)],2).tolist(),
                         height=cal['z'],fixedZ=fz)
            if op in ("plan","autoPlan"):
                return summary
            require(self._voltage(True) is True,"检测到欠压或供电状态未知，已禁止视觉运动")
            require(data.get('confirmed') is True,"请确认归零、固定纸张和检查高度")
            require(all(0<=v<=245 for m in p["marks"] for v in m["pose"][:2]),"基准位置超界")
            import hashlib
            fingerprint=(key,p['revision'],hashlib.sha256(data['text'].encode()).hexdigest(),level,fz,n)
            if op=="write":
                require(self.ticket and self.ticket[0]==fingerprint and time.monotonic()-self.ticket[1]<300,
                        "请先完成同一任务的抬笔复检（有效期 5 分钟）")
            self.ticket=None
            self.state=dict(phase="准备复检",key=key,completed=n,level=level,**summary)
            worker=threading.Thread(target=self._run,args=(op,p,groups,fz,level,fingerprint),daemon=True)
            self.owner=worker
            worker.start()
            started=True
            return summary
        finally:
            if not started:
                with self.lock:
                    self.owner=None
                    self.busy=False

    @staticmethod
    def _groups(paths,n,cal,level):
        # Keep every verified stroke wholly inside the camera's field.
        groups=[]
        while n<len(paths):
            start=n
            lo,hi=np.array([1e6,1e6]),np.array([-1e6,-1e6])
            while n<min(start+(80 if level=='paper' else 20),len(paths)):
                a=np.asarray(paths[n])
                low,high=np.minimum(lo,a.min(0)),np.maximum(hi,a.max(0))
                if level!='paper':
                    try:
                        Vision._station(cal,low,high)
                    except ValueError as e:
                        require(n>start,f"第 {n+1} 笔超出可拍范围，可选仅纸张模式")
                        break
                lo,hi=low,high
                n+=1
            groups.append((start,paths[start:n]))
        return groups

    @staticmethod
    def _station(cal,low,high):
        b=np.array(cal['matrix'])
        station=np.clip((low+high)/2-b[:,2],0,245)
        corners=np.array([[x,y] for x in (low[0],high[0]) for y in (low[1],high[1])])
        extent=np.abs((corners-station-b[:,2])@np.linalg.inv(b[:,:2]).T).max(0)
        require(np.all(extent<CENTER-50),"相机检查位置超出行程，请调整排版")
        return np.round(station,2)

    def _at(self,xy,z):
        require(np.all((np.asarray(xy)>=0)&(np.asarray(xy)<=245)), "检查位置超界")
        require(self._voltage(True) is True,"供电不稳，已暂停")
        require(not self.pause_flag.is_set(),"已暂停复检")
        self._send(f"G0 X{xy[0]:.2f} Y{xy[1]:.2f} F3000")
        pose=self._pose()
        require(np.max(np.abs(np.subtract(pose,[*xy,z])))<.08,"主板位置与检查点不一致")
        return gray(self._frame())

    def _align(self,p):
        if p.get("auto"):
            from vision_auto import edges, form
            r,t,info=(form if p["auto"]=="fzu_1" else edges)(self,p["cal"])
            self._report(alignment=info)
            return r,t
        src,dst,scores=[],[],[]
        for m in p["marks"]:
            self._report(phase=f"定位标志 {len(src)+1} / 3")
            ref=np.frombuffer(base64.b64decode(m["tile"]),dtype='uint8').reshape(HALF*2,HALF*2)
            frame=self._at(m["pose"][:2],p["cal"]["z"])
            shift,score=match(frame,m["uv"],ref)
            src.append(m["xy"])
            dst.append(world(p["cal"],m["pose"],shift+m["uv"]))
            scores.append(round(score,3))
        r,t,result=rigid(src,dst)
        self._report(alignment=dict(scores=scores,**result))
        return r,t

    def _run(self,op,p,groups,fz,level,fingerprint):
        z=p.get('cal',{}).get('z')
        bias=np.zeros(2)
        drawing=False
        try:
            self._send("G21")
            height=self._pose()[2]
            if op=="autoCal":
                from vision_auto import calibrate
                require(2<=height-fz<=10,"请将当前 Z 抬至实测书写 Z 以上 2 至 10 mm")
                self._send("G90")
                cal=calibrate(self,height,fz)
                require(not self.stop_flag.is_set() and not self.pause_flag.is_set(),"标定已取消")
                self._save(self.auto_profile()[0],dict(cal=cal))
                self._report(phase="自动标定通过，请换正式纸并保持拍照高度")
                return
            require(abs(height-z)<.06,"请先把笔抬到标定拍照 Z")
            self._send("G90")
            self._send(f"G0 Z{z:.3f} F600")
            if op=="autoScan":
                self._align(p)
                require(not self.stop_flag.is_set() and not self.pause_flag.is_set(),"扫描已取消")
                self._report(phase="定位完成，未落笔。书写前将重新扫描")
                return
            previous=None
            for k,(start,raw) in enumerate(groups):
                if self.pause_flag.is_set():
                    raise ValueError("已在组间暂停")
                if k==0 or level=="paper" or k%5==0:
                    r,t=self._align(p)
                    corners=np.array([[0,0],[245,0],[0,245],[245,245]])
                    moved=corners@r.T+t
                    if previous is not None:
                        require(np.max(np.linalg.norm(moved-previous,axis=1))<.7, "书写中纸张位移过大")
                    previous=moved
                    if k==0:
                        for _,batch in groups:
                            a=np.vstack(batch)@r.T+t
                            require(a.min()>=0 and a.max()<=245,"对齐后笔画超界")
                            if level!='paper':
                                self._station(p['cal'],a.min(0),a.max(0))
                        if op=="check":
                            require(not self.stop_flag.is_set() and not self.pause_flag.is_set(), "复检已取消")
                            self.ticket=(fingerprint,time.monotonic())
                            self._report(phase="复检通过，未落笔",ready=True)
                            return
                target=[np.asarray(stroke)@r.T+t for stroke in raw]
                points=np.vstack(target)
                require((points+bias).min()>=0 and (points+bias).max()<=245,"补偿后轨迹超界")
                if level!="paper":
                    station=self._station(p['cal'],points.min(0),points.max(0))
                    self._report(phase="采集书写前纸面")
                    before=self._at(station,z)
                    blank_pixels(before,target,p["cal"],station)
                for j,path in enumerate(target):
                    require(not self.pause_flag.is_set(),"已在笔画间暂停")
                    require(self._voltage() is True,"供电不稳，已暂停")
                    self._report(phase=f"书写第 {start+j+1} 笔")
                    xy=path+bias
                    self._send(f"G0 X{xy[0,0]:.3f} Y{xy[0,1]:.3f} F3000")
                    require(not self.pause_flag.is_set(), "已暂停落笔")
                    if p.get("auto"):
                        require(self._voltage() is True,"供电异常，取消落笔")
                    drawing=True
                    self._send(f"G1 Z{fz:.3f} F480")
                    for x,y in xy[1:]:
                        self._send(f"G1 X{x:.3f} Y{y:.3f} F2200")
                    self._send(f"G0 Z{z:.3f} F600")
                    drawing=False
                    self._report(completed=start+j+1)
                self._send("M400")
                if level!="paper":
                    self._report(phase="对比新笔迹")
                    after=self._at(station,z)
                    error,metrics=ink(before,after,target,p["cal"],station)
                    if level=="correct" and metrics["certain"] and np.linalg.norm(error)>.08:
                        bias-=error*min(.5,.15/np.linalg.norm(error))
                        require(np.linalg.norm(bias)<=.45,"累计补偿已超限")
                    self._report(ink=metrics,bias=np.round(bias,3).tolist())
                if level!="paper":
                    self._report(verified=start+len(raw))
            require(not self.stop_flag.is_set(),"已停止")
            self._report(phase="书写完成")
        except Exception as exc:
            if drawing and not self.stop_flag.is_set():
                try:
                    self._send(f"G0 Z{z:.3f} F600")
                except Exception:
                    pass
            self._report(phase="已停止" if self.stop_flag.is_set() else "暂停待复核",error=str(exc))
        finally:
            with self.lock:
                self.owner=None
                self.busy=False
