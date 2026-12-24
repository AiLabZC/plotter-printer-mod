"""Automatic registration using the moving carriage camera, in machine mm."""
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from plotter_vision import CENTER, fit_camera, require, rigid, world


def cross_pixels(before, after):
    # Limit detection to the unobstructed portion of the frame.
    a,b = (im[30:690,40:920].astype(float) for im in (before,after))
    delta = a-b
    y,x = np.nonzero((a>130) & (b<135) & (delta>max(60,np.median(delta)+50)))
    require(100<len(x)<30000, "未拍到清晰的新十字，请检查出墨、光线和镜头安装")
    pts = np.column_stack((x+40,y+30))
    lo,hi = np.percentile(pts,[.5,99.5],axis=0)
    require(min(hi-lo)>18 and (lo>[45,35]).all() and (hi<[914,684]).all(),
            "十字不完整，请检查镜头偏移或改用手动标定")
    return (lo+hi)/2, pts


def calibrate(v, z, down):
    tip = np.array([120.,120.])
    views = [tip-[37,-5]+d for d in ((-3,-3),(3,-3),(3,3),(-3,3),(0,0))]
    before = []
    for i,xy in enumerate(views):
        v._report(phase=f"检查废纸 {i+1} / 5")
        im = v._at(xy,z)
        require(np.mean(im[200:520,400:880]>135)>.97,"标定区不够明亮或干净，请换白纸并补光")
        before.append(im)
    v._report(phase="绘制 6 mm 标定十字")
    for d in np.eye(2)*3:
        start,end = tip-d,tip+d
        v._at(start,z)
        require(v._voltage(True) is True and not v.pause_flag.is_set(),"供电异常或已暂停")
        try:
            v._send(f"G1 Z{down:.3f} F300")
            require(abs(v._pose()[2]-down)<.06,"未到达书写高度，请检查 Z 设置")
            v._send(f"G1 X{end[0]} Y{end[1]} F800")
        finally:
            if not v.stop_flag.is_set():
                v._send(f"G0 Z{z:.3f} F480")
                require(abs(v._pose()[2]-z)<.06,"抬笔高度异常")
    samples = []
    for i,xy in enumerate(views):
        v._report(phase=f"自动测量笔尖偏移 {i+1} / 5")
        uv,pts = cross_pixels(before[i],v._at(xy,z))
        samples.append(dict(pose=[*xy,z],uv=uv))
    cal = fit_camera(tip,samples[:4])
    b = np.asarray(cal['matrix'])
    err = np.linalg.norm(world(cal,xy,uv)-tip)
    arms = np.abs((pts-uv)@b[:,:2].T)
    require(err<.2 and np.linalg.norm(b[:,2]-[37,-5])<13 and
            np.percentile(arms.min(1),95)<.65 and
            (np.abs(np.percentile(arms,99,axis=0)-3)<.65).all(),
            "第五视角十字校验失败，未覆盖旧标定，请检查笔架或切换手动")
    cal.update(validation=float(err),down=down)
    return cal


def sample(v, cal, center, grid, repeat=False):
    b = np.array(cal['matrix'])
    xy = np.round(np.clip(center-b[:,2]-b[:,:2]@[-130,0],0,245),2)
    if repeat:
        xy = xy-[3,3]
    frame = v._at(xy,cal['z'])
    uv = np.rint((grid+center-xy-b[:,2])@np.linalg.inv(b[:,:2]).T+CENTER).astype(int)
    u,w = uv[...,0],uv[...,1]
    require(u.min()>10 and u.max()<925 and w.min()>10 and w.max()<710,
            "定位区超出可见范围，请检查镜头安装或改手动标定")
    return frame[w,u].astype(float)


def edge(im, axis):
    # Each row crosses from white paper onto dark backing.
    line = np.median(im,axis=0)
    inside,outside = np.median(line[:12]),np.median(line[-12:])
    require(inside>135 and inside-outside>55, "纸边不清，请露出深色底板并靠近标准位置")
    threshold = (inside+outside)/2
    pts = np.flatnonzero(np.diff((line<threshold).astype(int))==1)
    require(len(pts)==1 and 10<pts[0]<len(axis)-11,"多重边缘或纸张偏移过大")
    i = pts[0]
    require(line[i-6]-line[i+6]>45 and
            np.mean((im[:,i-8]>threshold)&(im[:,i+8]<threshold))>.88,
            "纸边模糊或遮挡")
    return axis[i]+(axis[i+1]-axis[i])*(line[i]-threshold)/(line[i]-line[i+1])


def edges(v, cal):
    axis = np.linspace(-8,8,129)
    grid = np.stack(np.meshgrid(axis,np.linspace(-3,3,31)),axis=-1)
    sides = []
    for k,centers in enumerate(([(225,y) for y in (55,125,193)],[(x,235) for x in (190,130,70)])):
        points = []
        for j,c in enumerate(centers):
            v._report(phase=f"扫描{'上' if k else '右'}纸边 {j+1} / 3")
            g = grid[...,::-1] if k else grid
            shift = edge(sample(v,cal,c,g),axis)
            if j==1:
                other = edge(sample(v,cal,c,g,True),axis)
                require(abs(other-shift)<.25,"换视角后纸边不一致，请排除遮挡")
            pt = np.array(c,float)
            pt[k] += shift
            points.append(pt)
        sides.append(np.array(points))
    right,top = sides
    slopes = [-np.polyfit(right[:,1],right[:,0],1)[0],np.polyfit(top[:,0],top[:,1],1)[0]]
    a = math.atan(np.mean(slopes))
    c,s = math.cos(a),math.sin(a)
    r = np.array([[c,-s],[s,c]])
    distances = [right@r[:,0]-225,top@r[:,1]-235]
    err = max(np.max(np.abs(d-d.mean())) for d in distances)
    t = r@np.mean(distances,axis=1)
    require(abs(math.degrees(a))<=1.5 and err<=.25,"纸边不垂直、褶皱或转角过大，请摆正纸张")
    return r,t,dict(angle=round(math.degrees(a),3),residual=round(float(err),3),
                    shift=np.round(t,3).tolist())


def template_match(im,ref):
    # Normalized correlation for a single small, rectified printed region.
    h,w = ref.shape
    ref = ref-ref.mean()
    def sums(x):
        a = np.pad(x,1).cumsum(0).cumsum(1)[:-1,:-1]
        return a[h:,w:]-a[:-h,w:]-a[h:,:-w]+a[:-h,:-w]
    corr = np.fft.irfft2(np.fft.rfft2(im)*np.conj(np.fft.rfft2(ref,s=im.shape,axes=(0,1))),
                         s=im.shape,axes=(0,1))[:im.shape[0]-h+1,:im.shape[1]-w+1]
    scores = corr/np.sqrt(np.maximum(1,sums(im*im)-sums(im)**2/ref.size)*max(1,(ref**2).sum()))
    y,x = np.unravel_index(scores.argmax(),scores.shape)
    score = scores[y,x]
    scores[max(0,y-5):y+6,max(0,x-5):x+6] = -1
    require(score>.5 and score-scores.max()>.08,"印刷文字无法唯一定位，请核对实验纸版本、摆放和光线")
    return (np.array([x,y])-20)/5,round(float(score),3)


def form(v,cal):
    with Image.open(Path(__file__).with_name('fzu_l.png')) as im:
        mask = np.asarray(im.convert('RGBA').getchannel('A').filter(ImageFilter.GaussianBlur(1.1)))
    # Existing FZU P1/P2/P3 transform, template pixels -> machine coordinates.
    m = np.array([[.90582,.010487],[0,.91133]])@np.diag([210/mask.shape[1],-297/mask.shape[0]])
    grid = np.stack(np.meshgrid(np.arange(-50,51)/5,np.arange(-41,42)/5),axis=-1)
    src,dst,scores = [],[],[]
    for u,w in [(265,108),(140,141),(235,141),(200,283)]:
        v._report(phase=f"识别实验纸印刷区 {len(src)+1} / 4")
        px = np.array([u/360,w/510])*mask.shape[::-1]
        center = np.array([16.3,188])+m@(px-np.array([19.7/210,1-211.7/297])*mask.shape[::-1])
        index = np.rint(px+grid[20:-20,20:-20]@np.linalg.inv(m).T).astype(int)
        ref = 255.-mask[index[...,1],index[...,0]]
        frame = sample(v,cal,center,grid)
        shift,score = template_match(frame,ref)
        src.append(center)
        dst.append(center+shift)
        scores.append(score)
    r,t,info = rigid(src,dst)
    info.update(scores=scores,shift=np.round(t,3).tolist())
    return r,t,info
