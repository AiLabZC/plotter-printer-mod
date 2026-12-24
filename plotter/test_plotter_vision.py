"""Offline tests only. No serial ports or cameras are opened."""
import base64
import io
import json
import time
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

from plotter_vision import Vision, fit_camera, gray, ink, match, rigid, strokes, world, patch_at

CAL = dict(z=2., matrix=[[0., .05, 37.], [.05, 0., -3.]])
PATHS = [[[95,110],[101,110],[101,114],[98,114]], [[97,111],[98,113]]]
GCODE="""G21
G90
M211 S0
G0 Z2
G28 X Y
G0 X95 Y110
G1 Z-2
G1 X101 Y110
G1 X101 Y114
G1 X98 Y114
G0 Z2
G0 X97 Y111
G1 Z-2
G1 X98 Y113
G0 Z2
M400"""


def render(paths, station, shift=(0,0)):
    im = Image.new('L',(1280,720),222)
    d = ImageDraw.Draw(im)
    for path in paths:
        uv=(np.array(path)-station-[37,-3])[:,::-1]*20+[640,360]+shift
        d.line([tuple(p) for p in uv], fill=15, width=8)
    return np.asarray(im)


class FakeSerial:
    def __init__(self):
        self.pose=[80,80,2]
        self.commands=[]
        self.stopped=False

    def emergency_stop(self):
        self.stopped=True

    def send_gcode(self,cmd,timeout=0):
        self.commands.append(cmd)
        if cmd=='M114':
            return 'X:%f Y:%f Z:%f\nok'%tuple(self.pose)
        if cmd.startswith(('G0 ','G1 ')):
            for field in cmd.split()[1:]:
                if field[0] in 'XYZ':
                    self.pose['XYZ'.index(field[0])]=float(field[1:])
        return 'ok'


class TestVision(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.ser=FakeSerial()
        self.v=Vision(None,self.ser,SimpleNamespace(active=False,paused=False,thread=None),Path(self.tmp.name))
        self.v.power=lambda:True
        self.img=np.full((720,1280),222,dtype=np.uint8)
        self.img[300:415,587:705]=np.random.default_rng(33).integers(0,242,(115,118))
        self.p=dict(cal=CAL,samples=[],marks=[])
        for xy in ([25,40],[170,40],[50,180]):
            m=dict(uv=[640,360],pose=[*xy,2],xy=world(CAL,xy,[640,360]).tolist(),
                   tile=base64.b64encode(patch_at(self.img,[640,360]).tobytes()).decode())
            self.p['marks'].append(m)
        self.v._save(self.v.profile('a4_1')[0],self.p)
        self.payload=dict(key='a4_1',revision=self.p['revision'],text=GCODE,fixedZ=-2,level='correct',confirmed=True)
        self.v._at=lambda xy,z:self.img

    def runjob(self,op):
        self.v.command(dict(self.payload,op=op))
        import time
        for _ in range(1000):
            if not self.v.busy:
                return self.v.state
            time.sleep(.01)
        self.fail("worker did not stop")

    def test_fit(self):
        samples=[]
        for x,y in [(50,80),(55,80),(55,85),(50,85)]:
            samples.append(dict(pose=[x,y,2],uv=[640+(80-y)*20,360+(50-x)*20]))
        self.assertTrue(np.allclose(fit_camera([87,77],samples)['matrix'],CAL['matrix']))
        with self.assertRaises(ValueError):
            fit_camera([87,77],samples[:2]*2)

    def test_calibration_workflow(self):
        def action(op,**kw):
            state=self.v.status('fzu_1')
            self.v.command(dict(op=op,key='fzu_1',revision=state['revision'],**kw))
        self.ser.pose=[87,77,-2]
        action("tip")
        for index,(x,y) in enumerate([(50,80),(55,80),(55,85),(50,85),(25,40),(170,40),(50,180)]):
            self.ser.pose=[x,y,2]
            u,v=(640+(80-y)*20,360+(50-x)*20) if index<4 else (640,360)
            image=np.roll(self.img,(v-360,u-640),axis=(0,1))
            data=io.BytesIO()
            Image.fromarray(image).save(data,format="JPEG")
            self.v.frames={"test":(time.monotonic(),"fzu_1",self.ser.pose,data.getvalue())}
            action("sample" if index<4 else "mark",token="test",u=u,v=v)
        state=self.v.status('fzu_1')
        json.dumps(state,allow_nan=False)
        self.assertTrue(np.allclose(state["cal"]["matrix"],CAL["matrix"]))
        self.assertEqual(len(state['marks']),3)
        action("clearMarks")
        self.assertEqual(self.v.status('fzu_1')["marks"],[])
        self.assertEqual(len(self.v.status('a4_1')['marks']),3)
        self.assertEqual(self.ser.commands,["M400","M114"])

    def test_registration(self):
        target=np.roll(self.img,[13,-6],(0,1))
        delta,conf=match(target,[640,360],patch_at(self.img,[640,360]))
        self.assertTrue(np.all(delta==[-6,13]) and conf>.99)
        with self.assertRaises(ValueError):
            match(np.zeros_like(target),[640,360],patch_at(self.img,[640,360]))
        pts=np.array([m['xy'] for m in self.p['marks']])
        r,t,metrics=rigid(pts,pts+[.5,-.5])
        self.assertTrue(np.allclose(t,[.5,-.5]))
        with self.assertRaises(ValueError):
            rigid(pts,pts+[5,0])
        self.v._at=lambda xy,z:target
        state=self.runjob('check')
        self.assertEqual(state['alignment']['shift'],[.65,-.3])

    def test_ink(self):
        st=[61,115]
        before=render([],st)
        after=render(PATHS,st,[3,-4])
        err,metrics=ink(before,after,PATHS,CAL,st)
        self.assertTrue(np.linalg.norm(err-[-.2,.15])<.09)
        self.assertTrue(metrics['certain'])
        for img in (before, render(PATHS[:1],st), render(PATHS,st,[16,1])):
            with self.assertRaises(ValueError):
                ink(before,img,PATHS,CAL,st)

    def test_compiler(self):
        self.assertEqual(strokes(GCODE),PATHS)
        for cmd in ('G91','G92 X0 Y0','M3 S100','G0 X-1 Y2','G1 X20 Y20 Z10','G2 X12 Y34','G20'):
            with self.assertRaises(ValueError):
                strokes(GCODE+'\n'+cmd)
        self.assertEqual(self.v.command(dict(self.payload,op='plan'))['groups'],1)
        self.assertEqual(self.ser.commands,[])
        with self.assertRaises(ValueError):
            self.runjob('write')

    def test_closed_loop(self):
        self.assertTrue(self.runjob('check')['ready'])
        self.assertFalse(any(x.startswith('G1 ') for x in self.ser.commands))
        def snapshot(xy,z):
            if list(xy) in ([25,40],[170,40],[50,180]):
                return self.img
            return render(PATHS if 'G1 Z-2.000 F480' in self.ser.commands else [],xy,[3,-4])
        self.v._at=snapshot
        state=self.runjob('write')
        self.assertEqual(state['phase'],'书写完成',state)
        self.assertGreater(state['bias'][0],0)
        self.assertLess(state['bias'][1],0)
        self.assertTrue(0<np.linalg.norm(state['bias'])<=.151)
        self.assertFalse(any(x.startswith(('G28','M211','M3')) for x in self.ser.commands))
        self.assertEqual(self.ser.pose[2],2)

    def test_alerts(self):
        self.v.power=lambda:False
        with self.assertRaises(ValueError):
            self.runjob('check')
        self.assertEqual(self.ser.commands,[])
        self.v.power=lambda:True
        self.assertTrue(self.runjob('check')['ready'])
        self.assertIn("漏写",self.runjob('write')['error'])
        self.assertEqual(self.ser.pose[2],2)
        self.v._at=lambda xy,z:np.zeros_like(self.img)
        self.assertIn("丢失",self.runjob('check')['error'])

    def test_dark_frame_before_down(self):
        self.runjob("check")
        self.v._at=lambda xy,z:self.img if list(xy) in ([25,40],[170,40],[50,180]) else np.zeros_like(self.img)
        self.assertIn("空白纸面",self.runjob("write")["error"])
        self.assertFalse(any(x.startswith("G1 ") for x in self.ser.commands))

    def test_feed_forward(self):
        self.payload["text"]=GCODE+"\nG0 X128 Y110\nG1 Z-2\nG1 X131 Y110\nG0 Z2"
        self.runjob("check")
        def snapshot(xy,z):
            if list(xy) in ([25,40],[170,40],[50,180]):
                return self.img
            if xy[0]<80:
                return render(PATHS if "G1 Z-2.000 F480" in self.ser.commands else [],xy,[3,-4])
            return render([[[128,110],[131,110]]] if self.ser.commands.count("G1 Z-2.000 F480")==3 else [],xy)
        self.v._at=snapshot
        state=self.runjob("write")
        self.assertEqual(state["phase"],"书写完成",state)
        cmd=next(c for c in self.ser.commands if c.startswith("G0 X128."))
        self.assertTrue(128 < float(cmd.split()[1][1:]) <= 128.15,cmd)

    def test_pause_stop(self):
        self.runjob('check')
        def pause(xy,z):
            self.v.pause_flag.set()
            return self.img
        self.v._at=pause
        self.assertIn('暂停',self.runjob('write')['error'])
        self.assertFalse(any(x.startswith('G1 ') for x in self.ser.commands))
        self.v.stop()
        self.assertTrue(self.ser.stopped)
        with self.assertRaises(ValueError):
            self.v._send('G1 X0')

if __name__=='__main__':
    unittest.main()
