"""Synthetic camera and serial tests, no hardware."""
import tempfile
import time
import unittest
from types import SimpleNamespace
from pathlib import Path

import numpy as np
from PIL import Image

from plotter_vision import Vision
from test_plotter_vision import FakeSerial, CAL, GCODE, render
from vision_auto import form, edges


class TestAuto(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.serial=FakeSerial()
        self.v=Vision(None,self.serial,SimpleNamespace(active=False,paused=False,thread=None),Path(tmp.name))
        self.v.power=lambda:True
        self.data=dict(key='a4_1',confirmed=True,fixedZ=-2,level='paper',text=GCODE,scrap=True)
        self.cal=dict(CAL,down=-2,validation=.01)
        self.v._at=self.paper
        self.angle=.007
        self.offset=[2.,-1.]

    def paper(self,xy,z):
        x=xy[0]+37+(np.arange(720)[:,None]-360)*.05-self.offset[0]
        y=xy[1]-3+(np.arange(1280)[None,:]-640)*.05-self.offset[1]
        c,s=np.cos(self.angle),np.sin(self.angle)
        return np.where((c*x+s*y<=225)&(c*y-s*x<=235),225,30).astype('uint8')

    def run_job(self,op):
        self.v.command(dict(self.data,op=op))
        end=time.monotonic()+30
        while self.v.busy and time.monotonic()<end:
            time.sleep(.01)
        self.assertFalse(self.v.busy)

    def save(self):
        self.v._save(self.v.auto_profile()[0],dict(cal=self.cal))
        self.data.update(autoRevision=self.v.status('a4_1')['automatic']['revision'])

    def test_cross(self):
        def camera(xy,z):
            drawn=any(cmd.startswith("G1 Z") for cmd in self.serial.commands)
            return render([[[117,120],[123,120]],[[120,117],[120,123]]] if drawn else [],xy)
        self.v._at=camera
        self.run_job("autoCal")
        self.assertNotIn("error",self.v.state)
        np.testing.assert_allclose(self.v.auto_profile()[1]["cal"]["matrix"],CAL["matrix"],atol=.06)
        self.assertEqual(self.serial.pose[2],2)
        self.assertIsNone(self.v.status("a4_1")["cal"])

    def test_no_mark_preserves_previous(self):
        self.save()
        self.v._at=lambda xy,z:render([],xy)
        self.run_job("autoCal")
        self.assertIn("error",self.v.state)
        self.assertEqual(self.v.auto_profile()[1]['revision'],self.data['autoRevision'])

    def test_scan_write(self):
        self.save()
        self.run_job("autoScan")
        self.assertNotIn("error",self.v.state)
        np.testing.assert_allclose(self.v.state["alignment"]["shift"],self.offset,atol=.16)
        self.assertFalse(any(cmd.startswith("G1") for cmd in self.serial.commands))
        self.run_job("autoWrite")
        self.assertEqual(self.v.state["phase"],"书写完成")
        xy=next(cmd for cmd in self.serial.commands if cmd.startswith('G0 X'))
        np.testing.assert_allclose([float(s[1:]) for s in xy.split()[1:3]],[96.23,109.66],atol=.15)

    def test_reject(self):
        self.save()
        self.v.power=lambda:False
        with self.assertRaises(ValueError):
            self.run_job("autoWrite")
        self.v.power=lambda:True
        with self.assertRaises(ValueError):
            self.v.command(dict(self.data,op="autoWrite",text=GCODE.replace('X95','X230')))
        for offset in ([20,10],[0,0]):
            self.offset=offset
            if offset==[0,0]:
                self.v._at=lambda xy,z:render([],xy)
            self.run_job("autoWrite")
            self.assertIn("error",self.v.state)
        self.assertFalse(any(cmd.startswith("G1") for cmd in self.serial.commands))

    def test_print(self):
        with Image.open(Path(__file__).with_name('fzu_l.png')) as im:
            paper=im.convert("RGBA").getchannel("A").point(lambda n:240-.86*n)
        def camera(xy,z):
            # Map the synthetic camera to shifted form coordinates.
            u=paper.width/210
            w=paper.height/297
            x=xy[0]+37-18-16.3-1
            y=xy[1]-3-32-188+1
            return np.asarray(paper.transform((1280,720),Image.Transform.AFFINE,
                (-.05*.010487*u/.91133/.90582,.05*u/.90582,(19.7+(x-.010487*y/.91133)/.90582)*u,
                -.05*w/.91133,0,(297-211.7-y/.91133)*w),Image.Resampling.BILINEAR))
        self.v._at=camera
        _,t,_=form(self.v,self.cal)
        np.testing.assert_allclose(t,[1,-1],atol=.15)
