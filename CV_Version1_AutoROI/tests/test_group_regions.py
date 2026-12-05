import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from group_regions import Region, RegionTracker, segment_regions


class GroupRegionTests(unittest.TestCase):
    def test_two_supported_peaks_need_a_deep_saddle(self):
        y,x = np.mgrid[-12:13,-20:21]
        surface = np.maximum(.84*np.exp(-((x+8)**2+y*y)/30),
                             .80*np.exp(-((x-8)**2+y*y)/30)).astype(np.float32)
        points = np.array([[12,11],[12,13],[12,27],[12,29]])
        def segment(s, players):
            return segment_regions(s,np.ones(2),5,players,np.zeros_like(players))
        labels, peaks = segment(surface,points)
        self.assertEqual(len(peaks),2)
        self.assertNotEqual(labels[12,12],labels[12,28])
        shallow = surface.copy()
        shallow[12,12:29] = np.maximum(shallow[12,12:29],.76)
        self.assertEqual(len(segment(shallow,points)[1]),1)
        self.assertEqual(len(segment(surface,points[:2])[1]),1)
        self.assertEqual(len(segment(surface,points[:1])[1]),0)

    def test_crossing_keeps_colors_after_unresolved_merge(self):
        tracker = RegionTracker(10,5.)
        y,x = np.mgrid[0:11,0:31]
        def region(label, col, direction):
            core = (x-col)**2+(y-5)**2<=9
            return Region(label,np.array([5.,col]),core,np.array([0.,direction]))
        for k in range(4):
            colors = tracker.update(k,[region(1,8+k,1),region(2,22-k,-1)])
        self.assertEqual(len(colors),2)
        left,right = colors[1],colors[2]
        self.assertNotEqual(left[1],right[1])
        for k in range(4,10):
            merged = Region(1,np.array([5.,15.]),(x>=7)&(x<=23),np.zeros(2))
            self.assertEqual(tracker.update(k,[merged]),{})
        # The original left group is now on the right and the local watershed
        # labels are numbered in the opposite order.
        result = tracker.update(10,[region(1,12,-1),region(2,18,1)])
        self.assertEqual(result,{1:right,2:left})

    def test_one_frame_peak_is_not_assigned_an_id(self):
        tracker = RegionTracker(20,5.)
        region = Region(1,np.ones(2),np.ones((5,5),bool),np.zeros(2))
        self.assertEqual(tracker.update(0,[region]),{})
        self.assertEqual(tracker.update(1,[]),{})
        self.assertEqual(tracker.update(2,[region]),{})
        self.assertEqual(tracker.next_id,1)
