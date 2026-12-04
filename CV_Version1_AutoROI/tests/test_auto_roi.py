import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from auto_roi import project,make_rois,validate_polygon
from roi_filter import classify

class TestAutoROI(unittest.TestCase):
    def test_project_and_filter(self):
        z=np.array([[10,10],[90,10],[90,90],[10,90],[50,10],[90,50],[50,90],[10,50]],float)
        H=np.array([[.5,.02,100],[.01,.4,80],[.0001,.0002,1]])
        wr,zr=make_rois(z[:4],H,(400,600,3),(100,100,3))
        for p,inside in [([50,50],True),([5,5],False),([95,95],False)]:
            self.assertEqual(classify(p,zr)[2],inside)
            self.assertEqual(classify(project([p],H)[0],wr)[2],not inside)
    def test_crossing(self):
        with self.assertRaises(ValueError): validate_polygon([[0,0],[10,10],[0,10],[10,0]])

if __name__=='__main__': unittest.main()
