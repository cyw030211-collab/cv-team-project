import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from audio_sync import estimate
from field_geometry import dimensions
from field_lines import fit_lines, line_catalog, line_errors, refine, transform_points
from field_map import make_map, pixel
from improved_tracks import bins, combine, retain_overlapping_tracks, stitch, synchronization
from trajectory_filter import smooth


class ImprovedTests(unittest.TestCase):
    def test_overlap_waits_for_three_observations_then_reuses_ids(self):
        mapping = {'zoom_a':1, 'zoom_b':2, 'zoom_c':3, 'wide_a':1, 'zoom_noise':4}

        def observation(frame, key, x, roi_distance=1.):
            return dict(camera=key.split('_')[0],key=key,t=frame/20,x=x,y=2.,
                        box=[10,10,30,50],kept=1,roi_distance=roi_distance)

        rows = [observation(i,'zoom_a',3.2+i*.1) for i in range(8)]
        rows += [observation(i,'zoom_b',5.4-i*.17) for i in range(8)]
        rows += [observation(i,'zoom_a',4.+i/20) for i in range(8,18)]
        rows += [observation(i,'wide_a',4.+i/20,-1.) for i in range(18,42)]
        rows += [observation(20,'zoom_noise',5.1)]
        rows += [observation(i,'zoom_a',6.-(i-42)*.2,-.1) for i in range(42,52)]
        # The first observation jumps outside the gate, then settles near the split.
        rows += [observation(42,'zoom_c',7.5,-.1)]
        rows += [observation(i,'zoom_c',5.9+(i-43)*.2,-.1) for i in range(43,53)]
        measured = [dict(frame=round(r['t']*20),timestamp=r['t'],global_id=mapping[r['key']],
                         x_raw=r['x'],y_raw=r['y'],x_m=r['x'],y_m=r['y'],status='measured')
                    for r in rows]
        final = retain_overlapping_tracks(measured,measured,rows,mapping,0,20,53)
        hidden = [r for r in final if r['status']=='occluded_overlap']
        self.assertEqual([r['frame'] for r in hidden],list(range(8,45)))
        self.assertTrue(all(r['global_id']==2 and r['occluded_by']==1 for r in hidden))
        self.assertAlmostEqual(next(r['x_m'] for r in hidden if r['frame']==41),6.05)
        self.assertFalse(any(r['global_id'] in {3,4} for r in final))
        split = [r for r in final if r['frame']==45]
        self.assertEqual(len(split),2)
        self.assertEqual(len({r['x_m'] for r in split}),2)
        self.assertTrue(all(r['status']=='measured' and 'overlap_ids' not in r for r in split))
        self.assertEqual({(r['recovered_from'],r['global_id']) for r in split if 'recovered_from' in r},
                         {(3,2)})

    def test_confirmed_occlusion_keeps_id_and_unconfirmed_gap_stays_empty(self):
        rows = [dict(frame=i,timestamp=i/20,global_id=7,x_raw=i/20,y_raw=2.,local_key=key)
                for i,key in [(0,'before'),(1,'before'),(34,'after'),(35,'after'),(68,'unrelated')]]
        result = smooth(rows,20,occlusion_links={('before','after')})
        by_frame = {r['frame']:r for r in result}
        self.assertEqual(by_frame[20]['global_id'],7)
        self.assertEqual(by_frame[20]['status'],'interpolated')
        self.assertEqual(by_frame[20]['prediction_reason'],'reconnected_occlusion')
        self.assertEqual(by_frame[20]['x_raw'],'')
        self.assertNotIn(50,by_frame)

    def test_recover_long_gap_and_single_duplicate(self):
        def track(key,times,offset=0,hist='1 0'):
            return [dict(camera='zoom',key=key,t=t,x=t+offset,y=0,team='Unknown',hsv_hist=hist,
                         kept=1,confidence=.9,position_uncertainty=.4) for t in times]
        a=track('a',np.arange(5)/20)
        b=track('b',1.85+np.arange(5)/20)
        chain,logs=stitch(a+b,.45,2)
        self.assertEqual(chain['b'],'a')
        self.assertEqual(logs[0]['method'],'long_gap')
        incompatible=track('b',1.85+np.arange(5)/20,hist='0 1')
        self.assertEqual(stitch(a+incompatible,.45,2)[0]['b'],'b')
        b=track('b',np.arange(4,9)/20)
        a[-1]['x']+=.4
        chain,logs=stitch(a+b,.45,2)
        self.assertEqual(logs[0]['method'],'one_frame_overlap')
        frames,_=bins(a+b,0,.4,20,chain)
        self.assertEqual(len(frames[4]),1)
        self.assertEqual(frames[4][0]['key'],'b')

    def test_homography(self):
        catalog = line_catalog(dimensions())
        H = np.array([[.1,.01,-20],[.005,.08,-10],[.00015,.0002,1]])
        def observed(names):
            return {k:dict(pixels=transform_points(catalog[k],np.linalg.inv(H)),method='manual') for k in names}
        observations = observed(['halfway','near_penalty_front','near_penalty_left','near_penalty_right'])
        fitted = fit_lines(observations,catalog,(1920,1080),(100,68))
        np.testing.assert_allclose(fitted/fitted[2,2],H,atol=1e-9)
        self.assertLess(max(r['error_px'] for r in line_errors(fitted,observations,catalog)),1e-8)
        with self.assertRaises(ValueError):
            fit_lines(observed(['halfway','near_penalty_front','near_goal_line','far_goal_line']),catalog,(1920,1080),(100,68))

    def test_snap_white_line(self):
        frame = np.zeros((100,200,3),np.uint8)
        frame[49:52,:] = 230
        fitted,method = refine(frame,[[25,54],[175,54]])
        self.assertEqual(method,'snapped')
        np.testing.assert_allclose(np.asarray(fitted)[:,1],50,atol=.5)

    def test_sync_and_audio_sign(self):
        config = dict(same_capture=True,zoom_offset_s=.27,sync_events=[
            {'zoom_s':1,'wide_s':1.28},{'zoom_s':11,'wide_s':11.38}])
        sync = synchronization(config,None)
        self.assertAlmostEqual(sync['scale'],1.01)
        self.assertAlmostEqual(sync['offset_s'],.27)
        self.assertEqual(synchronization(config,0)['offset_s'],0)
        source = np.random.default_rng(4).normal(size=2000)
        shifted = np.r_[np.zeros(27),source]
        self.assertAlmostEqual(estimate(shifted,source,100,.5)['zoom_offset_s'],.27)

    def test_no_stitch_for_same_camera_overlap(self):
        def row(key,t,x):
            return dict(camera='wide',key=key,t=t,x=x,y=0,team='Unknown',hsv_hist='')
        rows = [row('a',0,0),row('a',.1,.1),row('b',.2,.2),row('b',.3,.3),
                row('c',.24,10),row('c',.4,10)]
        chain,_ = stitch(rows,.45)
        self.assertEqual(chain['b'],'a')
        self.assertEqual(chain['c'],'c')

    def test_portrait_sides_and_filter(self):
        cal = dict(soccer_dimensions_m=[100,68],
                   H_wide_to_world=[[0,-1,100],[1,0,0],[0,0,1]])
        bg,c = make_map(cal)
        self.assertGreater(bg.shape[0],bg.shape[1])
        self.assertLess(pixel((100,34),c)[1],pixel((0,34),c)[1])
        self.assertLess(pixel((50,0),c)[0],pixel((50,68),c)[0])
        rows = [dict(frame=i,timestamp=i*.05,global_id=1,x_raw=i*.1,y_raw=1.)
                for i in (0,1,3,4)]
        out = smooth(rows,20,rts=True)
        self.assertEqual(out[2]['status'],'interpolated')
        self.assertTrue(np.isfinite([r['x_m'] for r in out]).all())

    def test_cross_camera_duplicate_is_fused_in_buffer(self):
        rows = []
        for frame in range(10):
            for cam,delta in [('wide',0),('zoom',.1)]:
                rows.append(dict(camera=cam,key=f'{cam}_1',t=frame*.05,timestamp=frame*.05,
                                 x=frame*.02+delta,y=1.,confidence=.9,position_uncertainty=.4,
                                 roi_distance=.3,kept=1,team='Unknown',hsv_hist='',foot_x=5,foot_y=6))
        config = dict(tracklet_gap_s=.45,association_gate_m=1.2,buffer_m=2.)
        merged,n,mapping,links,_,_,duplicates = combine(rows,0,.45,20,config)
        self.assertEqual(len(merged),n)
        self.assertEqual(mapping['wide_1'],mapping['zoom_1'])
        self.assertEqual(len(duplicates),n)
        self.assertEqual(links[0]['accepted'],1)
        self.assertAlmostEqual(merged[0]['x_raw'],.05)


if __name__ == '__main__':
    unittest.main()
