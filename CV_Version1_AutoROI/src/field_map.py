import cv2
import numpy as np

from field_geometry import (analysis_boundary, basketball_markings, dimensions, field_regions, markings,
                            track_lane_lines)


def pixel(p, c):
    if 'left_y' in c:
        return (round((p[1] - c['left_y']) * c['y_direction'] * c['ppm']),
                round((p[0] - c['top_x']) * c['x_direction'] * c['ppm']))
    return (round((p[0] - c['xmin']) * c['ppm']),
            round((c['ymax'] - p[1]) * c['ppm']))


def make_map(cal, ppm=10, orientation='portrait'):
    L, W = cal['soccer_dimensions_m']
    margin = 3
    config = {'ppm': ppm, 'orientation': orientation}
    boundary = analysis_boundary(cal)
    x0, y0 = map(float, boundary.min(axis=0))
    x1, y1 = map(float, boundary.max(axis=0))
    config['boundary_m'] = boundary.tolist()
    if 'track_inner' in cal.get('regions', {}):
        # Inside this line is the pitch area; between it and boundary_m is the running track.
        config['track_inner_m'] = np.asarray(cal['regions']['track_inner'], float).tolist()
    horizontal, vertical = x1-x0, y1-y0
    if orientation == 'portrait':
        horizontal, vertical = vertical, horizontal
        centre = np.array([L/2, W/2])
        world = np.array([centre, centre+[1,0], centre+[0,1]])
        image = cv2.perspectiveTransform(world[None], np.linalg.inv(cal['H_wide_to_world']))[0]
        xd = 1 if image[1,1] >= image[0,1] else -1
        yd = 1 if image[2,0] >= image[0,0] else -1
        config.update(top_x=x0-margin if xd==1 else x1+margin,
                      left_y=y0-margin if yd==1 else y1+margin,
                      x_direction=xd,y_direction=yd)
    else:
        config.update(xmin=x0-margin,ymax=y1+margin)
    size = np.ceil((np.array([horizontal,vertical])+2*margin)*ppm).astype(int)
    size += size % 2
    if min(size)<2 or max(size)>10000 or np.prod(size)>30_000_000:
        raise ValueError('Map dimensions unreasonable; lower --ppm')
    width,height = map(int,size)
    config.update(width=width,height=height)
    img = np.full((height,width,3),220,np.uint8)
    for name, color in [('track_outer',(105,135,184)), ('track_inner',(154,166,156))]:
        if name in cal.get('regions', {}):
            pts = np.array([pixel(p, config) for p in cal['regions'][name]], np.int32)
            cv2.fillPoly(img, [pts], color)
            cv2.polylines(img, [pts], True, (247,247,247), 2)
    geometry = dict(cal.get('field_dimensions') or dimensions(),length_m=L,width_m=W)
    current = dimensions()
    for key in ('running_track', 'basketball_court'):
        # Calibrations saved before these entries existed still get the current site layout.
        geometry.setdefault(key, current.get(key))
    track = geometry.get('running_track')
    if track and 'track_outer' in cal.get('regions', {}):
        for lane in track_lane_lines(track):
            pts = np.array([pixel(p, config) for p in lane], np.int32)
            cv2.polylines(img, [pts], False, (226,232,240), 1, cv2.LINE_AA)
    court = geometry.get('basketball_court')
    # Areas used for per-zone head counts beside the map.
    zones = {name: np.asarray(polygon, float).tolist() for name, polygon in cal.get('regions', {}).items()}
    if court and 'basketball' not in zones:
        zones['basketball'] = field_regions(dict(geometry, running_track=None))['basketball']
    config['zones_m'] = zones
    if court:
        for i, shape in enumerate(basketball_markings(court)):
            points = np.array([pixel(p, config) for p in shape], np.int32)
            if i == 0:
                cv2.fillPoly(img, [points], (96,118,190))
            if len(points) == 1:
                cv2.circle(img, tuple(points[0]), 3, (255,255,255), -1)
            else:
                cv2.polylines(img, [points], False, (255,255,255), 2, cv2.LINE_AA)
    for i,shape in enumerate(markings(geometry)):
        points = np.array([pixel(p,config) for p in shape],np.int32)
        if i==0:
            cv2.fillPoly(img,[points],(76,137,80))
        if len(points)==1:
            cv2.circle(img,tuple(points[0]),3,(255,255,255),-1)
        else:
            cv2.polylines(img,[points],False,(255,255,255),2)
    cv2.circle(img,pixel((L/2,W/2),config),3,(255,255,255),-1)
    return img,config
