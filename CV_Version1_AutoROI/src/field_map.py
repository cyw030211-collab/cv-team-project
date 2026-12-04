import cv2
import numpy as np

from field_geometry import dimensions, markings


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
    horizontal, vertical = L, W
    if orientation == 'portrait':
        horizontal, vertical = W, L
        centre = np.array([L/2, W/2])
        world = np.array([centre, centre+[1,0], centre+[0,1]])
        image = cv2.perspectiveTransform(world[None], np.linalg.inv(cal['H_wide_to_world']))[0]
        xd = 1 if image[1,1] >= image[0,1] else -1
        yd = 1 if image[2,0] >= image[0,0] else -1
        config.update(top_x=-margin if xd==1 else L+margin,
                      left_y=-margin if yd==1 else W+margin,
                      x_direction=xd,y_direction=yd)
    else:
        config.update(xmin=-margin,ymax=W+margin)
    size = np.ceil((np.array([horizontal,vertical])+2*margin)*ppm).astype(int)
    size += size % 2
    if min(size)<2 or max(size)>10000 or np.prod(size)>30_000_000:
        raise ValueError('Map dimensions unreasonable; lower --ppm')
    width,height = map(int,size)
    config.update(width=width,height=height)
    img = np.full((height,width,3),220,np.uint8)
    geometry = dict(cal.get('field_dimensions') or dimensions(),length_m=L,width_m=W)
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
