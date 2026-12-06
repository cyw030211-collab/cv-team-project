"""Fit the soccer pitch homography from named straight field markings."""
import cv2
import numpy as np
from scipy.optimize import least_squares

from field_geometry import markings, field_regions

BOUNDARY_LINES = ('near_goal_line','far_goal_line','left_touchline','right_touchline')


def line_names():
    names = ['halfway','left_touchline','right_touchline']
    for end in ('near','far'):
        names.append(f'{end}_goal_line')
        names.extend(f'{end}_{area}_{side}' for area in ('penalty','goal')
                     for side in ('front','left','right'))
    return names


def line_catalog(cfg):
    length, width = cfg['length_m'], cfg['width_m']
    lines = {
        'halfway': [(length/2,0),(length/2,width)],
        'left_touchline': [(0,0),(length,0)],
        'right_touchline': [(0,width),(length,width)],
    }
    for end,x,direction in [('near',0,1),('far',length,-1)]:
        lines[f'{end}_goal_line'] = [(x,0),(x,width)]
        for area in ('penalty','goal'):
            front = x+direction*cfg[f'{area}_depth']
            low = (width-cfg[f'{area}_width'])/2
            high = width-low
            lines[f'{end}_{area}_front'] = [(front,low),(front,high)]
            lines[f'{end}_{area}_left'] = [(x,low),(front,low)]
            lines[f'{end}_{area}_right'] = [(x,high),(front,high)]
    return lines


def line_vector(points):
    a,b = np.column_stack((points,np.ones(2)))
    line = np.cross(a,b)
    norm = np.linalg.norm(line[:2])
    if norm<1e-10:
        raise ValueError('Line segment is too short')
    return line/norm


def refine(frame, segment):
    """Snap a rough drag to bright, low-saturation pixels in a narrow band."""
    a,b = np.asarray(segment,dtype=float)
    length = np.linalg.norm(b-a)
    if length<12:
        raise ValueError('Drag along at least 12 original image pixels')
    direction = (b-a)/length
    normal = np.array([-direction[1],direction[0]])
    lower = np.maximum(0,np.floor(np.minimum(a,b)-9).astype(int))
    upper = np.minimum(frame.shape[:2][::-1],np.ceil(np.maximum(a,b)+10).astype(int))
    x0,y0 = lower
    x1,y1 = upper
    hsv = cv2.cvtColor(frame[y0:y1,x0:x1],cv2.COLOR_BGR2HSV)
    y,x = np.indices(hsv.shape[:2])
    locations = np.stack((x+x0,y+y0),axis=-1)
    relative = locations-a
    along = relative@direction
    distance = relative@normal
    band = (along>=0)&(along<=length)&(abs(distance)<=8)
    if not band.any():
        return segment,'manual'
    value = hsv[:,:,2]
    bright = max(105,float(np.percentile(value[band],75)))
    candidates = locations[band & (value>=bright) & (hsv[:,:,1]<=100)]
    if len(candidates)<max(12,length*.18) or np.ptp((candidates-a)@direction)<.65*length:
        return segment,'manual'
    vx,vy,px,py = cv2.fitLine(candidates.astype(np.float32),cv2.DIST_HUBER,0,.01,.01).ravel()
    fitted = np.array([vx,vy])
    origin = np.array([px,py])
    if abs(fitted@direction)<.996:
        return segment,'manual'
    endpoints = origin+((np.asarray([a,b])-origin)@fitted)[:,None]*fitted
    if np.max(abs((endpoints-[a,b])@normal))>8:
        return segment,'manual'
    return endpoints.tolist(),'snapped'


def transform_points(points, matrix):
    homogeneous = np.c_[points,np.ones(len(points))]@matrix.T
    if not np.isfinite(homogeneous).all() or np.min(abs(homogeneous[:,2]))<1e-10:
        raise ValueError('Line projection crosses a singularity')
    if np.min(homogeneous[:,2])*np.max(homogeneous[:,2])<=0:
        raise ValueError('Line projection crosses the projective horizon')
    return homogeneous[:,:2]/homogeneous[:,2:]


def fit_lines(observations,catalog,image_size,field_size,*,image_pair=False):
    if len(observations)<4:
        raise ValueError('Select at least four distinct field lines, in both directions.')
    if not image_pair and all(name in observations for name in BOUNDARY_LINES):
        near,far,left,right = (line_vector(observations[name]['pixels']) for name in BOUNDARY_LINES)
        intersections = np.cross([near,far,far,near],[left,left,right,right])
        if np.any(abs(intersections[:,2])<1e-8):
            raise ValueError('Adjacent field boundaries do not meet at finite corners.')
        corners = (intersections[:,:2]/intersections[:,2,None]).astype(np.float32)
        if not cv2.isContourConvex(corners) or abs(cv2.contourArea(corners))<1:
            raise ValueError('Field boundaries do not form a convex quadrilateral.')
        length,width = field_size
        target = np.float32([[0,0],[length,0],[length,width],[0,width]])
        H = cv2.getPerspectiveTransform(corners,target)
        if not np.isfinite(H).all() or np.linalg.matrix_rank(H)<3:
            raise ValueError('Degenerate field boundary homography.')
        transform_points(target,np.linalg.inv(H))
        return H
    w,h = image_size
    length,width = field_size
    image_normalizer = np.array([[2/w,0,-1],[0,2/h,-1],[0,0,1]])
    field_normalizer = np.array([[2/length,0,-1],[0,2/width,-1],[0,0,1]])
    equations = []
    for name,row in observations.items():
        source = line_vector(transform_points(row['pixels'],image_normalizer))
        target = line_vector(transform_points(catalog[name],field_normalizer))
        blocks = np.cross(target,np.eye(3)).T
        equations.append(np.kron(blocks,source))
    matrix = np.vstack(equations)
    _,singular,vt = np.linalg.svd(matrix,full_matrices=False)
    if singular[-2]<singular[0]*1e-6:
        raise ValueError('Lines do not determine a homography. Add two long and two cross-field lines.')
    dual = vt[-1].reshape(3,3)
    if np.linalg.matrix_rank(dual)<3:
        raise ValueError('Degenerate line homography.')
    # Refine the initial fit by minimizing distances in the original image.
    # The algebraic fit alone does not give every pixel the same weight.
    image_inverse = np.linalg.inv(image_normalizer)
    world_lines = np.array([line_vector(transform_points(catalog[name],field_normalizer))
                            for name in observations])
    pixels = np.array([np.c_[row['pixels'],np.ones(2)] for row in observations.values()])
    initial = np.linalg.inv(dual).ravel()
    anchor = int(np.argmax(abs(initial)))
    initial /= initial[anchor]
    free = np.arange(9)!=anchor

    def unpack(parameters):
        flat = initial.copy()
        flat[free] = parameters
        return flat.reshape(3,3)

    def residuals(parameters):
        inverse = image_inverse@unpack(parameters).T
        # The adjugate maps world lines without dividing by the determinant.
        a,b,c = inverse.T
        image_lines = world_lines@np.array([np.cross(b,c),np.cross(c,a),np.cross(a,b)])
        norms = np.linalg.norm(image_lines[:,:2],axis=1)
        return (np.einsum('nki,ni->nk',pixels,image_lines)/np.maximum(norms[:,None],1e-12)).ravel()

    solution = least_squares(residuals,initial[free],loss='soft_l1',f_scale=3.,max_nfev=200)
    for fitted in (unpack(solution.x),unpack(initial[free])):
        if np.linalg.matrix_rank(fitted)<3:
            continue
        H = np.linalg.inv(field_normalizer)@np.linalg.inv(fitted).T@image_normalizer
        H /= np.linalg.norm(H[2])
        corners = [[0,0],[length,0],[length,width],[0,width]]
        try:
            if image_pair:
                transform_points(np.vstack([row['pixels'] for row in observations.values()]),H)
            else:
                transform_points(corners,np.linalg.inv(H))
        except ValueError:
            continue
        return H
    raise ValueError('Field projection crosses the horizon. Check the selected line names.')


def line_errors(H, observations, catalog):
    inverse = np.linalg.inv(H)
    errors = []
    for name,row in observations.items():
        world_line = line_vector(catalog[name])
        image_line = line_vector(transform_points(catalog[name],inverse))
        pixels = np.asarray(row['pixels'])
        world = transform_points(pixels,H)
        error_px = float(np.sqrt(np.mean((pixels@image_line[:2]+image_line[2])**2)))
        error_m = float(np.sqrt(np.mean((world@world_line[:2]+world_line[2])**2)))
        errors.append(dict(line=name,method=row['method'],error_px=error_px,error_m=error_m))
    return errors


def camera_world_matrices(cfg, wide_lines, wide_size, zoom_to_wide):
    wide = fit_lines(wide_lines, line_catalog(cfg), wide_size, (cfg['length_m'], cfg['width_m']))
    return {'wide': wide, 'zoom': wide @ np.asarray(zoom_to_wide)}


def overlay(frame,H,observations,cfg):
    result = frame.copy()
    inverse = np.linalg.inv(H)
    for name, polygon in field_regions(cfg).items():
        if name.startswith('track_'):
            points = transform_points(polygon, inverse)
            cv2.polylines(result, [np.rint(points).astype(np.int32)], True, (255, 110, 220), 3, cv2.LINE_AA)
    for shape in markings(cfg):
        try:
            points = transform_points(shape,inverse)
        except ValueError:
            continue
        points = np.rint(np.clip(points,-100000,100000)).astype(np.int32)
        if len(points)>1:
            cv2.polylines(result,[points],False,(0,210,255),2,cv2.LINE_AA)
        else:
            cv2.circle(result,tuple(points[0]),3,(0,210,255),-1)
    for row in observations.values():
        a,b = np.rint(row['pixels']).astype(int)
        cv2.line(result,tuple(a),tuple(b),(255,210,0),2,cv2.LINE_AA)
    return result


def select_lines(frame,camera,names,existing=None):
    selected = dict(existing or {})
    index = 0
    start = None
    cursor = None
    pan_anchor = None
    history = []
    message = ''
    h,w = frame.shape[:2]
    base_scale = min(1,1400/w,625/h)
    sw,sh = max(1,round(w*base_scale)),max(1,round(h*base_scale))
    scale = base_scale
    origin = np.zeros(2)
    window = f'{camera.upper()} field lines'
    print(f'{camera}: near = X=0 goal, left = Y=0 touchline. These sides must be the same in both cameras.',flush=True)
    cv2.namedWindow(window,cv2.WINDOW_AUTOSIZE)

    def move(delta):
        limit = np.maximum([w-sw/scale,h-sh/scale],0)
        origin[:] = np.clip(origin+delta,0,limit)

    def zoom(factor, anchor):
        nonlocal scale
        before = anchor/scale
        scale = float(np.clip(scale*factor,base_scale,base_scale*8))
        move(before-anchor/scale)

    def mouse(event,x,y,flags,param):
        nonlocal start,index,message,cursor,pan_anchor
        screen = np.array([x,y])
        inside = 0<=x<sw and 0<=y<sh
        if event==cv2.EVENT_MOUSEWHEEL and inside and start is None:
            zoom(1.25 if flags>0 else .8,screen)
        if event==cv2.EVENT_RBUTTONDOWN and inside and start is None:
            pan_anchor = screen
        if event==cv2.EVENT_RBUTTONUP:
            pan_anchor = None
        if event==cv2.EVENT_MOUSEMOVE and pan_anchor is not None:
            move((pan_anchor-screen)/scale)
            pan_anchor = screen
        p = origin+screen/scale
        in_frame = inside and 0<=p[0]<w and 0<=p[1]<h
        if event==cv2.EVENT_MOUSEMOVE and start is not None:
            cursor = p if in_frame else None
        if event==cv2.EVENT_LBUTTONDOWN and in_frame and pan_anchor is None:
            start = p
        elif event==cv2.EVENT_LBUTTONUP and start is not None:
            first,start = start,None
            cursor = None
            if not in_frame:
                return
            try:
                segment,method = refine(frame,[first,p])
            except ValueError as ex:
                message = str(ex)
                return
            name = names[index]
            history.append((index,selected.get(name)))
            selected[name] = dict(pixels=np.asarray(segment, dtype=float).tolist(),method=method)
            message = f'{name}: {method}'
            index = (index+1)%len(names)

    cv2.setMouseCallback(window,mouse)
    try:
        while True:
            transform = np.array([[scale,0,-origin[0]*scale],[0,scale,-origin[1]*scale]])
            image = cv2.warpAffine(frame,transform,(sw,sh))
            for name,row in selected.items():
                a,b = np.rint((np.asarray(row['pixels'])-origin)*scale).astype(int)
                cv2.line(image,tuple(a),tuple(b),(255,210,0),2,cv2.LINE_AA)
                cv2.putText(image,name,tuple(a),0,.42,(255,210,0),1)
            if start is not None and cursor is not None:
                a,b = np.rint((np.array([start,cursor])-origin)*scale).astype(int)
                cv2.line(image,tuple(a),tuple(b),(255,255,255),1,cv2.LINE_AA)
            image = cv2.copyMakeBorder(image,0,80,0,0,cv2.BORDER_CONSTANT,value=(0,0,0))
            texts = [f'{camera.upper()} | {names[index]} | {len(selected)} selected',
                     'Drag along the named white line | N/B: next/back | U: undo | X: clear | Enter: confirm']
            if message:
                texts.insert(0,message)
            texts.append(f'Wheel or +/-: zoom | Right-drag or WASD: pan | 0: reset view | {scale/base_scale:.1f}x')
            for i,text in enumerate(texts):
                cv2.putText(image,text,(8,sh+17+19*i),0,.48,(255,255,255),1)
            cv2.imshow(window,image)
            key = cv2.waitKey(20)&255
            if key==27 or cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1:
                raise SystemExit('Line calibration cancelled.')
            if start is None:
                if key in (ord('+'),ord('='),ord('-')):
                    zoom(.8 if key==ord('-') else 1.25,np.array([sw,sh])/2)
                steps = {ord('w'):(0,-80),ord('s'):(0,80),ord('a'):(-80,0),ord('d'):(80,0)}
                if key in steps:
                    move(np.array(steps[key])/scale)
                if key==ord('0'):
                    scale = base_scale
                    origin[:] = 0
            if key in (ord('n'),ord('b')):
                index = (index+(1 if key==ord('n') else -1))%len(names)
            if key==ord('x') and names[index] in selected:
                history.append((index,selected.pop(names[index])))
            if key==ord('u') and history:
                index,previous = history.pop()
                if previous is None:
                    selected.pop(names[index],None)
                else:
                    selected[names[index]] = previous
            if key in (10,13):
                if len(selected)>=4:
                    return selected
                message = 'Select at least four lines in both directions.'
    finally:
        cv2.destroyWindow(window)
