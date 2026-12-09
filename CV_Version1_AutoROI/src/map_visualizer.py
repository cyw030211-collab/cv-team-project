from collections import defaultdict,deque
import cv2,numpy as np
from field_map import pixel
from png_io import save_png
from zone_panel import ZonePanel, attach, count_zones, load_zones, people_in

def id_color(gid):
    hue = (int(gid) * 37) % 180

    hsv = np.uint8([[
        [hue, 220, 255]
    ]])

    bgr = cv2.cvtColor(
        hsv,
        cv2.COLOR_HSV2BGR
    )[0, 0]

    return tuple(int(v) for v in bgr)

def render(bg,c,rows,n,fps,out,start,preview=False,*,name='final_map',color_mode='camera',
           details=False,marker_size=7,text_scale=.6,save_trajectory=True,zone_counts=True,side_panel=None):
    groups=defaultdict(list)
    for r in rows: groups[r['frame']].append(r)
    hist=defaultdict(lambda:deque(maxlen=max(2,round(2*fps))))
    panel=ZonePanel(c['height']) if zone_counts else None
    zones=load_zones(c) if zone_counts else None
    width=c['width']+(panel.width if panel else 0)+(side_panel.width if side_panel else 0)
    writer=cv2.VideoWriter(str(out/f'{name}.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(width,c['height']))
    if not writer.isOpened(): raise RuntimeError('Cannot open map video writer')
    traj=bg.copy(); prev={}
    try:
        for k in range(n):
            img=bg.copy(); active=groups[k]; shown=[]; shown_rows=[]
            for r in active:
                if r['status']=='occluded_overlap':
                    continue
                shown.append(((r['x_m'],r['y_m']),people_in(r))); shown_rows.append(r)
                gid=r['global_id']; pt=pixel((r['x_m'],r['y_m']),c)
                if not (0<=pt[0]<c['width'] and 0<=pt[1]<c['height']): continue
                key=(gid,r['segment'])
                color = (55,220,255) if r['camera']=='wide' else (230,180,70)
                if color_mode=='person': color=id_color(gid)
                if color_mode=='team': color={'Yellow':(30,235,255),'White':(245,245,245)}.get(r.get('team'),(160,160,160))
                if color_mode=='speed':
                    level=int(np.clip(r['speed_mps']/8,0,1)*255); color=(255-level,100,level)
                if color_mode=='activity' and 'activity' in r:  # maps without labels keep camera colours
                    from action_classifier import ACTIVITY_HEX, bgr
                    color=bgr(ACTIVITY_HEX.get(r.get('activity'),ACTIVITY_HEX['unknown']))
                if key in prev and prev[key][0]==k-1: cv2.line(traj,prev[key][1],pt,color,1)
                if key in prev and prev[key][0]!=k-1: hist[key].clear()
                prev[key]=(k,pt); hist[key].append(pt)
                if len(hist[key])>1: cv2.polylines(img,[np.array(hist[key],np.int32)],False,color,2)
                # Filled for every frame so a gap-filled frame does not blink; the outline
                # tells measured (black) from interpolated (white) positions.
                outline=(0,0,0) if r['status']=='measured' else (255,255,255)
                cv2.circle(img,pt,marker_size+2,outline,-1)
                cv2.circle(img,pt,marker_size,color,-1)
                label = f'ID {gid:03d}'
                if 'overlap_ids' in r:
                    label = 'ID ' + ' / '.join(f'{member:03d}' for member in r['overlap_ids'])
                if color_mode=='activity' and 'activity' in r:
                    from action_classifier import ACTIVITY_SHORT
                    label += ' ' + ACTIVITY_SHORT.get(r.get('activity'),'?')
                if details:
                    label += (f" {r.get('local_key','')} {r.get('team','Unknown')} "
                              f"({r['x_m']:.1f},{r['y_m']:.1f}) {r['speed_mps']:.1f}m/s {r['status']}")

                text_pos = (pt[0] + 10, pt[1] - 10)

# 검은색 글씨 외곽선
                cv2.putText(img,label,text_pos, cv2.FONT_HERSHEY_SIMPLEX,text_scale,(0, 0, 0),3,cv2.LINE_AA)

# 흰색 ID 표시
                cv2.putText(img,label,text_pos,cv2.FONT_HERSHEY_SIMPLEX,text_scale,(255, 255, 255),1,cv2.LINE_AA)
                end=pixel((r['x_m']+.5*r['vx_mps'],r['y_m']+.5*r['vy_mps']),c)
                if end!=pt: cv2.arrowedLine(img,pt,end,color,1,tipLength=.25)
            cv2.putText(img,f'Time {start+k/fps:.2f}s | tracks {len(active)}',(10,22),cv2.FONT_HERSHEY_SIMPLEX,.55,(20,20,20),2)
            if panel:
                img=attach(img,panel.render(count_zones(shown,zones)))
            if side_panel:
                img=attach(img,side_panel.render(shown_rows))
            writer.write(img)
            if preview:
                h,w=img.shape[:2]; s=min(1,1200/w,750/h); cv2.imshow('Map',cv2.resize(img,(round(w*s),round(h*s)))); cv2.waitKey(1)
    finally: writer.release(); cv2.destroyAllWindows() if preview else None
    if save_trajectory:
        save_png(out/'trajectory_map.png',traj)
