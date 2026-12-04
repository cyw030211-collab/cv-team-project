"""Render the existing field map with additional read-only analysis overlays."""
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from dataset import rows

INK = (232, 242, 243)
MUTED = (178, 196, 207)
PANEL = (32, 43, 50)
COLORS = ((95, 216, 249), (232, 188, 109), (167, 152, 242), (154, 220, 139))


def label(canvas, value, xy, size=.56, color=INK, thickness=1):
    cv2.putText(canvas, str(value), xy, cv2.FONT_HERSHEY_SIMPLEX, size, color, thickness, cv2.LINE_AA)


def save_png(path, canvas):
    ok, buf = cv2.imencode(".png", canvas)
    if not ok:
        raise RuntimeError(f"Cannot encode {path}")
    with path.open("xb") as stream:
        stream.write(buf.tobytes())


class MovementMap:
    def __init__(self, data, zones):
        self.zones = zones
        self.config = data["map_config"]
        png = data["source"] / "map/field_map.png"
        background = cv2.imdecode(np.frombuffer(png.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if background is None or background.shape[1::-1] != (self.config["width"],self.config["height"]):
            raise ValueError(f"Map background and saved map config mismatch: {png}")
        contours = [self.points(zone["contour"], (0, 0)) for zone in zones.values() if zone["contour"] is not None]
        all_points = np.vstack(contours + [np.array([[0,0],[background.shape[1]-1,background.shape[0]-1]])])
        x0,y0 = np.minimum(all_points.min(axis=0)-8, 0)
        x1,y1 = np.maximum(all_points.max(axis=0)+8, (background.shape[1]-1,background.shape[0]-1))
        self.offset = -int(x0), -int(y0)
        self.background = cv2.copyMakeBorder(background,-int(y0),int(y1)+1-background.shape[0],
                                             -int(x0),int(x1)+1-background.shape[1],cv2.BORDER_CONSTANT,value=PANEL)
        for zone in zones.values():
            if zone["contour"] is None or zone["kind"] == "pitch":
                continue
            cv2.polylines(self.background,[self.points(zone["contour"])],True,(180,205,224),2,cv2.LINE_AA)
            for part in (*zone["hole_contours"],*zone.get("halves",{}).values()):
                if part is not None:
                    cv2.polylines(self.background,[self.points(part)],True,(180,205,224),1,cv2.LINE_AA)
        self.masks = {}
        for key, zone in zones.items():
            if zone["contour"] is None:
                continue
            mask = np.zeros(self.background.shape[:2], np.uint8)
            cv2.fillPoly(mask,[self.points(zone["contour"])],1)
            for hole in zone["hole_contours"]:
                cv2.fillPoly(mask,[self.points(hole)],0)
            self.masks[key] = mask

    def pixel(self, xy, offset=None):
        x,y = xy
        c = self.config
        dx,dy = self.offset if offset is None else offset
        if "left_y" in c:
            return (dx + round((y-c["left_y"])*c["y_direction"]*c["ppm"]),
                    dy + round((x-c["top_x"])*c["x_direction"]*c["ppm"]))
        return dx + round((x-c["xmin"])*c["ppm"]),dy + round((c["ymax"]-y)*c["ppm"])

    def points(self, points, offset=None):
        return np.asarray([self.pixel(p, offset) for p in points], np.int32)

    def grid_rectangle(self, gx, gy, size):
        return self.pixel((gx*size,gy*size)),self.pixel(((gx+1)*size,(gy+1)*size))

    def view(self, view, method, size, group_colors=None):
        base = self.background.copy()
        visible = set()
        for row, people, hull, ellipse, cells in view["groups"]:
            number = int(row["cluster_id"].rsplit("-",1)[1])
            color = COLORS[(number - 1 + list(self.zones).index(row["zone"])) % len(COLORS)]
            if group_colors and row["cluster_id"] in group_colors:
                color = group_colors[row["cluster_id"]]
            layer = base.copy()
            if method == "grid":
                for gx,gy in cells:
                    corners = self.grid_rectangle(gx,gy,size)
                    cv2.rectangle(layer,*corners,color,-1)
            else:
                shape = hull if method == "hull" else ellipse
                if shape is not None:
                    points = self.points(shape)
                    if len(points) >= 3:
                        cv2.fillPoly(layer,[points],color)
                    cv2.polylines(layer,[points],len(points)>2,color,2,cv2.LINE_AA)
            mask = self.masks[row["zone"]]
            blended = cv2.addWeighted(base,.63,layer,.37,0)
            cv2.copyTo(blended,mask,base)
            for person in people:
                visible.add(person.global_id)
                p = self.pixel(person.xy)
                cv2.circle(base,p,6,(43,54,58),-1,cv2.LINE_AA)
                cv2.circle(base,p,4,color,-1,cv2.LINE_AA)
            center = self.pixel((row["center_x_m"],row["center_y_m"]))
            cv2.drawMarker(base,center,INK,cv2.MARKER_CROSS,15,2,cv2.LINE_AA)
        for people in view["assigned"].values():
            for person in people:
                if person.global_id not in visible:
                    cv2.circle(base,self.pixel(person.xy),4,MUTED,-1,cv2.LINE_AA)
        for person in view["unassigned"]:
            cv2.circle(base,self.pixel(person.xy),5,(127,155,242),1,cv2.LINE_AA)
        return base


def panel(width,height):
    canvas = np.empty((height,width,3),np.uint8)
    canvas[:] = PANEL
    return canvas


def fit(image,width,height):
    box = panel(width,height)
    scale = min(width/image.shape[1],height/image.shape[0])
    w,h = int(image.shape[1]*scale),int(image.shape[0]*scale)
    x,y = (width-w)//2,(height-h)//2
    box[y:y+h,x:x+w] = cv2.resize(image,(w,h),interpolation=cv2.INTER_AREA)
    return box


def writer(stack,path,pix,fps):
    if path.exists():
        raise FileExistsError(path)
    video = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),fps,pix)
    stack.callback(video.release)
    if not video.isOpened():
        raise RuntimeError(f"Could not create {path}")
    return video


def present_counts(row):
    n, low = row["observed_ids"],row["conditional_min"]
    return str(n) if n == low else f"{low}-{n}"


def render_videos(display,result,data,options,out):
    grid = options["grid_m"]
    with ExitStack() as stack:
        primary = writer(stack,out/"football_group_map.mp4",(1040,760),data["fps"])
        shapes = writer(stack,out/"group_area_comparison.mp4",(1296,720),data["fps"])
        for idx,view in enumerate(result["views"]):
            timestamp = data["start"]+idx/data["fps"]
            frame = panel(1040,760)
            label(frame,"FIELD USE  /  FOOTBALL PITCH CANDIDATE",(24,35),.81,thickness=2)
            frame[57:745,:565] = fit(display.view(view,"hull",grid),565,688)
            label(frame,f"Saved timeline   {timestamp:05.2f} s",(588,101),.69)
            label(frame,"Current hull + measured positions",(588,142),.59)
            for j,(row,*_) in enumerate(view["groups"][:5]):
                y = 185+j*70
                label(frame,f'{row["cluster_id"]}   |   {present_counts(row)} IDs',(588,y),.68, COLORS[j%len(COLORS)],2)
                label(frame,f'Hull {row["hull_m2"]:.0f} m2   |   Recent cells {row["recent_grid_cells"]}',(588,y+25),.52)
            label(frame,"Count range uses logged duplicate candidates.",(588,565),.52,MUTED)
            label(frame,"Camera synchronization is unverified." if not data["mapping"]["sync"]["verified_by_event"]
                  else "Saved timeline is event verified.",(588,592),.52,MUTED)
            if any(not z["available"] for z in display.zones.values()):
                label(frame,"Track / basketball coverage unavailable",(588,619),.52,MUTED)
            label(frame,"Position and space use shown from saved observations.",(588,653),.49,MUTED)
            primary.write(frame)
            comparison = panel(1296,720)
            label(comparison,f"OBSERVED SPACE  /  {timestamp:05.2f} s",(21,34),.8,thickness=2)
            names = ("Current convex hull","Current 90% dispersion ellipse",f"Occupied {grid:g} m cells over {options['recent_s']:g} s")
            for col,(method,title) in enumerate(zip(("hull","ellipse","grid"), names)):
                x = 432*col
                label(comparison,title,(x+20,71),.58)
                comparison[86:681,x+8:x+424] = fit(display.view(view,method,grid),416,595)
            label(comparison,"Hull and ellipse describe spread. Grid cells show sampled occupancy.",(21,704),.53,MUTED)
            shapes.write(comparison)


def render_heatmap(display,result,out,options):
    frame = panel(960,760)
    label(frame,"FIELD USE  /  OBSERVED PERSON-SECONDS",(22,34),.77,thickness=2)
    layer = display.background.copy()
    totals = result["heat_people"]
    maximum = max(totals.values(),default=0)
    if maximum > 0:
        palette = cv2.applyColorMap(np.arange(256,dtype=np.uint8).reshape(-1,1),cv2.COLORMAP_TURBO)[:,0]
        for (zone,x,y), value in totals.items():
            color = tuple(map(int,palette[round(255*value/maximum)]))
            patch = layer.copy()
            cv2.rectangle(patch,*display.grid_rectangle(x,y,options["grid_m"]),color,-1)
            mask = display.masks[zone]
            cv2.copyTo(patch,mask,layer)
    frame[52:738,:570] = fit(layer,570,686)
    label(frame,f"{options['grid_m']:g} m grid cells",(595,125),.72)
    label(frame,f"Maximum  {maximum:.2f} person-s / cell",(595,165),.59)
    if maximum > 0:
        frame[192:214,595:851] = np.tile(palette[None,:,:],(22,1,1))
        label(frame,"0",(595,242),.5)
        label(frame,f"{maximum:.2f}",(806,242),.5)
    label(frame,"Repeated measured positions accumulate.",(595,305),.51,MUTED)
    label(frame,"Coverage gaps can reduce totals.",(595,334),.52,MUTED)
    save_png(out/"space_use_heatmap.png",frame)


def render_courts(display,result,out):
    frame = panel(1000,760)
    label(frame,"BASKETBALL COURT OBSERVABILITY",(25,34),.79,thickness=2)
    frame[54:746,:570] = fit(display.background,570,692)
    for index, zone in enumerate(z for z in display.zones.values() if z["kind"] == "court"):
        y = 128+index*160
        label(frame,zone["name"],(585,y),.76,thickness=2)
        states = sorted({row["court_state"] for row in result["courts"] if row["zone"] == zone["id"]})
        for offset,state in enumerate(states):
            label(frame,state.replace("_"," ").upper(),(585,y+31+offset*23),.55,COLORS[0])
        if not zone["available"] or any(x is None for x in zone["halves"].values()):
            label(frame,"Perimeter / halves / coverage unavailable",(585,y+62),.53,MUTED)
    label(frame,"Unverified court positions are left unmarked.",(585,547),.53,MUTED)
    save_png(out/"basketball_court_availability.png",frame)


def source_review(project,data,result,options,display,out):
    zones = [r for r in result["zones"] if r["zone"] == "soccer" and r["available"]]
    clusters = [r for r in result["clusters"] if r["zone"] == "soccer"]
    if not zones or not clusters:
        return []
    selected = [
        ("peak_observed",max(zones,key=lambda r:r["observed_ids"])),
        ("duplicate_uncertainty",max(zones,key=lambda r:r["possible_duplicate_pairs"])),
        ("hull_vs_grid",max(clusters,key=lambda r:r["hull_m2"]/max(r["recent_grid_m2"],1))),
    ]
    cameras = ("wide","zoom")
    rejected = {}
    for camera in cameras:
        by_frame = defaultdict(list)
        for row in rows(data["source"]/"world_tracks"/f"{camera}_rejected_tracks.csv"):
            if row["reason"] == "outside_soccer_field":
                by_frame[int(row["frame_id"])].append((float(row["foot_x"]),float(row["foot_y"])))
        rejected[camera] = by_frame
    config_path = project/"config/settings.json"
    from dataset import load_json
    config = load_json(config_path)
    registration = load_json(data["source"]/"registration/registration.json")
    report = []
    sync = data["mapping"]["sync"]
    for reason,row in selected:
        canvas = panel(1440,620)
        label(canvas,f'{reason.replace("_"," ").upper()}  /  saved time {row["time_s"]:.2f} s',(16,26),.68)
        for col,cam in enumerate(cameras):
            path = project/config["cameras"][cam]["video"]
            if not path.is_file():
                return report
            source = registration["sources"][cam]
            if path.stat().st_size != source["size"]:
                return report
            cap = cv2.VideoCapture(str(path))
            local_time = (row["time_s"]-sync["offset_s"])/sync["scale"] if cam=="zoom" else row["time_s"]
            idx = round(local_time*cap.get(cv2.CAP_PROP_FPS))
            try:
                if idx < 0 or not cap.set(cv2.CAP_PROP_POS_FRAMES,idx):
                    return report
                ok, view = cap.read()
                if not ok:
                    return report
            finally:
                cap.release()
            for point in rejected[cam][idx]:
                cv2.circle(view,tuple(round(v) for v in point),13,(47,164,255),3,cv2.LINE_AA)
            canvas[55:598,col*515:col*515+515] = fit(view,515,543)
            label(canvas,f"{cam.upper()}  |  source frame {idx}",(col*515+13,54),.56,MUTED)
        view = result["views"][row["frame"]]
        canvas[55:598,1034:1434] = fit(display.view(view,"hull",options["grid_m"]),400,543)
        label(canvas,"Orange: stored outside-pitch rejections. Saved cross-camera timing remains unverified.",
              (16,611),.53,MUTED)
        name = f"{reason}.png"
        save_png(out/name,canvas)
        report.append({"case":reason,"frame":row["frame"],"time_s":row["time_s"],"artifact":name})
    return report
