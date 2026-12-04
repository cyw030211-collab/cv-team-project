"""Estimate a provisional offset from audio; requires FFmpeg on PATH."""
import argparse
import shutil
import subprocess

import numpy as np
from scipy import signal

from field_geometry import ROOT, IMPROVED
from world_homography import load_json, save_json


def estimate(wide, zoom, sample_rate, max_offset):
    a, b = (np.asarray(x,dtype=float) for x in (wide,zoom))
    if min(len(a),len(b)) < sample_rate:
        raise ValueError('At least one second of audio is required per camera')
    a, b = a-a.mean(), b-b.mean()
    score = signal.correlate(a,b,method='fft')
    lags = signal.correlation_lags(len(a),len(b))
    allowed = np.abs(lags) <= round(max_offset*sample_rate)
    lag = lags[allowed]
    # Normalize by the energy of the overlapping interval at each candidate lag.
    a0 = np.maximum(lag,0)
    b0 = np.maximum(-lag,0)
    n = np.minimum(len(a)-a0,len(b)-b0).clip(min=0)
    energy_a = np.r_[0,np.cumsum(a*a)]
    energy_b = np.r_[0,np.cumsum(b*b)]
    a0, b0 = np.minimum(a0,len(a)), np.minimum(b0,len(b))
    denominator = np.sqrt(np.maximum(0,(energy_a[a0+n]-energy_a[a0])*(energy_b[b0+n]-energy_b[b0])))
    candidates = np.divide(score[allowed],denominator,out=np.full(len(lag),-np.inf),where=(denominator>1e-12)&(n>=sample_rate))
    best = int(np.argmax(candidates))
    if not np.isfinite(candidates[best]):
        raise ValueError('No usable overlapping audio')
    return dict(zoom_offset_s=float(lag[best]/sample_rate), correlation=float(candidates[best]),
                sync_verified=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--max-offset',type=float,default=3.)
    p.add_argument('--seconds',type=float,default=45.)
    p.add_argument('--ffmpeg',default='ffmpeg')
    args=p.parse_args()
    if not np.isfinite([args.max_offset,args.seconds]).all() or min(args.max_offset,args.seconds)<=0:
        p.error('Offsets and duration must be positive and finite')
    executable = shutil.which(args.ffmpeg)
    if executable is None and args.ffmpeg == 'ffmpeg':
        try:
            from imageio_ffmpeg import get_ffmpeg_exe
            executable = get_ffmpeg_exe()
        except (ImportError, RuntimeError):
            pass
    if executable is None:
        p.error('FFmpeg executable not found on PATH')
    rate=8000
    settings=load_json(ROOT/'config/settings.json')
    audio={}
    for cam in ('wide','zoom'):
        src=ROOT/settings['cameras'][cam]['video']
        result=subprocess.run([executable,'-v','error','-i',str(src),'-t',str(args.seconds),
                               '-vn','-ac','1','-ar',str(rate),'-f','f32le','pipe:1'],
                              capture_output=True,check=False)
        if result.returncode:
            raise RuntimeError(f'{cam}: FFmpeg could not decode audio: {result.stderr.decode(errors="replace")}')
        audio[cam]=np.frombuffer(result.stdout,dtype='<f4')
    report=estimate(audio['wide'],audio['zoom'],rate,args.max_offset)
    out=IMPROVED/'evaluation'
    out.mkdir(parents=True,exist_ok=True)
    save_json(out/'audio_sync_estimate.json',report)
    print(report)


if __name__=='__main__':
    main()
