"""python qc.py MP4 FRAMEDIR [--quick] [--out DIR]
Quality control of the finished film. MP4 = the muxed film, FRAMEDIR = the post frames (p0000.png ...) it was made from.
Writes report.txt, spectrogram.png, contact.png into DIR (default ../build/qc) and prints PASS / WARN / FAIL lines. Exit code 1 if anything FAILs.
Env BEE_TRACK = the track the film was made from (default ../build/track.npz): its length is the expected frame count / duration and its fade says
where black ends are allowed. For a track longer than 180 frames there is an extra flicker/jump check across the join at frames 175-185."""
import sys, os, re, glob, subprocess, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); OLD_NF = 180
def _opt(name):
    a = sys.argv; return a[a.index(name) + 1] if name in a and a.index(name) + 1 < len(a) else None
OUT = os.path.abspath(_opt('--out')) if _opt('--out') else os.path.join(HERE, '..', 'build', 'qc'); os.makedirs(OUT, exist_ok=True)
OUTLBL = 'build\\qc' if not _opt('--out') else OUT
TRACK = os.environ.get('BEE_TRACK') or os.path.join(HERE, '..', 'build', 'track.npz')
FADE = np.load(TRACK)['fade'] if os.path.exists(TRACK) else None
NFR, FPS = (len(FADE) if FADE is not None else OLD_NF), 30.
if FADE is not None and (FADE >= .99).any(): HEAD_END = np.argmax(FADE >= .99) / FPS; TAIL_START = (len(FADE) - 1 - np.argmax(FADE[::-1] >= .99)) / FPS + 1 / FPS   # picture is fully visible between these
else: HEAD_END, TAIL_START = .25, NFR / FPS - .3                                                                                                              # no track / no clear fade: the old constants
HIVE = NFR >= 750                                                                                                                                                              # part 3, "Into the hive": 750 frames = 25.000 s
if HIVE:
    sys.path.insert(0, HERE); import world_hive as WH
    DARK = (WH.F_SLOT[0], WH.F_INSIDE[0] + 30)                                                                                                                                 # the dark passage: through the slot and the first second inside (eye adaptation)
lines = []; nfail = 0
def rep(level, msg):
    global nfail; nfail += level == 'FAIL'; s = '%-4s %s' % (level, msg); lines.append(s); print(s, flush=True)
def sh(cmd): r = subprocess.run(cmd, capture_output=True); return r.stdout, r.stderr.decode('utf8', 'replace')
def probe(mp4, sel, entries):
    o, _ = sh(['ffprobe', '-v', 'error', '-select_streams', sel, '-show_entries', 'stream=' + entries, '-of', 'default=nw=1', mp4]); d = {}
    for l in o.decode().split('\n'):
        if '=' in l: k, v = l.strip().split('=', 1); d[k] = v
    return d
def fnum(x):
    try: return float(x)
    except Exception: return None

def main():
    a = [x for k, x in enumerate(sys.argv[1:], 1) if not x.startswith('--') and sys.argv[k - 1] != '--out']; quick = '--quick' in sys.argv
    if len(a) < 2: print(__doc__); sys.exit(2)
    mp4, fdir = a[0], a[1]
    if not os.path.exists(mp4): rep('FAIL', 'MP4 not found: ' + mp4); finish(); return
    # ---- 1. counts and durations
    v = probe(mp4, 'v:0', 'width,height,nb_read_frames,duration,avg_frame_rate'); o, _ = sh(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0', '-show_entries', 'stream=nb_read_frames,duration,width,height', '-of', 'default=nw=1', mp4])
    v = dict(l.split('=', 1) for l in o.decode().split() if '=' in l); W, H = int(v['width']), int(v['height']); nf = int(v['nb_read_frames']); vd = fnum(v.get('duration'))
    fo, _ = sh(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'default=nw=1:nk=1', mp4]); fd = fnum(fo.decode().strip())
    rep('PASS' if nf == NFR else 'FAIL', 'frame count %d (want %d), %dx%d%s' % (nf, NFR, W, H, ' [quick]' if quick else ''))
    vd = vd if vd else fd; ok = vd is not None and abs(vd - NFR / FPS) <= 1 / FPS
    rep('PASS' if ok else 'FAIL', 'video duration %s s (want %.3f +-%.3f)' % (vd, NFR / FPS, 1 / FPS))
    au = probe(mp4, 'a:0', 'duration,codec_name,sample_rate'); ad = fnum(au.get('duration'))
    if ad is None: rep('FAIL', 'no audio stream')
    else: rep('PASS' if abs(ad - (vd or NFR / FPS)) <= 1 / FPS + .02 else 'FAIL', 'audio %s duration %.3f s vs video %.3f s' % (au.get('codec_name'), ad, vd or 0))
    # ---- ffmpeg detectors
    _, e = sh(['ffmpeg', '-hide_banner', '-nostats', '-i', mp4, '-vf', 'blackdetect=d=0.1:pix_th=0.05,freezedetect=n=-60dB:d=0.2', '-an', '-f', 'null', '-'])
    bl = re.findall(r'black_start:([\d.]+) black_end:([\d.]+)', e); fz = re.findall(r'freeze_start: ([\d.]+)', e)
    bad = [(s, t) for s, t in bl if not (float(s) < HEAD_END or float(t) >= TAIL_START)]
    if HIVE:                                                                                      # part 3: the dark passage through the slot may be very dark; blackdetect there is only a WARN (truly black frames FAIL below)
        dk = [(s, t) for s, t in bad if float(s) >= DARK[0] / FPS - .1 and float(t) <= (DARK[1] + 1) / FPS + .1]; bad = [x for x in bad if x not in dk]
        if dk: rep('WARN', 'blackdetect: dark passage (frames %d-%d) has %d near-black segment(s): %s' % (DARK[0], DARK[1], len(dk), dk))
    rep('PASS' if not bad else 'FAIL', 'blackdetect: %d segment(s)%s (fade at ends is expected)' % (len(bl), ' - unexpected: ' + str(bad) if bad else ''))
    fze = re.findall(r'freeze_start: ([\d.]+)\s*\n.*?freeze_duration: ([\d.]+)', e, re.S)
    rep('PASS' if not fz else 'WARN', 'freezedetect: %d frozen segment(s)%s' % (len(fz), ' at ' + ', '.join(fz) + ' s' if fz else ''))
    # ---- 2. per-PNG numpy checks
    ps = sorted(p for p in glob.glob(os.path.join(fdir, 'p[0-9][0-9][0-9][0-9].png')) if int(os.path.basename(p)[1:5]) < NFR)   # parts 1 and 2 share a folder: leave out the longer film's frames
    if not ps: rep('FAIL', 'no post PNGs in ' + fdir)
    else:
        if len(ps) != NFR: rep('WARN', '%d post PNGs (want %d)' % (len(ps), NFR))
        idx = [int(os.path.basename(p)[1:5]) for p in ps]; ims = Frames(ps); nanb = []; mean = []; gs = []   # one frame in memory at a time (750 frames of 1920x1080 at once would be 5 GB)
        for i, m in zip(idx, ims):
            if m is None: nanb.append(i); continue
            x = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY).astype(np.float32); mean.append(x.mean()); gs.append(cv2.resize(x, (8 * 16, 8 * 16), interpolation=cv2.INTER_AREA))
        rep('PASS' if not nanb else 'FAIL', 'PNG integrity / NaN-free: %s' % ('ok' if not nanb else 'bad ' + str(nanb)))
        if nanb: ims = Frames([p for p, i in zip(ps, idx) if i not in nanb]); idx = [i for i in idx if i not in nanb]
        mean = np.array(mean); fade = FADE
        dark = [i for i, m in zip(idx, mean) if m < 3 and not (fade[i] < .99 if fade is not None and i < len(fade) else (i < 8 or i > 171))]
        if HIVE:                                                                                  # part 3: inside the dark passage only mean luma < 1 is a FAIL; 1..3 is reported as a WARN with the frames
            dpass = [i for i in dark if DARK[0] <= i <= DARK[1]]; dark = [i for i in dark if not (DARK[0] <= i <= DARK[1])] + [i for i in dpass if mean[idx.index(i)] < 1]
            dwarn = [i for i in dpass if mean[idx.index(i)] >= 1]
            if dwarn: rep('WARN', 'dark passage (frames %d-%d): very dark frames (1 <= mean luma < 3): %s' % (DARK[0], DARK[1], dwarn))
        rep('PASS' if not dark else 'FAIL', 'black frames (mean luma<3, outside fades): %s' % (dark or 'none'))
        rep('PASS' if mean.min() < 250 and mean[len(mean) // 2] > 15 else 'WARN', 'mean luma range %.1f-%.1f' % (mean.min(), mean.max()))
        mask = np.ones(len(gs) - 1, bool)
        if fade is not None:
            df = np.abs(np.diff(fade[idx])); mask = df < .004; mask = np.convolve(~mask, np.ones(3), 'same') == 0 if len(mask) > 3 else mask
        d = np.abs(np.diff(mean)); med = np.median(d[mask]) + 1e-6; jumps = [(idx[k + 1], round(float(d[k]), 2)) for k in range(len(d)) if mask[k] and d[k] > max(3 * med, .75)]
        rep('PASS' if not jumps else 'WARN', 'brightness jumps >3x median (%.2f): %s' % (med, jumps[:10] or 'none'))
        bd = np.array([np.abs(gs[k + 1] - gs[k]).reshape(8, 16, 8, 16).mean((1, 3)).max() for k in range(len(gs) - 1)])
        bm = np.median(bd[mask]) + 1e-6; pops = [(idx[k + 1], round(float(bd[k] / bm), 1)) for k in range(len(bd)) if mask[k] and bd[k] > max(3 * bm, 4)]
        rep('PASS' if not pops else 'WARN', '8x8 block change spikes >3x median (%.2f): %s' % (bm, pops[:10] or 'none'))
        # ---- the long film: the join between the reused 6 s render (frames 0-179) and the new frames. Steps across frames 175..185 against the median step of the whole film
        if NFR > OLD_NF:
            pos = {i: k for k, i in enumerate(idx)}; ks = [pos[i] for i in range(175, 185) if i in pos and i + 1 in pos]
            if len(ks) < 10: rep('WARN', 'join check frames 175-185: frames missing in %s' % fdir)
            else:
                jd = [float(d[k]) for k in ks]; jb = [float(bd[k]) for k in ks]; jm, jbm = max(3 * med, .75), max(3 * bm, 4); bad = [i for i, a, b in zip(range(175, 185), jd, jb) if a > jm or b > jbm]; k179 = pos[179]
                rep('PASS' if not bad else 'WARN', 'join 179|180 flicker/jump check (175-185): brightness step max %.2f (limit %.2f), 8x8 block change max %.2f (limit %.2f), step across the join %.2f / %.2f%s'
                    % (max(jd), jm, max(jb), jbm, float(d[k179]), float(bd[k179]), '; over the limit after frame(s) %s' % bad if bad else ''))
        if HIVE:                                                                                  # part 3: the second join, 479|480 (frames 475..485): reused long-film render -> the new scene
            pos = {i: k for k, i in enumerate(idx)}; ks = [pos[i] for i in range(475, 485) if i in pos and i + 1 in pos]
            if len(ks) < 10: rep('WARN', 'join check frames 475-485: frames missing in %s' % fdir)
            else:
                jd = [float(d[k]) for k in ks]; jb = [float(bd[k]) for k in ks]; jm, jbm = max(3 * med, .75), max(3 * bm, 4); bad = [i for i, a, b in zip(range(475, 485), jd, jb) if a > jm or b > jbm]; k479 = pos[479]
                rep('PASS' if not bad else 'WARN', 'join 479|480 flicker/jump check (475-485): brightness step max %.2f (limit %.2f), 8x8 block change max %.2f (limit %.2f), step across the join %.2f / %.2f%s'
                    % (max(jd), jm, max(jb), jbm, float(d[k479]), float(bd[k479]), '; over the limit after frame(s) %s' % bad if bad else ''))
        # ---- PSNR decoded mp4 vs PNG
        dp = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', mp4, '-an', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-vf', 'scale=in_range=tv:out_range=pc:in_color_matrix=bt709', '-'], stdout=subprocess.PIPE); fs = W * H * 3
        low = []; ps_all = []
        for k, m in enumerate(ims):
            raw = dp.stdout.read(fs)                                                                  # the decoded film is streamed too
            if len(raw) < fs: break
            ph, pw = m.shape[:2]
            if ph > H or pw > W or H - ph > 1 or W - pw > 1: continue
            dec = np.frombuffer(raw, np.uint8).reshape(H, W, 3)[:ph, :pw]; mse = ((dec.astype(np.float32) - m) ** 2).mean(); p = 99. if mse < 1e-9 else 10 * np.log10(255 ** 2 / mse); ps_all.append(p)
            if p < 32: low.append((idx[k], round(float(p), 1)))
        dp.stdout.close(); dp.wait()
        if ps_all: rep('PASS' if not low else 'WARN', 'PSNR mp4 vs PNG: min %.1f dB, mean %.1f dB%s' % (min(ps_all), np.mean(ps_all), '; below 32 dB: %s' % low[:10] if low else ''))
        else: rep('WARN', 'PSNR: nothing comparable (size mismatch?)')
        contact(ims, idx)
    # ---- loudness of the MP4's AAC track
    _, e = sh(['ffmpeg', '-hide_banner', '-nostats', '-i', mp4, '-vn', '-af', 'ebur128=peak=true', '-f', 'null', '-']); sm = e[e.rfind('Summary:'):]
    mi = re.search(r'I:\s+(-?[\d.]+) LUFS', sm); mt = re.search(r'Peak:\s+(-?[\d.]+) dBFS', sm)
    if mi and mt:
        I, T = float(mi.group(1)), float(mt.group(1)); rep('PASS' if abs(I + 16) <= 1 else 'WARN', 'integrated loudness %.1f LUFS (target -16 +-1)' % I); rep('PASS' if T <= -1 else 'FAIL', 'true peak %.1f dBTP (limit -1.0)' % T)
    else: rep('FAIL', 'loudness could not be measured')
    spectro(mp4); finish()

class Frames:
    """The post PNGs as a sequence that reads each picture from disk when it is asked for."""
    def __init__(s, ps): s.ps = ps
    def __len__(s): return len(s.ps)
    def __getitem__(s, k): return cv2.imdecode(np.fromfile(s.ps[k], np.uint8), cv2.IMREAD_COLOR)      # not imread: non-ASCII paths. An index past the end raises IndexError, which ends a for loop

def contact(ims, idx):
    sel = [(i, ims[k]) for k, i in enumerate(idx) if i % 6 == 0]; h0, w0 = ims[0].shape[:2]; tw = 192; th = int(round(tw * h0 / w0)); cols = 6; rows = (len(sel) + cols - 1) // cols
    sheet = np.zeros((rows * th, cols * tw, 3), np.uint8)
    for n, (i, m) in enumerate(sel):
        r, c = divmod(n, cols); t = cv2.resize(m, (tw, th), interpolation=cv2.INTER_AREA).copy(); lab = 'f%d  %.2fs' % (i, i / FPS)
        cv2.putText(t, lab, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(t, lab, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1, cv2.LINE_AA); sheet[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = t
    cv2.imencode('.png', sheet)[1].tofile(os.path.join(OUT, 'contact.png')); rep('PASS', 'contact sheet: %d frames -> %s\\contact.png' % (len(sel), OUTLBL))

def spectro(mp4):
    from scipy.signal import spectrogram
    raw, _ = sh(['ffmpeg', '-v', 'error', '-i', mp4, '-vn', '-ac', '1', '-ar', '48000', '-f', 'f32le', '-']); x = np.frombuffer(raw, np.float32)
    if len(x) < 4800: rep('WARN', 'spectrogram: no audio'); return
    f, tt, S = spectrogram(x, 48000, nperseg=2048, noverlap=1536); dB = 10 * np.log10(S + 1e-12); dB = np.clip((dB - (dB.max() - 90)) / 90, 0, 1)
    k = f <= 12000; img = (dB[k][::-1] * 255).astype(np.uint8); wpx = int(round(160 * NFR / FPS)); img = cv2.resize(img, (wpx, 360), interpolation=cv2.INTER_AREA); img = cv2.applyColorMap(img, cv2.COLORMAP_MAGMA)   # 160 px per second: 960 for the 6 s film
    for s in range(0, int(NFR / FPS + 1e-6) + 1, 1 if NFR <= OLD_NF else 2): cv2.putText(img, '%ds' % s, (min(s * 160 + 3, wpx - 30), 354), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1, cv2.LINE_AA)
    for hz in (1000, 4000, 8000): y = int(360 * (1 - hz / 12000)); cv2.putText(img, '%dk' % (hz // 1000), (3, y), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imencode('.png', img)[1].tofile(os.path.join(OUT, 'spectrogram.png')); rep('PASS', 'spectrogram -> %s\\spectrogram.png' % OUTLBL)

def finish():
    c = lambda k: sum(l.startswith(k) for l in lines); s = 'SUMMARY: %d PASS, %d WARN, %d FAIL' % (c('PASS'), c('WARN'), c('FAIL')); print(s)
    open(os.path.join(OUT, 'report.txt'), 'w', encoding='utf8').write('\n'.join(lines + [s]) + '\n'); sys.exit(1 if nfail else 0)

if __name__ == '__main__': main()


