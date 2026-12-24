"""python post.py INDIR OUTDIR [--force]
Rendered 16-bit PNGs (already AgX tone-mapped by Blender) -> finished 8-bit frames: a very light softening, glare around highlights, a little colour fringe toward the edge
of the fisheye, vignette, the fade from the track, and fine grain that changes every frame.
Track: env BEE_TRACK (default ../build/track.npz); the frame count is the track's length (6 s film: 180, long film: 480).
--force: regenerate every p####.png even when it is newer than its r####.png (needed once for the long film: the old p0168-p0179 carry the old fade-out)."""
import sys, os, glob, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); TRACK = os.environ.get('BEE_TRACK') or HERE + '/../build/track.npz'
TR = dict(np.load(TRACK)); FADE = TR['fade']; NFR = len(FADE)
OLD_N = 479                                                                          # part 3 (track of 750 rows): frames 479.. are the new scene
EV = np.asarray(TR['ev'], np.float32) if NFR >= 750 and 'ev' in TR else None         # its eye adaptation raises 'ev' by ~5 stops inside the hive; the 6 s and long films are untouched (EV None)

def frame(src, dst, i):
    a = cv2.imread(src, cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32) / 65535.; h, w = a.shape[:2]
    a = cv2.GaussianBlur(a, (0, 0), .55 * max(w, h) / 960.)                    # very light softening to take the CG edge off
    lin = a ** 2.2                                                                    # back to roughly linear light for the glare
    hi = np.clip(lin - .55, 0, None); s = max(w, h) / 960.
    glare = sum(cv2.GaussianBlur(hi, (0, 0), r * s) * g for r, g in ((3, .30), (12, .18), (40, .10)))
    lin = lin + glare * np.array([1.0, .93, .80], np.float32)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32); cx, cy = (w - 1) / 2, (h - 1) / 2; rx, ry = (x - cx) / (w / 2), (y - cy) / (w / 2); r2 = rx * rx + ry * ry
    for c, k in ((0, 1.0015), (2, .9985)):                                           # lateral chromatic aberration: red out, blue in
        mx = cx + (x - cx) * (1 + (k - 1) * r2 * 2.5); my = cy + (y - cy) * (1 + (k - 1) * r2 * 2.5); lin[..., c] = cv2.remap(np.ascontiguousarray(lin[..., c]), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    lin *= (1 - .28 * np.clip(r2 / 1.1, 0, 1) ** 1.3)[..., None]                     # vignette
    lin *= float(FADE[min(max(i, 0), len(FADE) - 1)]) ** 1.6
    o = np.clip(lin, 0, 1) ** (1 / 2.2)
    g = np.random.default_rng(1000 + i); n = cv2.GaussianBlur(g.normal(0, 1, (h, w)).astype(np.float32), (0, 0), .7 * s)
    if EV is None or i < OLD_N: o = o + n[..., None] * (.018 * (1 - o) * np.sqrt(np.clip(o, 0, 1)) + .004)        # grain, strongest in the mid-tones
    else:                                                                              # part 3 inside the hive: the picture is brightened by up to ~5 stops and already carries more noise; the grain eases off with the ev (-35 % at +5 stops) so it does not read as snow
        gk = 1 - .35 * float(np.clip((EV[min(i, len(EV) - 1)] - EV[OLD_N - 1]) / 5., 0, 1)); o = o + n[..., None] * (.018 * (1 - o) * np.sqrt(np.clip(o, 0, 1)) + .004) * gk
    cv2.imwrite(dst, (np.clip(o, 0, 1) * 255 + .5).astype(np.uint8)[..., ::-1])

if __name__ == '__main__':
    force = '--force' in sys.argv; pos = [x for x in sys.argv[1:] if not x.startswith('--')]
    src, dst = pos[0], pos[1]; os.makedirs(dst, exist_ok=True)
    ps = sorted(glob.glob(src + '/r[0-9][0-9][0-9][0-9].png'))
    print('@@ post: track %s has %d frames, %d rendered frames found%s' % (os.path.basename(TRACK), NFR, len(ps), ', --force' if force else ''), flush=True)
    for p in ps:
        i = int(os.path.basename(p)[1:5]); q = f'{dst}/p{i:04d}.png'
        if i >= NFR: print('@@ warning: frame', i, 'is beyond the track (%d rows); it gets the last fade value' % NFR, flush=True)
        if force or not os.path.exists(q) or os.path.getmtime(q) < os.path.getmtime(p): frame(p, q, i); print('post', i, flush=True)
