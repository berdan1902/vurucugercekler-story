"""Vurucu Gerçekler - ayet story generator.

Usage:
  python3 pipeline/story.py text REF                      # print TTS texts for REF (e.g. 94:5-6)
  python3 pipeline/story.py build REF AR.mp3 TR.mp3 OUT.mp4 [--motif NAME] [--maqam NAME] [--stills]

REF: "sure:ayet" or "sure:ayet-ayet". AR.mp3 = Arabic recitation, TR.mp3 = Turkish meal (ElevenLabs).
Motifs: bloom, stars, waves, dawn, hourglass.  Maqams: saba, hicaz, ussak, kurdi, rast.
"""
import json, math, os, re, subprocess, sys, unicodedata
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from scipy.signal import fftconvolve, butter, sosfilt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sures import SURE_ADLARI, tr_upper

FD = os.path.join(HERE, 'fonts') + '/'
W, H, FPS, SR = 1080, 1920, 30, 48000
GOLD = (232, 193, 112)
GOLD_L = (250, 228, 165)
CREAM = (244, 236, 222)
QURAN = None


# ---------------------------------------------------------------- text
def load_verses(ref):
    global QURAN
    if QURAN is None:
        QURAN = json.load(open(os.path.join(HERE, 'data', 'quran.json')))
    s, a = ref.split(':')
    a0, a1 = (a.split('-') + [a])[:2]
    vs = [QURAN[f'{s}:{k}'] for k in range(int(a0), int(a1) + 1)]
    return int(s), int(a0), int(a1), vs


def label(ref):
    s, a0, a1, _ = load_verses(ref)
    ay = f'{a0}. AYET' if a0 == a1 else f'{a0}-{a1}. AYETLER'
    return f'{tr_upper(SURE_ADLARI[s - 1])} SURESİ  ·  {ay}', \
        f'{SURE_ADLARI[s - 1]} Suresi, {a0 if a0 == a1 else f"{a0}-{a1}"}. Ayet'


def tts_texts(ref):
    _, _, _, vs = load_verses(ref)
    ar = ' ... '.join(v['ar_simple'] for v in vs)
    tr = ' '.join(v['tr'].rstrip('.') + '.' for v in vs)
    return ar, tr


def ar_words(ref, with_verse=False):
    _, _, _, vs = load_verses(ref)
    words, vidx = [], []
    for vi, v in enumerate(vs):
        for tok in v['ar'].split():
            if any(unicodedata.category(c).startswith('L') for c in tok) or not words:
                words.append(tok); vidx.append(vi)
            else:
                words[-1] += tok  # standalone pause mark -> attach
    return (words, vidx) if with_verse else words


def tr_words(ref):
    _, tr = tts_texts(ref)
    return tr.split()


def letters(w):
    return sum(1 for c in w if unicodedata.category(c).startswith('L'))


# ---------------------------------------------------------------- audio helpers
def load(path):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-f', 'f32le', '-ac', '1', '-ar', str(SR), '-'],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).astype(np.float64)


def speech_intervals(x, thr_db=-38, min_sil=0.18):
    k = int(0.01 * SR)
    n = len(x) // k
    e = np.sqrt(np.mean(x[:n * k].reshape(n, k) ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(e)
    on = db > thr_db + (db.max() - (-6)) * 0  # absolute threshold
    on = db > thr_db
    ivs, i = [], 0
    while i < n:
        if on[i]:
            j = i
            while j < n and on[j]: j += 1
            ivs.append([i * 0.01, j * 0.01]); i = j
        else:
            i += 1
    merged = []
    for s, e_ in ivs:
        if merged and s - merged[-1][1] < min_sil:
            merged[-1][1] = e_
        else:
            merged.append([s, e_])
    return [m for m in merged if m[1] - m[0] > 0.05]


def word_times(x, words, weight):
    ivs = speech_intervals(x)
    total = sum(e - s for s, e in ivs)
    ws = np.array([weight(w) + 1.0 for w in words]); cum = np.concatenate([[0], np.cumsum(ws)]) / ws.sum()
    def at(frac):
        tt = frac * total
        for s, e in ivs:
            if tt <= e - s: return s + tt
            tt -= e - s
        return ivs[-1][1]
    return [at(c) for c in cum[:-1]], ivs


def bp(x, lo, hi, o=2): return sosfilt(butter(o, [lo, hi], btype='band', fs=SR, output='sos'), x)
def lp(x, f, o=2): return sosfilt(butter(o, f, btype='low', fs=SR, output='sos'), x)
def hp(x, f, o=2): return sosfilt(butter(o, f, btype='high', fs=SR, output='sos'), x)


def ir(sec, decay, seed):
    r = np.random.default_rng(seed); n = int(sec * SR); t = np.arange(n) / SR
    h = lp(r.standard_normal(n) * np.exp(-t / decay), 6000)
    m = int(0.012 * SR); h[:m] *= np.linspace(0, 1, m)
    return h / np.sqrt(np.sum(h ** 2))


MAQAMS = {
    'saba': [0, 150, 300, 400, 700, 800, 1000, 1200],
    'hicaz': [0, 100, 400, 500, 700, 800, 1000, 1200],
    'ussak': [0, 150, 300, 500, 700, 800, 1000, 1200],
    'kurdi': [0, 100, 300, 500, 700, 800, 1000, 1200],
    'rast': [0, 200, 350, 500, 700, 900, 1050, 1200],
}


# ---------------------------------------------------------------- build
def build(ref, ar_mp3, tr_mp3, out, motif='bloom', maqam='saba', stills=False, seed=None):
    seed = seed if seed is not None else abs(hash(ref)) % 10000
    rng = np.random.default_rng(seed)
    ar = load(ar_mp3); tr = load(tr_mp3)
    AW, TW = ar_words(ref), tr_words(ref)
    aw_t, a_iv = word_times(ar, AW, letters)
    tw_t, t_iv = word_times(tr, TW, len)
    A0 = 0.35
    a_s, a_e = a_iv[0][0], a_iv[-1][1]
    t_s, t_e = t_iv[0][0], t_iv[-1][1]
    AR_T = [A0 + (x - a_s) for x in aw_t]
    AR_END = A0 + (a_e - a_s)
    T0 = AR_END + 0.75
    TR_T = [T0 + (x - t_s) for x in tw_t]
    TR_END = T0 + (t_e - t_s)
    OUTRO = TR_END + 0.6
    TOTAL = OUTRO + 2.8
    N = int(TOTAL * SR)
    t = np.arange(N) / SR

    # ---- voice
    voice = np.zeros(N)
    def place(buf, sig, t0, g=1.0):
        i = int(t0 * SR); j = min(N, i + len(sig))
        if j > i: buf[i:j] += sig[:j - i] * g
    def cut(x, s, e):
        s = max(0, s - 0.06); e = e + 0.25
        y = x[int(s * SR):int(e * SR)].copy(); f = int(0.015 * SR)
        y[:f] *= np.linspace(0, 1, f); y[-int(0.08 * SR):] *= np.linspace(1, 0, int(0.08 * SR))
        return y
    place(voice, cut(ar, a_s, a_e), A0 - 0.06)
    place(voice, cut(tr, t_s, t_e), T0 - 0.06)
    voice = hp(voice, 75)
    voice_out = voice + 0.05 * fftconvolve(voice, ir(0.7, 0.18, 1))[:N]
    env = np.convolve(np.abs(voice), np.ones(int(0.03 * SR)) / int(0.03 * SR), mode='same')[::480]
    o, v = np.zeros_like(env), 0
    for i, x in enumerate(env):
        a = math.exp(-1 / 5) if x > v else math.exp(-1 / 60); v = a * v + (1 - a) * x; o[i] = v
    envs = np.interp(np.arange(N), np.arange(len(o)) * 480, o)
    envs = np.clip(envs / (np.percentile(envs[envs > 1e-4], 90) + 1e-9), 0, 1)
    duck = 1 - 0.62 * envs

    # ---- music
    D4 = 293.66
    root = D4 * 2 ** (rng.integers(-2, 3) / 12)
    drone = (0.55 * np.sin(2 * np.pi * root / 4 * t) + 0.35 * np.sin(2 * np.pi * (root / 4 + 0.2) * t + 1)
             + 0.28 * np.sin(2 * np.pi * root * 3 / 8 * t) + 0.22 * np.sin(2 * np.pi * root / 2 * t + .4))
    drone *= (0.75 + 0.25 * np.sin(2 * np.pi * 0.07 * t))
    drone = lp(drone * np.interp(t, [0, 0.3, OUTRO, OUTRO + 1, TOTAL - 1, TOTAL], [.35, .65, .6, .75, .5, 0]), 900)
    sc = MAQAMS[maqam]
    def phrase(t0, dur, vel, end_on_root=True):
        notes, tt, idx = [], t0, int(rng.integers(3, 6))
        while tt < t0 + dur - 0.4:
            d = float(rng.choice([0.45, 0.55, 0.7, 1.1]))
            notes.append((tt, d, sc[idx], vel)); tt += d
            idx = int(np.clip(idx + rng.choice([-1, -1, -2, 1, 0]), 0, 6))
        if end_on_root: notes.append((tt, 1.2, 0, vel * 0.9))
        return notes
    notes = [(0.0, 2.2, sc[4], .5)]
    notes += phrase(AR_END + 0.02, 0.7, .55, False)
    notes += phrase(OUTRO + 0.1, TOTAL - OUTRO - 1.6, .6)
    pitch = np.full(N, np.nan); amp = np.zeros(N)
    for (s, d, c, vel) in notes:
        i0, i1 = int(s * SR), min(N, int((s + d + 0.25) * SR))
        if i1 <= i0: continue
        f = root * 2 ** (c / 1200); tt = np.arange(i1 - i0) / SR
        e = np.minimum(1, tt / 0.14) * np.clip((d + 0.25 - tt) / 0.35, 0, 1)
        vib = 1 + (2 ** (11 / 1200) - 1) * np.sin(2 * np.pi * 5.1 * tt) * np.clip((tt - 0.3) / 0.4, 0, 1)
        prev = pitch[i0 - 1] if i0 > 0 and not np.isnan(pitch[i0 - 1]) else f
        g = np.clip(tt / 0.07, 0, 1)
        pitch[i0:i1] = prev * (1 - g) + f * vib * g
        amp[i0:i1] = np.maximum(amp[i0:i1], e * vel)
    pitch = np.where(np.isnan(pitch), root, pitch)
    ph = np.cumsum(2 * np.pi * pitch / SR)
    ney = sum(a * np.sin((k + 1) * ph) for k, a in enumerate([1, .42, .22, .12, .07, .04, .02]))
    breath = bp(rng.standard_normal(N), 600, 3200) * .35 + bp(rng.standard_normal(N), 250, 500) * .2
    ney = lp((ney * .8 + breath * (.6 + .4 * np.sin(ph * .5) ** 2)) * amp, 4200)
    music = drone * .55 + ney * .3
    mL = music + .55 * fftconvolve(music, ir(3.2, .9, 11))[:N]
    mR = music + .55 * fftconvolve(music, ir(3.2, .9, 12))[:N]
    # sfx
    sfx = np.zeros(N)
    n0 = int(2 * SR); t0_ = np.arange(n0) / SR
    place(sfx, lp(np.sin(2 * np.pi * np.cumsum(42 + 30 * np.exp(-t0_ / .08)) / SR) * np.exp(-t0_ / .6)
                  * np.minimum(1, t0_ / .01), 300), 0.0, 0.1)
    def whoosh(dur, lo, hi, s_):
        n = int(dur * SR); tt = np.arange(n) / SR
        return bp(np.random.default_rng(s_).standard_normal(n), lo, hi) * np.sin(np.pi * tt / dur) ** 2
    place(sfx, whoosh(1.4, 2000, 9000, 8), 0.0, 0.04)
    place(sfx, whoosh(1.4, 120, 1500, 5), AR_END - 0.2, 0.18)
    def chime(t0, fr, g, dec=1.6):
        n = int(dec * 3 * SR); tt = np.arange(n) / SR
        place(sfx, sum(np.sin(2 * np.pi * f * tt) * np.exp(-tt / dec) / (i + 1) for i, f in enumerate(fr))
              * np.minimum(1, tt / .01), t0, g)
    chime(OUTRO + 0.4, [root * 2, root * 2 * 2 ** (7 / 12), root * 4], 0.035, 2.0)
    n = int(2.5 * SR); tt = np.arange(n) / SR
    place(sfx, lp(np.sin(2 * np.pi * 48 * tt) * np.exp(-tt / .7) * np.minimum(1, tt / .06), 200), OUTRO + 0.85, 0.16)
    sfx = sfx + .35 * fftconvolve(sfx, ir(2.0, .5, 21))[:N]
    L = voice_out + (mL * .135 + sfx * .33) * duck
    R = voice_out + (mR * .135 + sfx * .33) * duck
    fade = np.interp(t, [0, .05, TOTAL - .9, TOTAL], [0, 1, 1, 0])
    st = np.stack([L * fade, R * fade], 1); st /= np.max(np.abs(st)) / .89
    work = out + '.work'; os.makedirs(work, exist_ok=True)
    st.astype(np.float32).tofile(f'{work}/mix.f32')
    m = subprocess.run(['ffmpeg', '-hide_banner', '-f', 'f32le', '-ar', str(SR), '-ac', '2', '-i', f'{work}/mix.f32',
                        '-af', 'loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json', '-f', 'null', '-'],
                       capture_output=True, text=True).stderr
    js = json.loads(m[m.rindex('{'):m.rindex('}') + 1])
    af = ('loudnorm=I=-14:TP=-1.5:LRA=11:linear=true:measured_I=%s:measured_TP=%s:measured_LRA=%s:measured_thresh=%s:offset=%s'
          % (js['input_i'], js['input_tp'], js['input_lra'], js['input_thresh'], js['target_offset']))
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-f', 'f32le', '-ar', str(SR), '-ac', '2', '-i', f'{work}/mix.f32',
                    '-af', af, '-c:a', 'pcm_s16le', f'{work}/mix.wav'], check=True)

    # ---- visuals
    R_ = Renderer(ref, AW, AR_T, TW, TR_T, dict(A0=A0, AR_END=AR_END, T0=T0, TR_END=TR_END, OUTRO=OUTRO, TOTAL=TOTAL),
                  motif, seed)
    if stills:
        ts = [0.3, (A0 + AR_END) / 2, AR_END + 0.1, T0 + 1.0, (T0 + TR_END) / 2, OUTRO + 2.0]
        ims = [Image.fromarray(R_.frame(x)).resize((360, 640)) for x in ts]
        sheet = Image.new('RGB', (360 * len(ims), 640))
        for i, im in enumerate(ims): sheet.paste(im, (i * 360, 0))
        sheet.save(f'{work}/stills.jpg', quality=88)
        print('stills:', f'{work}/stills.jpg')
        if stills == 'only': return
    # render in 2 processes
    nf = int(round(TOTAL * FPS)); mid = nf // 2
    parts = [(0, mid, f'{work}/p1.mp4'), (mid, nf, f'{work}/p2.mp4')]
    pids = []
    for (f0, f1, path) in parts:
        pid = os.fork()
        if pid == 0:
            R_.render_frames(f0, f1, path); os._exit(0)
        pids.append(pid)
    for pid in pids: os.waitpid(pid, 0)
    with open(f'{work}/list.txt', 'w') as f:
        for _, _, p in parts: f.write(f"file '{os.path.abspath(p)}'\n")
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-f', 'concat', '-safe', '0', '-i', f'{work}/list.txt', '-c', 'copy',
                    f'{work}/video.mp4'], check=True)
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', f'{work}/video.mp4', '-i', f'{work}/mix.wav', '-map', '0:v',
                    '-map', '1:a', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart',
                    '-shortest', out], check=True)
    print(json.dumps(dict(out=out, duration=round(TOTAL, 2), arabic_end=round(AR_END, 2), turkish=[round(T0, 2), round(TR_END, 2)])))


# ---------------------------------------------------------------- renderer
def cl(x, a=0.0, b=1.0): return max(a, min(b, x))
def ss(a, b, x):
    u = cl((x - a) / (b - a)) if b != a else float(x >= a); return u * u * (3 - 2 * u)
def win(t, a, b, c, d): return ss(a, b, t) * (1 - ss(c, d, t))
def eo(x): x = cl(x); return 1 - (1 - x) ** 3
def eio(x): x = cl(x); return x * x * (3 - 2 * x)


def font(name, size, weight=None):
    f = ImageFont.truetype(FD + name, size)
    if weight is not None: f.set_variation_by_axes([weight])
    return f


def text_sprite(txt, f, color, rtl=False, grad=None, spacing=0):
    kw = dict(direction='rtl', language='ar') if rtl else {}
    asc, desc = f.getmetrics()
    if spacing:
        ws = [f.getlength(ch) for ch in txt]
        w = int(sum(ws) + spacing * (len(txt) - 1)) + 40; h = asc + desc + 40
        m = Image.new('L', (w, h), 0); d = ImageDraw.Draw(m); x = 20
        for ch, cw in zip(txt, ws): d.text((x, 20), ch, font=f, fill=255); x += cw + spacing
    else:
        bb = f.getbbox(txt, **kw)
        w, h = bb[2] - bb[0] + 40, asc + desc + 40
        m = Image.new('L', (w, h), 0)
        ImageDraw.Draw(m).text((20 - bb[0], 20 + asc), txt, font=f, fill=255, anchor='ls', **kw)
    if grad:
        g = np.linspace(0, 1, m.size[1])[:, None, None]
        c0, c1 = np.array(grad[0], np.float32), np.array(grad[1], np.float32)
        rgb = (c0 + (c1 - c0) * g) * np.ones((1, m.size[0], 1))
    else:
        rgb = np.ones((m.size[1], m.size[0], 3)) * np.array(color, np.float32)
    return Image.fromarray(np.dstack([rgb, np.asarray(m, np.float32)]).astype(np.uint8), 'RGBA')


def with_alpha(sp, a):
    if a >= 0.999: return sp
    r, g, b, al = sp.split()
    return Image.merge('RGBA', (r, g, b, al.point(lambda v: int(v * a))))


def paste_c(layer, sp, cx, cy, a=1.0, scale=1.0):
    if a <= 0.003: return
    if abs(scale - 1) > 1e-3:
        sp = sp.resize((max(1, int(sp.size[0] * scale)), max(1, int(sp.size[1] * scale))), Image.BICUBIC)
    sp = with_alpha(sp, a)
    layer.alpha_composite(sp, (int(cx - sp.size[0] / 2), int(cy - sp.size[1] / 2)))


def leaf_poly(cx, cy, ang, sc=1.0, L=120, Wd=56):
    pts = []
    for k in range(25):
        u = k / 24; pts.append((u * L, -Wd / 2 * math.sin(math.pi * u) ** 0.85))
    for k in range(24, -1, -1):
        u = k / 24; pts.append((u * L, Wd / 2 * math.sin(math.pi * u) ** 0.85 * 0.92))
    ca, sa = math.cos(ang), math.sin(ang)
    return [(cx + (x * ca - y * sa) * sc, cy + (x * sa + y * ca) * sc) for x, y in pts]


class Renderer:
    def __init__(self, ref, AW, AR_T, TW, TR_T, P, motif, seed):
        self.P = P; self.motif = motif; self.rng = np.random.default_rng(seed)
        _, AV = ar_words(ref, True)
        self.AR_T, self.TR_T = AR_T, TR_T
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        r = np.sqrt(((xx - W / 2) / W) ** 2 + ((yy - H * 0.45) / H) ** 2 * 0.9)
        base = np.clip(1 - r * 1.5, 0, 1)[..., None]
        NAVY, BLACK = np.array([16, 30, 64], np.float32), np.array([2, 4, 10], np.float32)
        self.BG = BLACK + (NAVY - BLACK) * base ** 1.3
        self.vign = np.clip(1.15 - r * 0.9, 0.25, 1)[..., None]
        self.LW, self.LH = W // 4, H // 4
        self.ly, self.lx = np.mgrid[0:self.LH, 0:self.LW].astype(np.float32)
        nd = 120; g = self.rng
        self.dust = dict(x=g.uniform(0, W, nd), y=g.uniform(0, H, nd), vy=g.uniform(-28, -6, nd), amp=g.uniform(5, 30, nd),
                         fr=g.uniform(.05, .3, nd), ph=g.uniform(0, 6.28, nd), s=g.uniform(1.2, 3.6, nd), tw=g.uniform(.5, 2, nd))
        head, self.src_txt = label(ref)
        self.HEAD = text_sprite(head, font('Cinzel.ttf', 38 if len(head) < 30 else 32, 600), GOLD, spacing=5)
        self.SRC = text_sprite(self.src_txt + '  ·  Diyanet Vakfı Meali', font('Montserrat.ttf', 30, 500), CREAM)
        # arabic layout
        for size in range(104, 56, -6):
            F = font('AmiriQuran.ttf', size)
            sps = [text_sprite(w, F, None, rtl=True, grad=[(255, 238, 190), (206, 152, 62)]) for w in AW]
            space = size * 0.33; lines, cur, cw = [], [], 0
            for i, s in enumerate(sps):
                w = s.size[0] - 40
                if cur and (cw + space + w > 960 or AV[i] != AV[cur[-1]]): lines.append((cur, cw)); cur, cw = [], 0
                cw += (space if cur else 0) + w; cur.append(i)
            lines.append((cur, cw))
            if len(lines) <= 4: break
        self.ar_sps = sps; self.ar_lh = size * 1.9; self.ar_size = size
        self.BW = 1060; self.BH = int(len(lines) * self.ar_lh + size * 1.2)
        self.ar_pos = [None] * len(sps)
        for li, (idx, lw) in enumerate(lines):
            x = self.BW / 2 + lw / 2
            for i in idx:
                w = sps[i].size[0] - 40
                self.ar_pos[i] = (x - w / 2, size * 0.6 + li * self.ar_lh + self.ar_lh / 2 - size * 0.25)
                x -= w + space
        self.ar_h = len(lines) * self.ar_lh
        # turkish pages
        GOLDW = {'allah', "allah'ı", "allah'a", "allah'ın", 'rab', 'rabbin', 'rabbiniz', 'ölüm', 'ölümü', 'hayat', 'hayatı',
                 'kolaylık', 'zorluk', 'zorluğun', 'kalpler', 'huzur', 'sınamak', 'gerçekten', 'elbette'}
        for tsz in (72, 66, 60):
            F = font('Cormorant.ttf', tsz, 700); sw = F.getlength(' ')
            sps = [text_sprite(w, F, GOLD_L if w.lower().strip('.,;:!?()') in GOLDW else CREAM) for w in TW]
            lines, cur, cw = [], [], 0
            for i, s in enumerate(sps):
                w = s.size[0] - 40
                if cur and cw + sw + w > 930: lines.append((cur, cw)); cur, cw = [], 0
                cw += (sw if cur else 0) + w; cur.append(i)
            lines.append((cur, cw))
            if len(lines) <= 8: break
        self.tr_sps = sps; lh = tsz * 1.28
        # pages of max 4 lines
        pages = [lines[i:i + 4] for i in range(0, len(lines), 4)]
        if len(pages) == 2 and len(pages[1]) == 1 and len(pages[0]) == 4:
            pages = [lines[:3], lines[3:]]
        self.tr_pages = []
        for pg in pages:
            pos = {}
            for li, (idx, lw) in enumerate(pg):
                x = W / 2 - lw / 2
                for i in idx:
                    w = sps[i].size[0] - 40; pos[i] = (x + w / 2, li * lh); x += w + sw
            self.tr_pages.append(dict(pos=pos, h=len(pg) * lh, first=min(pos), last=max(pos)))
        self.V = text_sprite('V', font('Cinzel.ttf', 230, 700), None, grad=[(255, 236, 180), (200, 146, 58)])
        self.Q = text_sprite('?', font('Cormorant.ttf', 150, 700), None, grad=[(255, 226, 150), (214, 160, 60)])
        self.HANDLE = text_sprite('@vurucugercekler', font('Montserrat.ttf', 44, 500), CREAM, spacing=2)
        g = self.rng
        self.stars = dict(r=g.uniform(20, 260, 700) ** 1.0, a=g.uniform(0, 6.28, 700), arm=g.integers(0, 3, 700),
                          s=g.uniform(0.8, 2.6, 700))
        self.const = [(g.uniform(160, 920), g.uniform(1230, 1600)) for _ in range(7)]

    def radial(self, cx, cy, rad):
        d = np.sqrt((self.lx - cx / 4) ** 2 + (self.ly - cy / 4) ** 2) / (rad / 4)
        return np.exp(-d * d)

    def up(self, low):
        im = Image.fromarray(np.clip(low, 0, 255).astype(np.uint8), 'RGB').resize((W, H), Image.BILINEAR)
        return np.asarray(im, np.float32)

    # ------------------------------------------------ motifs (bottom area)
    def draw_motif(self, layer, t, a):
        if a <= 0.003: return
        d = ImageDraw.Draw(layer); P = self.P; m = self.motif
        A = lambda x: int(255 * cl(x * a))
        if m == 'bloom':
            gy = 1640; g0 = 0.5
            gr = eo((t - g0) / max(2.0, P['T0'] - g0))
            for k in range(0, H - gy, 8):
                d.line([(0, gy + k), (W, gy + k)], fill=(14, 12, 12, A(0.55 + 0.4 * min(1, k / 160))), width=8)
            d.line([(0, gy), (W, gy)], fill=(230, 180, 100, A(0.5)), width=3)
            Hs = 330 * gr; sway = 8 * math.sin(t * 1.3)
            stem = [(540 + sway * (k / 20) ** 2 + 14 * math.sin(k / 20 * 2.4) * gr, gy - Hs * k / 20) for k in range(21)]
            for k in range(20):
                d.line([stem[k], stem[k + 1]], fill=(120, 196, 112, A(1)), width=int(9 - 5 * k / 20))
            for (hk, side, to, Ls) in [(8, -1, 1.5, 95), (8, 1, 1.8, 90), (14, -1, 3.0, 70), (14, 1, 3.3, 66)]:
                o = eo((t - to) / 1.2)
                if o <= 0 or gr <= 0: continue
                poly = leaf_poly(*stem[hk], math.radians(-90 + side * (15 + 50 * o)), o, L=Ls, Wd=Ls * .5)
                d.polygon(poly, fill=(102, 182, 96, A(1))); d.line(poly + [poly[0]], fill=(220, 240, 160, A(.8)), width=2)
            tip = stem[-1]; o = eio((t - P['T0'] + 0.5) / max(2, P['TR_END'] - P['T0']))
            if gr > 0:
                for layer_i, (rad, wd, off) in enumerate([(120, 58, 0), (88, 48, math.pi / 10)]):
                    for k in range(10):
                        ang = -math.pi / 2 + (off + 2 * math.pi * k / 10) * (0.12 + 0.88 * o)
                        poly = leaf_poly(tip[0], tip[1], ang, 1.0, L=rad * (0.3 + 0.7 * o) * gr, Wd=wd * (0.5 + 0.5 * o))
                        col = (246, 190, 130) if layer_i == 0 else (255, 214, 160)
                        d.polygon(poly, fill=col + (A(.6),)); d.line(poly + [poly[0]], fill=(255, 236, 190, A(.8)), width=2)
                rr = (10 + 14 * o) * gr
                d.ellipse([tip[0] - rr, tip[1] - rr, tip[0] + rr, tip[1] + rr], fill=(255, 240, 190, A(1)))
        elif m == 'stars':
            cx, cy = 540, 1440; S = self.stars; rot = t * 0.12
            for i in range(len(S['r'])):
                rr = S['r'][i]; ang = S['a'][i] * 0.25 + S['arm'][i] * 2.094 + rr / 60 + rot
                x = cx + rr * math.cos(ang) * 1.7; y = cy + rr * math.sin(ang) * 0.55
                s = S['s'][i]; tw = 0.5 + 0.5 * math.sin(t * 2 + i)
                d.ellipse([x - s, y - s, x + s, y + s], fill=(255, 226, 170, A(0.35 + 0.5 * tw)))
            d.ellipse([cx - 26, cy - 12, cx + 26, cy + 12], fill=(255, 240, 200, A(0.9)))
            pr = eio(t / max(3, P['TR_END']))
            pts = self.const; n = len(pts) - 1; k = pr * n
            for i in range(n):
                f = cl(k - i)
                if f <= 0: break
                p, q = pts[i], pts[i + 1]
                d.line([p, (p[0] + (q[0] - p[0]) * f, p[1] + (q[1] - p[1]) * f)], fill=(240, 205, 140, A(.55)), width=2)
            for i, p in enumerate(pts):
                if k >= i - 0.2:
                    d.ellipse([p[0] - 5, p[1] - 5, p[0] + 5, p[1] + 5], fill=(255, 240, 200, A(1)))
        elif m == 'waves':
            for j in range(7):
                yb = 1430 + j * 40; amp = 14 + j * 4; k = 0.006 + 0.0015 * j; sp = 0.6 + 0.15 * j
                pts = [(x, yb + amp * math.sin(k * x + t * sp + j) + 6 * math.sin(0.021 * x - t * 1.3)) for x in range(0, W + 20, 20)]
                d.line(pts, fill=(235, 195, 120, A(0.65 - j * 0.06)), width=3)
            mx = 540 + 60 * math.sin(t * 0.2)
            for j in range(10):
                yy = 1436 + j * 22; ww = 90 - j * 6 + 10 * math.sin(t * 3 + j)
                d.line([(mx - ww, yy), (mx + ww, yy)], fill=(255, 235, 180, A(0.35)), width=3)
            d.ellipse([mx - 40, 1320, mx + 40, 1400], fill=(255, 240, 200, A(0.95)))
        elif m == 'dawn':
            hy = 1620; rise = eio(t / max(3, P['OUTRO']))
            sy = hy + 120 - 260 * rise; R = 120
            for k in range(24):
                ang = math.pi + k * math.pi / 23 + t * 0.03
                L = 260 + 80 * math.sin(t * 1.5 + k)
                d.line([(540 + R * 1.05 * math.cos(ang), sy + R * 1.05 * math.sin(ang)),
                        (540 + (R + L) * math.cos(ang), sy + (R + L) * math.sin(ang))], fill=(255, 210, 130, A(0.22)), width=4)
            d.ellipse([540 - R, sy - R, 540 + R, sy + R], fill=(255, 214, 140, A(0.95)))
            d.rectangle([0, hy, W, H], fill=(8, 8, 12, A(1)))
            d.line([(0, hy), (W, hy)], fill=(255, 210, 130, A(0.7)), width=3)
            for k in range(6):
                y = hy + 20 + k * 22; ww = 200 - k * 30
                d.line([(540 - ww, y), (540 + ww, y)], fill=(255, 210, 130, A(0.25 - k * 0.03)), width=3)
        elif m == 'hourglass':
            hc = (540, 1430); hh, hw = 190, 110
            prof = lambda y: 11 + (hw - 11) * (abs(y) / hh) ** 0.75 * (1 - 0.25 * (abs(y) / hh) ** 6)
            ys = np.linspace(-hh, hh, 60)
            frac = cl(t / max(3, P['OUTRO']))
            lvl = -hh * 0.62 * (1 - frac) - 9; yT = np.linspace(lvl, -6, 20)
            d.polygon([(hc[0] - prof(y) + 4, hc[1] + y) for y in yT] + [(hc[0] + prof(y) - 4, hc[1] + y) for y in yT[::-1]],
                      fill=(225, 172, 86, A(.85)))
            ph = hh * .55 * (.15 + .85 * frac); wb = prof(hh * .96) - 6
            d.polygon([(hc[0] + (-1 + 2 * k / 30) * wb, hc[1] + hh * .96 - ph * (1 - (-1 + 2 * k / 30) ** 2) ** 1.4) for k in range(31)],
                      fill=(225, 172, 86, A(.85)))
            d.line([(hc[0], hc[1] - 4), (hc[0], hc[1] + hh * .96 - ph)], fill=(255, 215, 140, A(.9)), width=2)
            d.line([(hc[0] - prof(y), hc[1] + y) for y in ys], fill=(240, 205, 140, A(.8)), width=3)
            d.line([(hc[0] + prof(y), hc[1] + y) for y in ys], fill=(240, 205, 140, A(.8)), width=3)
            for sg in (-1, 1):
                yb = hc[1] + sg * (hh + 10)
                d.rounded_rectangle([hc[0] - hw - 30, yb - 8, hc[0] + hw + 30, yb + 8], 6, fill=(200, 150, 80, A(.9)))

    # ------------------------------------------------ frame
    def frame(self, t):
        P = self.P
        br = 0.85 * ss(0, 0.35, t)
        br += 0.3 * math.exp(-max(0, t - P['A0']) / 0.8) * (t >= P['A0'])
        br -= 0.3 * ss(P['OUTRO'] - .2, P['OUTRO'] + .4, t); br += .15 * ss(P['OUTRO'] + .8, P['OUTRO'] + 1.6, t)
        br *= 1 - ss(P['TOTAL'] - .8, P['TOTAL'], t)
        canvas = self.BG * br
        light = np.zeros((self.LH, self.LW, 3), np.float32)
        s3 = 1 - ss(P['OUTRO'] - .1, P['OUTRO'] + .5, t)
        light += self.radial(540, 740, 560)[..., None] * np.array([60, 48, 28]) * s3 * (0.6 + 0.6 * br)
        light += self.radial(540, 1450, 520)[..., None] * np.array([40, 30, 16]) * s3
        ow = ss(P['OUTRO'] + .3, P['OUTRO'] + 1.5, t) * (1 - ss(P['TOTAL'] - .8, P['TOTAL'], t))
        if ow > 0: light += self.radial(540, 900, 420)[..., None] * np.array([70, 55, 30]) * ow
        canvas = canvas + self.up(light)
        layer = Image.new('RGBA', (W, H), (0, 0, 0, 0)); boost = Image.new('RGBA', (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer); fe = 1 - ss(P['TOTAL'] - .8, P['TOTAL'], t)
        # star pattern
        mv = eio((t - (P['T0'] - 0.6)) / 1.2)
        acy0 = 760; acy1 = 330 + self.ar_h * 0.68 / 2 + 40
        acy = acy0 + (acy1 - acy0) * mv
        sa = 0.13 * win(t, -1, 0.8, P['OUTRO'] - .2, P['OUTRO'] + .4)
        if sa > 0:
            R = (430 - 110 * mv); rot = t * 0.04; col = (230, 190, 120, int(255 * sa))
            for sq in range(2):
                pts = [(540 + R * math.cos(rot + sq * math.pi / 4 + k * math.pi / 2 + math.pi / 4),
                        acy + R * math.sin(rot + sq * math.pi / 4 + k * math.pi / 2 + math.pi / 4)) for k in range(4)]
                d.line(pts + [pts[0]], fill=col, width=2)
            d.ellipse([540 - R * .72, acy - R * .72, 540 + R * .72, acy + R * .72], outline=col, width=2)
        # dust
        D = self.dust
        x = (D['x'] + D['amp'] * np.sin(D['fr'] * 6.28 * t + D['ph'])) % W; y = (D['y'] + D['vy'] * t) % H
        aa = fe * (0.35 + 0.65 * (0.5 + 0.5 * np.sin(D['tw'] * t * 3 + D['ph'])))
        for i in range(len(x)):
            s = D['s'][i]; d.ellipse([x[i] - s, y[i] - s, x[i] + s, y[i] + s], fill=(255, 214, 140, int(200 * aa[i])))
        # motif
        self.draw_motif(layer, t, 0.8 * (1 - ss(P['OUTRO'] - .2, P['OUTRO'] + .5, t)) * ss(0, 0.6, t))
        # header
        ha = win(t, -1, 0.0, P['OUTRO'] - .2, P['OUTRO'] + .3)
        if ha > 0:
            paste_c(layer, self.HEAD, W / 2, 318, ha); hw = self.HEAD.size[0] / 2 - 20
            for sg in (-1, 1):
                x0 = W / 2 + sg * (hw + 18); d.line([(x0, 318), (x0 + sg * 60, 318)], fill=GOLD + (int(200 * ha),), width=2)
        # arabic
        block = Image.new('RGBA', (self.BW, self.BH), (0, 0, 0, 0)); bb = Image.new('RGBA', (self.BW, self.BH), (0, 0, 0, 0))
        anyw = False
        for i, sp in enumerate(self.ar_sps):
            tw = self.AR_T[i]; a = eo((t - tw + 0.12) / 0.55)
            if a <= 0: continue
            anyw = True; cx, cy = self.ar_pos[i]
            paste_c(block, sp, cx, cy, a, 1.06 - 0.06 * a)
            sh = math.exp(-max(0, t - tw) / 0.7) * a
            if sh > .02: paste_c(bb, sp, cx, cy, sh)
        if anyw:
            sc = 1 - 0.32 * mv; al = (1 - 0.5 * mv) * (1 - ss(P['OUTRO'] - .2, P['OUTRO'] + .4, t))
            by = acy + self.ar_size * 0.25 * sc
            paste_c(layer, block, W / 2, by, al, sc); paste_c(boost, bb, W / 2, by, al, sc)
        # turkish
        top0 = acy1 + self.ar_h * 0.68 / 2 + 90
        for pi, pg in enumerate(self.tr_pages):
            start = self.TR_T[pg['first']] - 0.1
            nxt = self.tr_pages[pi + 1] if pi + 1 < len(self.tr_pages) else None
            end = (self.TR_T[nxt['first']] - 0.45) if nxt else P['OUTRO'] - 0.3
            pa = 1 - ss(end, end + 0.4, t)
            if t < start - 0.2 or pa <= 0: continue
            for i, (cx, cy) in pg['pos'].items():
                tw = self.TR_T[i]; a = eo((t - tw + 0.08) / 0.35)
                if a <= 0: continue
                paste_c(layer, self.tr_sps[i], cx, top0 + cy + 46 + 14 * (1 - a), a * pa)
        sa2 = win(t, P['T0'] + 0.6, P['T0'] + 1.4, P['OUTRO'] - .3, P['OUTRO'] + .3)
        if sa2 > 0:
            hmax = max(p['h'] for p in self.tr_pages)
            yb = top0 + hmax + 105; paste_c(layer, self.SRC, W / 2, yb, .7 * sa2)
            d.line([(W / 2 - 60, yb - 38), (W / 2 + 60, yb - 38)], fill=GOLD + (int(150 * sa2),), width=2)
        # outro
        O = P['OUTRO']
        if t > O + .2:
            cx, cy, R = 540, 900, 175; pr = eio((t - O - .4) / 1.2)
            if pr > 0:
                d.arc([cx - R, cy - R, cx + R, cy + R], -90, -90 + 360 * pr, fill=GOLD + (int(255 * fe),), width=6)
                d.arc([cx - R - 16, cy - R - 16, cx + R + 16, cy + R + 16], 90, 90 + 360 * pr, fill=GOLD + (int(110 * fe),), width=2)
            va = eo((t - O - .85) / .9) * fe
            if va > 0:
                paste_c(layer, self.V, cx - 12, cy + 8, va, 1.05 - .05 * va)
                paste_c(boost, self.V, cx - 12, cy + 8, va * math.exp(-max(0, t - O - .85)))
            qa = eo((t - O - 1.3) / .8) * fe
            if qa > 0: paste_c(layer, self.Q, cx + 78, cy - 52, qa); paste_c(boost, self.Q, cx + 78, cy - 52, qa * .6)
            h2 = eo((t - O - 1.7) / .8) * fe
            if h2 > 0: paste_c(layer, self.HANDLE, cx, cy + R + 95 + 10 * (1 - h2), h2)
        # composite
        arr = np.asarray(layer, np.float32); a = arr[..., 3:] / 255
        canvas = canvas * (1 - a) + arr[..., :3] * a
        garr = np.asarray(Image.alpha_composite(layer, boost), np.float32)
        prem = garr[..., :3] * (garr[..., 3:] / 255)
        small = Image.fromarray(np.clip(prem, 0, 255).astype(np.uint8), 'RGB').resize((W // 4, H // 4), Image.BILINEAR)
        g1 = self.up(np.asarray(small.filter(ImageFilter.GaussianBlur(4)), np.float32))
        g2 = self.up(np.asarray(small.resize((W // 8, H // 8), Image.BILINEAR).filter(ImageFilter.GaussianBlur(6))
                                .resize((W // 4, H // 4), Image.BILINEAR), np.float32))
        barr = np.asarray(boost, np.float32)
        canvas = canvas + barr[..., :3] * (barr[..., 3:] / 255) * .35 + g1 * .55 + g2 * .5
        canvas = canvas * self.vign
        x = canvas / 255; x = x / (1 + .25 * x) * 1.2
        return np.clip(x * 255, 0, 255).astype(np.uint8)

    def render_frames(self, f0, f1, out):
        tmp = out[:-4] + '.part.mp4'
        p = subprocess.Popen(['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
                              '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-crf', '18', '-preset', 'veryfast',
                              '-pix_fmt', 'yuv420p', tmp], stdin=subprocess.PIPE)
        for fi in range(f0, f1): p.stdin.write(self.frame(fi / FPS).tobytes())
        p.stdin.close()
        if p.wait() == 0: os.replace(tmp, out)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'text':
        ar, tr = tts_texts(sys.argv[2]); print('AR:', ar); print('TR:', tr); print('HEADER:', label(sys.argv[2])[0])
    elif cmd == 'build':
        args = sys.argv[2:]
        opt = {k: args[args.index(k) + 1] for k in ('--motif', '--maqam') if k in args}
        build(args[0], args[1], args[2], args[3], motif=opt.get('--motif', 'bloom'), maqam=opt.get('--maqam', 'saba'),
              stills='only' if '--stills-only' in args else ('--stills' in args))
