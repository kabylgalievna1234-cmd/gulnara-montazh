#!/usr/bin/env python3
"""Ақжайық мульт-оқиғасы: кейіпкерлер дыбысқа сай ауыз қимылдатып сөйлейді.
  python3 Сценарий/aqjaiyq-mult/soile.py audio|sketch|render|test"""
import sys, os, subprocess, wave, math
import numpy as np, cv2
sys.path.insert(0, '.claude/skills/suret-video/scripts')
import suret as S; K = S.K
from PIL import Image
B = 'Бастапқы/aqjaiyq-mult/'; D = '.suret/aqjaiyq-mult/'; FPS = 30; W, H = 1080, 1920; SR = 44100
# ---------------------------------------------------------------- дауыс кесінділері: (файл, басы, соңы, видеодағы уақыты)
CUTS = [('bibi', 0, 7.40, 0.0), ('koke', 7.0, 11.76, 7.45), ('koke', 11.76, 12.45, 12.21),
        ('koke', 12.50, 15.08, 15.15), ('koke', 15.08, 17.22, 17.75), ('bibi', 19.2, 21.56, 19.95), ('bibi', 21.56, 25.80, 22.40)]
BODY = 26.7
# айтылған сөздер (дұрыс емлемен), видео уақытында — ауыз пішіні үшін
WORDS = {'bibi': [(0, .88, 'кілеміңіздің'), (.88, 1.14, 'шын'), (1.14, 2.3, 'түсі есіңізде ме'), (2.62, 3.0, 'күнде'), (3.0, 3.7, 'шаңсорғышпен'),
   (3.7, 4.5, 'тазалайсыз'), (4.76, 5.04, 'бірақ'), (5.04, 5.84, 'терең сіңген'), (5.84, 6.5, 'кір'), (6.54, 6.68, 'сол'), (6.68, 6.94, 'күйі'), (6.94, 7.3, 'қалады'),
   (21.62, 22.3, 'қазір'), (22.3, 22.75, 'уатсапқа'), (22.75, 23.45, 'жазыңыз'), (23.6, 24.1, 'кілеміңіздің'), (24.1, 24.82, 'бағасын'), (24.82, 25.16, 'бірден'), (25.16, 25.6, 'айтамыз')],
 'koke': [(7.06, 7.4, 'біз'), (7.4, 8.02, 'ақжайық'), (8.02, 8.26, 'кілем'), (8.26, 8.48, 'жуу'), (8.48, 9.1, 'орталығымыз'), (9.46, 10.06, 'кілеміңізді'),
   (10.06, 10.58, 'үйіңізден'), (10.58, 11.0, 'өзіміз'), (11.0, 11.2, 'алып'), (11.2, 11.58, 'кетеміз'), (12.58, 12.84, 'бір екі'), (12.84, 13.34, 'күнде'),
   (13.34, 13.64, 'таптаза'), (13.64, 14.1, 'қылып'), (14.1, 14.35, 'қайта'), (14.35, 14.85, 'әкелеміз'), (15.26, 15.56, 'алып'), (15.56, 16.0, 'кету де'), (16.18, 16.7, 'жеткізу де'), (16.7, 17.1, 'тегін')]}
SHAPE = dict.fromkeys('аә', 1.0) | dict.fromkeys('оөеэ', .8) | dict.fromkeys('ыіий', .55) | dict.fromkeys('ұүу', .45) | dict.fromkeys('мпб', .0)

def load(n):
    r = subprocess.run(['ffmpeg', '-v', 'error', '-i', B + n + '.mp3', '-af', 'loudnorm=I=-16:TP=-2:LRA=9', '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-'], capture_output=True, check=True)
    return np.frombuffer(r.stdout, np.float32)
_A = {}
def aud(n):
    if n not in _A: _A[n] = load(n)
    return _A[n]
def voice():
    out = np.zeros(int((BODY + 4) * SR), np.float32)
    for n, a, b, t in CUTS:
        x = aud(n)[int(a * SR):int(b * SR)].copy(); f = int(.02 * SR); x[:f] *= np.linspace(0, 1, f); x[-f:] *= np.linspace(1, 0, f)
        i = int(t * SR); out[i:i + len(x)] += x
    return out
def openness():
    """әр кадрға ауыз ашылуы 0..1: дыбыс күші × әріп пішіні"""
    nf = int(BODY * FPS) + 2; o = np.zeros(nf); hop = SR // FPS
    v = voice(); sp = np.array([np.sqrt(np.mean(v[max(0, i * hop - hop // 3):(i + 1) * hop + hop // 3] ** 2)) for i in range(nf)])
    e = np.clip((sp / (np.percentile(sp[sp > .01], 85))), 0, 1.15) ** .7; e[sp < .012] = 0
    sh = np.full(nf, .6)
    for n, a, b, t in CUTS:
        for s, en, w in WORDS[n]:
            if s < a - .1 or s > b: continue
            for i in range(nf):
                x = i / FPS + .5 / FPS - t + a
                if s <= x < en: sh[i] = SHAPE.get(w[min(len(w) - 1, int((x - s) / (en - s) * len(w)))], .35)
    o = e * (.25 + .75 * sh); o[sh == 0] = 0
    r = o.copy()
    for i in range(1, nf): r[i] = o[i] * .75 + r[i - 1] * .25 if o[i] > r[i - 1] else o[i] * .6 + r[i - 1] * .4
    return np.clip(r ** .8 * 1.2, 0, 1)
# ---------------------------------------------------------------- ауыз картасы (бастапқы сурет пиксельдері)
RIG = {
 1: dict(U=[(431,663),(440,645),(450,635),(470,628),(486,626),(500,629),(510,636),(514,642)], L=[(431,664),(440,664),(450,659),(470,651),(490,647),(505,647),(514,643)], c=(.22,1.25), ex=16, D=95, mode='stretch'),
 3: dict(U=[(429,288),(435,294),(445,299),(455,303),(465,307),(473,309),(484,307)], L=[(429,289),(435,297),(445,305),(455,311),(465,314),(470,314.3),(476,311.5),(484,307.5)], c=(.12,1), ex=11, D=40, mode='teeth'),
 5: dict(U=[(380,260),(385,267),(390,271),(400,278),(410,283),(420,287),(430,288),(439,284)], L=[(380,261),(385,271),(390,279),(400,289),(410,294.5),(416,295.5),(422,293),(430,289),(439,284.5)], c=(.12,1.1), ex=7, D=42, mode='mix'),
 6: dict(U=[(309,357),(315,364),(325,370),(335,375),(345,379.5),(355,382),(362,382),(370,379)], L=[(309,358),(315,367.5),(325,378.5),(335,384),(345,386.8),(352,387),(358,385),(370,380)], c=(.12,1), ex=11, D=42, mode='teeth'),
 7: dict(U=[(592,650),(598,648),(605,654),(615,659),(635,664),(655,667),(675,667),(690,665),(700,669)], L=[(592,652),(597,680),(602,700),(615,717),(630,724.5),(645,726),(660,722),(675,713),(690,693),(700,671)], c=(.22,1.06), ex=0, D=170, mode='mix'),
 4: dict(U=[(447,709),(455,706),(470,706),(500,702),(530,695),(560,683),(580,672),(593,667)], L=[(447,710),(460,728),(480,750),(500,765),(520,773),(535,775),(555,771),(575,755),(588,720),(593,680)], c=(.35,1.06), ex=0, D=170, mode='mix'),
}
HEAD = {1: (430,600,330), 3: (440,230,150), 5: (410,210,170), 6: (335,340,150), 7: (670,640,260), 4: (470,650,300)}
Z = 2; _I = {}
def base(k):
    if k not in _I:
        im = cv2.imread(B + f'{k}.png'); _I[k] = cv2.resize(im, None, fx=Z, fy=Z, interpolation=cv2.INTER_LANCZOS4)
    return _I[k]
def mouth(img, k, o):
    r = RIG[k]; U, L = np.array(r['U'], float), np.array(r['L'], float); D = r['D']
    x0, x1 = int(U[0][0]) - 2, int(U[-1][0]) + 3; y0 = int(U[:, 1].min()) - 6; y1 = int(L[:, 1].max() + D + r['ex'] * 1.3 + 30)
    xs = np.arange(x0 * Z, x1 * Z) / Z; ys = np.arange(y0 * Z, y1 * Z) / Z
    kern = np.hanning(9); kern /= kern.sum(); sm = lambda a: np.convolve(np.pad(a, 4, 'edge'), kern, 'valid')
    u = sm(np.interp(xs, U[:, 0], U[:, 1])); l = np.maximum(sm(np.interp(xs, L[:, 0], L[:, 1])), u + .2)
    p = np.clip((xs - U[0][0]) / (U[-1][0] - U[0][0]), 0, 1); prof = np.sin(np.pi * p) ** .8
    c = r['c'][0] + (r['c'][1] - r['c'][0]) * o; n = u + (l - u) * c + prof * r['ex'] * max(0, o - .3) / .7
    X, Y = np.meshgrid(xs, ys); u, l, n = u[None], l[None], n[None]
    d = np.maximum(Y - n, 0) / D; fall = np.where(d < 1, 1 - d * d * (3 - 2 * d), 0)
    skin = Y + (l - n) * fall
    q = np.clip((Y - u) / np.maximum(n - u, .3), 0, 1)
    if r['mode'] == 'stretch': ins = u + q * (l - u) * .93
    elif r['mode'] == 'mix': ins = Y * (1 - q * q) + (u + q * (l - u)) * q * q
    else: ins = np.minimum(Y, l - .6)
    g = lambda yy: cv2.remap(img, (X * Z).astype(np.float32), (yy * Z).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    A, I = g(skin), g(ins)
    if r['mode'] == 'teeth':
        dark = np.zeros_like(I) + (22, 12, 52); tong = np.clip((Y - (n - np.maximum(n - l, 0) * .5)) / 2.5, 0, 1)[..., None] * (prof[None, :, None] > .55)
        dark = dark * (1 - tong) + np.array((70, 62, 175.)) * tong
        m = np.clip((Y - (l - 1.2)) / 1.4, 0, 1)[..., None]; I = I * (1 - m) + dark * m
    a = np.clip((n - Y) * 1.1 + .5, 0, 1)[..., None]; up = np.clip((Y - u) * 1.5 + .5, 0, 1)[..., None]
    old = img[y0 * Z:y1 * Z, x0 * Z:x1 * Z].astype(np.float32)
    res = A * (1 - a) + I * a; res = old * (1 - up) + res * up
    e = np.clip(np.minimum(xs - xs[0], xs[-1] - xs) / 1.5, 0, 1)[None, :, None]
    img[y0 * Z:y1 * Z, x0 * Z:x1 * Z] = np.clip(old * (1 - e) + res * e, 0, 255).astype(np.uint8)
def bob(img, k, dx, dy):
    """бастың жеңіл қимылы"""
    cx, cy, R = [v * Z for v in HEAD[k]]; h, w = img.shape[:2]; x0, x1, y0, y1 = max(0, cx - R), min(w, cx + R), max(0, cy - R), min(h, cy + R)
    X, Y = np.meshgrid(np.arange(x0, x1, dtype=np.float32), np.arange(y0, y1, dtype=np.float32))
    m = np.clip(1 - ((X - cx) ** 2 + (Y - cy) ** 2) / R ** 2, 0, 1) ** 2
    img[y0:y1, x0:x1] = cv2.remap(img, (X - dx * Z * m).astype(np.float32), (Y - dy * Z * m).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
def char(k, o, t, talk=True):
    img = base(k).copy(); mouth(img, k, o); a = 1 if HEAD[k][2] < 200 else 2.4
    bob(img, k, a * 1.3 * math.sin(t * 2.3), a * (1.0 * math.sin(t * 3.1 + 1) - 1.6 * o)); return img
def cam(img, cx, cy, w):
    h = w * H / W; ih, iw = img.shape[0] / Z, img.shape[1] / Z
    x = min(max(cx - w / 2, 0), iw - w); y = min(max(cy - h / 2, 0), ih - h); s = W / (w * Z)
    return cv2.warpAffine(img, np.float32([[s, 0, -x * Z * s], [0, s, -y * Z * s]]), (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
# ---------------------------------------------------------------- көріністер
# (басы, соңы, түрі, сурет, камера басы (cx,cy,ені), камера соңы, сөйлей ме)
SC = [(0, 2.55, 'char', 1, (470, 760, 941), (440, 640, 800)), (2.55, 7.40, 'char', 1, (440, 610, 640), (435, 590, 540)),
      (7.40, 12.15, 'char', 3, (400, 480, 860), (420, 330, 600)), (12.15, 13.35, 'laugh', 4, (470, 760, 941), (470, 720, 830)),
      (13.35, 15.10, 'video', 0, 0, 0), (15.10, 17.70, 'char', 5, (470, 700, 941), (440, 560, 800)),
      (17.70, 19.90, 'char', 6, (470, 700, 941), (450, 560, 780)), (19.90, 22.35, 'price', 0, 0, 0),
      (22.35, BODY, 'char', 7, (470, 760, 941), (560, 640, 760))]
XF = .22
PLAN = {"theme": {"bg": "#FFFFFF", "ink": "#12355F", "accent": "#C4301E"}, "crossfade": XF,
 "scenes": [{"img": f"{x[3] or 5}.png", "s": x[0], "e": x[1]} for x in SC],
 "subs": [[0, 2.4, "Кілеміңіздің *шын түсі* есіңізде ме?"], [2.6, 4.65, "Күнде шаңсорғышпен тазалайсыз,"], [4.75, 7.3, "бірақ *терең сіңген кір* сол күйі қалады"],
  [7.5, 9.75, "Біз *«Ақжайық»* кілем жуу орталығымыз"], [9.9, 12.0, "Кілеміңізді үйіңізден *өзіміз алып кетеміз*"], [12.2, 13.3, "*жуамыз*"],
  [15.2, 17.55, "*бір-екі күнде* тап-таза қылып қайта әкелеміз"], [17.9, 19.8, "Алып кету де, жеткізу де *тегін*"],
  [20.05, 22.25, "1 шаршы метрі *700 теңгеден* басталады"], [22.45, 24.3, "Қазір *WhatsApp-қа* жазыңыз,"], [24.4, 26.55, "кілеміңіздің *бағасын* бірден айтамыз"]],
 "end": {"title": ["1 м² 700 ₸-ден"], "lines": ["Алып кету және жеткізу тегін", "WhatsApp: 8 702 596 94 64", " "], "button": "WhatsApp-қа жазыңыз", "dur": 3.8, "bg": "theme", "logo": B + "logo.jpg"},
 "cover": {"img": "1.png"}}
class P(S.Plan):
    def __init__(self):
        import json
        json.dump({"name": "aqjaiyq-mult", "folder": B, "images": [], "logo": None, "dur": BODY}, open(D + 'data.json', 'w')); json.dump(PLAN, open(D + 'plan.json', 'w'), ensure_ascii=False)
        super().__init__(D + 'plan.json'); self.o = openness(); self.vid = None; self.pp = None
        def btn(text, price):
            im, pad = self.g.card_base(800, 150, r=40, fill=self.th.acc, outline=self.th.acc)
            self.g.Draw.Draw(im).text((pad + 400, pad + 75), text, font=K.F(52, 'Black'), fill='white', anchor='mm'); return im
        self.g.button = btn
    def video(self, t):
        if self.vid is None:
            r = subprocess.run(['ffmpeg', '-v', 'error', '-ss', '3.0', '-t', '2.4', '-i', B + 'tseh.mp4', '-r', '30', '-vf', f'scale={W}:{H}', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], capture_output=True).stdout
            self.vid = np.frombuffer(r, np.uint8).reshape(-1, H, W, 3)
        return self.vid[min(len(self.vid) - 1, max(0, int(t * FPS)))]
    def price(self, t):
        if self.pp is None:
            im = cv2.imread(B + 'skrin-kilem.jpg'); k = im.shape[1] / 932; f = lambda v: int(v * k); out = []
            for x0, x1 in ((8, 428), (438, 926)): 
                w = 418; x = x0 if x0 < 100 else 470; y = 800
                c = im[f(y):f(y + w * 960 / 1080), f(x):f(x + w)]; out.append(cv2.resize(c, (W + 80, 960 + 71), interpolation=cv2.INTER_LANCZOS4))
            self.pp = out
        q = min(1, max(0, t / 2.5)); a, b = self.pp; dx = int(80 * q); dy = int(71 * q)
        img = np.vstack([a[dy:dy + 960, dx:dx + W], b[dy:dy + 960, 80 - dx:80 - dx + W]]); img = img.copy(); img[954:966] = 255; return img
    def one(self, i, t):
        s, e, ty, k, c0, c1 = SC[i]
        if ty == 'video': return self.video(t - s)
        if ty == 'price': return self.price(t - s)
        o = self.o[min(len(self.o) - 1, int(t * FPS))] if ty == 'char' else .55 + .45 * abs(math.sin((t - s) * 9))
        p = min(1, max(0, (t - s) / (e - s))); p = p * p * (3 - 2 * p); return cam(char(k, o, t), *[a + (b - a) * p for a, b in zip(c0, c1)])
    def frame_bg(self, t):
        i = max(j for j, x in enumerate(SC) if x[0] <= t + 1e-6); im = self.one(i, t)
        if i and t - SC[i][0] < XF and i != 1: a = (t - SC[i][0]) / XF; im = cv2.addWeighted(self.one(i - 1, t), 1 - a, im, a, 0)
        return Image.fromarray(im[..., ::-1])
    def draw_sub(self, img, t):
        r = self.sub_at(t)
        if not r: return
        s, e, tx = r; f = K.F(56, "Bold"); lines = K.Plan.wrap(K.Plan.parse(tx), f, 800)
        al = min(1, max(0, (t - s + .05) / .12)); lh = 76; ov = Image.new('RGBA', img.size, (0, 0, 0, 0)); d = self.g.Draw.Draw(ov)
        ws = [sum(f.getlength(w + " ") for w, _ in ln) - f.getlength(" ") for ln in lines]; bw = max(ws) + 72; bh = lh * len(lines) + 40; y0 = 1340
        d.rounded_rectangle([(W - bw) / 2, y0, (W + bw) / 2, y0 + bh], 28, fill=(255, 255, 255, 240)); y = y0 + 20 + lh / 2
        for ln, lw in zip(lines, ws):
            x = (W - lw) / 2
            for w, a in ln: d.text((x, y), w, font=f, fill=(196, 48, 30, 255) if a else (18, 53, 95, 255), anchor="lm"); x += f.getlength(w + " ")
            y += lh
        if al < 1: ov.putalpha(ov.getchannel('A').point(lambda v: int(v * al)))
        img.alpha_composite(ov)
    def draw_titles(self, img, t):
        for s, e, tx, y in ((20.0, 22.35, 'ДЕЙІН', 250), (20.0, 22.35, 'КЕЙІН', 1080)):
            if s <= t < e: im = self.g.sprite(('p', tx), lambda: self.g.pill(tx, color='accent' if tx == 'КЕЙІН' else 'ink', size=50)); self.g.paste(img, im, 540, y, t, s, e + 1)
        if 18.9 <= t < 19.9: im = self.g.sprite('teg', lambda: self.g.pill('ТЕГІН', size=96)); self.g.paste(img, im, 780, 250, t, 18.9, 21)
def cover(p):
    img = Image.fromarray(cam(char(1, .3, 1), 470, 700, 941)[..., ::-1]).convert('RGBA'); d = p.g.Draw.Draw(img); y = 1130
    for tx, sz, fill, fg in (('Кілеміңіздің', 92, (255, 255, 255), (18, 53, 95)), ('ШЫН ТҮСІ', 128, (196, 48, 30), (255, 255, 255)), ('қандай?', 92, (255, 255, 255), (18, 53, 95))):
        f = K.F(sz, 'Black'); w = f.getlength(tx) + 80; h = int(sz * 1.42); d.rounded_rectangle([540 - w / 2, y, 540 + w / 2, y + h], 28, fill=fill); d.text((540, y + h / 2), tx, font=f, fill=fg, anchor='mm'); y += h - 4
    return img.convert('RGB')
def sketch():
    p = P(); ts = [1.2, 5.6, 9, 11.3, 12.7, 14.2, 16.4, 19.4, 21.3, 25.0, BODY + 2.2, BODY + 3.6]; tiles = []
    for t in ts:
        im = p.compose(t).resize((405, 720), Image.LANCZOS); d = p.g.Draw.Draw(im); d.rectangle([0, 0, 96, 36], fill=(0, 0, 0)); d.text((8, 5), f'{t:.1f}с', font=K.F(24, 'Bold'), fill='white'); tiles.append(im)
    tiles[-1] = cover(p).resize((405, 720), Image.LANCZOS)
    sh = Image.new('RGB', (6 * 415 + 10, 2 * 730 + 10), (240, 240, 240))
    for i, im in enumerate(tiles): sh.paste(im, (10 + i % 6 * 415, 10 + i // 6 * 730))
    sh.save('Раскадровка/aqjaiyq-mult_раскадровка.jpg', quality=88)
def mix(p):
    K.write_wav(D + 'voice.wav', voice()) if False else None
    v = voice(); w = wave.open(D + 'voice.wav', 'wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((np.clip(v, -1, 1) * 32767).astype(np.int16).tobytes()); w.close()
    fx = K.Sfx(p.total)
    for x in SC[2:]: fx.whoosh(x[0])
    for t in (18.9, 20.0, BODY + .2, BODY + .6): fx.pop(t, 900)
    for i in range(16): fx.pop(12.3 + i * .17, 500 + (i * 317) % 900)
    K.mix_audio(D + 'voice.wav', K.synth_music(p.total), fx.a, p.total, D + 'mix.wav', .16)
def part(a, b, out):
    p = P(); en = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', '30', '-i', '-', '-c:v', 'libx264', '-crf', '18', '-preset', 'medium', '-pix_fmt', 'yuv420p', '-threads', '1', out], stdin=subprocess.PIPE)
    for i in range(a, b): en.stdin.write(np.asarray(p.compose(i / FPS)).tobytes())
    en.stdin.close(); en.wait()
def render(out, t0=0, t1=None):
    """4 бөлікке бөліп қатар рендерлейді"""
    p = P(); mix(p); a, b = int(t0 * FPS), int((t1 or p.total) * FPS); n = 4; c = [a + (b - a) * i // n for i in range(n + 1)]
    ps = [subprocess.Popen([sys.executable, __file__, 'part', str(c[i]), str(c[i + 1]), D + f'p{i}.mp4']) for i in range(n)]
    assert all(x.wait() == 0 for x in ps); open(D + 'l.txt', 'w').write(''.join(f"file 'p{i}.mp4'\n" for i in range(n)))
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-i', D + 'l.txt', '-ss', str(a / FPS), '-t', str((b - a) / FPS), '-i', D + 'mix.wav', '-map', '0:v', '-map', '1:a', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', out], check=True); print('дайын:', out)
if __name__ == '__main__':
    c = sys.argv[1]; cv2.setNumThreads(1)
    if c == 'sketch': sketch()
    elif c == 'cover': cover(P()).save('Дайын/aqjaiyq-mult_обложка.jpg', quality=93)
    elif c == 'part': part(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    elif c == 'render': render(sys.argv[2], *[float(x) for x in sys.argv[3:]])
