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
 2: dict(U=[(614.2,922),(616,916),(620,910),(625,905.5),(630.4,902.5),(638.4,901.7),(646.4,903),(654.4,908),(660,914),(664,922),(666.2,932)], L=[(614.2,923),(617,926.3),(624,927.8),(633.6,929),(641.6,932.7),(652,936.7),(660,940),(664,941),(666.2,934)], c=(.2,1.15), ex=9, D=90, mode='mix'),
 1: dict(U=[(431,663),(440,645),(450,635),(470,628),(486,626),(500,629),(510,636),(514,642)], L=[(431,664),(440,664),(450,659),(470,651),(490,647),(505,647),(514,643)], c=(.22,1.25), ex=16, D=95, mode='stretch'),
 3: dict(U=[(429,288),(435,294),(445,299),(455,303),(465,307),(473,309),(484,307)], L=[(429,289),(435,297),(445,305),(455,311),(465,314),(470,314.3),(476,311.5),(484,307.5)], c=(.12,1), ex=11, D=40, mode='teeth'),
 5: dict(U=[(380,260),(385,267),(390,271),(400,278),(410,283),(420,287),(430,288),(439,284)], L=[(380,261),(385,271),(390,279),(400,289),(410,294.5),(416,295.5),(422,293),(430,289),(439,284.5)], c=(.12,1.1), ex=7, D=42, mode='mix'),
 6: dict(U=[(309,357),(315,364),(325,370),(335,375),(345,379.5),(355,382),(362,382),(370,379)], L=[(309,358),(315,367.5),(325,378.5),(335,384),(345,386.8),(352,387),(358,385),(370,380)], c=(.12,1), ex=11, D=42, mode='teeth'),
 7: dict(U=[(592,650),(598,648),(605,654),(615,659),(635,664),(655,667),(675,667),(690,665),(700,669)], L=[(592,652),(597,680),(602,700),(615,717),(630,724.5),(645,726),(660,722),(675,713),(690,693),(700,671)], c=(.22,1.06), ex=0, D=170, mode='mix'),
 4: dict(U=[(447,709),(455,706),(470,706),(500,702),(530,695),(560,683),(580,672),(593,667)], L=[(447,710),(460,728),(480,750),(500,765),(520,773),(535,775),(555,771),(575,755),(588,720),(593,680)], c=(.35,1.06), ex=0, D=170, mode='mix'),
}
HEAD = {2: (680,880,210), 1: (430,600,330), 3: (440,230,150), 5: (410,210,170), 6: (335,340,150), 7: (670,640,260), 4: (470,650,300)}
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
# ---------------------------------------------------------------- көз жыпылықтау: (жоғарғы қабақ, төменгі қабақ)
EYE = {
 '2k': [([(566,834),(570,815),(582.5,798.5),(599,786),(618,782),(637.5,787.5),(650,798.5),(657,815)], [(566,838),(573,853.5),(585,862),(607,866),(626.5,864),(640,855),(651,840),(657,819)]),
     ([(706,870),(710,853.5),(723,837),(742,827),(761,826),(783,834),(800,851),(811,875.5),(813,889)], [(706,881),(712,897.5),(725.5,911),(745,921),(772,926),(794,923.6),(808,911),(813,895)])],
 '2w': [([(447.7,261),(460,264),(473.5,270.7),(482.5,275),(489,281)], [(447.7,264.7),(452.5,276.7),(460,286.5),(470.5,293),(479.5,297.4),(485.5,293),(489,284)]),
     ([(518.5,315.7),(523,311),(532,308),(542.5,309),(550.7,315.7)], [(518.5,317),(523,324),(533.5,330),(542.5,327.7),(550.7,319.5)])],
 1: [([(233,612),(236,600),(255,545),(278,519),(307,507),(345,507),(365,528),(383,560),(388,592)], [(233,616),(246,638),(266,644),(307,632),(348,621),(377,609),(388,596)]),
     ([(490,492),(491,484),(499,469),(523,462),(552,462),(581,469),(604,484),(627,507),(640,536)], [(490,498),(499,536),(514,563),(528,574),(558,570),(592,563),(627,554),(640,540)])],
 '3a': [([(431,227.8),(437,226),(446,225.5),(455,226),(461,228),(463.7,234)], [(431,228.5),(439,236),(446,240.5),(453,243),(460.5,245),(463.7,244)]),
     ([(490,251.5),(494.7,247.8),(501,245),(507,245),(511.5,247.8),(514.5,253)], [(490,253),(495.4,256),(502.7,258),(508.5,256.5),(514.5,253.6)])],
 '3k': [([(163,309),(166.5,295),(173,283),(182,276),(192,275),(202.5,279.5),(210.4,289.6),(214,301)], [(163,314),(169,321),(182,322),(196,320),(207,313),(214,303)]),
     ([(246,266),(249.7,257),(256.5,248),(266.6,244.6),(276.7,247),(284.6,253.6),(290,263)], [(246,271.6),(252,283),(260,289),(270,289),(279,285),(287,276),(290,267)])],
 4: [([(302.7,687),(305.6,658),(323,629),(352,606),(381,597),(410,599),(434,618),(448,644),(453,667)], [(302.7,692),(317,717),(352,708),(393,690.5),(428,679),(453,673)]),
     ([(546,594),(550,571),(562,554),(591,548),(626,559.6),(655,583),(675,606),(683,625)], [(546,606),(556,629),(568.7,645),(597,636),(637,629),(683,628)])],
 '5a': [([(390.5,199.8),(397,201.3),(406.7,203.7),(416,206),(424,208.5),(428,212.5)], [(390.5,200.6),(394,207),(400,213),(408,221),(416,222.8),(424,221),(428,215)]),
     ([(456,233),(460.6,228.3),(467,226.3),(475,226.7),(483,230.7)], [(456,234.7),(462,239.4),(470,241),(476.5,238),(483,232.6)])],
 '5w': [([(640.7,414),(645.4,410.5),(654,410),(663.4,412),(670.8,419.4),(675,425.7)], [(640.7,417),(647.5,426.8),(656,433),(664.4,434),(672,431),(675,427)]),
     ([(713,419.4),(716,412),(726,407),(738.5,406),(749,407.7),(756.5,409.8)], [(713,421.5),(719.5,430),(730,432.5),(740.6,430),(749,423.6),(756.5,412)])],
 '5k': [([(362,975),(363.4,950),(373,923.6),(396,903),(422.7,894.4),(449.7,896.7),(472,919),(485.7,950)], [(362,986),(373,1002),(387,1004.6),(418,993),(450,982),(476.7,973),(485.7,956)]),
     ([(549.5,900),(553,885.4),(566.6,872),(589,867.4),(616,874),(638.6,894.4),(650,914.6),(654,932)], [(549.5,908),(555,932.6),(569,946),(580,950.6),(607,944),(654,938)])],
 '6a': [([(309,304.7),(313.7,302.6),(323,301),(332.8,302.6),(339,307.4),(342.6,316)], [(309,305.6),(315.3,313),(325,317.7),(334.4,319.3),(340.7,320),(342.6,319.3)]),
     ([(371,328.8),(374,324.8),(380.4,322.8),(388,324),(394.7,329.6),(397.5,337)], [(371,330.4),(377,335),(385,338.3),(393,340),(397.5,339)])],
 '6k': [([(555,577),(558,562.5),(567,544),(582.6,533.6),(598,530.5),(611.5,536.6),(622,549),(627.6,564)], [(555,580.7),(563,593),(573.5,594.4),(591.7,588),(610,580.7),(623.7,574.7),(627.6,567)]),
     ([(671.4,524),(674,509),(683,497),(698,492.5),(716.5,495),(733,503),(744,514),(749,526)], [(671.4,529),(675.4,544),(684.5,554),(701,550),(722.5,543.6),(741,536.6),(749,529)])],
 7: [([(538,592),(539,578),(543.6,562.6),(552.6,550),(566,543.5),(584,541),(600,543.5),(615.6,549),(624.6,560),(628.6,576)], [(538,596),(548,612),(565,617),(585,614),(605,608),(620,600),(628.6,585)])],
}
PATCH = {1: (438,560), '2k': (683,815), '3k': (230,285), 4: (498,625), '5k': (518,930), '6k': (650,540), 7: (665,590)}   # екі көз арасындағы таза мата
TINT = (.86, .94, 1.0); LIFT = 0
def lid(img, T, Bm, b, rug=None):
    if b <= .02: return
    T, Bm = np.array(T, float), np.array(Bm, float)
    if rug: T[:, 1] -= LIFT
    hh = (Bm[:, 1].max() - T[:, 1].min()); D = hh * 1.7
    x0, x1 = int(T[0][0]) - 1, int(T[-1][0]) + 2; y0, y1 = int(T[:, 1].min() - D - 2), int(Bm[:, 1].max() + 4)
    xs = np.arange(x0 * Z, x1 * Z) / Z; ys = np.arange(y0 * Z, y1 * Z) / Z; X, Y = np.meshgrid(xs, ys)
    kern = np.hanning(9); kern /= kern.sum(); sm = lambda a: np.convolve(np.pad(a, 4, 'edge'), kern, 'valid')
    t = sm(np.interp(xs, T[:, 0], T[:, 1])); m = np.maximum(sm(np.interp(xs, Bm[:, 0], Bm[:, 1])), t); sh = (m - t) * b * .95
    d = np.clip((t + sh - Y) / D, 0, 1); src = Y - sh * (1 - d * d * (3 - 2 * d))
    if rug: src = rug[1] + (Y - Bm[:, 1].mean()) * .3; X = rug[0] + (X - xs.mean()) * .3
    A = cv2.remap(img, (X * Z).astype(np.float32), (src * Z).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    old = img[y0 * Z:y1 * Z, x0 * Z:x1 * Z].astype(np.float32); a = np.clip((t + sh - Y) * 1.2 + .5, 0, 1)
    if rug:
        a = a * np.clip((Y - t) * .6 + 1.5, 0, 1); A *= np.array(TINT, np.float32); 
        ln = np.clip(1 - np.abs(Y - (t + sh)) / 3.2, 0, 1) ** .6 * min(1, b * 2); A = A * (1 - ln[..., None]) + np.array((14, 18, 28.)) * ln[..., None]; a = np.maximum(a, ln)
    a = (a * np.clip(np.minimum(xs - xs[0], xs[-1] - xs) / 2, 0, 1)[None])[..., None]
    img[y0 * Z:y1 * Z, x0 * Z:x1 * Z] = np.clip(old * (1 - a) + A * a, 0, 255).astype(np.uint8)
def blink(t, times):
    for x in times:
        d = abs(t - x) / .115
        if d < 1: return min(1, (1 - d) * 1.7)
    return 0
BL = {1: {1: (.55, 1.95)}, 2: {'2w': (3.1, 4.3), '2k': (3.7, 5.3, 6.75)}, 3: {'3a': (7.95, 9.7, 11.3), '3k': (8.6, 10.7)}, 4: {4: (12.75,)}, 5: {'5a': (15.7, 17.1), '5w': (16.3,), '5k': (15.45, 16.8)},
      6: {'6a': (18.25, 19.5), '6k': (18.8,)}, 7: {7: (23.1, 24.35, 25.9)}}
# ---------------------------------------------------------------- дене қимылы
# (орталық x,y, радиус x,y, тірек x,y, бұрыш°, жиілік, фаза, сөзге тәуелділік)
LIMB = {
 2: [(430,240,210,220,390,430,3.4,2.3,0,0), (625,280,150,190,690,500,6,5.2,0,0), (225,930,190,300,155,690,6,5.2,.7,0), (415,920,150,140,490,1010,13,3.4,0,.7), (860,1030,140,140,790,1090,13,3.4,1.2,.7), (690,870,260,250,640,1250,2.4,2.0,.4,.3)],
 1: [(330,820,170,130,100,900,7,2.6,0,.7), (690,745,150,130,900,790,7,2.9,1.4,.7), (400,560,330,300,470,1100,1.6,1.3,0,.2), (285,480,110,60,400,470,3,2.2,.5,.6), (520,415,110,55,430,430,-3,2.2,.5,.6)],
 3: [(440,215,175,190,440,400,3.2,2.4,0,.6), (235,290,150,150,330,420,3.5,3.1,1,.3), (515,870,110,190,520,610,7,4.2,0,.1), (825,370,175,190,850,520,3,2.0,2,.1), (705,640,110,110,830,720,9,3.0,.6,.1), (250,1250,210,420,320,820,2.2,4.2,1.5,0)],
 4: [(130,780,190,190,300,910,15,9,0,0), (890,650,120,160,810,820,10,9,1.6,0), (470,700,420,460,520,1230,2.4,4.5,.5,0)],
 5: [(410,190,210,200,360,420,3.6,2.3,0,.6), (745,390,215,230,790,600,3.6,2.8,1.1,.1), (150,1060,170,170,310,1130,12,6.5,0,0), (850,970,160,170,745,1060,12,6.5,1.3,0), (500,960,300,260,540,1450,2.0,3.2,.4,0)],
 6: [(335,310,180,200,320,470,3.4,2.4,0,.6), (205,585,165,180,60,660,7,3.4,.6,.7), (862,535,95,130,835,640,6,8.5,0,0), (660,560,250,280,680,1030,2.0,3.0,1,0), (430,830,120,170,400,640,4,2.3,2,.2)],
 7: [(350,320,270,280,300,560,2.6,2.0,.4,.1), (425,630,150,130,300,780,2.4,5.5,0,.1), (850,840,150,170,930,960,11,3.6,0,.6), (660,640,280,270,720,1200,2.0,2.4,1,.4)],
}
LQ = 4
def motion(img, k, t, o):
    h, w = img.shape[0], img.shape[1]; X, Y = np.meshgrid(np.arange(0, w, LQ, dtype=np.float32) / Z, np.arange(0, h, LQ, dtype=np.float32) / Z)
    DX = np.zeros_like(X); DY = np.zeros_like(X)
    for cx, cy, rx, ry, px, py, ang, fr, ph, sp in LIMB[k]:
        m = np.clip(1 - ((X - cx) / rx) ** 2 - ((Y - cy) / ry) ** 2, 0, 1); m = m * m * (3 - 2 * m)
        th = -math.radians(ang) * (math.sin(t * fr + ph) * (1 - sp * .4) + sp * (o - .3) * .8) * m
        c, s_ = np.cos(th), np.sin(th); ax, ay = X - px, Y - py; DX += ax * c - ay * s_ - ax; DY += ax * s_ + ay * c - ay
    if k in RIG:
        cx, cy, R = HEAD[k]; m = np.clip(1 - ((X - cx) ** 2 + (Y - cy) ** 2) / R ** 2, 0, 1) ** 2; DY += m * 3.2 * o * (1 if R < 200 else 1.8)
    G = lambda D: cv2.resize(D, (w, h), interpolation=cv2.INTER_LINEAR) * Z
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, gx + G(DX).astype(np.float32), gy + G(DY).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
_R = np.random.RandomState(7); PA = _R.rand(60, 5)
def particles(img, k, t):
    """1: шаң, 4: көпіршік, 5/7: жылтыр"""
    ov = np.zeros_like(img); n = {1: 45, 2: 30, 4: 26, 5: 14, 7: 8}.get(k, 0)
    for a, b, c, d, e in PA[:n]:
        if k in (1, 2):
            x = (a * 941 + 18 * math.sin(t * .8 + e * 6)) * Z; y = ((b * 1000 - t * 14 * (1 + c)) % 1000) * Z; v = int(70 + 90 * d); cv2.circle(ov, (int(x), int(y)), int(2 + 3 * d), (v * .55, v * .8, v), -1, cv2.LINE_AA)
        elif k == 4:
            x = (a * 941 + 14 * math.sin(t * 3 + e * 6)) * Z; y = (1250 - ((b * 1250 + t * (170 + 160 * c)) % 1250)) * Z; r = int((9 + 26 * d) * Z)
            cv2.circle(ov, (int(x), int(y)), r, (120, 105, 95), 3, cv2.LINE_AA); cv2.circle(ov, (int(x - r * .38), int(y - r * .38)), max(2, r // 5), (190, 190, 190), -1, cv2.LINE_AA)
        else:
            q = max(0, math.sin(t * 3.4 + e * 6.28)) ** 3; x, y = (60 + a * 820) * Z, ((720 if k == 5 else 420) + b * 760) * Z; r = (8 + 22 * d) * Z * q
            if r > 3:
                pts = [(x + (r if i % 2 == 0 else r * .16) * math.cos(i * math.pi / 4), y + (r if i % 2 == 0 else r * .16) * math.sin(i * math.pi / 4)) for i in range(8)]
                cv2.fillPoly(ov, [np.int32(pts)], (200, 240, 255), cv2.LINE_AA)
    return cv2.add(img, ov) if n else img
def char(k, o, t, talk=True):
    img = base(k).copy(); mouth(img, k, o)
    for e, ts in BL.get(k, {}).items():
        b = blink(t, ts)
        for T_, B_ in EYE[e]: lid(img, T_, B_, b, PATCH.get(e))
    return particles(motion(img, k, t, o), k, t)
def cam(img, cx, cy, w):
    h = w * H / W; ih, iw = img.shape[0] / Z, img.shape[1] / Z
    x = min(max(cx - w / 2, 0), iw - w); y = min(max(cy - h / 2, 0), ih - h); s = W / (w * Z)
    return cv2.warpAffine(img, np.float32([[s, 0, -x * Z * s], [0, s, -y * Z * s]]), (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
# ---------------------------------------------------------------- көріністер
# (басы, соңы, түрі, сурет, камера басы (cx,cy,ені), камера соңы, сөйлей ме)
SC = [(0, 2.55, 'char', 1, (470, 760, 941), (440, 640, 800)), (2.55, 4.68, 'char', 2, (470, 740, 941), (470, 700, 860)), (4.68, 7.40, 'char', 2, (640, 960, 600), (660, 940, 520)),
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
        
        for fn, ob in (('data.json', {"name": "aqjaiyq-mult", "folder": B, "images": [], "logo": None, "dur": BODY}), ('plan.json', PLAN)):
            tmp = f'{D}{fn}.{os.getpid()}'   # қатар бөліктер соқтығыспасын
            with open(tmp, 'w') as fh: json.dump(ob, fh, ensure_ascii=False)
            os.replace(tmp, D + fn)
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
        p = min(1, max(0, (t - s) / (e - s))); p = p * p * (3 - 2 * p); cx, cy, w = [a + (b - a) * p for a, b in zip(c0, c1)]
        if k == 3: cx += 7 * math.sin((t - s) * 4.2); cy += 60 - 11 * abs(math.sin((t - s) * 4.2))   # жүріс
        return cam(char(k, o, t), cx, cy, w)
    def frame_bg(self, t):
        i = max(j for j, x in enumerate(SC) if x[0] <= t + 1e-6); im = self.one(i, t)
        if i and t - SC[i][0] < XF and i != 2: a = (t - SC[i][0]) / XF; im = cv2.addWeighted(self.one(i - 1, t), 1 - a, im, a, 0)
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
    p = P(); ts = [1.2, 3.6, 6.0, 11.3, 12.7, 14.2, 16.4, 19.4, 21.3, 25.0, BODY + 2.2, BODY + 3.6]; tiles = []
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
