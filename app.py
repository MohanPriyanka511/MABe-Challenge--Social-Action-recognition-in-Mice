"""
STEP 2 — Run the web app AFTER train.py has finished.
=====================================================
    python app.py

Then open: http://localhost:5000

Requires in the same folder:
    best_mabe_model.pt   (created by train.py)
    feature_scaler.pkl      (created by train.py)
    templates/index.html (the frontend)
"""

import os, sys, json, uuid, time, pickle, threading, traceback, urllib.request
from pathlib import Path

import numpy as np
import cv2
from flask import Flask, request, jsonify, Response, stream_with_context, send_from_directory
from flask_cors import CORS
from scipy.ndimage import uniform_filter1d

try:
    import torch
    import torch.nn as nn
    TORCH_OK = True
except ImportError:
    TORCH_OK = False
    print('⚠  PyTorch not installed. Run: pip install torch')

# ════════════════════════════════════════════════════════════════
# PATHS
# ════════════════════════════════════════════════════════════════
BASE       = Path(__file__).parent
UPLOAD_DIR = BASE / 'static' / 'uploads'
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

VOCAB   = ['attack', 'investigation', 'mount', 'other']
N_CLS   = 4
SEQ_LEN = 128
COLORS  = {'attack':'#ef4444','investigation':'#3b82f6','mount':'#a855f7','other':'#6b7280'}
ICONS   = {'attack':'⚔️','investigation':'🔍','mount':'🐭','other':'💤'}

app = Flask(__name__, template_folder='templates', static_folder='static')
CORS(app)
app.config['MAX_CONTENT_LENGTH'] = 2 * 1024 * 1024 * 1024

# ════════════════════════════════════════════════════════════════
# MODEL ARCHITECTURE  (must match train.py exactly)
# ════════════════════════════════════════════════════════════════
if TORCH_OK:
    # class MABeModel(nn.Module):
    #     def __init__(self, inp=83, hid=256, layers=3, nc=4, drop=0.4):
    #         super().__init__()
    #         self.proj = nn.Sequential(
    #             nn.Linear(inp,256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(drop),
    #             nn.Linear(256,256), nn.LayerNorm(256), nn.GELU(),
    #         )
    #         self.lstm = nn.LSTM(256, hid, layers, batch_first=True,
    #                             dropout=drop, bidirectional=True)
    #         self.ln   = nn.LayerNorm(hid*2)
    #         D = hid*2
    #         self.c3   = nn.Conv1d(D,128,3,  padding=1)
    #         self.c7   = nn.Conv1d(D,128,7,  padding=3)
    #         self.c15  = nn.Conv1d(D,128,15, padding=7)
    #         self.bn   = nn.BatchNorm1d(384)
    #         self.head = nn.Sequential(
    #             nn.Linear(D+384,256), nn.GELU(), nn.Dropout(drop),
    #             nn.Linear(256,nc)
    #         )

    #     def forward(self, x):
    #         x   = self.proj(x)
    #         o,_ = self.lstm(x)
    #         o   = self.ln(o)
    #         ct  = o.transpose(1,2)
    #         cv  = torch.cat([torch.relu(self.c3(ct)),
    #                          torch.relu(self.c7(ct)),
    #                          torch.relu(self.c15(ct))], 1)
    #         cv  = self.bn(cv).transpose(1,2)
    #         return self.head(torch.cat([o, cv], -1))
    class MABeModel(nn.Module):

        def __init__(self, input_dim=83,
                    hidden=384,
                    layers=3,
                    n_classes=4,
                    drop=0.4):

            super().__init__()

            self.proj = nn.Sequential(
                nn.Linear(input_dim, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Dropout(drop),

                nn.Linear(256, 256),
                nn.LayerNorm(256),
                nn.GELU(),
            )

            self.lstm = nn.LSTM(
                256,
                hidden,
                num_layers=layers,
                batch_first=True,
                dropout=drop,
                bidirectional=True
            )

            self.lstm_norm = nn.LayerNorm(hidden * 2)

            D = hidden * 2

            self.conv3  = nn.Conv1d(D, 128, kernel_size=3, padding=1)
            self.conv7  = nn.Conv1d(D, 128, kernel_size=7, padding=3)
            self.conv15 = nn.Conv1d(D, 128, kernel_size=15, padding=7)

            self.conv_norm = nn.BatchNorm1d(384)

            self.head = nn.Sequential(
                nn.Linear(D + 384, 256),
                nn.GELU(),
                nn.Dropout(drop),
                nn.Linear(256, n_classes)
            )

        def forward(self, x):

            x = self.proj(x)

            out, _ = self.lstm(x)

            out = self.lstm_norm(out)

            ct = out.transpose(1, 2)

            c3 = torch.relu(self.conv3(ct))
            c7 = torch.relu(self.conv7(ct))
            c15 = torch.relu(self.conv15(ct))

            cc = torch.cat([c3, c7, c15], dim=1)

            cc = self.conv_norm(cc).transpose(1, 2)

            combined = torch.cat([out, cc], dim=-1)

            return self.head(combined)


# ════════════════════════════════════════════════════════════════
# FEATURE EXTRACTION  (identical to train.py)
# ════════════════════════════════════════════════════════════════
def extract_features(kps: np.ndarray) -> np.ndarray:
    T    = kps.shape[0]
    pose = kps.transpose(0,1,3,2).astype(np.float32)
    m1, m2 = pose[:,0], pose[:,1]
    nose1,nose2 = m1[:,0], m2[:,0]
    tail1,tail2 = m1[:,6], m2[:,6]
    lhip1,lhip2 = m1[:,4], m2[:,4]
    rhip1,rhip2 = m1[:,5], m2[:,5]
    c1 = m1.mean(1); c2 = m2.mean(1)

    d  = lambda a,b: np.linalg.norm(a-b,axis=1,keepdims=True)
    dc = d(c1,c2); dn = d(nose1,nose2)
    d1 = d(nose1,c2); d2 = d(nose2,c1)
    d3 = d(nose1,tail2); d4 = d(nose2,tail1)
    dcS= uniform_filter1d(dc,9,axis=0); dnS=uniform_filter1d(dn,9,axis=0)
    dcF= uniform_filter1d(dc,3,axis=0); dcM=uniform_filter1d(dc,15,axis=0)
    md = np.minimum.reduce([dn,d1,d2,d3,d4])

    def spd(p):
        v=np.zeros((T,1),np.float32); v[1:]=np.linalg.norm(np.diff(p,axis=0),axis=1,keepdims=True); return v
    def acc(s):
        a=np.zeros_like(s); a[1:]=np.abs(np.diff(s,axis=0)); return a

    sp1=spd(c1);sp2=spd(c2);sn1=spd(nose1);sn2=spd(nose2)
    rs=np.abs(sp1-sp2);ss=sp1+sp2;a1=acc(sp1);a2=acc(sp2)

    ag1=np.arctan2(nose1[:,1]-tail1[:,1],nose1[:,0]-tail1[:,0]).reshape(-1,1)
    ag2=np.arctan2(nose2[:,1]-tail2[:,1],nose2[:,0]-tail2[:,0]).reshape(-1,1)
    ad=ag1-ag2; v12=c2-c1; aa=np.arctan2(v12[:,1:2],v12[:,0:1])

    def bbox(m):
        return ((m[:,:,0].max(1)-m[:,:,0].min(1))*(m[:,:,1].max(1)-m[:,:,1].min(1))).reshape(-1,1)
    b1=bbox(m1); b2=bbox(m2)
    pw=np.concatenate([d(m1[:,i],m2[:,j]) for i in range(7) for j in range(7)],axis=1)

    return np.concatenate([
        dc,dcS,dcF,dcM, dn,dnS,d1,d2,d3,d4,md,
        sp1,sp2,rs,ss,sn1,sn2,a1,a2,
        ag1,ag2,np.abs(ad),np.cos(ad),np.sin(ad),
        np.abs(ag1-aa),np.abs(ag2-(aa+np.pi)),aa,
        b1,b2,b1/(b2+1e-6),d(nose1,tail1),d(nose2,tail2),
        d(lhip1,rhip1),d(lhip2,rhip2),pw,
    ],axis=1).astype(np.float32)

# ════════════════════════════════════════════════════════════════
# POSE ESTIMATION from video frame
# ════════════════════════════════════════════════════════════════
def estimate_pose(gray, prev=None):
    h, w = gray.shape
    blr  = cv2.GaussianBlur(gray, (11,11), 0)
    best = []
    for inv in [True, False]:
        _, th = cv2.threshold(blr, 80 if inv else 175, 255,
                              cv2.THRESH_BINARY_INV if inv else cv2.THRESH_BINARY)
        k  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7,7))
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, k)
        th = cv2.morphologyEx(th, cv2.MORPH_OPEN,  k)
        cs,_ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        vl = [c for c in cs if 300 < cv2.contourArea(c) < 15000]
        if len(vl) >= 2:
            best = sorted(vl, key=cv2.contourArea, reverse=True)[:2]; break

    if len(best) < 2:
        if prev is not None:
            return prev + np.random.randn(*prev.shape).astype(np.float32) * 1.5
        return _dummy(w, h)

    return np.array([_kps(c, w, h) for c in best], dtype=np.float32)

def _kps(cnt, w, h):
    M  = cv2.moments(cnt)
    cx = M['m10']/M['m00'] if M['m00'] else w//2
    cy = M['m01']/M['m00'] if M['m00'] else h//2
    if len(cnt) >= 5:
        _, _, angle = cv2.fitEllipse(cnt)
        ar = np.deg2rad(angle); ax = np.cos(ar); ay = np.sin(ar)
    else:
        ax, ay = 1.0, 0.0
    pts  = cnt.reshape(-1,2).astype(float)
    proj = pts @ np.array([ax,ay])
    hd = pts[np.argmax(proj)]; tl = pts[np.argmin(proj)]
    px = -ay; py = ax
    ts = [1.0,.82,.82,.60,.25,.25,0.0]
    ls = [0, -9,  9,  0, -7,  7,  0 ]
    xs, ys = [], []
    for t, lat in zip(ts, ls):
        xs.append(np.clip(hd[0]*t+tl[0]*(1-t)+px*lat, 0, w-1))
        ys.append(np.clip(hd[1]*t+tl[1]*(1-t)+py*lat, 0, h-1))
    return np.array([xs,ys], dtype=np.float32)

def _dummy(w, h):
    p = np.zeros((2,2,7), dtype=np.float32)
    for i in range(7):
        p[0,0,i]=w*.3+i*8; p[0,1,i]=h*.5
        p[1,0,i]=w*.7+i*8; p[1,1,i]=h*.5
    return p

# ════════════════════════════════════════════════════════════════
# GLOBAL STATE
# ════════════════════════════════════════════════════════════════
G     = {'model': None, 'scaler': None, 'device': 'cpu', 'ready': False, 'msg': ''}
JOBS  = {}

def load_model_files():
    """Load model + scaler with proper error handling."""
    mp = BASE / 'best_mabe_model.pt'
    # sp = BASE / 'mabe_scaler.pkl'
    sp = BASE / 'feature_scaler.pkl'

    if not TORCH_OK:
        G['msg'] = 'PyTorch not installed'
        return False, G['msg']
    if not mp.exists():
        G['msg'] = f'Model file not found: {mp}'
        return False, G['msg']

    try:
        dev   = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # model = MABeModel().to(dev)
        model = MABeModel(
            input_dim=83,
            hidden=384,
            layers=3,
            n_classes=4,
            drop=0.4
        ).to(dev)
        model.load_state_dict(torch.load(str(mp), map_location=dev))
        model.eval()
        G['model']  = model
        G['device'] = str(dev)

        # ── Load scaler safely ──────────────────────────────
        if sp.exists():
            size = sp.stat().st_size
            if size < 100:
                G['msg'] = (f'mabe_scaler.pkl is too small ({size} bytes) — '
                            f'it is corrupted. Run train.py again to regenerate it.')
                print(f'⚠  {G["msg"]}')
                G['scaler'] = None
            else:
                with open(str(sp), 'rb') as f:
                    sc = pickle.load(f)
                if not hasattr(sc, 'mean_'):
                    G['msg'] = 'Scaler file is invalid. Run train.py again.'
                    G['scaler'] = None
                    print(f'⚠  {G["msg"]}')
                else:
                    G['scaler'] = sc
                    print(f'✅ Scaler loaded  ({size:,} bytes)')
        else:
            G['scaler'] = None
            print('⚠  mabe_scaler.pkl not found — run train.py first')

        G['ready'] = True
        G['msg']   = f'Model on {dev}' + (' + Scaler' if G['scaler'] else ' (no scaler)')
        return True, G['msg']

    except Exception as e:
        G['msg'] = str(e)
        return False, str(e)


def predict(pose_buf):
    win   = np.array(pose_buf[-SEQ_LEN:])             # (T,2,2,7)
    feats = extract_features(win)                      # (T,83)
    if G['scaler'] is not None:
        feats = G['scaler'].transform(feats).astype(np.float32)
    x = torch.tensor(feats).unsqueeze(0).to(G['device'])
    with torch.no_grad():
        probs = torch.softmax(G['model'](x)[0,-1,:], 0).cpu().numpy()
    idx   = int(np.argmax(probs))
    return VOCAB[idx], round(float(probs[idx])*100, 1), \
           {v: round(float(p)*100,1) for v,p in zip(VOCAB,probs)}

# ════════════════════════════════════════════════════════════════
# VIDEO PROCESSING JOB
# ════════════════════════════════════════════════════════════════
def process_job(job_id, video_path, fps_target=10):
    import queue as qmod
    q = JOBS[job_id]['q']

    def push(d):
        q.put(json.dumps(d))

    try:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            push({'type':'error','msg':'Cannot open video'}); return

        vfps   = cap.get(cv2.CAP_PROP_FPS) or 30
        total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        W      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        skip   = max(1, int(vfps / fps_target))

        push({'type':'meta','total':total,'fps':vfps,'w':W,'h':H,
              'duration':round(total/vfps,1)})

        pose_buf   = []
        prev_pose  = None
        fidx = proc = 0
        cnt  = {v:0 for v in VOCAB}
        prev_lab   = None
        t0   = time.time()

        while True:
            if JOBS[job_id].get('cancel'):
                push({'type':'cancelled'}); break
            ret, frame = cap.read()
            if not ret: break
            fidx += 1
            if fidx % skip: continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            pose = estimate_pose(gray, prev_pose)
            prev_pose = pose
            pose_buf.append(pose)
            if len(pose_buf) > SEQ_LEN*2:
                pose_buf = pose_buf[-SEQ_LEN:]
            proc += 1

            if len(pose_buf) < 8 or not G['ready']:
                lab, conf, probs = 'other', 0.0, {v:0.0 for v in VOCAB}
            else:
                lab, conf, probs = predict(pose_buf)

            cnt[lab] += 1
            tot_p = sum(cnt.values()) or 1
            dist  = {v: round(cnt[v]/tot_p*100,1) for v in VOCAB}

            skel = []
            for m in range(2):
                skel.append([{'x':round(float(pose[m,0,bp])/W,4),
                              'y':round(float(pose[m,1,bp])/H,4)}
                             for bp in range(7)])

            push({
                'type'    : 'pred',
                'frame'   : fidx,
                'proc'    : proc,
                'pct'     : round(fidx/max(total,1)*100,1),
                'label'   : lab,
                'conf'    : conf,
                'probs'   : probs,
                'dist'    : dist,
                'skel'    : skel,
                'fps'     : round(proc/max(time.time()-t0,.01),1),
                'changed' : lab != prev_lab,
            })
            prev_lab = lab

        cap.release()
        push({'type':'done','cnt':cnt,'proc':proc})

    except Exception as e:
        push({'type':'error','msg':str(e),'trace':traceback.format_exc()})
    finally:
        JOBS[job_id]['done'] = True

# ════════════════════════════════════════════════════════════════
# ROUTES
# ════════════════════════════════════════════════════════════════
@app.route('/')
def index():
    return send_from_directory('templates', 'index.html')

@app.route('/static/<path:p>')
def static_f(p):
    return send_from_directory('static', p)

@app.route('/api/status')
def api_status():
    return jsonify({'ready':G['ready'],'msg':G['msg'],
                    'scaler':G['scaler'] is not None,'vocab':VOCAB})

@app.route('/api/load', methods=['POST'])
def api_load():
    ok, msg = load_model_files()
    return jsonify({'ok':ok,'msg':msg})

@app.route('/api/upload', methods=['POST'])
def api_upload():
    if 'video' not in request.files:
        return jsonify({'ok':False,'msg':'No file'}), 400
    f   = request.files['video']
    ext = Path(f.filename).suffix.lower() or '.mp4'
    fn  = uuid.uuid4().hex + ext
    fp  = UPLOAD_DIR / fn
    f.save(str(fp))

    cap = cv2.VideoCapture(str(fp))
    info = {'fps': cap.get(cv2.CAP_PROP_FPS) or 30,
            'frames': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            'w': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'h': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    info['dur'] = round(info['frames']/(info['fps'] or 30), 1)
    cap.release()
    return jsonify({'ok':True,'path':str(fp),'name':f.filename,'info':info})

@app.route('/api/url', methods=['POST'])
def api_url():
    url = (request.json or {}).get('url','').strip()
    if not url: return jsonify({'ok':False,'msg':'No URL'}), 400
    ext = Path(url.split('?')[0]).suffix.lower() or '.mp4'
    fn  = uuid.uuid4().hex + ext
    fp  = UPLOAD_DIR / fn
    try:
        req = urllib.request.Request(url, headers={'User-Agent':'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=60) as r, open(str(fp),'wb') as out:
            while chunk := r.read(1024*1024): out.write(chunk)
    except Exception as e:
        return jsonify({'ok':False,'msg':f'Download failed: {e}'}), 400

    cap = cv2.VideoCapture(str(fp))
    info = {'fps': cap.get(cv2.CAP_PROP_FPS) or 30,
            'frames': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            'w': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'h': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    info['dur'] = round(info['frames']/(info['fps'] or 30), 1)
    cap.release()
    return jsonify({'ok':True,'path':str(fp),'name':url.split('/')[-1],'info':info})

@app.route('/api/start', methods=['POST'])
def api_start():
    import queue
    path = (request.json or {}).get('path','')
    if not os.path.exists(path):
        return jsonify({'ok':False,'msg':'File not found'}), 400
    jid = uuid.uuid4().hex
    JOBS[jid] = {'q': queue.Queue(), 'done': False, 'cancel': False}
    threading.Thread(target=process_job, args=(jid, path), daemon=True).start()
    return jsonify({'ok':True,'job_id':jid})

@app.route('/api/stream/<jid>')
def api_stream(jid):
    if jid not in JOBS:
        return jsonify({'error':'Not found'}), 404
    import queue as qmod
    def gen():
        q = JOBS[jid]['q']
        while True:
            try:
                msg = q.get(timeout=.5)
                yield f'data: {msg}\n\n'
                t = json.loads(msg).get('type','')
                if t in ('done','error','cancelled'): break
            except qmod.Empty:
                if JOBS[jid]['done']: break
                yield ': ping\n\n'
    return Response(stream_with_context(gen()),
                    mimetype='text/event-stream',
                    headers={'Cache-Control':'no-cache','X-Accel-Buffering':'no'})

@app.route('/api/cancel/<jid>', methods=['POST'])
def api_cancel(jid):
    if jid in JOBS: JOBS[jid]['cancel'] = True
    return jsonify({'ok':True})

# ════════════════════════════════════════════════════════════════
# STARTUP
# ════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print('\n' + '='*55)
    print('  MABe Mouse Behavior Web App')
    print('  http://localhost:5000')
    print('='*55)
    ok, msg = load_model_files()
    print(f'  {"✅" if ok else "⚠ "} {msg}')
    if not ok:
        print('\n  → Run train.py first to generate the model and scaler')
    print('='*55 + '\n')
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
