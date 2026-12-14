import cv2, numpy as np, time, subprocess, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
try:
    import smbus2
    bus=smbus2.SMBus(1); A=0x40
    def reg(r,v): bus.write_byte_data(A,r,v)
    reg(0x00,0x10); reg(0xFE,121); reg(0x00,0x20)
    def setc(c,v):
        bus.write_byte_data(A,0x06+4*c,0); bus.write_byte_data(A,0x07+4*c,0)
        bus.write_byte_data(A,0x08+4*c,v&0xFF); bus.write_byte_data(A,0x09+4*c,v>>8)
    HAS=True
except Exception as e:
    print('no i2c',e); HAS=False
PAN_C,TILT_C=300,268
pan,tilt=PAN_C,TILT_C
if HAS: setc(10,pan); setc(9,tilt)
det=cv2.FaceDetectorYN.create('/home/pi/yunet.onnx','',(640,480),0.85,0.3,5000)
rec=cv2.FaceRecognizerSF.create('/home/pi/sface.onnx','')
try:
    DB=dict(np.load('/home/pi/embeddings.npz'))
except Exception:
    DB={}
print('known:',list(DB.keys()))
def recognize(img,face):
    try:
        emb=rec.feature(rec.alignCrop(img,face)).flatten()
    except Exception:
        return None,0
    best,bn=0,None
    for n,e in DB.items():
        s=float(np.dot(emb,e)/(np.linalg.norm(emb)*np.linalg.norm(e)))
        if s>best: best,bn=s,n
    return (bn,best) if best>0.40 else (None,best)
greet_lock=threading.Lock()
def _play_killable(path):
    pr=subprocess.Popen(['aplay','-D','bluealsa:DEV=90:2B:D2:AD:4A:9F,PROFILE=a2dp',path],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    return pr.wait()
def greet(name):
    if not greet_lock.acquire(blocking=False):
        print('GREET skip: already playing',flush=True); return
    try:
        rc=1
        for attempt in range(3):
            rc=_play_killable(f'/home/pi/greet-{name}.wav')
            if rc==0:
                break
            print('GREET retry',name,attempt,flush=True)
            time.sleep(2)
        if rc!=0:
            print('GREET interrupted',name,flush=True)
            greeted[name]=0  # 播放失败不占冷却，下次识别到立即重试
            return
        if name=='zhengyi':
            pass  # song trigger removed by user 2026-12-12
            if rc!=0:
                print('SONG interrupted',flush=True); return
    finally:
        greet_lock.release()
cap=cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
cv2.setNumThreads(2)
frame_jpg=None; last=time.time(); seen={}; greeted={}
def loop():
    global pan,tilt,frame_jpg,last
    stable={}
    prev_small=None; fc=0
    while True:
        ok,fr=cap.read()
        fc+=1
        if not ok: time.sleep(0.05); continue
        small=cv2.cvtColor(cv2.resize(fr,(160,120)),cv2.COLOR_BGR2GRAY)
        motion=True
        if prev_small is not None:
            d=cv2.absdiff(small,prev_small)
            motion=cv2.countNonZero(cv2.threshold(d,25,255,cv2.THRESH_BINARY)[1])>60
        prev_small=small
        if not motion and fc%10!=0:
            time.sleep(0.1); continue
        det.setInputSize((640,480))
        _,faces=det.detect(fr)
        if faces is not None and len(faces)>0:
            last=time.time()
            face=max(faces,key=lambda x:x[2]*x[3])
            x,y,w,h=[int(v) for v in face[:4]]
            cx,cy=x+w//2,y+h//2
            name,score=recognize(fr,face)
            print('REC',name,round(score,3),flush=True)
            open('/tmp/person.txt','w').write(name if name else 'unknown')
            label=f'{name} {score:.2f}' if name else f'? {score:.2f}'
            cv2.rectangle(fr,(x,y),(x+w,y+h),(0,255,0),2)
            cv2.putText(fr,label,(x,max(15,y-5)),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2)
            if HAS:
                dx=cx-320; dy=cy-240
                if abs(dx)>60:
                    pan=max(200,min(500,pan+(-2 if dx<0 else 2)))
                if abs(dy)>50:
                    tilt=max(200,min(500,tilt+(-2 if dy<0 else 2)))
                setc(10,pan); setc(9,tilt)
                time.sleep(0.08)
            now=time.time()
            if name:
                stable[name]=stable.get(name,0)+1
                cooled=now-greeted.get(name,0)>(0 if name=="owner" else 600)
                if stable[name]>=5 and cooled:
                    greeted[name]=now
                    stable[name]=0
                    print('GREET',name,flush=True)
                    threading.Thread(target=greet,args=(name,),daemon=True).start()
                seen[name]=now
            for k in list(stable):
                if k!=name: stable[k]=0
        elif HAS and time.time()-last>3:
            if pan<PAN_C: pan=min(PAN_C,pan+4)
            elif pan>PAN_C: pan=max(PAN_C,pan-4)
            if tilt<TILT_C: tilt=min(TILT_C,tilt+4)
            elif tilt>TILT_C: tilt=max(TILT_C,tilt-4)
            setc(10,pan); setc(9,tilt)
        ok2,j=cv2.imencode('.jpg',fr,[cv2.IMWRITE_JPEG_QUALITY,70])
        if ok2: frame_jpg=j.tobytes()
threading.Thread(target=loop,daemon=True).start()
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header('Content-Type','multipart/x-mixed-replace; boundary=f'); self.end_headers()
        try:
            while True:
                if frame_jpg:
                    self.wfile.write(b'--f\r\nContent-Type: image/jpeg\r\n\r\n'+frame_jpg+b'\r\n')
                time.sleep(0.05)
        except Exception: pass
    def log_message(self,*a): pass
ThreadingHTTPServer(('0.0.0.0',8081),H).serve_forever()
