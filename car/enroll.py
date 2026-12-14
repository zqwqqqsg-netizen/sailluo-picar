import cv2, numpy as np, glob, sys
det=cv2.FaceDetectorYN.create('/home/pi/yunet.onnx','',(640,480),0.9,0.3,5000)
rec=cv2.FaceRecognizerSF.create('/home/pi/sface.onnx','')
name=sys.argv[1]
embs=[]
for f in sorted(glob.glob('/home/pi/faces-kid/*.jpg')):
    img=cv2.imread(f)
    if img is None: continue
    img=cv2.resize(img,(640,640))
    det.setInputSize((640,640))
    _,faces=det.detect(img)
    if faces is None or len(faces)==0:
        print(f,'no face'); continue
    face=max(faces,key=lambda x:x[2]*x[3])
    aligned=rec.alignCrop(img,face)
    emb=rec.feature(aligned).flatten()
    embs.append(emb); print(f,'ok')
print('total',len(embs))
try:
    data=dict(np.load('/home/pi/embeddings.npz'))
except Exception:
    data={}
data[name]=np.mean(embs,axis=0)
np.savez('/home/pi/embeddings.npz',**data)
print('saved',name)
