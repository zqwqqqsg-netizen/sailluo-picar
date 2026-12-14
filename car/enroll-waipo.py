import cv2, numpy as np, glob, sys
det = cv2.FaceDetectorYN.create('/home/pi/yunet.onnx', '', (640, 480), 0.85, 0.3, 5000)
rec = cv2.FaceRecognizerSF.create('/home/pi/sface.onnx', '')

def detect_largest(img):
    h, w = img.shape[:2]
    scale = 640.0 / w
    nw, nh = 640, int(round(h * scale / 32)) * 32
    small = cv2.resize(img, (nw, nh))
    det.setInputSize((nw, nh))
    _, faces = det.detect(small)
    if faces is None or len(faces) == 0:
        return None, None
    face = max(faces, key=lambda x: x[2] * x[3])
    return small, face

def emb_of(img):
    small, face = detect_largest(img)
    if face is None:
        return None
    aligned = rec.alignCrop(small, face)
    return rec.feature(aligned).flatten()

embs = []
for f in sorted(glob.glob('/home/pi/faces-waipo/*')):
    img = cv2.imread(f)
    if img is None:
        print(f, 'unreadable'); continue
    e = emb_of(img)
    if e is None:
        print(f, 'no face'); continue
    embs.append(e)
    ef = emb_of(cv2.flip(img, 1))
    if ef is not None:
        embs.append(ef)
    print(f, 'ok')
print('total embs', len(embs))
if len(embs) < 3:
    print('TOO FEW'); sys.exit(1)

mean = np.mean(embs, axis=0)
def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
print('self scores:', [round(cos(e, mean), 3) for e in embs])

data = dict(np.load('/home/pi/embeddings.npz'))
for k, v in data.items():
    print('cross vs', k, round(cos(mean, v), 3))
data['waipo'] = mean
np.savez('/home/pi/embeddings.npz', **data)
print('saved waipo, keys:', list(data.keys()))
