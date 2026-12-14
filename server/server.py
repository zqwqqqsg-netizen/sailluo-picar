# -*- coding: utf-8 -*-
# v2 (2026-12-13): streaming chat endpoint /chat_stream
#   ASR -> LLM token stream -> sentence split -> CosyVoice stream chunks
#   -> pitch/gain per >=0.5s buffer -> raw PCM16 @24000 chunked response.
# /chat and /tts kept for compatibility. Warmup on startup keeps
# qwen3:14b resident so the first turn is not cold.
import sys, os, time, io, json, logging, re, threading
sys.path.insert(0, r'D:\damoxing\CosyVoice')
sys.path.insert(0, r'D:\damoxing\CosyVoice\third_party\Matcha-TTS')
import numpy as np
import soundfile as sf
import requests
import sherpa_onnx
import librosa
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import Response, JSONResponse, StreamingResponse
import uvicorn

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                    handlers=[logging.FileHandler(r'D:\damoxing\voicebot\server.log', encoding='utf-8'), logging.StreamHandler()])
log = logging.getLogger('voicebot')

ASR_DIR = r'D:\damoxing\voicebot\sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17'
rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
    model=os.path.join(ASR_DIR, 'model.int8.onnx'),
    tokens=os.path.join(ASR_DIR, 'tokens.txt'), use_itn=True, num_threads=4, debug=False)
log.info('ASR loaded')

from cosyvoice.cli.cosyvoice import AutoModel
tts = AutoModel(model_dir=r'D:\damoxing\CosyVoice\pretrained_models\CosyVoice2-0.5B')
SR = int(tts.sample_rate)
log.info('TTS loaded, sample_rate=%s', SR)
PROMPT_WAV = r'D:\damoxing\male_prompt.wav'
INSTRUCT = '用四川话男声说这句话<|endofprompt|>'

PITCH_STEPS = -3.43
def pitch_down(speech, sr):
    try:
        y = librosa.effects.pitch_shift(y=speech.astype(np.float32), sr=int(sr), n_steps=PITCH_STEPS)
        return y.astype(np.float32)
    except Exception as e:
        log.warning('pitch_down failed, using original: %s', e)
        return speech

VOICE_GAIN = 2.2
def loudness(speech):
    y = speech.astype(np.float32) * VOICE_GAIN
    a = np.abs(y)
    over = a > 0.8
    if np.any(over):
        y = np.where(over, np.sign(y) * (0.8 + 0.15 * np.tanh((a - 0.8) / 0.15)), y)
    return np.clip(y, -0.95, 0.95).astype(np.float32)

def to_pcm16(speech):
    y = loudness(pitch_down(speech, SR))
    return (np.clip(y, -1.0, 1.0) * 32767).astype(np.int16).tobytes()

def synth_wav_bytes(text):
    out = None
    for o in tts.inference_instruct2(text, INSTRUCT, PROMPT_WAV, stream=False):
        out = o
    speech = out['tts_speech'].numpy().flatten()
    speech = loudness(pitch_down(speech, SR))
    buf = io.BytesIO()
    sf.write(buf, speech, SR, format='WAV', subtype='PCM_16')
    return buf.getvalue()

def clean_speak(s):
    # drop stage directions like （小车向右转） so they are not read aloud
    s = re.sub(r'（[^）]*）|\([^)]*\)', '', s)
    return re.sub(r'\s+', ' ', s).strip()

def synth_sentence_pcm(text):
    """Yield PCM16 bytes for one sentence, streaming TTS chunks.
    First buffer 0.5s (fast first audio), later buffers 1.0s
    (fewer pitch-shift calls, better throughput)."""
    buf = []
    buflen = 0
    need = SR // 2
    for o in tts.inference_instruct2(text, INSTRUCT, PROMPT_WAV, stream=True):
        chunk = o['tts_speech'].numpy().flatten().astype(np.float32)
        if len(chunk) == 0:
            continue
        buf.append(chunk)
        buflen += len(chunk)
        if buflen >= need:
            yield to_pcm16(np.concatenate(buf))
            buf, buflen = [], 0
            need = SR
    if buf:
        yield to_pcm16(np.concatenate(buf))

MEM_PATH = r'D:\damoxing\voicebot\memory.json'
def load_mem():
    try:
        with open(MEM_PATH, encoding='utf-8') as f:
            m = json.load(f)
    except Exception:
        m = {}
    for p in ('owner', 'zhengyi', 'waipo', 'mama', 'unknown'):
        m.setdefault(p, {'history': [], 'notes': []})
    return m
def save_mem(m):
    with open(MEM_PATH, 'w', encoding='utf-8') as f:
        json.dump(m, f, ensure_ascii=False, indent=2)
MEM = load_mem()

def sys_prompt(person):
    base = '你是赛罗奥特曼，用户的机器人小车，用四川话口语简短回复（1-2句），能控制小车时只说计划不假装已执行。'
    if person == 'zhengyi':
        base += '现在面对的是郑亦小朋友，用儿童模式：说话简单、耐心、安全，多鼓励，不讲危险内容。'
    elif person == 'waipo':
        base += '现在面对的是郑亦的外婆，用长辈模式：称呼她外婆，礼貌、耐心，语气亲切，说话清楚简短，多关心她的身体和郑亦的日常。'
    elif person == 'mama':
        base += '现在面对的是郑亦的妈妈，称呼她郑亦妈妈，亲切礼貌，多聊郑亦的日常和趣事。'
    notes = MEM.get(person, {}).get('notes', [])
    if notes:
        base += '你记得这些事：' + '；'.join(notes[-10:]) + '。'
    return base

def run_asr(raw):
    data, sr = sf.read(io.BytesIO(raw), dtype='float32')
    if data.ndim > 1:
        data = data[:, 0]
    if sr != 16000:
        import torchaudio, torch
        data = torchaudio.functional.resample(torch.from_numpy(data), sr, 16000).numpy()
        sr = 16000
    s = rec.create_stream()
    s.accept_waveform(sr, data)
    rec.decode_stream(s)
    return s.result.text.strip()

def capture_note(person, text):
    for kw in ['记住', '记到', '别忘了']:
        if kw in text:
            note = text.split(kw, 1)[1].strip('，。！？ ') or text
            MEM[person]['notes'].append(note)
            break

def llm_messages(person, text):
    hist = MEM[person]['history']
    return [{'role': 'system', 'content': sys_prompt(person)}] + hist[-20:] + [{'role': 'user', 'content': text}]

def save_turn(person, text, reply):
    hist = MEM[person]['history']
    hist.append({'role': 'user', 'content': text})
    hist.append({'role': 'assistant', 'content': reply})
    MEM[person]['history'] = hist[-40:]
    save_mem(MEM)

TERM = '。！？!?；;\n…'
SOFT = '，、：'
def split_ready(buf):
    """Return (sentence, rest) if buf contains a speakable sentence."""
    for i, ch in enumerate(buf):
        if ch in TERM:
            return buf[:i + 1], buf[i + 1:]
    if len(buf) >= 30:
        for i in range(len(buf) - 1, 9, -1):
            if buf[i] in SOFT:
                return buf[:i + 1], buf[i + 1:]
    return None, buf

def speakable(s):
    return bool(re.search(r'[0-9A-Za-z\u4e00-\u9fff]', s))

app = FastAPI()

@app.get('/health')
def health():
    return {'ok': True, 'name': '赛罗奥特曼'}

@app.post('/tts')
def tts_ep(text: str = Form(...)):
    return Response(content=synth_wav_bytes(text), media_type='audio/wav')

@app.post('/chat_stream')
def chat_stream(file: UploadFile = File(...), person: str = Form('unknown')):
    if person not in MEM:
        person = 'unknown'
    t_all = time.time()
    raw = file.file.read()
    t0 = time.time()
    text = run_asr(raw)
    t_asr = time.time() - t0
    log.info('ASR %.2fs person=%s text=%s', t_asr, person, text)
    if not text:
        return JSONResponse({'error': 'empty_asr'}, status_code=400)
    capture_note(person, text)
    msgs = llm_messages(person, text)

    def gen():
        buf = ''
        reply_parts = []
        t_first_audio = None
        t_llm0 = time.time()
        try:
            with requests.post('http://127.0.0.1:11434/api/chat', json={
                    'model': 'qwen3:14b', 'messages': msgs, 'stream': True, 'think': False,
                    'keep_alive': '30m',
                    'options': {'num_predict': 90, 'temperature': 0.7}},
                    stream=True, timeout=300) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line:
                        continue
                    try:
                        d = json.loads(line)
                    except Exception:
                        continue
                    delta = d.get('message', {}).get('content', '')
                    if delta:
                        buf += delta
                        while True:
                            sent, buf = split_ready(buf)
                            if sent is None:
                                break
                            sent = clean_speak(sent)
                            reply_parts.append(sent)
                            if speakable(sent):
                                for pcm in synth_sentence_pcm(sent):
                                    if t_first_audio is None:
                                        t_first_audio = time.time() - t_all
                                        log.info('FIRST_AUDIO %.2fs (asr=%.2f)', t_first_audio, t_asr)
                                    yield pcm
                    if d.get('done'):
                        break
            if buf.strip():
                buf = clean_speak(buf)
                reply_parts.append(buf)
                if speakable(buf):
                    for pcm in synth_sentence_pcm(buf):
                        if t_first_audio is None:
                            t_first_audio = time.time() - t_all
                            log.info('FIRST_AUDIO %.2fs (asr=%.2f)', t_first_audio, t_asr)
                        yield pcm
        except Exception as e:
            log.exception('chat_stream failed: %s', e)
            try:
                for pcm in synth_sentence_pcm('我现在有点卡，等哈儿再试。'):
                    yield pcm
            except Exception:
                pass
        reply = ''.join(reply_parts).strip()
        if reply:
            save_turn(person, text, reply)
        log.info('STREAM done llm+tts=%.2fs total=%.2fs reply=%s',
                 time.time() - t_llm0, time.time() - t_all, reply)

    from urllib.parse import quote
    return StreamingResponse(gen(), media_type='audio/L16', headers={
        'X-ASR-Text': quote(text),
        'X-Sample-Rate': str(SR),
        'X-ASR-Time': f'{t_asr:.2f}'})

@app.post('/chat')
def chat(file: UploadFile = File(...), person: str = Form('unknown')):
    if person not in MEM:
        person = 'unknown'
    t_all = time.time()
    raw = file.file.read()
    t0 = time.time()
    text = run_asr(raw)
    t_asr = time.time() - t0
    log.info('ASR %.2fs person=%s text=%s', t_asr, person, text)
    if not text:
        return JSONResponse({'error': 'empty_asr'}, status_code=400)
    capture_note(person, text)
    msgs = llm_messages(person, text)
    t0 = time.time()
    r = requests.post('http://127.0.0.1:11434/api/chat', json={
        'model': 'qwen3:14b', 'messages': msgs, 'stream': False, 'think': False,
        'keep_alive': '30m',
        'options': {'num_predict': 90, 'temperature': 0.7}}, timeout=300)
    r.raise_for_status()
    reply = r.json()['message']['content'].strip()
    t_llm = time.time() - t0
    save_turn(person, text, reply)
    log.info('LLM %.2fs reply=%s', t_llm, reply)
    t0 = time.time()
    wav_bytes_out = synth_wav_bytes(reply)
    t_tts = time.time() - t0
    total = time.time() - t_all
    log.info('TTS %.2fs total %.2fs', t_tts, total)
    from urllib.parse import quote
    return Response(content=wav_bytes_out, media_type='audio/wav', headers={
        'X-ASR-Text': quote(text),
        'X-Reply-Text': quote(reply),
        'X-Timing': f'asr={t_asr:.2f},llm={t_llm:.2f},tts={t_tts:.2f},total={total:.2f}'})

def warmup():
    try:
        time.sleep(2)
        t0 = time.time()
        requests.post('http://127.0.0.1:11434/api/chat', json={
            'model': 'qwen3:14b', 'stream': False, 'think': False, 'keep_alive': '30m',
            'messages': [{'role': 'user', 'content': '好'}],
            'options': {'num_predict': 2}}, timeout=300)
        log.info('warmup LLM %.2fs', time.time() - t0)
        t0 = time.time()
        for _ in synth_sentence_pcm('好。'):
            pass
        log.info('warmup TTS %.2fs', time.time() - t0)
    except Exception as e:
        log.warning('warmup failed: %s', e)

if __name__ == '__main__':
    threading.Thread(target=warmup, daemon=True).start()
    uvicorn.run(app, host='0.0.0.0', port=8765)
