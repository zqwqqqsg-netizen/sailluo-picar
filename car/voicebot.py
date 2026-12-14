# -*- coding: utf-8 -*-
# v2 (2026-12-13): streaming chat playback + offline fallback.
#  - POST /chat_stream, PCM16@24000 streamed into ffmpeg->aplay pipeline
#    with a 1.2s jitter buffer; wake word cancels stream + pipeline.
#  - Server unreachable/timeout -> play /home/pi/fallback.wav locally.
#  - Wake ack sentence and barge-in behaviour unchanged from v1.
import subprocess, time, sys, os, wave, io, struct, threading, queue
import numpy as np
import sherpa_onnx
import requests

KWS_DIR = '/home/pi/kws/sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01'
KEYWORDS = '/home/pi/kws/keywords-luolo.txt'
SERVER = 'http://171.19.1.242:8765'
ACK = '/home/pi/ack.wav'
FALLBACK = '/home/pi/fallback.wav'
BEEP = '/home/pi/beep.wav'
import json as _json
try:
    _AUDIO = _json.load(open('/home/pi/audio_config.json'))
except Exception:
    _AUDIO = {}
BT = _AUDIO.get('output') or 'bluealsa:DEV=90:2B:D2:AD:4A:9F,PROFILE=a2dp'
BT_MIC = 'bluealsa:DEV=50:88:11:1F:45:A4,PROFILE=sco'  # Redmi speaker HFP mic (CVSD 8kHz)
USB_MIC = 'plughw:CARD=USBMIC,DEV=0'
MIC_IN = _AUDIO.get('input') or USB_MIC
JITTER_BYTES = 24000 * 2 * 12 // 10  # 1.2s of PCM16@24000

def open_input():
    log('input:', MIC_IN)
    return subprocess.Popen(['arecord', '-D', MIC_IN, '-f', 'S16_LE', '-r', '16000', '-c', '1', '-t', 'raw'],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)

def make_kws(threshold=0.25):
    return sherpa_onnx.KeywordSpotter(
        tokens=os.path.join(KWS_DIR, 'tokens.txt'),
        encoder=os.path.join(KWS_DIR, 'encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx'),
        decoder=os.path.join(KWS_DIR, 'decoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx'),
        joiner=os.path.join(KWS_DIR, 'joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx'),
        keywords_file=KEYWORDS, num_threads=2, max_active_paths=4,
        keywords_score=1.0, keywords_threshold=threshold)

def external_playing():
    r = subprocess.run(['pgrep', '-x', 'aplay'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return r.returncode == 0

def kill_playback(own_proc=None):
    killed = False
    if own_proc is not None and own_proc.poll() is None:
        try:
            own_proc.terminate()
            killed = True
        except Exception:
            pass
    r = subprocess.run(['pkill', '-x', 'aplay'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if r.returncode == 0:
        killed = True
    return killed

def play_async(wav_path):
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', wav_path, '-ar', '44100', '-ac', '1',
                    '-af', 'adelay=400:all=1,volume=1.8', '/tmp/play.wav'], check=False)
    return subprocess.Popen(['aplay', '-D', BT, '/tmp/play.wav'],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def play(wav_path):
    p = play_async(wav_path)
    if p is not None:
        p.wait()

def person_now():
    try:
        if time.time() - os.path.getmtime('/tmp/person.txt') < 60:
            p = open('/tmp/person.txt').read().strip()
            if p in ('owner', 'zhengyi', 'waipo', 'mama'):
                return p
    except Exception:
        pass
    return 'unknown'

EXIT_PHRASES = ['拜拜', '拜了', '退下', '不聊', '再见', '不用了', '没事了', 'bye', 'goodbye', 'good day']

def is_exit(text):
    t = (text or '').lower()
    if any(p in t for p in EXIT_PHRASES):
        return True
    if '拜' in t and '拜托' not in t:
        return True
    return False

class Pipeline:
    """ffmpeg (resample 24000->44100, volume) -> aplay to BT speaker."""
    def __init__(self):
        self.ff = subprocess.Popen(
            ['ffmpeg', '-y', '-v', 'error', '-f', 's16le', '-ar', '24000', '-ac', '1',
             '-i', 'pipe:0', '-ar', '44100', '-ac', '1', '-af', 'volume=1.8',
             '-f', 's16le', 'pipe:1'],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.ap = subprocess.Popen(
            ['aplay', '-D', BT, '-f', 'S16_LE', '-r', '44100', '-c', '1'],
            stdin=self.ff.stdout, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.ff.stdout.close()
        # 300ms silence prefix so BT wake-up does not clip first syllable
        self.write(b'\x00' * (24000 * 2 * 3 // 10))

    def write(self, data):
        try:
            self.ff.stdin.write(data)
            self.ff.stdin.flush()
            return True
        except (BrokenPipeError, ValueError):
            return False

    def finish(self, cancel_event):
        try:
            self.ff.stdin.close()
        except Exception:
            pass
        while self.ap.poll() is None:
            if cancel_event.is_set():
                self.kill()
                return False
            time.sleep(0.05)
        return True

    def kill(self):
        for p in (self.ap, self.ff):
            try:
                if p.poll() is None:
                    p.terminate()
            except Exception:
                pass

def chat_stream(wav_bytes, cancel_event, holder):
    """Stream one chat turn. Returns (asr_text, status) with status in
    done | cancelled | fallback | empty | error."""
    person = person_now()
    log('chat person=', person)
    try:
        r = requests.post(SERVER + '/chat_stream',
                          files={'file': ('utt.wav', wav_bytes, 'audio/wav')},
                          data={'person': person}, stream=True, timeout=(3, 180))
    except Exception as e:
        log('server unreachable:', e)
        return '', 'fallback'
    if r.status_code == 400:
        log('empty ASR')
        return '', 'empty'
    if r.status_code != 200:
        log('server status', r.status_code)
        return '', 'fallback'
    from urllib.parse import unquote
    asr_text = unquote(r.headers.get('x-asr-text', ''))
    log('ASR:', asr_text)
    pipe = None
    buf = b''
    played = False
    try:
        for chunk in r.iter_content(8192):
            if cancel_event.is_set():
                r.close()
                if pipe:
                    pipe.kill()
                return asr_text, 'cancelled'
            if not chunk:
                continue
            buf += chunk
            if pipe is None and len(buf) >= JITTER_BYTES:
                pipe = Pipeline()
                holder['pipe'] = pipe
                pipe.write(buf)
                buf = b''
                played = True
                log('stream playback started')
            elif pipe is not None:
                if not pipe.write(chunk):
                    break
                buf = b''
        if pipe is None:
            # short reply: never reached jitter threshold
            pipe = Pipeline()
            holder['pipe'] = pipe
            pipe.write(buf)
            played = True
        ok = pipe.finish(cancel_event)
        return asr_text, ('done' if ok else 'cancelled')
    except Exception as e:
        log('stream error', e)
        if pipe:
            pipe.kill()
        return asr_text, ('done' if played else 'fallback')

def wav_bytes(samples):
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes(struct.pack('<%dh' % len(samples), *samples))
    return buf.getvalue()

class Recorder:
    def __init__(self, wait_timeout):
        self.wait_timeout = wait_timeout
        self.samples = []
        self.speech_started = False
        self.silence = 0.0
        self.start = time.time()
        self.done = False
        self.result = None

    def feed(self, arr):
        if self.done:
            return
        if time.time() - self.start < 1.5:
            return
        rms = float(np.sqrt(np.mean(arr.astype(np.float32) ** 2))) if len(arr) else 0
        self.samples.extend(arr.tolist())
        if rms > 700:
            self.speech_started = True
            self.silence = 0.0
        elif self.speech_started:
            self.silence += 0.1
            if self.silence >= 1.2:
                self._finish()
                return
        elapsed = time.time() - self.start
        if not self.speech_started and elapsed > self.wait_timeout:
            self.done = True
            self.result = None
        elif elapsed > self.wait_timeout + 20:
            self._finish()

    def _finish(self):
        self.done = True
        if self.speech_started and len(self.samples) >= 8000:
            self.result = wav_bytes(self.samples)
        else:
            self.result = None

def main_loop():
    kws = make_kws(0.25)
    kws_sens = make_kws(0.12)
    stream = kws.create_stream()
    stream_sens = kws_sens.create_stream()
    sens_active = False
    ext_check_at = 0
    ext_playing = False
    proc = open_input()
    log('listening for 洛洛 (streaming, barge-in, fallback)')

    state = 'idle'          # idle | ack | record | chat
    play_proc = None
    recorder = None
    turn = 0
    chat_q = queue.Queue()
    cancel_event = threading.Event()
    holder = {}
    cooldown_until = 0

    def feed_kws(arr):
        nonlocal stream, stream_sens, sens_active, ext_check_at, ext_playing
        now = time.time()
        if now >= ext_check_at:
            ext_playing = external_playing()
            ext_check_at = now + 1.0
        want_sens = state in ('ack', 'chat') or ext_playing
        if want_sens != sens_active:
            sens_active = want_sens
            if sens_active:
                stream_sens = kws_sens.create_stream()
            else:
                stream = kws.create_stream()
            log('kws mode:', 'sensitive(playback)' if sens_active else 'normal')
        if sens_active:
            stream_sens.accept_waveform(16000, arr)
            hit = None
            while kws_sens.is_ready(stream_sens):
                kws_sens.decode_stream(stream_sens)
                r = kws_sens.get_result(stream_sens)
                if r:
                    hit = r
            return hit
        stream.accept_waveform(16000, arr)
        hit = None
        while kws.is_ready(stream):
            kws.decode_stream(stream)
            r = kws.get_result(stream)
            if r:
                hit = r
        return hit

    def to_idle(reason):
        nonlocal state, stream, cooldown_until, play_proc
        log('back to wake listening:', reason)
        state = 'idle'
        play_proc = None
        stream = kws.create_stream()
        cooldown_until = time.time() + 2

    def start_record(wait):
        nonlocal state, recorder
        recorder = Recorder(wait)
        state = 'record'
        log('recording utterance (wait %ds)' % wait)
        subprocess.Popen(['aplay', '-D', BT, BEEP], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def on_wake(where):
        nonlocal state, play_proc, turn, stream, stream_sens
        log('WAKE detected during', where)
        stream = kws.create_stream()
        stream_sens = kws_sens.create_stream()
        if where == 'chat':
            cancel_event.set()
            pipe = holder.get('pipe')
            if pipe:
                pipe.kill()
            log('stream cancelled by wake word')
        killed = kill_playback(play_proc)
        play_proc = None
        if killed:
            log('playback interrupted by wake word')
        turn = 1
        if where == 'ack':
            start_record(6)
        else:
            play_proc = play_async(ACK)
            state = 'ack'

    while True:
        raw = proc.stdout.read(3200)
        if not raw:
            if proc.poll() is not None:
                log('input stream died, reopening')
                time.sleep(1)
                proc = open_input()
            time.sleep(0.05)
            continue
        arr16 = np.frombuffer(raw, dtype=np.int16)
        arr = arr16.astype(np.float32) / 32768.0

        # ack playback finished -> record
        if state == 'ack' and play_proc is not None and play_proc.poll() is not None:
            play_proc = None
            start_record(6)

        # chat turn finished
        if state == 'chat':
            try:
                asr_text, status = chat_q.get_nowait()
                log('chat turn status:', status)
                if status == 'done':
                    if is_exit(asr_text):
                        to_idle('user said goodbye')
                    else:
                        turn += 1
                        start_record(10)
                elif status == 'fallback':
                    play_proc = play_async(FALLBACK)
                    state = 'ack'  # reuse ack-wait; then record once more
                    log('playing offline fallback')
                elif status == 'empty':
                    start_record(6)
                else:  # cancelled / error: wake handler already moved state
                    if state == 'chat':
                        to_idle('chat ' + status)
            except queue.Empty:
                pass

        if state == 'record':
            recorder.feed(arr16)
            if recorder.done:
                if recorder.result:
                    utt = recorder.result
                    state = 'chat'
                    cancel_event.clear()
                    holder.clear()
                    log('utterance recorded, streaming chat (turn %d)' % turn)
                    def _chat():
                        try:
                            chat_q.put(chat_stream(utt, cancel_event, holder))
                        except Exception as e:
                            log('chat thread error', e)
                            chat_q.put(('', 'error'))
                    threading.Thread(target=_chat, daemon=True).start()
                else:
                    to_idle('no speech')
            continue

        if state == 'idle' and time.time() < cooldown_until:
            continue
        hit = feed_kws(arr)
        if hit:
            on_wake(state)

def load_test_audio(path):
    import soundfile as sf
    data, sr = sf.read(path, dtype='float32')
    if data.ndim > 1:
        data = data[:, 0]
    if sr != 16000:
        subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', path, '-ar', '16000', '-ac', '1', '/tmp/test16.wav'], check=True)
        data, sr = sf.read('/tmp/test16.wav', dtype='float32')
    return data

def test_file(path):
    data = load_test_audio(path)
    kws = make_kws()
    stream = kws.create_stream()
    wake_at = None
    step = 1600
    for i in range(0, len(data), step):
        stream.accept_waveform(16000, data[i:i + step])
        while kws.is_ready(stream):
            kws.decode_stream(stream)
            r = kws.get_result(stream)
            if r and wake_at is None:
                wake_at = i / 16000
                log('TEST WAKE at %.2fs result=%s' % (wake_at, r))
    log('test done wake_at=', wake_at)
    if wake_at is not None:
        utt = data[int(wake_at * 16000):]
        samples = (utt * 32767).astype(np.int16).tolist()
        t0 = time.time()
        asr_text, status = chat_stream(wav_bytes(samples), threading.Event(), {})
        log('TEST chat status=%s elapsed=%.2f asr=%s' % (status, time.time() - t0, asr_text))

def test_interrupt(wake_path, play_path):
    """Play a long wav, feed wake audio to KWS; verify playback stops."""
    data = load_test_audio(wake_path)
    proc_play = play_async(play_path)
    log('TEST-INTERRUPT playback started pid=%d' % proc_play.pid)
    time.sleep(2)
    assert proc_play.poll() is None, 'playback died before wake'
    kws = make_kws(0.12)
    stream = kws.create_stream()
    step = 1600
    wake_at = None
    for i in range(0, len(data), step):
        stream.accept_waveform(16000, data[i:i + step])
        while kws.is_ready(stream):
            kws.decode_stream(stream)
            r = kws.get_result(stream)
            if r and wake_at is None:
                wake_at = i / 16000
                log('TEST-INTERRUPT WAKE at %.2fs' % wake_at)
                kill_playback(proc_play)
        if wake_at is not None:
            break
        time.sleep(0.05)
    time.sleep(0.5)
    stopped = proc_play.poll() is not None
    log('TEST-INTERRUPT stopped=%s wake_at=%s' % (stopped, wake_at))
    log('TEST-INTERRUPT ' + ('OK' if (wake_at is not None and stopped) else 'FAIL'))

if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] == '--test':
        test_file(sys.argv[2])
    elif len(sys.argv) > 3 and sys.argv[1] == '--test-interrupt':
        test_interrupt(sys.argv[2], sys.argv[3])
    else:
        main_loop()
