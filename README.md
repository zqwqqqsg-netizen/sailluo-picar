# 赛罗奥特曼 · 机器人小车代码备份

树莓派 4B 麦克纳姆轮 AI 视觉小车「赛罗奥特曼」的代码备份（私有仓库）。

## 架构

- **小车（171.19.1.65，Raspberry Pi OS Lite）**
  - `car/face2.py`：人脸跟踪与识别（YuNet + SFace），云台跟随，识别到家人打招呼；直播流 :8081
  - `car/voicebot.py`：语音对话客户端——「洛洛」唤醒（sherpa-onnx KWS）、VAD 断句、流式播放、可打断、服务器不可达时本地兜底语音
  - `car/dashboard.py`：后台监控页 :8090（服务状态、对话记录、蓝牙设备、操作按钮）
  - `car/drive.py`：四轮驱动（右后轮待外加 TB6612 修复，标定未完成）
  - `car/enroll*.py`：人脸录入脚本（照片放小车 ~/faces-<name>/ 后运行）
  - `car/btkeep.sh`：蓝牙音箱保活
- **5070 PC（171.19.1.242）语音大脑**
  - `server/server.py`：SenseVoice ASR → Ollama qwen3:14b → CosyVoice2 四川话男声（流式 /chat_stream，首音约 2.5–3.1s）；按人分存对话记忆与提示模式
- **systemd/**：小车四个服务单元 + BlueALSA HFP 配置

## 认识的人

主人（owner）、郑亦（zhengyi）、外婆（waipo）、郑亦妈妈（mama）。每人有专属招呼语音与对话模式。

## 未包含（只在小车/本地保存）

- 人脸特征库 embeddings.npz 与家人照片（生物特征，不进仓库）
- 对话记忆 memory.json、问候/兜底 wav 音频（可由 /tts 重新生成）
- 任何密码、密钥、令牌

## 恢复要点

小车 Python 环境：~/cvenv（opencv 4.10 + sherpa-onnx）。模型文件 yunet.onnx / sface.onnx / kws/ 在小车 ~/ 下，未随仓库备份（可重新下载）。服务端依赖 Ollama（qwen3:14b）与 CosyVoice2，路径 D:\damoxing\。
