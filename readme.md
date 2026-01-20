# 麦克风语音指令识别（Vosk）

本项目使用 Vosk 离线语音识别与 `sounddevice` 录音，实时监听麦克风输入，识别指定中文口令并在窗口中显示，同时将命令结果输出到队列供后续逻辑使用。

## 功能
- 实时识别中文口令并显示在窗口
- 识别到关键词后输出数字命令（当前示例为 1/2）
- 显示当前麦克风音量级别
- 支持中文字体渲染（Pillow 可选）

## 目录结构
```
.
├── L.py
├── model/
│   ├── vosk-model-small-cn-0.22/
│   └── vosk-model-small-cn-0.22.zip
└── readme.md
```

## 依赖
- Python 3.8+
- vosk
- sounddevice
- opencv-python
- numpy
- pillow（可选，用于更好地显示中文）

安装示例：
```bash
pip install vosk sounddevice opencv-python numpy pillow
```

Linux 下如果 `sounddevice` 报错，可能需要系统依赖：
```bash
sudo apt-get install libportaudio2
```

## 快速开始
1. 确认模型目录存在：`model/vosk-model-small-cn-0.22/`  
   如果只有 zip 包，请先解压到 `model/` 下。
2. 运行：
```bash
python L.py
```
3. 弹出窗口后开始说话，按 `q` 退出。

## 口令与输出
当前示例在 `L.py` 中定义了两条口令：
- “助力增加” -> 输出 `1`
- “助力减小” -> 输出 `2`

如需修改口令或输出值，调整 `handle_text()` 函数即可。

## 设备选择
脚本支持通过设备名提示或索引指定输入设备：
```python
INPUT_DEVICE_HINT = "hw:1,7"
INPUT_DEVICE_INDEX = 5
```
- 若设置了 `INPUT_DEVICE_INDEX`，会优先使用该索引
- 否则尝试匹配 `INPUT_DEVICE_HINT`
- 再否则使用系统默认输入设备

如需查看设备列表，可用：
```bash
python - <<'PY'
import sounddevice as sd
print(sd.query_devices())
PY
```

## 字体显示
脚本会在常见字体路径中查找中文字体；如果找不到或未安装 Pillow，中文可能显示为 `???`。  
可在 `FONT_PATHS` 中追加字体路径，或安装任意中文字体。
