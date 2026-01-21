#!/usr/bin/env python3    sudo python3 bluetooth_receiver.py AC:86:D1:54:A4:A9 5
"""
经典蓝牙 (RFCOMM) IMU+音频 数据接收器 - PC端
使用经典蓝牙接收来自Android设备的原始IMU数据（加速度计+陀螺仪）和麦克风音频
数据格式:
- IMU: IMU,ax,ay,az,gx,gy,gz
- Audio: AUD,<base64 PCM>
- Audio config: AUDCFG,sampleRate,channels,sampleWidthBytes
"""

MODEL_PATH = "model/vosk-model-small-cn-0.22"

import sys
import os
import csv
import base64
import socket
import time
import wave
import json
import queue
import threading
from datetime import datetime

# 自定义 UUID (必须与Android端一致)
CUSTOM_UUID = "96f66030-50c9-11ee-be56-0242ac120002"

def resolve_model_path():
    env_path = os.environ.get("VOSK_MODEL_PATH")
    if env_path and os.path.isdir(env_path):
        return env_path
    candidates = [MODEL_PATH]
    if MODEL_PATH and not os.path.isabs(MODEL_PATH):
        candidates.append(os.path.join(os.path.dirname(__file__), MODEL_PATH))
        candidates.append(os.path.join(os.getcwd(), MODEL_PATH))
    for path in candidates:
        if path and os.path.isdir(path):
            return path
    return None

def map_command(text, last_sent):
    text_nospace = text.replace(" ", "")
    if text_nospace == "增加":
        value = "1"
    elif text_nospace == "减小":
        value = "2"
    else:
        return False, None, last_sent
    if value != last_sent:
        return True, value, value
    return False, None, last_sent

class BluetoothClassicReceiver:
    def __init__(self, save_to_file=True, model_path=None):
        self.save_to_file = save_to_file
        self.csv_file = None
        self.csv_writer = None
        self.csv_filename = None
        self.data_count = 0
        self.sock = None
        self.running = False
        self.first_data_received = False
        self.last_time = 0
        self.audio_file = None
        self.audio_filename = None
        self.audio_bytes_received = 0
        self.audio_sample_rate = 8000
        self.audio_channels = 1
        self.audio_sample_width = 2
        self.first_audio_received = False
        self.model_path = model_path or resolve_model_path()
        self.enable_analysis = self.model_path is not None
        self.audio_analyzer = None
        self.last_sent = ""
        
        if self.save_to_file:
            if not os.path.exists('imu_data'):
                os.makedirs('imu_data')
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            self.csv_filename = f'imu_data/bt_classic_imu_{timestamp}.csv'
            self.audio_filename = f'imu_data/bt_audio_{timestamp}.wav'
            print(f"数据将保存到: {self.csv_filename} (收到数据后创建)")
            print(f"音频将保存到: {self.audio_filename} (收到音频后创建)")
    
    def find_service_port(self, address):
        """查找服务对应的 RFCOMM 端口"""
        print(f"正在查询服务端口 (UUID: {CUSTOM_UUID})...")
        try:
            # 尝试使用 pybluez 查找服务
            import bluetooth
            services = bluetooth.find_service(address=address, uuid=CUSTOM_UUID)
            
            if len(services) > 0:
                match = services[0]
                port = match["port"]
                name = match["name"]
                host = match["host"]
                print(f"找到服务 '{name}' 在主机 {host} 的端口 {port}")
                return port
            else:
                print("未找到匹配的服务。")
                print("尝试使用默认端口 1 (可能失败)...")
                return 1
        except ImportError:
            print("警告: 未安装 pybluez 模块，无法自动查找端口。")
            print("将尝试默认端口 1。如果连接失败，请安装 pybluez: pip install pybluez")
            return 1
        except Exception as e:
            print(f"服务查询失败: {e}")
            return 1

    def connect(self, address, port=None):
        while True: # 外层循环：断线重连
            # 获取正确的端口
            current_port = port
            if current_port is None:
                current_port = self.find_service_port(address)
            
            print(f"正在连接到 {address} (端口 {current_port})...")
            
            connected = False
            self.sock = None
            
            # 内层循环：单次连接尝试
            while True:
                try:
                    # 优先使用原生 Socket 避免 PyBluez 占用 rfcomm 设备
                    self.sock = socket.socket(socket.AF_BLUETOOTH, socket.SOCK_STREAM, socket.BTPROTO_RFCOMM)
                    self.sock.settimeout(5)
                    self.sock.connect((address, current_port))
                    self.sock.settimeout(None)
                    connected = True
                    break
                except Exception:
                    # 回退尝试 PyBluez，部分环境需要
                    try:
                        import bluetooth
                        self.sock = bluetooth.BluetoothSocket(bluetooth.RFCOMM)
                        self.sock.settimeout(5)
                        self.sock.connect((address, current_port))
                        self.sock.settimeout(None)
                        connected = True
                        break
                    except Exception as e2:
                        if self.sock:
                            try: self.sock.close()
                            except: pass
                        self.sock = None
                        print(f"连接失败: {e2}。 3秒后重试...")
                        time.sleep(3)
                        continue

                except Exception as e:
                    print(f"连接失败: {e}。 3秒后重试...")
                    if self.sock:
                        try: self.sock.close()
                        except: pass
                    self.sock = None
                    time.sleep(3)
                    # 继续下一次循环尝试
            
            if connected:
                print("连接成功!")
                try:
                    self.sock.send(b"HELLO_FROM_PC\n")
                except:
                    pass
                
                self.running = True
                self.receive_loop() # 进入接收循环，直到断开
                
                print("连接已断开，准备重连...")
                time.sleep(2)
            
            # 如果 receive_loop 返回，说明连接断开了，外层循环会再次执行 connect

    def receive_loop(self):
        print("开始接收数据... (按 Ctrl+C 停止)")
        buffer = ""
        try:
            while self.running:
                data = self.sock.recv(1024).decode('utf-8', errors='ignore')
                if not data:
                    break
                
                buffer += data
                while '\n' in buffer:
                    line, buffer = buffer.split('\n', 1)
                    if not line.strip(): continue
                    
                    parsed = self.parse_line(line)
                    if not parsed:
                        continue

                    kind, payload = parsed
                    if kind == "imu":
                        if not self.first_data_received:
                            self.first_data_received = True
                            if self.save_to_file:
                                self.create_csv_file()
                        
                        self.data_count += 1
                        self.display_data(payload)
                        if self.save_to_file:
                            self.save_data(payload)
                    elif kind == "audio_config":
                        self.update_audio_config(*payload)
                    elif kind == "audio":
                        self.handle_audio_chunk(payload)
                        if not self.first_audio_received:
                            self.first_audio_received = True
                            if self.save_to_file:
                                self.create_audio_file()
                        if self.save_to_file:
                            self.save_audio_data(payload)
                            
        except KeyboardInterrupt:
            print("\n用户停止")
        except Exception as e:
            print(f"\n连接断开: {e}")
        finally:
            self.close()

    def close(self):
        self.running = False
        if self.sock:
            self.sock.close()
        if self.csv_file:
            self.csv_file.close()
            print(f"\n已保存 {self.data_count} 条数据")
        if self.audio_file:
            self.audio_file.close()
            print(f"\n已保存音频 {self.audio_bytes_received} 字节")
        if self.audio_analyzer:
            self.audio_analyzer.stop()

    def parse_line(self, line):
        line = line.strip()
        if not line:
            return None

        if line.startswith("AUDCFG,"):
            parts = line.split(',')
            if len(parts) >= 4:
                try:
                    sample_rate = int(parts[1])
                    channels = int(parts[2])
                    sample_width = int(parts[3])
                except ValueError:
                    return None
                return ("audio_config", (sample_rate, channels, sample_width))
            return None

        if line.startswith("AUD,"):
            payload = line[4:]
            if not payload:
                return None
            try:
                return ("audio", base64.b64decode(payload))
            except Exception:
                return None

        if line.startswith("IMU,"):
            line = line[4:]

        imu_data = self.parse_imu_data(line)
        if imu_data:
            return ("imu", imu_data)
        return None

    def parse_imu_data(self, line):
        try:
            parts = line.strip().split(',')
            if len(parts) == 6:
                return {
                    'timestamp': datetime.now().strftime('%H:%M:%S.%f')[:-3],
                    'accelX': float(parts[0]),
                    'accelY': float(parts[1]),
                    'accelZ': float(parts[2]),
                    'gyroX': float(parts[3]),
                    'gyroY': float(parts[4]),
                    'gyroZ': float(parts[5])
                }
            return None
        except ValueError:
            return None

    def update_audio_config(self, sample_rate, channels, sample_width):
        if self.audio_file:
            print("音频文件已创建，忽略新的音频配置")
            return
        if self.audio_analyzer and self.audio_analyzer.sample_rate != sample_rate:
            print("音频采样率变化，重启识别器")
            self.audio_analyzer.stop()
            self.audio_analyzer = None
        self.audio_sample_rate = sample_rate
        self.audio_channels = channels
        self.audio_sample_width = sample_width
        print(f"收到音频配置: {sample_rate}Hz, {channels}ch, {sample_width * 8}bit")
        self.ensure_audio_analyzer()

    def create_csv_file(self):
        try:
            self.csv_file = open(self.csv_filename, 'w', newline='')
            self.csv_writer = csv.writer(self.csv_file)
            headers = ['Timestamp', 'AccelX', 'AccelY', 'AccelZ', 'GyroX', 'GyroY', 'GyroZ']
            self.csv_writer.writerow(headers)
            print(f"CSV文件已创建: {self.csv_filename}")
        except Exception as e:
            print(f"创建CSV文件失败: {e}")

    def create_audio_file(self):
        try:
            self.audio_file = wave.open(self.audio_filename, 'wb')
            self.audio_file.setnchannels(self.audio_channels)
            self.audio_file.setsampwidth(self.audio_sample_width)
            self.audio_file.setframerate(self.audio_sample_rate)
            print(f"音频文件已创建: {self.audio_filename}")
        except Exception as e:
            print(f"创建音频文件失败: {e}")

    def save_data(self, data):
        if self.csv_writer:
            try:
                row = [
                    data['timestamp'],
                    data['accelX'], data['accelY'], data['accelZ'],
                    data['gyroX'], data['gyroY'], data['gyroZ']
                ]
                self.csv_writer.writerow(row)
                self.csv_file.flush()
            except Exception as e:
                print(f"写入数据失败: {e}")

    def save_audio_data(self, data):
        if self.audio_file:
            try:
                self.audio_file.writeframes(data)
                self.audio_bytes_received += len(data)
            except Exception as e:
                print(f"写入音频失败: {e}")

    def handle_audio_chunk(self, data):
        if self.enable_analysis:
            self.ensure_audio_analyzer()
            if self.audio_analyzer:
                self.audio_analyzer.enqueue(data)

    def ensure_audio_analyzer(self):
        if self.audio_analyzer or not self.enable_analysis:
            return
        if not self.model_path:
            print("未配置模型路径，跳过音频分析")
            self.enable_analysis = False
            return
        self.audio_analyzer = AudioAnalyzer(
            model_path=self.model_path,
            sample_rate=self.audio_sample_rate,
            on_result=self.on_audio_result,
            on_partial=self.on_audio_partial,
        )
        if not self.audio_analyzer.start():
            self.audio_analyzer = None
            self.enable_analysis = False

    def on_audio_result(self, text):
        if not text:
            return
        matched = self.process_recognized_text(text, is_final=True)
        if not matched:
            print(f"\n识别结果: {text}")

    def on_audio_partial(self, text):
        if not text:
            return
        matched = self.process_recognized_text(text, is_final=False)
        if not matched:
            print(f"\n识别中: {text}")

    def process_recognized_text(self, text, is_final):
        matched, value, new_last_sent = map_command(text, self.last_sent)
        if matched:
            self.last_sent = new_last_sent
            print(f"\n命令: {value}")
            return True
        return False

    def display_data(self, data):
        current_time = time.time()
        if current_time - self.last_time >= 0.1:  # 限制刷新率，避免刷屏太快
            self.last_time = current_time
            print(f"\r[{data['timestamp']}] "
                  f"Acc: {data['accelX']:.2f}, {data['accelY']:.2f}, {data['accelZ']:.2f} | "
                  f"Gyro: {data['gyroX']:.2f}, {data['gyroY']:.2f}, {data['gyroZ']:.2f}", end="")
            sys.stdout.flush()

class AudioAnalyzer:
    def __init__(self, model_path, sample_rate, on_result=None, on_partial=None):
        self.model_path = model_path
        self.sample_rate = sample_rate
        self.on_result = on_result
        self.on_partial = on_partial
        self.queue = queue.Queue(maxsize=200)
        self.running = False
        self.worker = None
        self.recognizer = None
        self._last_partial = ""
        self._last_partial_ts = 0.0

    def start(self):
        if self.running:
            return True
        try:
            from vosk import Model, KaldiRecognizer
        except Exception as e:
            print(f"导入 vosk 失败: {e}")
            return False
        if not os.path.isdir(self.model_path):
            print(f"模型路径不存在: {self.model_path}")
            return False
        try:
            model = Model(self.model_path)
            self.recognizer = KaldiRecognizer(model, self.sample_rate)
        except Exception as e:
            print(f"加载模型失败: {e}")
            return False
        self.running = True
        self.worker = threading.Thread(target=self._run, name="AudioAnalyzer", daemon=True)
        self.worker.start()
        print(f"音频分析已启动: {self.model_path} @ {self.sample_rate}Hz")
        return True

    def stop(self):
        if not self.running:
            return
        self.running = False
        self.worker = None
        self.recognizer = None

    def enqueue(self, data):
        if not self.running:
            return
        try:
            self.queue.put_nowait(data)
        except queue.Full:
            pass

    def _run(self):
        while self.running:
            try:
                data = self.queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                if self.recognizer.AcceptWaveform(data):
                    result = json.loads(self.recognizer.Result())
                    text = result.get("text", "").strip()
                    if text and self.on_result:
                        self.on_result(text)
                else:
                    result = json.loads(self.recognizer.PartialResult())
                    partial = result.get("partial", "").strip()
                    if partial and self._should_emit_partial(partial) and self.on_partial:
                        self.on_partial(partial)
            except Exception:
                continue

    def _should_emit_partial(self, partial):
        now = time.time()
        if partial == self._last_partial and (now - self._last_partial_ts) < 0.5:
            return False
        self._last_partial = partial
        self._last_partial_ts = now
        return True

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python3 bluetooth_receiver.py <MAC地址> [端口]")
        print("示例: python3 bluetooth_receiver.py AC:86:D1:54:A4:A9 5")
        sys.exit(1)
    
    address = sys.argv[1]
    port = int(sys.argv[2]) if len(sys.argv) > 2 else None
    
    receiver = BluetoothClassicReceiver()
    if not receiver.enable_analysis:
        print("未找到模型路径，音频识别已关闭。请设置 MODEL_PATH 或 VOSK_MODEL_PATH。")
    else:
        print(f"使用模型路径: {receiver.model_path}")
    receiver.connect(address, port)
