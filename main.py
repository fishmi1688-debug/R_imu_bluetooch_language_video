#!/usr/bin/env python3
import argparse
import threading

from bluetooth.bluetooth_receiver import BluetoothClassicReceiver, DisplayManager
from Language.language_processor import create_language_processor, print_language_event
from video.image_segmenter import derive_seg_output_dir, start_image_segmenter


class RealtimeBluetoothReceiver(BluetoothClassicReceiver):
    def __init__(
        self,
        language_processor=None,
        image_segmenter=None,
        seg_output_dir=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.language_processor = language_processor
        self.image_segmenter = image_segmenter
        if seg_output_dir:
            self.seg_output_dir = seg_output_dir
        elif self.image_segmenter and self.image_segmenter.output_dir:
            self.seg_output_dir = self.image_segmenter.output_dir
        else:
            self.seg_output_dir = derive_seg_output_dir(self.image_dir)
        if self.image_segmenter:
            self.image_segmenter.set_output_dir(self.seg_output_dir)

    def on_audio_result(self, text):
        self._handle_text(text, is_final=True)

    def on_audio_partial(self, text):
        self._handle_text(text, is_final=False)

    def _handle_text(self, text, is_final):
        if not text:
            return
        matched = False
        response = None
        if self.language_processor:
            matched, response = self.language_processor.handle_text(text, is_final=is_final)
        if response:
            print(f"\n{response}")
        display_matched = False
        if self.display:
            display_matched = self.display.handle_text(text, is_final=is_final)
        matched = matched or display_matched
        if not matched:
            label = "识别结果" if is_final else "识别中"
            print(f"\n{label}: {text}")

    def receive_loop(self):
        print("开始接收数据... (按 Ctrl+C 停止)")
        buffer = ""
        try:
            while self.running and not self.stop_requested:
                data = self.sock.recv(1024).decode("utf-8", errors="ignore")
                if not data:
                    break

                buffer += data
                while "\n" in buffer:
                    line, buffer = buffer.split("\n", 1)
                    if not line.strip():
                        continue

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
                    elif kind == "image":
                        self.handle_image_payload(payload)
        except KeyboardInterrupt:
            print("\n用户停止")
        except Exception as exc:
            print(f"\n连接断开: {exc}")
        finally:
            self.close()

    def handle_image_payload(self, payload):
        if payload is None:
            return
        if self.save_to_file:
            super().save_image_data(payload)
            frame_id = self.image_count
        else:
            self.image_count += 1
            frame_id = self.image_count
        if self.image_segmenter:
            self.image_segmenter.enqueue(payload, frame_id=frame_id)


def main():
    parser = argparse.ArgumentParser(description="蓝牙 IMU+音频+图像 实时处理")
    parser.add_argument("address", help="设备 MAC 地址")
    parser.add_argument("port", nargs="?", type=int, help="RFCOMM 端口 (可选)")
    parser.add_argument("--model-path", default=None, help="Vosk 模型路径 (默认自动寻找)")
    parser.add_argument("--no-analyze", action="store_true", help="禁用语音识别")
    parser.add_argument("--ui", dest="ui", action="store_true", help="启用实时识别窗口")
    parser.add_argument("--no-ui", dest="ui", action="store_false", help="禁用实时识别窗口")
    parser.set_defaults(ui=False)
    parser.add_argument("--seg-model", default=None, help="分割模型路径 (默认自动寻找)")
    parser.add_argument("--no-seg", action="store_true", help="禁用图像分割")
    parser.add_argument("--seg-output", default=None, help="分割结果输出目录")
    parser.add_argument("--no-seg-save", action="store_true", help="不保存分割结果")
    args = parser.parse_args()

    enable_analysis = None if not args.no_analyze else False

    display = DisplayManager() if args.ui else None
    if display and not display.prepare():
        display = None

    language_processor = create_language_processor(analysis_callback=print_language_event)
    language_processor.start()

    image_segmenter = None
    if not args.no_seg:
        image_segmenter = start_image_segmenter(
            model_path=args.seg_model,
            output_dir=args.seg_output,
            save_outputs=not args.no_seg_save,
        )

    receiver = RealtimeBluetoothReceiver(
        enable_analysis=enable_analysis,
        model_path=args.model_path,
        display=display,
        language_processor=language_processor,
        image_segmenter=image_segmenter,
        seg_output_dir=args.seg_output,
    )

    try:
        if display:
            connect_thread = threading.Thread(
                target=receiver.connect,
                args=(args.address, args.port),
                daemon=True,
            )
            connect_thread.start()
            display.run_loop()
        else:
            receiver.connect(args.address, args.port)
    finally:
        receiver.stop()
        if image_segmenter:
            image_segmenter.stop()
        language_processor.stop()


if __name__ == "__main__":
    main()
