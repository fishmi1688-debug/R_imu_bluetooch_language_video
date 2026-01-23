import json
import os
import queue
import threading
import urllib.error
import urllib.request

DEFAULT_COMMAND_MAP = {
    "增加": "1",
    "减小": "2",
}
DEFAULT_LANGUAGE_ENDPOINT_ENV = "LANG_MODEL_ENDPOINT"
VOSK_MODEL_PATH = "model/vosk-model-small-cn-0.22"
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))


def resolve_language_endpoint():
    return os.environ.get(DEFAULT_LANGUAGE_ENDPOINT_ENV)


def resolve_default_model_path():
    env_path = os.environ.get("VOSK_MODEL_PATH")
    if env_path:
        return env_path
    candidates = [
        os.path.join(ROOT_DIR, VOSK_MODEL_PATH),
        os.path.join(os.getcwd(), VOSK_MODEL_PATH),
    ]
    for path in candidates:
        if os.path.isdir(path):
            return path
    return None


def analyze_with_rules(text):
    normalized = text.replace(" ", "")
    intent = "unknown"
    keywords = []
    if "增加" in normalized or "增大" in normalized:
        intent = "increase"
        keywords.append("increase")
    if "减小" in normalized or "减少" in normalized:
        intent = "decrease"
        keywords.append("decrease")
    if "停止" in normalized:
        intent = "stop"
        keywords.append("stop")
    return {
        "intent": intent,
        "keywords": keywords,
        "text": text,
        "normalized": normalized,
    }


def call_language_model(text, endpoint=None, timeout=5.0):
    endpoint = endpoint or resolve_language_endpoint()
    if not endpoint:
        return analyze_with_rules(text)
    payload = json.dumps({"text": text}).encode("utf-8")
    request = urllib.request.Request(
        endpoint,
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
            if not body:
                return {"text": text, "response": ""}
            try:
                return json.loads(body)
            except json.JSONDecodeError:
                return {"text": text, "response": body}
    except (urllib.error.URLError, urllib.error.HTTPError) as exc:
        return {
            "text": text,
            "error": str(exc),
            "fallback": analyze_with_rules(text),
        }


def create_language_processor(
    analysis_callback=None,
    command_map=None,
    endpoint=None,
    queue_size=100,
):
    resolved_endpoint = endpoint or resolve_language_endpoint()

    def analyzer(text):
        return call_language_model(text, endpoint=resolved_endpoint)

    return LanguageProcessor(
        command_map=command_map,
        analyzer=analyzer,
        analysis_callback=analysis_callback,
        queue_size=queue_size,
    )


def print_language_event(event):
    if not event:
        return
    event_type = event.get("type")
    if event_type == "command":
        value = event.get("value", "")
        text = event.get("text", "")
        suffix = f" ({text})" if text else ""
        print(f"\n命令: {value}{suffix}")
        return
    if event_type == "analysis":
        result = event.get("result", {})
        intent = result.get("intent")
        keywords = result.get("keywords")
        if intent or keywords:
            print(f"\n语言分析: intent={intent} keywords={keywords}")
        else:
            print(f"\n语言分析: {json.dumps(result, ensure_ascii=False)}")


class LanguageProcessor:
    def __init__(
        self,
        command_map=None,
        analyzer=None,
        analysis_callback=None,
        queue_size=100,
    ):
        self.command_map = command_map or DEFAULT_COMMAND_MAP
        self.analyzer = analyzer or call_language_model
        self.analysis_callback = analysis_callback
        self.queue = queue.Queue(maxsize=queue_size)
        self.running = False
        self.worker = None
        self.last_sent = ""

    def start(self):
        if self.running:
            return
        self.running = True
        self.worker = threading.Thread(target=self._run, name="LanguageProcessor", daemon=True)
        self.worker.start()

    def stop(self):
        if not self.running:
            return
        self.running = False
        self.worker = None

    def handle_text(self, text, is_final=False):
        if not text:
            return False, None
        normalized = text.replace(" ", "")
        if normalized in self.command_map:
            value = self.command_map[normalized]
            if value != self.last_sent:
                self.last_sent = value
                return True, f"命令: {value}"
            return True, None
        if is_final:
            self._enqueue(text)
        return False, None

    def _enqueue(self, text):
        try:
            self.queue.put_nowait(text)
        except queue.Full:
            pass

    def _run(self):
        while self.running:
            try:
                text = self.queue.get(timeout=0.5)
            except queue.Empty:
                continue
            result = self.analyzer(text)
            if self.analysis_callback:
                self.analysis_callback({"type": "analysis", "text": text, "result": result})
