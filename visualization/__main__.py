"""本机任务一可视化服务，提供内置页面、独立仿真会话和只读增量样本。"""
import argparse
from functools import partial
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from math import isfinite
from pathlib import Path
import secrets
from threading import Lock
from urllib.parse import urlsplit

from evaluation.scenario import validate_wafer_count
from scenarios.amec import AMECDataset
from scenarios.amec_catalog import AMECCatalog
from scenarios.catalog import DEFAULT_ROOT, EXTRA_V2_ROOT, PM_ROOT, PM_V2_ROOT, DatasetCatalog
from .onnx_policy import runtime_available
from .session import Session
from .strategies import DEMO, MODEL_DIR, build_strategies

STATIC = Path(__file__).with_name("static")
FILES = {"/": ("index.html", "text/html"), "/style.css": ("style.css", "text/css"),
         **{"/" + name + ".js": (name + ".js", "text/javascript")
            for name in ("app", "tool", "reports", "dataset")}}


class Dashboard:
    def __init__(self, factory, *, start=0, label="默认批次", policy=DEMO, strategies=None,
                 catalog=None, pm_catalog=None, seed=0, wafer_count=None, custom_config=None):
        self.factory = factory
        self.start, self.label, self.default_policy = start, label, policy
        self.strategies = build_strategies() if strategies is None else strategies
        self.catalog = DatasetCatalog() if catalog is None else catalog
        self.pm_catalog = pm_catalog
        self.wafer_count, self.custom_config = wafer_count, custom_config
        self.seed = seed
        self.sessions = {}
        self.lock = Lock()

    def request(self, body):
        if not isinstance(body, dict):
            raise ValueError("请求格式无效")
        op = body.get("op")
        cursor = body.get("cursor", 0)
        if op == "dataset":
            data = self.catalog.summary()
            if self.wafer_count is not None:
                data["default_wafer_count"] = self.wafer_count
            if self.pm_catalog is not None:
                data["pm_available"] = True
            return data
        if op == "sample":
            return self.catalog.detail(body.get("id"))
        if op == "open":
            key = secrets.token_urlsafe(24)
            if "wafer_count" in body:
                if "sample" in body or "pm" in body:
                    raise ValueError("自定义批次不能同时指定数据样本或 PM 故障版")
                count = validate_wafer_count(body["wafer_count"])
                session = Session(config=self.custom_config, wafer_count=count, seed=self.seed)
                label, start = f"自定义批次 · {count} 片", 0
            elif "sample" in body:
                # 只接受清单编号。输入 JSON 和配置路径均不由浏览器指定。
                sample = self.catalog.detail(body["sample"])
                if body.get("pm") is True:
                    # 仅在后端装配配对计划。预览、下载和起始帧沿用无故障输入。
                    if self.pm_catalog is None:
                        raise ValueError("未安装配对 PM 故障包")
                    paired = self.pm_catalog.detail(body["sample"])
                    case = paired["scenario"]
                    if (paired["config"] != sample["config"] or
                            ("original_sha256" in paired and paired["original_sha256"] != sample.get("sha256")) or
                            list(case["recipes"].items()) != list(sample["scenario"]["recipes"].items()) or
                            list(case["batch"].items()) != list(sample["scenario"]["batch"].items())):
                        raise ValueError("PM 场景与所选生产输入不匹配")
                    sample = paired
                if isinstance(self.catalog, AMECCatalog):
                    config = self.catalog.device(body["sample"])
                else:
                    config = Path(__file__).resolve().parents[1] / sample["config"]
                    if not config.is_file():
                        raise ValueError("缺少配套的 V5.3 设备配置，请先在仓库根目录解压交接包")
                session = Session(sample["scenario"], config=config, seed=self.seed)
                label, start = sample["id"], 0
            else:
                session = self.factory()
                label, start = self.label, self.start
            session.policy_id = self.default_policy
            session.policy = self.strategies[self.default_policy].load()
            if start:
                session.advance(start, limit=10000)
            with self.lock:
                if len(self.sessions) >= 16:
                    self.sessions.pop(next(iter(self.sessions)))
                self.sessions[key] = (session, Lock())
            return dict(session.frame(), session=key, label=label, seed=session.seed,
                        wafer_count=len(session.case["batch"]),
                        strategies=[s.describe(k) for k, s in self.strategies.items()],
                        onnx_available=runtime_available())
        key = body.get("session")
        with self.lock:
            if not isinstance(key, str) or key not in self.sessions:
                raise ValueError("会话已过期，请刷新页面")
            session, lock = self.sessions.pop(key)
            self.sessions[key] = (session, lock)
        with lock:
            if type(cursor) is not int or not 0 <= cursor <= len(session.logs):
                raise ValueError("日志游标无效")
            if op == "policy":
                policy_id = body.get("policy")
                if not isinstance(policy_id, str) or policy_id not in self.strategies:
                    raise ValueError("请选择已注册的调度算法")
                if policy_id != session.policy_id:
                    # 先加载并校验，失败时旧环境、故障、游标和当前算法均不变。
                    callback = self.strategies[policy_id].load()
                    session.reset()
                    session.policy, session.policy_id = callback, policy_id
                cursor = 0
            elif op == "step":
                session.advance()
            elif op == "play":
                if body.get("seconds") is None:
                    raise ValueError("播放时长不能为空")
                session.advance(body["seconds"], limit=64)
            elif op == "fast":
                session.advance(limit=100)
            elif op == "fault":
                session.fault(body["pm"], body["failed"])
            elif op == "configure":
                session.configure(body["pm"], body["times"])
                cursor = 0
            elif op in ("reset", "restore"):
                session.reset(session.original if op == "restore" else None)
                cursor = 0
            elif op != "read":
                raise ValueError("未知操作")
            return session.frame(cursor)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, content, mime="application/json", status=200):
        if mime == "application/json":
            content = json.dumps(content, ensure_ascii=False, allow_nan=False,
                                 separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                         "frame-ancestors 'none'; base-uri 'none'; object-src 'none'")
        if len(content) > 4096 and "gzip" in self.headers.get("Accept-Encoding", ""):
            content = gzip.compress(content, compresslevel=1)
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        item = FILES.get(urlsplit(self.path).path)
        if item is None:
            return self.send_error(404)
        name, mime = item
        self._send((STATIC / name).read_bytes(), mime)

    def do_POST(self):
        host = self.headers.get("Host")
        port = self.server.server_port
        if (self.path != "/api" or host not in (f"127.0.0.1:{port}", f"localhost:{port}")
                or self.headers.get("Origin") not in (None, f"http://{host}")
                or self.headers.get_content_type() != "application/json"):
            return self.send_error(403)
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 65536:
                raise ValueError("请求长度无效")
            result = self.server.dashboard.request(json.loads(self.rfile.read(length)))
        except (ValueError, KeyError, TypeError, OverflowError, RuntimeError) as exc:
            return self._send({"error": str(exc)}, status=400)
        self._send(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--scenario", type=Path, help="任务一版本 1 场景文件")
    parser.add_argument("--dataset", type=Path, help="只读增量包目录或 AMEC 独立 JSON 场景目录")
    parser.add_argument("--pm-dataset", type=Path, help="与增量场景同编号的独立 PM 故障包")
    parser.add_argument("--pm-v2", action="store_true", help="使用 V2 四划分增量包和配对的单、双 PM 故障包")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--wafer-count", type=int, help="自定义 1 至 50 片，同时预填数据集筛选。指定场景时只核对片数")
    parser.add_argument("--policy", action="append", default=[], help="可信模块:回调，可重复，首个为默认策略")
    parser.add_argument("--onnx", action="append", default=[], type=Path, help="注册本地 ONNX 候选打分模型，可重复")
    parser.add_argument("--start", type=float, help="从第几秒开始展示，0 为初始帧")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.pm_v2:
        if args.dataset or args.pm_dataset:
            parser.error("--pm-v2 已指定两个数据目录，请勿与 --dataset 或 --pm-dataset 合用")
        args.dataset, args.pm_dataset = EXTRA_V2_ROOT, PM_V2_ROOT
    elif args.dataset is None:
        args.dataset = DEFAULT_ROOT
    try:
        strategies = build_strategies(args.policy, args.onnx, model_dir=MODEL_DIR)
    except ValueError as exc:
        parser.error(str(exc))
    policy = args.policy[0] if args.policy else DEMO
    demo = not args.scenario and args.config is None and args.wafer_count is None and policy == DEMO
    start = args.start if args.start is not None else (980 if demo else 0)
    if not isfinite(start) or start < 0:
        parser.error("展示起点应为非负的有限秒数")
    factory = partial(Session, args.scenario, config=args.config, seed=args.seed, wafer_count=args.wafer_count)
    try:
        factory()  # 在监听端口之前校验配置和场景
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    label = args.scenario.stem if args.scenario else "默认批次"
    if not args.scenario and args.wafer_count is not None:
        label = f"自定义批次 · {args.wafer_count} 片"
    pm_catalog = None
    if AMECDataset.has_manifest(args.dataset):
        if args.pm_dataset is not None:
            parser.error("AMEC 独立包已包含 PM 配对，不能同时指定 --pm-dataset")
        catalog = AMECCatalog(args.dataset)
        pm_catalog = AMECCatalog(catalog.dataset, pm_faults=True)
    else:
        catalog = DatasetCatalog(args.dataset)
        if args.pm_dataset is not None or (args.dataset == DEFAULT_ROOT and (PM_ROOT / "manifest.csv").is_file()):
            pm_catalog = DatasetCatalog(args.pm_dataset or PM_ROOT, pm_faults=True)
            if not pm_catalog.summary()["available"]:
                parser.error("无法读取 PM 故障包清单，请检查 --pm-dataset")
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.dashboard = Dashboard(factory, start=start, label=label, policy=policy, strategies=strategies,
                                     catalog=catalog, pm_catalog=pm_catalog, seed=args.seed,
                                     wafer_count=args.wafer_count, custom_config=args.config)
        print(f"晶圆调度仿真   http://127.0.0.1:{server.server_port}/   Ctrl+C 停止服务", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
