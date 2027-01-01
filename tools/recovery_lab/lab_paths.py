"""运行脚本时同时支持 DES 子模块和复制到 AMEC 根目录的工具文件夹。"""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if HERE.parent.name == "tools" and (HERE.parents[1] / "rl_adapter").is_dir():
    DES = HERE.parents[1]
    ROOT = DES.parents[1] if DES.parent.name == "DES" else Path.cwd()
else:
    ROOT = HERE.parent
    DES = ROOT / "DES/cluster-tool-scheduling"

sys.path.insert(0, str(DES))


def use_amec():
    if not (ROOT / "AMEC/common/paths.py").is_file() or not (ROOT / "DES/cluster-tool-scheduling").is_dir():
        raise RuntimeError("需要完整的 AMEC 项目及其 DES 子模块，请参阅 tools/recovery_lab/README.md")
    if (ROOT / "DES/cluster-tool-scheduling").resolve() != DES:
        raise RuntimeError("请从 AMEC 内的 DES 子模块启动，避免混用两套仿真器")
    sys.path.insert(0, str(ROOT))
    from AMEC.common.paths import use_des

    use_des()
