"""本地 Harness 工作区服务的命令行入口,通过 uvicorn 启动。"""

import argparse
from pathlib import Path

import uvicorn

from server.app import CONFIG_DIR, create_app


def main() -> None:
    """解析命令行参数并启动本地 Harness 服务。"""
    parser = argparse.ArgumentParser(description="Run the local Harness workspace.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--global-config",
        type=Path,
        help="Harness global YAML. Defaults to the offline demo.",
    )
    parser.add_argument(
        "--agent-config", type=Path, default=CONFIG_DIR / "assistant.yaml"
    )
    args = parser.parse_args()
    # global_config 缺省时保持 None,由 create_app 回退到内置的离线演示配置。
    uvicorn.run(
        create_app(args.global_config, args.agent_config),
        host="127.0.0.1",
        port=args.port,
    )


if __name__ == "__main__":
    main()
