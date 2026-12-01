import argparse
from pathlib import Path

import uvicorn

from server.app import CONFIG_DIR, create_app


def main() -> None:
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
    uvicorn.run(
        create_app(args.global_config, args.agent_config),
        host="127.0.0.1",
        port=args.port,
    )


if __name__ == "__main__":
    main()
