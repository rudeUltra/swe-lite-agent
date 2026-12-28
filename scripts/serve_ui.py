"""Local web UI for fixing bugs with the agent (submit, watch, review, history).

    docker compose up -d                 # Postgres: workflow checkpoints + memory
    uv run python scripts/serve_ui.py    # then open http://127.0.0.1:8765

Same workflow as scripts/solve.py / review.py (they can be mixed: a review paused from the
CLI shows up in the UI and the other way round). Local only: binds to 127.0.0.1.
"""

from pathlib import Path
from typing import Annotated

import typer
import uvicorn

from ui.app import create_app, open_live_backend


def main(
    port: Annotated[int, typer.Option(help="Port on 127.0.0.1.")] = 8765,
    results: Path = Path("results"),
    configs: Path = Path("configs"),
) -> None:
    app = create_app(lambda: open_live_backend(results, configs), results)
    typer.secho(f"swe-lite UI: http://127.0.0.1:{port}", bold=True)
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    typer.run(main)
