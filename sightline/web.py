import json
from pathlib import Path

from fastapi import FastAPI, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .search import search

PAGE = Path(__file__).with_name("index.html")


def create_app(folder: str | Path) -> FastAPI:
    folder = Path(folder)
    app = FastAPI(title="sightline")

    @app.get("/")
    def page():
        return FileResponse(PAGE)

    @app.get("/api/results")
    def results():
        return json.loads((folder / "results.json").read_text())

    @app.get("/api/search")
    def find(q: str = Query(max_length=200)):
        return search(folder, q)

    app.mount("/files", StaticFiles(directory=folder))
    return app
