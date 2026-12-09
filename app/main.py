import asyncio
import logging
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.api.routes import converse, corpus
from app.core import catalog, jobs
from app.core.paths import STATIC_DIR
from app.rag.graph import build_agent_graph

# force=True 없으면 uvicorn이 이미 건 root 핸들러 때문에 조용히 무시된다.
logging.basicConfig(force=True)
logging.getLogger("app").setLevel(logging.DEBUG)


@asynccontextmanager
async def lifespan(app: FastAPI):
    catalog.sync_from_disk()
    app.state.agent = build_agent_graph()
    # 작업 큐 워커 1개. uvicorn 워커가 1개라는 전제이므로 큐를 읽는 곳은 여기뿐이다.
    jobs.recover_stale()
    worker = asyncio.create_task(jobs.worker_loop())
    try:
        yield
    finally:
        worker.cancel()
        with suppress(asyncio.CancelledError):
            await worker


app = FastAPI(title="Knowledge Gardener", lifespan=lifespan)
app.include_router(converse.router)
app.include_router(corpus.router)

app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
