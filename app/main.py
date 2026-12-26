import asyncio
import logging
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.api.routes import converse, corpus
from app.core import catalog, index, jobs
from app.core.paths import STATIC_DIR
from app.rag.chain import build_embeddings
from app.rag.graph import build_agent_graph

# force=True 없으면 uvicorn이 이미 건 root 핸들러 때문에 조용히 무시된다.
logging.basicConfig(force=True)
logging.getLogger("app").setLevel(logging.DEBUG)


@asynccontextmanager
async def lifespan(app: FastAPI):
    catalog.sync_from_disk(catalog.DEFAULT_USER_ID)
    # 디스크에 있는 자료로 활성 리비전을 맞춘다. 리비전이 아직 없으면 여기서 r1이 만들어지고,
    # 자료가 바뀐 게 없으면 아무것도 하지 않는다.
    index.ensure_revision(catalog.DEFAULT_USER_ID, build_embeddings())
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


class NoCacheStaticFiles(StaticFiles):
    """화면 파일은 매번 변경 여부를 확인(ETag)하게 한다 — 헤더가 없으면 브라우저가 옛 app.js를 휴리스틱으로 계속 쓴다."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


app = FastAPI(title="Knowledge Gardener", lifespan=lifespan)
app.include_router(converse.router)
app.include_router(corpus.router)

app.mount("/", NoCacheStaticFiles(directory=str(STATIC_DIR), html=True), name="static")
