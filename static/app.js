const transcript = document.getElementById("transcript");
const transcriptInner = document.getElementById("transcript-inner");
const emptyState = document.getElementById("empty-state");
const examples = document.getElementById("examples");
const chatAsideGuideSection = document.getElementById("chat-aside-guide-section");
const composer = document.getElementById("composer");
const input = document.getElementById("message");
const submitBtn = document.getElementById("submit-btn");
const announcer = document.getElementById("announcer");
const corpusTag = document.getElementById("corpus-tag");

marked.setOptions({ breaks: true, gfm: true });

const THREAD_KEY = "kaia:thread_id";
let docChatHistory = [];

// 모드는 사용자가 입구 버튼으로 고른다 — 서버도 화면도 추측하지 않는다.
let mode = null;            // "qa" | "recall"
let lastQuestion = "";      // 질의응답 답 끝의 "내 말로 설명해보기"가 쓰는 마지막 질문
let inSession = false;
const sessionBar = document.getElementById("session-bar");
const sessionBarLabel = document.getElementById("session-bar-label");
const entrances = document.getElementById("entrances");
const MODE_PLACEHOLDER = { recall: "오늘 RoPE 배웠어 — 뭘 공부했는지 말해줘", qa: "자료에 대해 질문하기" };

function setMode(next) {
  mode = next;
  input.placeholder = MODE_PLACEHOLDER[next] || input.placeholder;
  input.focus();
}

function renderSession(session) {
  inSession = Boolean(session);
  sessionBar.hidden = !inSession;
  // 세션 중에는 입구를 숨긴다 — 남는 건 새 채팅 버튼뿐
  entrances.hidden = inSession;
  if (inSession) {
    examples.hidden = true;
    sessionBarLabel.textContent = `🌱 세션 중 · ${session.topic} (${session.index}/${session.total})`;
    input.placeholder = "내 말로 설명해보세요";
  } else if (mode) {
    input.placeholder = MODE_PLACEHOLDER[mode];
  }
}

function randomId() {
  if (typeof crypto.randomUUID === "function") return crypto.randomUUID();
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  const hex = [...bytes].map((b) => b.toString(16).padStart(2, "0")).join("");
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}

// 화면은 늘 빈 채팅으로 열린다(대화를 다시 그리지 않는다). 그러니 서버 쪽 세션도 새로 시작한다 —
// 예전 thread_id를 이으면 화면에 없는 옛 질문에 답하게 된다.
let threadId = randomId();
localStorage.setItem(THREAD_KEY, threadId);

function escapeHtml(str) {
  return str.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

// CommonMark: closing ** right after punctuation with no space before Hangul isn't
// treated as a closer — add one to work around it.
function fixEmphasisSpacing(text) {
  return text.replace(/([)\]"'”’])\*\*(?=[가-힣])/g, "$1** ");
}

function formatDocDate(isoString) {
  const date = new Date(isoString);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleDateString("ko-KR", { year: "numeric", month: "2-digit", day: "2-digit" });
}

function formatRelativeTime(isoString) {
  const date = new Date(isoString);
  if (Number.isNaN(date.getTime())) return "";
  const diffMs = Date.now() - date.getTime();
  const diffMin = Math.floor(diffMs / 60000);
  if (diffMin < 1) return "방금";
  if (diffMin < 60) return `${diffMin}분 전`;
  const diffHour = Math.floor(diffMin / 60);
  if (diffHour < 24) return `${diffHour}시간 전`;
  const diffDay = Math.floor(diffHour / 24);
  if (diffDay === 1) return "어제";
  if (diffDay < 7) return `${diffDay}일 전`;
  return formatDocDate(isoString);
}

function markRecallBlocks(container) {
  const isHeading = (el) => /^H[1-4]$/.test(el.tagName);
  Array.from(container.children).forEach((el) => {
    if (el.parentElement !== container) return; // already swept into an earlier wrapper
    if (!el.textContent.trim().startsWith("🌱")) return;

    const group = [el];
    if (isHeading(el)) {
      let next = el.nextElementSibling;
      while (next && next.tagName !== "HR" && !isHeading(next)) {
        group.push(next);
        next = next.nextElementSibling;
      }
    }

    const wrapper = document.createElement("div");
    wrapper.className = "recall-block";
    el.before(wrapper);
    group.forEach((node) => wrapper.appendChild(node));
  });
}

function renderMarkdownInto(container, rawText) {
  const mathTokens = [];
  const protectedText = fixEmphasisSpacing(rawText).replace(/\$\$[\s\S]+?\$\$|\$[^\n$]+?\$/g, (match) => {
    mathTokens.push(match);
    return `@@MATH${mathTokens.length - 1}@@`;
  });

  let html = DOMPurify.sanitize(marked.parse(protectedText));
  html = html.replace(/@@MATH(\d+)@@/g, (_, i) => escapeHtml(mathTokens[Number(i)]));

  container.innerHTML = html;
  markRecallBlocks(container);

  if (window.renderMathInElement) {
    renderMathInElement(container, {
      delimiters: [
        { left: "$$", right: "$$", display: true },
        { left: "$", right: "$", display: false },
      ],
      throwOnError: false,
    });
  }
}

// writer's TOC items are plain numbered text, not links — wire clicks to scroll to
// the matching heading.
function wireTocLinks(container) {
  const headings = Array.from(container.querySelectorAll("h1, h2, h3, h4, h5, h6"));
  if (headings.length === 0) return;

  const slugCounts = new Map();
  const labelOf = (text) => text.trim().replace(/^\d+(?:\.\d+)*\.?\s*/, "").toLowerCase();
  // li.textContent includes nested <ol> text too, so a parent item with children
  // never matched — strip nested lists first.
  const ownLabel = (li) => {
    const clone = li.cloneNode(true);
    clone.querySelectorAll("ol, ul").forEach((nested) => nested.remove());
    return labelOf(clone.textContent);
  };

  const headingByLabel = new Map();
  headings.forEach((h) => {
    const base = h.textContent.trim().toLowerCase().replace(/[^\p{L}\p{N}]+/gu, "-").replace(/^-+|-+$/g, "") || "section";
    const n = (slugCounts.get(base) || 0) + 1;
    slugCounts.set(base, n);
    h.id = n === 1 ? base : `${base}-${n}`;
    const label = labelOf(h.textContent);
    if (!headingByLabel.has(label)) headingByLabel.set(label, h);
  });

  headings.forEach((tocHeading) => {
    if (!/^(목차|table of contents)/i.test(tocHeading.textContent.trim())) return;
    let list = tocHeading.nextElementSibling;
    while (list && !["OL", "UL"].includes(list.tagName)) {
      if (/^H[1-6]$/.test(list.tagName)) return;
      list = list.nextElementSibling;
    }
    if (!list) return;
    list.querySelectorAll("li").forEach((li) => {
      const target = headingByLabel.get(ownLabel(li));
      if (!target) return;
      li.classList.add("toc-link");
      li.addEventListener("click", (e) => {
        // prevents a child click's scroll target from being overwritten by the
        // parent li's own handler
        e.stopPropagation();
        target.scrollIntoView({ behavior: "smooth", block: "start" });
      });
    });
  });
}

// sidebar quick-nav, independent of writer's own inline "목차" section (if any) —
// works for any document with headings, not just writer notes with that convention.
// returns whether there was enough structure to show a 목차 tab at all.
function renderReaderToc(nav, contentEl) {
  const headings = Array.from(contentEl.querySelectorAll("h1, h2, h3, h4, h5, h6"))
    .filter((h) => h.id); // wireTocLinks already stamped ids on every real heading

  nav.innerHTML = "";
  if (headings.length < 2) return false;

  const baseLevel = Math.min(...headings.map((h) => Number(h.tagName[1])));
  headings.forEach((h) => {
    const depth = Number(h.tagName[1]) - baseLevel;
    const item = document.createElement("button");
    item.type = "button";
    item.className = "reader-toc-item";
    item.style.setProperty("--depth", Math.min(depth, 3));
    item.textContent = h.textContent.trim();
    item.addEventListener("click", () => h.scrollIntoView({ behavior: "smooth", block: "start" }));
    nav.appendChild(item);
  });
  return true;
}

// 레일 탭과 같은 아이콘 세트 — 문서 안의 질문 진입점도 같은 글리프를 쓴다(이모지 혼용 방지)
const ICON_CHAT = `<svg class="ui-icon" viewBox="0 0 20 20" fill="none" aria-hidden="true">
  <path d="M3.5 5.5a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v6a2 2 0 0 1-2 2H8l-3 3v-3h-.5a2 2 0 0 1-2-2v-6Z"
    stroke="currentColor" stroke-width="1.4" stroke-linejoin="round" />
</svg>`;
const ICON_TOC = `<svg class="ui-icon" viewBox="0 0 20 20" fill="none" aria-hidden="true">
  <path d="M4 5.5h12M4 10h12M4 14.5h8" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" />
</svg>`;

// 목차가 길어도 채팅이 밀려 내려가지 않도록, 목차/채팅을 같은 자리에서 전환하는 탭으로 묶는다.
function wireReaderPanelTabs(root, hasToc) {
  const tocTabBtn = root.querySelector("#reader-tab-toc");
  const chatTabBtn = root.querySelector("#reader-tab-chat");
  const tocPane = root.querySelector("#reader-toc");
  const chatPane = root.querySelector("#reader-chat-mount");

  function activate(tab) {
    const showToc = tab === "toc";
    tocTabBtn.setAttribute("aria-selected", String(showToc));
    chatTabBtn.setAttribute("aria-selected", String(!showToc));
    tocPane.hidden = !showToc;
    chatPane.hidden = showToc;
  }

  tocTabBtn.hidden = !hasToc;
  tocTabBtn.addEventListener("click", () => activate("toc"));
  chatTabBtn.addEventListener("click", () => activate("chat"));
  activate(hasToc ? "toc" : "chat");

  return activate;
}

function pickSample(list, n) {
  if (list.length <= n) return list;
  const step = list.length / n;
  return Array.from({ length: n }, (_, i) => list[Math.floor(i * step)]);
}

async function loadCorpus() {
  try {
    const [corpusRes, docsRes] = await Promise.all([fetch("/corpus"), fetch("/documents")]);

    if (docsRes.ok) {
      const docs = await docsRes.json();
      if (docs.length > 0) {
        corpusTag.textContent = `${docs.length}개 문서`;
        corpusTag.hidden = false;
      }
    }

    if (!corpusRes.ok) return;
    const { topics } = await corpusRes.json();

    pickSample(topics, 3).forEach((topic) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip-example";
      btn.textContent = `오늘 ${topic} 배웠어`;
      examples.appendChild(btn);
    });
    if (topics.length > 0) examples.hidden = false;
  } catch (err) {
    // corpus info is supplementary — a failed fetch shouldn't break the chat
  }
}

const railTabs = Array.from(document.querySelectorAll(".rail-tab"));
const tabDocuments = document.getElementById("tab-documents");
const railIndicator = document.getElementById("rail-indicator");
const panels = {
  chat: document.getElementById("panel-chat"),
  documents: document.getElementById("panel-documents"),
};

function activatePanel(name) {
  railTabs.forEach((tab) => {
    const isActive = tab.dataset.panel === name;
    tab.setAttribute("aria-selected", String(isActive));
    tab.tabIndex = isActive ? 0 : -1;
    if (isActive) moveRailIndicatorTo(tab);
  });
  Object.entries(panels).forEach(([key, el]) => {
    el.hidden = key !== name;
  });
  if (name === "documents") ensureDocumentsLoaded().catch(() => {});
  history.replaceState(null, "", name === "chat" ? "#" : "#docs");
}

// 레일 탭이 문서 서랍의 스위치도 겸한다: 문서로 들어가면 열리고, 채팅으로 나오면 닫히고,
// 이미 켜져 있는 탭을 다시 누르면 토글된다. (서랍만 따로 닫으러 문서 탭에 되돌아갈 일이 없도록)
function selectPanel(tab) {
  const name = tab.dataset.panel;
  const wasActive = tab.getAttribute("aria-selected") === "true";
  activatePanel(name);
  setDocFlyoutOpen(wasActive ? !docFlyoutOpen : name === "documents");
}

railTabs.forEach((tab, i) => {
  tab.addEventListener("click", () => selectPanel(tab));
  tab.addEventListener("keydown", (e) => {
    if (!["ArrowDown", "ArrowUp"].includes(e.key)) return;
    e.preventDefault();
    const dir = e.key === "ArrowDown" ? 1 : -1;
    const next = railTabs[(i + dir + railTabs.length) % railTabs.length];
    next.focus();
    selectPanel(next);
  });
});

function makeSpring({ damping = 1, response = 0.32 } = {}) {
  const angularFreq = (2 * Math.PI) / response;
  const stiffness = angularFreq * angularFreq;
  const dampingCoef = 2 * damping * Math.sqrt(stiffness);
  let value = 0;
  let velocity = 0;
  let target = 0;
  return {
    reset(v) {
      value = v;
      velocity = 0;
      target = v;
    },
    set(t) {
      target = t;
    },
    step(dt) {
      const force = -stiffness * (value - target) - dampingCoef * velocity;
      velocity += force * dt;
      value += velocity * dt;
      return value;
    },
    get value() {
      return value;
    },
    settled() {
      return Math.abs(target - value) < 0.5 && Math.abs(velocity) < 0.5;
    },
  };
}

const railSpring = makeSpring();
let railAnimHandle = null;
let railAxis = "y";
const railMobileQuery = window.matchMedia("(max-width: 40rem)");

function railTargetFor(tab) {
  if (!tab) return 0;
  return railAxis === "y"
    ? tab.offsetTop + tab.offsetHeight / 2 - railIndicator.offsetHeight / 2
    : tab.offsetLeft + tab.offsetWidth / 2 - railIndicator.offsetWidth / 2;
}

function paintRailIndicator(v) {
  railIndicator.style.transform = railAxis === "y" ? `translateY(${v}px)` : `translateX(${v}px)`;
}

function runRailSpring() {
  if (railAnimHandle != null) return;
  let last = performance.now();
  const frame = (now) => {
    const dt = Math.min((now - last) / 1000, 1 / 30);
    last = now;
    paintRailIndicator(railSpring.step(dt));
    railAnimHandle = railSpring.settled() ? null : requestAnimationFrame(frame);
  };
  railAnimHandle = requestAnimationFrame(frame);
}

const prefersReducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

function moveRailIndicatorTo(tab) {
  const target = railTargetFor(tab);
  if (prefersReducedMotion.matches) {
    railSpring.reset(target);
    paintRailIndicator(target);
    return;
  }
  railSpring.set(target);
  runRailSpring();
}

// axis flips (vertical <-> horizontal) snap instead of springing — animating
// across the jump would look like a diagonal glitch
function snapRailIndicator() {
  railAxis = railMobileQuery.matches ? "x" : "y";
  railIndicator.classList.toggle("rail-indicator--horizontal", railAxis === "x");
  const active = railTabs.find((t) => t.getAttribute("aria-selected") === "true") || railTabs[0];
  const target = railTargetFor(active);
  railSpring.reset(target);
  paintRailIndicator(target);
}

window.addEventListener("resize", snapRailIndicator);
railMobileQuery.addEventListener("change", snapRailIndicator);
snapRailIndicator();
if (document.fonts && document.fonts.ready) document.fonts.ready.then(snapRailIndicator);

const docListEl = document.getElementById("doc-list");
const docReaderEmpty = document.getElementById("doc-reader-empty");
const docReaderBody = document.getElementById("doc-reader-body");
const docReaderScroll = document.getElementById("doc-reader");
const docCountTag = document.getElementById("doc-count-tag");
const docFolderTabs = document.getElementById("doc-folder-tabs");
const tagFilterPill = document.getElementById("tag-filter-pill");
const tagFilterLabel = document.getElementById("tag-filter-label");

const docFlyout = document.getElementById("doc-flyout");
// 문서 전환마다 doc-reader-body가 통째로 다시 그려지므로, 이 채팅 DOM은 index.html에 한 번만
// 존재하고 openDocument()가 매번 목차/채팅 탭 슬롯으로 옮겨 붙인다 — 그래서 아래 리스너들은
// 문서를 몇 번을 열어도 다시 바인딩할 필요가 없다.
const readerChat = document.getElementById("reader-chat");
const docChatReset = document.getElementById("doc-chat-reset");
const docChatThread = document.getElementById("doc-chat-thread");
const docChatForm = document.getElementById("doc-chat-form");
const docChatInput = document.getElementById("doc-chat-input");
let currentDocId = null;
// 문서를 넘겨봐도 접힘 상태가 유지되도록 모듈 스코프에 둔다 — aside 자체는 문서마다
// 다시 그려지므로(docReaderBody.innerHTML), 매번 이 상태를 다시 적용해준다.
let readerAsideCollapsed = false;

function applyReaderAsideState(root) {
  const layout = root.querySelector(".doc-reader-layout");
  const toggle = root.querySelector("#reader-aside-toggle");
  layout.classList.toggle("is-aside-collapsed", readerAsideCollapsed);
  toggle.setAttribute("aria-expanded", String(!readerAsideCollapsed));
}

function appendDocChatPending() {
  const bubble = document.createElement("div");
  bubble.className = "doc-chat-bubble doc-chat-bubble-assistant doc-chat-bubble-pending";
  bubble.innerHTML = `<span class="typing-dots" aria-hidden="true"><span></span><span></span><span></span></span>`;
  docChatThread.appendChild(bubble);
  docChatThread.scrollTop = docChatThread.scrollHeight;
  return bubble;
}

function appendDocChatBubble(role, text) {
  const bubble = document.createElement("div");
  bubble.className = `doc-chat-bubble doc-chat-bubble-${role}`;
  if (role === "assistant") {
    renderMarkdownInto(bubble, text);
  } else {
    bubble.textContent = text;
  }
  docChatThread.appendChild(bubble);
  docChatThread.scrollTop = docChatThread.scrollHeight;
}

// 클릭으로만 열고 닫는다 — 이전엔 호버로도 잠깐 열리는 "peek" 상태가 겹쳐 있어서
// 클릭 토글 기대와 어긋났다. 상태를 하나로 단순화.
let docFlyoutOpen = false;

function syncDocFlyout() {
  docFlyout.classList.toggle("is-open", docFlyoutOpen);
  tabDocuments.classList.toggle("is-pinned", docFlyoutOpen);
}

function setDocFlyoutOpen(open) {
  docFlyoutOpen = open;
  syncDocFlyout();
}

function closeDocFlyout() {
  setDocFlyoutOpen(false);
}

// same document, fresh context — history/thread only, no navigation
docChatReset.addEventListener("click", () => {
  docChatHistory = [];
  docChatThread.innerHTML = "";
  docChatInput.focus();
});

let docChatPending = false;

docChatForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (docChatPending) return;
  const question = docChatInput.value.trim();
  if (!question || !currentDocId) return;
  docChatPending = true;
  docChatInput.value = "";
  docChatInput.disabled = true;
  docChatReset.disabled = true;
  appendDocChatBubble("user", question);
  const historyForRequest = docChatHistory;
  docChatHistory = [...docChatHistory, { role: "user", content: question }];

  const pending = appendDocChatPending();
  try {
    const res = await fetch(`/documents/${encodeURIComponent(currentDocId)}/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, history: historyForRequest }),
    });
    pending.remove();
    if (!res.ok) throw new Error("failed to get answer");
    const data = await res.json();
    appendDocChatBubble("assistant", data.answer);
    docChatHistory = [...docChatHistory, { role: "assistant", content: data.answer }];
  } catch (err) {
    pending.remove();
    appendDocChatBubble("error", "답변을 가져오지 못했어요. 다시 시도해주세요.");
  } finally {
    docChatPending = false;
    docChatInput.disabled = false;
    docChatReset.disabled = false;
    docChatInput.focus();
  }
});

// doc_type comes straight from the storage path — "processed" isn't always CS231n
// (any file through scripts/preprocess.py lands there), so don't hardcode a label.
const DOC_TYPE_LABELS = { dailynote: "데일리노트", weeklynote: "위클리노트", til: "TIL", processed: "코퍼스" };

// writer.py's frontmatter fields, by note type — real data written at save time,
// not something guessed by scanning the rendered markdown body.
const NOTE_META_CHIP_FIELDS = { related_concepts: "연결 개념", topics: "이번 주 주제", keywords: "키워드" };

// first non-empty chip field on the card, capped so a 16-concept weeklynote
// doesn't blow up card height
function cardPreviewChips(frontmatter, max = 3) {
  if (!frontmatter) return [];
  for (const field of Object.keys(NOTE_META_CHIP_FIELDS)) {
    const values = frontmatter[field];
    if (Array.isArray(values) && values.length > 0) return values.slice(0, max);
  }
  return [];
}

const chatAsideRecentSection = document.getElementById("chat-aside-recent-section");
const chatAsideToday = document.getElementById("chat-aside-today");
const chatAsideList = document.getElementById("chat-aside-list");
const chatAsideSeedlingSection = document.getElementById("chat-aside-seedling-section");
const chatAsideSeedlingList = document.getElementById("chat-aside-seedling-list");

function makeChatAsideItem(title, meta, onClick) {
  const item = document.createElement("button");
  item.type = "button";
  item.className = "chat-aside-item";
  item.innerHTML = `
    <span class="chat-aside-item-title"></span>
    <span class="chat-aside-item-meta"></span>
  `;
  item.querySelector(".chat-aside-item-title").textContent = title;
  item.querySelector(".chat-aside-item-meta").textContent = meta;
  item.addEventListener("click", onClick);
  return item;
}

// writer.py가 세션 저장 시점에 dailynote frontmatter에 적어 둔 seedlings만 쓴다 — 노트
// 본문을 다시 스캔해서 추정하지 않는다. 이 필드가 생기기 전에 저장된 노트에는 없다.
function renderSeedlingSidebar(docs) {
  const entries = [];
  docs.forEach((doc) => {
    const seedlings = doc.frontmatter && Array.isArray(doc.frontmatter.seedlings) ? doc.frontmatter.seedlings : [];
    seedlings.forEach((topic) => entries.push({ topic, doc }));
  });
  entries.sort((a, b) => new Date(b.doc.created_at) - new Date(a.doc.created_at));
  const recent = entries.slice(0, 4);

  if (recent.length === 0) {
    chatAsideSeedlingSection.hidden = true;
    return;
  }
  chatAsideSeedlingList.innerHTML = "";
  recent.forEach(({ topic, doc }) => {
    const meta = `${doc.title} · ${formatRelativeTime(doc.created_at)}`;
    chatAsideSeedlingList.appendChild(makeChatAsideItem(topic, meta, () => goToDocument(doc.id)));
  });
  chatAsideSeedlingSection.hidden = false;
}

// 실제 저장된 문서만 보여준다 — 스트릭이나 점수 같은 지어낸 지표는 없다.
// "이렇게 써보세요" 박스는 데이터와 무관하게 항상 보이므로 aside 전체는 안 숨기고,
// 데이터 의존적인 두 섹션만 각자 내용이 있을 때만 켠다.
function renderHomeSidebar(docs) {
  if (!docs.length) {
    chatAsideRecentSection.hidden = true;
    renderSeedlingSidebar(docs);
    return;
  }
  const today = new Date().toISOString().slice(0, 10);
  const todayCount = docs.filter((d) => d.created_at.startsWith(today)).length;
  chatAsideToday.hidden = todayCount === 0;
  if (todayCount > 0) chatAsideToday.textContent = `오늘 ${todayCount}건 저장`;

  const recent = [...docs]
    .sort((a, b) => new Date(b.created_at) - new Date(a.created_at))
    .slice(0, 4);

  chatAsideList.innerHTML = "";
  recent.forEach((doc) => {
    const meta = `${DOC_TYPE_LABELS[doc.doc_type] || doc.doc_type} · ${formatRelativeTime(doc.created_at)}`;
    chatAsideList.appendChild(makeChatAsideItem(doc.title, meta, () => goToDocument(doc.id)));
  });
  chatAsideRecentSection.hidden = false;

  renderSeedlingSidebar(docs);
}

function renderNoteMeta(container, frontmatter) {
  if (!frontmatter) {
    container.hidden = true;
    return;
  }
  const parts = [];
  for (const [field, label] of Object.entries(NOTE_META_CHIP_FIELDS)) {
    const values = frontmatter[field];
    if (!Array.isArray(values) || values.length === 0) continue;
    const chips = values.map((v) => `<span class="note-meta-chip">${escapeHtml(String(v))}</span>`).join("");
    parts.push(`<div class="note-meta-row"><span class="note-meta-label">${label}</span>${chips}</div>`);
  }
  if (typeof frontmatter.actionplan === "string" && frontmatter.actionplan.trim()) {
    parts.push(`
      <div class="note-meta-row note-meta-action">
        <span class="note-meta-label">다음 행동</span>
        <span class="note-meta-action-text"></span>
      </div>
    `);
  }
  container.hidden = parts.length === 0;
  container.innerHTML = parts.join("");
  const actionText = container.querySelector(".note-meta-action-text");
  if (actionText) actionText.textContent = frontmatter.actionplan.trim();
}

let documentsPromise = null;
let allDocuments = [];
let activeDocType = null;
let activeTag = null;
let activeQuery = "";
let searchDebounce = null;
let searchRequestId = 0;

function docListSkeleton(count = 4) {
  return Array.from({ length: count })
    .map(
      () => `
      <div class="skeleton-card" aria-hidden="true">
        <div class="skeleton-line w-60"></div>
        <div class="skeleton-line w-90"></div>
        <div class="skeleton-line w-40"></div>
      </div>`
    )
    .join("");
}

function ensureDocumentsLoaded() {
  if (documentsPromise) return documentsPromise;
  docListEl.innerHTML = docListSkeleton();
  documentsPromise = fetch("/documents")
    .then((res) => {
      if (!res.ok) throw new Error("failed to load documents");
      return res.json();
    })
    .then((docs) => {
      allDocuments = docs;
      renderFolderTabs();
      applyFilters();
      return docs;
    })
    .catch((err) => {
      docListEl.innerHTML = `<p class="doc-list-status status-error">문서를 불러오지 못했습니다.</p>`;
      documentsPromise = null;
      throw err;
    });
  return documentsPromise;
}

// 자료를 넣거나 지운 뒤 · 색인이 끝나길 기다리는 동안 목록을 다시 불러온다
let indexPollTimer = null;
async function refreshDocuments() {
  clearTimeout(indexPollTimer);
  try {
    const res = await fetch("/documents");
    if (!res.ok) return;
    allDocuments = await res.json();
    documentsPromise = Promise.resolve(allDocuments);
    renderFolderTabs();
    applyFilters();
    if (currentDocId) markActiveDocCard(currentDocId);
    if (allDocuments.length > 0) {
      corpusTag.textContent = `${allDocuments.length}개 문서`;
      corpusTag.hidden = false;
    }
    // 색인 중인 자료가 있으면 끝날 때까지 2초마다 다시 본다
    if (allDocuments.some((d) => d.indexed === false)) indexPollTimer = setTimeout(refreshDocuments, 2000);
  } catch {
    /* 다음 갱신 때 다시 시도 */
  }
}

function sourceLabel(doc) {
  if (doc.origin_url) {
    try { return new URL(doc.origin_url).hostname; } catch { return doc.origin_url; }
  }
  return doc.original_name || "";
}

function renderFolderTabs() {
  const types = [...new Set(allDocuments.map((d) => d.doc_type))];
  docFolderTabs.innerHTML = "";
  const makeTab = (value, label) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "folder-tab";
    btn.textContent = label;
    btn.setAttribute("aria-selected", String(activeDocType === value));
    btn.addEventListener("click", () => {
      clearSearch();
      activeDocType = value;
      renderFolderTabs();
      applyFilters();
    });
    docFolderTabs.appendChild(btn);
  };
  makeTab(null, "전체");
  types.forEach((t) => makeTab(t, DOC_TYPE_LABELS[t] || t));
}

// search and folder/tag browsing are mutually exclusive modes
function applyFilters() {
  if (activeQuery) {
    runDocSearch(activeQuery);
    return;
  }
  const filtered = allDocuments.filter((d) => {
    if (activeDocType && d.doc_type !== activeDocType) return false;
    if (activeTag && !d.tags.includes(activeTag)) return false;
    return true;
  });
  renderDocList(filtered);
  docCountTag.textContent = `${filtered.length}개 문서`;
}

function renderTagFilterPill() {
  if (!activeTag) {
    tagFilterPill.hidden = true;
    return;
  }
  tagFilterLabel.textContent = `#${activeTag}`;
  tagFilterPill.hidden = false;
}

// resets the folder filter to "전체" so the document being read doesn't
// disappear from the list
function setTagFilter(tag) {
  clearSearch();
  activeTag = tag;
  activeDocType = null;
  renderFolderTabs();
  renderTagFilterPill();
  applyFilters();
}

function clearTagFilter() {
  activeTag = null;
  renderTagFilterPill();
  applyFilters();
}

tagFilterPill.addEventListener("click", clearTagFilter);

function renderDocList(docs) {
  docListEl.innerHTML = "";
  if (docs.length === 0) {
    docListEl.innerHTML = `<p class="doc-list-status">이 폴더에는 문서가 없습니다.</p>`;
    return;
  }
  docs.forEach((doc, i) => {
    const card = document.createElement("button");
    card.type = "button";
    card.className = "doc-card";
    card.dataset.docId = doc.id;
    card.setAttribute("aria-current", "false");
    card.style.setProperty("--i", Math.min(i, 10));
    card.innerHTML = `
      <div class="doc-card-row">
        <p class="doc-card-title"></p>
        <p class="doc-card-meta"></p>
      </div>
      <p class="doc-card-excerpt"></p>
      <div class="doc-card-meta-chips"></div>
      <div class="doc-card-tags"></div>
    `;
    card.querySelector(".doc-card-title").textContent = doc.title;
    card.querySelector(".doc-card-excerpt").textContent = doc.excerpt;
    card.querySelector(".doc-card-meta").textContent = formatDocDate(doc.created_at);
    const metaChipsEl = card.querySelector(".doc-card-meta-chips");
    cardPreviewChips(doc.frontmatter).forEach((label) => {
      const chip = document.createElement("span");
      chip.className = "note-meta-chip";
      chip.textContent = label;
      metaChipsEl.appendChild(chip);
    });
    const label = sourceLabel(doc);
    if (label) {
      const chip = document.createElement("span");
      chip.className = "note-meta-chip";
      chip.textContent = label;
      metaChipsEl.appendChild(chip);
    }
    if (doc.indexed === false) {
      const chip = document.createElement("span");
      chip.className = "note-meta-chip source-indexing-chip";
      chip.textContent = "색인 중";
      metaChipsEl.appendChild(chip);
    }
    const tagsEl = card.querySelector(".doc-card-tags");
    doc.tags.forEach((tag) => {
      const chip = document.createElement("span");
      chip.className = "tag-chip";
      chip.textContent = tag;
      tagsEl.appendChild(chip);
    });
    card.addEventListener("click", () => goToDocument(doc.id));
    docListEl.appendChild(card);
  });
}

function syncDocTagsCache(docId, tags) {
  const cached = allDocuments.find((d) => d.id === docId);
  if (cached) cached.tags = tags;
  applyFilters(); // clears the active-card highlight, so re-mark it right after
  markActiveDocCard(docId);
}

function renderReaderTags(docId, tags, newTag) {
  const listEl = docReaderBody.querySelector("#reader-tag-list");
  listEl.innerHTML = "";
  tags.forEach((tag) => {
    const chip = document.createElement("span");
    chip.className = "tag-chip tag-chip--removable";
    if (tag === activeTag) chip.classList.add("is-active-filter");
    if (tag === newTag) chip.classList.add("is-new");
    chip.innerHTML = `<button type="button" class="tag-chip-label"></button><button type="button" class="tag-chip-remove" aria-label="${tag} 태그 삭제">×</button>`;
    chip.querySelector(".tag-chip-label").textContent = tag;
    chip.querySelector(".tag-chip-label").setAttribute(
      "aria-label",
      `${tag} 태그가 달린 문서만 보기`
    );
    chip.querySelector(".tag-chip-label").addEventListener("click", () => {
      if (tag === activeTag) clearTagFilter();
      else setTagFilter(tag);
      renderReaderTags(docId, tags);
    });
    chip.querySelector(".tag-chip-remove").addEventListener("click", async () => {
      const res = await fetch(`/documents/${encodeURIComponent(docId)}/tags/${encodeURIComponent(tag)}`, {
        method: "DELETE",
      });
      if (res.ok) {
        const updated = await res.json();
        if (tag === activeTag) clearTagFilter();
        renderReaderTags(docId, updated);
        syncDocTagsCache(docId, updated);
      }
    });
    listEl.appendChild(chip);
  });
}

function markActiveDocCard(docId) {
  Array.from(docListEl.children).forEach((card) => {
    if (!card.dataset) return;
    card.setAttribute("aria-current", String(card.dataset.docId === docId));
  });
}

function docReaderSkeleton() {
  return `
    <div class="skeleton-card skeleton-card--plain" aria-hidden="true">
      <div class="skeleton-line w-40"></div>
      <div class="skeleton-line w-90"></div>
      <div class="skeleton-line w-90"></div>
      <div class="skeleton-line w-60"></div>
    </div>`;
}

async function openDocument(docId, scrollQuery) {
  markActiveDocCard(docId);
  closeDocFlyout();
  docReaderEmpty.hidden = true;
  docReaderBody.hidden = false;
  docReaderBody.innerHTML = docReaderSkeleton();

  try {
    const res = await fetch(`/documents/${encodeURIComponent(docId)}`);
    if (!res.ok) throw new Error("failed to load document");
    const doc = await res.json();

    docReaderBody.innerHTML = `
      <div class="doc-reader-layout">
        <article class="doc-reader-main">
          <header class="doc-reader-head">
            <div class="doc-reader-head-main">
              <p class="doc-reader-eyebrow"></p>
              <h2 class="doc-reader-title"></h2>
            </div>
            <button type="button" class="reader-aside-toggle" id="reader-aside-toggle" aria-expanded="true"
              title="문서 정보·목차·채팅 패널 접기/펼치기">
              <svg viewBox="0 0 20 20" width="16" height="16" aria-hidden="true">
                <rect x="2.5" y="4" width="15" height="12" rx="1.5" fill="none" stroke="currentColor" stroke-width="1.4" />
                <rect x="12.5" y="4" width="5" height="12" fill="currentColor" />
              </svg>
              <span class="sr-only">패널 접기/펼치기</span>
            </button>
            <button type="button" class="doc-chat-open-trigger" id="doc-chat-open-trigger">${ICON_CHAT}이 문서에 질문</button>
          </header>
          <div class="agent-text doc-reader-content"></div>
        </article>
        <aside class="doc-reader-aside">
          <div class="reader-info-card">
            <p class="reader-info-title">문서 정보</p>
            <dl class="reader-info-list">
              <div class="reader-info-row"><dt>유형</dt><dd id="reader-info-type"></dd></div>
              <div class="reader-info-row"><dt>작성일</dt><dd id="reader-info-date"></dd></div>
              <div class="reader-info-row" id="reader-info-origin-row" hidden><dt>출처</dt><dd id="reader-info-origin"></dd></div>
            </dl>
            <div class="doc-reader-tags">
              <div class="tag-chip-list" id="reader-tag-list"></div>
              <form class="tag-add-form" id="tag-add-form">
                <button type="button" class="tag-add-chip" id="tag-add-trigger">+ 태그</button>
                <input type="text" id="tag-add-input" class="tag-add-input" placeholder="태그 이름" maxlength="30" autocomplete="off" hidden />
              </form>
            </div>
            <div class="note-meta" id="note-meta" hidden></div>
            <div class="source-delete" id="source-delete" hidden>
              <button type="button" class="source-delete-trigger" id="source-delete-trigger">자료 삭제</button>
              <div class="source-delete-confirm" id="source-delete-confirm" hidden>
                <p>원본과 변환본이 지워지고 검색에서도 빠져요.</p>
                <button type="button" class="source-btn source-btn--danger" id="source-delete-yes">지우기</button>
                <button type="button" class="source-btn" id="source-delete-no">취소</button>
              </div>
            </div>
          </div>
          <div class="reader-info-card reader-panel-card">
            <div class="reader-panel-tabs" role="tablist">
              <button type="button" class="reader-panel-tab" id="reader-tab-toc" role="tab">${ICON_TOC}목차</button>
              <button type="button" class="reader-panel-tab" id="reader-tab-chat" role="tab">${ICON_CHAT}질문</button>
            </div>
            <div class="reader-panel-body">
              <nav class="reader-toc" id="reader-toc" role="tabpanel"></nav>
              <div class="reader-chat-mount" id="reader-chat-mount" role="tabpanel" hidden></div>
            </div>
          </div>
        </aside>
      </div>
    `;
    docReaderBody.querySelector(".doc-reader-title").textContent = doc.title;
    docReaderBody.querySelector(".doc-reader-eyebrow").textContent =
      `${DOC_TYPE_LABELS[doc.doc_type] || doc.doc_type} · ${formatDocDate(doc.created_at)}`;
    docReaderBody.querySelector("#reader-info-type").textContent = DOC_TYPE_LABELS[doc.doc_type] || doc.doc_type;
    docReaderBody.querySelector("#reader-info-date").textContent = formatDocDate(doc.created_at);
    wireSourceInfo(doc);
    const contentEl = docReaderBody.querySelector(".doc-reader-content");
    renderMarkdownInto(contentEl, doc.content);
    wireTocLinks(contentEl);
    const hasToc = renderReaderToc(docReaderBody.querySelector("#reader-toc"), contentEl);
    renderReaderTags(doc.id, doc.tags);
    renderNoteMeta(docReaderBody.querySelector("#note-meta"), doc.frontmatter);

    currentDocId = doc.id;
    docChatHistory = [];
    docChatThread.innerHTML = "";
    docReaderBody.querySelector("#reader-chat-mount").appendChild(readerChat);
    readerChat.hidden = false;
    const activateReaderTab = wireReaderPanelTabs(docReaderBody, hasToc);
    docReaderBody.querySelector("#doc-chat-open-trigger").addEventListener("click", () => {
      // aside가 접혀 있으면 탭만 바꿔봐야 display:none 안에서 벌어져서 죽은 버튼처럼 보인다 —
      // 이 버튼은 "질문할 수 있는 상태로 만들어라"는 뜻이므로 패널을 펴는 것까지 책임진다.
      readerAsideCollapsed = false;
      applyReaderAsideState(docReaderBody);
      activateReaderTab("chat");
      docChatInput.focus();
    });

    applyReaderAsideState(docReaderBody);
    docReaderBody.querySelector("#reader-aside-toggle").addEventListener("click", () => {
      readerAsideCollapsed = !readerAsideCollapsed;
      applyReaderAsideState(docReaderBody);
    });
    // force a reflow so removing+re-adding the class restarts the animation
    docReaderBody.classList.remove("is-entering");
    void docReaderBody.offsetWidth;
    docReaderBody.classList.add("is-entering");

    const tagAddForm = docReaderBody.querySelector("#tag-add-form");
    const tagAddTrigger = docReaderBody.querySelector("#tag-add-trigger");
    const tagAddInput = docReaderBody.querySelector("#tag-add-input");

    const showTagInput = () => {
      tagAddTrigger.hidden = true;
      tagAddInput.hidden = false;
      tagAddInput.focus();
    };
    const resetTagInput = () => {
      tagAddInput.value = "";
      tagAddInput.hidden = true;
      tagAddTrigger.hidden = false;
    };

    tagAddTrigger.addEventListener("click", showTagInput);
    tagAddInput.addEventListener("keydown", (e) => {
      if (e.key === "Escape") resetTagInput();
    });
    tagAddInput.addEventListener("blur", () => {
      if (!tagAddInput.value) resetTagInput();
    });

    tagAddForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const name = tagAddInput.value.trim();
      if (!name) return;
      const res = await fetch(`/documents/${encodeURIComponent(doc.id)}/tags`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name }),
      });
      if (res.ok) {
        const updated = await res.json();
        resetTagInput();
        renderReaderTags(doc.id, updated, name);
        syncDocTagsCache(doc.id, updated);
      }
    });
    docReaderScroll.scrollTop = 0;
    if (scrollQuery) scrollToQueryMatch(contentEl, scrollQuery);
  } catch (err) {
    docReaderBody.innerHTML = `<p class="doc-reader-status status-error">문서를 불러오지 못했습니다.</p>`;
  }
}

// 앱에서 넣은 자료의 출처 한 줄과 삭제 버튼
function wireSourceInfo(doc) {
  const origin = sourceLabel(doc);
  if (origin) {
    const dd = docReaderBody.querySelector("#reader-info-origin");
    if (doc.origin_url) {
      const a = document.createElement("a");
      a.href = doc.origin_url;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      a.textContent = origin;
      dd.appendChild(a);
    } else {
      dd.textContent = origin;
    }
    docReaderBody.querySelector("#reader-info-origin-row").hidden = false;
  }
  if (!doc.uploaded) return;
  const box = docReaderBody.querySelector("#source-delete");
  const trigger = box.querySelector("#source-delete-trigger");
  const confirmEl = box.querySelector("#source-delete-confirm");
  box.hidden = false;
  trigger.addEventListener("click", () => { trigger.hidden = true; confirmEl.hidden = false; });
  box.querySelector("#source-delete-no").addEventListener("click", () => { trigger.hidden = false; confirmEl.hidden = true; });
  box.querySelector("#source-delete-yes").addEventListener("click", async () => {
    const res = await fetch(`/documents/${encodeURIComponent(doc.id)}`, { method: "DELETE" });
    if (!res.ok) return;
    currentDocId = null;
    docReaderBody.hidden = true;
    docReaderEmpty.hidden = false;
    refreshDocuments();
  });
}

// ---- 자료 넣기 ----
const sourceDialog = document.getElementById("source-dialog");
const sourceForm = document.getElementById("source-form");
const sourceFile = document.getElementById("source-file");
const sourceUrl = document.getElementById("source-url");
const sourceStatus = document.getElementById("source-status");
const sourceSubmit = document.getElementById("source-submit");

function setSourceStatus(text, kind) {
  sourceStatus.textContent = text;
  sourceStatus.dataset.kind = kind || "";
}

document.getElementById("source-open-btn").addEventListener("click", () => {
  setSourceStatus("");
  sourceDialog.showModal();
});
document.getElementById("source-close").addEventListener("click", () => sourceDialog.close());

sourceForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const file = sourceFile.files[0];
  const url = sourceUrl.value.trim();
  if (!file && !url) {
    setSourceStatus("파일을 고르거나 글 주소를 적어주세요.", "error");
    return;
  }
  sourceSubmit.disabled = true;
  setSourceStatus("변환 중…");
  try {
    let res;
    if (file) {
      const form = new FormData();
      form.append("file", file);
      res = await fetch("/documents/upload", { method: "POST", body: form });
    } else {
      res = await fetch("/documents/url", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url }),
      });
    }
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      setSourceStatus(typeof data.detail === "string" ? data.detail : "자료를 넣지 못했어요.", "error");
      return;
    }
    sourceFile.value = "";
    sourceUrl.value = "";
    setSourceStatus(data.duplicate ? `이미 있는 자료예요: ${data.title}` : `넣었어요: ${data.title} · 색인 중`, "ok");
    await refreshDocuments();
  } catch {
    setSourceStatus("서버에 닿지 못했어요.", "error");
  } finally {
    sourceSubmit.disabled = false;
  }
});

async function goToDocument(docId, scrollQuery) {
  activatePanel("documents");
  await ensureDocumentsLoaded().catch(() => {});
  openDocument(docId, scrollQuery);
}

// walks text nodes instead of regexing the HTML string, which would break tags
function scrollToQueryMatch(container, query) {
  const q = query.trim().toLowerCase();
  if (!q) return;
  const walker = document.createTreeWalker(container, NodeFilter.SHOW_TEXT);
  let node;
  while ((node = walker.nextNode())) {
    const idx = node.textContent.toLowerCase().indexOf(q);
    if (idx === -1) continue;
    const range = document.createRange();
    range.setStart(node, idx);
    range.setEnd(node, idx + q.length);
    const mark = document.createElement("mark");
    mark.className = "jump-highlight";
    range.surroundContents(mark);
    mark.scrollIntoView({ behavior: "smooth", block: "center" });
    setTimeout(() => {
      const parent = mark.parentNode;
      if (!parent) return;
      parent.replaceChild(document.createTextNode(mark.textContent), mark);
      parent.normalize();
    }, 2600);
    return;
  }
}

const docSearchInput = document.getElementById("doc-search-input");

function highlightSnippet(snippet, start, end) {
  const safeStart = Math.max(0, Math.min(start, snippet.length));
  const safeEnd = Math.max(safeStart, Math.min(end, snippet.length));
  return (
    escapeHtml(snippet.slice(0, safeStart)) +
    "<mark>" + escapeHtml(snippet.slice(safeStart, safeEnd)) + "</mark>" +
    escapeHtml(snippet.slice(safeEnd))
  );
}

function clearSearch() {
  activeQuery = "";
  docSearchInput.value = "";
}

function renderDocSearchHits(hits, query) {
  if (hits.length === 0) {
    docListEl.innerHTML = `<p class="doc-list-status">“${escapeHtml(query)}”에 대한 결과가 없습니다.</p>`;
    return;
  }
  docListEl.innerHTML = "";
  hits.forEach((hit, i) => {
    const card = document.createElement("button");
    card.type = "button";
    card.className = "doc-search-hit";
    card.style.setProperty("--i", Math.min(i, 10));
    card.innerHTML = `
      <p class="doc-search-hit-title"></p>
      <p class="doc-search-hit-section"></p>
      <p class="doc-search-hit-snippet"></p>
    `;
    card.querySelector(".doc-search-hit-title").textContent = hit.title;
    card.querySelector(".doc-search-hit-section").textContent = hit.section || "";
    card.querySelector(".doc-search-hit-snippet").innerHTML = highlightSnippet(
      hit.snippet,
      hit.match_start,
      hit.match_end
    );
    card.addEventListener("click", () => goToDocument(hit.doc_id, query));
    docListEl.appendChild(card);
  });
}

// tags each request so a slow response can't overwrite a newer query's results
async function runDocSearch(query) {
  const requestId = ++searchRequestId;
  docListEl.innerHTML = docListSkeleton(3);
  try {
    const res = await fetch(`/search?q=${encodeURIComponent(query)}`);
    if (!res.ok) throw new Error("search failed");
    const data = await res.json();
    if (requestId !== searchRequestId) return;
    renderDocSearchHits(data.hits, query);
    docCountTag.textContent = `${data.hits.length}개 결과`;
  } catch (err) {
    if (requestId !== searchRequestId) return;
    docListEl.innerHTML = `<p class="doc-list-status status-error">검색에 실패했습니다.</p>`;
  }
}

docSearchInput.addEventListener("input", () => {
  clearTimeout(searchDebounce);
  const q = docSearchInput.value.trim();
  searchDebounce = setTimeout(() => {
    activeQuery = q;
    applyFilters();
  }, 300);
});

function scrollToBottom() {
  transcript.scrollTop = transcript.scrollHeight;
}

function dismissEmptyState() {
  if (!emptyState.hidden) emptyState.hidden = true;
  examples.hidden = true;
  // 대화가 시작되면 온보딩용 안내는 접고, 사이드바는 최근 활동/복습 대기에 내준다
  chatAsideGuideSection.hidden = true;
}

function createTurn(kind) {
  const turn = document.createElement("div");
  turn.className = `turn kind-${kind}`;
  turn.innerHTML = `
    <div class="turn-rail" aria-hidden="true"><span class="rail-dot"></span><span class="rail-line"></span></div>
    <div class="turn-content"></div>
  `;
  return turn;
}

function appendTurn(turn) {
  dismissEmptyState();
  transcriptInner.appendChild(turn);
  scrollToBottom();
  return turn;
}

function addUserTurn(text) {
  const turn = createTurn("user");
  const content = turn.querySelector(".turn-content");
  content.innerHTML = `<p class="turn-label">you</p><p class="turn-body"></p>`;
  content.querySelector(".turn-body").textContent = text;
  appendTurn(turn);
}

function addPendingTurn() {
  const turn = createTurn("pending");
  turn.querySelector(".turn-content").innerHTML = `
    <span class="typing-dots" aria-hidden="true"><span></span><span></span><span></span></span>
    <span class="pending-text">생각하는 중</span>
  `;
  return appendTurn(turn);
}

function addTopicConfirmTurn(data) {
  const topics = data.topics || [];
  const turn = createTurn("topics");
  const content = turn.querySelector(".turn-content");
  content.innerHTML = `
    <div class="topic-card">
      <div class="topic-card-head">
        <span class="topic-card-title"><span aria-hidden="true">🌿</span> 오늘 학습한 주제</span>
        <span class="topic-card-count"></span>
      </div>
      <p class="topic-card-sub">학습 내용에서 아래 주제를 찾았어요. 이번 세션에 포함할 항목을 확인하세요.</p>
      <div class="topic-list"></div>
      <div class="guide-box">
        <p>정답을 알려주지 않고, 스스로 설명해보도록 질문해요.</p>
        <p>설명이 어려우면 🌱로 남아 다음 복습의 출발점이 돼요.</p>
        <p>언제든 다음 주제로 넘어갈 수 있어요.</p>
      </div>
      <button type="button" class="topic-card-start">이 주제로 세션 시작</button>
    </div>
  `;
  content.querySelector(".topic-card-count").textContent = `${topics.length}개 추출됨`;

  const list = content.querySelector(".topic-list");
  const checkboxes = topics.map((topic) => {
    const row = document.createElement("label");
    row.className = "topic-row";
    row.innerHTML = `
      <input type="checkbox" checked />
      <span class="topic-row-main">
        <span class="topic-row-label"></span>
        <span class="topic-row-source">오늘 노트에서 추출됨</span>
      </span>
    `;
    row.querySelector(".topic-row-label").textContent = topic;
    list.appendChild(row);
    return row.querySelector("input");
  });

  const startBtn = content.querySelector(".topic-card-start");
  const syncStartState = () => {
    startBtn.disabled = checkboxes.every((cb) => !cb.checked);
  };
  checkboxes.forEach((cb) => cb.addEventListener("change", syncStartState));
  syncStartState();

  startBtn.addEventListener("click", () => {
    const selected = checkboxes
      .map((cb, i) => (cb.checked ? topics[i] : null))
      .filter(Boolean);
    checkboxes.forEach((cb) => (cb.disabled = true));
    startBtn.disabled = true;
    startBtn.textContent = "시작하는 중…";
    addUserTurn("이 주제로 인출 세션을 시작할게요.");
    requestReply("이 주제로 인출 세션을 시작할게요.", selected);
  });

  appendTurn(turn);
  announcer.textContent = `오늘 학습한 주제 ${topics.length}개를 찾았습니다. 세션에 포함할 항목을 확인해주세요.`;
}

function addButtons(content, buttons) {
  const row = document.createElement("div");
  row.className = "examples turn-actions";
  buttons.forEach(([label, onClick]) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "chip-example";
    btn.textContent = label;
    btn.addEventListener("click", () => {
      if (!isPending) onClick();
    });
    row.appendChild(btn);
  });
  content.appendChild(row);
}

function addAgentTurn(data, sentText = "") {
  renderSession(data.session);
  if (data.awaiting_topic_confirm) {
    addTopicConfirmTurn(data);
    return;
  }
  const filedDocs = data.saved_documents || [];
  const hasFiled = filedDocs.length > 0;
  if (hasFiled) {
    documentsPromise = null; // 방금 저장된 게 목록/최근 활동에 반영되도록 강제 재조회
    ensureDocumentsLoaded()
      .then((docs) => {
        renderHomeSidebar(docs);
      })
      .catch(() => {});
  }
  const hasAnswer = data.kind === "answer";
  const isReport = data.kind === "report";
  const kind = isReport ? "filed" : hasAnswer ? "answer" : "plain";

  const turn = createTurn(kind);
  const content = turn.querySelector(".turn-content");

  if (isReport) {
    content.innerHTML = `<p class="turn-label">report</p><div class="agent-text"></div>`;
    renderMarkdownInto(content.querySelector(".agent-text"), data.answer);
    filedDocs.forEach((doc) => {
      const tab = document.createElement("div");
      tab.className = "filed-tab";
      tab.innerHTML = `<span class="filed-type"></span><span class="filed-name"></span>`;
      tab.querySelector(".filed-type").textContent = DOC_TYPE_LABELS[doc.type] || doc.type;
      tab.querySelector(".filed-name").textContent = doc.file_name;
      content.appendChild(tab);
    });
    const next = [["마인드맵 보기", () => showMindmap(content)]];
    next.push(...(data.noted || []).map((c) => [`${c} 물어보기`, () => askNoted(c)]));
    next.push(["다른 주제 이어서", () => setMode("recall")]);
    addButtons(content, next);
  } else if (hasAnswer) {
    content.innerHTML = `
      <p class="turn-label is-answer">answer</p>
      <div class="agent-text"></div>
    `;
    renderMarkdownInto(content.querySelector(".agent-text"), data.answer);
    const sources = data.sources || [];
    if (sources.length) {
      const list = document.createElement("div");
      list.className = "sources";
      sources.forEach((src) => {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "source-chip";
        chip.innerHTML = `<span class="source-chip-dot"></span>`;
        chip.append(src);
        // doc_id is the same source_path chain.py stamps on vector chunks — opens
        // directly, no lookup needed
        chip.addEventListener("click", () => goToDocument(src));
        list.appendChild(chip);
      });
      content.appendChild(list);
    }
    addButtons(content, [["이거 내 말로 설명해보기", explainThis]]);
  } else {
    content.innerHTML = `
      <p class="turn-label">gardener</p>
      <div class="agent-text"></div>
    `;
    renderMarkdownInto(content.querySelector(".agent-text"), data.answer);
    if (data.held) {   // 질문으로 본 말을 사용자가 답으로 보내고 싶을 때
      addButtons(content, [["답으로 채점하기", () => requestReply(sentText, null, { action: "answer" })]]);
    }
  }

  const recall = data.recall || [];
  if (recall.length) {
    const block = document.createElement("div");
    block.className = "recall-block";
    block.innerHTML = `<span aria-hidden="true">🌱</span> <b>다시 꺼내볼 것</b> — `;
    block.append(recall.join(", "));
    content.appendChild(block);
  }

  appendTurn(turn);
  announcer.textContent = hasFiled
    ? `저장을 완료했습니다. ${filedDocs.length}건.`
    : "답변을 표시했습니다.";
}

function addErrorTurn(message, retryText) {
  const turn = createTurn("error");
  const content = turn.querySelector(".turn-content");
  content.innerHTML = `<p class="error-text"></p><button type="button" class="retry-btn">다시 보내기</button>`;
  content.querySelector(".error-text").textContent = message;
  content.querySelector(".retry-btn").addEventListener("click", () => {
    turn.remove();
    requestReply(retryText);
  });
  appendTurn(turn);
  announcer.textContent = message;
}

let isPending = false;

// doesn't add the user turn itself — caller must already have it on screen
// (typed, or a retry) so retries don't duplicate the bubble
async function requestReply(message, selectedTopics, extra = {}) {
  if (isPending) return;
  isPending = true;
  submitBtn.disabled = true;

  const pending = addPendingTurn();
  announcer.textContent = "에이전트가 생각하는 중입니다.";

  try {
    const body = { message, thread_id: threadId, mode, ...extra };
    if (selectedTopics) body.selected_topics = selectedTopics;
    const res = await fetch("/converse", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });

    pending.remove();

    if (res.ok) {
      const data = await res.json();
      addAgentTurn(data, message);
    } else {
      addErrorTurn("응답 생성에 실패했습니다. 잠시 후 다시 시도하세요.", message);
    }
  } catch (err) {
    pending.remove();
    addErrorTurn("서버에 연결하지 못했습니다. 서버가 실행 중인지 확인하세요.", message);
  } finally {
    isPending = false;
    submitBtn.disabled = input.value.trim().length === 0;
  }
}

function sendMessage(message) {
  if (isPending) return;
  if (!mode) {
    announcer.textContent = "먼저 입구를 골라주세요.";
    return;
  }
  if (mode === "qa") lastQuestion = message;
  addUserTurn(message);
  requestReply(message);
}

// 세션 버튼 — 입력창의 말이 아니라 요청의 명시적 action으로 보낸다
function sendAction(action, label) {
  if (isPending) return;
  addUserTurn(label);
  requestReply(label, null, { action });
}

function explainThis() {
  if (isPending) return;
  mode = "recall";
  addUserTurn("이거 내 말로 설명해볼게");
  requestReply("이거 내 말로 설명해볼게", null, { action: "explain_this", topic: lastQuestion });
}

// 리포트 뒤 마인드맵 — 서버가 그 리포트로 기존 마인드맵 함수를 부른다
async function showMindmap(content) {
  if (isPending) return;
  isPending = true;
  try {
    const res = await fetch("/converse", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: "마인드맵 보기", thread_id: threadId, mode, action: "mindmap" }),
    });
    if (!res.ok) throw new Error(res.status);
    const data = await res.json();
    const mount = document.createElement("div");
    mount.className = "mindmap-mount";
    content.appendChild(mount);
    await window.renderMindmapInto(mount, data.mindmap_plaintext);
    scrollToBottom();
  } catch (err) {
    announcer.textContent = "마인드맵을 만들지 못했어요.";
  } finally {
    isPending = false;
  }
}

function askNoted(concept) {
  mode = "qa";
  sendMessage(`${concept} 뭐야?`);
}

sessionBar.addEventListener("click", (e) => {
  const btn = e.target.closest("[data-action]");
  if (btn) sendAction(btn.dataset.action, btn.textContent);
});

entrances.addEventListener("click", (e) => {
  const btn = e.target.closest("[data-mode]");
  if (btn) setMode(btn.dataset.mode);
});

function autoResizeInput() {
  input.style.height = "auto";
  input.style.height = `${input.scrollHeight}px`;
}

composer.addEventListener("submit", (e) => {
  e.preventDefault();
  const message = input.value.trim();
  if (!message || isPending) return;
  if (!mode) {
    announcer.textContent = "먼저 입구를 골라주세요.";
    return;
  }
  input.value = "";
  submitBtn.disabled = true;
  autoResizeInput();
  sendMessage(message);
});

input.addEventListener("input", () => {
  submitBtn.disabled = isPending || input.value.trim().length === 0;
  autoResizeInput();
});

// isComposing / keyCode 229: an IME (e.g. Hangul) also fires Enter to confirm the
// character being composed — without this guard, submitting mid-composition drops
// the last character
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
    e.preventDefault();
    composer.requestSubmit();
  }
});

examples.addEventListener("click", (e) => {
  const btn = e.target.closest(".chip-example");
  if (!btn || isPending) return;
  setMode("recall");   // 예시 칩은 회고형이다 — 회고 입구
  sendMessage(btn.textContent);
});

const newChatBtn = document.getElementById("new-chat-btn");

function resetChat() {
  if (isPending) return;

  Array.from(transcriptInner.children).forEach((child) => {
    if (child !== emptyState) child.remove();
  });
  emptyState.hidden = false;
  if (examples.children.length > 0) examples.hidden = false;
  chatAsideGuideSection.hidden = false;

  threadId = randomId();
  localStorage.setItem(THREAD_KEY, threadId);

  mode = null;
  lastQuestion = "";
  input.placeholder = "위에서 입구를 골라주세요";
  renderSession(null);

  input.value = "";
  autoResizeInput();
  submitBtn.disabled = true;
  announcer.textContent = "새 채팅을 시작했습니다.";
  input.focus();
}

newChatBtn.addEventListener("click", resetChat);

submitBtn.disabled = true;
loadCorpus();

ensureDocumentsLoaded()
  .then((docs) => {
    renderHomeSidebar(docs);
  })
  .catch(() => {});

const [initialPanel, initialDocId] = location.hash.replace("#", "").split("/");
if (initialPanel === "docs" || initialPanel === "documents") {
  activatePanel("documents");
  if (initialDocId) {
    ensureDocumentsLoaded().then(() => openDocument(initialDocId));
  } else {
    docFlyoutOpen = true;
    syncDocFlyout();
  }
} else {
  activatePanel("chat");
}
