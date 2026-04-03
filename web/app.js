const state = {
  characters: [],
  singleSessionId: "",
  groupSessionId: "",
  eventSource: null
}

const $ = (id) => document.getElementById(id)

function toast(msg) {
  const box = $("toast")
  box.textContent = msg
  box.classList.add("show")
  setTimeout(() => box.classList.remove("show"), 1800)
}

function switchTab(name) {
  document.querySelectorAll(".tab-btn").forEach((btn) => btn.classList.toggle("active", btn.dataset.tab === name))
  document.querySelectorAll(".panel").forEach((panel) => panel.classList.toggle("active", panel.id === `tab-${name}`))
}

async function api(url, options = {}) {
  const res = await fetch(url, options)
  if (!res.ok) {
    const txt = await res.text()
    throw new Error(txt || `HTTP ${res.status}`)
  }
  const data = await res.json()
  if (data.code !== 0) {
    throw new Error(data.message || "请求失败")
  }
  return data.data
}

function addMsg(boxId, role, name, content) {
  const box = $(boxId)
  const div = document.createElement("div")
  div.className = `msg msg-${role === "user" ? "user" : role === "assistant" ? "assistant" : "system"}`
  div.textContent = `${name ? `${name}: ` : ""}${content}`
  box.appendChild(div)
  box.scrollTop = box.scrollHeight
}

function renderCharacters() {
  const single = $("singleCharacter")
  const groupChars = $("groupCharacters")
  single.innerHTML = ""
  groupChars.innerHTML = ""
  state.characters.forEach((c) => {
    const o1 = document.createElement("option")
    o1.value = c.name
    o1.textContent = c.name
    single.appendChild(o1)
    const o2 = document.createElement("option")
    o2.value = c.name
    o2.textContent = c.name
    groupChars.appendChild(o2)
  })
}

async function loadBaseData() {
  const chars = await api("/api/characters")
  state.characters = chars
  renderCharacters()
  $("connState").textContent = "API 已连接"
}

async function startSingleSession() {
  const character_name = $("singleCharacter").value
  const res = await api("/api/single/session", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ character_name })
  })
  state.singleSessionId = res.session_id
  $("singleChatBox").innerHTML = ""
  toast(`已开始与 ${character_name} 的会话`)
}

async function sendSingle() {
  const msg = $("singleInput").value.trim()
  if (!msg || !state.singleSessionId) {
    return
  }
  $("singleInput").value = ""
  addMsg("singleChatBox", "user", "你", msg)
  const res = await api("/api/single/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: state.singleSessionId, message: msg })
  })
  addMsg("singleChatBox", "assistant", "角色", res.reply)
}

function selectedGroupCharacters() {
  return Array.from($("groupCharacters").selectedOptions).map((x) => x.value)
}

function renderGroupTarget(names) {
  const target = $("groupTarget")
  target.innerHTML = ""
  const all = document.createElement("option")
  all.value = "所有人"
  all.textContent = "所有人"
  target.appendChild(all)
  names.forEach((name) => {
    const op = document.createElement("option")
    op.value = name
    op.textContent = name
    target.appendChild(op)
  })
}

function bindGroupStream() {
  if (state.eventSource) {
    state.eventSource.close()
  }
  state.eventSource = new EventSource(`/api/group/events?session_id=${state.groupSessionId}`)
  state.eventSource.onmessage = (evt) => {
    const data = JSON.parse(evt.data)
    if (data.type === "message") {
      addMsg("groupChatBox", data.role, data.name, data.content)
    }
    if (data.type === "status") {
      addMsg("groupChatBox", "system", "系统", data.content)
    }
  }
}

async function createGroup() {
  const character_names = selectedGroupCharacters()
  if (!character_names.length) {
    toast("请至少选择一个角色")
    return
  }
  const topic = $("groupTopic").value.trim()
  const res = await api("/api/group/session", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ character_names, topic })
  })
  state.groupSessionId = res.session_id
  $("groupChatBox").innerHTML = ""
  renderGroupTarget(character_names)
  bindGroupStream()
  toast("群聊已创建")
}

async function groupSend() {
  const user_message = $("groupInput").value.trim()
  if (!user_message || !state.groupSessionId) {
    return
  }
  $("groupInput").value = ""
  const target = $("groupTarget").value
  addMsg("groupChatBox", "user", "你", `${target === "所有人" ? "" : `@${target} `}${user_message}`)
  await api("/api/group/message", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: state.groupSessionId, user_message, target })
  })
}

async function groupAuto(action) {
  if (!state.groupSessionId) {
    return
  }
  const urlMap = {
    start: "/api/group/auto/start",
    pause: "/api/group/auto/pause",
    resume: "/api/group/auto/resume",
    stop: "/api/group/auto/stop"
  }
  const payload = action === "start"
    ? { session_id: state.groupSessionId, interval_seconds: 1.5 }
    : { session_id: state.groupSessionId }
  await api(urlMap[action], {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  })
}

async function uploadExtract() {
  const fileInput = $("extractFile")
  if (!fileInput.files.length) {
    toast("请先选择文件")
    return
  }
  const form = new FormData()
  form.append("file", fileInput.files[0])
  const res = await fetch("/api/extract/upload", { method: "POST", body: form })
  if (!res.ok) {
    throw new Error(await res.text())
  }
  const data = await res.json()
  if (data.code !== 0) {
    throw new Error(data.message || "提取失败")
  }
  $("extractJson").value = JSON.stringify(data.data.characters, null, 2)
  toast(`提取完成，文本长度 ${data.data.text_length}`)
}

async function saveExtract() {
  const text = $("extractJson").value.trim()
  if (!text) {
    return
  }
  const characters = JSON.parse(text)
  const data = await api("/api/extract/save", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ characters })
  })
  toast(`已保存 ${data.saved_count} 个角色`)
}

function bindEvents() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.onclick = () => switchTab(btn.dataset.tab)
  })
  $("singleStart").onclick = () => startSingleSession().catch((e) => toast(e.message))
  $("singleSend").onclick = () => sendSingle().catch((e) => toast(e.message))
  $("groupCreate").onclick = () => createGroup().catch((e) => toast(e.message))
  $("groupSend").onclick = () => groupSend().catch((e) => toast(e.message))
  $("groupStartAuto").onclick = () => groupAuto("start").catch((e) => toast(e.message))
  $("groupPauseAuto").onclick = () => groupAuto("pause").catch((e) => toast(e.message))
  $("groupResumeAuto").onclick = () => groupAuto("resume").catch((e) => toast(e.message))
  $("groupStopAuto").onclick = () => groupAuto("stop").catch((e) => toast(e.message))
  $("extractUpload").onclick = () => uploadExtract().catch((e) => toast(e.message))
  $("extractSave").onclick = () => saveExtract().catch((e) => toast(e.message))
}

async function main() {
  bindEvents()
  try {
    await loadBaseData()
  } catch (e) {
    $("connState").textContent = "API 不可用"
    toast(e.message)
  }
}

main()
