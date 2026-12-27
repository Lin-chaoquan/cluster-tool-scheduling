import { $,esc,num,pct,pms,deviceInfo,showTool,animate } from "./tool.js";
import { filters,showReports,barTip,legend,download,rememberRun } from "./reports.js";
import { showDataset } from "./dataset.js";

const paths={
  database:"M4 6a8 3.5 0 1 0 16 0a8 3.5 0 1 0-16 0M4 6v12a8 3.5 0 0 0 16 0V6M4 12a8 3.5 0 0 0 16 0",
  info:"M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 11v5m0-9v.4",
  layout:"M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z",
  gantt:"M3 3v18h18M7 6h8M11 11h9M7 16h5",
  chart:"M4 19v-6m6 6V4m6 15V9m5 10H2",
  list:"M8 5h13M8 12h13M8 19h13M3 5h.3M3 12h.3M3 19h.3",
  download:"M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
  upload:"M12 15V3M7 8l5-5 5 5M4 15v5h16v-5",
  down:"m6 9 6 6 6-6",play:"M6 4v16l13-8Z",pause:"M6 5h4v14H6zM14 5h4v14h-4z",
  step:"M5 5v14l10-7ZM19 5v14",fast:"M3 5v14l9-7ZM12 5v14l9-7Z",
  speed:"M3 17a10 10 0 1 1 18 0H3ZM12 14l4-6",reset:"M3 11a9 9 0 1 1 2 7M3 5v6h6",
  minus:"M5 12h14",plus:"M5 12h14M12 5v14",close:"M6 6l12 12M18 6 6 18",
  arrow:"M4 12h16m-6-6 6 6-6 6", expand:"M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6",
  time:"M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 6v6l4 2",
  done:"M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M8 12l3 3 5-6",
  layers:"m12 3 10 5-10 5L2 8ZM2 12l10 5 10-5M2 16l10 5 10-5",
  pulse:"M2 12h5l3-8 4 16 3-8h5",
  pie:"M10 3a9 9 0 1 0 11 11H10ZM14 2v8h8a9 9 0 0 0-8-8Z",
  warning:"M12 3 2 20h20ZM12 9v4m0 3v.2"
};
function icon(name){
  return `<svg class="icon ${name}" aria-hidden="true" viewBox="0 0 24 24" fill="${["play","pause"].includes(name)?"currentColor":"none"}"
    stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round"><path d="${paths[name]}"/></svg>`;
}
document.querySelectorAll("[data-icon]").forEach(i=>i.outerHTML=icon(i.dataset.icon));
$("legend").innerHTML=legend({process:"加工中",transfer:"传输中",clean:"清洁中",wait:"等待",idle:"空闲",fault:"故障"});
let tab="monitor", f, session, mode="", busy, last=0, currentId, zoom=1, timer;
let strategies=[];
function registerOptions(options,available) {
  strategies=options;
  const kinds=[...new Set(options.map(s=>s.kind))];
  $("strategy").innerHTML=kinds.map(kind=>{
    const items=options.filter(s=>s.kind===kind).map(s=>
      `<option value="${esc(s.id)}" title="${esc(s.description)}" ${kind==="ONNX 模型"&&!available?"disabled":""}>${esc(s.title)}</option>`);
    return `<optgroup label="${esc(kind)}">${items.join("")}</optgroup>`;
  }).join("")+'<optgroup label="接入说明"><option value="">添加 ONNX / Python 策略…</option></optgroup>';
  const count=options.filter(s=>s.kind==="ONNX 模型").length;
  $("modelStatus").textContent=`已发现 ${count} 个模型。${available?"已检测到 ONNX Runtime。":"当前环境缺少 ONNX Runtime，请按下方命令启动。"}`;
  $("strategyPicker").hidden=false;
  $("strategy").disabled=false;
}
function showSelection() {
  const s=strategies.find(s=>s.id===f.policy);
  if(!s) return;
  $("strategy").value=s.id;
  $("strategy").title=s.description;
  $("parallelNotes").hidden=$("parallelGuide").hidden=s.id!=="visualization.policy:choose";
  $("strategyDetails").innerHTML=`<strong>${esc(s.title)} · ${esc(s.kind)}</strong>
    <span>${esc(s.id)}</span><p>${esc(s.description)}</p>`;
}
function showPriorityExample() {
  // 以 305 秒的三个来源为例，只调整 PM3 剩余工时，不读取或修改运行中的设备。
  const seconds=$("pmRemaining").valueAsNumber, score=seconds-30;
  $("pmSeconds").textContent=seconds+" 秒";
  $("pmScore").textContent=`${seconds} − 30 = ${score}`;
  const winner=score<=0?0:2;
  [...$("scoreOptions").children].forEach((el,i)=>el.classList.toggle("chosen",i===winner));
  $("scoreChoice").textContent=score<0?"先转向 PM3。它的分数最低，等加工结束后再取片。":
    score===0?"先转向 PM3。它和 LL-A 同为 0 分，加工腔优先。":
    "先转向 LL-A。进片锁腔已经就绪，两个加工腔都还要等超过 30 秒。";
}
$("pmRemaining").oninput=showPriorityExample;
$("resetScore").onclick=()=>{$("pmRemaining").value="20";showPriorityExample();};
showPriorityExample();
$("parallelGuide").onclick=$("aboutStrategy").onclick=()=>{
  pause();
  $("strategyHelp").showModal();
  $("strategyHelp").scrollTop=0;
};
$("strategy").onchange=async()=>{
  if(!$("strategy").value) {
    $("strategy").value=f.policy;
    $("aboutStrategy").click();
    return;
  }
  const next=strategies.find(s=>s.id===$("strategy").value);
  if(!next || next.id===f.policy) return;
  pause();
  $("strategy").value=f.policy;
  if(busy) await busy.catch(()=>{});
  const change=async()=>{
    $("strategy").disabled=true;
    const ok=await request("policy",{policy:next.id});
    $("strategy").disabled=false;
    if(ok) notify(`已切换到 ${next.title}，点击运行开始调度`);
  };
  if(f.steps || f.intervened) {
    confirmAction(`切换到${next.title}？`,next.description+
      " 保留场景、工时和种子，从第 0 秒重新运行。手动故障和旧轨迹将清除，当前指标保留在 Benchmark。",change);
  } else await change();
};
const buttons=[...document.querySelectorAll("nav button")];
function switchTab(name) {
  tab=name;
  const data=tab==="dataset";
  if(data) {pause();showDataset();}
  document.body.classList.toggle("view-data",data);
  for (const b of buttons) {
    b.classList.toggle("active",b.dataset.tab===tab);
    b.setAttribute("aria-pressed",String(b.dataset.tab===tab));
    if(b.dataset.tab===tab) $("status").previousElementSibling.textContent=b.textContent;
  }
  for (const id of ["monitor","benchmark","events","dataset"]) $(id).hidden=tab!==id;
  $("schedule").hidden=tab!=="monitor" && tab!=="gantt";
  $("limitStrip").hidden=tab!=="monitor" || !f;
  $("tip").hidden=true;
  if(f) render();
}
for(const b of buttons) b.onclick=()=>{location.hash=b.dataset.tab;};
function showTabFromURL() {
  const name=location.hash.slice(1);
  switchTab(buttons.some(b=>b.dataset.tab===name)?name:"monitor");
  window.scrollTo(0,0);
}
window.addEventListener("hashchange",showTabFromURL);
$("limitStrip").onclick=e=>{
  if(!e.target.closest("button,a")) location.hash="benchmark";
};
$("viewChart").onclick=()=>{location.hash="gantt";};
function notify(message) {
  clearTimeout(timer);
  $("toast").textContent=message;
  $("toast").hidden=false;
  timer=setTimeout(()=>$("toast").hidden=true,3200);
}
function controls() {
  if (!f) return;
  const paused=!mode, ready=f.status==="ready";
  $("play").innerHTML=mode?icon("pause")+"暂停":icon("play")+"运行";
  $("play").disabled=!ready;
  $("fast").disabled=$("step").disabled=!paused || !ready;
  $("reset").disabled=false;
  $("status").textContent=({blocked:"已受阻",finished:"已完工",step_limit:"达到上限"})[f.status]
    || (mode==="fast"?"快进中":mode?"运行中":"已暂停");
  $("status").className=mode || f.status==="finished"?"running":!ready?"alert":"paused";
  const problems=[];
  if(f.status==="blocked") problems.push("调度受阻，未完成晶圆 "+f.progress.unfinished_wafer_ids.join("、")+"。可检查故障设备或重置批次。");
  if(f.status==="step_limit") problems.push("已达到 10,000 次决策上限，当前数据为未完工结果。");
  const down=pms.filter(pm=>f.devices[pm].is_faulted);
  if(down.length) problems.push(down.join("、")+" 故障停机。点击工艺腔可查看故障来源。");
  if(f.metrics.damaged_count) problems.push("已判损 "+f.metrics.damaged_count+" 片。");
  $("warning").textContent=problems.join(" ");
  $("warning").hidden=!problems.length;
}
function render() {
  controls();
  $("batch").textContent=`${f.label} · ${f.metrics.total} 片${f.modified?" · 已调整工时":""}`;
  const m=f.metrics, average=Object.values(m.pm_utilization).reduce((a,b)=>a+b,0)/9;
  const stats=[
    ["time","仿真时间",num(f.time),"s","#3469e6"],
    ["done","良品回盒",m.completed,"/ "+m.total,"#0a9b78"],
    ["layers","在制晶圆",f.devices.FOUP.wip_count,"片","#7860d8"],
    ["pulse","吞吐率",m.wph.toFixed(2),"WPH","#247ecb"],
    ["pie","PM 平均利用率",pct(average),"","#189c9e"],
    ["warning","驻留违规",m.residence_violation_count,"次","#e58b2c"]
  ];
  $("stats").innerHTML=stats.map(([i,label,v,u,c])=>`<div><span style="background:${c}10;color:${c}">${icon(i)}</span>
    <div>${label}<strong>${v}<small>${u}</small></strong></div></div>`).join("");
  if(tab==="monitor") showTool(f);
  showReports(f,tab);
  if(!$("tip").hidden) hover();
}

async function send(op,data={}) {
  const response=await fetch("/api",{method:"POST", headers:{"Content-Type":"application/json"},
    body:JSON.stringify({op,session,cursor:f?.logs.length||0,...data})});
  const part=await response.json();
  if(!response.ok) throw Error(part.error || "会话请求失败");
  if(part.session) {session=part.session; delete part.session;}
  if(part.strategies) {
    registerOptions(part.strategies,part.onnx_available);
    delete part.strategies;
    delete part.onnx_available;
  }
  const reset=["open","reset","configure","restore","policy"].includes(op);
  if(op==="policy" && part.policy!==f.policy) rememberRun(f);
  if(!reset) part.logs=f.logs.concat(part.logs);
  f={...f,...part};
  if(op==="open") $("waferCount").value=part.wafer_count??f.metrics.total;
  if(reset) {
    showSelection();
    f.policy_title=strategies.find(s=>s.id===f.policy)?.title || f.policy;
    filters(f);
    $("query").value="";
  }
  $("strategyError").hidden=true;
  f.timeline.forEach(b=>{if(b.open)b.end=f.time;});
  if(f.status!=="ready") mode="";
  $("connection").textContent="本地已连接";
  $("connection").className="connected";
  render();
}
async function request(op,data) {
  if(busy) return false;
  busy=send(op,data);
  try {await busy; return true;}
  catch(e) {
    mode="";
    if($("detail").open) $("dialogError").textContent=e.message;
    else {
      $("strategyError").hidden=false;
      $("strategyError").textContent=e.message;
    }
    if(e instanceof TypeError) {
      $("connection").className="";
      $("connection").textContent="连接异常";
      $("warning").textContent="无法连接本地服务，请确认服务已启动后刷新页面。";
      $("warning").hidden=false;
    }
    controls();
    return false;
  } finally {busy=null;}
}
function pause() {
  mode="";
  controls();
  if(f && tab==="monitor") animate(f);
}
async function tick(now) {
  if(mode && !busy && f && !$("confirm").open){
    const elapsed=(now-last)/1000;
    if(mode==="fast") await request("fast");
    else if(elapsed>=.14) {
      const seconds=Math.round(Math.min(.4,elapsed)*1000)*Number($("speed").value)/1000;
      last=now;
      await request("play",{seconds});
    } else if(tab==="monitor") animate(f,f.time+elapsed*Number($("speed").value));
  }
  requestAnimationFrame(tick);
}
$("play").onclick=()=>{
  if(mode) return pause();
  mode="play"; last=performance.now(); controls();
};
$("step").onclick=()=>request("step");
$("fast").onclick=()=>{mode="fast";controls();};
function confirmAction(title,message,fn) {
  const el=$("confirm");
  el.querySelector("h2").textContent=title;
  el.querySelector("p").textContent=message;
  $("accept").onclick=()=>{el.close();fn();};
  el.showModal();
}
$("reset").onclick=()=>{
  pause();
  confirmAction("重置当前批次？","清除本轮记录和手动故障，保留已应用的加工时间，回到第 0 秒。",()=>request("reset"));
};
document.querySelectorAll(".close").forEach(b=>b.onclick=()=>b.closest("dialog").close());
document.querySelectorAll("dialog").forEach(d=>d.addEventListener("click",e=>{
  if(e.target===d) {
    const r=d.getBoundingClientRect();
    if(e.clientX<r.left || e.clientX>r.right || e.clientY<r.top || e.clientY>r.bottom)d.close();
  }
}));
function detail(id) {
  const el=$("detail"), pm=pms.includes(id), d=f.devices[id];
  currentId=id;
  el.querySelector("h2").textContent=pm?"工艺腔详情":"设备详情";
  $("deviceInfo").innerHTML=deviceInfo(f,id);
  $("dialogError").textContent="";
  $("configuration").hidden=!pm;
  if(pm) {
    const manual=f.manual.includes(id);
    if(!el.open) $("recipes").innerHTML=Object.entries(f.recipes).map(([recipe,row])=>{
      const t=row[pms.indexOf(id)];
      return `<label><span>配方 ${esc(recipe)}</span>${t===0?"不兼容":
        `<input required type="number" step="any" min="0" value="${t}" data-recipe="${esc(recipe)}">`}</label>`;
    }).join("");
    $("settings").querySelector("[type=submit]").disabled=!$("recipes").querySelector("input");
    $("restore").disabled=!f.modified;
    $("fault").className=manual?"secondary":"danger";
    $("fault").disabled=f.status==="finished" || (d.is_faulted&&!manual);
    $("fault").textContent=manual?"解除手动故障":d.is_faulted?"场景故障生效中":"注入手动故障";
    $("faultHint").textContent=f.status==="finished"?"本批已结束，重置后可操作。":
      manual?"当前存在手动故障。恢复不会取消已发生的加工中断或场景故障。":
      d.is_faulted?"场景故障由仿真器按实际事件恢复。":
      "立即使 "+id+" 停机。加工中的晶圆需先回盒重投，清洁中的设备会暂停计时。";
  }
  $("tip").hidden=true;
  if(!el.open) el.showModal();
}
async function inspect(id) {
  pause();
  if(busy) await busy.catch(()=>{});
  detail(id);
}
$("fault").onclick=async()=>{
  const failed=!f.manual.includes(currentId);
  if(await request("fault",{pm:currentId,failed})) detail(currentId);
};
async function apply(op,data) {
  if(await request(op,data)){
    $("detail").close();
    notify("配置已生效，批次已重置到第 0 秒");
  }
}
$("settings").onsubmit=e=>{
  e.preventDefault();
  const fields=[...$("recipes").querySelectorAll("input")];
  const times=Object.fromEntries(fields.map(el=>[el.dataset.recipe,el.valueAsNumber]));
  if(fields.some(el=>!(el.valueAsNumber>0))) { $("dialogError").textContent="加工时间必须大于 0 秒"; return; }
  apply("configure",{pm:currentId,times});
};
$("restore").onclick=()=>confirmAction("还原所有工时？","恢复原始配方，清除本轮记录和手动故障。",()=>apply("restore"));

let point;
function hover() {
  const tip=$("tip");
  if(!point || !f || $("detail").open) {tip.hidden=true;return;}
  const {x,y}=point, target=document.elementFromPoint(x,y)?.closest("[data-device],[data-bar]");
  if(!target) {tip.hidden=true;return;}
  const id=target.dataset.device;
  tip.innerHTML=id?deviceInfo(f,id)+(pms.includes(id)?'<div class="hint">点击配置加工时间与故障</div>':""):barTip(target.dataset.bar);
  tip.hidden=false;
  tip.style.left=Math.max(8,x+tip.offsetWidth+22<innerWidth?x+15:x-tip.offsetWidth-15)+"px";
  tip.style.top=Math.max(8,Math.min(y+15,innerHeight-tip.offsetHeight-12))+"px";
}
document.addEventListener("pointermove",e=>{
  if(e.pointerType==="touch") return;
  point={x:e.clientX,y:e.clientY}; hover();
});
document.addEventListener("scroll",()=>$("tip").hidden=true,true);
document.documentElement.onpointerleave=()=>{point=null;$("tip").hidden=true;};
$("drawing").onpointerdown=e=>{
  if(e.button!==0) return;
  const id=e.target.closest("[data-device]")?.dataset.device;
  if(!id) return;
  // 播放时 SVG 会刷新，按下和抬起之间的节点可能已被替换。
  $("drawing").setPointerCapture(e.pointerId);
  $("drawing").onpointerup=up=>{
    $("drawing").onpointerup=null;
    const target=document.elementFromPoint(up.clientX,up.clientY);
    if(target?.closest("[data-device]")?.dataset.device===id) inspect(id);
  };
};
$("drawing").onclick=e=>{
  const id=e.target.closest("[data-device]")?.dataset.device;
  if(e.detail===0 && id && !$("detail").open) inspect(id);
};
$("drawing").onkeydown=e=>{
  if(["Enter"," "].includes(e.key) && e.target.dataset.device) {e.preventDefault(); inspect(e.target.dataset.device);}
};
function setZoom(n) {
  zoom=Math.max(.65,Math.min(2,n));
  $("drawing").style.width=100*zoom+"%";
  $("fit").textContent=Math.round(100*zoom)+"%";
}
$("plus").onclick=()=>setZoom(zoom+.15);
$("minus").onclick=()=>setZoom(zoom-.15);
$("fit").onclick=()=>setZoom(1);
$("expand").onclick=async()=>{
  if(document.fullscreenElement) await document.exitFullscreen();
  else await $("monitor").requestFullscreen();
};
document.addEventListener("fullscreenchange",()=>{
  (document.fullscreenElement||document.body).append($("tip"));
});
$("export").onclick=()=>{
  $("downloads").hidden=!$("downloads").hidden;
  $("export").setAttribute("aria-expanded",!$("downloads").hidden);
};
document.addEventListener("click",e=>{
  const file=e.target.closest("[data-file]")?.dataset.file;
  if(file) download(file);
  if(!e.target.closest("#export")) {
    $("downloads").hidden=true;
    $("export").setAttribute("aria-expanded","false");
  }
});
$("customBatch").onsubmit=()=>{
  // 数字输入框也可输入 5e1 等写法。新标签页只传十进制片数。
  $("waferCount").value=$("waferCount").valueAsNumber;
};
function openInitial() {
  const params=new URLSearchParams(location.search), sample=params.get("sample");
  if(!params.has("wafer_count")) return request("open",sample===null?{}:{sample,pm:params.get("pm")==="1"});
  const values=params.getAll("wafer_count"), n=Number(values[0]);
  if(sample!==null || params.has("pm")) {
    $("strategyError").textContent="样本按原始片数仿真。请移除网址中的 wafer_count，或单独新开默认配方批次。";
  } else if(values.length!==1 || !/^[0-9]+$/.test(values[0]) || n<1 || n>50) {
    $("strategyError").textContent="wafer_count 请填写一个 1 至 50 之间的整数。";
  } else return request("open",{wafer_count:n});
  $("strategyError").hidden=false;
  $("connection").textContent="未启动仿真";
}
showTabFromURL();
openInitial();
requestAnimationFrame(tick);
