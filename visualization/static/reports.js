import { $,colors,esc,num,pct,pms } from "./tool.js";

const lanes = [...pms,"TMA","TMB","EFEM","LL-A","LL-B","TBS-A.IN","TBS-A.OUT","TBS-B.IN","TBS-B.OUT"];
const key = {process:"加工",clean:"WLC 清洁",transfer:"取放 / 传输",rotate:"旋转",buffer:"缓冲",pressure:"切压",wait:"等待 / 占用",fault:"故障"};
export const legend = labels => Object.entries(labels).map(([id,label]) =>
  `<span><b style="background:${colors[id]}"></b>${label}</span>`).join("");
$("chartKey").innerHTML = legend(key);

let waferMode=false, page=0, comparisons=[], previousRuns=[], frame, full;
function scenarioLabel(f) {
  return f.label+(f.modified?" · 已改工时":"")+(f.intervened?" · 手动干预":"");
}
export function rememberRun(f) {
  if(!f.steps && !f.intervened) return;
  const {status,time,metrics,limits}=f;
  previousRuns.unshift({scenario:scenarioLabel(f),policy:f.policy_title,seed:f.seed,result:{status,time,metrics,limits}});
}
export function filters(f) {
  const options = Object.keys(f.wafers).map(id=>`<option>${esc(id)}</option>`);
  $("waferFilter").innerHTML='<option value="">全部晶圆</option>'+options.join("");
  page=0;
}
function gantt(f, width, exporting=false) {
  const selected=$("waferFilter").value;
  const rowIds=waferMode ? Object.keys(f.wafers).filter(id=>!selected || selected===id) : lanes;
  const seconds=Number($("range").value), lo=seconds?Math.max(f.time-seconds,0):0;
  const span=Math.max(f.time-lo,1);
  const left=106, right=width-38, row=34, top=exporting?111:40;
  const height=top+row*rowIds.length+14;
  const x=t=>left+(right-left)*(t-lo)/span;
  const label=(x,y,value,c="#556882",anchor="middle",size=13)=>`<text x="${x}" y="${y}" font-size="${size}" text-anchor="${anchor}" fill="${c}">${esc(value)}</text>`;
  let out=`<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" font-family="Segoe UI, Microsoft YaHei, sans-serif">
    <rect width="100%" height="100%" fill="white"/>`;
  if(exporting) {
    out+=label(18,32,`调度甘特图 · ${waferMode?"按晶圆":"按设备"} · ${num(lo)}–${num(f.time)} s`,"#17263d","start",18);
    out+=label(18,58,`${scenarioLabel(f)}　·　${f.policy_title}　·　${f.policy}　·　seed ${f.seed}`,undefined,"start");
    Object.keys(key).forEach((k,i)=>{
      const x=505+i*125;
      out+=`<rect x="${x}" y="21" width="11" height="11" fill="${colors[k]}" rx="3"/>`+label(x+17,32,key[k],undefined,"start");
    });
  }
  out+=label(20,top-14,waferMode?"晶圆":"设备",undefined,"start");
  rowIds.forEach((id,i)=>{
    const y=top+i*row;
    out+=`<path d="M0 ${y}H${width}" stroke="#edf1f7"/>`+label(20,y+22,id.length>11?id.slice(0,10)+"…":id,"#304767","start");
  });
  const approx=span/Math.max(2,Math.floor((right-left)/105));
  const scale=10**Math.floor(Math.log10(approx));
  const step=[1,2,2.5,5,10].find(n=>n*scale>=approx)*scale;
  for(let tick=Math.ceil(lo/step);tick*step<=lo+span;tick++){
    const t=tick*step;
    if (x(f.time)-x(t)<59) continue;
    out+=label(x(t),top-14,num(t)+" s")+`<path stroke="#dce4f0" stroke-dasharray="3 4" d="M${x(t)} ${top}V${height-14}"/>`;
  }
  f.timeline.forEach((b,index)=>{
    if(b.end<=lo || (selected&&!b.wafers.includes(selected))) return;
    if(waferMode && (b.kind==="clean" || b.label.includes("WLC"))) return;
    const a=x(Math.max(lo,b.start)), w=x(b.end)-a;
    if(w<=0) return;
    for (const id of waferMode?b.wafers:[b.device]) {
      const i=rowIds.indexOf(id);
      if(i<0) continue;
      const y=top+i*row+6, txt=waferMode?b.device:b.kind==="clean"?"WLC":b.wafers.join(" / ")||key[b.kind];
      // 晶圆取片阶段仍占用源端口，取片动作与源端口等待分别占上下半行。
      const offset=waferMode && b.label.startsWith("取片")?10:0;
      out+=`<g data-bar="${index}"><rect x="${a}" y="${y+offset}" width="${Math.max(.75,w-.9)}"
        height="${22-offset}" rx="${Math.min(w/4,4)}" fill="${colors[b.kind]}"/>`;
      if(w>txt.length*9+14 && !offset) out+=label(a+w/2,y+16,txt,"#fff");
      out+="</g>";
    }
  });
  out+=`<path stroke="#2963dc" stroke-width="1.4" d="M${x(f.time)} ${top-5}V${height-14}"/>`
    +label(right+16,top-14,num(f.time)+" s","#245fdb","end");
  return out+"</svg>";
}
function drawChart() {
  const width=Math.max($("chart").clientWidth,820);
  $("chart").innerHTML=gantt(frame,width);
}
export function barTip(index) {
  const b=frame.timeline[index];
  if(!b) return "";
  return `<div class="device-title"><strong>${b.device}</strong><b>${key[b.kind]}</b></div>
    <p>${esc(b.label)} ${b.action_id?"#"+b.action_id:""}</p>
    <p>关联晶圆　${esc(b.wafers.join("、")||"无")}</p>
    <p>${num(b.start)} – ${num(b.end)} s　·　${num(b.end-b.start)} s ${b.open?"（进行中）":""}</p>`;
}
const table=(headers,rows)=>`<table><thead><tr>${headers.map(h=>`<th>${h}</th>`).join("")}</tr></thead><tbody>`
  +rows.map(r=>"<tr>"+r.map(v=>`<td>${esc(v??"—")}</td>`).join("")+"</tr>").join("")+"</tbody></table>";

// 提示按钮保持在原节点上，播放期间刷新数值不会打断键盘焦点或轻触。
const limitHelp=$("limitHelp");
let helpSource, pinned=false, closeTimer;
function hideLimitHelp() {
  clearTimeout(closeTimer);
  limitHelp.hidden=true;
  helpSource=null;
  pinned=false;
}
function placeLimitHelp() {
  if(!helpSource) return;
  const r=helpSource.getBoundingClientRect();
  if(r.bottom<0 || r.top>innerHeight) return hideLimitHelp();
  const spaceBelow=innerHeight-r.bottom-18, spaceAbove=r.top-18;
  limitHelp.style.maxHeight=Math.max(80,spaceBelow,spaceAbove)+"px";
  const {offsetWidth:w,offsetHeight:h}=limitHelp;
  const top=h<=spaceBelow?r.bottom+8:r.top-h-8;
  limitHelp.style.left=Math.max(10,Math.min(r.left,innerWidth-w-10))+"px";
  limitHelp.style.top=Math.max(10,Math.min(top,innerHeight-h-10))+"px";
}
function openLimitHelp(source) {
  clearTimeout(closeTimer);
  helpSource=source;
  $("tip").hidden=true;
  limitHelp.hidden=false;
  placeLimitHelp();
}
function leaveLimitHelp() {
  // 允许鼠标跨过锚点与说明之间的空隙，继续阅读。
  clearTimeout(closeTimer);
  if(!pinned && !helpSource?.querySelector(":focus-visible")) closeTimer=setTimeout(hideLimitHelp,150);
}
for(const source of document.querySelectorAll(".limit-source")) {
  const button=source.querySelector("button");
  source.onpointerenter=e=>{if(e.pointerType!=="touch") openLimitHelp(source);};
  source.onpointerleave=leaveLimitHelp;
  button.onfocus=()=>{if(button.matches(":focus-visible")) openLimitHelp(source);};
  button.onclick=()=>{
    if(pinned) return hideLimitHelp();
    openLimitHelp(source);
    pinned=true;
  };
}
limitHelp.onpointerenter=()=>clearTimeout(closeTimer);
limitHelp.onpointerleave=leaveLimitHelp;
for(const event of ["pointerdown","focusin"]) {
  document.addEventListener(event,e=>{
    if(helpSource && !helpSource.contains(e.target) && !limitHelp.contains(e.target)) hideLimitHelp();
  });
}
document.addEventListener("keydown",e=>{if(e.key==="Escape") hideLimitHelp();});
document.addEventListener("scroll",e=>{
  if(helpSource && e.target!==limitHelp) {
    if(helpSource.querySelector(":focus-visible")) placeLimitHelp();
    else hideLimitHelp();
  }
},true);
window.addEventListener("resize",placeLimitHelp);
window.addEventListener("hashchange",hideLimitHelp);

function updateLimitHelp({limits:l,metrics:m}) {
  const title=l.available?`无故障时，${m.total} 片至少需要 ${num(l.lower_s)} 秒`:"本批暂时无法估算";
  const result=l.optimal?"同样条件下已有方案达到这个时间，已证明最优。":
    l.feasible_s!=null?`已有方案用 ${num(l.feasible_s)} 秒完成。能否再缩短到 ${num(l.lower_s)} 秒仍未知。`:
    "暂无同条件的已验证用时。设备之间可能互相等待，实际用时可能更长。";
  const html=`<strong>${title}</strong>
    <p>FIFO 决定先做哪一片。理论值只看这批晶圆的工序和设备能力，换调度算法不会改变它。</p>
    ${l.available?`<div><span>按 TMA 估算 <b>${num(l.arm_s)} 秒</b></span><span>按加工腔估算 <b>${num(l.pm_s)} 秒</b></span></div>
      <p>不同设备可以同时工作，整批要满足所有限制，所以取最长时间。每小时有 3600 秒，本批上限为 3600 × ${m.total} ÷ ${num(l.lower_s)} ≈ ${l.batch_wph.toFixed(2)} WPH。</p>
      <p>${result}</p>`:`<p>${esc(l.reason)}</p>`}
    ${l.observed_fault && l.available?"<p>本次已发生故障，仅保留无故障参考。</p>":""}`;
  if(limitHelp.innerHTML!==html) limitHelp.innerHTML=html;
  placeLimitHelp();
}

function limitsStrip(f) {
  const l=f.limits;
  $("limitStrip").hidden=false;
  $("stripTitle").textContent=l.observed_fault?"无故障参考":"性能上限";
  $("stripTime").textContent=l.available?num(l.lower_s)+" s":"—";
  const details=l.available?[
    `批次上限 <b>${l.batch_wph.toFixed(2)} WPH</b>`,
    `稳态上限 <b>${l.steady_wph.toFixed(2)} WPH</b>`,
    l.gap!=null?`比理论值多用 <b>${pct(l.gap)}</b>`:
      l.feasible_s!=null?`${l.optimal?"已证最优":"已验证用时"} <b>${num(l.feasible_s)} s</b>`:null
  ]:[esc(l.reason)];
  $("stripMetrics").innerHTML=details.filter(Boolean).map(d=>`<span>${d}</span>`).join("");
}

function limitsPanel(f) {
  const l=f.limits, m=f.metrics;
  $("limitNotes").hidden=!l.available;
  $("limitLabel").textContent=l.observed_fault?"已发生故障 · 仅供无故障参考":"无故障基准 · 全批良品";
  $("limitValues").hidden=!l.available;
  $("floorTime").textContent=l.available?num(l.lower_s)+" s":"—";
  if(!l.available) {
    $("floorBar").style.width="0";
    $("limitRuns").textContent="";
    $("limitExplanation").textContent=l.reason;
    return;
  }
  const rows=[];
  if(l.feasible_s!=null) rows.push([l.optimal?"已证最优":"已验证用时",l.feasible_s,"verified"]);
  const valid=l.gap!=null;
  rows.push([m.makespan_s==null?"当前已用":"本次用时",m.makespan_s??m.elapsed_s,valid?"run":"partial"]);
  const max=Math.max(l.lower_s,...rows.map(r=>r[1]));
  $("floorBar").style.width=100*l.lower_s/max+"%";
  $("limitRuns").innerHTML=rows.map(([label,value,kind])=>`<div class="limit-bar">${label}
    <div class="track"><div class="${kind}" style="width:${100*value/max}%"></div></div>
    <b>${num(value)} s</b></div>`).join("");
  const reason=l.observed_fault?"记录含故障":m.damaged_count||m.residence_violation_count?"存在损坏或违规":
    f.status==="ready"?"待整批完工":"未全批合格";
  const note=l.optimal?"仿真已达到这个用时，证明这批无法再缩短。":
    l.feasible_s!=null?`相同条件下，已有方案用 ${num(l.feasible_s)} 秒完成仿真。理论值能否达到仍未知。`:
    "实际调度可能需要更久。";
  $("limitExplanation").textContent=`整批至少需要 ${num(l.lower_s)} 秒。${note}`;
  $("limitValues").innerHTML=`
      <div>批次吞吐上限<strong>${l.batch_wph.toFixed(2)}</strong>WPH</div>
      <div>稳态吞吐上限<strong>${l.steady_wph.toFixed(2)}</strong>WPH</div>
      <div>比理论值多用<strong>${valid?pct(l.gap):"—"}</strong>${valid?num(m.makespan_s-l.lower_s)+" 秒":reason}</div>
    `;
  const stages=l.pm_stages_s;
  const terms=stages?[l.arm_s,...stages]:[l.arm_s,l.pm_s];
  $("limitMath").textContent=`最大值 (${terms.map(num).join("，")}) = ${num(l.lower_s)} 秒`;
  $("limitReason").textContent=`依次按 ${stages?"TMA 搬运、首道加工腔、末道加工腔":"TMA 搬运、加工腔"}估算整批用时。各设备能并行工作，所以取最大值。限制本批的是${l.bottleneck}。`;
  $("limitRate").textContent=`3600 × ${m.total} ÷ ${num(l.lower_s)} ≈ ${l.batch_wph.toFixed(2)} WPH`;
  $("rateReason").textContent=`一小时有 3600 秒。${l.feasible_s!=null?
    `已有定时方案用 ${num(l.feasible_s)} 秒完成，折合 ${(3600*m.total/l.feasible_s).toFixed(2)} WPH。`:
    "本批尚无同条件的已验证方案，理论值不保证可达。"}`;
}

function benchmark() {
  const f=frame, m=f.metrics;
  limitsPanel(f);
  $("origin").textContent=`${f.policy_title}　·　${f.policy}　·　seed ${f.seed}　·　${f.steps} 次决策`;
  const data=[
    ["总体完工时间",m.makespan_s==null?"未完工":num(m.makespan_s)+" s"],["良品吞吐率",m.wph.toFixed(2)+" WPH"],
    ["良品回盒",m.completed+" / "+m.total],["完成率",pct(m.completion_rate)],
    ["加工中断",m.processing_interruptions+" 次"],["故障回盒",m.fault_returns+" 次"],
    ["待重投",m.pending_reentry_count+" 片"],["驻留超时",num(m.residence_overtime_s)+" s"],
    ["驻留违规",m.residence_violation_count+" 次"],["损坏",m.damaged_count+" 片"],
    ["已隔离",m.disposed_count+" 片"],["全批良品",m.all_successful?"是":f.status==="finished"?"否":"未完工"],
    ["已用时间",num(m.elapsed_s)+" s"],["报废",m.scrapped_count+" 片"],
    ["WLC 清洁时间",num(f.rules.clean_s)+" s"],["驻留上限",num(f.rules.residence_limit_s)+" s"],
    ["中断处理",f.rules.processing_fault==="resume"?"回盒续作":"回盒重做"],["决策上限","10,000"]
  ];
  $("metrics").innerHTML=data.map(([k,v])=>`<div>${k}<strong>${v}</strong></div>`).join("");
  $("util").innerHTML=lanes.map(id=>{
    const pm=pms.includes(id), lock=id.startsWith("LL"), slot=id.includes(".");
    const secs=f.timeline.filter(b=>b.device===id && (lock||slot||b.kind!=="wait")).reduce((s,b)=>s+b.end-b.start,0);
    const ratio=pm?m.pm_utilization[id]:f.time?secs/f.time:0;
    return `<div><b>${id}</b><span>${pm?"利用":lock?"切压及占用":slot?"占用":"动作"}</span>
      <div class="track"><div style="width:${100*ratio}%;background:${pm?colors.process:colors.transfer}"></div></div>
      <b>${pct(ratio)}</b></div>`;
  }).join("");
  const n=comparisons.length, failed=comparisons.filter(row=>row.result.status!=="finished").length;
  $("clear").hidden=!n&&!previousRuns.length;
  $("summary").textContent=`本页历史 ${previousRuns.length} 条`+(n?` · 导入 ${n} 条，未正常结束 ${failed} 条（${pct(failed/n)}）`:"");
  const rows=[{scenario:scenarioLabel(f),policy:f.policy_title,seed:f.seed,result:f},...previousRuns,...comparisons];
  $("comparison").innerHTML=table(["来源","场景","策略","Seed","状态","已用 (s)","良品","工期 (s)","理论最短用时 (s)","比理论值多用","WPH","损坏","违规","超时 (s)"],
    rows.map(({scenario,policy,seed,result:r},i)=>{
      const m=r.metrics;
      const source=!i?"当前":i<=previousRuns.length?"历史":"导入";
      return [source,scenario,policy,seed,r.status==="ready"?"未完工":r.status,num(m?.elapsed_s??r.time),
        m?m.completed+"/"+m.total:"—",num(m?.makespan_s),
        source==="导入"||r.limits?.observed_fault?"—":num(r.limits?.lower_s),
        source!=="导入"&&r.limits?.gap!=null?pct(r.limits.gap):"—",
        m?.wph?.toFixed(2),m?.damaged_count,m?.residence_violation_count,num(m?.residence_overtime_s)];
    }));
}
function logRows() {
  const query=$("query").value.trim().toLowerCase();
  return frame.logs.map(e=>[e.time,e.device_id||e.actuator_id,
    Object.values(e.occupied_slots||{}).join(" / ")||e.wafer_id,e.action_id?"#"+e.action_id:null,e.detail])
    .filter(row=>!query || row.join(" ").toLowerCase().includes(query));
}
const titles=["时刻 (s)","设备","关联晶圆","动作号","事件详情"];
function showLogs() {
  const rows=logRows().reverse(), pages=Math.max(1,Math.ceil(rows.length/30));
  $("count").textContent=`共 ${rows.length} 条`;
  page=Math.min(page,pages-1);
  $("logs").innerHTML=rows.length?table(titles,rows.slice(page*30,page*30+30)):'<p class="empty">未找到匹配事件</p>';
  $("prev").disabled=page===0;
  $("next").disabled=page>=pages-1;
  document.querySelector("#pager span").textContent=(page+1)+" / "+pages;
}
export function showReports(f,tab) {
  frame=f;
  if(tab==="monitor") limitsStrip(f);
  if(tab==="monitor" || tab==="benchmark") updateLimitHelp(f);
  full=tab==="gantt";
  if(!full && tab!=="monitor") {
    if(tab==="benchmark") benchmark();
    if(tab==="events") showLogs();
    return;
  }
  $("viewChart").hidden=full;
  $("saveChart").hidden=$("chartKey").hidden=!full;
  drawChart();
}
export function csv(rows) {
  return "\ufeff"+rows.map(row=>row.map(value=>{
    let s=String(value??"");
    if(typeof value==="string" && /^[=+\-@\t\r]/.test(s)) s="'"+s;
    return '"'+s.replaceAll('"','""')+'"';
  }).join(",")).join("\r\n");
}
export function download(type) {
  if (!frame) return;
  const f=frame;
  let filename, contents, mime;
  if(type==="svg"){
    filename="gantt.svg"; contents=gantt(f,1600,true); mime="image/svg+xml";
  } else if(type==="csv"){
    filename="events.csv"; contents=csv([titles,...logRows()]); mime="text/csv";
  } else if(type==="history"){
    const rows=Object.values(f.wafers), keys=Object.keys(rows[0]);
    filename="wafers.csv"; contents=csv([keys,...rows.map(w=>keys.map(k=>w[k]))]); mime="text/csv";
  } else {
    filename="report.json"; contents=JSON.stringify(f,null,2); mime="application/json";
  }
  saveFile(filename,contents,mime);
}
export function saveFile(filename,contents,mime) {
  const a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob([contents],{type:mime+";charset=utf-8"}));
  a.download=filename;
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),2000);
}
$("prev").onclick=()=>{page--;showLogs();};
$("next").onclick=()=>{page++;showLogs();};
$("query").oninput=()=>{page=0;showLogs();};
$("waferFilter").onchange=$("range").onchange=drawChart;
for (const id of ["byDevice","byWafer"]) $(id).onclick=()=>{
  waferMode=id==="byWafer";
  $("byDevice").classList.toggle("active",!waferMode);
  $("byWafer").classList.toggle("active",waferMode);
  drawChart();
};
$("import").onclick=()=>$("results").click();
$("results").onchange=async event=>{
  const file=event.target.files[0];
  if(!file) return;
  try {
    const bytes=new Uint8Array(await file.arrayBuffer());
    // Windows PowerShell 将重定向输出写为带 BOM 的 UTF-16LE。
    const input=new TextDecoder(bytes[0]===255 && bytes[1]===254?"utf-16le":"utf-8").decode(bytes);
    const records=input.trim().split(/\r?\n/).filter(Boolean).map(line=>JSON.parse(line));
    if(!records.length || records.some(r=>{
      const result=r?.result, m=result?.metrics;
      if(typeof r?.policy!=="string" || typeof r.scenario!=="string" || !Number.isInteger(r.seed)) return true;
      if(result?.status==="error") return m!=null;
      return !["finished","step_limit","blocked"].includes(result?.status)
        || !Number.isFinite(m?.wph) || !Number.isFinite(m?.residence_overtime_s)
        || (m.makespan_s!==null && !Number.isFinite(m.makespan_s))
        || ((m.elapsed_s??result.time)!=null && !Number.isFinite(m.elapsed_s??result.time));
    })) throw Error();
    comparisons=comparisons.concat(records);
    benchmark();
  } catch {
    $("summary").textContent="导入失败，请使用 benchmark 输出的 JSON Lines 文件。";
  } finally { event.target.value=""; }
};
$("clear").onclick=()=>{comparisons=[];previousRuns=[];benchmark();};
$("saveChart").onclick=()=>download("svg");
$("saveLog").onclick=()=>download("csv");
window.addEventListener("resize",()=>{if(frame && !$("schedule").hidden)drawChart();});
