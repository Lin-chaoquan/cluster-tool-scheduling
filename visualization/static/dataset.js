// Dataset browsing has no simulation cursor. Opening a case starts a separate tab.
import { $,esc } from "./tool.js";
import { csv,saveFile } from "./reports.js";

const splits={all:"全部场景",train:"训练集",validation:"验证集",test:"测试集 TEST",stress:"压力集"};
const tags={control:"对照",vary:"逐腔变化",length:"批长变化",timing:"工时偏移",bottleneck:"单腔瓶颈"};
const pageSize=8;
const number=n=>n.toLocaleString("zh-CN");
let rows=[], matches=[], split="all", page=0, selected=null, loading=false, revision=0, pmAvailable=false;

async function query(op,id) {
  const response=await fetch("/api",{method:"POST",headers:{"Content-Type":"application/json"},
    body:JSON.stringify({op,id})});
  const result=await response.json();
  if(!response.ok) throw Error(result.error || "读取样本失败");
  return result;
}

function method(active) {
  $("dsMethod").hidden=!active;
  $("dsBrowser").hidden=active || !rows.length;
  for(const [id,on] of [["explainData",active],["browseData",!active]]) {
    $(id).classList.toggle("active",on);
    $(id).setAttribute("aria-pressed",String(on));
  }
}

export async function showDataset() {
  if(loading || rows.length) return;
  loading=true;
  $("dsMessage").textContent="正在读取场景清单…";
  $("dsMessage").hidden=false;
  $("dsExample").disabled=true;
  try {
    const data=await query("dataset");
    if(!data.available) throw Error(data.reason);
    rows=data.rows;
    pmAvailable=data.pm_available===true;
    $("dsWafers").value=data.default_wafer_count??"";
    const v2=rows.some(r=>r.split==="test");
    for(const item of document.querySelectorAll("#dsMethod [data-edition]"))
      item.hidden=item.dataset.edition!==(v2?"2":"1");
    $("dsSummary").textContent=`${v2?"V2 · ":""}${number(new Set(rows.map(r=>r.source_id)).size)} 个来源 · ${pmAvailable?"无故障与 PM 故障对照":"无故障"} · 0 秒释放`;
    $("dsMessage").hidden=true;
    $("dsExample").disabled=!rows.some(r=>r.split==="validation" && r.tag==="timing");
    $("dsSplits").classList.toggle("with-test",v2);
    const visible=Object.entries(splits).filter(([id])=>id!=="test" || v2);
    $("dsSplits").innerHTML=visible.map(([id,label])=>{
      const group=id==="all"?rows:rows.filter(r=>r.split===id);
      const wafers=group.reduce((sum,r)=>sum+r.total_wafers,0);
      return `<button data-split="${id}" ${group.length?"":"disabled"}>
        <span>${label}</span><strong>${number(group.length)}</strong><small>${number(wafers)} 片</small></button>`;
    }).join("");
    setSplit("all");
    method(!$("dsMethod").hidden);
  } catch(e) {
    $("dsMessage").textContent=e.message+"。请用 --dataset 指定含 manifest.csv 的增量目录或含各划分 *_manifest.json 的 AMEC 场景目录，然后重启服务。仍可查看生成算法。";
    method(true);
  } finally {loading=false;}
}

function trainingOverview(group) {
  const count=predicate=>number(group.filter(predicate).length);
  const sizes=group.map(r=>r.total_wafers);
  function range(values) {
    const lo=Math.min(...values), hi=Math.max(...values);
    if(lo===hi) return `${lo} 片`;
    return `${lo}–${hi} 片${values.every(n=>n%2===0)?"（偶数）":""}`;
  }
  const short=sizes.filter(n=>n<=25), long=sizes.filter(n=>n>25);
  const lengths=[short,long].filter(ns=>ns.length).map(ns=>
    `${range(ns)} · ${number(ns.length)} 批`);
  return `<h2>训练集概览 <span>全部 ${number(group.length)} 批 · 按清单统计</span></h2>
    <div class="ds-breakdown">
      <div><strong>每批片数</strong>${lengths.join("<br>")}</div>
      <div><strong>配方组合</strong>单配方 ${count(r=>!r.B)} 批 · 双配方 ${count(r=>r.B)} 批<br>
        其中 ${count(r=>r.B && Math.min(r.A,r.B)<=2)} 批的一种配方仅有 1–2 片</div>
      <div><strong>同一配方、同一道工序</strong>各兼容腔工时相同 · ${count(r=>r.tag==="control")} 批<br>
        各兼容腔工时有差异 · ${count(r=>r.tag==="vary")} 批</div>
    </div>
    <p>场景文件给出每片晶圆的配方、释放时间和各腔工时。模仿学习还需要单独的调度示范，记录每一步有哪些可选动作、示范策略选了哪一个。</p>`;
}

function setSplit(next,example=null) {
  split=next;
  if(example) $("dsWafers").value="";
  $("dsQuery").value=example?.source_id??"";
  document.querySelectorAll("[data-split]").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.split===split)));
  const group=rows.filter(r=>split==="all" || r.split===split);
  $("dsTraining").hidden=split!=="train";
  $("dsTest").hidden=split!=="test";
  if(split==="train") $("dsTraining").innerHTML=trainingOverview(group);
  const present=new Set(group.map(r=>r.tag));
  $("dsType").innerHTML='<option value="">全部变体</option>'+Object.entries(tags)
    .filter(([id])=>present.has(id)).map(([id,label])=>`<option value="${id}">${label}</option>`).join("");
  filter(example?.id);
}

function filter(preferredId) {
  const text=$("dsQuery").value.trim().toLowerCase(), tag=$("dsType").value;
  const size=$("dsWafers");
  matches=size.validity.valid?rows.filter(r=>(split==="all" || r.split===split) &&
    (!size.value || r.total_wafers===size.valueAsNumber) && (!tag || r.tag===tag) && r.id.includes(text)):[];
  page=0;
  showPage(preferredId);
}

function showPage(preferredId) {
  const visible=matches.slice(page*pageSize,(page+1)*pageSize);
  $("dsTable").innerHTML=visible.length?`<table>
    <thead><tr><th>来源编号</th><th>变体</th><th>片数</th><th>配比 A / B</th></tr></thead>
    <tbody>${visible.map(r=>`<tr data-case="${esc(r.id)}">
      <td><button aria-label="查看 ${esc(r.id)}">${esc(r.source_id)}</button></td>
      <td>${tags[r.tag]}</td><td>${r.total_wafers}</td>
      <td><div class="mix"><span><b style="width:${100*r.A/r.total_wafers}%"></b></span>${r.A} / ${r.B}</div></td>
    </tr>`).join("")}</tbody></table>`:$("dsWafers").validity.valid?
      '<p class="empty">未找到匹配场景，请清空片数或更换筛选条件。</p>':
      '<p class="empty" role="alert">片数请填写 1 至 50 之间的整数，留空显示全部片数。</p>';
  const pages=Math.ceil(matches.length/pageSize);
  $("dsCount").textContent=`共 ${number(matches.length)} 项`;
  $("dsPage").textContent=pages?`${page+1} / ${pages}`:"—";
  $("dsPrev").disabled=!page;
  $("dsNext").disabled=page+1>=pages;
  $("dsExport").disabled=!matches.length;
  select(preferredId??visible[0]?.id);
}

function matrix(scenario,base) {
  const header=Array.from({length:9},(_,i)=>`<th>PM${i+1}</th>`).join("");
  const cells=Object.entries(scenario.recipes).map(([k,times])=>{
    const values=times.map((t,i)=>{
      const prev=base?.recipes[k]?.[i], changed=prev!=null && prev!==t;
      const label=changed?`原工时 ${prev} 秒`:t?`${t} 秒`:"不兼容";
      return `<td title="${label}" class="${changed?"changed":t?"usable":""}">${t||"–"}</td>`;
    });
    return `<tr><th>${esc(k)}</th>${values.join("")}</tr>`;
  });
  return `<div class="scroll"><table class="matrix">
    <thead><tr><th></th><th colspan="4">首道工序</th><th colspan="5">末道工序</th></tr>
    <tr><th>配方</th>${header}</tr></thead><tbody>${cells.join("")}</tbody></table></div>`;
}

function differences(r,base) {
  if(!base || r.tag==="control") return r.split==="train"?
    "训练来源各有一个场景，使用当前配方的实际逐腔工时。":"切换上方变体，可对照同一来源的批长、工时与兼容腔变化。";
  if(r.tag==="length") return `相对对照，${base.total_wafers} → ${r.total_wafers} 片。按原配比近似取整，工时不变。`;
  const changes=[];
  for(const [k,times] of Object.entries(r.scenario.recipes)) {
    times.forEach((t,i)=>{
      const prev=base.scenario.recipes[k][i];
      if(prev!==t) changes.push(`${k} · PM${i+1} 从 ${prev} 秒改为${t?t+" 秒":"不兼容"}`);
    });
  }
  return changes.join("，")+"。";
}

async function select(id) {
  const rev=++revision, panel=$("dsInspector");
  selected=null;
  document.querySelectorAll("[data-case]").forEach(tr=>tr.classList.toggle("selected",tr.dataset.case===id));
  if(!id) {
    panel.removeAttribute("aria-busy");
    panel.innerHTML='<p class="empty">选择场景查看逐腔工时。</p>';
    return;
  }
  const row=rows.find(r=>r.id===id);
  const family=rows.filter(r=>r.source_id===row.source_id);
  const control=family.find(r=>r.tag==="control" && r.id!==id);
  panel.setAttribute("aria-busy","true");
  panel.innerHTML='<p class="empty">正在核对场景…</p>';
  try {
    const [r,base]=await Promise.all([query("sample",id),control?query("sample",control.id):null]);
    if(rev!==revision) return;
    selected=r;
    const variants=family.length>1?`<div class="segments">${family.map(s=>{
      const outside=$("dsWafers").value && s.total_wafers!==r.total_wafers;
      return `<button data-variant="${esc(s.id)}" aria-pressed="${s.id===id}" class="${s.id===id?"active":""}"
        ${outside?'disabled title="请先清空片数筛选，再查看不同片数的变体"':""}>${tags[s.tag]}${outside?" · "+s.total_wafers+" 片":""}</button>`;
    }).join("")}</div>`:"";
    panel.innerHTML=`<div class="panel-head"><h2>${esc(id)}</h2><span>${splits[r.split]} · ${tags[r.tag]}</span></div>
      <div class="ds-body">${variants}
        <div class="ds-facts"><b>${r.total_wafers} 片</b><span>配方 A × ${r.A}${r.B?`　B × ${r.B}`:""}</span>
        <span>FOUP 容量 ${r.total_wafers<=25?25:50}</span></div>
        <h3>逐腔工时 <span>秒 · 短横线表示不兼容</span></h3>
        ${matrix(r.scenario,base?.scenario)}
        <p class="ds-change">${esc(differences(r,base))}</p>
        <details><summary>原始 JSON 与校验信息</summary>
          <p>设备配置　${esc(r.config)}</p><p>SHA-256　${esc(r.sha256)}</p>
          <pre>${esc(JSON.stringify(r.scenario,null,2))}</pre>
        </details>
        <div class="ds-actions">
          <button id="dsSave" class="secondary">导出场景 JSON</button>
          <a href="/?sample=${encodeURIComponent(id)}" target="_blank" rel="noopener" class="primary">${pmAvailable?"无故障仿真":"新窗口仿真"} ↗</a>
          ${pmAvailable?`<a href="/?sample=${encodeURIComponent(id)}&amp;pm=1" target="_blank" rel="noopener" class="primary">PM 故障仿真 ↗</a>`:""}
        </div>
        ${pmAvailable?'<p class="muted">预览和导出只含无故障输入。选 PM 故障仿真后，故障发生时才会显示。</p>':""}
      </div>`;
  } catch(e) {
    if(rev===revision) panel.innerHTML=`<p class="empty" role="alert">${esc(e.message)}</p>`;
  } finally {
    if(rev===revision) panel.removeAttribute("aria-busy");
  }
}

$("dsSplits").onclick=e=>{
  const b=e.target.closest("[data-split]");
  if(b) setSplit(b.dataset.split);
};
$("dsTable").onclick=e=>{
  const row=e.target.closest("[data-case]");
  if(row) select(row.dataset.case);
};
$("dsInspector").onclick=e=>{
  if(e.target.id==="dsSave" && selected)
    saveFile(selected.id+".json",JSON.stringify(selected.scenario)+"\n","application/json");
  const b=e.target.closest("[data-variant]");
  if(b) select(b.dataset.variant);
};
$("dsQuery").oninput=$("dsWafers").oninput=$("dsType").onchange=()=>filter();
$("dsPrev").onclick=()=>{page--;showPage();};
$("dsNext").onclick=()=>{page++;showPage();};
$("dsExport").onclick=()=>{
  const headers=["split","source_id","tag","total_wafers","A","B","path","config","sha256"];
  const data=matches.map(r=>headers.map(k=>k==="path"?(r.path??`${r.split}/${r.id}.json`):r[k]));
  saveFile("manifest-"+split+".csv",csv([headers,...data]),"text/csv");
};
$("browseData").onclick=()=>{method(false);showDataset();};
$("explainData").onclick=()=>method(true);
$("dsExample").onclick=()=>{
  const example=rows.find(r=>r.id==="validation_0002_timing") || rows.find(r=>r.split==="validation" && r.tag==="timing");
  if(!example) return;
  method(false);
  setSplit("validation",example);
};
