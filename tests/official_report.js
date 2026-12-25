"use strict";
// 页面只读导出的事实。表格由 textContent 构建，离线查看不依赖服务器。
const $ = id => document.getElementById(id);
const {created, labels, runs, probes, cases, residence, clean} = JSON.parse($("data").textContent);
const batches = runs.filter(r => !r.name.startsWith("path-"));
const paths = runs.filter(r => r.name.startsWith("path-"));
const failures = [...runs, ...probes].filter(r => r.error);
const title = r => r.case ? labels[r.case] + " · " + r.title : r.title;
const verdict = r => r.error ? "异常" : "通过";
const eid = n => "E" + String(n).padStart(4,"0");
const did = n => "D" + String(n).padStart(3,"0");
const groupKey = r => (r.case || "timing") + "/" + r.name;
const press = (id, yes) => $(id).setAttribute("aria-pressed", String(yes));
function el(tag, text, cls) {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    if (cls) node.className = cls;
    return node;
}
function button(text, click) {
    const node = el("button",text,"link");
    node.onclick = click;
    return node;
}
function row(id, values) {
    const tr = $(id).insertRow();
    for (const value of values) tr.insertCell().append(value ?? "—");
    return tr;
}
function options(id, pairs) {
    $(id).replaceChildren(...pairs.map(([key,text]) => new Option(text,key)));
}
function label(main, detail) {
    const block = el("div");
    block.append(el("b",main),el("small",detail));
    return block;
}
function setOverview() {
    $("stamp").textContent = created + "　·　全部时刻和时长以秒计";
    $("result").textContent = batches.length + " 批　/　" + paths.length + " 条单片路径　/　"
        + probes.length + " 项边界测试　" + (failures.length ? failures.length + " 项异常" : "全部通过");
    $("result").className = failures.length ? "bad" : "ok";
    for (const r of batches) {
        const m = r.metrics, stay = r.rows.flatMap(w => [w.首道驻留,w.末道驻留]);
        const tr = row("overview",[button(title(r),()=>{ choose(r); $("compare").open=false; }),
            m.completed+"/"+m.total, m.makespan_s, r.expected, m.wph.toFixed(3),
            stay.length ? Math.max(...stay) : null,m.residence_violation_count,m.damaged_count,verdict(r)]);
        tr.lastChild.className = r.error ? "bad" : "ok";
    }
    options("scene",Object.entries(labels));
    options("test",probes.map(r => [r.name, r.title + " · " + verdict(r)]));
    $("matrix").textContent = "兼容单片路径通过数　" + Object.keys(labels).map(key=>{
        const subset=paths.filter(r=>r.case===key);
        return labels[key]+"　"+subset.filter(r=>!r.error).length+"/"+subset.length;
    }).join("　·　");
    $("rules").textContent = "加工结束到实际取出最多 "+residence+" s。离腔后清洁 "+clean+
        " s，清洁期间禁止接片。时序边界仅核对局部过程，晚一个浮点刻度取出时，预期判损一次。";
}
let current, page, groups, pair;
function showMetrics(r) {
    const m=r.metrics, root=$("metrics");
    root.classList.toggle("long",!m);
    root.replaceChildren();
    const lead=el("div");
    lead.append(el("h2",title(r)),el("small",r.error?"核对异常":m?"实测与手算一致":"符合预期",r.error?"bad":"ok"));
    root.append(lead);
    if (m) {
        const stays=r.rows.flatMap(w=>[w.首道驻留,w.末道驻留]);
        root.append(label((m.makespan_s??"—")+" s","工期 · 手算 "+r.expected+" s"),
            label(m.completed+" / "+m.total,"良品回盒 · 损坏 "+m.damaged_count+" 片"),
            label(m.wph.toFixed(2),"每小时良品数"),
            label(stays.length ? Math.max(...stays)+" s" : "—","最长驻留 · 违规 "+m.residence_violation_count+" 次"));
    } else {
        for (const [kind,text] of [["processing_completed","完工"],["pick_completed","实际离腔"],
                                   ["damaged","判损"],["recovery","恢复"]]) {
            const event=r.trace.find(x=>x[4]===kind && (kind!=="pick_completed" || x[5].includes("PM1")));
            root.append(label(event ? event[1]+" s" : "—",text));
        }
    }
    $("alert").hidden=!r.error;
    $("alert").textContent=r.error;
    $("recipes").textContent=r.case ? "本场景 PM1 至 PM9 工时（0 表示不兼容）　"+
        Object.entries(cases[r.case]).map(([k,times])=> k+"　"+times.join(" / ")).join("　　") : "";
}
function showBoard() {
    const rows=current.rows || [];
    $("board").hidden=!rows.length;
    groups=[];
    const size=current.name==="paired"?2:1;
    for (let i=0;i<rows.length;i+=size) groups.push(rows.slice(i,i+size));
    options("pair",groups.map((g,i)=>[i, "第 "+(i+1)+" 组　"+g.map(w=>w.晶圆).join("、")]));
    $("wafers").replaceChildren();
    $("all").open=false;
    $("allTitle").textContent="查看全部 "+rows.length+" 片的进出顺序与里程碑";
    for(const [i,w] of rows.entries()) {
        row("wafers",[button(w.晶圆,()=>{
            showPair(Math.floor(i/size)); $("all").open=false; selectWafer(w.晶圆);
            $("board").scrollIntoView();
        }),w.配方,w.出盒,spanText(w,"首道"),w.首道驻留,w.进缓冲,spanText(w,"末道"),w.末道驻留,w.退缓冲,w.回盒]);
    }
}
const spanText = (w,stage) => w[stage]+"  "+w[stage+"开工"]+"–"+w[stage+"完工"];
function showPair(index) {
    pair=groups[index] || [];
    $("pair").value=String(index);
    $("prev").disabled=index===0;
    $("next").disabled=index+1>=groups.length;
    $("chart").replaceChildren();
    $("parts").replaceChildren();
    if (!pair.length) return;
    const start=Math.min(...pair.map(w=>w.出盒));
    const end=Math.max(...pair.flatMap(w=>[w.回盒,w.首道清洁结束,w.末道清洁结束]));
    const percent=t=>100*t/(end-start)+"%";
    const axis=el("div",null,"axis"), scale=el("div",null,"scale");
    for(let i=0;i<=4;i++) scale.append(el("span",start+(end-start)*i/4));
    axis.append("出盒 (s)",scale,el("span","回盒 (s)","end"));
    $("chart").append(axis);
    for (const w of pair) {
        const line=el("div",null,"track"), track=el("div",null,"rail");
        const begin=el("div"), finish=label(w.回盒,"在制 "+(w.回盒-w.出盒)+" s");
        finish.className="end";
        begin.append(button(w.晶圆,()=>selectWafer(w.晶圆)),el("small",w.配方+" · "+w.出盒+" s"));
        function bar(a,b,cls,text,caption) {
            const mark=el("span",text,cls);
            mark.style.left=percent(a-start);
            mark.style.width=percent(b-a);
            if (text) mark.dataset.pm=text.split(" ")[0];
            mark.title=caption+"　"+a+"–"+b+" s　用时 "+(b-a)+" s";
            track.append(mark);
        }
        bar(w.出盒,w.回盒,"transit","","在制");
        for (const [stage,buf,cls] of [["首道","进缓冲","first"],["末道","退缓冲","second"]]) {
            const a=w[stage+"开工"], b=w[stage+"完工"], left=w[stage+"离腔"];
            bar(a,b,cls,w[stage]+" · "+(b-a)+" s",w[stage]+" 加工");
            bar(b,left,"stay","",w[stage]+" 驻留");
            bar(left,w[stage+"清洁结束"],"wash","",w[stage]+" 离腔后清洁");
            bar(w[buf+"开始"],w[buf+"就绪"],"buffer","",w[buf]);
        }
        line.append(begin,track,finish);
        $("chart").append(line);
        const wlc=stage=>w[stage+"驻留"]+" s / "+w[stage+"离腔"]+"–"+w[stage+"清洁结束"];
        const buffer=stage=>w[stage]+" "+w[stage+"开始"]+"–"+w[stage+"就绪"];
        row("parts",[w.晶圆,w.进片槽+" → "+w.退片槽,spanText(w,"首道"),wlc("首道"),buffer("进缓冲"),
            spanText(w,"末道"),wlc("末道"),buffer("退缓冲")]);
    }
    const returned=[...pair].sort((a,b)=>a.回盒-b.回盒);
    $("route").textContent="回盒顺序　"+returned.map(w=>w.晶圆+"（"+w.回盒+" s）").join(" → ")+
        (returned[0]!==pair[0]?"　后进先出。":"　")+"点击片号可单独核对该片的事件。";
}

const categories = [
    ["异常", "alert", /fault|recovery|damaged|scrapped|rejected|return_required/],
    ["加工", "pm", /^processing/],
    ["清洁", "clean", /^cleaning/],
    ["切压", "lock", /^(switch|pressure_changed)$/],
    ["缓冲", "lock", /^buffer/],
    ["返回", "", /^boundary$/],
    ["批次", "", /^(release|initialized|batch_completed)$/],
    ["搬运", "", /.*/],
];
const category = kind => categories.find(c=>c[2].test(kind));
function switchTab(decisions) {
    press("eventTab",!decisions); press("decisionTab",decisions);
    $("eventView").hidden=decisions;
    $("decisionView").hidden=!decisions;
    if (!decisions) { render(); return; }
    $("count").textContent=current.decisions.length+" 次联合决策 · 按发令时刻排列";
    if (!$("decisions").rows.length) showDecisions();
}
function resetFilters(filter,term="") {
    $("wafer").value=filter;
    $("search").value=term;
    $("device").value="";
    $("kind").value="";
    $("hide").checked=filter!=="";
    switchTab(false);
}
function selectWafer(id) {
    resetFilters(id);
    $("log").scrollIntoView();
}
function matches(term, event) {
    if(!term) return true;
    const [seq,t,d,ids,kind,text,action,slot,step]=event;
    if (/^#\d+$/.test(term)) return action===Number(term.slice(1));
    if (/^d\d+$/.test(term)) return step===Number(term.slice(1));
    if (/^e\d+$/.test(term)) return seq===Number(term.slice(1));
    if (term.startsWith("t=")) return String(t)===term.slice(2).trim();
    return [t,d,...ids,kind,text,slot].join(" ").toLowerCase().includes(term);
}
function render() {
    const wid=$("wafer").value, term=$("search").value.toLowerCase().trim();
    const selected=wid==="pair"?pair.map(w=>w.晶圆):wid?[wid]:[];
    const target=$("device").value, filter=$("kind").value, hide=$("hide").checked;
    $("events").replaceChildren();
    let previous;
    for(const event of current.trace) {
        const [seq,t,device,ids,kind,text,action,slot,step]=event;
        if ((target && target!==device) || (hide && kind==="boundary")) continue;
        if (selected.length && !ids.some(id=>selected.includes(id))) continue;
        const [name,cls]=category(kind);
        if ((filter && filter!==name) || !matches(term,event)) continue;
        const showStep=step?button(did(step),()=>locateStep(step)):null;
        const actionButton=action?button("#"+action,()=>resetFilters("","#"+action)):null;
        const summary=ids.length===1 && text.startsWith(ids[0]+" ")?text.slice(ids[0].length+1):text;
        const detail=slot?summary+" · "+slot:summary;
        const clock=button(t,()=>resetFilters("","t="+t));
        clock.title="联查 "+t+" 秒的全部事件";
        const tr=row("events",[eid(seq),clock,showStep,device||"系统",ids.join(" / ")||"—",
            el("span",name,"tag "+cls),actionButton,detail]);
        tr.classList.toggle("later",previous!==t);
        if(kind==="boundary") tr.classList.add("minor");
        previous=t;
    }
    $("empty").hidden=!!$("events").rows.length;
    $("count").textContent="显示 "+$("events").rows.length+" / "+current.trace.length+" 条事件";
    $("traceBox").scrollTop=0;
}
function locateStep(step) {
    switchTab(true);
    const target=$("decisions").rows[step-1];
    for(const tr of $("decisions").rows) tr.classList.toggle("selected",tr===target);
    const box=$("decisionBox");
    box.scrollTop+=target.getBoundingClientRect().top-box.getBoundingClientRect().top-45;
}
function showDecisions() {
    const fmt=command=>command?command.filter(x=>x!=null).join(" "):"—";
    current.decisions.forEach(([start,planned,time,reason,commands,candidates],i)=>{
        const id=did(i+1), details=el("details");
        if (candidates) {
            const counts=Object.values(candidates).map(items=>items.length);
            details.append(el("summary","候选 "+counts.join(" / ")));
            for(const [actor,items] of Object.entries(candidates)) {
                details.append(el("p",actor+"　"+(items.map(fmt).join("，")||"无候选")));
            }
        }
        const tr=row("decisions",[button(id,()=>resetFilters("",id)), start,
            ...["EFEM","TMA","TMB"].map(actor=>fmt(commands[actor])),planned,
            time==null?"未返回":time+" · "+reason,details]);
        if (time!==planned) tr.className="bad";
    });
}
function setPaths() {
    const subset=paths.filter(r=>r.case===$("scene").value);
    options("path",subset.map(r=>[r.name,r.name+"　"+r.title+"　"+verdict(r)]));
}
function choose(r) {
    current=r;
    page=!r.case?"probe":r.name.startsWith("path-")?"singlePath":"batch";
    for(const key of ["batch","singlePath","probe"]) press(key,key===page);
    $("scene").hidden=page==="probe";
    $("mode").hidden=page!=="batch";
    $("path").hidden=page!=="singlePath";
    $("test").hidden=page!=="probe";
    if (r.case) $("scene").value=r.case;
    setPaths();
    if(page==="batch") $("mode").value=r.name;
    if(page==="singlePath") $("path").value=r.name;
    if(page==="probe") $("test").value=r.name;
    [...$("overview").rows].forEach((tr,i)=>tr.classList.toggle("selected",batches[i]===r));
    showMetrics(r);
    showBoard();
    showPair(0);
    $("decisionTab").hidden=!r.decisions?.length;
    $("decisions").replaceChildren();
    $("decisionBox").scrollTop=0;
    const ids=[...new Set(r.trace.flatMap(e=>e[3]))].sort();
    options("wafer",[["","全部晶圆"],...(groups.length?[["pair","当前组晶圆"]]:[]),...ids.map(id=>[id,id])]);
    const devices=[...new Set(r.trace.map(e=>e[2]).filter(Boolean))].sort();
    options("device",[["","全部设备"],...devices.map(d=>[d,d])]);
    resetFilters(groups.length?"pair":"");
    if(page==="probe") {
        $("hide").checked=true;
        render();
    }
}
function changeGroup(index) {
    showPair(index);
    resetFilters("pair");
}
setOverview();
options("kind",[["","所有类型"],...categories.map(([name])=>[name,name])]);
$("batch").onclick=()=>choose(batches.find(r=>r.case===$("scene").value && r.name===$("mode").value));
$("singlePath").onclick=()=>choose(paths.find(r=>r.case===$("scene").value && r.name===$("path").value));
$("probe").onclick=()=>choose(probes.find(p=>p.name===$("test").value));
$("scene").onchange=()=>{setPaths(); $(page).click()};
$("path").onchange=()=>$("singlePath").click();
$("test").onchange=()=>$("probe").click();
$("mode").onchange=()=>$("batch").click();
$("pair").onchange=()=>changeGroup(Number($("pair").value));
$("prev").onclick=()=>changeGroup(Number($("pair").value)-1);
$("next").onclick=()=>changeGroup(Number($("pair").value)+1);
$("eventTab").onclick=()=>switchTab(false);
$("decisionTab").onclick=()=>switchTab(true);
$("clear").onclick=()=>resetFilters("");
$("device").onchange=$("hide").onchange=render;
$("wafer").onchange=()=>{
    const index=groups.findIndex(g=>g.some(w=>w.晶圆===$("wafer").value));
    if(index>=0) showPair(index);
    render();
};
$("kind").onchange=()=>{
    if($("kind").value==="返回") { $("hide").checked=false; $("wafer").value=""; }
    render();
};
$("search").oninput=()=>{
    if(/^(?:[de]\d+$|t=)/i.test($("search").value.trim())) {
        $("hide").checked=false;
        $("wafer").value="";
    }
    render();
};
choose([...runs,...probes].find(r=>groupKey(r)===location.hash.slice(1)) || failures[0] ||
    batches.find(r=>groupKey(r)==="mix1/paired") || batches[0]);
