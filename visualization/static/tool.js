// SVG 尺寸只描述示意图。朝向、目标、手中晶圆和工时都来自相同的 DES 快照。
export const $ = id => document.getElementById(id);
export const esc = value => String(value ?? "").replace(/[&<>"']/g, c =>
  ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c]);
export const num = n => n == null ? "—" : Number(n.toFixed(3)).toString();
export const pct = x => (x*100).toFixed(1) + "%";
export const pms = Array.from({length:9}, (_,i) => "PM"+(i+1));
export const colors = {
  process:"#0da683", transfer:"#3679ef", clean:"#9261df", wait:"#e89923", idle:"#94a3b8",
  fault:"#ed5260", rotate:"#659bfa", buffer:"#2ba9bf", pressure:"#7487b1"
};
const shades = {
  process:"#ecfbf6", transfer:"#edf4ff", clean:"#f5f0ff",
  wait:"#fff8e8", idle:"#f8fafc", fault:"#fff0f2"
};
const names = {
  IDLE:"空闲", PROCESSING:"加工中", CLEANING:"清洁中", AWAITING_PICKUP:"待取片",
  CLEANING_PAUSED:"清洁暂停", AWAITING_RETURN:"中断待回盒", EMPTY:"空闲",
  READY_FOR_PICKUP:"待取片", BUFFERING:"缓冲中", ATMOSPHERIC:"大气压", VACUUM:"真空",
  VENTING:"回气中", PUMPING_DOWN:"抽真空", ROTATING:"旋转中", PICKING:"取片中",
  PLACING:"放片中", TRANSPORTING:"运输中", UNLOADING:"退片中", RETURNING:"回盒中",
  RETURNING_FOR_REENTRY:"故障回盒", DISPOSING:"清退中", FAULT:"故障"
};
function kind(d) {
  if (d.is_faulted) return "fault";
  if (d.state === "PROCESSING") return "process";
  if (d.state === "CLEANING") return "clean";
  if (["AWAITING_PICKUP","READY_FOR_PICKUP","AWAITING_RETURN"].includes(d.state)
    || d.wafer_count || d.state==="IDLE" && d.held_wafer_id) {
    if (d.scheduled_end_at_s == null) return "wait";
  }
  return ["IDLE","EMPTY","ATMOSPHERIC","VACUUM"].includes(d.state) ? "idle" : "transfer";
}
function status(d) {
  return d.state === "IDLE" && d.held_wafer_id ? "持片等待" : names[d.state] || d.state;
}
function progress(d,f) {
  if (d.state === "AWAITING_PICKUP") return 1;
  if (["CLEANING","CLEANING_PAUSED"].includes(d.state)) return 1 - d.remaining_time_s / f.rules.clean_s;
  if (d.state === "AWAITING_RETURN") {
    return 1 - f.wafers[d.current_wafer_id].remaining_processing_s / d.processing_duration_s;
  }
  if (d.scheduled_end_at_s == null) return null;
  return Math.min(1, d.state_elapsed_s / (d.scheduled_end_at_s - d.state_started_at_s));
}
const fillBar = (value,c) => `<div class="track"><div style="background:${c};width:${value*100}%"></div></div>`;

export function deviceInfo(f,id) {
  if(id==="TBS-A" || id==="TBS-B") {
    return ["IN","OUT"].map(s=>deviceInfo(f,id+"."+s)).join("");
  }
  const d = f.devices[id], pm = pms.includes(id), tm = id.startsWith("TM");
  const c = colors[kind(d)], ratio = progress(d,f);
  const wid = d.held_wafer_id || d.current_wafer_id || d.target_wafer_id;
  const w = f.wafers[wid];
  const row = (key,value) => `<div class="pair"><span>${key}</span><b>${esc(value)}</b></div>`;
  let info = `<div class="device-title"><strong>${id}</strong><b style="color:${c}">● ${d.is_faulted ? "故障 · " : ""}${status(d)}</b></div>`;
  if (pm) info += row("工艺阶段", pms.indexOf(id)<4 ? "第一道工序" : "第二道工序");
  if (id==="FOUP") {
    info += row("盒内库存",d.resident_count+" / "+d.capacity)+row("待进片",d.waiting_count+" 片")
      +row("良品回盒",d.finished_count+" 片")+row("待重投",d.reentry_wafer_ids.join("、") || "无");
  } else if (d.slots) {
    info += row("锁腔方向",d.direction==="IN"?"进片":"退片");
    for (const slot of Object.values(d.slots)) info+=row(slot.slot_id,slot.current_wafer_id || "空槽");
  } else {
    info += row(tm && d.target_wafer_id && !d.held_wafer_id ? "目标晶圆" : "当前晶圆",wid || "无");
    if (w) {
      info += row("工艺配方",w.recipe_id)+row("已完成工序",w.completed_stages+" / 2");
      if (w.residence_deadline_s!=null) info+=row("驻留余量",num(w.residence_deadline_s-f.time)+" s");
      if (w.damage_reason) info+=row("质量","已损坏 · 待清退");
      if (w.return_required) info+=row("中断剩余工时",num(w.remaining_processing_s)+" s");
    }
  }
  if (tm || id==="EFEM") info+=row(tm?"当前朝向":"上一端口",d.facing_port_id || d.last_reached_port_id || "—")
    +row("目标端口",d.target_port_id || "—");
  if (ratio!=null) {
    const title = d.state.startsWith("CLEANING") ? "清洁进度" : pm?"加工进度":"当前阶段进度";
    info+=row(title,pct(ratio))+fillBar(ratio,c);
    if (d.scheduled_end_at_s!=null || d.state==="CLEANING_PAUSED")
      info+=row("剩余时间",num(d.remaining_time_s)+" s");
    if (pm && d.processing_duration_s) info+=row("本次加工工时",num(d.processing_duration_s)+" s");
  }
  info+=row("状态开始时刻",num(d.state_started_at_s)+" s");
  if (d.is_faulted) info+=row("故障开始时刻",num(d.fault_started_at_s)+" s");
  if (pm) info+=row("累计利用率",pct(f.metrics.pm_utilization[id]))
    +row("清洁工时 / 驻留上限",num(f.rules.clean_s)+" s / "+num(f.rules.residence_limit_s)+" s");
  if (f.reserved.includes(id)) info+=row("端口","交接已预约");
  return info;
}

// 两组工艺腔按赛题结构图顺时针排布。
const hubs = {TMA:[578,215], TMB:[1044,215]};
const centers = {
  FOUP:[89,215], EFEM:[224,215], "LL-A":[363,151],"LL-B":[363,279],
  PM1:[483,34], PM2:[673,34], PM3:[673,396], PM4:[483,396],
  PM5:[949,34], PM6:[1139,34], PM7:[1299,215], PM8:[1139,396], PM9:[949,396],
  "TBS-A.IN":[811,141],"TBS-A.OUT":[811,170],"TBS-B.IN":[811,279],"TBS-B.OUT":[811,308]
};
const ink = "#192d49", dim = "#61748d", edge = "#c9d6e5";
function rect(x,y,width,height,fill="#fff",stroke="none",rx=8,extra="") {
  return `<rect x="${x}" y="${y}" width="${width}" height="${height}" fill="${fill}" stroke="${stroke}" rx="${rx}" ${extra}/>`;
}
const circle = (x,y,r,fill,stroke="none",sw=1) => `<circle cx="${x}" cy="${y}" r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}"/>`;
const line = (a,b,c,w=1) => `<path d="M${a} L${b}" fill="none" stroke="${c}" stroke-width="${w}" stroke-linecap="round"/>`;
const text = (x,y,value,size=14,color=ink,weight=500,anchor="middle") =>
  `<text x="${x}" y="${y}" font-size="${size}" fill="${color}" font-weight="${weight}" text-anchor="${anchor}" dominant-baseline="central">${esc(value)}</text>`;
function wafer(x,y,r,active=true) {
  return `<g transform="translate(${x} ${y}) scale(${r/20})">
    ${circle(0,0,20,active?"url(#silicon)":"#e4ebf3",active?"#4076c8":"#b7c7d9",1.5)}
    ${circle(0,0,18,"url(#dies)","#ffffffaa",1)}
    <path d="M-3 20 0 17 3 20Z" fill="white"/></g>`;
}
function group(id,contents,xy=centers[id]) {
  return `<g data-device="${id}" role="button" tabindex="0" aria-label="${id} 详情" transform="translate(${xy})">${contents}</g>`;
}
const lift = content => `<g filter="url(#lift)">${content}</g>`;
function port(a,b) {
  return line(a,b,"#b7c9dc",19)+line(a,b,"#e2ebf5",16)+line(a,b,"#f7fbff",9)+line(a,b,"#c8d7e8",1.5);
}
function housing() {
  let out = `<defs>
    <filter id="lift" x="-20%" y="-20%" width="140%" height="155%"><feDropShadow dx="0" dy="2.5" stdDeviation="2.7" flood-color="#274a7d" flood-opacity=".11"/></filter>
    <linearGradient id="silicon" x2=".8" y2="1"><stop stop-color="#3564d3"/><stop offset=".43" stop-color="#78cffa"/><stop offset=".62" stop-color="#9d9af5"/><stop offset="1" stop-color="#365ed1"/></linearGradient>
    <linearGradient id="rim" x2=".35" y2="1"><stop stop-color="#fff"/><stop offset="1" stop-color="#dce7f4"/></linearGradient>
    <linearGradient id="arm" x2="0" y2="1"><stop stop-color="#709aff"/><stop offset="1" stop-color="#2154d0"/></linearGradient>
    <pattern id="dies" patternUnits="userSpaceOnUse" width="5" height="5" patternTransform="rotate(25)">
      <path d="M5 0H0V5" fill="none" stroke="#fff" stroke-width="1.1" opacity=".7"/>
    </pattern></defs>`;
  for (const id of pms) out += port(centers[id], hubs[pms.indexOf(id)<4?"TMA":"TMB"]);
  for (const y of [151,279]) {
    out+=port([224,y],[363,y])+port([363,y],hubs.TMA);
    out+=port(hubs.TMA,[811,y])+port([811,y],hubs.TMB);
  }
  out+=port(centers.FOUP,centers.EFEM);
  for (const [x,y] of Object.values(hubs)) {
    out+=`<g transform="translate(${x} ${y})">`
      +lift(circle(0,0,111,"url(#rim)","#b5c6db",2))
      +circle(0,0,102,"#f6faff","#c0cfe1",1.5)
      +circle(0,0,90,"#edf4fd","#dbe6f4")
      +`<circle r="75" fill="none" stroke="#b6cae3" stroke-width="1.5" stroke-dasharray="5 5"/>`;
    for (let k=0;k<48;k++) {
      out+=`<g transform="rotate(${k*7.5})">${line([0,94],[0,k%3?97:100],"#a6bbd4",k%3?1:2)}</g>`;
    }
    for (let k=0;k<8;k++)
      out+=`<g transform="rotate(${22.5+k*45})">${circle(0,106,2.2,"#92a8c0","#fff")}</g>`;
    out+="</g>";
  }
  for (const [name,y] of [["TBS-A",145],["TBS-B",283]]) {
    out+=group(name,lift(rect(-62,-55,124,110,"#fff",edge,12))+text(0,-35,name,17,ink,700),[811,y]);
  }
  return out;
}
function chamber(id,d,f) {
  const k=kind(d), c=colors[k], progressValue=progress(d,f);
  const color=k==="idle"?dim:k==="process"?"#00866a":c;
  const desc = d.is_faulted?"故障":status(d);
  const label = d.current_wafer_id || (d.state.startsWith("CLEANING")?"WLC":"无晶圆");
  const value = progressValue == null ? "—" : Math.floor(progressValue*100)+"%";
  let panel=lift(rect(-78,-46,156,92,shades[k],k==="idle"?edge:c+"99",12,'stroke-width="1.5"'));
  panel+=text(-63,-24,id,18,ink,700,"start")
       +circle(desc.length>3?-9:desc.length===2?23:8,-24,4,c)+text(63,-24,desc,desc.length>3?12:14,color,600,"end");
  panel+=d.current_wafer_id ? wafer(-52,5,10) : circle(-52,5,9,shades[k],c+"99",1.5);
  panel+=text(-36,5,label.length>6?label.slice(0,5)+"…":label,14,label==="无晶圆"?dim:ink,550,"start")
       +text(63,5,value,14,color,650,"end")+rect(-63,25,126,5,"#dfe7ef","none",3);
  if (progressValue) panel+=rect(-63,25,126*progressValue,5,c,"none",3);
  return group(id,panel);
}
function side(f) {
  const box = f.devices.FOUP, loader=f.devices.EFEM;
  let rack = lift(rect(-61,-83,122,166,shades[kind(box)],edge,14));
  rack+=circle(-37,-59,4,colors[kind(box)])+text(5,-59,"FOUP",17,ink,700)+rect(-37,-38,74,76,"#e2ebf7","#c2d2e6",8);
  for (let k=0;k<9;k++) {
    const filled=k<Math.round(9*box.resident_count/box.capacity);
    rack+=rect(-29,25-k*7.2,58,4.5,filled?"#648cce":"#c1d0e1","none",2);
  }
  rack+=text(0,60,box.resident_count+" / "+box.capacity+" 片",15,dim,600);
  let arm=lift(rect(-44,-125,88,250,"#fff",edge,12))+text(0,-100,"EFEM",16,ink,700)
    +rect(-28,-78,56,156,"#eef3fa","#d3dfed");
  for(const x of [-14,14]) arm+=rect(x-3,-69,6,138,"#c6d5e6","none",3);
  const p=progress(loader,f)||0;
  const end = centers[loader.load_lock_id][1]-215, start = centers[loader.unload_lock_id][1]-215;
  const pos = loader.state==="TRANSPORTING"?p*end:loader.state==="PLACING"?end:loader.state==="UNLOADING"?start*(1-p):0;
  arm+=rect(-24,pos-13,48,26,"#8098b8","#708aab",5)+circle(0,pos,12,"#f5f9ff","#627fa5",2)
    +circle(0,pos,6,colors[kind(loader)])+(loader.current_wafer_id?wafer(0,pos,14):"")
    +text(0,100,status(loader),14,kind(loader)==="idle"?dim:colors.transfer);
  let out=group("FOUP",rack)+group("EFEM",arm);
  for(const id of ["LL-A","LL-B"]) {
    const d=f.devices[id];
    let face=lift(rect(-57,-51,114,102,shades[kind(d)],edge,11))
      +text(-42,-30,id,16,ink,700,"start")+text(41,-30,d.direction==="IN"?"→":"←",22,dim,500,"end");
    Object.values(d.slots).forEach((s,i)=>{
      const x=i?22:-22;
      face+=s.current_wafer_id?wafer(x,1,14):circle(x,1,13,"#edf2f8","#c7d4e4",1.4);
    });
    out+=group(id,face+circle(-32,31,4,colors[kind(d)])+text(6,31,status(d),14,kind(d)==="idle"?dim:colors[kind(d)]));
  }
  for (const id of Object.keys(centers).filter(id=>id.startsWith("TBS"))) {
    const d=f.devices[id], k=kind(d), inbound=id.endsWith(".IN");
    out+=group(id,rect(-51,-12,102,25,k==="idle"?"#f0f4f9":shades[k],"none",5)
      +text(-42,0,inbound?"IN →":"OUT ←",12,dim,650,"start")
      +text(41,0,d.current_wafer_id?.slice(0,6) || "空",13,k==="idle"?dim:colors[k],600,"end"));
  }
  return out;
}
function robot(id,d) {
  const k=kind(d), busy=k!=="idle";
  const badge=lift(rect(-43,-118,86,28,"#fff","#b5c8e0",14))
    +text(0,-104,id,17,ink,700)
    +rect(-61,89,122,27,shades[k],busy?colors[k]+"66":edge,13)
    +text(0,102,status(d)+(d.held_wafer_id?" · "+d.held_wafer_id.slice(0,5):""),13,busy?colors[k]:dim,600);
  return group(id,circle(0,0,111,"transparent")+`<g id="arm-${id}"></g>`+badge,hubs[id]);
}
function angle(id,port) {
  const [x,y]=centers[port], [cx,cy]=hubs[id];
  return Math.atan2(y-cy,x-cx)*180/Math.PI;
}
function drawArm(id,d,t) {
  const p=d.scheduled_end_at_s==null?0:Math.min(1,Math.max(0,(t-d.state_started_at_s)/(d.scheduled_end_at_s-d.state_started_at_s)));
  let a=angle(id,d.facing_port_id);
  if (d.state==="ROTATING") {
    const turn = (angle(id,d.target_port_id)-a+540)%360-180;
    a+=turn*p*p*(3-2*p);
  }
  // 两段等长连杆用末端距离求肘关节，取放时沿端口径向伸缩。
  const reach=63+(["PICKING","PLACING"].includes(d.state)?Math.sin(Math.PI*p)*53:0);
  const wrist=reach-17, elbow=[wrist/2, -Math.sqrt(52**2-(wrist/2)**2)];
  let path=circle(0,0,26,"#d5e3f5","#c5d7ec",2);
  for(const [from,to] of [[[0,0],elbow],[elbow,[wrist,0]]]){
    path+=line(from,to,"#1e458e",19)+line(from,to,"#477ff4",16)+line(from,to,"#83afff",4);
  }
  path+=circle(...elbow,12,"#3d6dd2","#244c9d",2)+circle(...elbow,6,"#ddecff");
  path+=`<path d="M${wrist} 0l12 -11h18 M${wrist} 0l12 11h18" fill="none" stroke="#466689" stroke-width="5" stroke-linecap="round"/>`;
  path+=circle(wrist,0,8,"#e7efff","#4167a2",3)+circle(0,0,19,"url(#arm)","#224fa6",2)
    +circle(0,0,12,"#eff6ff","#adc7ec",1.5)+circle(0,0,6,"#4675d8");
  if(d.held_wafer_id) path+=wafer(reach+3,0,17);
  $("arm-"+id).innerHTML=`<g transform="rotate(${a})">${path}</g>`;
}
export function animate(f,t=f.time) {
  for(const id of Object.keys(hubs)) drawArm(id,f.devices[id],t);
}
export function showTool(f) {
  if (!$("machine")) $("drawing").innerHTML=`<svg viewBox="0 -34 1410 498" aria-label="集束设备工艺布局" id="machine">
    ${housing()}<g id="live"></g></svg>`;
  const focus=document.activeElement?.dataset.device;
  $("live").innerHTML=side(f)+pms.map(id=>chamber(id,f.devices[id],f)).join("")
    +Object.keys(hubs).map(id=>robot(id,f.devices[id])).join("");
  animate(f);
  if(focus) document.querySelector(`[data-device="${focus}"]`)?.focus({preventScroll:true});
}
