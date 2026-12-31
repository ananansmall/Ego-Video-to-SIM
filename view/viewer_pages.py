from pathlib import Path
import re

CSS="""<style>
body{background:#f5f7f9;color:#172737;margin:0;font-family:system-ui,'Microsoft YaHei',sans-serif}
.wrap{max-width:1280px;margin:auto;padding:20px 4% 50px}
.top,.modes{display:flex;align-items:center;gap:24px;border-bottom:1px solid #d7dfe5;margin-bottom:24px;flex-wrap:wrap}
.top a,.modes button{font-weight:600;font-family:inherit;font-size:15px;color:#46586a;background:none;border:0;padding:12px 0;text-decoration:none;cursor:pointer;border-bottom:3px solid transparent}
.top a.active,.modes button.active,.top a:hover,.modes button:hover{color:#00695f;border-bottom-color:#00786c}
.top strong{margin-right:auto;letter-spacing:1px;font-size:14px}
h1{font-size:clamp(24px,3vw,36px);line-height:1.4;margin:24px 0 12px}
.cards,.compare{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-top:22px}
.cards a,.compare figure{background:white;color:inherit;text-decoration:none;border:1px solid #d8e0e6;border-radius:14px;overflow:hidden;margin:0}
.cards a:hover{border-color:#00786c;box-shadow:0 6px 24px #17304512}
.cards img,.compare img,.compare video{display:block;width:100%;aspect-ratio:688/384;object-fit:contain;background:#1d242c;cursor:auto}
.cards img{object-fit:cover}
.cards article{padding:22px}.cards h2{margin:0 0 7px;font-size:22px}.cards p,.desc{color:#4c6173;line-height:1.8}.cards b{color:#00695f}
.compare figcaption{padding:12px 16px;font-weight:600}
#legacy,.compare~a{display:inline-block;width:auto;background:none;border:0;color:#00695f;font:inherit;padding:6px 0;cursor:pointer;text-decoration:underline;text-underline-offset:5px}#recent .why{color:#314557;background:#f2f6f7;border-left:3px solid #00786c}
#recent nav{row-gap:0}#recent h2{display:none}
.bar{background:transparent;border:0;padding:0}.bar select{max-width:100%}
.modes{gap:24px;margin:10px 0 18px}.compare img{cursor:zoom-in}
@media(max-width:740px){.cards,.compare{grid-template-columns:1fr}.top,.modes{gap:12px}.top strong{width:100%}}
</style>"""
def nav(i):
    return '<div class="top"><strong>RAS × MobRT</strong>'+''.join(f'<a href="{p}.html" class="{("active" if i==k else "")}">{t}</a>' for k,(p,t) in enumerate([('index','首页'),('scenes','场景验收'),('experiments','实验对照')]))+'</div>'

def publish(view,html):
    view=Path(view)
    start=html.index('<h1>')
    panel=html.index('<section id="recent">')
    end=html.index('</section>',panel)+len('</section>')
    def head(i):
        return re.sub(r'<title>.*?</title>', '<title>'+['结果导航','场景验收','实验对照'][i]+' · RAS × MobRT</title>',html[:start]).replace('</head>',CSS+'</head>')+nav(i)
    home=head(0)+"""<h1>选择查看内容</h1>
<div class="cards"><a href="scenes.html"><img src="media/a1b_grip_092_C9_v1_f0.jpg" alt="092 黄色剪刀"><article><h2>场景验收</h2><p>本批 5 例逐例五个选项：原片与初始位置、接触与抓放、重力点云与相对尺度、Stage3 与 Stage5 GLB、SAPIEN 物理。</p><b>从 092 黄色剪刀开始 →</b></article></a>
<a href="experiments.html"><img src="media/a1b_grip_100_C4_v1_f0.jpg" alt="100 抽屉"><article><h2>实验对照</h2><p>对比物体摆放、尺寸、碰撞、背景和颜色，查看阶段耗时。</p><b>从 100 抽屉开始 →</b></article></a></div>
<script>if(location.search)location.replace('scenes.html'+location.search+location.hash);else if(location.hash==='#color')location.replace('experiments.html#color');else if(location.hash==='#ten')location.replace('scenes.html#ten')</script></div></body></html>"""
    exp=head(2)+'<h1>实验对照</h1>'+html[panel:end]+'</div></body></html>'
    exp=re.sub(r'<p class="muted">15 段.*?</p>','<p class="muted">切换下划线标签查看同一案例的不同方案。实验包含人工辅助和历史回放，验收范围以各组说明为准。</p>',exp)
    exp=exp.replace("location.hash==='#color'?2:15","location.hash==='#color'?2:location.hash==='#002'?16:15")
    scene=head(1)+'<h1>场景验收</h1>'+'<div class="chooser" id="a1Chooser"><b>Agent1 本批案例（2026-12-14 / agent1-twenty-01）</b>　<select id="a1Sel"><option value="">选择案例…</option></select>　<span class="muted">本批 20 个输入中 5 例已有落盘产物（092/100/116/082 离线/121 中断）；001、003 已于 01:52 开跑，044/068/111/118 于 01:59 起顺序排队（tmux a1-queue）；2chair 等历史跑次按复用登记，不重跑。逐例五个选项：原片与初始位置、接触与抓放、重力点云与相对尺度、Stage3 与 Stage5 GLB、SAPIEN 物理，缺失阶段单独标注。</span></div>'+html[end:]
    scene=scene.replace('<label for="modeSel"','<label hidden for="modeSel"').replace('<select id="modeSel">','<select hidden id="modeSel">')
    scene=scene.replace('<div id="view"></div>','''<nav class="modes" id="modes"><button data-m="stage2">重力对齐点云</button><button data-m="stage5">实体 GLB</button><button data-m="replay">SAPIEN 仿真</button></nav><div id="view"></div>''')
    scene=scene.replace('原有图廊样式保留；新运行证据按视图切换，明确标注来源和实测状态','选择案例，再切换下方视图。')
    scene=scene.replace('const q=new URLSearchParams(location.search);',JS+'\nconst q=new URLSearchParams(location.search);').replace('q.get("scene") || "grip_001_C1"','q.get("scene") || (location.hash==="#ten"?"grip_001_C1":"a1b_grip_092_C9")')
    assert 'const olderRender' in scene and 'id="recent"' not in scene and '151extended' in exp
    scene=unify(scene)
    home=REDIRECT
    for name,text in [('scenes',scene),('experiments',exp),('index',home)]:
        (view/(name+'.html')).write_text(text,encoding='utf8')
JS="""if(priorLegend&&priorLegend.classList.contains('note'))priorLegend.hidden=true;
const olderRender=render;
const A1_ROUTES={R:'R · RAS 视频主链',M:'M · MobRT 原生'};
let a1Route='R';
window.a1SetRoute=(r)=>{if(r!==a1Route){a1Route=r;render(sel.value,modeSel.value)}};
const a1Panel=(label,path,missing)=>'<figure><figcaption>'+viewEscape(label)+'</figcaption>'+(path?'<a href="'+path+'" target="_blank"><img src="'+path+'" style="width:100%" alt="'+viewEscape(label)+'"></a>':'<div class="note">'+viewEscape(missing)+'</div>')+'</figure>';
const a1Video=(label,path,missing,poster)=>'<figure><figcaption>'+viewEscape(label)+'</figcaption>'+(path?'<video muted playsinline controls loop preload="metadata" src="'+path+'"'+(poster?' poster="'+poster+'"':'')+' style="width:100%"></video>':'<div class="note">'+viewEscape(missing)+'</div>')+'</figure>';
const a1Link=(label,path)=>path?'<a class="link" href="'+path+'" download>'+viewEscape(label)+'</a>':'';
const A1B_TABS=[["t1","① 原片与初始位置",[["v1_video","原始视频",1],["v1_f0","原片 F0 · 初始位置",0],["v1_f0_zoom","目标局部放大",0],["v1_init","初始位姿投影 · cam0",0]]],["t2","② 接触与抓放",[["v2_pick","抓取帧",0],["v2_place","放置帧",0],["v2_fa","抓放帧 A",0],["v2_fb","抓放帧 B",0],["v2_fc","抓放帧 C",0],["v2_fd","抓放帧 D",0],["v2_fe","抓放帧 E",0],["v2_ff","抓放帧 F",0],["v2_slow1","第一次抓放慢放",1],["v2_slow2","第二次抓放慢放",1],["v2_slow3","全片慢放",1]]],["t3","③ 重力点云与相对尺度",[["v3_cloud","重力对齐点云 · 环绕",0],["v3_cloud_png","点云静态帧",0],["masks","本轮分割 · 16 个采样帧",1],["histcloud","历史 1080p 原片 · 点云（仅对照）",0]]],["t4","④ Stage3 与 Stage5 实体 GLB",[["v4_s3_iso","Stage3 基础 GLB · 环绕",0],["v4_s5_iso","Stage5 / A03 GLB · 环绕",0],["v4_s3_top","Stage3 特写",0],["mesh_reference","既有实体回放",0],["v4_s5_top","Stage5 / A03 特写",0],["v4_s5_side","Stage5 侧视 · 桌面叠合",0],["observed","点云直接建模 · 可见面近似，非 SAM3D",0],["direct","直接建模对照 · 复用原始资产",0],["histmesh","历史 1080p 原片 · GLB（仅对照）",0]]],["t5","⑤ SAPIEN 物理仿真",[["v5_sim","SAPIEN 同源回放",1],["directsim","直接建模 · SAPIEN 对照",1],["directcamera","直接建模 · 原机位对照",1],["histsim","历史 1080p 原片 · 仿真失败，未计入本批",1],["v5_srcviews","05fdd11 源视角对照 · 原片 / MobRT / 投影轮廓",0]]]];
let a1bTab="t1";
const A1B_COLOR={ok:"#0f766e",warn:"#b45309",fail:"#b91c1c",blocked:"#475569"};
function a1bE(s){return viewEscape(s==null?"":String(s))}
function a1bFigure(kind,label,isVideo,c){
 const src=(c.media||{})[kind],lab=a1bE((c.labels||{})[kind]||label);
 if(!src)return '<figure><figcaption>'+lab+'</figcaption><div class="note">本批无该媒体（阶段缺失，已单独标注）</div></figure>';
 const poster=kind==='v1_video'&&c.media.v1_f0?' poster="'+c.media.v1_f0+'"':'';
 if(/[.](mp4|webm)$/i.test(src))return '<figure><figcaption>'+lab+'</figcaption><video muted playsinline controls loop preload="metadata" src="'+src+'"'+poster+' style="width:100%;background:#111"></video></figure>';
 return '<figure><figcaption>'+lab+'</figcaption><a href="'+src+'" target="_blank"><img src="'+src+'" style="width:100%" alt="'+lab+'"></a></figure>';
}
function a1bScale(c){
 const s=c.scale;
 if(!s)return '<div class="note"><b>相对尺度报告</b>　本页未登记尺度报告，不能确认尺寸贴合。</div>';
 const residual=r=>r.action==='scaled_with_residual'||/^各向异性残差/.test(r.reason||'');
 const warnings=(s.rejected||[]).filter(residual).length;
 let h='<div class="note" style="border-left:3px solid #b45309"><b>相对尺度报告</b>　状态 '+a1bE(s.status)+'　异常记录 '+a1bE((s.rejected||[]).length)+' 项，其中缩放后仍有偏差 '+warnings+' 项<ul style="margin:6px 0 0 18px">';
 for(const r of (s.rejected||[]))h+='<li>'+a1bE(r.instance)+(residual(r)?' · 已缩放，仍有偏差 · ':' · ')+a1bE(r.reason)+'</li>';
 return h+'</ul><p>只比较资产网格与对应点云的三轴范围；不做全局缩放，也不把这些数值标成米制真值。</p></div>';
}
function a1bPhys(c){
 const p=c.physics;
 if(!p)return '<div class="note"><b>SAPIEN 物理</b>　本批无 check.json（该阶段未产出）。物理结果缺失不影响上面四项展示。</div>';
 let h='<div class="note"><b>SAPIEN 物理检查</b>　'+(p.scope==='historical'?'仅历史回放 · ':'')+(p.passed?'该回放原检查通过，仍需核对倾角与漏件':'该回放原检查未通过')+'　仿真 '+a1bE(p.sim_seconds)+' s　零接触 '+(p.zero_contact&&p.zero_contact.length?a1bE(p.zero_contact.join("、")):"无")+'<table style="width:100%;border-collapse:collapse;margin-top:8px;font-size:13px"><tr><th align="left">实例</th><th align="left">父</th><th align="right">接触帧</th><th align="right">末段漂移</th><th align="right">最低 Z</th></tr>';
 for(const o of (p.objects||[])){const zero=o.contact_frames===0;h+='<tr style="'+(zero?"color:#b91c1c;font-weight:600":"")+'"><td>'+a1bE(o.name)+'</td><td>'+a1bE(o.parent)+'</td><td align="right">'+a1bE(o.contact_frames)+'</td><td align="right">'+a1bE(o.drift_m)+'</td><td align="right">'+a1bE(o.min_z)+'</td></tr>'}
 return h+'</table><p>检查只覆盖这段回放导入的物体。历史回放不能证明当前交付版本通过。未通过的项按实际接触帧数列出，不用画面观感替代。</p></div>';
}
function placementReview(c,tab){
 const r=c.placement_review;
 if(!r)return '';
 if(tab==='t3')return '<div class="note"><b>登记点云 · '+(r.points==null?'没有可核对的 PLY':r.points.toLocaleString('zh-CN')+' 个顶点')+'</b>　跨帧合并后含重复观测。动图仅抽样展示，数量不代表独立表面点或重建精度。</div>';
 if(tab!=='t4')return '';
 const a=r.basic,b=r.final,names=[...new Set([...Object.keys(a),...Object.keys(b)])];
 const fmt=(p,start)=>p?p.slice(start,start+3).map(x=>x.toFixed(3)).join(' / '):'未找到';
 const delta=n=>a[n]&&b[n]?Math.hypot(...a[n].slice(0,3).map((x,i)=>b[n][i]-x)):null;
 names.sort((x,y)=>(delta(y)??Infinity)-(delta(x)??Infinity));
 const path='<details><summary>对照文件路径</summary>'+[r.ply,r.s3,r.s5].map(x=>'<div style="overflow-wrap:anywhere">'+a1bE(x||'未核到文件')+'</div>').join('')+'</details>';
 if(!r.s3||!r.s5)return '<div class="note">本次没有凑齐两个阶段的 GLB。历史回放只供参考。'+path+'</div>';
 return '<div class="note"><b>Stage 3 基础摆放 · '+Object.keys(a).length+' 件　→　Stage 5 调整后 · '+Object.keys(b).length+' 件</b><p>按实例名对照，排除网格地线。坐标为包围盒中心，尺寸为沿世界轴的跨度，均按 X / Y / Z 显示。旋转也会改变跨度。位移不是配准误差，历史文件的坐标系和实例身份仍需核对。</p><div style="overflow:auto"><table style="white-space:nowrap;border-spacing:14px 6px;text-align:left"><tr><th>实例</th><th>Stage 3 位置</th><th>Stage 5 位置</th><th>中心位移</th><th>Stage 3 尺寸</th><th>Stage 5 尺寸</th></tr>'+names.map(n=>'<tr><td>'+a1bE(n)+'</td><td>'+fmt(a[n],0)+'</td><td>'+fmt(b[n],0)+'</td><td>'+(delta(n)===null?(a[n]?'仅前阶段':'仅后阶段'):delta(n).toFixed(4))+'</td><td>'+fmt(a[n],3)+'</td><td>'+fmt(b[n],3)+'</td></tr>').join('')+'</table></div>'+path+'</div>';
}
function extentAudit(c){
 if(!c.visible_extents)return '';
 const fmt=v=>v.map(x=>Number(x).toFixed(3)).join(' × ');
 return '<details open class="note"><summary>逐件尺寸 · 世界坐标 X × Y × Z</summary><p>首个可靠帧的实例掩膜内保留置信度较高的一半点，显示各轴 2% 到 98% 的跨度。网格列为完整包围盒。遮挡、背景混入及倾斜都会改变跨度，不能据此直接拉伸网格。单位为场景相对单位。</p><div style="overflow:auto"><table style="width:100%;white-space:nowrap;text-align:left"><tr><th>实例</th><th>原帧</th><th>可见点云</th><th>Stage 3</th><th>Stage 5</th></tr>'+Object.entries(c.visible_extents).map(([id,r])=>'<tr><td>'+a1bE(id)+'</td><td>'+r.frame+'</td><td>'+fmt(r.visible)+'</td><td>'+fmt(r.basic)+'</td><td>'+fmt(r.stage5)+'</td></tr>').join('')+'</table></div></details>';
}
function stageEvidence(c,tab){
 const groups={
 t1:[['mask_movie','分割跟踪 · 按采样顺序'],['labels_start','关系判断输入 · 初始实例编号'],['labels_later','关系判断输入 · 后续位置']],
 t2:[['before_pick','抓取前观测'],['after_pick','抓取后观测'],['before_place','放置前观测'],['after_place','放置后观测']],
 t3:[['room_3dgs','3DGS 静态背景 · 环绕'],['room_3dgs_png','3DGS 背景 · 代表视角'],['room_cloud','VGGT-Omega · 仅墙面与地板背景'],['floor_before','修正前 · 点云侧视'],['floor_profile','修正后 · 点云侧视']],
 t4:[['cloud_basic','同尺度叠加 · Stage 3 与实测点云'],['cloud_final','同尺度叠加 · Stage 5 与实测点云'],['basic_profile','摆放前 · 基础网格与点云'],['mesh_profile','摆放后 · 最终网格与点云']],
 t5:[['candidate_sim','配准候选 · SAPIEN 动态仿真（11/15 件）'],['candidate_view','配准候选 · 落稳后原机位回放'],['room3dgs_3way','四画面对照 · 左上原片、右上无背景、左下点云、右下 3DGS'],['room_3dgs_video','3DGS 背景与实体 · 原相机'],['room_3dgs_only_video','仅 3DGS 背景'],['pc12_video','同 12 帧点云基线'],['room3dgs_3way_row','无背景、点云和 3DGS 横向对照'],['room_video','加入实测背景 · 原相机轨迹'],['plain_video','未加背景 · 同一原相机轨迹'],['omit_sim','扶正基线 · 移除暖气片后仿真'],['omit_camera','最新 · 原相机轨迹'],['seat_sim','移除前 · 底面扶正后仿真'],['seat_camera','移除前 · 原相机轨迹'],['physics_compare','历史 · 仿真过程对比'],['hybrid_sim','导出前解穿 · SAPIEN 回放'],['hybrid_camera','导出前解穿 · 原相机轨迹']]
 };
 const note=(c.stage_notes||{})[tab];
 const rows=groups[tab].filter(([id])=>(c.media||{})[id]);
 if(!rows.length&&!note&&!(tab==='t2'&&c.media.v1_video))return '';
 let replay='';
 if(tab==='t2'&&c.media.v1_video){
   const events=c.contact_review||{};
   const jumps=(events.frames||[]).map(([f,name])=>'<button type="button" data-jump="'+Number(f)+'" data-total="'+Number(events.total)+'">'+a1bE(name)+' · 第 '+Number(f)+' 帧</button>').join(' ');
   replay='<figure><figcaption>原片慢放 · 0.5 倍速　'+jumps+'</figcaption><video data-contact controls muted playsinline preload="metadata" style="width:100%" src="'+a1bE(c.media.v1_video)+'"></video></figure>';
   if(!note&&!rows.length&&!c.media.v2_pick&&!c.media.v2_place)replay='<p class="note">未登记抓放帧。可在原片中核对，画面中的靠近不能证明手已接触。</p>'+replay;
 }
 const intro=note?'<div class="note" style="border-left:3px solid #08766b;line-height:1.75">'+a1bE(note)+'</div>':'';
 return intro+replay+'<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,410px),1fr));gap:14px;margin:12px 0">'+rows.map(([id,title])=>a1bFigure(id,title,false,c)).join('')+'</div>';
}
function drawStageTrace(c,tab){
 const root=document.getElementById("stageTrace"),data=c.stage_trace;
 if(!root||!data)return;
 const nodes=data.nodes,ids=Object.keys(nodes),name=k=>({cap:"瓶盖",bed:"花布台面",bottle:"瓶子",bowl:"碗",table:"白桌",cabinet:"柜体",radiator:"暖气片",pillow:"枕头",drawer:"抽屉",cup:"杯子",dustpan:"簸箕"}[k.split("_")[0]]||"实体")+" · "+k;
 const count=i=>ids.filter(k=>nodes[k].states[i]).length;
 const title=["Stage 3 · 初始配准","Stage 5 · 关系调整","Stage 6 · 仿真导入","Stage 6 · 仿真末帧"];
 const control=root.querySelector("select"),cards=root.querySelector(".st-cards");
 let angle=-.36,tilt=.28,zoom=1;
 for(const k of ids)control.add(new Option(name(k)+(nodes[k].states[2]?"":"（未导入）"),k));
 control.value=nodes[tab==="t5"?"bowl_1":"cap_0"]?(tab==="t5"?"bowl_1":"cap_0"):ids[0];
 function draw(){
  const key=control.value,rec=nodes[key],parent=rec.parent,related=nodes[parent];
  const center=s=>s.box[0].map((x,i)=>(x+s.box[1][i])/2);
  const range=[...rec.states,...(related?related.states:[])].filter(Boolean);
  const lo=[0,1,2].map(i=>Math.min(...range.map(s=>s.box[0][i]))), hi=[0,1,2].map(i=>Math.max(...range.map(s=>s.box[1][i])));
  lo[2]=Math.min(0,lo[2]);
  const mid=lo.map((x,i)=>(x+hi[i])/2),scale=365*zoom/Math.max(.01,...hi.map((x,i)=>x-lo[i]));
  const project=([x,y,z])=>{x-=mid[0];y-=mid[1];z-=mid[2];return [310+scale*(x*Math.cos(angle)-y*Math.sin(angle)),250-scale*(z*Math.cos(tilt)+(x*Math.sin(angle)+y*Math.cos(angle))*Math.sin(tilt))]};
  cards.replaceChildren();
  for(let i=0;i<4;i++){
   const st=rec.states[i],base=related?.states[i],el=document.createElement("article"),cv=document.createElement("canvas");
   cv.width=620;cv.height=500;
   const caption=document.createElement("strong");caption.textContent=title[i]+"　"+count(i)+" 件";el.append(caption,cv);
   const ctx=cv.getContext("2d");
   function line(a,b,color){ctx.strokeStyle=color;ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(...project(a));ctx.lineTo(...project(b));ctx.stroke()}
   const width=400/scale;
   for(let j=-5;j<=5;j++){
    line([mid[0]-width,mid[1]+j*width/5,0],[mid[0]+width,mid[1]+j*width/5,0],"#274357");
    line([mid[0]+j*width/5,mid[1]-width,0],[mid[0]+j*width/5,mid[1]+width,0],"#274357")
   }
   function points(s,color,w){if(!s)return;ctx.fillStyle=color;for(let a=0;a<s.p.length;a+=3){const [x,y]=project([s.p[a]/10000,s.p[a+1]/10000,s.p[a+2]/10000]);ctx.fillRect(x,y,w,w)}}
   if(root.querySelector("input").checked)for(const k of ids)if(k!==key&&k!==parent)points(nodes[k].states[i],"#69839743",2);
   points(base,"#55d6cf",3);points(st,"#ffac56",4);
   const label=document.createElement("div");
   if(st){
    let pos=center(st);ctx.setLineDash([8,7]);line(pos,[pos[0],pos[1],0],"#fff");ctx.setLineDash([]);
    ctx.fillStyle="#fff";ctx.beginPath();ctx.arc(...project(pos),6,0,7);ctx.fill();
    const prev=rec.states[i-1],delta=prev?Math.hypot(...pos.map((x,j)=>x-center(prev)[j])):0;
    label.textContent="中心高 "+pos[2].toFixed(3)+(prev?"　位移 "+delta.toFixed(3):"　起点");
   }else{ctx.fillStyle="#debfff";ctx.font="26px sans-serif";ctx.textAlign="center";ctx.fillText("该阶段无此实例",310,250);label.textContent="未导入，不能计为通过"}
   el.append(label);cards.append(el);
  }
  const stat=root.querySelector(".st-stat");
  stat.textContent="直接支撑　"+(parent==="floor"?"地板":related?name(parent):"未确定")+"　｜　末段接触 "+(rec.frames==null?"未测":rec.frames+"/120")+(rec.coverage==null?"":"　｜　末帧投影覆盖 "+(100*rec.coverage).toFixed(1)+"%")+(rec.tilt==null?"":"　｜　最大倾角 "+rec.tilt.toFixed(1)+"°");
  stat.style.color=rec.frames==null?"#714697":rec.frames<120||rec.tilt>5?"#ac361e":"#007568";
 }
 control.onchange=draw;root.querySelector("input").onchange=draw;
 root.querySelector("button").onclick=()=>{angle=-.36;tilt=.28;zoom=1;draw()};
 cards.onpointerdown=e=>{cards.setPointerCapture(e.pointerId);let x=e.clientX,y=e.clientY;cards.onpointermove=e=>{angle+=(e.clientX-x)*.01;tilt=Math.min(1.55,Math.max(-1.55,tilt+(e.clientY-y)*.01));x=e.clientX;y=e.clientY;draw()}};
 cards.onlostpointercapture=()=>cards.onpointermove=null;
 cards.onwheel=e=>{e.preventDefault();zoom=Math.min(6,Math.max(.35,zoom*Math.exp(-e.deltaY*.001)));draw()};
 draw()
}
function stageTracePanel(c,tab){
 const d=c.stage_trace;if(!d||!["t4","t5"].includes(tab))return "";
 return `<style>#stageTrace{margin-bottom:24px;color:#19344a}#stageTrace .st-cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(245px,100%),1fr));gap:8px;touch-action:none;cursor:grab}#stageTrace article{background:#102635;color:#efefef;border-radius:10px;padding:13px 10px;font-size:13px}#stageTrace canvas{display:block;width:100%}#stageTrace .st-stat{font-weight:600;margin:14px 0}#stageTrace select,#stageTrace button{font:inherit;border:1px solid #b8c9d5;background:white;padding:7px;border-radius:7px}#stageTrace p{font-size:14px;line-height:1.65}#stageTrace video,#stageTrace img{max-height:560px;width:100%;object-fit:contain;background:#102635;border-radius:10px}</style>
 <section id="stageTrace"><h2>同一物体，四个阶段</h2><p>${a1bE(d.label)} · GLB ${a1bE(d.sha.slice(0,8))} · ${d.passed?'物理通过':'整场物理未通过'}</p>
 <select aria-label="追踪实例"></select>　<label><input type="checkbox"> 显示周围物体</label>　<button>复位视角</button><div class="st-stat"></div><div class="st-cards"></div>
 <p>橙色为目标网格，青色为指定支撑网格。白点是包围盒中心，虚线沿重力指向地面。拖动同步旋转，滚轮缩放。数值为场景相对单位，投影重叠不代表物理接触。</p>
 ${tab==='t4'?'<img alt="重力点云与最终网格" src="'+a1bE(d.profile)+'">':'<video controls loop muted playsinline preload="metadata" src="'+a1bE(d.video)+'"></video>'}
 <p>未导入　${a1bE(Object.keys(d.nodes).filter(k=>!d.nodes[k].states[2]).join(' · ')||'无')}</p></section><h3>历史对照 · 下方媒体来自原登记版本</h3>`;
}
function a1bRender(k){
 const h=(location.hash||"").replace("#","");if(A1B_TABS.some(x=>x[0]===h))a1bTab=h;
 const c=PIPELINE_CASES[k]||{},t=A1B_TABS.find(x=>x[0]===a1bTab)||A1B_TABS[0],col=A1B_COLOR[c.badge]||A1B_COLOR.warn;
 const gm=document.getElementById("modes");if(gm)gm.style.display="none";
 const gh=document.querySelector(".bar");if(gh)gh.style.display="none";
 let body='<div class="head"><h2>'+a1bE(c.title||k)+'</h2><span class="badge" style="background:'+col+'1a;color:'+col+'">'+a1bE(c.status||"")+'</span></div>';
 body+='<div class="note viewIntro"><b>本批跑次</b>　<code>'+a1bE(c.run_dir||"")+'</code><br>原片 <code>'+a1bE(c.source_video||"未登记")+'</code>　SHA256 '+a1bE((c.source_video_sha256||"").slice(0,16))+'<br>'+(c.notes||[]).map(n=>a1bE(n)).join("<br>")+'</div>';
 body+='<nav class="modes" style="margin:4px 0 14px;gap:10px">'+A1B_TABS.map(x=>'<button data-a1t="'+x[0]+'" style="border:0;border-bottom:3px solid '+(a1bTab===x[0]?"#00786c":"transparent")+';background:none;color:'+(a1bTab===x[0]?"#01625c":"#536779")+';font:inherit;font-weight:600;padding:9px 10px;cursor:pointer">'+x[1]+'</button>').join("")+'</nav>';
 body+=stageTracePanel(c,a1bTab);
 body+=placementReview(c,a1bTab)+stageEvidence(c,a1bTab);
 if(a1bTab==='t4')body+=extentAudit(c);
 body+='<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px">'+t[2].map(it=>a1bFigure(it[0],it[1],it[2],c)).join("")+'</div>';
 if(a1bTab==="t2"&&c.timeline)body+='<div class="note"><b>动作时间线（原片帧号）</b><br>'+c.timeline.map(x=>"F"+x[0]+"　"+a1bE(x[1])).join("<br>")+'</div>';
 if(a1bTab==="t3")body+=a1bScale(c)+(c.alignment?'<div class="note"><b>重力对齐</b>　'+a1bE(c.alignment)+'</div>':"");
 if(a1bTab==="t4"&&c.relations)body+='<div class="note"><b>支撑关系（Stage5 关系图）</b><br>'+Object.keys(c.relations).map(a=>a1bE(a)+" → "+a1bE(c.relations[a])).join("<br>")+'</div>';
 if(a1bTab==='t5'){
  if(c.media&&c.media.source_camera)body+='<figure><figcaption>原相机轨迹回放 · 按拍摄视角查看仿真结束时的场景。物体是否稳定请看接触和漂移数据。</figcaption><video controls muted playsinline loop preload="metadata" style="width:100%" src="'+a1bE(c.media.source_camera)+'"></video></figure>';
  if(k==='a1_all_grip_003_C1'){
   if(c.media.pose_stage5)body+='<figure><figcaption>对照 · 只保留原位姿，不重新贴合。抽屉、玩具车、把手均为 0/120</figcaption><video controls muted playsinline loop preload="metadata" style="width:100%" src="'+a1bE(c.media.pose_stage5)+'"></video></figure>';
   body+='<p class="note">旧版对照曾出现三件零接触。新版玩具车已放在柜顶，门未解决。</p>';
  }
  const three=k==='a1_all_omega_3chair';
  if(three||['a1b_grip_092_C9','a1b_grip_100_C4','a1b_grip_116_C5'].includes(k)){
   body+='<details><summary>展开附加对照视频</summary>';
   const label=three?'三椅 · 两次自动仿真与一次手动调整｜机位可能不同，整场均未通过':'室内对照 · 092、100、116｜源视角抽样与独立仿真回放，时间不同步';
   if(!three){
    const num=k.split('_')[2];
    body+='<figure><figcaption>12 月 19 日 · 原始采样画面与仿真对照｜按原机位观察落稳后的静态场景，不含抓放动作</figcaption><video controls muted playsinline loop preload="metadata" style="width:100%" src="media/source_replay_'+num+'.mp4"></video></figure>';
   }
   if(!three){
    const sceneNumber=k.split('_')[2];
    body+='<figure><figcaption>摆放对照 · 左为原片，中为重新摆放，右为保留 Stage 5 位姿。两种仿真均展示落稳后场景。</figcaption><video controls muted playsinline loop preload="metadata" style="width:100%" src="media/pose_'+sceneNumber+'.mp4"></video></figure>';
   }
   const movie=three?'threechair_compare':'indoor_compare';
   body+='<figure><figcaption>'+label+'</figcaption><video controls muted playsinline preload="metadata" style="width:100%;max-height:78vh;background:#101923" src="media/'+movie+'.mp4"></video></figure>';
   body+='</details>';
  }
 }
 if(a1bTab==="t5")body+=a1bPhys(c);
 if((c.missing||[]).length)body+='<div class="note" style="border-left:3px solid #b45309"><b>本批缺失 / 未覆盖</b><br>'+c.missing.map(x=>"· "+a1bE(x)).join("<br>")+'</div>';
 if(c.evidence)body+='<details><summary>证据路径与复用来源</summary><pre style="white-space:pre-wrap;overflow-wrap:anywhere">'+a1bE(JSON.stringify(c.evidence,null,2))+'</pre></details>';
 document.getElementById("view").innerHTML=body;
 if(c.stage_trace)drawStageTrace(c,a1bTab);
 const root=document.getElementById('view');
 for(const video of root.querySelectorAll('video')){
  const path=video.getAttribute('src');
  if(!path)continue;
  const alt=path.replace(/\.mp4$/i,'.webm');
  const tip=document.createElement('div');
  video.after(tip);
  const original=document.createElement('a');
  original.href=path;original.target='_blank';original.textContent='单独打开视频';
  tip.append(original);
  const slow=video.hasAttribute('data-contact');
  if(slow)video.defaultPlaybackRate=video.playbackRate=0.5;
  const retry=()=>{if(alt===path||video.dataset.retried)return false;video.dataset.retried='1';video.src=alt;video.load();return true};
  video.onerror=()=>{
   if(retry())return;
   tip.prepend('当前浏览器未能播放，请检查本地媒体是否完整，或用 Edge 打开本页。 ');
  };
  if(video.error||!video.canPlayType('video/mp4; codecs="avc1.42E01E"'))retry();
 }
 for(const b of root.querySelectorAll('[data-jump]'))b.onclick=()=>{
  const video=root.querySelector('[data-contact]');
  const seek=()=>{video.pause();video.currentTime=(Number(b.dataset.jump)+0.25)*video.duration/Number(b.dataset.total)};
  if(video.readyState)seek();else video.addEventListener('loadedmetadata',seek,{once:true});
 };

 document.querySelectorAll("[data-a1t]").forEach(b=>b.onclick=()=>{a1bTab=b.dataset.a1t;a1bRender(k)});
}
const modes=[...document.querySelectorAll('#modes button')];
const a1Sel=document.getElementById('a1Sel');
if(a1Sel){
 for(const [k,c] of Object.entries(PIPELINE_CASES))if(c.agent1_batch===true){const o=document.createElement('option');o.value=k;o.textContent=c.title;a1Sel.appendChild(o)}
 a1Sel.onchange=()=>{if(!a1Sel.value)return;sel.value=a1Sel.value;modeSel.value='stage5';render(sel.value,modeSel.value)};
}
for(const btn of modes)btn.onclick=()=>{modeSel.value=btn.dataset.m;render(sel.value,modeSel.value)};
for(const o of sel.options)if(o.value==='omega_002')o.textContent='HOI4D 002 · 蓝色玩具车';else if(o.value==='omega_151')o.textContent='HOI4D 151 · 厨房台面';
render=function(k,mode){
 for(const b of modes){b.classList.toggle('active',b.dataset.m===mode);b.setAttribute('aria-pressed',b.dataset.m===mode)}
 if(a1Sel)a1Sel.value=(k.indexOf('a1_')===0||k.indexOf('a1b_')===0)?k:'';
 if(k.indexOf('a1b_')===0){a1bRender(k);return}
 const a1Modes=document.getElementById('modes');if(a1Modes)a1Modes.style.display='';
 const a1Bar=document.querySelector('.bar');if(a1Bar)a1Bar.style.display='';
 if(k.indexOf('a1_')===0){
  const c=PIPELINE_CASES[k]||{},rt=a1Route,routes=c.agent1_routes||{};
  const tab=r=>'<button data-a1="'+r+'" style="border:0;border-bottom:3px solid '+(rt===r?'#00786c':'transparent')+';background:none;color:'+(rt===r?'#01625c':'#536779')+';font:inherit;font-weight:600;padding:9px 14px;cursor:pointer">'+A1_ROUTES[r]+'</button>';
  let body='<div class="head"><h2>'+viewEscape(c.title||k)+'</h2><span class="badge b-warn">'+viewEscape(c.status||'')+'</span></div><div class="modes">'+tab('R')+tab('M')+'</div>';
  if(rt==='M'){
   const m=routes.M||{};
   body+='<div class="note viewIntro"><b>路线 M · '+viewEscape(m.status||'未交付')+'</b><p>'+viewEscape(m.reason||'原生 Stage 01 缺 VLM 配置，未向外部服务发送参考帧。')+'</p><p>证据：'+viewEscape(m.evidence||'M_VLM_BLOCKED.md')+'。原生单图场景默认 scene_only，本轮不冒充已配准视频场景。</p></div>';
  }else{
   const m=c.media||{},R=routes.R||{},a=c.assets||{};
   body+='<div class="note viewIntro"><b>R 状态 · '+viewEscape(R.status||'未复核')+'</b><p>'+viewEscape(R.note||'')+'</p><p>原片：'+viewEscape(c.source_video||'未登记')+'　SHA256 '+viewEscape((c.source_video_sha256||'').slice(0,16))+'　跑次：'+viewEscape(c.run_dir||'')+'</p><p>资产：Stage3 <code>'+viewEscape(a.stage3_glb||'无单文件 GLB')+'</code> '+viewEscape(a.stage3_note||'')+'<br>Stage5 <code>'+viewEscape(a.stage5_glb||'无单文件 GLB')+'</code> '+viewEscape(a.stage5_note||'')+'<br>点云 <code>'+viewEscape(a.point_cloud||'无')+'</code></p></div>';
   body+='<div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(270px,1fr))">'+a1Video('原始视频',m.original_video,'原片缺失',m.frame0)+a1Panel('F0 · 首次位置',m.frame0,'无首帧')+a1Panel('抓取帧（记录/抽样）',m.framepick,'无记录')+a1Panel('放置帧（记录/抽样）',m.frameplace,'无记录')+a1Panel('重力对齐点云',m.cloud,'无同源点云渲染')+a1Panel('Stage3 基础 GLB',m.stage3,'无 Stage3 媒体')+a1Panel('Stage5 MobRT GLB',m.stage5||m.mesh,'无 Stage5 媒体')+a1Video('SAPIEN 仿真回放',m.sim,'无仿真记录',m.frame0)+'</div>';
   if(c.case_id==='grip_092_C9'){
    body+='<div class="note viewIntro" style="border-left:4px solid #b45309"><b>092 逐帧复核 · 剪刀</b><p>F0 剪刀在两个白色圆孔之间、拼缝旁偏上；F36 手到达/接触候选；F48–F54 抬起，F84–F90 放到右侧；F180–F186 再抓起，F240–F252 放回左侧。F324 超出 0–299，不是有效放置帧。</p><p>建模采样帧 28 是采样序号，对应视频 F168（剪刀在右侧、手在旁边），不是 F0。Stage5 剪刀处桌面 y=0.4676 m，剪刀 y=0.4352–0.4868 m，底部穿入桌面约 3.2 cm；Stage3 整体在桌面下。物理 passed 不能替代初始投影/可见性验收。</p></div>';
    body+='<div class="note viewIntro"><b>逐帧定位</b>　<video id="a1LabVideo" muted playsinline controls poster="'+(m.frame0?m.frame0[0]:'')+'" src="'+(m.original_video?m.original_video[0]:'')+'" style="width:100%;max-height:420px;background:#111"></video><div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-top:8px"><input id="a1LabRange" type="range" min="0" max="299" value="0" step="1" style="flex:1"><span id="a1LabTime" class="muted">F0 / 0.00s</span></div><div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:6px"><button data-labf="0">F0</button><button data-labf="36">F36 接触候选</button><button data-labf="54">F54 抬起</button><button data-labf="84">F84 第一次放下</button><button data-labf="168">F168 采样28</button><button data-labf="186">F186 第二次抓</button><button data-labf="240">F240 第二次放</button><button data-labf="299">F299</button><button data-rate="0.25">0.25×</button><button data-rate="0.5">0.5×</button><button data-rate="1">1×</button></div></div>';
    body+='<div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(240px,1fr))">'+[0,36,54,84,168,186,240,299].map(f=>a1Panel('局部放大 F'+f,m['zoom'+f],'缺 F'+f)).join('')+'</div>';
    body+='<div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(280px,1fr))">'+a1Video('第一次抓放 · 局部慢放',m.clip1,'')+a1Video('第二次抓放 · 局部慢放',m.clip2,'')+a1Video('全片 0.5× 慢放',m.fullslow,'')+a1Panel('Stage5 剪刀特写（俯视）',m.stage5_top,'')+a1Panel('Stage5 剪刀侧视 · 蓝面为桌面',m.stage5_side,'')+a1Panel('Stage3 剪刀特写',m.stage3_top,'')+a1Panel('Stage3 cam0 · 原片相机',m.cam0_crop,'')+'</div>';
    body+='<details open><summary>092 复核结论</summary><pre style="white-space:pre-wrap;overflow-wrap:anywhere">'+viewEscape(JSON.stringify(c.review||{},null,2))+'</pre></details>';
   }
   if(R.gaps&&R.gaps.length)body+='<details><summary>缺项与验收范围</summary><pre style="white-space:pre-wrap;overflow-wrap:anywhere">'+viewEscape(JSON.stringify(R.gaps,null,2))+'</pre></details>';
  }
  document.getElementById('view').innerHTML=body;
  document.querySelectorAll('[data-a1]').forEach(b=>b.onclick=()=>window.a1SetRoute(b.dataset.a1));
  const lv=document.getElementById('a1LabVideo');
  if(lv){
   const lr=document.getElementById('a1LabRange'),lt=document.getElementById('a1LabTime');
   const seek=f=>{lv.currentTime=Math.max(0,Math.min(299,f))/15;lt.textContent='F'+f+' / '+(f/15).toFixed(2)+'s'};
   lv.ontimeupdate=()=>{if(document.activeElement!==lr){const f=Math.round(lv.currentTime*15);lr.value=f;lt.textContent='F'+f+' / '+lv.currentTime.toFixed(2)+'s'}};
   lr.oninput=()=>{lv.currentTime=Number(lr.value)/15;lt.textContent='F'+lr.value+' / '+(lr.value/15).toFixed(2)+'s'};
   document.querySelectorAll('[data-labf]').forEach(b=>b.onclick=()=>seek(Number(b.dataset.labf)));
   document.querySelectorAll('[data-rate]').forEach(b=>b.onclick=()=>{lv.playbackRate=Number(b.dataset.rate);lv.play()});
  }
  return;
 }
 if(!['omega_002','omega_151'].includes(k))return olderRender(k,mode);
 const car=k==='omega_002',id=car?'002':'151',prefix='current/c'+id;
 const cloud='media/'+k+'_gravity_'+(car?'hoi4d002_visible_tabletop_roi':'best_plane_origin_anchor')+'_render_gif.gif';
 const desc=mode==='stage2'?(car?'以可见桌面为零高，未确认房间地板。':'MobRT 估计重力方向，使用第 144 帧人工地板标注确定原点。'):mode==='stage5'?(car?'玩具车对齐前景台面。床与枕头的支撑尚未全部确认。':'17 件实体，台面上的 11 件由 MobRT 联合调整。含人工辅助。'):(car?'只释放玩具车。末秒与前景台面保持接触，水平漂移约 1.18 厘米。':'固定带蛋碗，释放 10 件物体。此处为平面碰撞与初始高度联合调整版本。');
 const media=(label,file)=>'<figure><figcaption>'+label+'</figcaption>'+(file.endsWith('.gif')?'<img src="'+file+'">':'<video muted autoplay playsinline controls loop src="'+file+'"></video>')+'</figure>';
 const a=mode==='replay'?media('仿真前 · 实体 GLB',prefix+'final.mp4'):media('原片 · 12 个采样视角',prefix+'rgb.mp4');
 const b=mode==='stage2'?media('重力对齐点云 · 旋转查看',cloud):mode==='stage5'?media('MobRT 调整后 · GLB 渲染',prefix+'final.mp4'):media('SAPIEN · 首帧机位释放 5 秒',prefix+(car?'sim':'flat')+'.mp4');
 document.getElementById('view').innerHTML='<div class="compare">'+a+b+'</div><p class="desc">'+desc+'</p><a href="experiments.html#'+id+'">查看这个案例的实验对照 →</a>　<button id="legacy">展开原有方法与记录</button><div id="extra"></div>';
 document.getElementById('legacy').onclick=()=>olderRender(k,mode);
};
"""


REDIRECT="""<!doctype html><meta charset="utf-8"><script>location.replace('scenes.html'+location.search+location.hash)</script><a href="scenes.html">场景验收</a>"""
def unify(page):
    a=page.index('<div class="top">')
    b=page.index('<div class="bar">',a)
    page=page[:a]+"""<style>
#picker{display:flex;flex-wrap:wrap;gap:18px;margin:20px 0}
#picker label{display:grid;gap:6px;color:#54677a;font-weight:600;flex:1;min-width:0}
#picker select{width:100%;min-width:0;color:#16394b}
#picker label:last-child{flex:2}
#view .modes{display:flex;flex-wrap:wrap}
.bar,#modes,#view .head{display:none!important}
@media(max-width:620px){#picker{display:grid;grid-template-columns:1fr}}
#outcomes{display:flex;flex-wrap:wrap;gap:8px;margin:16px 0}
#outcomes button{cursor:pointer;padding:9px 14px;border:1px solid #bfd0da;background:white;border-radius:8px;color:#27475a;font:inherit}
#outcomes button[aria-pressed=true]{background:#134958;color:white;border-color:#134958}
#info{border-left:4px solid #78909c;background:#edf2f6;color:#29455b;padding:12px 16px;line-height:1.65}
#info[data-result=pass]{border-color:#087666;background:#e4f5ef;color:#12584c}
#info[data-result=fail],#info[data-result=part]{border-color:#c57b32;background:#fff3e1;color:#774215}
</style><h1>Agent 1 · 视频场景验收</h1>
<div class="muted">按 SAPIEN 接触与漂移记录分类。原机位、建模完整性和抓取能力单独核对。</div>
<div id="outcomes" role="group" aria-label="按物理结果筛选"></div>
<div id="picker"><label>视频来源<select id="dataset"></select></label><label>视频<select id="clip"></select></label></div>
<div id="info" class="muted"></div>"""+page[b:]
    a=page.index(' body+=',page.index('function a1bRender'))
    b=page.index(' body+=\'<nav',a)
    page=page[:a]+page[b:]
    page=page.replace('t[2].map(it=>','t[2].filter(it=>c.media[it[0]]).map(it=>').replace('.join("")+\'</div>\';\n if(a1bTab', '.join("")+\'</div>\';\n if(!(a1bTab==="t5"&&c.media.source_camera)&&!stageEvidence(c,a1bTab)&&!t[2].some(it=>c.media[it[0]]))body+=\'<p class="note">该视频尚无此项展示文件。</p>\';\n if(a1bTab')
    page=page.replace('if(a1bTab==="t3")','if(a1bTab==="t3"&&(c.scale||c.alignment))').replace('if(a1bTab==="t5")','if(a1bTab==="t5"&&c.physics)').replace('a1bTab=b.dataset.a1t;a1bRender(k)','a1bTab=b.dataset.a1t;showClip()').replace('米制冷制','米制校准')
    a=page.index('const q=new URLSearchParams(location.search);')
    b=page.index('</script>',a)
    return page[:a]+PICKER+page[b:]
PICKER=r"""
const ds=document.querySelector('#dataset'),clip=document.querySelector('#clip');
const groups={'自采视频':[],HOI4D:[],EgoDex:[],RoboMoCap:[],EgoExplorer:[]};
const fields={original_video:'v1_video',frame0:'v1_f0',framepick:'v2_pick',frameplace:'v2_place',cloud:'v3_cloud',stage3:'v4_s3_iso',stage5:'v4_s5_iso',sim:'v5_sim'};
for(const [key,c] of Object.entries(PIPELINE_CASES)){
 if(!key.startsWith('a1_all_'))continue;
 const id=key.slice(7),fresh='a1b_'+id,src=PIPELINE_CASES[fresh],m={};
 const group=c.title.startsWith('HOI4D')?'HOI4D':c.title.startsWith('EgoDex')?'EgoDex':'自采视频';
 for(const [old,n] of Object.entries(fields))if(c.media[old])m[n]=c.media[old];
 for(const id of ['cloud_basic','cloud_final','candidate_sim','candidate_view','mask_movie','labels_start','labels_later','before_pick','after_pick','before_place','after_place','floor_before','floor_profile','basic_profile','mesh_profile','physics_compare','hybrid_sim','hybrid_camera','seat_sim','seat_camera','omit_sim','omit_camera','room_cloud','room_video','plain_video','room_3dgs','room_3dgs_png','room_3dgs_video','room_3dgs_only_video','pc12_video','room3dgs_3way','room3dgs_3way_row'])if(c.media[id])m[id]=c.media[id];
 if(c.media.mesh)m.mesh_reference=c.media.mesh;
 if(c.media.source_camera)m.source_camera=c.media.source_camera;
 if(c.media.pose_stage5)m.pose_stage5=c.media.pose_stage5;
 if(c.media.masks)m.masks=c.media.masks;
 if(c.media.observed)m.observed=c.media.observed;
 if(c.media.direct)m.direct=c.media.direct;
 if(c.media.directsim)m.directsim=c.media.directsim;
 if(c.media.directcamera)m.directcamera=c.media.directcamera;
 if(c.review_only){delete m.v4_s3_iso;delete m.v4_s5_iso;}
 const name=src?src.title.split('（')[0]:c.title.replace(/^HOI4D (\d+) · (.+)$/,'$2 · $1').replace(/^EgoDex /,'').replace('HOI4D 151','厨房台面 · 151').replace('（额外）','');
 if(!src)PIPELINE_CASES[key]={...c,media:m,labels:Object.assign({v2_pick:'抓取候选帧',v2_place:'放置候选帧'},c.labels||{}),status:c.status||'已有展示文件 · 以各项实测为准'};
 groups[group].push([src?fresh:key,name,id]);
}
groups.HOI4D.sort((a,b)=>a[1].slice(-3).localeCompare(b[1].slice(-3)));
/* 真实登记优先：新数据集条目由 cases.json 注入（dataset_group），缺失时才落占位 */
for(const [key,c] of Object.entries(PIPELINE_CASES)){
 if(c.dataset_group&&groups[c.dataset_group])groups[c.dataset_group].push([key,c.picker_name||c.title,c.scene_id||key]);
}
for(const [group,id,name] of [['RoboMoCap','LM01_006','RoboMoCap · LM01 / 006'],['RoboMoCap','LM01_003','RoboMoCap · LM01 / 003'],['RoboMoCap','LM01_009','RoboMoCap · LM01 / 009'],['EgoExplorer','explorer_001','EgoExplorer · 001'],['EgoExplorer','explorer_004','EgoExplorer · 004'],['EgoExplorer','explorer_010','EgoExplorer · 010']]){
 const ex=PIPELINE_CASES[id];
 if(ex&&ex.media&&Object.keys(ex.media).length)continue;
 PIPELINE_CASES[id]=Object.assign({title:name,media:{},status:'待选片 · 暂无验收结果'},ex||{});
 if(!groups[group].some(x=>x[0]===id))groups[group].push([id,name,id]);
}
for(const g of ['RoboMoCap','EgoExplorer'])groups[g].sort((a,b)=>String(a[1]).localeCompare(String(b[1]),'zh'));
const outcomes={all:'全部案例',pass:'导入件接触通过',historyOnly:'历史回放',part:'待复核',fail:'物理失败',block:'缺本次物理记录',new:'仅有原片',ref:'额外参考'};
const entries=Object.values(groups).flat();
function verdict(k){
 const c=PIPELINE_CASES[k],p=c.physics;
 if(c.dataset_group&&!p)return 'new';
 if(k.endsWith('grip_154_C7'))return 'ref';
 if(c.review_flag==='failed'||p?.passed===false)return 'fail';
 if(c.review_flag==='review'||(p&&/部分通过|未决/.test(c.status||'')))return 'part';
 if(p&&p.scope==='historical')return 'historyOnly';
 if(p&&p.passed===true)return /部分通过/.test(c.status||'')?'part':'pass';
 return p&&p.passed===false?'fail':'block';
}
const params=new URLSearchParams(location.search),wanted=(params.get('scene')||'gravity_bcae6a13e27b').replace(/^a1_all_|^a1b_/,'');
const filters=document.getElementById('outcomes');
let state='all';
for(const [value,title] of Object.entries(outcomes)){
 const count=entries.filter(([k])=>value==='all'||verdict(k)===value).length;
 if(!count)continue;
 const b=document.createElement('button');b.type='button';b.dataset.state=value;b.textContent=title+'  '+count;
 b.onclick=()=>{state=value;a1bTab=value==='new'?'t1':'t5';chooseGroup(null)};filters.append(b);
}
a1bTab=A1B_TABS.some(x=>'#'+x[0]===location.hash)?location.hash.slice(1):({stage2:'t3',stage5:'t4',replay:'t5'}[params.get('mode')]||'t5');
function showClip(){
 const k=clip.value,c=PIPELINE_CASES[k];if(!c)return;

 history.replaceState(null,'','?scene='+encodeURIComponent(k)+'#'+a1bTab);
 const tag=verdict(k),box=document.getElementById('info');
 box.dataset.result=tag;
 box.textContent=outcomes[tag]+'　'+(c.physics_reason||c.status||'暂无检查记录');
 a1bRender(k);
}
const subset=g=>groups[g].filter(([k])=>state==='all'||verdict(k)===state);
function chooseVideo(id){
 clip.replaceChildren();
 for(const [k,name,base] of subset(ds.value))clip.add(new Option(name+' · '+outcomes[verdict(k)],k,false,base===id));
 showClip();
}
function chooseGroup(id){
 ds.replaceChildren();
 for(const g of Object.keys(groups)){
  const list=subset(g);
  if(list.length)ds.add(new Option(g+'  ·  '+list.length,g,false,list.some(x=>x[2]===id)));
 }
 for(const b of filters.children)b.setAttribute('aria-pressed',String(b.dataset.state===state));
 chooseVideo(id);
}
ds.onchange=()=>chooseVideo();clip.onchange=showClip;chooseGroup(wanted);
"""
