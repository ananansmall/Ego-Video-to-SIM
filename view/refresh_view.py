"""Publish existing verified media into one stable viewer; does not run inference."""
from pathlib import Path
import argparse
import json
import shutil
import zipfile

ROOT = Path('/mnt/data_8THDD/lza/workspace/robot_world_ws/src')
AGENT = ROOT / 'agent合集/测试仿真agent'
DAY = AGENT / 'test/output/2026-12-11'
VIEW = ROOT / 'ReplicateAnyScene/view'


def initial_cases():
    old = DAY / 'end-to-end-repair-01'
    new = DAY / 'eight-full-acceptance-01'
    definitions = [
        ('omega_weixin', '微信视频', old/'weixin', 'weixin', '部分通过：源位置/支撑仍有问题', ['3个实体；手持盒无手部刚体，不能当支撑已验证']),
        ('omega_3chair', '三椅与瓶子', old/'3chair', '3chair', '部分通过：两个父支撑未确认', ['9个实体；瓶子接触120/120，家具为静态几何检查']),
        ('omega_2chair', '双椅与瓶子', old/'2chair', '2chair', '物理基线通过；源视角复核未过', ['展示GLB和成功物理基线GLB哈希不同，分项记录，不冒充同文件']),
        ('omega_151', 'HOI4D 151', new/'hoi4d151', '151', '实测完成：失败', ['GLB保留19个实例；仿真导入12个，排除7个；物理/源视角检查失败']),
        ('omega_002', 'HOI4D 002', new/'hoi4d002', 'hoi4d002', 'GLB已生成；仿真/媒体待完成', ['真实房间地板未验证；自动关系存在自支撑候选，需明确失败证据']),
        ('omega_112', 'HOI4D 112', new/'hoi4d112', 'hoi4d112', '资产生成进行中', ['5个源视频实例；房间地板高度未验证']),
        ('omega_egodex11', 'EgoDex 11', new/'egodex11', 'egodex11', '实测完成：源一致性失败', ['3个实体；物理接触稳定；源深度差约0.243候选单位，尺度/真实地板未验证']),
        ('omega_egodex101', 'EgoDex 101', new/'egodex101', 'egodex101', '实测完成：源一致性失败', ['3个实体；物理接触稳定；源深度差约0.546候选单位，尺度/真实地板未验证']),
    ]
    cases = {}
    for key, title, run, cloud, status, notes in definitions:
        media = {
            'stage2': [run/'artifacts/stage2_orbit.gif', run/f'artifacts/pointcloud_render/{cloud}/orbit.gif', DAY/f'eight-render-01/cloud/{cloud}/orbit.gif'],
            'stage5': [run/'artifacts/acceptance/solid_stage5_entity_orbit.gif', run/'artifacts/mesh_render/entity_orbit.gif'],
            'replay': [run/'artifacts/acceptance/physics.gif', run/'artifacts/mobrt_native/simulator.gif'],
            'mp4': [run/'artifacts/mobrt_native/comparison.mp4'],
        }
        if cloud == '3chair':
            media['replay'] = [run/'artifacts/acceptance/physics_raw_stage5.gif']
            media['mp4'] = [run/'mobrt_raw_stage5_20261211T104137Z/comparison.mp4']
        if cloud == 'weixin':
            media['mp4'] = [run/'artifacts/acceptance/physics.mp4']
        if cloud == '2chair':
            media['stage2'] = [run/'artifacts/acceptance/pointcloud_stage2_orbit.gif']
            media['stage5'] = [run/'artifacts/acceptance/ras_stage5_entity_orbit.gif']
            media['replay'] = [run/'artifacts/acceptance/physics_original_2chair.gif']
            media['mp4'] = [run/'artifacts/acceptance/physics_original_2chair.mp4']
        if cloud == '151':
            media['stage5'] = [run/'artifacts/media/hoi4d151_stage5_triangle_mesh_orbit.gif']
            media['replay'] = [run/'artifacts/media/hoi4d151_sapien_physx.gif']
            media['mp4'] = [run/'artifacts/media/hoi4d151_sapien_physx.mp4']
        cases[key] = dict(title=title, run_dir=str(run), status=status, notes=notes,
                          media_sources={k: [str(p) for p in v] for k, v in media.items()})
    return cases


def publish(source, alias):
    if not source.is_file():
        return None
    source.resolve().relative_to(ROOT.resolve())
    destination = VIEW / 'media' / alias
    if destination.is_symlink():
        if destination.resolve() != source.resolve():
            destination.unlink()
        else:
            return 'media/' + alias
    if not destination.exists():
        destination.symlink_to(source.resolve())
    return 'media/' + alias


def refresh(bundle=None):
    (VIEW/'media').mkdir(parents=True, exist_ok=True)
    (VIEW/'templates').mkdir(exist_ok=True)
    registry = VIEW/'cases.json'
    if not registry.exists():
        registry.write_text(json.dumps(initial_cases(), ensure_ascii=False, indent=2))
    cases = json.loads(registry.read_text())
    if cases == []:
        cases = {}
    if not isinstance(cases, dict):
        raise ValueError("cases.json must be a mapping")
    manifest = {}
    for key, case in cases.items():
        run = Path(case['run_dir'])
        media = {}
        source_records = {}
        sources = dict(case['media_sources'])
        for key_name, relative in [('floor_profile','view/gravity/floor_profile.gif'),
                                   ('basic_profile','view/gravity/basic_profile.gif'),
                                   ('mesh_profile','view/gravity/mesh_profile.gif'),
                                   ('mask_movie','instance_masks.mp4')]:
            if key_name == 'mask_movie' and 'masks' in sources:
                continue
            if (run/relative).is_file():
                sources.setdefault(key_name,[str(run/relative)])
        for kind, paths in sources.items():
            source = next((Path(p) for p in paths if Path(p).is_file()), None)
            if source:
                media[kind] = publish(source, key+'_'+kind+source.suffix)
                source_records[kind] = str(source)
        acceptance = next((p for p in [run/'acceptance.json', run/'artifacts/acceptance/acceptance.json'] if p.is_file()), None)
        entry = dict(case, media=media, resolved_media_sources=source_records,
                     mesh_exists=Path(case.get('mesh_path_override', run/'final_scene_stage5.glb')).is_file(),
                     mesh_path=str(case.get('mesh_path_override', run/'final_scene_stage5.glb')),
                     acceptance_path=str(acceptance) if acceptance else None)
        methods = []
        for method in case.get('stage2_methods', []):
            item = dict(method)
            for kind in ['render_gif', 'render_png','render_mp4']:
                if item.get(kind):
                    source = Path(item[kind])
                    item[kind] = publish(source, key+'_gravity_'+str(item.get('method_id', len(methods)))+'_'+kind+source.suffix)
            methods.append(item)
        entry['stage2_methods'] = methods
        if acceptance:
            entry['original_acceptance'] = json.loads(acceptance.read_text())
        if case.get("trace_source"):
            trace_path=Path(case["trace_source"])
            trace=json.loads(trace_path.read_text())
            trace.pop("paths",None)
            run_base=trace_path.parent.parent
            trace.update(label=case["trace_label"],
                         video=publish(run_base/"comparison.mp4",key+"_trace_"+trace["sha"][:8]+".mp4"),
                         profile=publish(Path(case["trace_profile"]),key+"_trace_"+trace["sha"][:8]+".gif"))
            entry["stage_trace"]=trace
            media.update(trace_video=trace["video"],trace_profile=trace["profile"])
        manifest[key] = entry
    comparison = DAY/'stage5-mobrt-relations-ab'
    ab = publish(comparison/'renders/solid_ras_vs_mobrt.gif', 'stage5_ab.gif')
    template = VIEW/'templates/index.html'
    if not template.exists():
        shutil.copy2(comparison/'artifacts/html-review/index.html', template)
    html = template.read_text()
    current_panel = VIEW/'current/panel.html'
    if current_panel.is_file():
        heading = '<h1>案例浏览 · RAS × MobRT</h1>'
        html = html.replace(heading, heading + current_panel.read_text(), 1)
        html = html.replace('案例浏览 · RAS × MobRT · 2026-12-11','案例浏览 · RAS × MobRT · 2026-12-12')
    html = html.replace('q.get("mode") || "replay"', 'q.get("mode") || "stage2"').replace('q.get("scene") || "omega_3chair"', 'q.get("scene") || "grip_001_C1"')
    html = html.replace('</style>', '''#view>.viewIntro{order:0!important}.anchorCloud a{display:block;overflow:hidden}.anchorCloud figcaption{font-weight:700;font-size:16px}
    .chooser{padding:14px 16px;background:white;border:1px solid #cfdae5;border-radius:12px;margin-bottom:12px}
    .chooser a,.chooser button,.tier{display:inline-block;padding:7px 10px;margin:3px;border:1px solid #bfd4dd;border-radius:6px;background:#f4f9fb;color:#184663;font:inherit;text-decoration:none;cursor:pointer}
    .chooser .on,.tier.on{background:#095951;color:white}.chooser summary{cursor:pointer;font-weight:600}
    #view .cloudPair{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.65fr);gap:12px;margin:8px 0;align-items:start}
    .cloudPair img,.cloudPair video{width:100%;display:block}.cloudPair figcaption{font-size:15px;padding:6px}
    #view p{line-height:1.6}#view section{min-width:0}#view .head{flex-wrap:wrap}
    @media(max-width:780px){#view .cloudPair{grid-template-columns:1fr}}
    </style>''', 1)
    marker = 'const q=new URLSearchParams(location.search);'
    assert marker in html, 'stable template startup marker missing'
    js = r'''
const PIPELINE_CASES = __CASES__;
const PIPELINE_AB = __AB__;
function viewEscape(v){return String(v).replace(/[&<>\"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]||c));}
sel.innerHTML='';
for(const [k,c] of Object.entries(PIPELINE_CASES)){const o=document.createElement('option');o.value=k;o.textContent=c.title;sel.appendChild(o);}
modeSel.options[0].textContent='重力对齐点云';modeSel.options[1].textContent='实体 GLB';modeSel.options[2].textContent='SAPIEN 仿真';
const records=Object.entries(PIPELINE_CASES);
const hoi=records.filter(([k,c])=>c.dataset==='HOI4D');
document.querySelector('.hint').textContent='HOI4D 共 '+hoi.length+' 段 · 原 20 例已保留';
const priorLegend=document.querySelector('.bar').nextElementSibling;
if(priorLegend&&priorLegend.classList.contains('note'))priorLegend.textContent='先看原视频与旋转点云，再切换实体和仿真。三椅新布局直接调用 MobRT A03；其他视频按实际执行阶段展示。';
function caseLinks(group,selected){
 return group.map(([id,x])=>'<a class="'+(id===selected?'on':'')+'" href="?scene='+encodeURIComponent(id)+'&mode=stage2">'+viewEscape(x.title.replace('HOI4D ',''))+'</a>').join('');
}
function enableCloud(section,path,key){
 const tag=document.createElement('script');
 tag.src=path;
 tag.onerror=()=>section.textContent='无法读取交互点云。请保留页面旁边的 media 文件夹。';
 tag.onload=()=>{
  const d=window.cloudData;
  if(!section.isConnected||d.key!==(PIPELINE_CASES[key].grip_id||key))return;
  const raw=Uint8Array.from(atob(d.points),ch=>ch.charCodeAt(0)),buf=new DataView(raw.buffer);
  const pts=new Float32Array(d.n*3);
  for(let i=0;i<d.n;i++)for(let j=0;j<3;j++)pts[3*i+j]=buf.getInt16(i*10+2*j,true)*d.step;
  section.innerHTML='<div style="background:#112031;color:white;padding:12px;border-radius:10px"><b>交互点云 · 拖动旋转，滚轮缩放</b>　<button>重置视角</button><canvas width="960" height="650" style="display:block;width:100%;touch-action:none;cursor:grab"></canvas><label>剔除低置信度点 <input type="range" min="0" max="90" value="10" style="width:47%;vertical-align:middle"> <strong></strong></label><div style="font-size:14px;margin-top:6px"></div></div>';
  const cv=section.querySelector('canvas'),ctx=cv.getContext('2d'),slider=section.querySelector('input');
  const labels=d.labels?Uint8Array.from(atob(d.labels),ch=>ch.charCodeAt(0)):null;
  const layer=document.createElement('select');
  if(labels){
   layer.innerHTML='<option value="all">全部原色点</option><option value="0">静态背景候选</option><option value="1">目标类别（含同类物体）</option><option value="nohand">移除手臂和手</option><option value="2">手和手臂</option><option value="3">背景中未获多帧支持的点</option>';
   layer.style='display:block;max-width:100%;margin-top:10px;color:#10243b;background:white';
   cv.before(layer);layer.onchange=()=>{if(layer.value==='1'||layer.value==='2')slider.value='0';update()};
  }
  const bitmap=ctx.createImageData(cv.width,cv.height),pixels=new Uint32Array(bitmap.data.buffer),zbuf=new Float32Array(pixels.length);
  let yaw=-.45,pitch=.32,zoom=1,last=null,pending=false;
  function draw(){
   pending=false;
   const s=286*zoom/d.radius,a=Math.cos(yaw),b=Math.sin(yaw),h=Math.cos(pitch),v=Math.sin(pitch),threshold=+slider.value;
   const [ax,ay,az]=d.center;
   const dx=s*(a*ax-b*ay),dy=s*(v*(ax*b+ay*a)+h*az);
   const cx=480+(PIPELINE_CASES[key].raw_only?0:Math.max(-230,Math.min(230,dx*.42)));
   const cy=325-(PIPELINE_CASES[key].raw_only?0:Math.max(-128,Math.min(128,dy*.48)));
   pixels.fill(0xff20150d);zbuf.fill(Infinity);
   let count=0;const active=layer.value;
   for(let i=0;i<d.n;i++){
    const j=i*10;if(raw[j+9]<threshold)continue;
    if(labels&&active!=='all'&&(active==='nohand'?labels[i]===2:labels[i]!==Number(active)))continue;
    count++;
    const x=pts[3*i],y=pts[3*i+1],z=pts[3*i+2],f=x*b+y*a;
    const u=Math.round(cx+s*(a*x-b*y)),w=Math.round(cy-s*(v*f+h*z)),depth=h*f-v*z;
    if(u<0||u>957||w<0||w>647)continue;
    const color=0xff000000|(raw[j+8]<<16)|(raw[j+7]<<8)|raw[j+6];
    for(let r=0;r<2;r++)for(let l=0;l<2;l++){
     const k=(w+r)*960+u+l;if(depth<zbuf[k]){zbuf[k]=depth;pixels[k]=color}
    }
   }
   ctx.putImageData(bitmap,0,0);
   const [x,y,z]=d.center;
   const ox=cx-s*(a*x-b*y),oy=cy+s*(v*(x*b+y*a)+h*z);
   function axis(dx,dy,color,name){
    const px=ox+dx,py=oy+dy,t=Math.atan2(dy,dx);
    ctx.strokeStyle=color;ctx.fillStyle=color;ctx.lineWidth=4;ctx.beginPath();ctx.moveTo(ox,oy);ctx.lineTo(px,py);ctx.stroke();
    ctx.beginPath();ctx.moveTo(px,py);ctx.lineTo(px-16*Math.cos(t-.43),py-16*Math.sin(t-.43));ctx.lineTo(px-16*Math.cos(t+.43),py-16*Math.sin(t+.43));ctx.fill();
    ctx.fillText(name,px+6,py+5);
   }
   ctx.font='bold 23px sans-serif';ctx.shadowColor='#000';ctx.shadowBlur=5;
   if(PIPELINE_CASES[key].raw_only){
    ctx.fillStyle='#ffd893';ctx.fillText('原始重建 · 无可靠重力方向',24,40);
   }else{
    axis(142*a,-142*v*b,'#ff8181','X');axis(-142*b,-142*v*a,'#52eeab','Y');axis(0,-155*h,'#65c8ff','+Z');axis(0,155*h,'#df97ff',key==='omega_151'?'重力 −Z':'候选 −Z');
    ctx.fillStyle='#ffe050';ctx.beginPath();ctx.arc(ox,oy,9,0,Math.PI*2);ctx.fill();ctx.fillText('O',ox+10,oy-12);
   }
   ctx.shadowBlur=0;
   section.querySelector('strong').textContent=threshold+'% · 阈值 '+d.thresholds[threshold].toFixed(2);
   section.querySelector('input').closest('label').nextElementSibling.textContent='本次保留 '+count.toLocaleString()+' / '+d.n.toLocaleString()+' 个显示样本。原始有效点 '+d.total.toLocaleString()+'。阈值按原始深度置信度分位数计算。';
  }
  function update(){if(!pending){pending=true;requestAnimationFrame(draw)}}
  cv.onpointerdown=e=>{cv.setPointerCapture(e.pointerId);last=[e.clientX,e.clientY]};
  cv.onpointermove=e=>{if(last){yaw+=(e.clientX-last[0])*.009;pitch=Math.max(-1.4,Math.min(1.4,pitch+(e.clientY-last[1])*.008));last=[e.clientX,e.clientY];update()}};
  cv.onlostpointercapture=()=>{last=null};
  cv.onwheel=e=>{e.preventDefault();zoom=Math.min(6,Math.max(.3,zoom*Math.exp(-e.deltaY*.001)));update()};
  section.querySelector('button').onclick=()=>{yaw=-.45;pitch=.32;zoom=1;update()};slider.oninput=update;draw();
 };
 document.head.appendChild(tag);
}
render=function(k,mode){
 const c=PIPELINE_CASES[k];if(!c)return;
 const title={stage2:'重力对齐点云',stage5:'实体 GLB',replay:'SAPIEN 仿真'}[mode];
 const captions={stage2:'三维点云旋转（候选方向、真实地板高度和尺度分别看验收记录）',stage5:'关系调整后GLB：真实三角面、光照与阴影',replay:'原MobRT/SAPIEN仿真器实际回放'};
 const visibleStatus=mode==='stage2'?(c.stage2_status||'重力方向、地板高度和尺度分别核验'):(mode==='stage5'&&c.layout_status?c.layout_status:(mode==='replay'&&c.simulation_status?c.simulation_status:c.status));
 let body='<div class="head"><h2>'+viewEscape(c.title)+' · '+title+'</h2><span class="badge b-warn">'+viewEscape(visibleStatus)+'</span></div>';
 if(c.stage2_only&&mode!=='stage2'){
  document.getElementById('view').innerHTML=body+'<div class="note">这个案例只测试了重建和方向，未生成实体和仿真。<a href="?scene='+k+'&mode=stage2">查看三维点云</a>　<a href="?scene=omega_3chair&mode=replay">查看三椅实测</a></div>';
  return;
 }
 if(mode==='stage2'){
  const original=records.filter(([id,x])=>x.original_twenty);
  const others=records.filter(([id,x])=>x.dataset!=='HOI4D'&&x.dataset!=='EgoDex');
  const group=hoi.filter(([id,x])=>x.gripper);
  function gallery(items,old){
   return '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(235px,1fr));gap:10px">'+items.map(([id,x])=>{
    const m=x.stage2_methods.find(t=>old?t.method_id==='best_plane_origin_anchor':t.gripper);
    return '<a style="display:block" href="?scene='+encodeURIComponent(id)+'&mode=stage2">'+viewEscape(x.title)+'<img loading="lazy" style="width:100%;height:auto" src="'+m.render_gif+'"><small>'+viewEscape(m.title)+'</small></a>';
   }).join('')+'</div>';
  }
  body+='<div class="chooser"><b>HOI4D · 夹爪任务候选 10 段</b>　来自 assets 关键帧目录，点击切换<div>'+caseLinks(group,k)+'</div><details '+(location.hash==='#ten'?'open':'')+'><summary>同时看 10 段旋转点云</summary>'+gallery(group,false)+'</details><details '+(location.hash==='#twenty'?'open':'')+'><summary>原 20 例旋转对照 · 展开看全部动图</summary>'+gallery(original,true)+'</details><a href="?scene=omega_002&mode=stage2">002 · 背景与三档光照</a><details><summary>全部 HOI4D · '+hoi.length+' 段，含其他关键帧样例</summary>'+caseLinks(hoi,k)+'</details><details><summary>微信、椅子和其他样例</summary>'+caseLinks(others,k)+'</details></div>';
  if(c.gripper){
   const li=c.point_sample.layer_info;
   body+='<p>按文件名检出 '+c.initial_hits+' / 16 帧 → 按原片提示「'+viewEscape(c.prompt_class)+'」检出 '+li.target+' / 16 帧。交互点云保留采样点的原始 RGB。旋转动图从有效深度中抽样，未按置信度截断。'+(c.raw_only?'本例没有可靠平面，不能把原始坐标轴当作重力。':'平面法向由相机上方向辅助定号，仍需独立核验。')+'</p>';
   body+='<div class="note viewIntro"><b>VGGT-Omega 三维点 → RANSAC 平面候选</b>　深度置信度 P10 表示滤掉最低约 10%，分数不代表物体识别概率。滑条只影响交互点云。查看目标或手时自动切到 P0，避免小物体被滤掉。<br>16 帧中 SAM3 检出目标类别 '+li.target+' 帧、手或手臂 '+li.hands+' 帧。背景先排除两类，再保留至少两帧有 P10 以上观测的空间格。空洞未补，漏检可能残留。目标点汇集多个时刻，不能据此判定 GLB 已贴合。'+(c.stage2_only?'':' 本轮重建与历史实体、仿真分开验收。')+'</div>';
  }
  if(c.stage2_case_id)body+='<details><summary>为什么平面找对了，画面还会倒置或偏高？</summary><p>平面有两个相反的法向。151 旧算法曾用墙中心翻转地面法向，导致倒置。水平面即使找对，也不一定是地板。若只改零点，所有物体之间的距离与高度差都不变。</p><p>20 段视频中，17 段的历史 RAS 与点云平面法方向差不超过 2.7°。这只反映方法之间的一致性。151 的独立参考、002 的窄地板和笔记本的可见桌面需分开看。</p></details>';
  if(k==='omega_151')body+='<div class="note viewIntro"><b>151 · 地板法向已转到 +Z，重力沿 −Z。</b> 自动选面高出人工地板约 0.655 个重建单位，第 144 帧人工地板定零点后，第 221 帧独立验证方向差 2.09°，高度绝对误差中位数 0.00275 个重建单位。旧 RAS 方向差 177.19°，仅保留作错误对照。实体已换系，物理录像仍来自旧坐标。</div>';
  if(c.direction_comparison)body+='<p><strong>'+viewEscape(c.direction_comparison)+'</strong></p>';
 }
 const src=c.media[mode];
 if(c.media.lighting&&mode!=='replay'){
  body+='<details open><summary>002 · 原机位背景与 GLB 灯光试验</summary><p>从 32 帧彩色深度数据中排除玩具、疑似移动的支撑面和手，保留静态家具。未观测区域留黑。固定机位和材质，只改实体的环境光和方向光。背景保留原视频光照，未加入物理碰撞。原机位有效背景覆盖 65.2%。<b>首帧玩具偏差出现在 Stage 3 之后。</b> 同相机、同掩膜、各采样 25 万点，Stage 3 → Stage 5 的投影交并比从 0.790 降到 0.053。玩具中心下降 0.095 个重建单位。点云到网格样本的距离中位数从 0.0029 增至 0.0746。下方灯光演示用 Stage 5，未通过摆放验收。历史 GLB 与原深度的重叠区绝对差中位数为 0.139 个重建单位，位置未通过验收。</p><div class="cloudPair"><video style="width:100%" src="'+c.media.lighting+'" muted autoplay loop playsinline controls></video><div><select onchange="this.nextElementSibling.src=this.value">'+['background_rgb','light_low','light_balanced','light_bright'].map((n,i)=>'<option value="'+c.media[n]+'">'+['仅背景','弱光','均衡','强光'][i]+'</option>').join('')+'</select><img style="width:100%" src="'+c.media.background_rgb+'"></div></div></details>';
 }

 function panel(label,path,missing){
  const title=viewEscape(label);
  if(!path)return '<figure><figcaption>'+title+'</figcaption><div class="note">'+viewEscape(missing)+'</div></figure>';
  return '<figure><figcaption>'+title+'</figcaption><a href="'+path+'" target="_blank"><img src="'+path+'" alt="'+title+'"></a></figure>';
 }
 if(mode==='stage5'){
  if(k==='omega_weixin'){
   body+='<div class="note viewIntro"><b>微信 · 首帧位置与桌面高度分开验收</b><p>第 0 帧耳机盒的网格中心与点云中心相距约 7 毫米，用同批相机投影世界坐标中位点，中心相差 1.70 像素。当前盒子在初始位置。旧版选取第 144 帧，掩膜内点云高达约 60 厘米，触发了错误的网格替换。</p><p>首帧桌面点云中位高度约 0.83 米，模型近水平面最密集处约 0.93 米。网格没有单一干净桌面，尚不能判定准确高度误差。下方 ISO 表示斜上方观察，和原机位不能直接按像素比较。</p></div>';
  }
  if(c.media.direct_layout){
   const d=c.direct_metrics;
   body+='<div style="order:0"><h3>本轮 · 跳过 RAS Stage 5</h3>'+panel('原片第 76 帧 / Stage 3 加两件床头柜 / MobRT A03',c.media.direct_layout,'')+'<p>读取已核对的支撑关系。8 件按候选地面就位，瓶子对桌子、路由器对右柜做距离场求解。窗帘保持原位。距离场 '+d.sdf_build_seconds.toFixed(1)+' 秒，求解 '+d.solve_seconds.toFixed(1)+' 秒。桌子移动约 25.7 厘米，瓶子移动约 28.3 厘米。窗帘低于候选地面约 14.9 厘米。此处以场景单位按米解释，绝对尺度另验。原片此时正在抓瓶，静态布局没有重放手部动作。</p><details><summary>位移、支撑和碰撞采样</summary><pre style="white-space:pre-wrap;overflow-wrap:anywhere">'+viewEscape(JSON.stringify(d.objects,null,2))+'</pre></details></div>';
  }
  if(c.media.layout_four){
   body+='<details open style="order:0"><summary>历史同输入对照 · 原片 / 输入 / RAS / MobRT</summary>'+panel('三组网格均为 11 件，同一相机',c.media.layout_four,'')+'<p>此组输入的 9 件旧资产经过 RAS Stage 5，另外补了两柜。RAS 再求解用时 1213.3 秒，MobRT 距离场和求解共 217.0 秒。RAS 自检 10 件正常，窗帘缺支撑。两组耗时范围不同。</p></details>';
  }else if(c.media.a03_11_compare){
   body+='<div style="order:0"><h3>补建两件床头柜后 · 原片第 76 帧同机位对照</h3>'+panel('原视频 / 11 件输入 / MobRT A03 求解后',c.media.a03_11_compare,'')+'<p>11 件实体全部保留。原片此时手持瓶子，静态布局没有重放抓取动作。距离场构建 182.3 秒，求解 34.7 秒。路由器移动约 4.1 厘米，瓶子累计移动 28.3 厘米，仍需核对初始位置。下方历史九件对照与旧仿真不能用来验证这次求解。</p></div>';
  }
  body+='<div class="note">原片用于核对物体位置。只有标明同机位的实体图可以直接比较。MobRT 栏仅收录物理步进前的关系布局。</div>';
  body+='<div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(270px,1fr))">'+[
   panel('原视频首帧',c.media.source_frame,'原片来源待核对。'),
   panel('Stage 3 · 初始资产',c.media.stage3,'同源 Stage 3 渲染尚未登记。'),
   panel(c.stage5_label||'Stage 5 · 关系调整后',c.media.stage5_compare||c.media.stage5,'同源 Stage 5 渲染尚未登记。'),
   panel('MobRT · 关系布局（仿真前）',c.media.mobrt_layout,'此例尚无已核原生布局。下游的 SAPIEN 回放在第三项。')
  ].join('')+'</div>';
 }else if(mode==='stage2'&&(c.media.original_video||c.stage2_methods?.length)){
  const methods=c.stage2_methods||[];
  const tiers=methods.filter(m=>m.density_test);
  const showable=m=>m.render_mp4||m.render_gif||m.render_png;
  const anchor=methods.find(m=>m.gripper)||tiers[1]||methods.find(m=>m.method_id==='best_plane_origin_anchor')||methods.find(showable);
  const mainMedia=anchor?showable(anchor):c.media.stage2;
  function movie(m){
   const path=showable(m);
   if(!path)return '';
   if(path.endsWith('.mp4'))return '<figure><figcaption>'+viewEscape(m.title)+'</figcaption><video muted autoplay loop controls playsinline src="'+path+'"></video></figure>';
   return panel(m.title,path,'');
  }
  if(tiers.length){
   body+='<div class="note viewIntro"><b>151 深度置信度</b>　切换下方动图与交互视图。滑条仅调整交互点云。<div>'+tiers.map((m,i)=>'<button class="tier '+(m===anchor?'on':'')+'" data-tier="'+i+'">P'+m.confidence_percentile+' · 剔除最低 '+m.confidence_percentile+'%</button>').join('')+'</div></div>';
  }
  const first=anchor||{title:'历史点云 · 无本轮方法对比',render_gif:mainMedia};
  if(c.media.original_video){
   body+='<div class="cloudPair"><figure><figcaption>原视频 · 可暂停和拖动</figcaption><video controls muted autoplay loop playsinline src="'+c.media.original_video+'"></video><p>右侧显示固定点云。观察视角与原片动作不逐帧对应。'+(c.raw_only?'未确定重力，交互图隐藏坐标轴。':'黄点为原点，紫色箭头为重力方向或候选方向。')+'轴长仅作方向标识。</p></figure><section><div id="liveCloud"></div><div id="activeCloud">'+movie(first)+'<p>'+viewEscape(first.reason||'')+'</p></div></section></div>';
   if(c.media.cloud_js)queueMicrotask(()=>enableCloud(document.getElementById('liveCloud'),c.media.cloud_js,k));
  }else if(anchor)body+='<div class="grid anchorCloud" style="max-width:900px;margin:auto">'+movie(anchor)+'</div>';
  if(anchor)body+='<details><summary>三维变换、来源与验证记录</summary><pre style="white-space:pre-wrap;overflow-wrap:anywhere">'+viewEscape(JSON.stringify(tiers.length?tiers:anchor,null,2))+'</pre></details>';
  if(!c.raw_only)body+='<div class="note">黄色 O 是所选平面的原点。蓝色 +Z 朝上，重力沿 −Z。桌面只用于确定方向，不能用作房间地板。图像标尺以重建单位表示，未经标定不能直接读成米。</div>';
  const more=methods.filter(m=>!m.density_test&&m!==anchor);
  if(more.length)body+='<h3 style="order:1">其他方法及历史对照</h3><div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(min(100%,405px),1fr))">'+more.map(m=>'<section>'+(showable(m)?movie(m):'<b>'+viewEscape(m.title)+'</b>')+'<p>'+viewEscape(m.status||'')+' · '+viewEscape(m.reason||'')+'</p><details><summary>方法和矩阵</summary><pre style="white-space:pre-wrap;overflow-wrap:anywhere">'+viewEscape(JSON.stringify(m,null,2))+'</pre></details></section>').join('')+'</div>';
  if(tiers.length)queueMicrotask(()=>{
   document.querySelectorAll('[data-tier]').forEach(btn=>btn.onclick=()=>{
    const m=tiers[Number(btn.dataset.tier)];
    const range=document.querySelector('#liveCloud input');
    if(range){range.value=m.confidence_percentile;range.dispatchEvent(new Event('input'))}
    document.querySelectorAll('[data-tier]').forEach(x=>x.classList.toggle('on',x===btn));
    document.getElementById('activeCloud').innerHTML=movie(m)+'<p>'+viewEscape(m.reason)+'</p>';
   });
  });
 }else if(!(mode==='replay'&&c.media.direct_physics_mp4)){
  body+='<div class="grid">'+panel(captions[mode],src,c.stage2_only&&mode!=='stage2'?'本轮此例仅验证 Stage 2，尚未执行资产生成及仿真。':'此项尚未完成；具体错误与下一步见下面的记录。')+'</div>';
 }
 if(mode==='stage2'&&c.world_alignment_status){
  body+='<div class="note">'+viewEscape(c.world_alignment_status)+'</div>';
  if(c.media.raw_cloud)body+='<details><summary>查看原始点云诊断</summary>'+panel('原始 VGGT 点云（方向未验证）',c.media.raw_cloud,'')+'</details>';
  if((c.withdrawn_stage2_diagnostics||[]).length)body+='<details><summary>已撤下的旧GeoCalib适配错误记录（仅保留审计，不参与方法选择）</summary><pre style="white-space:pre-wrap;overflow-wrap:anywhere">'+viewEscape(JSON.stringify(c.withdrawn_stage2_diagnostics,null,2))+'</pre></details>';
 }
 if(mode==='replay'){
  if(k==='omega_3chair')body+='<div class="note viewIntro">本轮 11 件布局与历史 9 件录像分开验收。</div>';
  if(c.contact_check){
   body+='<div style="order:0"><h3>彩色复测 · 瓶子和路由器持续接触</h3><p>瓶子沿 Z 轴上移约 0.0698 个场景单位。采用相同的 11 份凸包碰撞文件。无纹理与彩色复测中，瓶子与桌子、路由器与右柜均接触 120/120。瓶子有倾斜，窗帘支撑未确认。首次彩色导出误用视觉网格做碰撞，已排除该次结果。</p><p>修复前瓶底低于整个桌子包围盒顶，局部凸包采样并不支持穿透 6.9 厘米的说法。路由器初始位置有明显凸包重叠，稳定后的接触不能替代初始穿模检查。下方为本轮彩色实测。</p>'+(c.media.contact_mp4?'<video controls playsinline preload="metadata" width="100%" src="'+c.media.contact_mp4+'"></video>':'')+(c.media.contact_camera_mp4?'<h3>复测 · 原相机视角</h3><video controls playsinline preload="metadata" width="100%" src="'+c.media.contact_camera_mp4+'"></video>':'')+'</div>';
  }
  if(c.media.direct_physics_mp4){
   body+='<div style="order:0"><h3>调整前 · 11 件实体 · MobRT A03 → SAPIEN</h3><p>12 秒、1,440 步。路由器与床头柜接触 120/120，瓶子与桌面接触 0/120，窗帘支撑未确认。下面两段来自同一次检查，旧渲染器未读取顶点色。</p><video controls playsinline preload="metadata" width="100%" src="'+c.media.direct_physics_mp4+'"></video><h3>原相机视角</h3><video controls playsinline preload="metadata" width="100%" src="'+c.media.direct_camera_mp4+'"></video></div>';
  }
  if(c.media.direct_physics_mp4)body+='<details><summary>历史九件回放与导入记录 · 仅供追溯</summary>';
  if(c.simulation_note)body+='<div class="note viewIntro">'+viewEscape(c.simulation_note)+'</div>';
  body+='<div class="note">环绕回放和原相机回放分别显示。只有使用同一 GLB、校验初始位姿并记录坐标变换后，才能把画面差异归因到物理步进。</div>';
  if(c.media.ego_mp4){body+='<h3>原相机轨迹回放</h3><p>'+viewEscape(c.ego_note||'')+'</p><video controls playsinline preload="metadata" width="100%"'+(c.media.ego_poster?' poster="'+c.media.ego_poster+'"':'')+' src="'+c.media.ego_mp4+'"></video>';}
  else{body+='<div class="note">本例没有可核对的原机位回放，仅展示已有物理录像。</div>';}
  if(c.media.sim_initial){body+='<details open><summary>实际送入物理步进的初始布局｜源相机第 0 帧</summary>'+panel('导入器接触就位后的实体（物理步进前）',c.media.sim_initial,'')+'<p>此图采用实际初始 actor 位姿，调整量见坐标审计。它不是 MobRT A03 关系布局求解结果。</p></details>';}
  if(c.media.ego_plain_mp4){body+='<details><summary>同时间轴：关闭点云背景，仅查看实体</summary><video controls playsinline preload="none" width="100%" src="'+c.media.ego_plain_mp4+'"></video></details>';}
  if(c.media.orbit_mp4){body+='<h3>沉降后的慢速环绕 · 18 秒</h3><p>固定同一结算场景，只改变观察机位；原始物理步进录像另列。</p><video controls playsinline preload="metadata" width="100%" src="'+c.media.orbit_mp4+'"></video>';}
  if(c.media.ego_background_diagnostic_mp4){body+='<details><summary>背景候选诊断：仍有手与移动瓶子的污染，不作为静态场景或仿真动作验收</summary><video controls playsinline preload="none" width="100%" src="'+c.media.ego_background_diagnostic_mp4+'"></video></details>';}
 }
 if(mode==='replay'&&c.media.mp4){body+='<video controls loop muted playsinline preload="metadata" style="width:100%;background:#222"><source src="'+c.media.mp4+'" type="video/mp4"></video>';}
 if(mode==='replay'&&c.media.direct_physics_mp4)body+='</details>';
 if(mode==='stage5'&&c.media.historical_layout_compare){body+='<details open><summary>双椅历史 v04 方法对照｜同一批输入、仿真前布局</summary>'+panel('原片 / Stage 3 后的输入 / RAS Stage 5 / MobRT 布局',c.media.historical_layout_compare,'')+'</details>';}
 if(mode==='stage5'&&k==='omega_2chair'&&PIPELINE_AB){body+='<details><summary>展开原Stage5与MobRT关系调整对照（同一历史资产副本，非全管线成功结论）</summary><img style="width:100%" src="'+PIPELINE_AB+'"><p>RAS求解约222秒；MobRT SDF约41.8秒＋求解39.6秒。MobRT保留朝向，但包支撑仍失败；RAS分支存在姿态异常。不能按速度直接认定替换成功。</p></details>';}
 if(mode!=='stage2')body+='<div class="note">'+c.notes.map(viewEscape).join('<br>')+'</div><details><summary>查看同源路径与原始验收记录</summary><pre style="white-space:pre-wrap;overflow-wrap:anywhere">'+viewEscape(JSON.stringify({run:c.run_dir,mesh:c.mesh_path,media:c.resolved_media_sources,acceptance:c.acceptance_path,checks:c.original_acceptance||'待提交'},null,2))+'</pre></details>';
 document.getElementById('view').innerHTML=body;
};
'''.replace('__CASES__', json.dumps(manifest, ensure_ascii=False).replace('</','<\\/')).replace('__AB__', json.dumps(ab))
    html = html.replace(marker, js+'\n'+marker)
    import runpy
    runpy.run_path(str(VIEW/'viewer_pages.py'))['publish'](VIEW,html)
    (VIEW/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    if bundle is None:
        print("refreshed", VIEW/"index.html", len(manifest))
        return
    out = Path(bundle).resolve()
    out.relative_to((AGENT/"test/output").resolve())
    if out.suffix != ".zip":
        raise ValueError("Expected a ZIP file inside test/output")
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for name in ['index.html','scenes.html','experiments.html','manifest.json','cases.json','README.md']:
            z.write(VIEW/name, name)
        used = {path for c in manifest.values() for path in c['media'].values()}
        used.update(m[k] for c in manifest.values() for m in c.get('stage2_methods', []) for k in ['render_gif', 'render_png','render_mp4'] if m.get(k))
        if ab:
            used.add(ab)
        if current_panel.is_file():
            used.update(str(p.relative_to(VIEW)) for p in current_panel.parent.glob('*.mp4'))
            used.add('current/panel.html')
            if (VIEW/'stage2-15.mp4').is_file():
                used.add('stage2-15.mp4')
        for path in sorted(used):
            z.write(VIEW/path, path)
    print('canonical viewer:', VIEW/'index.html', 'cases:', len(manifest), 'zip bytes:', out.stat().st_size)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, help="Explicit ZIP path inside this agent's test/output")
    refresh(parser.parse_args().bundle)
