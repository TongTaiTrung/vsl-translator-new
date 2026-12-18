/** Slide engine: stage scaling, navigation, transitions and the GSAP timeline of every slide. */
(function(){
gsap.registerPlugin(DrawSVGPlugin,MotionPathPlugin,CustomEase);
const $=(s,r=document)=>r.querySelector(s),$$=(s,r=document)=>[...r.querySelectorAll(s)];
const stage=$('#stage'),slides=$$('.slide'),N=slides.length;
const REDUCED=matchMedia('(prefers-reduced-motion: reduce)').matches;
const fmt=(v,d)=>new Intl.NumberFormat('vi-VN',{minimumFractionDigits:d,maximumFractionDigits:d}).format(v);
const el=(tag,cls,html,style)=>{const e=document.createElement(tag);if(cls)e.className=cls;if(html!=null)e.innerHTML=html;if(style)e.style.cssText=style;return e};
const SVGNS='http://www.w3.org/2000/svg';
const sv=(tag,attrs)=>{const e=document.createElementNS(SVGNS,tag);for(const k in attrs)e.setAttribute(k,attrs[k]);return e};
CustomEase.create('silk','M0,0 C0.2,0.8 0.2,1 1,1');

function fit(){
  const s=Math.min(innerWidth/1920,innerHeight/1080);
  stage.style.transform=`translate(${(innerWidth-1920*s)/2}px,${(innerHeight-1080*s)/2}px) scale(${s})`;
}
addEventListener('resize',fit);fit();

function build(){
  const L=$('#chips-letters'),M=$('#chips-marks'),W=$('#chips-words');
  'a b c đ e g h i k l m n o r t u v y'.split(' ').forEach(c=>L.append(el('span','chip mint','<b style="font-size:24px">'+c+'</b>')));
  ['dấu sắc','dấu huyền','dấu hỏi','dấu nặng','dấu ă','dấu â/ô/ê','dấu ơ/ư'].forEach(c=>M.append(el('span','chip forest',c)));
  ['cảm ơn','xin chào','tôi','bạn','gặp','tên là','địa chỉ','tuổi'].forEach(c=>W.append(el('span','chip',c)));
  $$('.chips .chip').forEach(c=>c.dataset.a='pop');

  const loopSteps=[['Chọn nội dung','chữ cái, thanh dấu hoặc từ'],['Quan sát hình mẫu','ký hiệu chuẩn theo TT 17'],['Thực hiện ký hiệu','trước webcam'],['Hệ thống nhận diện','ensemble + cơ chế từ chối'],['Kết quả tham khảo','liên hệ với chữ viết tiếng Việt']];
  const ln=$('#loopNodes');
  loopSteps.forEach(([t,s],i)=>{
    const a=(-90+72*i)*Math.PI/180,x=1300+330*Math.cos(a),y=590+330*Math.sin(a);
    const c=el('div','card'+(i===2?' mint':i===4?' forest':''),`<div style="display:flex;gap:16px;align-items:center;padding:18px 20px;height:100%"><span class="num" style="font-size:44px">0${i+1}</span><div><div style="font-size:21px;font-weight:600">${t}</div><div class="body-sm" style="font-size:17px;line-height:1.35">${s}</div></div></div>`,`left:${x-180}px;top:${y-63}px;width:360px;height:126px`);
    c.dataset.a='pop';c.dataset.at=(1+i*.3).toFixed(2);ln.append(c);
  });

  const cab=$('#cables');
  for(let x=300;x<=1500;x+=60){const t=(x-220)/1352,y=(1-t)**2*270+2*(1-t)*t*-70+t*t*270;const l=sv('path',{d:`M${x} ${y.toFixed(1)}V270`});l.setAttribute('class','cable');cab.append(l)}
  const tr=$('#travelers');
  ['a','b','c','đ','´','`','o','xin chào'].forEach((w,i)=>{
    const g=sv('g',{class:'trav',opacity:0});const wd=w.length>2?150:62;
    g.append(sv('rect',{x:-wd/2,y:-24,width:wd,height:48,rx:2,fill:i%3===0?'#d7ff00':i%3===1?'#42474f':'#191b20'}));
    const t=sv('text',{x:0,y:10,'text-anchor':'middle',fill:i%3===0?'#111':'#fff'});t.textContent=w;g.append(t);tr.append(g);
  });

  const pn=$('#pipeNodes');
  for(let i=0;i<6;i++){const c=sv('circle',{cx:155+296*i,cy:110,r:16,fill:i===5?'#d7ff00':'#111',stroke:'#d7ff00','stroke-width':4,class:'pnode'});pn.append(c)}

  const FG=[['Vị trí bàn tay',18,'#475319'],['Vector giữa hai tay',3,'#55662a'],['Tiếp xúc với cơ thể',22,'#647433'],['Tiếp xúc giữa hai tay',4,'#737e41'],['Vector tới mũi',12,'#6f7758'],['Tỉ lệ bàn tay',2,'#525943'],['Hình dạng bàn tay',76,'#d7ff00'],['Tọa độ cục bộ',120,'#b2ce18'],['Độ gập ngón',90,'#ecff84'],['Độ khép ngón cái – trỏ',16,'#d1e08d'],['Chiều hướng',18,'#575d69'],['Sự hiện diện',2,'#d5d8df']];
  const fb=$('#featBar'),fl=$('#featList');
  FG.forEach(([n,d,c],i)=>{
    const seg=el('div','feat-seg',d>=12?`<span>${d}</span>`:'',`flex:${d} 0 0;background:${c};color:${i<6||i===10?'#fff':'#111'}`);
    fb.append(seg);
    const r=el('div','feat-row',`<span class="sw" style="background:${c};"></span><span>${n}</span><span class="d">${d}</span>`);r.dataset.a='rise';fl.append(r);
  });

  const AR=$('#archRow');
  const blocks=[
    {w:260,cls:'',k:'Đầu vào',v:'30 × 434',s:'chuỗi đã chuẩn hóa'},
    {w:330,cls:'mint',k:'GroupStem',v:'12 nhóm → 128',s:'mỗi nhóm đặc trưng chiếu riêng, giúp các nhóm chênh lệch số chiều đóng góp cân bằng'},
    {w:420,cls:'ink',k:'Multi-scale TCN × 2',v:'nhân 1 → 9 khung',s:'bắt cả cử động nhanh lẫn tư thế giữ lâu',kern:true},
    {w:300,cls:'forest',k:'GRU hai chiều',v:'96 × 2',s:'đọc chuỗi theo cả hai chiều thời gian, rồi tổng hợp',gru:true},
    {w:290,cls:'',k:'Phân loại',v:'33 lớp',s:'lớp tuyến tính, cross-entropy có trọng số lớp'}];
  let x=0;
  blocks.forEach((b,i)=>{
    const d=el('div','blk '+b.cls,`<div class="k">${b.k}</div><div class="v">${b.v}</div><div class="s">${b.s}</div>`,`left:${x}px;top:0;width:${b.w}px;height:310px`);
    if(b.kern){const k=el('div','',null,'position:absolute;left:24px;right:24px;bottom:22px;display:flex;flex-direction:column;gap:2px');[1,3,5,7,9].forEach(n=>k.append(el('div','kbar',`<span style="font-size:15px;color:#bbb;width:34px;display:inline-block">k=${n}</span><i style="display:inline-block;height:10px;background:var(--mint);width:${n*30}px;vertical-align:middle;transform-origin:0 50%"></i>`)));d.append(k)}
    if(b.gru){d.append(el('div','gru',`<svg width="250" height="60" viewBox="0 0 250 60"><path d="M10 18H230" stroke="#d7ff00" stroke-width="4" marker-end="url(#ah)"/><path d="M240 44H20" stroke="#fff" stroke-width="4" marker-end="url(#ah2)"/><defs><marker id="ah" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L10 5L0 10z" fill="#d7ff00"/></marker><marker id="ah2" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L10 5L0 10z" fill="#fff"/></marker></defs></svg>`,'position:absolute;left:24px;bottom:24px'))}
    d.dataset.a='card';d.dataset.at=(.5+i*.18).toFixed(2);AR.append(d);
    if(i<4){const a=el('div','arrow',`<svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="#d7ff00" stroke-width="2.4"><path d="M5 12h14M13 6l6 6-6 6"/></svg>`,`position:absolute;left:${x+b.w+4}px;top:135px`);a.dataset.a='pop';a.dataset.at=(.65+i*.18).toFixed(2);AR.append(a)}
    x+=b.w+48;
  });
  const EN=$('#ens');
  for(let i=0;i<6;i++){
    const c=el('div','blk '+(i===5?'forest':''),`<div class="k">${i<5?'Phần '+(i+1):'Toàn bộ'}</div><div class="v" style="font-size:19px">${i<5?'mô hình CV':'dữ liệu'}</div>`,`left:${(i%3)*165}px;top:${Math.floor(i/3)*116}px;width:150px;height:96px;padding:16px 18px`);
    c.dataset.a='pop';c.dataset.at=(1.4+i*.08).toFixed(2);EN.append(c);
  }
  const es=sv('svg',{width:180,height:212,viewBox:'0 0 180 212',style:'position:absolute;left:480px;top:0;overflow:visible'});
  [48,164].forEach(y=>{const p=sv('path',{d:`M0 ${y} C90 ${y} 90 106 175 106`,stroke:'#afb6be','stroke-width':3,fill:'none',class:'ens-line'});es.append(p)});
  es.append(sv('circle',{r:6,fill:'#d7ff00',class:'ens-dot'}));es.append(sv('circle',{r:6,fill:'#d7ff00',class:'ens-dot'}));
  EN.append(es);
  [['Trung bình xác suất','6 mô hình',''],['Hiệu chỉnh nhiệt độ','trên dự đoán OOF','ink'],['Ngưỡng từ chối','→ chữ + phát âm','mint']].forEach(([k,v,c],i)=>{
    const d=el('div','blk '+c,`<div class="k">${String(i+1).padStart(2,'0')}</div><div class="v">${k}</div><div class="s">${v}</div>`,`left:${670+i*380}px;top:0;width:${i===2?362:350}px;height:212px`);
    d.dataset.a='card';d.dataset.at=(2+i*.2).toFixed(2);EN.append(d);
  });

  const F=$('#folds');const pal=['#d7ff00','#e0e4ec','#abb1bf','#e9f98b','#b2ca29','#f5f5f6'];
  for(let f=0;f<5;f++){
    const col=el('div','fold-col',`<div style="padding:22px 22px 0;display:flex;justify-content:space-between;align-items:center"><b style="font-size:22px">Phần ${f+1}</b></div><span class="fold-tag chip sm" style="background:var(--mint);color:var(--ink);opacity:0;position:absolute;left:22px;bottom:22px">kiểm định</span>`,`position:absolute;left:${f*220}px;top:0;width:196px;height:890px;background:var(--card)`);
    col.dataset.a='card';F.append(col);
    for(let g=0;g<6;g++){
      const n=2+((f*7+g*3)%3);const c=pal[(f+g)%pal.length];
      const grp=el('div','grp',null,`position:absolute;left:${f*220+24}px;top:${100+g*128}px;display:flex;gap:8px;align-items:center`);
      grp.append(el('span','orig',null,`width:34px;height:34px;border-radius:50%;background:${c};display:inline-block`));
      for(let k=0;k<n;k++)grp.append(el('span','aug',null,`width:20px;height:20px;border-radius:50%;background:${c};opacity:.45;display:inline-block`));
      grp.dataset.fold=f;F.append(grp);
    }
  }

  const rr=$('#rjRows');
  for(let i=0;i<3;i++)rr.append(el('div','prob-row',`<span class="pl" style="color:#fff"></span><div class="pt"><div class="pf ${i?'':'top'}"></div></div><span class="pv" style="color:#fff">0%</span>`));

  const steps=[['Quay vài mẫu','của ký hiệu chưa có trong bộ nhãn'],['Biểu diễn bằng vector nhúng','từ các mô hình, kết hợp thống kê đặc trưng của chuỗi'],['So độ tương đồng cosin','với nguyên mẫu của từng lớp'],['Chỉ chọn ký hiệu mới khi','vượt ngưỡng hiệu chỉnh và cao hơn mọi lớp sẵn có']];
  const ns=$('#nsSteps');
  steps.forEach(([t,s],i)=>{const r=el('div','',`<span style="flex:0 0 52px;height:52px;border-radius:50%;background:${i===3?'var(--mint);color:var(--ink)':'var(--card)'};display:grid;place-items:center;font-weight:600;font-size:20px">${i+1}</span><div><div style="font-size:24px;font-weight:600">${t}</div><div class="body-sm">${s}</div></div>`,'display:flex;gap:22px;align-items:center;height:92px;border-bottom:1.5px solid var(--line)');r.dataset.a='rise';ns.append(r)});

  const fbars=$('#foldBars');
  [100,100,100,97.8,100].forEach((v,i)=>{
    const r=el('div','bar-row',`<span style="font-size:22px">Phần ${i+1}</span><div class="bar-track"><div class="bar-fill ${v<100?'mint':''}" style="width:${(v-90)*10}%"></div></div><b style="font-size:28px;font-weight:400;text-align:right" data-count="${v}" data-dec="${v<100?1:0}">0</b>`);
    r.querySelector('.bar-fill').dataset.a='grow-x';fbars.append(r);
  });
  fbars.append(el('div','note','thang đo 90 – 100% · epoch tốt nhất của các phần: 10 – 17','margin-top:10px;padding-left:240px'));

  const sp=$('#spell');
  [['x','i','n'],['c','h','a','o','huyền']].forEach((w,wi)=>{
    const row=el('div','',null,'display:flex;gap:10px;width:100%');
    w.forEach(ch=>{const c=el('div','letter-card '+(ch.length>1?'forest':wi?'white':'mint'),ch.length>1?`<span style="font-size:18px">dấu</span><small>${ch}</small>`:ch.toUpperCase()+`<small>${ch}</small>`,'width:84px;height:86px;font-size:34px');c.dataset.a='pop';row.append(c)});
    sp.append(row);
  });

  const TL=$('#timeline');
  const line=el('div','',null,'position:absolute;left:64px;right:64px;top:40px;height:3px;background:#858991;transform-origin:0 50%');line.dataset.a='grow-x';line.dataset.at='.5';TL.append(line);
  const ev=[['29/10','Hội đồng khoa học','Báo cáo Hội đồng khoa học nhà trường',''],['30/10','Phê duyệt','Kế hoạch thực nghiệm được phê duyệt',''],['04/11','Thông báo phối hợp','Số 161/TB-TTHTPTGDHN',''],['06/11','Trao đổi','Ban Giám đốc, giáo viên: thống nhất chủ trương và yêu cầu bảo mật',''],['09/11','Làm việc trực tiếp','Rà soát ký hiệu, thử nguyên mẫu; cần chỉnh động tác, góc quay, ánh sáng','mint'],['10/11','Thực nghiệm có giám sát','Ban Giám đốc, giáo viên, 03 học sinh; chiều ngược hỗ trợ tốt việc đánh vần','ink']];
  ev.forEach(([d,t,s,c],i)=>{
    const nx=64+i*305+135;
    const n=el('div','tl-node',null,`left:${nx}px;top:41px`);n.dataset.a='pop';n.dataset.at=(.7+i*.22).toFixed(2);TL.append(n);
    const k=el('div','tl-card '+c,`<div class="d">${d}/2026</div><div class="t">${t}</div><div class="s">${s}</div>`,`left:${64+i*305}px;top:80px`);k.dataset.a='rise';k.dataset.at=(.8+i*.22).toFixed(2);TL.append(k);
  });

  const CR=[['Tính sư phạm','Chữ cái, thanh dấu, từ cơ bản theo TT 17; giáo viên góp ý 09/11','Đạt'],['Minh bạch dữ liệu','451 video tự quay, lưu kèm đặc trưng và khung xương','Đạt'],['Chiều ngược','Tách câu thành chữ cái, thanh dấu; dễ hiểu với giáo viên, học sinh','Đạt'],['Chiều thuận','99,6% kiểm định chéo; ~70% hiện trường với nguyên mẫu trước','Đạt một phần'],['Chống rò rỉ','Chia theo mẫu gốc, chỉ đánh giá trên mẫu gốc','Đạt'],['Thời gian thực','Chạy trên CPU, không cần GPU','Đạt bước đầu'],['Dễ sử dụng','Biên bản 10/11: thao tác thuận lợi','Đạt'],['An toàn dữ liệu','Ảnh đã che mặt; biên bản nêu yêu cầu bảo mật','Đạt'],['Chi phí thấp','Mã nguồn mở; webcam và laptop sẵn có','Đạt'],['Khả năng hoàn thiện','Đã tiếp nhận góp ý; thêm ký hiệu mới','Đạt']];
  const cg=$('#critGrid');
  CR.forEach(([t,r,s],i)=>{
    const cls=s==='Đạt'?'':s==='Đạt một phần'?'part':'early';
    const c=el('div','crit',`<div class="no">${String(i+1).padStart(2,'0')}</div><span class="st ${cls}"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#111" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><path class="ck" d="${cls==='part'?'M6 12h12':'M5 12.5l4.5 4.5L19 7.5'}"/></svg>${s}</span><div class="t">${t}</div><div class="r">${r}</div>`,`left:${(i%5)*363.5}px;top:${Math.floor(i/5)*250}px;height:220px${i===3?';box-shadow:inset 0 0 0 2px var(--warn)':''}`);
    c.dataset.a='card';cg.append(c);
  });

  const ER=[['Tự nguyện','Có giáo viên Trung tâm giám sát; người tham gia có quyền dừng bất cứ lúc nào.'],['Che mặt · ẩn danh','Che mặt toàn bộ học sinh, dùng mã ẩn danh; không đăng tải lên mạng xã hội hay truyền thông.'],['Xử lý cục bộ','Không đưa dữ liệu nhận dạng lên dịch vụ đám mây hoặc AI bên ngoài.'],['Tách dữ liệu','Chỉ huấn luyện trên video nhóm tự quay; không dùng hình ảnh học sinh Trung tâm.'],['Tiêu hủy','Dữ liệu gốc được tiêu hủy chậm nhất ngày 31/03/2027.']];
  const erw=$('#ethicsRows');
  ER.forEach(([t,s],i)=>{
    const r=el('div','',`<div class="h-xs" style="flex:0 0 330px">${t}</div><div class="body-sm" style="flex:1">${s}</div>`,'display:flex;gap:30px;align-items:center;height:122px;position:relative');
    const ln=el('div','',null,'position:absolute;left:0;right:0;bottom:0;height:1.5px;background:var(--line);transform-origin:0 50%');ln.dataset.a='grow-x';r.append(ln);
    r.dataset.a='rise';erw.append(r);
  });

  const FU=[['Dữ liệu nhiều người ký, nhiều bối cảnh','Giữ riêng người ký và buổi quay khi đánh giá, để đo đúng độ chính xác thực tế.','forest'],['Thực nghiệm lại tại Trung tâm','Với mô hình hiện tại, kèm kiểm tra trước – sau về ghép vần và đọc viết.',''],['Mở rộng bộ ký hiệu','Từ vựng chuẩn cho can thiệp sớm, tiểu học chuyên biệt; người thuận tay trái, biến thể Tây Nam Bộ.',''],['Thành tố thứ năm','Mô hình hóa nét mặt, khẩu hình để phân biệt ký hiệu cùng hình dạng tay.',''],['Ngoại tuyến trên di động','Chạy trên điện thoại, máy tính bảng: mô hình đã xuất được sang ONNX.','ink'],['Đích đến','Người học đọc, viết được tiếng Việt và dùng văn bản để giao tiếp.','mint']];
  const fg=$('#futureGrid');
  FU.forEach(([t,s,c],i)=>{
    const d=el('div','card '+c,`<div class="pad" style="height:100%;display:flex;flex-direction:column"><div class="num" style="font-size:56px;${c==='forest'||c==='ink'?'color:var(--mint)':''}">${i<5?'0'+(i+1):'→'}</div><div class="h-xs" style="margin-top:auto">${t}</div><div class="body-sm" style="margin-top:10px">${s}</div></div>`,`left:${(i%3)*378}px;top:${Math.floor(i/3)*374}px;width:360px;height:356px`);
    d.dataset.a='card';fg.append(d);
  });
}

const ANIM={
  card:(e)=>gsap.fromTo(e,{y:70,opacity:0,scale:.96},{y:0,opacity:1,scale:1,duration:1,ease:'expo.out'}),
  tile:(e)=>gsap.fromTo(e,{clipPath:'inset(100% 0% 0% 0%)'},{clipPath:'inset(0% 0% 0% 0%)',duration:1.2,ease:'expo.inOut'}),
  shot:(e)=>gsap.fromTo(e,{y:160,rotate:5,opacity:0},{y:0,rotate:0,opacity:1,duration:1.3,ease:'expo.out'}),
  rise:(e)=>gsap.fromTo(e,{y:40,opacity:0},{y:0,opacity:1,duration:.8,ease:'power3.out'}),
  pop:(e)=>gsap.fromTo(e,{scale:0,opacity:0},{scale:1,opacity:1,duration:.7,ease:'back.out(2)'}),
  draw:(e)=>gsap.fromTo(e,{drawSVG:'0%'},{drawSVG:'100%',duration:+(e.dataset.dur||1.3),ease:'power2.inOut'}),
  'grow-x':(e)=>gsap.fromTo(e,{scaleX:0},{scaleX:1,transformOrigin:'0% 50%',duration:1.2,ease:'expo.out'}),
  'grow-y':(e)=>gsap.fromTo(e,{scaleY:0},{scaleY:1,transformOrigin:'50% 100%',duration:.9,ease:'expo.out'}),
  title:e=>gsap.from(e,{x:-46,opacity:0,duration:.85,ease:'expo.out'})
};

const CUSTOM={
  gap(s,tl){
    tl.from($$('.cable',s),{drawSVG:'0%',stagger:.03,duration:.4},1.2);
    $$('.trav',s).forEach((g,i)=>{
      gsap.to(g,{motionPath:{path:'#arch'},duration:5,ease:'none',repeat:-1,delay:1.6+i*.62,onStart:()=>gsap.set(g,{opacity:1})});
    });
  },
  tt17(s){
    gsap.fromTo($$('.pulse',s),{attr:{r:24},opacity:1},{attr:{r:90},opacity:0,duration:2,stagger:1,repeat:-1,ease:'power1.out'});
    gsap.to($('.compass',s),{rotate:200,svgOrigin:'100 100',duration:2.4,repeat:-1,yoyo:true,ease:'sine.inOut'});
  },
  loop(s){
    gsap.to('#loopDot',{motionPath:{path:'#loopPath',align:'#loopPath',alignOrigin:[.5,.5]},duration:7,repeat:-1,ease:'none',delay:1.8});
  },
  pipeline(s,tl){
    tl.from($$('.pnode',s),{scale:0,transformOrigin:'50% 50%',stagger:.25,duration:.5,ease:'back.out(3)'},.7);
    gsap.to($$('.pnode',s),{attr:{r:22},duration:.35,stagger:{each:.66,repeat:-1,repeatDelay:3.6},yoyo:true,repeat:1,delay:2.4});
  },
  features(s,tl){
    tl.from($$('.feat-seg',s),{scaleX:0,transformOrigin:'0% 50%',stagger:.07,duration:.8,ease:'expo.out'},.5);
    tl.from($$('.feat-seg span',s),{opacity:0,y:10,stagger:.05,duration:.4},1.3);
  },
  arch(s,tl){
    const bars=$$('.kbar i',s);
    tl.from(bars,{scaleX:0,stagger:.08,duration:.6},1);
    gsap.to(bars,{scaleX:.25,duration:.8,stagger:{each:.12,yoyo:true,repeat:-1},ease:'sine.inOut',delay:2});
    tl.from($$('.ens-line',s),{drawSVG:'0%',duration:.8},1.8);
    $$('.ens-dot',s).forEach((d,i)=>gsap.fromTo(d,{opacity:1},{motionPath:{path:$$('.ens-line',s)[i],align:$$('.ens-line',s)[i],alignOrigin:[.5,.5]},duration:1.6,repeat:-1,ease:'power1.in',delay:2.6+i*.5}));
    gsap.fromTo($('.gru svg',s),{x:-6},{x:6,duration:1,repeat:-1,yoyo:true,ease:'sine.inOut'});
  },
  augment(){},
  leak(s,tl){
    const grps=$$('.grp',s);
    grps.forEach(g=>gsap.set(g,{x:gsap.utils.random(-500,500)-(+g.dataset.fold-2)*100,y:gsap.utils.random(-300,300),scale:.4,opacity:0}));
    tl.to(grps,{x:0,y:0,scale:1,opacity:1,duration:1.2,ease:'expo.out',stagger:{each:.025,from:'random'}},.8);
    const cols=$$('.fold-col',s);
    const cyc=gsap.timeline({repeat:-1,delay:3});
    cols.forEach((c,f)=>{
      const gs=grps.filter(g=>+g.dataset.fold===f);
      cyc.to(c,{backgroundColor:'#414a19',duration:.4},f*2.2)
         .to($('.fold-tag',c),{opacity:1,duration:.3},f*2.2)
         .to(gs.flatMap(g=>$$('.aug',g)),{opacity:.08,scale:.6,duration:.4},f*2.2)
         .to(c,{backgroundColor:'#181b20',duration:.4},f*2.2+1.9)
         .to($('.fold-tag',c),{opacity:0,duration:.3},f*2.2+1.9)
         .to(gs.flatMap(g=>$$('.aug',g)),{opacity:.45,scale:1,duration:.4},f*2.2+1.9);
    });
  },
  reject(s){
    const cases=[
      {rows:[['a',.91],['c',.05],['o',.02]],v:'Chấp nhận: a',c:'#d7ff00',r:'p = 0,91 ≥ 0,65 và cách hạng 2 là 0,86 ≥ 0,08'},
      {rows:[['cảm ơn',.52],['xin chào',.44],['tôi',.02]],v:'Chưa chắc chắn',c:'#FFE6A8',r:'p = 0,52 < 0,65 và chỉ cách hạng 2 là 0,08: hệ thống không đoán'},
      {rows:[['o',.6],['c',.31],['a',.05]],v:'Chưa chắc chắn',c:'#FFE6A8',r:'p = 0,60 < 0,65: yêu cầu người học ký lại'}];
    const rows=$$('.prob-row',s),V=$('#rjVerdict'),R=$('#rjReason'),C=$('#rjCase .chip');
    const tl=gsap.timeline({repeat:-1,delay:1.4});
    cases.forEach((cs,k)=>{
      tl.call(()=>{C.textContent=`Ví dụ ${k+1}/3`;cs.rows.forEach(([n],i)=>$('.pl',rows[i]).textContent=n);V.textContent='…';V.style.color='#fff';R.textContent=''});
      cs.rows.forEach(([n,p],i)=>{
        const o={v:0};
        tl.to($('.pf',rows[i]),{scaleX:p,duration:1.1,ease:'power3.out'},'<'+(i?.08:0));
        tl.to(o,{v:p*100,duration:1.1,ease:'power3.out',onUpdate:()=>$('.pv',rows[i]).textContent=fmt(o.v,0)+'%'},'<');
      });
      tl.call(()=>{V.textContent=cs.v;V.style.color=cs.c;R.textContent=cs.r},null,'+=.2');
      tl.fromTo(V,{yPercent:40,opacity:0},{yPercent:0,opacity:1,duration:.6,ease:'expo.out'},'<');
      tl.to($$('.pf',s),{scaleX:0,duration:.5,ease:'power2.in'},'+=2.4');
    });
  },
  ui(s,tl){
    const T=$('#typed'),txt='xin chào';const o={n:0};
    tl.to(o,{n:txt.length,duration:1,ease:'none',onUpdate:()=>T.innerHTML=txt.slice(0,Math.round(o.n))+'<span style="color:var(--mint)">|</span>'},1);
    gsap.to($$('.shot',s)[1],{y:-12,duration:2.4,repeat:-1,yoyo:true,ease:'sine.inOut',delay:2.5});
  },
  field(s,tl){
    $$('.ring',s).forEach(r=>{const L=2*Math.PI*60;gsap.set(r,{attr:{'stroke-dasharray':L,'stroke-dashoffset':L}});tl.to(r,{attr:{'stroke-dashoffset':L*(1-+r.dataset.v)},duration:1.6,ease:'expo.out'},1.6)});
  },
  criteria(s,tl){tl.from($$('.crit .ck',s),{drawSVG:'0%',stagger:.08,duration:.4},1.4)},
  thanks(){}
};
CUSTOM.newsign=CUSTOM.augment;

let cur=-1,ctx=null,busy=false;
const nav=$('#nav'),pill=$('.pill-bg',nav);
function setNav(sec){
  const sp=$$('span',nav);sp.forEach(x=>x.classList.toggle('on',x.dataset.sec===sec));
  const on=sp.find(x=>x.dataset.sec===sec);
  if(on)gsap.to(pill,{left:on.offsetLeft,width:on.offsetWidth,duration:.6,ease:'expo.out'});
}
function enter(i){
  const s=slides[i];slides.forEach(x=>x.classList.toggle('active',x===s));
  Art.setActive(s);setNav(s.dataset.sec);
  $('#counter').textContent=String(i+1).padStart(2,'0')+' / '+N;
  history.replaceState(null,'','#'+(i+1));
  ctx&&ctx.revert();
  ctx=gsap.context(()=>{
    const tl=gsap.timeline();let t=.15;
    $$('[data-a]',s).forEach(e=>{
      const at=e.dataset.at!=null?+e.dataset.at:t;t=at+.07;
      const f=ANIM[e.dataset.a];if(f)tl.add(f(e),at);
    });
    $$('[data-count]',s).forEach((e,k)=>{
      const v=+e.dataset.count,d=+(e.dataset.dec||0),o={v:0};
      tl.to(o,{v,duration:1.8,ease:'expo.out',onUpdate:()=>e.textContent=fmt(o.v,d)},.5+k*.08);
    });
    CUSTOM[s.dataset.id]&&CUSTOM[s.dataset.id](s,tl);
    if(REDUCED)tl.progress(1);
  },s);
}
function go(i){
  i=Math.max(0,Math.min(N-1,i));if(i===cur||busy)return;
  const dir=i>cur?1:-1,first=cur<0;cur=i;
  if(first||REDUCED){enter(i);return}
  busy=true;
  const w=$$('#wipe div');
  gsap.timeline({onComplete:()=>busy=false})
    .set(w,{xPercent:-101*dir,visibility:'visible'})
    .to(w,{xPercent:0,duration:.45,ease:'expo.in',stagger:.06})
    .call(()=>enter(i))
    .to(w,{xPercent:101*dir,duration:.55,ease:'expo.out',stagger:-.06})
    .set(w,{visibility:'hidden'});
}
addEventListener('keydown',e=>{
  if(['ArrowRight','PageDown',' ','Enter'].includes(e.key)){e.preventDefault();go(cur+1)}
  else if(['ArrowLeft','PageUp','Backspace'].includes(e.key)){e.preventDefault();go(cur-1)}
  else if(e.key==='Home')go(0);else if(e.key==='End')go(N-1);
  else if(e.key==='f'||e.key==='F'){document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen()}
});
addEventListener('click',e=>{if(e.clientX<innerWidth*.25)go(cur-1);else go(cur+1)});
let tx=0;addEventListener('touchstart',e=>tx=e.touches[0].clientX);addEventListener('touchend',e=>{const d=e.changedTouches[0].clientX-tx;if(Math.abs(d)>50)go(cur+(d<0?1:-1))});

gsap.to('.spin-slow',{rotate:360,duration:24,repeat:-1,ease:'none',svgOrigin:'95 95'});
gsap.to('#hint',{opacity:0,delay:4,duration:1});

build();Art.init();
(document.fonts?document.fonts.ready:Promise.resolve()).then(()=>{const h=parseInt(location.hash.slice(1));go(isNaN(h)?0:h-1)});
})();
