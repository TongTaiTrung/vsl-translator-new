/** Generative canvas visuals (hand skeletons, ribbons, point clouds) that run only on the visible slide. */
(function(){
const BONES=[[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
const TIPS=[4,8,12,16,20];
const MINT='#d7ff00';
const H=window.HANDS||{};
const arts=[];let active=null;

function centerPose(p){
  let x0=1e9,x1=-1e9,y0=1e9,y1=-1e9;
  p.forEach(([x,y])=>{x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y)});
  const cx=(x0+x1)/2,cy=(y0+y1)/2,s=Math.max(x1-x0,y1-y0)||1;
  return p.map(([x,y])=>[(x-cx)/s,(y-cy)/s]);
}
const POSES={};Object.keys(H).forEach(k=>{if(!k.startsWith('seq_'))POSES[k]=centerPose(H[k])});
function seqFrames(name){
  const fr=H['seq_'+name]||[];let x0=1e9,x1=-1e9,y0=1e9,y1=-1e9;
  fr.forEach(f=>f&&f.forEach(([x,y])=>{x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y)}));
  const cx=(x0+x1)/2,cy=(y0+y1)/2,s=Math.max(x1-x0,y1-y0)||1;
  return fr.map(f=>f&&f.map(([x,y])=>[(x-cx)/s,(y-cy)/s]));
}

function drawHand(ctx,pts,o){
  const {cx,cy,size,line='#fff',dot=MINT,lw=3,r=7,alpha=1,glow=0}=o;
  ctx.save();ctx.globalAlpha=alpha;ctx.lineCap='round';ctx.lineJoin='round';
  ctx.strokeStyle=line;ctx.lineWidth=lw;
  if(glow){ctx.shadowColor=dot;ctx.shadowBlur=glow}
  ctx.beginPath();
  BONES.forEach(([a,b])=>{ctx.moveTo(cx+pts[a][0]*size,cy+pts[a][1]*size);ctx.lineTo(cx+pts[b][0]*size,cy+pts[b][1]*size)});
  ctx.stroke();ctx.shadowBlur=0;
  pts.forEach((p,i)=>{
    ctx.beginPath();ctx.fillStyle=TIPS.includes(i)?dot:line;
    ctx.arc(cx+p[0]*size,cy+p[1]*size,TIPS.includes(i)?r*1.25:r*.8,0,Math.PI*2);ctx.fill();
  });
  ctx.restore();
}
function rot(p,a,sx=1){const c=Math.cos(a),s=Math.sin(a);return p.map(([x,y])=>[(x*c-y*s)*sx,x*s+y*c])}

const TYPES={
  hand(a){
    const poses=(a.opt.poses||'a,b,c,o,v,y,l,i').split(',').filter(k=>POSES[k]);
    a.cur=POSES[poses[0]].map(p=>p.slice());a.idx=0;a.last=0;
    const dark=a.opt.theme!=='light';
    const label=a.opt.label?document.querySelector(a.opt.label):null;
    return(ctx,w,h,t)=>{
      ctx.clearRect(0,0,w,h);
      const per=+(a.opt.period||2.4);
      const k=Math.floor(t/per)%poses.length;
      if(k!==a.idx){a.idx=k;if(label){label.textContent=poses[k];window.gsap&&gsap.fromTo(label,{opacity:0},{opacity:1,duration:.5,ease:'power3.out'})}}
      const tgt=POSES[poses[k]];
      a.cur.forEach((p,i)=>{p[0]+=(tgt[i][0]-p[0])*.09;p[1]+=(tgt[i][1]-p[1])*.09});
      const size=Math.min(w,h)*(+(a.opt.scale||.72));
      const pts=rot(a.cur,Math.sin(t*.9)*.06);
      if(a.opt.grid!=='0'){
        ctx.save();ctx.strokeStyle=dark?'rgba(255,255,255,.06)':'rgba(0,0,0,.06)';ctx.lineWidth=2;
        for(let x=0;x<w;x+=w/12){ctx.beginPath();ctx.moveTo(x,0);ctx.lineTo(x,h);ctx.stroke()}
        for(let y=0;y<h;y+=w/12){ctx.beginPath();ctx.moveTo(0,y);ctx.lineTo(w,y);ctx.stroke()}
        ctx.restore();
      }
      drawHand(ctx,pts,{cx:w/2,cy:h/2,size,line:dark?'rgba(255,255,255,.92)':'#1b1e1c',dot:MINT,lw:w/170,r:w/110,glow:dark?24:0});
    };
  },
  seq(a){
    const fr=seqFrames(a.opt.name||'xin chào');const dark=a.opt.theme!=='light';
    const trail=[];
    return(ctx,w,h,t)=>{
      ctx.clearRect(0,0,w,h);
      const fps=+(a.opt.fps||12);const n=fr.length;const f=t*fps%(n+8);
      const i=Math.min(n-1,Math.floor(f));let p=fr[i];
      if(!p){for(let j=i;j>=0;j--)if(fr[j]){p=fr[j];break}}
      if(!p)return;
      const nx=Math.min(n-1,i+1);const q=fr[nx]||p;const u=f-Math.floor(f);
      const pts=p.map((v,k)=>[v[0]+(q[k][0]-v[0])*u,v[1]+(q[k][1]-v[1])*u]);
      const size=Math.min(w,h)*(+(a.opt.scale||.8));
      trail.push(pts[8].slice());if(trail.length>40)trail.shift();
      ctx.save();ctx.lineCap='round';
      for(let k=1;k<trail.length;k++){
        ctx.strokeStyle=`rgba(215,255,0,${k/trail.length*.8})`;ctx.lineWidth=w/150*(k/trail.length);
        ctx.beginPath();ctx.moveTo(w/2+trail[k-1][0]*size,h/2+trail[k-1][1]*size);ctx.lineTo(w/2+trail[k][0]*size,h/2+trail[k][1]*size);ctx.stroke();
      }
      ctx.restore();
      drawHand(ctx,pts,{cx:w/2,cy:h/2,size,line:dark?'#fff':'#1b1e1c',dot:MINT,lw:w/180,r:w/120,glow:dark?20:0});
    };
  },
  ribbon(a){
    const dark=a.opt.theme==='dark';
    return(ctx,w,h,t)=>{
      ctx.clearRect(0,0,w,h);
      const N=+(a.opt.n||46);
      for(let i=0;i<N;i++){
        const u=i/N;
        const g=dark?Math.floor(60+150*Math.pow(Math.sin(u*Math.PI),2)):Math.floor(120+120*Math.pow(Math.sin(u*Math.PI+t*.4),2));
        ctx.strokeStyle=`rgb(${g},${g},${g})`;ctx.lineWidth=w/90;ctx.lineCap='round';
        ctx.beginPath();
        for(let s=0;s<=60;s++){
          const v=s/60;
          const x=w*(.05+.9*v)+Math.sin(v*6+t+u*3)*w*.04;
          const y=h*(.15+.7*u)+Math.sin(v*4+t*1.3+u*6)*h*.12*Math.sin(Math.PI*v);
          s?ctx.lineTo(x,y):ctx.moveTo(x,y);
        }
        ctx.stroke();
      }
    };
  },
  sphere(a){
    const pts=[];const N=+(a.opt.n||520);
    for(let i=0;i<N;i++){const y=1-2*(i+.5)/N,r=Math.sqrt(1-y*y),th=i*2.399963;pts.push([Math.cos(th)*r,y,Math.sin(th)*r])}
    const dark=a.opt.theme==='dark';
    return(ctx,w,h,t)=>{
      ctx.clearRect(0,0,w,h);
      const R=Math.min(w,h)*.38,ay=t*.35,ax=.4+Math.sin(t*.3)*.2;
      const cy=Math.cos(ay),sy=Math.sin(ay),cx=Math.cos(ax),sx=Math.sin(ax);
      pts.map(([x,y,z])=>{const x1=x*cy+z*sy,z1=-x*sy+z*cy;const y1=y*cx-z1*sx,z2=y*sx+z1*cx;return[x1,y1,z2]})
        .sort((p,q)=>p[2]-q[2]).forEach(([x,y,z])=>{
          const k=(z+1)/2;const g=Math.floor(dark?60+190*k:150-110*k);
          ctx.fillStyle=`rgb(${g},${g},${g})`;ctx.beginPath();ctx.arc(w/2+x*R,h/2+y*R,(2+5*k)*w/500,0,Math.PI*2);ctx.fill();
        });
    };
  },
  matrix(a){
    const R=30,C=+(a.opt.cols||110);const seed=[];for(let i=0;i<R*C;i++)seed.push(Math.random()*6.28);
    const groups=[0,.05,.06,.12,.13,.16,.17,.37,.68,.92,.96,1];
    return(ctx,w,h,t)=>{
      ctx.clearRect(0,0,w,h);
      const cw=w/C,ch=h/R;const sweep=(t*.35)%1.4;
      for(let r=0;r<R;r++)for(let c=0;c<C;c++){
        const u=c/C;const gi=groups.findIndex(g=>g>u);
        const v=.5+.5*Math.sin(seed[r*C+c]+t*1.4+r*.25+gi);
        const on=u<sweep;
        const m=on?v:0.08;
        const isMove=u>.88;
        ctx.fillStyle=isMove?`rgba(206,215,229,${.12+.85*m})`:`rgba(215,255,0,${.08+.9*m})`;
        ctx.fillRect(c*cw+1,r*ch+1,cw-2,ch-2);
      }
    };
  },
  orbit(a){
    const base=POSES.b||Object.values(POSES)[0];
    return(ctx,w,h,t)=>{
      ctx.clearRect(0,0,w,h);
      const size=Math.min(w,h)*.5;
      ctx.save();ctx.strokeStyle='rgba(255,255,255,.12)';ctx.lineWidth=2;ctx.setLineDash([8,10]);
      ctx.beginPath();ctx.ellipse(w/2,h/2,w*.4,h*.14,0,0,Math.PI*2);ctx.stroke();ctx.restore();
      const cam=t*.7;const camx=w/2+Math.cos(cam)*w*.4,camy=h/2+Math.sin(cam)*h*.14;
      ctx.fillStyle=MINT;ctx.beginPath();ctx.roundRect(camx-22,camy-15,44,30,8);ctx.fill();
      ctx.fillStyle='#111';ctx.beginPath();ctx.arc(camx,camy,8,0,Math.PI*2);ctx.fill();
      for(let g=0;g<4;g++){
        const yaw=Math.sin(t*.7-g*.45)*.8,roll=Math.sin(t*.5-g*.45)*.25,sc=1+Math.sin(t*.6-g*.4)*.12;
        const pts=rot(base,roll,Math.cos(yaw)).map(([x,y])=>[x*sc,y*sc]);
        drawHand(ctx,pts,{cx:w/2+Math.sin(t*.4-g*.4)*w*.04,cy:h/2,size,line:'#fff',dot:MINT,lw:w/220,r:w/160,alpha:g?0.18/g:1,glow:g?0:18});
      }
    };
  },
  embed(a){
    const rnd=(s=>()=>(s=(s*16807)%2147483647)/2147483647)(7);
    const cl=[];for(let i=0;i<9;i++){const cx=.12+.76*rnd(),cy=.12+.76*rnd();const ps=[];for(let j=0;j<14;j++)ps.push([cx+(rnd()-.5)*.12,cy+(rnd()-.5)*.12]);cl.push(ps)}
    const nw=[.78,.3];const novel=[];for(let j=0;j<3;j++)novel.push([nw[0]+(rnd()-.5)*.08,nw[1]+(rnd()-.5)*.08]);
    return(ctx,w,h,t)=>{
      ctx.clearRect(0,0,w,h);
      const ph=t%9;
      cl.forEach(ps=>ps.forEach(([x,y],i)=>{ctx.fillStyle='rgba(255,255,255,.5)';ctx.beginPath();ctx.arc(x*w+Math.sin(t+i)*2,y*h+Math.cos(t+i)*2,w/190,0,7);ctx.fill()}));
      const shown=Math.min(3,Math.floor(ph/1.1));
      for(let j=0;j<shown;j++){const[x,y]=novel[j];ctx.fillStyle=MINT;ctx.beginPath();ctx.arc(x*w,y*h,w/110,0,7);ctx.fill()}
      if(shown===3){ctx.strokeStyle='rgba(215,255,0,.6)';ctx.lineWidth=3;ctx.setLineDash([6,8]);ctx.beginPath();ctx.arc(nw[0]*w,nw[1]*h,w*.08,0,7);ctx.stroke();ctx.setLineDash([])}
      if(ph>4){
        const qx=w*(.5+.28*Math.min(1,(ph-4)/2)),qy=h*(.62-.32*Math.min(1,(ph-4)/2));
        const ox=w*.06,oy=h*.94;
        ctx.strokeStyle='rgba(255,255,255,.5)';ctx.lineWidth=3;ctx.beginPath();ctx.moveTo(ox,oy);ctx.lineTo(qx,qy);ctx.stroke();
        ctx.strokeStyle=MINT;ctx.beginPath();ctx.moveTo(ox,oy);ctx.lineTo(nw[0]*w,nw[1]*h);ctx.stroke();
        ctx.fillStyle='#fff';ctx.beginPath();ctx.arc(qx,qy,w/90,0,7);ctx.fill();
        ctx.fillStyle='#fff';ctx.font=`600 ${w/36}px BVP`;ctx.fillText('mẫu mới',qx+w/60,qy+w/80);
        if(ph>6.2){ctx.fillStyle=MINT;ctx.font=`600 ${w/30}px BVP`;ctx.fillText('cos θ ≥ ngưỡng → ký hiệu mới',w*.08,h*.12)}
      }
    };
  },
  mosaic(a){
    return(ctx,w,h,t)=>{
      ctx.fillStyle='#161816';ctx.fillRect(0,0,w,h);
      const n=14,cs=w/n;
      for(let i=0;i<n;i++)for(let j=0;j<Math.ceil(h/cs);j++){
        const dx=(i+.5)/n-.5,dy=(j*cs+cs/2)/h-.42;const d=Math.sqrt(dx*dx*1.6+dy*dy);
        const face=d<.2;const g=face?Math.floor(70+60*Math.sin(i*3.1+j*1.7+t)):Math.floor(30+20*Math.sin(i+j+t*.5));
        ctx.fillStyle=face?`rgb(${g+20},${g+40},${g})`:`rgb(${g},${g},${g})`;ctx.fillRect(i*cs+1,j*cs+1,cs-2,cs-2);
      }
      const sy=(t*.25%1)*h;ctx.fillStyle='rgba(215,255,0,.35)';ctx.fillRect(0,sy,w,4);
    };
  },
  flow(a){
    const P=[];for(let i=0;i<220;i++)P.push([Math.random(),Math.random(),Math.random()]);
    return(ctx,w,h,t)=>{
      ctx.fillStyle='rgba(13,15,18,.18)';ctx.fillRect(0,0,w,h);
      P.forEach(p=>{
        const ang=Math.sin(p[0]*5+t*.3)*Math.cos(p[1]*4-t*.2)*2.4;
        p[0]+=Math.cos(ang)*.0016;p[1]+=Math.sin(ang)*.0016;
        if(p[0]<0||p[0]>1||p[1]<0||p[1]>1){p[0]=Math.random();p[1]=Math.random()}
        ctx.fillStyle=p[2]>.85?'rgba(215,255,0,.45)':'rgba(255,255,255,.2)';ctx.fillRect(p[0]*w,p[1]*h,w/400+1,w/400+1);
      });
    };
  }
};

function mount(cv){
  const opt={};[...cv.attributes].forEach(at=>{if(at.name.startsWith('data-'))opt[at.name.slice(5)]=at.value});
  const a={cv,opt,ctx:cv.getContext('2d'),slide:cv.closest('.slide')};
  a.draw=TYPES[opt.art](a);arts.push(a);
}
function size(a){const r=2,w=Math.max(2,Math.round(a.cv.clientWidth*r)),h=Math.max(2,Math.round(a.cv.clientHeight*r));if(a.cv.width!==w||a.cv.height!==h){a.cv.width=w;a.cv.height=h}}
const t0=performance.now();
function loop(now){
  const t=(now-t0)/1000;
  arts.forEach(a=>{if(a.slide===active){size(a);a.draw(a.ctx,a.cv.width,a.cv.height,t)}});
  requestAnimationFrame(loop);
}
window.Art={init(){document.querySelectorAll('canvas.art').forEach(mount);requestAnimationFrame(loop)},setActive(s){active=s}};
})();
