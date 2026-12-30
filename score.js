// Browser port of the v2 model: TF-IDF (word 1-2, char_wb 3-5, sublinear, l2 per block)
// + domain features + multinomial logistic regression. Mirrors features.py.
(function(){
const FINANCE=["stock","shares","earnings","revenue","profit","quarterly","estimates","guidance","dividend","bond","yield","bank","lending","deposit","market","index","investors","trading","merger","acquisition","ipo","bankruptcy","credit","loan","margin","tariff","tariffs","oil","barrels","crude","currency","outlook","forecast","shares"];
const MACRO=["federal reserve","central bank","rate hike","rates","basis points","recession","gdp","unemployment","inflation","depression","crisis","contagion","systemic","default","panic","liquidity","bailout","nationalized","collapse","crash","deflation","emergency","run on deposits","bank failures","sovereign","opec","trade war","contraction"];
const SCALE=["billion","trillion","million","global","nationwide","national","worldwide","fortune 500","megacap","mid-cap","mid-size","midsize","regional","local","county","city","town","neighborhood","viral","views","upvotes","streaming","boutique","family-owned","small","startup","major","largest","entire","every","several","all"];
const ENTITY=["federal reserve","european central bank","bank of england","opec","opec+","fortune 500","s&p","nasdaq","dow","congress","white house","washington","china","eu","european union","treasury","imf","world bank"];
const MULT={billion:1e9,bn:1e9,b:1e9,trillion:1e12,million:1e6,m:1e6,k:1e3};
const esc=s=>s.replace(/[.*+?^${}()|[\]\\]/g,'\\$&');
function count(t,terms){let n=0;for(const x of terms){const m=t.match(new RegExp('(?<![A-Za-z0-9_])'+esc(x)+'(?![A-Za-z0-9_])','g'));if(m)n+=m.length;}return n;}
function domain(text){
  const t=text.toLowerCase(); const nw=Math.max(1,t.split(/\s+/).filter(Boolean).length);
  const f=count(t,FINANCE),m=count(t,MACRO),s=count(t,SCALE),e=count(t,ENTITY);
  const pct=(t.match(/\d\s*(?:%|percent)/g)||[]).length;
  let maxmag=0,nums=0;const re=/(\$?\d[\d,]*(?:\.\d+)?)\s*(billion|million|trillion|k|b|m|bn)?/gi;let mm;
  while((mm=re.exec(t))!==null){const raw=mm[1],unit=(mm[2]||'').toLowerCase();
    const v0=parseFloat(raw.replace(/\$/g,'').replace(/,/g,''));if(isNaN(v0))continue;nums++;
    const v=v0*(MULT[unit]||1);if(v>maxmag)maxmag=v;}
  const logmag=Math.log10(maxmag+1)/12;
  const money=/\$|billion|million|trillion|percent|%/.test(t)?1:0;
  return [f/nw,m/nw,s/nw,e/nw,Math.min(f,5)/5,Math.min(m,5)/5,Math.min(s,5)/5,Math.min(e,3)/3,Math.min(pct,3)/3,Math.min(nums,5)/5,logmag,money,Math.min(nw,60)/60];
}
function wordTokens(t){return t.match(/[\p{L}\p{N}_]{2,}/gu)||[];}
function wordFeats(t){
  const toks=wordTokens(t.toLowerCase());const grams=toks.slice();
  for(let i=0;i<toks.length-1;i++)grams.push(toks[i]+' '+toks[i+1]);return grams;
}
function charFeats(t){
  const out=[];const words=t.toLowerCase().replace(/\s+/g,' ').split(' ').filter(Boolean);
  for(let w of words){w=' '+w+' ';
    for(let n=3;n<=5;n++){let off=0;out.push(w.substr(off,n));
      while(off+n<w.length){off++;out.push(w.substr(off,n));}
      if(off===0)break;}}
  return out;
}
function tfidfBlock(grams,vocab,idf){
  const tf=new Map();for(const g of grams){const j=vocab[g];if(j!==undefined)tf.set(j,(tf.get(j)||0)+1);}
  const entries=[];let norm=0;
  for(const [j,c] of tf){const v=(1+Math.log(c))*idf[j];entries.push([j,v]);norm+=v*v;}
  norm=Math.sqrt(norm)||1;
  return entries.map(([j,v])=>[j,v/norm]);
}
let M=null;
async function load(){ if(!M){ const r=await fetch('model_v2.json'); M=await r.json(); } return M; }
function scoreWith(M,text){
  const W=tfidfBlock(wordFeats(text),M.word.vocab,M.word.idf);
  const C=tfidfBlock(charFeats(text),M.char.vocab,M.char.idf);
  const d=domain(text);
  const x=new Map();
  for(const [j,v] of W)x.set(j,v);
  for(const [j,v] of C)x.set(6000+j,v);
  d.forEach((v,i)=>{ if(v)x.set(14000+i,v); });
  const z=M.coef.map((row,k)=>{let s=M.intercept[k];for(const [j,v] of x)s+=row[j]*v;return s;});
  const mx=Math.max(...z);const ex=z.map(v=>Math.exp(v-mx));const Z=ex.reduce((a,b)=>a+b,0);
  const p=ex.map(v=>v/Z);
  const centres=[10.5,30.5,50.5,70.5,90.5];
  let s=0;p.forEach((pk,i)=>s+=pk*centres[i]);
  s=Math.max(1,Math.min(100,s));
  const si=Math.round(s);
  const bands=[[1,20],[21,40],[41,60],[61,80],[81,100]];
  let tier=5;for(let i=0;i<5;i++)if(si>=bands[i][0]&&si<=bands[i][1]){tier=i+1;break;}
  return {score:si,tier,probs:p,confidence:Math.max(...p)*100};
}
window.MarketPulseModel={load,score:async t=>scoreWith(await load(),t),_scoreWith:scoreWith,_domain:domain,_load:load};
})();
