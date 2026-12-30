// Static-hosting shim: serves the same /api/* contract as app.py in the browser.
(function(){
const SNAP={live:false,as_of:"2026-12-22 close",source:"Snapshot compiled from public closing-tape summaries and Yahoo Finance history for 22 Dec 2026. Sources differ slightly; indicative only.",quotes:[{symbol:"SPY",name:"S&P 500 ETF",price:728.70,pct:-0.38},{symbol:"QQQ",name:"Nasdaq-100 ETF",price:669.19,pct:-1.30},{symbol:"^VIX",name:"CBOE Volatility Index",price:17.35,pct:2.06}]};
const TIERS={1:["Low Impact","#38BDF8","1–20"],2:["Moderately Low","#10B981","21–40"],3:["Medium","#F59E0B","41–60"],4:["Moderately High","#F97316","61–80"],5:["High","#EF4444","81–100"]};
const json=(o,st=200)=>new Response(JSON.stringify(o),{status:st,headers:{"Content-Type":"application/json"}});
const realFetch=window.fetch.bind(window);
window.fetch=async function(url,opts){
  if(typeof url!=="string"||!url.startsWith("/api/")) return realFetch(url,opts);
  if(url==="/api/score"&&opts&&opts.method==="POST"){
    const body=JSON.parse(opts.body||"{}"); const text=(body.text||"").trim();
    if(!text) return json({error:"Paste a headline, event or post first."},400);
    if(text.length>2000) return json({error:"Keep it under 2,000 characters."},400);
    const M=await window.MarketPulseModel.load();
    const r=window.MarketPulseModel._scoreWith(M,text);
    const [name,colour,band]=TIERS[r.tier];
    const probs={}; M.classes.forEach((c,i)=>probs[c]=Math.round(r.probs[i]*1000)/10);
    const v=window.MarketPulseModel._domain(text);
    const d=[];
    if(v[5]>0)d.push("macro-stress language"); if(v[4]>0)d.push("market and earnings terms");
    if(v[6]>0)d.push("breadth or scale words"); if(v[11]>0&&(v[8]>0||v[10]>0))d.push("explicit money or percentage figures");
    if(v[7]>0)d.push("named institutions");
    const first=`The model reads this as ${name} with ${r.confidence.toFixed(0)}% confidence.`;
    const why=d.length?first+" Main drivers: "+d.join(", ")+".":first+" Little market-relevant language, so it leans toward the low end of the scale.";
    return json({score:r.score,tier:r.tier,tier_name:name,colour,band,confidence:Math.round(r.confidence*10)/10,probs,why,model:"TF-IDF (word + char) + finance/macro/scale/number features → logistic regression (runs in your browser)"});
  }
  if(url==="/api/metrics") return realFetch("metrics_v2.json");
  if(url==="/api/examples") return realFetch("seed.json");
  if(url==="/api/market"){
    try{ const r=await realFetch("api/market"); const ct=r.headers.get("content-type")||""; if(r.ok&&ct.includes("json")) return r; }catch(e){}
    return json(SNAP);
  }
  return realFetch(url,opts);
};
})();
