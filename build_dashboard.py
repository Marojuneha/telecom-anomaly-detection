"""Build a self-contained review dashboard (HTML) from the review table written by daily_score.py."""
import json, sqlite3, sys
import pandas as pd

TEMPLATE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Anomaly Review Dashboard</title>
<style>
:root{--bg:#f6f7fb;--card:#fff;--ink:#1c2233;--mute:#667085;--line:#e3e6ee;--accent:#4f6bed;--hi:#d92d20;--med:#f79009;--low:#12b76a}
@media (prefers-color-scheme:dark){:root{--bg:#0f1220;--card:#181c2e;--ink:#e8eaf2;--mute:#9aa3b8;--line:#2a3050;--accent:#8aa0ff;--hi:#f97066;--med:#fdb022;--low:#47cd89}}
*{box-sizing:border-box}body{margin:0;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--ink)}
.wrap{max-width:1200px;margin:0 auto;padding:20px 16px 48px}h1{font-size:22px;margin:0 0 2px}.sub{color:var(--mute);font-size:13px;margin-bottom:18px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-bottom:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px}.k{font-size:26px;font-weight:700}.l{font-size:12px;color:var(--mute)}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px;margin-bottom:14px}h2{font-size:14px;margin:0 0 10px}
.bar{display:flex;align-items:center;gap:8px;font-size:12px;margin:5px 0}.bar .n{width:190px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.bar .t{flex:1;background:var(--line);border-radius:4px;height:10px}.bar .f{height:10px;border-radius:4px;background:var(--accent)}
.trend{display:flex;align-items:flex-end;gap:8px;height:110px}.trend div{flex:1;text-align:center;font-size:11px;color:var(--mute)}.trend span{display:block;background:var(--accent);border-radius:4px 4px 0 0;margin-bottom:3px}
.tools{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px;align-items:center}select,button{font:inherit;font-size:13px;padding:6px 10px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--ink)}
button{cursor:pointer}button.pri{background:var(--accent);color:#fff;border-color:var(--accent)}
.tw{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13px}th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);vertical-align:top}th{color:var(--mute);font-weight:600;position:sticky;top:0;background:var(--card)}
.pill{display:inline-block;padding:2px 8px;border-radius:99px;font-size:11px;font-weight:600;color:#fff}.High{background:var(--hi)}.Medium{background:var(--med)}.Low{background:var(--low)}
.code{font-size:11px;color:var(--mute)}.rv button{padding:3px 8px;font-size:12px;margin-right:4px}.rv .on-t{background:var(--low);color:#fff}.rv .on-f{background:var(--mute);color:#fff}
</style></head><body><div class="wrap">
<h1>Anomaly Review Dashboard</h1><div class="sub" id="sub"></div>
<div class="kpis" id="kpis"></div>
<div class="grid2"><div class="card"><h2>Alerts by reason</h2><div id="reasons"></div></div>
<div class="card"><h2>Alerts per day (last 7 days)</h2><div class="trend" id="trend"></div></div></div>
<div class="card"><div class="tools"><b style="font-size:14px">Alerts to review</b>
<select id="fp"><option value="">All priorities</option><option>High</option><option>Medium</option><option>Low</option></select>
<select id="fr"><option value="">All reasons</option></select>
<select id="fs"><option value="">All statuses</option><option value="pending">Not yet reviewed</option><option value="true">Marked true</option><option value="false">Marked false</option></select>
<span style="flex:1"></span><button class="pri" id="dl">Download feedback CSV</button></div>
<div class="tw"><table><thead><tr><th>Priority</th><th>Subscriber</th><th>Tower / Area</th><th>Plan</th><th>Why it was flagged</th><th>Review</th></tr></thead><tbody id="rows"></tbody></table></div></div>
</div>
<script>
const DATA=__DATA__;const KEY="anomaly_feedback_v1";let fb={};
try{fb=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){fb={}}
const save=()=>{try{localStorage.setItem(KEY,JSON.stringify(fb))}catch(e){}};
const $=id=>document.getElementById(id);const rid=r=>r.date+"|"+r.subscriber_id;
const alerts=DATA.alerts;
$("sub").textContent="Business date "+DATA.date+" | model threshold "+DATA.threshold+" | every alert carries a plain-language reason";
function kpis(){const rev=alerts.filter(r=>fb[rid(r)]!==undefined).length;
const items=[[DATA.scored.toLocaleString(),"Records scored today"],[alerts.length,"Alerts raised ("+(100*alerts.length/DATA.scored).toFixed(1)+"% of records)"],
[alerts.filter(r=>r.priority==="High").length,"High priority"],[rev+" / "+alerts.length,"Reviewed so far"],
[rev?Math.round(100*alerts.filter(r=>fb[rid(r)]===true).length/rev)+"%":"-","Marked true (of reviewed)"]];
$("kpis").innerHTML=items.map(i=>'<div class="card"><div class="k">'+i[0]+'</div><div class="l">'+i[1]+'</div></div>').join("")}
function reasons(){const c={};alerts.forEach(r=>c[r.reason_code]=(c[r.reason_code]||0)+1);const m=Math.max(...Object.values(c));
$("reasons").innerHTML=Object.entries(c).sort((a,b)=>b[1]-a[1]).map(([k,v])=>'<div class="bar"><div class="n">'+k.replace(/_/g," ").toLowerCase()+'</div><div class="t"><div class="f" style="width:'+(100*v/m)+'%"></div></div><div>'+v+'</div></div>').join("");
const sel=$("fr");Object.keys(c).sort().forEach(k=>{const o=document.createElement("option");o.value=k;o.textContent=k.replace(/_/g," ").toLowerCase();sel.appendChild(o)})}
function trend(){const m=Math.max(...DATA.trend.map(t=>t.alerts));$("trend").innerHTML=DATA.trend.map(t=>'<div><span style="height:'+(85*t.alerts/m)+'px"></span>'+t.alerts+'<br>'+t.date.slice(5)+'</div>').join("")}
function rows(){const p=$("fp").value,r=$("fr").value,s=$("fs").value;
$("rows").innerHTML=alerts.filter(a=>(!p||a.priority===p)&&(!r||a.reason_code===r)&&(!s||(s==="pending"?fb[rid(a)]===undefined:String(fb[rid(a)])===s))).slice(0,300).map(a=>{const v=fb[rid(a)];
return '<tr><td><span class="pill '+a.priority+'">'+a.priority+'</span></td><td>'+a.subscriber_id+'</td><td>'+a.tower_id+'<div class="code">'+a.area+'</div></td><td>'+a.plan+'</td><td>'+a.reason_text+'<div class="code">'+a.reason_code+'</div></td><td class="rv"><button class="'+(v===true?"on-t":"")+'" onclick="mark(\''+rid(a)+'\',true)">True alert</button><button class="'+(v===false?"on-f":"")+'" onclick="mark(\''+rid(a)+'\',false)">False alarm</button></td></tr>'}).join("")}
window.mark=(id,v)=>{fb[id]=v;save();kpis();rows()};
$("dl").onclick=()=>{const L=["date,subscriber_id,score,reason_code,is_true"];alerts.forEach(a=>{const v=fb[rid(a)];if(v!==undefined)L.push([a.date,a.subscriber_id,a.score,a.reason_code,v?1:0].join(","))});
const b=new Blob([L.join("\n")],{type:"text/csv"});const u=URL.createObjectURL(b);const x=document.createElement("a");x.href=u;x.download="reviewer_feedback.csv";x.click()};
["fp","fr","fs"].forEach(i=>$(i).onchange=rows);kpis();reasons();trend();rows();
</script></body></html>"""

def build(db_path, out_html, threshold):
    con = sqlite3.connect(db_path)
    q = pd.read_sql("select * from review_queue", con); st = pd.read_sql("select * from daily_stats", con)
    last = q.date.max(); today = q[q.date == last].sort_values("score", ascending=False)
    data = {"date": last, "threshold": round(float(threshold), 4),
            "scored": int(st[st.date == last].records_scored.iloc[0]),
            "alerts": today[["date", "subscriber_id", "tower_id", "plan", "area", "score", "priority",
                              "reason_code", "reason_text"]].to_dict("records"),
            "trend": st.tail(7)[["date", "alerts"]].to_dict("records")}
    open(out_html, "w", encoding="utf-8").write(TEMPLATE.replace("__DATA__", json.dumps(data)))
    return data

if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2], float(sys.argv[3]))
