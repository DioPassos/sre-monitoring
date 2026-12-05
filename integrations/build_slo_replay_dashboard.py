"""Build a self-contained HTML replay dashboard for the Astroshop SLO pilot."""

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import DMatrix


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mlops" / "src"))

from train_dynatrace_slo import (  # noqa: E402
    ALL_RELIABILITY_FEATURE_SET,
    DEFAULT_DATASET,
    FEATURE_SETS,
    SPLITS,
    TARGETS,
    make_model,
)


DEFAULT_PROBLEMS = ROOT / "data/dynatrace/astroshop_frontend_problems_30d.csv"
DEFAULT_OUTPUT = (
    ROOT / "data/dynatrace/astroshop_frontend_replay_dashboard.html"
)
REPLAY_SPLITS = ("validation", "test")
MODEL_FEATURE_SETS = ("combined", ALL_RELIABILITY_FEATURE_SET)
DISPLAY_FEATURES = {
    "requests_5m": "Requisições (5m)",
    "errors_5xx_5m": "Erros 5xx (5m)",
    "failure_rate_pct": "Taxa 5xx (%)",
    "http_4xx_rate_pct": "Taxa 4xx (%)",
    "response_time_p95_ms_sum": "Latência p95 (ms)",
    "response_time_p99_ms_sum": "Latência p99 (ms)",
    "cpu_usage_sum": "CPU workload (mcores)",
    "cpu_throttled_sum": "CPU throttling (mcores)",
    "memory_working_set_sum": "Memória working set (bytes)",
    "oom_kills_sum": "OOM kills",
    "container_restarts_sum": "Reinícios de container",
    "crashloopbackoff_events_sum": "Eventos CrashLoopBackOff",
    "errors_4xx_sum": "Erros 4xx (contagem)",
}
EVIDENCE_COLUMNS = tuple(DISPLAY_FEATURES)


def parse_utc(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"Timestamp has no timezone: {value}")
    return parsed.astimezone(timezone.utc)


def optional_number(value):
    if value is None or pd.isna(value):
        return None
    return float(value)


def load_problem_periods(path, data_end):
    periods = []
    with path.open(newline="", encoding="utf-8") as input_file:
        for row in csv.DictReader(input_file):
            start_text = row.get("start_time_utc", "")
            if not start_text:
                continue
            start = parse_utc(start_text)
            end_text = row.get("end_time_utc", "")
            end = parse_utc(end_text) if end_text else data_end
            if end < start:
                if row.get("status", "").upper() == "OPEN":
                    end = max(data_end, start)
                else:
                    raise ValueError(
                        f"Problem {row.get('display_id', '')} "
                        "ends before it starts."
                    )
            periods.append(
                {
                    "problem_id": row.get("problem_id", ""),
                    "display_id": row.get("display_id", ""),
                    "title": row.get("title", ""),
                    "severity": row.get("severity_level", ""),
                    "status": row.get("status", ""),
                    "start": start.isoformat(),
                    "end": end.isoformat(),
                    "root_cause": row.get("root_cause_entity_name", ""),
                    "affected": json.loads(
                        row.get("affected_entity_names", "[]") or "[]"
                    ),
                }
            )
    return periods


def train_replay_model(frame, target_column, feature_columns):
    train = frame[frame["temporal_split"] == "train"]
    validation = frame[frame["temporal_split"] == "validation"]
    train_labels = pd.to_numeric(train[target_column], errors="coerce")
    validation_labels = pd.to_numeric(
        validation[target_column], errors="coerce"
    )
    train_known = train_labels.notna()
    validation_known = validation_labels.notna()
    train_x = train.loc[train_known, feature_columns].apply(
        pd.to_numeric, errors="raise"
    )
    validation_x = validation.loc[
        validation_known, feature_columns
    ].apply(pd.to_numeric, errors="raise")
    train_y = train_labels.loc[train_known].astype(int)
    validation_y = validation_labels.loc[validation_known].astype(int)
    if set(train_y.unique()) != {0, 1} or set(validation_y.unique()) != {0, 1}:
        raise ValueError(
            f"{target_column} needs both classes in train and validation."
        )

    model = make_model()
    model.fit(
        train_x,
        train_y,
        eval_set=[(validation_x, validation_y)],
        verbose=False,
    )
    return model


def predict_with_drivers(model, frame, feature_columns):
    features = frame[feature_columns].apply(pd.to_numeric, errors="raise")
    positive_index = list(model.classes_).index(1)
    scores = model.predict_proba(features)[:, positive_index]
    matrix = DMatrix(
        features,
        feature_names=list(feature_columns),
        missing=np.nan,
    )
    contributions = model.get_booster().predict(
        matrix, pred_contribs=True
    )
    driver_rows = []
    for row_index, row in enumerate(features.itertuples(index=False, name=None)):
        drivers = []
        for feature, value, contribution in zip(
            feature_columns,
            row,
            contributions[row_index, :-1],
        ):
            if pd.notna(value) and contribution > 0:
                drivers.append(
                    {
                        "name": DISPLAY_FEATURES.get(feature, feature),
                        "value": float(value),
                        "contribution": float(contribution),
                    }
                )
        driver_rows.append(
            sorted(
                drivers,
                key=lambda item: item["contribution"],
                reverse=True,
            )[:5]
        )
    return scores, driver_rows


def build_replay_rows(frame):
    replay_frame = frame[
        frame["temporal_split"].isin(REPLAY_SPLITS)
    ].sort_values("timestamp_utc")
    model_outputs = {}
    for horizon, target_column in TARGETS.items():
        for feature_set in MODEL_FEATURE_SETS:
            model = train_replay_model(
                frame,
                target_column,
                FEATURE_SETS[feature_set],
            )
            scores, drivers = predict_with_drivers(
                model,
                replay_frame,
                FEATURE_SETS[feature_set],
            )
            model_outputs[(horizon, feature_set)] = (scores, drivers)

    rows = []
    for position, (_, source) in enumerate(replay_frame.iterrows()):
        row = {
            "timestamp": parse_utc(source["timestamp_utc"]).isoformat(),
            "split": source["temporal_split"],
        }
        for column in (
            "failure_rate_pct",
            "bucket_breach",
            "target_breach_episode_next_1h",
            "target_breach_episode_next_3h",
            *EVIDENCE_COLUMNS,
        ):
            if column in source.index:
                row[column] = optional_number(source[column])
        for horizon in TARGETS:
            baseline_scores, _ = model_outputs[
                (horizon, "combined")
            ]
            reliability_scores, reliability_drivers = model_outputs[
                (horizon, ALL_RELIABILITY_FEATURE_SET)
            ]
            row[f"score_{horizon}_baseline"] = float(
                baseline_scores[position]
            )
            row[f"score_{horizon}_reliability"] = float(
                reliability_scores[position]
            )
            row[f"drivers_{horizon}"] = reliability_drivers[position]
        rows.append(row)
    return rows


def build_dashboard_html(rows, problems):
    payload = json.dumps(
        {"rows": rows, "problems": problems},
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).replace("<", "\\u003c")
    return HTML_TEMPLATE.replace("__REPLAY_DATA__", payload)


HTML_TEMPLATE = """<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Replay histórico SLO — Astroshop frontend</title>
<style>
:root{color-scheme:dark;--bg:#0b1220;--card:#111c2f;--line:#24344b;--text:#e7eef9;--muted:#9aabc2;--cyan:#49c6e5;--green:#84cc16;--red:#fb7185;--orange:#fb923c;--violet:#c4b5fd}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 Inter,ui-sans-serif,system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:1440px;margin:auto;padding:28px 24px 48px}header{display:flex;justify-content:space-between;align-items:flex-start;gap:20px;flex-wrap:wrap}
h1{font-size:25px;margin:0 0 5px}h2{font-size:16px;margin:0 0 10px}.muted{color:var(--muted)}.badge{display:inline-block;border:1px solid #3b506b;border-radius:20px;padding:4px 10px;color:#cbd5e1;font-size:12px;margin:3px}
.controls{display:flex;gap:10px;align-items:center;flex-wrap:wrap}select{background:#17243a;color:var(--text);border:1px solid #40536d;border-radius:6px;padding:9px 12px}
.cards{display:grid;grid-template-columns:repeat(4,minmax(150px,1fr));gap:12px;margin:22px 0}.card,.panel{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px}.card-label{color:var(--muted);font-size:12px}.card-value{font-size:22px;font-weight:650;margin-top:3px}
.panel{margin:14px 0}.panel-head{display:flex;justify-content:space-between;gap:12px;align-items:baseline;flex-wrap:wrap}.legend{display:flex;gap:14px;flex-wrap:wrap;color:var(--muted);font-size:12px}.key{display:inline-flex;align-items:center;gap:6px}.swatch{width:12px;height:3px;display:inline-block;background:var(--cyan)}canvas{display:block;width:100%;height:290px}#actualChart{height:210px}#eventChart{height:116px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}.data-table{width:100%;border-collapse:collapse;font-size:13px}.data-table td,.data-table th{text-align:left;padding:8px;border-bottom:1px solid var(--line);vertical-align:top}.data-table th{color:#b7c7dc;font-weight:600}.data-table td:first-child{color:var(--muted);width:38%}.empty{color:var(--muted);padding:10px 0}.note{border-left:3px solid var(--orange);padding:10px 12px;background:#1b2638;color:#cbd5e1;margin:14px 0}.fine{font-size:12px;color:var(--muted)}
@media(max-width:850px){main{padding:18px 12px}.cards{grid-template-columns:repeat(2,minmax(130px,1fr))}.grid{grid-template-columns:1fr}h1{font-size:21px}}
</style>
</head>
<body>
<main>
<header>
 <div><h1>Replay histórico de risco SLO — astroshop-frontend</h1>
 <div class="muted">Previsões de 5 min no holdout cronológico, comparadas com SLI 5xx e problemas Dynatrace.</div>
 <span class="badge">Offline · não gera alertas</span><span class="badge">Scores não calibrados</span><span class="badge">1h / 3h</span></div>
 <div class="controls"><label>Partição <select id="splitSelect"><option value="test">Teste</option><option value="validation">Validação</option></select></label>
 <label>Horizonte <select id="horizonSelect"><option value="1h">1 hora</option><option value="3h">3 horas</option></select></label></div>
</header>
<div class="cards">
 <div class="card"><div class="card-label">Janela exibida</div><div class="card-value" id="dateRange">—</div></div>
 <div class="card"><div class="card-label">Buckets com violação 5xx</div><div class="card-value" id="breachCount">—</div></div>
 <div class="card"><div class="card-label">Problemas Dynatrace no período</div><div class="card-value" id="problemCount">—</div></div>
 <div class="card"><div class="card-label">Pontos da partição</div><div class="card-value" id="pointCount">—</div></div>
</div>
<section class="panel">
 <div class="panel-head"><div><h2>Score de risco por bucket</h2><div class="fine">O score em t estima risco futuro; compare a linha com eventos/violações que ocorrem depois. Não é probabilidade calibrada.</div></div>
 <div class="legend"><span class="key"><i class="swatch" style="background:#49c6e5"></i>Base SLI + infraestrutura</span><span class="key"><i class="swatch" style="background:#84cc16"></i>Desafiante com 4xx, latência e sinais de container</span></div></div>
 <canvas id="riskChart"></canvas>
</section>
<section class="panel">
 <div class="panel-head"><div><h2>Taxa 5xx observada</h2><div class="fine">Linha vermelha pontilhada: limite de 0,05% por bucket. O marcador usa a medição real, não o score do modelo.</div></div></div>
 <canvas id="actualChart"></canvas>
</section>
<section class="panel">
 <div class="panel-head"><div><h2>Eventos no tempo</h2><div class="fine">Barras vermelhas: bucket acima de 0,05% 5xx. Faixas: intervalo de problema Dynatrace.</div></div>
 <div class="legend"><span class="key"><i class="swatch" style="background:#fb7185"></i>Violação SLI 5xx</span><span class="key"><i class="swatch" style="background:#ef4444"></i>AVAILABILITY</span><span class="key"><i class="swatch" style="background:#fb923c"></i>ERROR</span><span class="key"><i class="swatch" style="background:#c4b5fd"></i>PERFORMANCE</span></div></div>
 <canvas id="eventChart"></canvas>
</section>
<div class="note">“Sinais que elevaram o score” são contribuições do modelo (log-odds), não causas comprovadas. CrashLoopBackOff não teve dados na coleta atual. Logs não foram coletados; abaixo aparecem os metadados dos problemas Dynatrace.</div>
<div class="grid">
 <section class="panel"><h2>Ponto selecionado — métricas observadas</h2><div id="evidence"></div></section>
 <section class="panel"><h2>Sinais que mais elevaram o score</h2><div class="fine">Contribuições positivas do XGBoost no log-odds para o desafiante de confiabilidade.</div><div id="drivers"></div></section>
</div>
<section class="panel"><h2>Problemas Dynatrace sobrepostos ao ponto selecionado</h2><div id="problemsAtPoint"></div></section>
<div class="fine">Modelos ajustados somente em treino, com early stopping na validação. O painel mostra validação/teste; não inclui previsões de treino. Barras de eventos são observações históricas, não alertas emitidos pelo modelo.</div>
</main>
<script id="replay-data" type="application/json">__REPLAY_DATA__</script>
<script>
const data=JSON.parse(document.getElementById("replay-data").textContent);
const splitSelect=document.getElementById("splitSelect"), horizonSelect=document.getElementById("horizonSelect");
let rows=[], selectedIndex=0;
const colors={baseline:"#49c6e5",reliability:"#84cc16",breach:"#fb7185",AVAILABILITY:"#ef4444",ERROR:"#fb923c",PERFORMANCE:"#c4b5fd"};
function fmt(value,digits=3){return value===null||value===undefined||Number.isNaN(Number(value))?"—":Number(value).toLocaleString("pt-BR",{maximumFractionDigits:digits});}
function splitRows(){return data.rows.filter(row=>row.split===splitSelect.value);}
function timeLabel(value){return new Date(value).toLocaleString("pt-BR",{timeZone:"UTC",day:"2-digit",month:"2-digit",hour:"2-digit",minute:"2-digit"});}
function setupCanvas(id){const canvas=document.getElementById(id),rect=canvas.getBoundingClientRect(),ratio=window.devicePixelRatio||1;canvas.width=Math.max(1,Math.floor(rect.width*ratio));canvas.height=Math.max(1,Math.floor(rect.height*ratio));const ctx=canvas.getContext("2d");ctx.scale(ratio,ratio);return {canvas,ctx,w:rect.width,h:rect.height};}
function chartFrame(ctx,w,h,yTicks,yMax,unit){const m={l:58,r:16,t:14,b:32},pw=w-m.l-m.r,ph=h-m.t-m.b;ctx.strokeStyle="#26364c";ctx.fillStyle="#9aabc2";ctx.font="11px system-ui";ctx.lineWidth=1;for(let i=0;i<=yTicks;i++){const value=yMax*i/yTicks,y=m.t+ph-(value/yMax)*ph;ctx.beginPath();ctx.moveTo(m.l,y);ctx.lineTo(w-m.r,y);ctx.stroke();ctx.fillText(`${fmt(value,2)}${unit}`,4,y+4);}return {m,pw,ph};}
function drawRisk(){const {ctx,w,h}=setupCanvas("riskChart"),n=rows.length;if(!n)return;const {m,pw,ph}=chartFrame(ctx,w,h,5,100,"%");const horizon=horizonSelect.value,lines=[["baseline",`score_${horizon}_baseline`],["reliability",`score_${horizon}_reliability`]];for(const [kind,key] of lines){ctx.strokeStyle=colors[kind];ctx.lineWidth=2;ctx.beginPath();rows.forEach((row,i)=>{const x=m.l+(n===1?0:i/(n-1))*pw,y=m.t+ph-(Number(row[key])*100/100)*ph;if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);});ctx.stroke();}drawSelection(ctx,m,pw,ph,h);drawXAxis(ctx,rows,m,pw,h);}
function drawSelection(ctx,m,pw,ph,h){if(!rows.length)return;const x=m.l+(rows.length===1?0:selectedIndex/(rows.length-1))*pw;ctx.strokeStyle="#ffffff99";ctx.setLineDash([4,4]);ctx.beginPath();ctx.moveTo(x,m.t);ctx.lineTo(x,m.t+ph);ctx.stroke();ctx.setLineDash([]);}
function drawXAxis(ctx,source,m,pw,h){ctx.fillStyle="#9aabc2";ctx.font="11px system-ui";const picks=[0,Math.floor((source.length-1)/2),source.length-1];picks.forEach(i=>{const x=m.l+(source.length===1?0:i/(source.length-1))*pw;ctx.fillText(timeLabel(source[i].timestamp),Math.max(m.l,x-36),h-7);});}
function drawActual(){const {ctx,w,h}=setupCanvas("actualChart"),n=rows.length;if(!n)return;const vals=rows.map(r=>r.failure_rate_pct).filter(v=>v!==null).sort((a,b)=>a-b),q=vals.length?vals[Math.floor((vals.length-1)*.98)]:0.1,yMax=Math.max(.1,q*1.2,.06);const {m,pw,ph}=chartFrame(ctx,w,h,4,yMax,"%");const thresholdY=m.t+ph-(.05/yMax)*ph;ctx.strokeStyle="#fb7185";ctx.setLineDash([5,4]);ctx.beginPath();ctx.moveTo(m.l,thresholdY);ctx.lineTo(w-m.r,thresholdY);ctx.stroke();ctx.setLineDash([]);ctx.fillStyle="#fb7185";ctx.fillText("SLO 0,05%",w-m.r-64,thresholdY-5);ctx.strokeStyle="#e2e8f0";ctx.lineWidth=1.5;ctx.beginPath();let started=false;rows.forEach((row,i)=>{if(row.failure_rate_pct===null)return;const x=m.l+(n===1?0:i/(n-1))*pw,y=m.t+ph-Math.min(Number(row.failure_rate_pct),yMax)/yMax*ph;if(!started){ctx.moveTo(x,y);started=true;}else ctx.lineTo(x,y);});ctx.stroke();drawSelection(ctx,m,pw,ph,h);drawXAxis(ctx,rows,m,pw,h);}
function drawEvents(){const {ctx,w,h}=setupCanvas("eventChart"),n=rows.length;if(!n)return;const m={l:116,r:16,t:8,b:20},pw=w-m.l-m.r,rowH=(h-m.t-m.b)/4,splitStart=new Date(rows[0].timestamp).getTime(),splitEnd=new Date(rows[n-1].timestamp).getTime()+300000;const tracks=[["bucket_breach","Violação 5xx",colors.breach],["AVAILABILITY","AVAILABILITY",colors.AVAILABILITY],["ERROR","ERROR",colors.ERROR],["PERFORMANCE","PERFORMANCE",colors.PERFORMANCE]];ctx.font="11px system-ui";tracks.forEach(([key,label,color],r)=>{const y=m.t+r*rowH;ctx.fillStyle="#9aabc2";ctx.fillText(label,2,y+rowH*.7);ctx.fillStyle="#24344b";ctx.fillRect(m.l,y+rowH*.25,pw,Math.max(3,rowH*.5));ctx.fillStyle=color;if(key==="bucket_breach"){rows.forEach((row,i)=>{if(row.bucket_breach===1){const x=m.l+i/(n-1)*pw;ctx.fillRect(x,y+rowH*.2,Math.max(1,pw/n),rowH*.6);}});}else{data.problems.filter(p=>p.severity===key).forEach(p=>{const a=Math.max(splitStart,new Date(p.start).getTime()),b=Math.min(splitEnd,new Date(p.end).getTime());if(b<a)return;const x=m.l+(a-splitStart)/(splitEnd-splitStart||1)*pw,ww=Math.max(2,(b-a)/(splitEnd-splitStart||1)*pw);ctx.fillRect(x,y+rowH*.2,ww,rowH*.6);});}});const x=m.l+(n===1?0:selectedIndex/(n-1))*pw;ctx.strokeStyle="#ffffff99";ctx.setLineDash([3,3]);ctx.beginPath();ctx.moveTo(x,m.t);ctx.lineTo(x,h-m.b);ctx.stroke();ctx.setLineDash([]);ctx.fillStyle="#9aabc2";ctx.fillText(timeLabel(rows[0].timestamp),m.l,h-3);ctx.fillText(timeLabel(rows[n-1].timestamp),w-m.r-85,h-3);}
function addTable(container,headers,body){container.replaceChildren();if(!body.length){container.innerHTML='<div class="empty">Sem dados para este ponto.</div>';return;}const table=document.createElement("table");table.className="data-table";const thead=document.createElement("thead"),tr=document.createElement("tr");headers.forEach(h=>{const th=document.createElement("th");th.textContent=h;tr.appendChild(th);});thead.appendChild(tr);table.appendChild(thead);const tbody=document.createElement("tbody");body.forEach(values=>{const row=document.createElement("tr");values.forEach(value=>{const td=document.createElement("td");td.textContent=value===null||value===undefined?"—":String(value);row.appendChild(td);});tbody.appendChild(row);});table.appendChild(tbody);container.replaceChildren(table);}
function activeProblems(row){const t=new Date(row.timestamp).getTime(),stop=t+300000;return data.problems.filter(p=>new Date(p.start).getTime()<stop&&new Date(p.end).getTime()>=t);}
function updateDetails(){if(!rows.length)return;const row=rows[selectedIndex],horizon=horizonSelect.value,actual=row.bucket_breach===1?"VIOLAÇÃO":row.bucket_breach===0?"sem violação":"desconhecido",outcome=row[`target_breach_episode_next_${horizon}`],problems=activeProblems(row),rangeStart=new Date(rows[0].timestamp).getTime(),rangeEnd=new Date(rows[rows.length-1].timestamp).getTime()+300000,problemsInRange=data.problems.filter(p=>new Date(p.start).getTime()<rangeEnd&&new Date(p.end).getTime()>=rangeStart);document.getElementById("dateRange").textContent=`${timeLabel(rows[0].timestamp)} – ${timeLabel(rows[rows.length-1].timestamp)}`;document.getElementById("breachCount").textContent=rows.filter(r=>r.bucket_breach===1).length;document.getElementById("problemCount").textContent=new Set(problemsInRange.map(p=>p.problem_id)).size;document.getElementById("pointCount").textContent=rows.length;addTable(document.getElementById("evidence"),["Sinal","Valor"],[["Horário UTC",row.timestamp],["Bucket 5xx",actual],["Resultado futuro "+horizon,outcome===null?"desconhecido":outcome===1?"positivo":"negativo"],["Score base (%)",fmt(row[`score_${horizon}_baseline`]*100,1)],["Score desafiante (%)",fmt(row[`score_${horizon}_reliability`]*100,1)],...Object.entries({failure_rate_pct:"Taxa 5xx (%)",http_4xx_rate_pct:"Taxa 4xx (%)",response_time_p95_ms_sum:"p95 (ms)",response_time_p99_ms_sum:"p99 (ms)",cpu_usage_sum:"CPU (mcores)",cpu_throttled_sum:"CPU throttling (mcores)",memory_working_set_sum:"Memória working set (bytes)",oom_kills_sum:"OOM kills",container_restarts_sum:"Reinícios",crashloopbackoff_events_sum:"CrashLoopBackOff"}).map(([key,label])=>[label,fmt(row[key],3)])]);const drivers=row[`drivers_${horizon}`]||[];addTable(document.getElementById("drivers"),["Sinal","Valor no ponto","Contribuição (log-odds)"],drivers.map(d=>[d.name,fmt(d.value,3),fmt(d.contribution,4)]));addTable(document.getElementById("problemsAtPoint"),["ID","Severidade","Problema","Causa raiz","Afetados"],problems.map(p=>[p.display_id,p.severity,p.title,p.root_cause,(p.affected||[]).join(", ")]));}
function draw(){rows=splitRows();if(!rows.length)return;selectedIndex=Math.min(selectedIndex,rows.length-1);drawRisk();drawActual();drawEvents();updateDetails();}
function selectFromClick(event){const rect=event.currentTarget.getBoundingClientRect(),left=event.currentTarget.id==="eventChart"?116:58,right=16,ratio=Math.max(0,Math.min(1,(event.clientX-rect.left-left)/(rect.width-left-right)));selectedIndex=Math.round(ratio*(rows.length-1));draw();}
["riskChart","actualChart","eventChart"].forEach(id=>document.getElementById(id).addEventListener("click",selectFromClick));splitSelect.addEventListener("change",()=>{selectedIndex=0;draw();});horizonSelect.addEventListener("change",draw);window.addEventListener("resize",draw);
rows=splitRows();if(rows.length){const key=`score_${horizonSelect.value}_reliability`;selectedIndex=rows.reduce((best,row,i)=>row[key]>rows[best][key]?i:best,0);}draw();
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--problems", type=Path, default=DEFAULT_PROBLEMS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if not args.problems.is_file():
        raise FileNotFoundError(f"Problems CSV not found: {args.problems}")

    frame = pd.read_csv(args.dataset)
    required = {
        "timestamp_utc",
        "temporal_split",
        "failure_rate_pct",
        "bucket_breach",
        *TARGETS.values(),
        *FEATURE_SETS["combined"],
        *FEATURE_SETS[ALL_RELIABILITY_FEATURE_SET],
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            f"{args.dataset} is missing columns: {sorted(missing)}"
        )
    unknown_splits = set(frame["temporal_split"].dropna()) - {
        *SPLITS,
        "purged_train_validation",
        "purged_validation_test",
    }
    if unknown_splits:
        raise ValueError(f"Unknown temporal splits: {sorted(unknown_splits)}")

    rows = build_replay_rows(frame)
    replay_end = max(parse_utc(row["timestamp"]) for row in rows)
    problems = load_problem_periods(args.problems, replay_end)
    html = build_dashboard_html(rows, problems)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html, encoding="utf-8")
    print(f"Pontos de validação/teste: {len(rows)}")
    print(f"Problemas relacionados: {len(problems)}")
    print(f"Dashboard HTML: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
