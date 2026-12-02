"""Interactive explorers (knobs): sliders and selectors that recompute numbers and a plot in the browser from data
embedded at build time; default state = the fiducial, a reset button, and a consistency line (green when the default
state reproduces the numbers the page quotes from its tables, red otherwise). Each block has a Python twin of its
JavaScript computation (``*_summary`` / :func:`lookup`) for the tests, run on the embedded (rounded) data.

- :func:`switch_block`: selectors over precomputed table rows; outputs the columns of the matching row.
- :func:`threshold_block`: per-object probabilities, a threshold slider, a subset selector and requirement toggles;
  outputs N(P > t), the sum of P and the denominator.
- :func:`distribution_block`: per-object values of several quantities with a minimum S/N slider; outputs N, the
  median and the 16-84 % range, histogram with a reference value.
- :func:`plotly_figure` / :func:`plotly_layout`: a static Plotly plot in the coruscant look.

Data are embedded as JSON (NaN as null, floats rounded per field). Colours, font and sizes come from the coruscant
matplotlib style.
"""

from __future__ import annotations

import html
import json
import math

from . import theme

PLOTLY = theme.plotly()
CYCLE = theme.CYCLE
FONT = theme.SERIF
_S = theme.sizes()

STYLE = """<style>.knob{border:1px solid #ccd;border-radius:6px;padding:10px 14px;margin:14px 0;background:#fcfcfd}
.knob .row{display:flex;flex-wrap:wrap;gap:8px 20px;align-items:center;margin:4px 0}.knob label{font-size:0.92em}
.knob .val{font-family:monospace;font-size:0.9em;min-width:3.5em;display:inline-block}
.knob .warn{background:#fde8e4;border-left:4px solid #c42d82;padding:4px 10px;margin:6px 0}
.knob .ok{color:#176117;font-size:0.88em;margin:4px 0}.knob .out{font-size:1.02em;margin:6px 0}
.knob .hint{color:#555;font-size:0.86em}</style>"""  # pages without the coruscant shell; pages.css restyles .knob

COMMON_JS = (
    r"""
function fin(v){return v!==null&&v!==undefined&&isFinite(v)}
function pct(a,q){if(!a.length)return NaN;const s=a.slice().sort((u,v)=>u-v),h=(s.length-1)*q,i=Math.floor(h);
 return i+1<s.length? s[i]+(h-i)*(s[i+1]-s[i]) : s[i]}
function axis(t){return {title:{text:t,font:{size:__LAB__}},ticks:'inside',mirror:'ticks',showline:true,linecolor:'#000',
 linewidth:__LW__,gridcolor:'__GRID__',zeroline:false,tickfont:{size:__TICK__},ticklen:__TL__}}
function layout(xt,yt,extra){return Object.assign({font:{family:FONT,size:__BASE__,color:'#000'},margin:{l:70,r:20,t:10,b:60},
 plot_bgcolor:'#fff',paper_bgcolor:'#fff',xaxis:axis(xt),yaxis:axis(yt),height:430,showlegend:false},extra||{})}
function close(a,b,tol){return fin(a)&&fin(b)&&Math.abs(a-b)<=tol*Math.max(1,Math.abs(b))}
""".replace("__LAB__", f"{_S['axes.labelsize']:g}")
    .replace("__TICK__", f"{_S['xtick.labelsize']:g}")
    .replace("__BASE__", f"{_S['font.size']:g}")
    .replace("__LW__", f"{_S['axes.linewidth']:g}")
    .replace("__TL__", f"{_S['xtick.major.size']:g}")
    .replace("__GRID__", _S["grid.color"])
)


def _np():
    import numpy as np

    return np


def _round(value, digits: int):
    np = _np()
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return int(bool(value))
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        v = float(value)
        return None if not math.isfinite(v) else round(v, digits)
    return value


def embed(columns: dict, digits: dict | None = None, default_digits: int = 6) -> dict:
    """Columns as the page embeds them: floats rounded to ``digits[name]`` (default ``default_digits``), NaN -> None,
    booleans -> 0 / 1. The Python twins run on this, never on the full-precision columns."""
    np = _np()
    digits = digits or {}
    return {
        k: [_round(v, digits.get(k, default_digits)) for v in np.asarray(col).tolist()] for k, col in columns.items()
    }


def dumps(obj) -> str:
    """Strict JSON (raises on NaN: embed the data first)."""
    return json.dumps(obj, separators=(",", ":"), allow_nan=False)


def _arr(values):
    np = _np()
    return np.array([np.nan if v is None else v for v in values], dtype=float)


def _common_js() -> str:
    return "const CYC=" + json.dumps(list(CYCLE)) + ";" + COMMON_JS


def _font() -> str:
    return FONT.replace('"', "")


def _e(s) -> str:
    return html.escape(str(s), quote=True)


# ---------------------------------------------------------------------------------------------------------------- switch


def lookup(rows: list[dict], knobs: list[str], state: dict) -> dict | None:
    """The row whose knob columns equal the state (raises on several), or None."""
    hit = [r for r in rows if all(r[k] == state[k] for k in knobs)]
    if len(hit) > 1:
        raise ValueError(f"{len(hit)} rows for {state}")
    return hit[0] if hit else None


SWITCH_JS = r"""<script>(function(){
const ID="__ID__",SPEC=__SPEC__,ROWS=__ROWS__,FONT="__FONT__";__COMMON__
const $=k=>document.getElementById(ID+'-'+k);
function lookup(st){const hit=ROWS.filter(r=>SPEC.knobs.every(k=>r[k.name]===st[k.name]));return hit.length===1?hit[0]:null}
function state(){const s={};SPEC.knobs.forEach(k=>{s[k.name]=$(k.name).value});return s}
function isDefault(st){return SPEC.knobs.every(k=>st[k.name]===SPEC.default[k.name])}
function show(st){const r=lookup(st);let out='';
 if(!r){out='<i>'+SPEC.missing+'</i>'}else{out=SPEC.outputs.map(o=>{const v=r[o.col];if(!fin(v)&&typeof v!=='string')return o.label+': &ndash;';
  if(typeof v==='string')return o.label+': '+v;let t=o.label+' = '+v.toFixed(o.d);(o.err||[]).forEach(e=>{if(fin(r[e]))t+=' &plusmn; '+r[e].toFixed(o.d)});
  return t}).join('; ')}
 $('out').innerHTML=out;const notes=SPEC.knobs.map(k=>(k.notes||{})[st[k.name]]).filter(x=>x);$('note').innerHTML=notes.join(' ');
 let msg='';if(isDefault(st)){const bad=[];for(const c in SPEC.expected){const v=SPEC.expected[c],g=r?r[c]:null;
   if(typeof v==='string'?g!==v:!close(g,v,SPEC.tol))bad.push(c+': explorer '+(g===null||g===undefined?'-':g)+', page '+v)}
  msg=bad.length?'<div class="warn">Default state differs from '+SPEC.source+': '+bad.join('; ')+'</div>':'<div class="ok">Default state reproduces '+SPEC.source+'.</div>'}
 $('check').innerHTML=msg;
 if(SPEC.plot&&window.Plotly){const P=SPEC.plot,same=ROWS.filter(q=>P.fixed.every(k=>q[k]===st[k])&&fin(q[P.y]));
  const lab=same.map(q=>P.label.map(k=>q[k]).join(' / ')),ys=same.map(q=>q[P.y]),es=same.map(q=>fin(q[P.err])?q[P.err]:0);
  const sel=same.map(q=>q===r);const tr=[{x:ys,y:lab,error_x:{type:'data',array:es,visible:true,color:'#555'},mode:'markers',type:'scatter',
   marker:{size:sel.map(s=>s?13:8),color:sel.map(s=>s?CYC[1]:CYC[0])},hovertemplate:'%{y}: %{x:.4f}<extra></extra>'}];
  const ly=layout(P.xlabel,'',{height:Math.max(260,28*same.length+90),margin:{l:230,r:20,t:10,b:60}});ly.yaxis.automargin=true;
  if(fin(P.ref))ly.shapes=[{type:'line',xref:'x',yref:'paper',x0:P.ref,x1:P.ref,y0:0,y1:1,line:{color:'#888',dash:'dot',width:1.5}}];
  Plotly.react(ID+'-plot',tr,ly,{responsive:true,displaylogo:false})}}
function reset(){SPEC.knobs.forEach(k=>{$(k.name).value=SPEC.default[k.name]});show(state())}
window.addEventListener('load',function(){SPEC.knobs.forEach(k=>{$(k.name).onchange=()=>show(state())});$('reset').onclick=reset;reset()});
})();</script>"""


def switch_block(ident: str, spec: dict, rows: list[dict], source_note: str) -> str:
    """Selectors over precomputed rows. ``spec``: knobs [{name, label, options [(value, label)], notes {value: text}}],
    default {name: value}, outputs [{col, label, d (decimals), err [cols]}], expected {col: value} (the numbers the page
    quotes for the default state, read from the table by the caller), tol (relative), source (file the expected
    numbers come from), missing (text when no row matches), plot (optional: {fixed: [knobs held], label: [knobs on
    the axis], y, err, xlabel, ref})."""
    for k in spec["knobs"]:
        if spec["default"][k["name"]] not in [v for v, _ in k["options"]]:
            raise ValueError(f"{ident}: default {k['name']} = {spec['default'][k['name']]!r} is not an option")
    names = [k["name"] for k in spec["knobs"]]
    combos = [tuple(r[n] for n in names) for r in rows]
    if len(combos) != len(set(combos)):
        raise ValueError(f"{ident}: several rows share one knob combination")
    if lookup(rows, names, spec["default"]) is None:
        raise ValueError(f"{ident}: no row for the default state")
    sel = "".join(
        f"<label>{_e(k['label'])} <select id='{ident}-{k['name']}'>"
        + "".join(f"<option value='{_e(v)}'>{_e(lab)}</option>" for v, lab in k["options"])
        + "</select></label>"
        for k in spec["knobs"]
    )
    body = (
        f"<div class='knob'><div class='row'>{sel}<button class='btn' id='{ident}-reset'>reset to fiducial</button></div>"
        f"<div id='{ident}-check'></div><p class='out' id='{ident}-out'></p><p class='hint' id='{ident}-note'></p>"
        + (f"<div id='{ident}-plot'></div>" if spec.get("plot") else "")
        + f"<p class='hint'>Rows embedded at build time from {_e(source_note)}.</p></div>"
    )
    js = (
        SWITCH_JS.replace("__ID__", ident)
        .replace("__SPEC__", dumps(spec))
        .replace("__ROWS__", dumps(rows))
        .replace("__FONT__", _font())
        .replace("__COMMON__", _common_js())
    )
    return body + js


# ------------------------------------------------------------------------------------------------------------- threshold


def threshold_summary(data: dict, state: dict) -> dict:
    """Python twin of the threshold explorer: rows of the subset passing the active requirement toggles (the
    denominator is the subset), N(P > t) among them, the sum of P over them, and the denominator."""
    np = _np()
    p = _arr(data["p"])
    sub = np.ones(len(p), dtype=bool) if state["subset"] == "all" else _arr(data["subsets"][state["subset"]]) == 1
    req = sub.copy()
    for name in state["require"]:
        req &= _arr(data["flags"][name]) == 1
    req &= np.isfinite(p)
    return {"n_den": int(sub.sum()), "n_above": int(np.sum(req & (p > state["t"]))), "sum_p": float(np.sum(p[req]))}


THRESHOLD_JS = r"""<script>(function(){
const ID="__ID__",SPEC=__SPEC__,D=__DATA__,FONT="__FONT__";__COMMON__
const $=k=>document.getElementById(ID+'-'+k);
function summarise(st){const p=D.p,n=p.length;let den=0,above=0,sum=0;const hist=[];
 for(let i=0;i<n;i++){const s=st.subset==='all'||D.subsets[st.subset][i]===1;if(!s)continue;den++;
  let ok=true;st.require.forEach(f=>{if(D.flags[f][i]!==1)ok=false});if(!ok)continue;
  if(fin(p[i])){sum+=p[i];hist.push(p[i]);if(p[i]>st.t)above++}}
 return {n_den:den,n_above:above,sum_p:sum,hist:hist}}
function state(){return {subset:$('subset').value,t:+$('t').value,require:SPEC.flags.filter(f=>$('f-'+f.key).checked).map(f=>f.key)}}
function isDefault(st){return st.subset===SPEC.default.subset&&Math.abs(st.t-SPEC.default.t)<1e-9&&
 st.require.length===SPEC.default.require.length&&SPEC.default.require.every(f=>st.require.includes(f))}
function draw(){const st=state(),o=summarise(st);$('tval').textContent=st.t.toFixed(2);
 $('out').innerHTML=SPEC.labels.above+' (P &gt; '+st.t.toFixed(2)+'): <b>'+o.n_above+'</b>; '+SPEC.labels.sum+': <b>'+o.sum_p.toFixed(1)
  +'</b>; denominator N = '+o.n_den+(st.require.length?' (requirements on: '+st.require.map(f=>SPEC.flags.find(x=>x.key===f).label).join(', ')+')':'');
 let msg='';if(isDefault(st)){const bad=[];for(const k in SPEC.expected){const v=SPEC.expected[k],g=o[k];
   if(!(Number.isInteger(v)&&k!=='sum_p'?g===v:close(g,v,SPEC.tol)))bad.push(k+': explorer '+(fin(g)?(+g).toFixed(4):'-')+', table '+v)}
  msg=bad.length?'<div class="warn">Default state differs from '+SPEC.source+': '+bad.join('; ')+'</div>':'<div class="ok">Default state reproduces '+SPEC.source+'.</div>'}
 $('check').innerHTML=msg;
 if(window.Plotly){const ly=layout(SPEC.xlabel,'objects per bin',{bargap:0.02,yaxis:Object.assign(axis('objects per bin'),{type:'log'}),
   shapes:[{type:'line',xref:'x',yref:'paper',x0:st.t,x1:st.t,y0:0,y1:1,line:{color:'#000',dash:'dot',width:1.5}}]});
  Plotly.react(ID+'-plot',[{x:o.hist,type:'histogram',xbins:{start:0,end:1.0001,size:0.02},marker:{color:CYC[0]},
   hovertemplate:'%{x}<br>%{y}<extra></extra>'}],ly,{responsive:true,displaylogo:false})}}
function reset(){$('subset').value=SPEC.default.subset;$('t').value=SPEC.default.t;
 SPEC.flags.forEach(f=>{$('f-'+f.key).checked=SPEC.default.require.includes(f.key)});draw()}
window.addEventListener('load',function(){['subset','t'].forEach(k=>{$(k).oninput=draw;$(k).onchange=draw});
 SPEC.flags.forEach(f=>{$('f-'+f.key).onchange=draw});$('reset').onclick=reset;reset()});
})();</script>"""


def threshold_block(ident: str, spec: dict, data: dict, source_note: str) -> str:
    """Threshold explorer. ``data``: {"p": [...], "subsets": {key: [0/1]}, "flags": {key: [0/1]}} (embedded form);
    ``spec``: subsets [(key, label)] ("all" first), flags [{key, label}], default {subset, t, require [keys]},
    labels {above, sum}, xlabel, expected {n_den, n_above, sum_p} (read from tables by the caller), tol, source;
    optional t_label (default "threshold $t$") and t_range (min, max, step; default (0.05, 0.95, 0.01))."""
    lo, hi, step = spec.get("t_range", (0.05, 0.95, 0.01))
    subsets = "".join(f"<option value='{_e(k)}'>{_e(lab)}</option>" for k, lab in spec["subsets"])
    flags = "".join(
        f"<label><input type='checkbox' id='{ident}-f-{_e(f['key'])}'> {_e(f['label'])}</label>" for f in spec["flags"]
    )
    body = (
        f"<div class='knob'><div class='row'><label>subset <select id='{ident}-subset'>{subsets}</select></label>"
        f"<label>{spec.get('t_label', 'threshold $t$')} <input type='range' id='{ident}-t' min='{lo:g}' max='{hi:g}' step='{step:g}'> "
        f"<span class='val' id='{ident}-tval'></span></label>{flags}"
        f"<button class='btn' id='{ident}-reset'>reset to fiducial</button></div>"
        f"<div id='{ident}-check'></div><p class='out' id='{ident}-out'></p><div id='{ident}-plot'></div>"
        f"<p class='hint'>Per-object values embedded at build time from {_e(source_note)}.</p></div>"
    )
    js = (
        THRESHOLD_JS.replace("__ID__", ident)
        .replace("__SPEC__", dumps(spec))
        .replace("__DATA__", dumps(data))
        .replace("__FONT__", _font())
        .replace("__COMMON__", _common_js())
    )
    return body + js


# ---------------------------------------------------------------------------------------------------------- distribution


def distribution_summary(data: dict, state: dict) -> dict:
    """Python twin of the distribution explorer: values of the chosen quantity whose S/N column passes the minimum;
    N, median and the 16 / 84 % points (numpy.percentile linear interpolation, as the JavaScript)."""
    np = _np()
    d = data[state["key"]]
    v, s = _arr(d["v"]), _arr(d["snr"])
    keep = np.isfinite(v) & np.isfinite(s) & (s > state["snr_min"])
    out = {"n": int(keep.sum())}
    if keep.any():
        out["median"], out["p16"], out["p84"] = (float(x) for x in np.percentile(v[keep], [50, 16, 84]))
    return out


DISTRIBUTION_JS = r"""<script>(function(){
const ID="__ID__",SPEC=__SPEC__,D=__DATA__,FONT="__FONT__";__COMMON__
const $=k=>document.getElementById(ID+'-'+k);
function q(){return SPEC.quantities.find(x=>x.key===$('key').value)}
function summarise(st){const d=D[st.key],v=[];for(let i=0;i<d.v.length;i++){if(fin(d.v[i])&&fin(d.snr[i])&&d.snr[i]>st.snr_min)v.push(d.v[i])}
 return {n:v.length,median:pct(v,0.5),p16:pct(v,0.16),p84:pct(v,0.84),v:v}}
function state(){return {key:$('key').value,snr_min:+$('snr').value}}
function draw(){const st=state(),Q=q(),o=summarise(st);$('snrval').textContent=st.snr_min.toFixed(0);
 $('out').innerHTML='N = <b>'+o.n+'</b>; median <b>'+(fin(o.median)?o.median.toFixed(Q.d):'&ndash;')+'</b>, 16-84 %: '
  +(fin(o.p16)?o.p16.toFixed(Q.d)+' to '+o.p84.toFixed(Q.d):'&ndash;')+(fin(Q.ref)?'; reference '+Q.ref.toFixed(Q.d)+' ('+Q.cite+')':'');
 $('note').innerHTML=Q.note||'';
 let msg='';if(st.key===SPEC.default.key&&Math.abs(st.snr_min-Q.snr_default)<1e-9&&Q.expected){const bad=[];
  for(const k in Q.expected){const v=Q.expected[k],g=o[k];if(!(k==='n'?g===v:close(g,v,SPEC.tol)))bad.push(k+': explorer '+(fin(g)?g:'-')+', table '+v)}
  msg=bad.length?'<div class="warn">Default state differs from '+Q.source+': '+bad.join('; ')+'</div>':'<div class="ok">Default state reproduces '+Q.source+'.</div>'}
 $('check').innerHTML=msg;
 if(window.Plotly){const sh=[];if(fin(Q.ref))sh.push({type:'line',xref:'x',yref:'paper',x0:Q.ref,x1:Q.ref,y0:0,y1:1,line:{color:'#000',width:1.6}});
  if(fin(o.median))sh.push({type:'line',xref:'x',yref:'paper',x0:o.median,x1:o.median,y0:0,y1:1,line:{color:CYC[1],dash:'dash',width:1.5}});
  const ly=layout(Q.label,'objects per bin',{bargap:0.02,shapes:sh,xaxis:Object.assign(axis(Q.label),{range:Q.range})});
  Plotly.react(ID+'-plot',[{x:o.v,type:'histogram',xbins:{start:Q.range[0],end:Q.range[1],size:Q.bin},marker:{color:CYC[0]},
   hovertemplate:'%{x}<br>%{y}<extra></extra>'}],ly,{responsive:true,displaylogo:false})}}
function reset(){$('key').value=SPEC.default.key;$('snr').value=q().snr_default;draw()}
window.addEventListener('load',function(){$('key').onchange=function(){$('snr').value=q().snr_default;draw()};
 $('snr').oninput=draw;$('snr').onchange=draw;$('reset').onclick=reset;reset()});
})();</script>"""


def distribution_block(ident: str, spec: dict, data: dict, source_note: str) -> str:
    """Distribution explorer. ``data``: {key: {"v": [...], "snr": [...]}} (embedded form); ``spec``: quantities
    [{key, option (selector text), label (axis), d (decimals), range, bin, ref, cite, note, snr_default, expected
    {n, median, p16, p84}, source}], default {key}, snr_label, snr_floor (the lowest S/N of the embedded rows),
    snr_max, tol; optional selector_label (default "ratio")."""
    opts = "".join(f"<option value='{_e(x['key'])}'>{_e(x['option'])}</option>" for x in spec["quantities"])
    body = (
        f"<div class='knob'><div class='row'><label>{_e(spec.get('selector_label', 'ratio'))} <select id='{ident}-key'>{opts}</select></label>"
        f"<label>{_e(spec['snr_label'])} &gt; <input type='range' id='{ident}-snr' min='{spec['snr_floor']:g}' max='{spec['snr_max']}' step='1'> "
        f"<span class='val' id='{ident}-snrval'></span></label>"
        f"<button class='btn' id='{ident}-reset'>reset to fiducial</button></div>"
        f"<div id='{ident}-check'></div><p class='out' id='{ident}-out'></p><p class='hint' id='{ident}-note'></p>"
        f"<div id='{ident}-plot'></div><p class='hint'>Per-object values embedded at build time from {_e(source_note)}.</p></div>"
    )
    js = (
        DISTRIBUTION_JS.replace("__ID__", ident)
        .replace("__SPEC__", dumps(spec))
        .replace("__DATA__", dumps(data))
        .replace("__FONT__", _font())
        .replace("__COMMON__", _common_js())
    )
    return body + js


def head() -> str:
    """Style and Plotly, once per page (pages built with layout.page(plotly=True) need neither)."""
    return STYLE + PLOTLY


# ------------------------------------------------------------------------------------------------- static Plotly


def plotly_axis(title: str = "", **extra) -> dict:
    """A Plotly axis in the figure style: boxed, inward ticks, light grid."""
    ax = dict(
        title=dict(text=title, font=dict(size=_S["axes.labelsize"])),
        ticks="inside",
        mirror="ticks",
        showline=True,
        linecolor="#000",
        linewidth=_S["axes.linewidth"],
        gridcolor=_S["grid.color"],
        zeroline=False,
        tickfont=dict(size=_S["xtick.labelsize"]),
        ticklen=_S["xtick.major.size"],
    )
    ax.update(extra)
    return ax


def plotly_layout(xlabel: str = "", ylabel: str = "", **extra) -> dict:
    """A Plotly layout matching the coruscant figures (font, sizes, colour cycle, white background)."""
    lay = dict(
        font=dict(family=_font(), size=_S["font.size"], color="#000"),
        colorway=list(CYCLE),
        margin=dict(l=70, r=20, t=10, b=60),
        plot_bgcolor="#fff",
        paper_bgcolor="#fff",
        xaxis=plotly_axis(xlabel),
        yaxis=plotly_axis(ylabel),
        height=430,
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, font=dict(size=_S["legend.fontsize"])),
    )
    for k in ("xaxis", "yaxis"):
        if k in extra and isinstance(extra[k], dict):
            lay[k].update(extra.pop(k))
    lay.update(extra)
    return lay


def plotly_figure(ident: str, traces: list[dict], layout: dict | None = None, *, caption: str = "") -> str:
    """A Plotly plot drawn at load (the page needs plotly=True). ``traces`` and ``layout`` as Plotly JSON; NaN must be
    None. A colour bar belongs on every density trace (marker.colorbar / showscale)."""
    lay = layout or plotly_layout()
    cap = f"<figcaption>{caption}</figcaption>" if caption else ""
    return (
        f"<figure class='crs-fig crs-plotly'><div id='{_e(ident)}'></div>{cap}</figure>"
        f"<script>window.addEventListener('load',function(){{Plotly.newPlot('{_e(ident)}',{dumps(traces)},{dumps(lay)},"
        "{responsive:true,displaylogo:false})});</script>"
    )
