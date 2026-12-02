/* coruscant.pages runtime: tabs (synced by group, kept in the URL), folds and tabs opened by anchors, table of
   contents with the current section marked, sortable tables, figure zoom, schematic details, back-to-top.
   Plain ES5, no dependencies; every feature is inert when its markup is absent. */
(function(){
'use strict';
function all(sel,root){return Array.prototype.slice.call((root||document).querySelectorAll(sel))}
function kids(el,cls){return Array.prototype.filter.call(el.children,function(c){return c.classList.contains(cls)})}

/* ---- tabs: <div class="tabs" data-group data-label data-default><div class="tabpane" data-tab data-title> */
function showTab(group,key,remember){var hit=false;
 all('.tabs').forEach(function(t){if(t.getAttribute('data-group')!==group)return;var panes=kids(t,'tabpane');
  if(!panes.some(function(p){return p.getAttribute('data-tab')===key}))return;hit=true;
  panes.forEach(function(p){p.hidden=p.getAttribute('data-tab')!==key});
  kids(t,'tabbar').forEach(function(bar){all('button',bar).forEach(function(b){
   var on=b.getAttribute('data-tab')===key;b.classList.toggle('on',on);b.setAttribute('aria-selected',on?'true':'false')})})});
 if(hit&&remember&&window.history&&window.URLSearchParams){var u=new URLSearchParams(location.search);u.set(group,key);
  history.replaceState(null,'','?'+u.toString()+location.hash)}
 if(hit){try{window.dispatchEvent(new Event('resize'))}catch(e){}}  /* Plotly redraws plots of revealed panes */
 return hit}
function initTabs(){var u=window.URLSearchParams?new URLSearchParams(location.search):null;
 all('.tabs').forEach(function(t){if(kids(t,'tabbar').length)return;var panes=kids(t,'tabpane');if(!panes.length)return;
  var bar=document.createElement('div');bar.className='tabbar';bar.setAttribute('role','tablist');
  var lab=t.getAttribute('data-label');if(lab){var s=document.createElement('span');s.className='lab';s.textContent=lab;bar.appendChild(s)}
  panes.forEach(function(p){var b=document.createElement('button');b.type='button';b.className='btn';b.setAttribute('role','tab');
   b.setAttribute('data-tab',p.getAttribute('data-tab'));b.innerHTML=p.getAttribute('data-title')||p.getAttribute('data-tab');
   b.addEventListener('click',function(){showTab(t.getAttribute('data-group'),p.getAttribute('data-tab'),true)});bar.appendChild(b)});
  t.insertBefore(bar,t.firstChild)});
 var groups={};all('.tabs').forEach(function(t){var g=t.getAttribute('data-group');if(!(g in groups)){
  var first=kids(t,'tabpane')[0];groups[g]=t.getAttribute('data-default')||(first&&first.getAttribute('data-tab'))}});
 Object.keys(groups).forEach(function(g){var want=u&&u.get(g);if(!(want&&showTab(g,want,false)))showTab(g,groups[g],false)})}

/* ---- anchors: a link to an id inside a fold or a hidden tab opens it */
function reveal(){var h=decodeURIComponent(location.hash.slice(1));if(!h)return;var e=document.getElementById(h);if(!e)return;
 for(var d=e;d&&d!==document.body;d=d.parentElement){
  if(d.tagName==='DETAILS')d.open=true;
  if(d.classList&&d.classList.contains('tabpane')&&d.hidden){var t=d.parentElement;showTab(t.getAttribute('data-group'),d.getAttribute('data-tab'),false)}}
 setTimeout(function(){e.scrollIntoView()},0)}

/* ---- table of contents from the h2 headings of main */
function slug(s){return s.toLowerCase().replace(/<[^>]+>/g,'').replace(/[^a-z0-9]+/g,'-').replace(/^-|-$/g,'')||'s'}
function initToc(){var nav=document.querySelector('.crs-toc[data-auto]');if(!nav)return;
 var hs=all('main h2').filter(function(h){return !h.closest('.tabpane,details,.card,.knob,.xpl')});
 if(hs.length<2)return;var seen={};
 var t=document.createElement('div');t.className='ttl';t.textContent='On this page';nav.appendChild(t);
 var links=hs.map(function(h){if(!h.id){var s=slug(h.textContent),k=s,i=2;while(seen[k]||document.getElementById(k))k=s+'-'+(i++);h.id=k}seen[h.id]=1;
  var a=document.createElement('a');a.href='#'+h.id;a.textContent=h.textContent.replace(/\s+/g,' ').trim();nav.appendChild(a);return a});
 function mark(){var y=window.scrollY+window.innerHeight*0.25,cur=0;hs.forEach(function(h,i){if(h.getBoundingClientRect().top+window.scrollY<=y)cur=i});
  links.forEach(function(a,i){a.classList.toggle('on',i===cur)})}
 window.addEventListener('scroll',mark,{passive:true});mark()}

/* ---- sortable tables: click a header; numbers by data-v, else text */
function initSort(){all('table.sortable').forEach(function(tb){var ths=all('thead th',tb);
 ths.forEach(function(th,col){th.addEventListener('click',function(){var body=tb.tBodies[0];if(!body)return;
  var dir=th.classList.contains('asc')?-1:1;ths.forEach(function(x){x.classList.remove('asc','desc')});th.classList.add(dir>0?'asc':'desc');
  var rows=Array.prototype.slice.call(body.rows);
  function key(r){var c=r.cells[col];if(!c)return '';var v=c.getAttribute('data-v');if(v!==null)return parseFloat(v);
   var x=parseFloat(c.textContent.replace(/[, ]/g,''));return isNaN(x)?c.textContent.trim().toLowerCase():x}
  rows.sort(function(a,b){var x=key(a),y=key(b);if(typeof x==='number'&&typeof y==='number')return dir*(x-y);
   if(typeof x==='number')return -1;if(typeof y==='number')return 1;return dir*(x<y?-1:x>y?1:0)});
  rows.forEach(function(r){body.appendChild(r)})})})})}

/* ---- figure zoom */
function initZoom(){document.addEventListener('click',function(ev){var img=ev.target;
 if(!img||img.tagName!=='IMG'||!img.closest('figure')||img.closest('a'))return;
 var box=document.createElement('div');box.className='crs-lb';var big=document.createElement('img');big.src=img.currentSrc||img.src;big.alt=img.alt;
 box.appendChild(big);function close(){box.remove();document.removeEventListener('keydown',esc)}function esc(e){if(e.key==='Escape')close()}
 box.addEventListener('click',close);document.addEventListener('keydown',esc);document.body.appendChild(box)})}

/* ---- schematics: clicking a box shows its detail */
function initFlow(){all('.crs-flow').forEach(function(f){var boxes=all('.box',f),ds=all('.crs-flow-d',f);
 boxes.forEach(function(b){b.addEventListener('click',function(){var i=b.getAttribute('data-i'),open=!b.classList.contains('on');
  boxes.forEach(function(x){x.classList.toggle('on',open&&x===b)});ds.forEach(function(d){d.hidden=!(open&&d.getAttribute('data-i')===i)})})})})}

/* ---- back to top */
function initTop(){var a=document.querySelector('.crs-totop');if(!a)return;
 function f(){a.classList.toggle('show',window.scrollY>700)}window.addEventListener('scroll',f,{passive:true});f()}

function init(){initTabs();initToc();initSort();initZoom();initFlow();initTop();reveal()}
window.addEventListener('hashchange',reveal);
if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',init);else init();
window.coruscant={showTab:showTab,typeset:function(el){if(window.MathJax&&MathJax.typesetPromise)return MathJax.typesetPromise(el?[el]:undefined)}};
})();
