"""Analyze only measured records; render English figures and Perfetto traces."""
import argparse
import csv
import html
import json
import math
from pathlib import Path
import re
import statistics as st
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--raw-root',type=Path,required=True)
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
OUT=args.out.resolve(); RAW=args.raw_root.resolve()
FIG=OUT/'figures'; TABLES=OUT/'tables'; TRACES=OUT/'traces'
for directory in [FIG,TABLES,TRACES]:directory.mkdir(parents=True,exist_ok=True)
OUT.mkdir(parents=True,exist_ok=True)
BLUE,TEAL,ORANGE,GREY='#2563eb','#0e938e','#e58b24','#667085'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none',
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.spines.bottom':False,'text.color':'#1d2939','axes.labelcolor':'#475467',
    'axes.titleweight':'bold','axes.titlesize':11})
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n',encoding='utf-8')
def stats(v):
    return {'median':st.median(v),'mean':st.mean(v),'min':min(v),'max':max(v),'values':v}
def title(fig,t,sub):
    fig.text(.06,.965,t,ha='left',va='top',fontsize=18,weight='bold')
    fig.text(.06,.895,sub,ha='left',va='top',fontsize=10,color=GREY)
def grid(ax,axis='y'):ax.grid(axis=axis,alpha=.18);ax.set_axisbelow(True)
def save(fig,name):
    for ext in ['png','svg']:fig.savefig(FIG/f'{name}.{ext}',dpi=175,facecolor='white')
    plt.close(fig)
def pointbars(ax,labels,groups,color,ylabel):
    med=[st.median(g) for g in groups];x=np.arange(len(labels))
    ax.bar(x,med,width=.52,color=color,alpha=.86)
    for i,g in enumerate(groups):
        ax.plot([i,i],[min(g),max(g)],color='#344054',lw=1)
        ax.scatter(np.linspace(i-.065,i+.065,len(g)),g,color='#344054',s=19,zorder=5)
        ax.annotate(f'{med[i]:.2f}',(i,max(g)),xytext=(0,6),textcoords='offset points',ha='center',fontsize=9)
    ax.set_xticks(x,labels);ax.set_ylabel(ylabel);ax.set_ylim(0,max(max(g) for g in groups)*1.23);grid(ax)
def counter(r,key):
    return next(c['value'] for c in r['counters'] if c['event']==key+':u' or c['event'].endswith('/'+key+'/u'))
def ratio(r,a,b):return counter(r,a)/counter(r,b)
def table(path,rows):
    if not rows:return
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def trace_resources(name):
    d=RAW/'phases'/name;w=read(d/'validated.json');rows=list(csv.DictReader((d/'samples.csv').open(encoding='utf-8')))
    threads=read(d/'thread_samples.json')
    origin=threads[0]['monotonic']-threads[0]['t_seconds']
    return w,rows,threads,origin

def utilization_summary(w,rows,origin):
    result={}
    for phase,window in w['phases'].items():
        chosen=[]
        for i,row in enumerate(rows):
            if i==0:continue
            if origin+float(rows[i-1]['t_seconds'])>=window['start_monotonic'] and origin+float(row['t_seconds'])<=window['end_monotonic']:
                chosen.append(row)
        result[phase]={'n_complete_sample_intervals':len(chosen)}
        for key in ['cpu_busy_pct','benchmark_cpu_pct_all_cores','temperature_c','mean_cpu_frequency_ghz',
                    'cpu0_busy_pct','cpu1_busy_pct','cpu2_busy_pct','cpu3_busy_pct']:
            v=[float(r[key]) for r in chosen if r.get(key)]
            result[phase][key]=stats(v) if v else None
    return result

def chrome_resource_trace(w,rows,threads,origin,path):
    events=[]
    def add(name,phase,pid,tid,ts,args=None,**more):
        events.append({'name':name,'ph':phase,'pid':pid,'tid':tid,'ts':ts,**({'args':args} if args is not None else {}),**more})
    add('process_name','M',100001,0,0,{'name':'System CPU utilization'})
    add('process_name','M',100002,0,0,{'name':'Temperature, memory and frequency'})
    add('process_name','M',w['pid'],0,0,{'name':f"Benchmark: {w['threads']} threads, {w['prefill_tokens']} prefill, {w['decode_tokens']} decode"})
    for row in rows:
        ts=float(row['t_seconds'])*1e6
        cpu={f'Core {c}':float(row[f'cpu{c}_busy_pct']) for c in range(4) if row.get(f'cpu{c}_busy_pct')}
        if cpu:add('Per-core CPU (%)','C',100001,0,ts,cpu)
        if row.get('benchmark_cpu_pct_all_cores'):add('Benchmark CPU (%)','C',100001,1,ts,{'percent':float(row['benchmark_cpu_pct_all_cores'])})
        add('CPU temperature (C)','C',100002,0,ts,{'C':float(row['temperature_c'])})
        add('Benchmark RSS (GiB)','C',100002,1,ts,{'GiB':float(row['benchmark_rss_gib'])})
        add('CPU frequency (GHz)','C',100002,2,ts,{'GHz':float(row['mean_cpu_frequency_ghz'])})
    for name,p in w['phases'].items():
        add(name.title(),'X',w['pid'],0,(p['start_monotonic']-origin)*1e6,{},dur=p['wall_seconds']*1e6)
    marker_file=RAW/'phases'/w['name']/'events.json'
    if marker_file.exists():
        marks={e['name']:e for e in read(marker_file)}
        if 'warmup_start' in marks and 'warmup_end' in marks:
            start=marks['warmup_start']['monotonic'];end=marks['warmup_end']['monotonic']
            add('Warm-up','X',w['pid'],0,(start-origin)*1e6,{},dur=(end-start)*1e6)
    named=set()
    for row in threads:
        if row['pid']!=w['pid'] or row['cpu_pct_one_core'] is None:continue
        if row['tid'] not in named:
            add('thread_name','M',w['pid'],row['tid'],0,{'name':f"TID {row['tid']} ({row['comm']})"});named.add(row['tid'])
        add('Thread CPU (% of one core)','C',w['pid'],row['tid'],row['t_seconds']*1e6,{'percent':row['cpu_pct_one_core']})
    dump(path,{'displayTimeUnit':'ms','traceEvents':events,'metadata':{'sampling_seconds':.25,'scope':'own benchmark and device counters','warmup_excluded_from_PMU':True}})

SWITCH=re.compile(r'^\s*\S+\s+(\d+)\s+\[(\d+)\]\s+(\d+\.\d+): PERF_RECORD_SWITCH (IN|OUT)(.*)$')
SAMPLE=re.compile(r'^\s*\S+\s+(\d+)\s+\[(\d+)\]\s+(\d+\.\d+):\s+(\d+) cycles:u:')
def scheduler_and_stacks(w,directory):
    window=w['phases'][w['scope']];start,end=window['start_monotonic'],window['end_monotonic']
    active={};inactive={};segments=[];off=[];stacks=[];current=None
    for line in (directory/'perf_script.txt').open(encoding='utf-8'):
        if line.startswith('\t'):
            if current:
                text=line.strip()
                if ' (' in text:
                    left,dso=text.rsplit(' (',1);fields=left.split(None,1)
                    if len(fields)==2:
                        ip,symbol=fields;dso=Path(dso.rstrip(')')).name
                        current['frames'].append((dso+'!'+('0x'+ip if symbol=='[unknown]' else symbol)))
            continue
        m=SWITCH.match(line)
        if m:
            tid,cpu,when,direction,tail=m.groups();tid,cpu,when=int(tid),int(cpu),float(when)
            if direction=='IN':
                if tid in inactive:
                    previous=inactive.pop(tid);left,right=max(previous[0],start),min(when,end)
                    if right>left:off.append({'tid':tid,'start':left,'end':right,'preempted':previous[1]})
                active[tid]=(when,cpu)
            else:
                if tid in active:
                    previous=active.pop(tid);left,right=max(previous[0],start),min(when,end)
                    if right>left:segments.append({'tid':tid,'cpu':previous[1],'start':left,'end':right})
                inactive[tid]=(when,'preempt' in tail)
            continue
        m=SAMPLE.match(line)
        if m:
            if current:stacks.append(current)
            tid,cpu,when,period=m.groups()
            current={'tid':int(tid),'cpu':int(cpu),'time':float(when),'period':int(period),'frames':[]} if start<=float(when)<=end else None
        elif not line.strip() and current:
            stacks.append(current);current=None
    if current:stacks.append(current)
    cycle_by_tid={}
    for sample in stacks:cycle_by_tid[sample['tid']]=cycle_by_tid.get(sample['tid'],0)+sample['period']
    cycle_total=sum(cycle_by_tid.values())
    # Threads destroyed during warm-up can have an IN record without a final
    # OUT when their inherited event fd closes. Never extrapolate those threads
    # into the measured phase. Select active workers using measured cycle weight.
    measured_tids={tid for tid,weight in cycle_by_tid.items() if weight/cycle_total>=.01}
    segments=[s for s in segments if s['tid'] in measured_tids]
    off=[s for s in off if s['tid'] in measured_tids]
    for tid,(when,cpu) in active.items():
        if tid not in measured_tids:continue
        left,right=max(when,start),end
        if right>left:segments.append({'tid':tid,'cpu':cpu,'start':left,'end':right})
    by_thread={}
    for s in segments:by_thread[s['tid']]=by_thread.get(s['tid'],0)+s['end']-s['start']
    top=sorted(by_thread,key=by_thread.get,reverse=True)[:4]
    assert sum(by_thread.values())/(end-start)<=4.05, 'Impossible scheduler occupancy: inspect task lifecycle records'
    scheduling={'phase_wall_seconds':end-start,'selected_worker_on_cpu_seconds':sum(by_thread.values()),
       'mean_scheduled_cores':sum(by_thread.values())/(end-start),
       'selected_worker_cycle_coverage_pct':100*sum(cycle_by_tid[tid] for tid in measured_tids)/cycle_total,
       'top_thread_on_cpu_seconds':{str(tid):by_thread[tid] for tid in top},
       'top_threads_preempted_off_cpu_seconds':sum(s['end']-s['start'] for s in off if s['tid'] in top and s['preempted']),
       'top_threads_blocked_off_cpu_seconds':sum(s['end']-s['start'] for s in off if s['tid'] in top and not s['preempted']),
       'scope_note':'Own inherited tasks with at least 1% of measured cycle-period weight; warm-up-only threads excluded. On-CPU includes kernel time. Last observed IN is clipped at phase end.'}
    events=[{'name':'process_name','ph':'M','pid':w['pid'],'tid':0,'args':{'name':'Native decode scheduling'}}]
    for tid in by_thread:events.append({'name':'thread_name','ph':'M','pid':w['pid'],'tid':tid,'args':{'name':f'TID {tid}'}})
    for s in segments:events.append({'name':f"On CPU {s['cpu']}",'ph':'X','pid':w['pid'],'tid':s['tid'],
        'ts':(s['start']-start)*1e6,'dur':(s['end']-s['start'])*1e6,'args':{'cpu':s['cpu']}})
    dump(TRACES/'CPU_Scheduler_Trace.json',{'displayTimeUnit':'ms','traceEvents':events})
    fig,ax=plt.subplots(figsize=(11.3,3.3));fig.subplots_adjust(left=.12,right=.95,top=.69,bottom=.19)
    title(fig,'Decode | Native Thread Scheduling','Actual perf switch records / top 4 active threads / colors indicate CPU core')
    palette=[BLUE,TEAL,ORANGE,'#9467bd']
    fig.legend(handles=[plt.Line2D([0],[0],color=c,lw=5,label=f'CPU {i}') for i,c in enumerate(palette)],
               loc='upper right',bbox_to_anchor=(.96,.80),frameon=False,ncol=4,fontsize=8)
    for i,tid in enumerate(top):
        for cpu in range(4):
            spans=[(s['start']-start,s['end']-s['start']) for s in segments if s['tid']==tid and s['cpu']==cpu]
            ax.broken_barh(spans,(i-.32,.64),facecolors=palette[cpu])
    ax.set_yticks(range(len(top)),[f'TID {tid}' for tid in top]);ax.set_xlim(0,end-start);ax.set_xlabel('Decode time (s)')
    grid(ax,'x');save(fig,'cpu_scheduler')
    flamegraph(stacks,FIG/'decode_flamegraph.svg')
    return scheduling

def flamegraph(stacks,path):
    tree={'name':'all sampled cycles','value':0,'children':{}}
    for sample in stacks:
        if not sample['frames']:continue
        node=tree;weight=sample['period'];node['value']+=weight
        for name in sample['frames'][::-1]:
            node=node['children'].setdefault(name,{'name':name,'value':0,'children':{}});node['value']+=weight
    if tree['value']==0:return
    def depth(n):return 1+max([depth(c) for c in n['children'].values()] or [0])
    width=1500;bar=20;height=depth(tree)*bar+100;items=[]
    def render(node,x,y,w):
        if w<.4:return
        value=100*node['value']/tree['value'];hue=25+(sum(map(ord,node['name']))%35)
        label=node['name'].split('!',1)[-1];label=label.split('(')[0]
        tip=html.escape(node['name']+f" | {value:.4f}% of captured period weight")
        items.append(f'<g><title>{tip}</title><rect x="{x:.3f}" y="{y}" width="{max(.1,w-.25):.3f}" height="19" fill="hsl({hue},80%,65%)"/>')
        if w>55:
            text=html.escape(label[:int(w/7)-1]);items.append(f'<text x="{x+3:.2f}" y="{y+14}" font-size="11">{text}</text>')
        items.append('</g>');offset=x
        for child in sorted(node['children'].values(),key=lambda c:c['value'],reverse=True):
            child_width=w*child['value']/node['value'];render(child,offset,y-bar,child_width);offset+=child_width
    render(tree,5,height-40,width-10)
    path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}"><rect width="100%" height="100%" fill="white"/><g font-family="Arial" fill="#1d2939"><text x="12" y="23" font-size="19">Decode CPU stack profile</text><text x="12" y="45" font-size="12">Cycle-period weighted; hover for full names. Unresolved leaves retain addresses. Raw perf.data is included.</text>'+''.join(items)+'</g></svg>',encoding='utf-8')

def main():
    timing=read(RAW/'timing_results.json');phases=read(RAW/'phase_results.json');env=read(RAW/'environment.json')
    assert len(timing)==24 and len(phases)==30
    grouped={}
    for r in timing:grouped.setdefault((r['threads'],r['prefill'],r['decode']),[]).append(r)
    assert len(grouped)==8 and all(len(v)==3 for v in grouped.values())
    result={'environment':{'model_sha256':env['model_sha256'],'native_library_sha256':env['native_library_sha256'],
             'version':env['litert_lm_version']},'timing':{},'pmu':{},'utilization':{},'hotspots':{}}
    flat=[]
    for config,rows in grouped.items():
        key='t%d_p%d_d%d'%config
        result['timing'][key]={k:stats([r[k] for r in rows]) for k in ['prefill_tokens_per_s','decode_tokens_per_s','ttft_seconds','init_seconds']}
        flat.append({'configuration':key,'threads':config[0],'prefill_tokens':config[1],'decode_tokens':config[2],
            **{k:result['timing'][key][k]['median'] for k in result['timing'][key]}})
    table(TABLES/'timing_summary.csv',flat)
    fig,axes=plt.subplots(1,2,figsize=(11.3,4.2));fig.subplots_adjust(left=.075,right=.96,top=.73,bottom=.16,wspace=.28)
    title(fig,'CPU Thread Scaling','128 input + 64 output tokens / 3 repeats / counters off; 1 s telemetry')
    for ax,metric,color,label in [(axes[0],'prefill_tokens_per_s',BLUE,'Prefill tokens/s'),(axes[1],'decode_tokens_per_s',TEAL,'Decode tokens/s')]:
        pointbars(ax,[str(n) for n in [1,2,3,4]],[[r[metric] for r in grouped[n,128,64]] for n in [1,2,3,4]],color,label)
        ax.set_xlabel('CPU threads')
    fig.text(.06,.035,'Bars = median; dots = runs; lines = observed range. Same model, context 4096, disk cache, speculative decoding off.',fontsize=8.5,color=GREY)
    save(fig,'thread_scaling')
    confirmation=read(RAW/'confirmation_results.json')
    assert len(confirmation)==6
    result['confirmation']={}
    for n in [3,4]:
        selected=[r for r in confirmation if r['threads']==n];assert len(selected)==3
        result['confirmation'][str(n)]={'total':stats([r['inference_wall_seconds'] for r in selected]),
            **{p:stats([r['phases'][p]['wall_seconds'] for r in selected]) for p in ['prefill','decode']}}
    result['confirmation']['median_latency_reduction_pct']=100*(1-result['confirmation']['3']['total']['median']/result['confirmation']['4']['total']['median'])
    fig,axes=plt.subplots(1,2,figsize=(11.3,4.2));fig.subplots_adjust(left=.08,right=.96,top=.73,bottom=.17,wspace=.28)
    title(fig,'Thread Choice | First Token vs Full Inference','128 input + 64 output tokens / 3 repeats / separate native timing and API confirmation')
    pointbars(axes[0],['3 threads','4 threads'],[[r['ttft_seconds'] for r in grouped[n,128,64]] for n in [3,4]],BLUE,'Time to first token (s)')
    pointbars(axes[1],['3 threads','4 threads'],[result['confirmation'][str(n)]['total']['values'] for n in [3,4]],TEAL,'Measured prefill + decode (s)')
    fig.text(.06,.025,'Total inference excludes engine initialization and warm-up; computed from non-overlapping API phase wall times.',fontsize=8.5,color=GREY)
    save(fig,'thread_latency_confirmation')
    fig,axes=plt.subplots(1,2,figsize=(11.3,4.2));fig.subplots_adjust(left=.08,right=.96,top=.73,bottom=.17,wspace=.25)
    title(fig,'Workload Size & Latency','4 CPU threads / change one parameter at a time / 3 repeats')
    pointbars(axes[0],[str(n) for n in [128,512,1024]],[[r['ttft_seconds'] for r in grouped[4,n,64]] for n in [128,512,1024]],BLUE,'Time to first token (s)')
    axes[0].set_xlabel('Input tokens (output = 64)')
    pointbars(axes[1],[str(n) for n in [16,64,128]],[[r['decode_tokens_per_s'] for r in grouped[4,128,n]] for n in [16,64,128]],TEAL,'Decode tokens/s')
    axes[1].set_xlabel('Output tokens (input = 128)');save(fig,'workload_scaling')
    pmu=[]
    for scope in ['prefill','decode']:
        for kind in ['pipeline','cache','llc']:
            group=[r for r in phases if r['kind']=='stat' and r['scope']==scope and r['threads']==4 and r['counter_set']==kind]
            assert len(group)==3
            derived={'ipc':[ratio(r,'instructions','cycles') for r in group]}
            if kind=='pipeline':derived.update(backend_stall_pct=[100*ratio(r,'stall_backend','cycles') for r in group],frontend_stall_pct=[100*ratio(r,'stall_frontend','cycles') for r in group])
            if kind=='cache':derived.update(l1_refill_pct=[100*ratio(r,'l1d_cache_refill','l1d_cache') for r in group],l2_refill_pct=[100*ratio(r,'l2d_cache_refill','l2d_cache') for r in group])
            if kind=='llc':derived.update(ll_read_miss_pct=[100*ratio(r,'ll_cache_miss_rd','ll_cache_rd') for r in group],
                l3_refill_gb_per_s_proxy=[counter(r,'l3d_cache_refill')*64/r['phases'][scope]['wall_seconds']/1e9 for r in group])
            result['pmu'][scope+'_'+kind]={k:stats(v) for k,v in derived.items()}
            pmu.extend({'phase':scope,'counter_set':kind,'metric':k,**{q:stats(v)[q] for q in ['median','min','max']}} for k,v in derived.items())
    table(TABLES/'pmu_summary.csv',pmu)
    single=[r for r in phases if r['name'].startswith('pipeline_decode_t1_')]
    assert len(single)==3
    result['pmu']['decode_pipeline_t1']={
        'ipc':stats([ratio(r,'instructions','cycles') for r in single]),
        'backend_stall_pct':stats([100*ratio(r,'stall_backend','cycles') for r in single])}
    fig,axes=plt.subplots(2,2,figsize=(11.3,6.6));fig.subplots_adjust(left=.08,right=.95,top=.77,bottom=.13,wspace=.25,hspace=.43)
    title(fig,'Prefill vs Decode | CPU Diagnostics','4 threads / 3 repeats per phase and counter set / all events running 100%')
    panels=[('pipeline','ipc',BLUE,'Instructions / cycle','Instructions per cycle'),
        ('pipeline','backend_stall_pct',ORANGE,'Stall events / cycles (%)','Backend stall indicator'),
        ('cache','l2_refill_pct',ORANGE,'Refill / access (%)','L2 unified cache refill ratio'),
        ('llc','ll_read_miss_pct',ORANGE,'Miss / read events (%)','Last-level cache read miss ratio')]
    for ax,(kind,metric,color,label,head) in zip(axes.flat,panels):
        pointbars(ax,['Prefill','Decode'],[result['pmu'][p+'_'+kind][metric]['values'] for p in ['prefill','decode']],color,label);ax.set_title(head,loc='left')
    fig.text(.06,.025,'User-mode PMU events. Backend stalls do not isolate memory waits; cache events are not total DRAM bandwidth.',fontsize=8.5,color=GREY)
    save(fig,'phase_diagnostics')
    loops=[('Unpack + dot A',0x7463dc8,0x7463e74),('Unpack + dot B',0x742f360,0x742f3cc),('Unpack + dot C',0x7429c20,0x7429c84)]
    for scope in ['prefill','decode']:
        group=[r for r in phases if r['kind']=='sample' and r['scope']==scope];assert len(group)==3
        values={k:[] for k in [x[0] for x in loops]+['memcpy','Other code']}
        lost=0;total_samples=0
        for r in group:
            entries=read(RAW/'phases'/r['name']/'hotspots.json');period=sum(e['period'] for e in entries)
            total_samples+=sum(e['samples'] for e in entries);lost+=r['lost_samples'];running=0
            for name,begin,end in loops:
                share=sum(e['period'] for e in entries if e['dso']=='liblitert-lm.so' and e['symbol'].startswith('0x') and begin<=int(e['symbol'],16)<end)/period*100
                values[name].append(share);running+=share
            share=sum(e['period'] for e in entries if e['symbol']=='memcpy')/period*100;values['memcpy'].append(share);running+=share
            values['Other code'].append(100-running)
        result['hotspots'][scope]={'groups':{k:stats(v) for k,v in values.items()},'samples':total_samples,'lost_samples':lost}
    groups=result['hotspots']['decode']['groups'];labels=list(groups);means=[groups[k]['mean'] for k in labels]
    fig,ax=plt.subplots(figsize=(9.4,4.3));fig.subplots_adjust(left=.19,right=.95,top=.70,bottom=.20)
    combined=sum(groups[k]['mean'] for k in ['Unpack + dot A','Unpack + dot B','Unpack + dot C'])
    title(fig,'Decode | CPU Cycle Hotspots',f'Unpack + dot windows: {combined:.1f}% combined / 3 repeats / lines = observed range')
    ax.barh(np.arange(len(labels)),means,color=[BLUE,BLUE,BLUE,TEAL,GREY],height=.62)
    for i,(name,mean) in enumerate(zip(labels,means)):
        ax.plot([groups[name]['min'],groups[name]['max']],[i,i],color='#344054',lw=1.2)
        ax.text(groups[name]['max']+.6,i,f'{mean:.1f}%',va='center',fontsize=10)
    ax.set_yticks(np.arange(len(labels)),labels);ax.invert_yaxis();ax.set_xlim(0,42);ax.set_xlabel('Sampled user cycles (%)');grid(ax,'x')
    fig.text(.06,.075,'Exclusive, cycle-period weighted samples. A/B/C are verified assembly windows, not whole functions.',fontsize=8.5,color=GREY)
    fig.text(.06,.025,'The same A/B/C windows had no prefill samples. Exact hidden kernel names require matching debug symbols.',fontsize=8.5,color=GREY)
    save(fig,'phase_hotspots')
    for name in ['trace_t1_p128','trace_t4_p128','trace_t4_p1024']:
        w,rows,threads,origin=trace_resources(name);result['utilization'][name]=utilization_summary(w,rows,origin)
        if name!='trace_t4_p128':continue
        chrome_resource_trace(w,rows,threads,origin,TRACES/'CPU_Utilization_Trace.json')
        t=np.array([float(r['t_seconds']) for r in rows]);cpu=np.array([float(r['benchmark_cpu_pct_all_cores']) if r.get('benchmark_cpu_pct_all_cores') else np.nan for r in rows])
        fig,axes=plt.subplots(4,1,figsize=(11.3,7.4),sharex=True,gridspec_kw={'height_ratios':[2,1,1.2,1.5]})
        fig.subplots_adjust(left=.08,right=.9,top=.81,bottom=.10,hspace=.25)
        title(fig,'CPU Utilization | Exact Inference Phases','4 threads / 128 input + 64 output tokens / 0.25 s snapshots')
        for ax in [axes[0],axes[2],axes[3]]:
            for phase,color in [('prefill',BLUE),('decode',TEAL)]:
                p=w['phases'][phase];ax.axvspan(p['start_monotonic']-origin,p['end_monotonic']-origin,color=color,alpha=.10)
            grid(ax)
        axes[0].plot(t,cpu,color=BLUE,lw=1.4,label='Benchmark')
        axes[0].plot(t,[float(r['cpu_busy_pct']) if r.get('cpu_busy_pct') else np.nan for r in rows],color=GREY,lw=1,alpha=.7,label='Device')
        axes[0].set_ylim(0,108);axes[0].set_ylabel('CPU (%)');axes[0].legend(loc='lower left',ncol=2,frameon=False,fontsize=9)
        for phase in ['prefill','decode']:
            p=w['phases'][phase];axes[0].text((p['start_monotonic']+p['end_monotonic'])/2-origin,103,phase.title(),ha='center',fontsize=9)
        matrix=np.array([[float(r[f'cpu{c}_busy_pct']) if r.get(f'cpu{c}_busy_pct') else np.nan for r in rows] for c in range(4)])
        mesh=axes[1].imshow(matrix,aspect='auto',interpolation='nearest',cmap='viridis',vmin=0,vmax=100,extent=(t[0],t[-1],3.5,-.5))
        axes[1].set_yticks(range(4),[f'Core {c}' for c in range(4)],fontsize=8)
        box=axes[1].get_position();cb=fig.add_axes([.92,box.y0,.012,box.height])
        fig.colorbar(mesh,cax=cb,ticks=[0,100],label='Core %')
        axes[2].plot(t,[float(r['benchmark_rss_gib']) for r in rows],color=TEAL,lw=1.4,label='Benchmark RSS')
        axes[2].plot(t,[float(r['system_available_gib']) for r in rows],color=GREY,lw=1,label='Available RAM')
        axes[2].set_ylabel('Memory (GiB)');axes[2].set_ylim(bottom=0);axes[2].legend(loc='lower left',ncol=2,frameon=False,fontsize=8)
        axes[3].plot(t,[float(r['temperature_c']) for r in rows],color=ORANGE,lw=1.4,label='Temperature')
        axes[3].set_ylabel('Temperature (C)');axes[3].set_ylim(25,75);axes[3].set_xlabel('Time since trace start (s)')
        freq=axes[3].twinx();freq.plot(t,[float(r['mean_cpu_frequency_ghz']) for r in rows],color=GREY,ls='--',lw=1)
        freq.set_ylim(1.3,2.6);freq.set_ylabel('CPU GHz',color=GREY)
        axes[0].set_xlim(t[0],t[-1]);fig.text(.06,.025,'Top CPU: 100% = all 4 cores; heatmap: per-core %. Early activity is warm-up; shaded spans are measured API calls.',fontsize=8.5,color=GREY)
        save(fig,'cpu_utilization')
    chosen=next(r for r in phases if r['name']=='sample_decode_1')
    result['scheduler']=scheduler_and_stacks(chosen,RAW/'phases'/chosen['name'])
    bw=read(RAW/'bandwidth_results.json');result['bandwidth']={}
    fig,ax=plt.subplots(figsize=(9.4,4));fig.subplots_adjust(left=.09,right=.95,top=.73,bottom=.17)
    title(fig,'Memory Bandwidth Scaling','STREAM-style diagnostic / 384 MiB arrays / 8 measured passes after warm-up')
    for kind,color in [('read',BLUE),('copy',TEAL),('triad',ORANGE)]:
        med=[]
        for n in [1,2,3,4]:
            v=[r['gb_per_s'] for r in bw if r['kind']==kind and r['threads']==n];assert len(v)==8
            result['bandwidth'][f'{kind}_t{n}']=stats(v);med.append(st.median(v))
            ax.plot([n,n],[min(v),max(v)],color=color,alpha=.5)
        ax.plot([1,2,3,4],med,'o-',label=kind.title(),color=color)
    ax.set_xticks([1,2,3,4]);ax.set_xlabel('CPU threads');ax.set_ylabel('Effective bandwidth (GB/s)');grid(ax);ax.legend(frameon=False,ncol=3)
    fig.text(.06,.025,'Algorithmic bytes / elapsed time; includes different read/write patterns. This is not measured model DRAM traffic.',fontsize=8.5,color=GREY)
    save(fig,'memory_bandwidth')
    result['preservation']=read(RAW/'preservation.json')
    all_monitor_dirs=[RAW/'timing'/r['name'] for r in timing]+[RAW/'phases'/r['name'] for r in phases+confirmation]
    quality={'monitor_runs':len(all_monitor_dirs),'temperature_peak_c':0.,'rss_peak_gib':0.,
             'minimum_available_gib':float('inf'),'nonzero_throttle_flags':[],
             'timed_nonbenchmark_cpu_residual_pct':[],'sampler_cpu_pct_all_cores':[]}
    for d in all_monitor_dirs:
        mon=read(d/'monitor.json');assert mon['returncode']==0 and not mon['errors']
        samples=list(csv.DictReader((d/'samples.csv').open(encoding='utf-8')))
        quality['temperature_peak_c']=max(quality['temperature_peak_c'],max(float(r['temperature_c']) for r in samples))
        quality['rss_peak_gib']=max(quality['rss_peak_gib'],max(float(r['benchmark_rss_gib']) for r in samples))
        quality['minimum_available_gib']=min(quality['minimum_available_gib'],min(float(r['system_available_gib']) for r in samples))
        for side in ['before','after']:
            if mon[side]['throttled']!='throttled=0x0':quality['nonzero_throttle_flags'].append({'run':d.name,'side':side,'value':mon[side]['throttled']})
        residual=[float(r['cpu_busy_pct'])-float(r['benchmark_cpu_pct_all_cores']) for r in samples
                  if r['phase']=='timed' and r.get('cpu_busy_pct') and r.get('benchmark_cpu_pct_all_cores')]
        if residual:quality['timed_nonbenchmark_cpu_residual_pct'].append({'name':d.name,'mean':st.mean(residual)})
        duration=float(samples[-1]['t_seconds'])-float(samples[0]['t_seconds'])
        quality['sampler_cpu_pct_all_cores'].append(100*mon['sampler_cpu_seconds']/duration/4)
    quality['residual_note']='Device minus benchmark utilization includes collector, kernel activity, other tasks and sampling skew; it is not a measured teammate-process percentage.'
    result['quality']=quality
    dump(OUT/'analysis.json',result)
    print('Analysis and English figures saved to '+str(OUT))
if __name__=='__main__':main()
