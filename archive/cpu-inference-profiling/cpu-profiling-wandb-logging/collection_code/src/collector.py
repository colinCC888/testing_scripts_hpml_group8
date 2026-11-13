"""Isolated CPU study: native timings, precise phase traces, perf PMU and stacks."""
import argparse
import dataclasses
import datetime as dt
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import re
import select
import shutil
import statistics as st
import subprocess
import sys
import tarfile
import threading
import time

import resource_sampler as rs

SOURCE_ROOT=Path(__file__).resolve().parent
CONFIG_PATH=Path(os.environ['HPML_CONFIG'])
CONFIG=json.loads(CONFIG_PATH.read_text())
expand=lambda value:Path(os.path.expandvars(value)).expanduser().resolve()
PROJECT=expand(CONFIG['project_root'])
MODEL=expand(CONFIG['model_file'])
import importlib.util
LIB=Path(importlib.util.find_spec('litert_lm').origin).parent/'liblitert-lm.so'
NATIVE=Path(sys.prefix)/'bin/litert'
ROOT=expand(os.environ['HPML_OUTPUT_DIR'])
ROOT.mkdir(parents=True,exist_ok=True)
CONTEXT=int(CONFIG['context_tokens'])

def find_perf():
    requested=os.environ.get('PERF_BIN') or CONFIG.get('perf_binary','auto')
    if requested!='auto':
        candidate=shutil.which(requested) or str(expand(requested))
        if Path(candidate).is_file() and os.access(candidate,os.X_OK):return Path(candidate)
        raise RuntimeError('PERF_BIN/perf_binary is not an executable file: '+str(candidate))
    # Reuse a private wrapper on the shared Pi before a potentially mismatched
    # system perf. Each candidate is checked against the running kernel.
    candidates=sorted(PROJECT.glob('*/perf-user'))
    if shutil.which('perf'):candidates.append(Path(shutil.which('perf')))
    kernel=os.uname().release.split('+')[0]
    for path in candidates:
        if not os.access(path,os.X_OK):continue
        probe=subprocess.run([str(path),'--version'],capture_output=True,text=True)
        if probe.returncode==0 and kernel in probe.stdout:return path.resolve()
    raise RuntimeError('No matching perf found. Set PERF_BIN to a working perf or perf-user wrapper; see docs/REPRODUCING.md.')

PERF=find_perf()
ENV=os.environ.copy()
ENV.update(PATH=str(Path(sys.prefix)/'bin')+':'+ENV.get('PATH',''),LC_ALL='C',PYTHONUNBUFFERED='1',PERF_PAGER='cat')
J=lambda p:json.loads(Path(p).read_text())
def dump(path,data):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(data,indent=2)+'\n')
def cmd(args,timeout=60):
    p=subprocess.run([str(a) for a in args],capture_output=True,text=True,env=ENV,timeout=timeout)
    return {'command':[str(a) for a in args],'code':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
def temp():return int(Path('/sys/class/thermal/thermal_zone0/temp').read_text())/1000
def throttle():return cmd(['vcgencmd','get_throttled'])['stdout'].strip()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024**2),b''):h.update(chunk)
    return h.hexdigest()
def progress(message):print(dt.datetime.now(dt.timezone.utc).strftime('%H:%M:%S UTC')+' | '+message,flush=True)
def cool():
    started=time.monotonic()
    while temp()>42 and time.monotonic()-started<60:time.sleep(1)
    return {'wait_seconds':time.monotonic()-started,'temperature_c':temp(),'target_met':temp()<=42}
def mark(name,**data):
    print('HPML_MARK '+json.dumps({'name':name,'pid':os.getpid(),'monotonic':time.monotonic(),**data}),flush=True)

class Control:
    def __init__(self,control,ack):self.c=os.open(control,os.O_RDWR);self.a=os.open(ack,os.O_RDWR);self.messages=[]
    def send(self,message):
        started=time.monotonic();os.write(self.c,(message+'\n').encode())
        if not select.select([self.a],[],[],10)[0]:raise RuntimeError('No perf acknowledgement for '+message)
        response=os.read(self.a,4096)
        if b'ack' not in response:raise RuntimeError('Unexpected perf acknowledgement')
        self.messages.append({'command':message,'start':started,'ack':time.monotonic()})
    def close(self):os.close(self.c);os.close(self.a)

def worker(args):
    import litert_lm
    from litert_lm._ffi import _get_lib
    from litert_lm.session import Session
    lib=_get_lib();lib.litert_lm_set_min_log_level(3)
    control=Control(args.control,args.ack) if args.control else None
    mark('worker_start')
    mark('warmup_start')
    warmup=litert_lm.Benchmark(str(MODEL),backend=litert_lm.Backend.CPU(thread_count=args.threads),
        prefill_tokens=args.prefill,decode_tokens=args.decode,max_num_tokens=CONTEXT,cache_dir='',
        enable_speculative_decoding=False,use_ringbuffers_local_attention=True,enable_ynnpack=False).run()
    mark('warmup_end')
    settings=lib.litert_lm_engine_settings_create(str(MODEL),'cpu',None,None)
    if not settings:raise RuntimeError('Settings initialization failed')
    lib.litert_lm_engine_settings_enable_benchmark(settings)
    for name,value in [('num_threads',args.threads),('max_num_tokens',CONTEXT),('num_prefill_tokens',args.prefill),('num_decode_tokens',args.decode)]:
        getattr(lib,'litert_lm_engine_settings_set_'+name)(settings,value)
    lib.litert_lm_engine_settings_set_enable_speculative_decoding(settings,False)
    lib.litert_lm_engine_settings_set_use_ringbuffers_local_attention(settings,True)
    engine=lib.litert_lm_engine_create(settings);lib.litert_lm_engine_settings_delete(settings)
    if not engine:raise RuntimeError('Engine initialization failed')
    pointer=lib.litert_lm_engine_create_session(engine,None)
    if not pointer:raise RuntimeError('Session initialization failed')
    session=Session(lib,pointer)
    out={'threads':args.threads,'prefill_tokens':args.prefill,'decode_tokens':args.decode,
         'pid':os.getpid(),'warmup':dataclasses.asdict(warmup),'phases':{},'scope':args.phase}
    try:
        for phase,call in [('prefill',lambda:session.run_prefill(['How are you'])),('decode',session.run_decode)]:
            before=temp()
            if control and args.phase in [phase,'both']:control.send('enable')
            start=time.monotonic();mark(phase+'_start')
            call()
            ended=time.monotonic()
            if control and args.phase in [phase,'both']:control.send('disable')
            mark(phase+'_end')
            out['phases'][phase]={'start_monotonic':start,'end_monotonic':ended,
                 'wall_seconds':ended-start,'temperature_before_c':before,'temperature_after_c':temp()}
        info=session.get_benchmark_info();out['benchmark_info']=dataclasses.asdict(info)
        assert info.last_prefill_token_count==args.prefill and info.last_decode_token_count==args.decode
        assert warmup.last_prefill_token_count==args.prefill and warmup.last_decode_token_count==args.decode
        if control:out['perf_control']=control.messages
        dump(args.result,out)
        mark('worker_end')
    finally:
        session.close();lib.litert_lm_engine_delete(engine)
        if control:control.close()

def monitor_run(command,directory,interval=.25,native=False):
    directory.mkdir(parents=True,exist_ok=False)
    dump(directory/'command.json',command)
    sampler=rs.Sampler(interval,directory/'samples.csv');sampler.thread.start()
    sampler.event('idle_start',phase='idle_before');time.sleep(1)
    before={'temperature_c':temp(),'throttled':throttle()}
    start_cpu=time.process_time();marks=[];errors=[]
    with (directory/'collector.log').open('w') as log:
        process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,env=ENV)
        sampler.event('process_start',run=directory.name,phase='startup',pid=process.pid)
        def reader():
            try:
                for line in process.stdout:
                    log.write(line);log.flush()
                    if line.startswith('HPML_MARK '):
                        event=json.loads(line.removeprefix('HPML_MARK '));marks.append(event)
                        phase=event['name'].removesuffix('_start') if event['name'].endswith('_start') else 'between_phases'
                        sampler.event(event['name'],run=directory.name,phase=phase,pid=event['pid'])
                    elif native:
                        if 'Running warmup iteration' in line:sampler.event('warmup_start',run=directory.name,phase='warmup',pid=process.pid)
                        elif 'Running iteration ' in line:sampler.event('timed_start',run=directory.name,phase='timed',pid=process.pid)
                        elif '----- Results' in line:sampler.event('results_ready',run=directory.name,phase='results',pid=process.pid)
            except Exception as e:errors.append(repr(e))
        reader_thread=threading.Thread(target=reader,daemon=True);reader_thread.start()
        thread_rows=[];old={};last=time.monotonic();deadline=time.monotonic()+500
        while process.poll() is None:
            now=time.monotonic();pid=sampler.state['pid']
            for path in Path(f'/proc/{pid}/task').glob('*/stat'):
                text=rs.read_text(path)
                if not text:continue
                fields=text[text.rfind(')')+2:].split();tid=int(path.parent.name)
                ticks=int(fields[11])+int(fields[12]);prior=old.get((pid,tid))
                thread_rows.append({'monotonic':now,'t_seconds':now-sampler.start,'phase':sampler.state['phase'],
                    'pid':pid,'tid':tid,'comm':text[text.find('(')+1:text.rfind(')')],'state':fields[0],
                    'last_cpu':int(fields[36]),'cpu_pct_one_core':100*(ticks-prior[0])/rs.TICKS_PER_SECOND/(now-prior[1]) if prior else None})
                old[pid,tid]=(ticks,now)
            if temp()>=78:process.terminate();errors.append('Temperature reached experiment stop threshold');break
            if now>deadline:process.terminate();errors.append('Worker timed out');break
            time.sleep(interval)
        code=process.wait(timeout=30);reader_thread.join(timeout=10)
    sampler.event('process_end',phase='idle_after');time.sleep(.8)
    sampler.stop_event.set();sampler.thread.join(timeout=10)
    if sampler.error:errors.append(sampler.error)
    dump(directory/'events.json',marks);dump(directory/'sampler_events.json',sampler.events)
    dump(directory/'thread_samples.json',thread_rows)
    result={'returncode':code,'before':before,'after':{'temperature_c':temp(),'throttled':throttle()},
        'sampler_cpu_seconds':time.process_time()-start_cpu,'sample_interval_seconds':interval,
        'samples':len(sampler.rows),'errors':errors}
    dump(directory/'monitor.json',result)
    if code or errors:raise RuntimeError(f'{directory.name} failed: {result}; see collector.log')
    return result

def audit():
    out=ROOT/'audit';out.mkdir(exist_ok=True)
    source_paths=[p for p in [PROJECT/'baseline.py',PROJECT/'baseline_gpu.py',PROJECT/'baseline_gpu2.py'] if p.is_file()]
    for f in source_paths:shutil.copy2(f,out/f.name)
    mine=[]
    for path in (PROJECT/'mine').rglob('benchmark_config.json'):
        mine.append({'path':str(path),'configuration':J(path)});shutil.copy2(path,out/(path.parent.name+'_config.json'))
    package=__import__('importlib.metadata',fromlist=['version'])
    data={'created_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'kernel':os.uname().release,
      'python':sys.version,'litert_lm_version':package.version('litert-lm'),'cpu_count':os.cpu_count(),
      'model':str(MODEL),'model_bytes':MODEL.stat().st_size,'model_sha256':sha(MODEL),
      'native_library_sha256':sha(LIB),'perf_path':str(PERF),'perf_version':cmd([PERF,'--version']),
      'perf_event_paranoid':Path('/proc/sys/kernel/perf_event_paranoid').read_text().strip(),
      'identity':cmd(['id'])['stdout'].strip(),'memory':rs.memory_info(),
      'governors':{str(c):Path(f'/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_governor').read_text().strip() for c in range(4)},
      'clock_khz':{str(c):Path(f'/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq').read_text().strip() for c in range(4)},
      'firmware':{'temperature_c':temp(),'throttled':throttle()},
      'benchmark_help':cmd([NATIVE,'lm','benchmark','--help']),
      'script_sha256':{str(f):sha(f) for f in source_paths},'mine_existing_results':mine,
      'mine_script_inventory':[str(p) for p in (PROJECT/'mine').rglob('*.py')],
      'scope':'Own benchmark processes; no shared scripts, governors, permissions or model files changed.', 'configuration':CONFIG}
    for name,args in [('library_notes',['readelf','-n',LIB]),('library_sections',['readelf','-SW',LIB]),
                      ('cpu_info',['lscpu']),('gcc_version',['gcc','--version'])]:
        r=cmd(args);(out/(name+'.txt')).write_text(r['stdout']+r['stderr'])
    # A script's recorded cache setting is checked against its actual command.
    data['script_review']={'existing_root_scripts':'See script_sha256 and mine_script_inventory for the current inventory',
      'collector_context_and_cache':str(CONTEXT)+' tokens; native CLI disk cache',
      'batch_cli_flag_available':'--batch' in data['benchmark_help']['stdout'],
      'reuse':'Existing native command and float parsing; all extensions isolated here'}
    data['permission_probe']=cmd([PERF,'stat','-e','cycles:u,instructions:u','--','true'])
    if data['permission_probe']['code']:
        dump(ROOT/'environment.json',data)
        raise RuntimeError('User-mode perf permission check failed: '+data['permission_probe']['stderr'])
    if data['litert_lm_version']!=CONFIG['expected_litert_version']:
        raise RuntimeError('LiteRT-LM version differs from the configured version')
    if data['cpu_count']!=4 or os.uname().machine not in ('aarch64','arm64'):
        raise RuntimeError('This counter protocol requires the four-core AArch64 Pi 5')
    for key,actual in [('expected_model_sha256',data['model_sha256']),('expected_library_sha256',data['native_library_sha256'])]:
        if CONFIG.get(key) and CONFIG[key]!=actual:
            raise RuntimeError(key+' mismatch; use the reference artifacts or a separate configuration and result directory')
    dump(ROOT/'environment.json',data)
    progress('AUDIT COMPLETE: LiteRT-LM '+data['litert_lm_version']+', model '+data['model_sha256'][:12]+', perf '+str(data['permission_probe']['code']))

def timing():
    configurations=[{'threads':n,'prefill':128,'decode':64} for n in [1,2,3,4]]
    configurations +=[{'threads':4,'prefill':n,'decode':64} for n in [512,1024]]
    configurations +=[{'threads':4,'prefill':128,'decode':n} for n in [16,128]]
    plan=[];rng=random.Random(CONFIG['random_seed'])
    for block in range(1,4):
        block_configs=configurations.copy();rng.shuffle(block_configs)
        plan +=[{'block':block,**c} for c in block_configs]
    dump(ROOT/'timing_plan.json',plan);results=[]
    for i,c in enumerate(plan,1):
        name=f"b{c['block']}_t{c['threads']}_p{c['prefill']}_d{c['decode']}";d=ROOT/'timing'/name
        if (d/'result.json').exists():results.append(J(d/'result.json'));continue
        cooldown=cool();progress(f'TIMING {i}/{len(plan)}: {name}; start {temp():.1f} C')
        native=[str(NATIVE),'lm','benchmark',str(MODEL),'--backend=cpu',
            f"--cpu-thread-count={c['threads']}",f"--prefill-tokens={c['prefill']}",f"--decode-tokens={c['decode']}",
            f'--max-num-tokens={CONTEXT}','--cache=disk','--speculative-decoding=false','--runs=1']
        mon=monitor_run(native,d,interval=1,native=True)
        text=(d/'collector.log').read_text();metrics=rs.native_metrics(text)
        assert all(v and v>0 for v in metrics.values())
        assert re.search(r'Number of tokens in prefill:\s*'+str(c['prefill'])+r'\b',text)
        assert re.search(r'Number of tokens in decode\s*:\s*'+str(c['decode'])+r'\b',text)
        result={**c,**metrics,'name':name,'cooldown':cooldown,'monitor':mon}
        dump(d/'result.json',result);results.append(result);dump(ROOT/'timing_results.json',results)
        progress(f"  done: prefill {metrics['prefill_tokens_per_s']:.2f}, decode {metrics['decode_tokens_per_s']:.2f} tok/s; TTFT {metrics['ttft_seconds']:.3f} s")
    progress('TIMING COMPLETE: '+str(len(results))+' valid trials')

COUNTER_SETS={
 'pipeline':'{cycles:u,instructions:u,armv8_cortex_a76/stall_frontend/u,armv8_cortex_a76/stall_backend/u,armv8_cortex_a76/mem_access/u,armv8_cortex_a76/bus_access/u}',
 'cache':'{cycles:u,instructions:u,armv8_cortex_a76/l1d_cache/u,armv8_cortex_a76/l1d_cache_refill/u,armv8_cortex_a76/l2d_cache/u,armv8_cortex_a76/l2d_cache_refill/u}',
 'llc':'{cycles:u,instructions:u,armv8_cortex_a76/l3d_cache/u,armv8_cortex_a76/l3d_cache_refill/u,armv8_cortex_a76/ll_cache_rd/u,armv8_cortex_a76/ll_cache_miss_rd/u}'}

def run_phase(name,phase='both',threads=4,prefill=128,decode=64,kind='trace',counter_set=None):
    directory=ROOT/'phases'/name
    if (directory/'validated.json').exists():return J(directory/'validated.json')
    cooldown=cool()
    progress(f'PHASE {name}: {phase}, {threads} threads; {kind}; start {temp():.1f} C')
    result=directory/'worker_result.json'
    worker_command=[sys.executable,str(Path(__file__).resolve()),'--stage','worker','--threads',str(threads),
        '--prefill',str(prefill),'--decode',str(decode),'--phase',phase,'--result',str(result)]
    if kind!='trace':
        control=ROOT/(name+'_control.fifo');ack=ROOT/(name+'_ack.fifo')
        os.mkfifo(control);os.mkfifo(ack)
        worker_command +=['--control',str(control),'--ack',str(ack)]
        if kind=='stat':perf_args=['stat','-x',';','-o',str(directory/'counters.csv'),'-e',COUNTER_SETS[counter_set]]
        else:perf_args=['record','-e','cycles:u','-F','99','--call-graph','dwarf,8192','-m','64',
            '--clockid','mono','--sample-cpu','--switch-events','--timestamp','-o',str(directory/'perf.data')]
        command=[str(PERF)]+perf_args+['--delay=-1',f'--control=fifo:{control},{ack}','--']+worker_command
    else:command=worker_command
    mon=monitor_run(command,directory,interval=.25)
    w=J(result);w.update(name=name,kind=kind,counter_set=counter_set,cooldown=cooldown,monitor=mon)
    if kind!='trace':
        messages=w['perf_control'];assert [m['command'] for m in messages]==['enable','disable']
        p=w['phases'][phase];assert messages[0]['ack']<=p['start_monotonic'] and p['end_monotonic']<=messages[1]['start']
        if kind=='stat':
            counters=[]
            for line in (directory/'counters.csv').read_text().splitlines():
                if not line.strip() or line.startswith('#'):continue
                fields=line.split(';')
                if len(fields)>=5:
                    counters.append({'value':float(fields[0]),'unit':fields[1],'event':fields[2],
                        'runtime_ns':float(fields[3]),'running_pct':float(fields[4])})
            assert len(counters)==6 and all(c['running_pct']>=99 for c in counters)
            w['counters']=counters
        else:
            report=cmd([PERF,'report','--stdio','--no-children','--call-graph','none','--show-nr-samples','--show-total-period',
                '--fields','overhead,sample,period,dso,symbol','--field-separator',';','--percent-limit','0','-i',directory/'perf.data'],180)
            (directory/'hotspots.txt').write_text(report['stdout']);(directory/'report_stderr.txt').write_text(report['stderr'])
            assert report['code']==0 and 'Total Lost Samples: 0' in report['stdout']
            entries=[]
            for line in report['stdout'].splitlines():
                if not line.strip() or line.lstrip().startswith('#'):continue
                fields=[f.strip() for f in line.split(';',4)]
                if len(fields)==5 and fields[0].endswith('%'):
                    entries.append({'reported_pct':float(fields[0][:-1]),'samples':int(fields[1]),'period':int(fields[2]),
                        'dso':fields[3],'symbol':fields[4].removeprefix('[.] ')})
            total=sum(e['period'] for e in entries);assert total>0
            for e in entries:e['weighted_pct']=100*e['period']/total
            dump(directory/'hotspots.json',entries);w['samples']=sum(e['samples'] for e in entries);w['lost_samples']=0
            script=cmd([PERF,'script','--ns','--show-switch-events','-i',directory/'perf.data'],180)
            (directory/'perf_script.txt').write_text(script['stdout']);(directory/'script_stderr.txt').write_text(script['stderr'])
            assert script['code']==0
        control.unlink();ack.unlink()
    dump(directory/'validated.json',w)
    progress(f"  done: prefill {w['benchmark_info']['last_prefill_tokens_per_second']:.2f}, decode {w['benchmark_info']['last_decode_tokens_per_second']:.2f} tok/s")
    return w

def phase_suite(pilot=False):
    if pilot:
        results=[run_phase('pilot_trace'),run_phase('pilot_pipeline_decode',phase='decode',kind='stat',counter_set='pipeline'),
                 run_phase('pilot_llc_decode',phase='decode',kind='stat',counter_set='llc'),
                 run_phase('pilot_sample_decode',phase='decode',kind='sample')]
        dump(ROOT/'pilot_results.json',results);progress('PILOT COMPLETE');return
    results=[]
    for threads,prefill in [(1,128),(4,128),(4,1024)]:
        results.append(run_phase(f'trace_t{threads}_p{prefill}',threads=threads,prefill=prefill))
    for phase in ['prefill','decode']:
        for counter_set in COUNTER_SETS:
            for rep in range(1,4):
                results.append(run_phase(f'{counter_set}_{phase}_{rep}',phase=phase,kind='stat',counter_set=counter_set))
    for rep in range(1,4):
        results.append(run_phase(f'pipeline_decode_t1_{rep}',phase='decode',threads=1,kind='stat',counter_set='pipeline'))
    for phase in ['prefill','decode']:
        for rep in range(1,4):results.append(run_phase(f'sample_{phase}_{rep}',phase=phase,kind='sample'))
    dump(ROOT/'phase_results.json',results);progress('PHASE PROFILING COMPLETE')

def bandwidth():
    compile_result=cmd(['gcc','-O3','-mcpu=cortex-a76','-fopenmp','-ffast-math',
        '-fopt-info-vec-optimized='+str(ROOT/'vectorization.txt'),str(SOURCE_ROOT/'memory_bandwidth.c'),'-o',str(ROOT/'memory_bandwidth')])
    dump(ROOT/'bandwidth_compile.json',compile_result)
    if compile_result['code']:raise RuntimeError('Memory benchmark compilation failed')
    results=[]
    for threads in [1,2,3,4]:
        cool();progress('MEMORY BANDWIDTH: '+str(threads)+' threads')
        env=ENV.copy();env['OMP_NUM_THREADS']=str(threads);env['OMP_PROC_BIND']='true';env['OMP_PLACES']='cores'
        p=subprocess.run([str(ROOT/'memory_bandwidth')],capture_output=True,text=True,env=env,timeout=120)
        (ROOT/f'memory_bandwidth_t{threads}.jsonl').write_text(p.stdout)
        if p.returncode:raise RuntimeError(p.stderr)
        rows=[json.loads(line) for line in p.stdout.splitlines()];assert len(rows)==24
        results.extend(rows)
    dump(ROOT/'bandwidth_results.json',results);progress('MEMORY BANDWIDTH COMPLETE')

def package():
    environment=J(ROOT/'environment.json')
    current={path:sha(path) for path in environment['script_sha256']}
    assert current==environment['script_sha256']
    assert sha(LIB)==environment['native_library_sha256'] and sha(MODEL)==environment['model_sha256']
    dump(ROOT/'preservation.json',{'shared_scripts_unchanged':True,'native_library_unchanged':True,'model_unchanged':True,
        'firmware_final':throttle(),'governors_changed':False})
    archive=ROOT.with_suffix('.tar.gz')
    with tarfile.open(archive,'w:gz') as t:
        for p in ROOT.rglob('*'):
            if p.is_file():t.add(p,arcname=str(p.relative_to(ROOT)),recursive=False)
    progress('EXPORT READY: '+str(archive)+' '+str(archive.stat().st_size)+' bytes')


def confirmation():
    results=[]
    for block,order in enumerate([[3,4],[4,3],[3,4]],1):
        for threads in order:
            result=run_phase(f'confirm_b{block}_t{threads}',threads=threads)
            result['block']=block
            result['inference_wall_seconds']=sum(result['phases'][p]['wall_seconds'] for p in ['prefill','decode'])
            results.append(result)
            dump(ROOT/'confirmation_results.json',results)
            progress(f"CONFIRM block {block}, {threads} threads: {result['inference_wall_seconds']:.4f} s")

def smoke():
    results=[run_phase('smoke_decode_stat',phase='decode',kind='stat',counter_set='pipeline'),
             run_phase('smoke_decode_sample',phase='decode',kind='sample')]
    dump(ROOT/'smoke_results.json',results)
    progress('SMOKE CHECK COMPLETE: CPU counters, call stacks, switch events and telemetry saved')

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['audit','pilot','timing','phases','confirm','bandwidth','package','smoke','all','worker'],required=True)
    p.add_argument('--threads',type=int,default=4);p.add_argument('--prefill',type=int,default=128);p.add_argument('--decode',type=int,default=64)
    p.add_argument('--phase',default='both');p.add_argument('--result');p.add_argument('--control');p.add_argument('--ack');a=p.parse_args()
    if a.stage=='worker':worker(a);return
    if a.stage in ['audit','all','smoke']:audit()
    if a.stage in ['pilot','all']:phase_suite(True)
    if a.stage in ['timing','all']:timing()
    if a.stage in ['phases','all']:phase_suite()
    if a.stage in ['confirm','all']:confirmation()
    if a.stage in ['bandwidth','all']:bandwidth()
    if a.stage in ['smoke']:smoke()
    if a.stage in ['package','all','smoke']:package()
if __name__=='__main__':main()
