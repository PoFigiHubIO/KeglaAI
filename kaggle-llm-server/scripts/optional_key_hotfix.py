# Execute in the EXISTING Kaggle kernel after stopping only the monitoring cell.
require('gateway')
assert all(healthy(p) for p in (8080,8083,8084)), 'Run this patch only on a healthy existing session.'
assert all((LOGS/f'optimized_params_{p}.json').is_file() for p in PORT_GPU)
# Save previous runtime parameters and API key before any restart.
_saved_params={p:json.loads((LOGS/f'optimized_params_{p}.json').read_text()) for p in PORT_GPU}
_previous_key=API_KEY
API_KEY=os.environ.get('KEGLA_API_KEY','').strip()
if API_KEY and (len(API_KEY)<24 or any(c.isspace() for c in API_KEY)):
    raise ValueError('Invalid KEGLA_API_KEY')
INTERNAL_KEY=API_KEY or secrets.token_urlsafe(32)
PUBLIC_ALLOWED=True
os.environ['KEGLA_INTERNAL_KEY']=INTERNAL_KEY
os.environ['KEGLA_PUBLIC_KEY']=API_KEY
# Stop public tunnels first; restart only the services, not the build/download.
for _p in (8080,8083,8084):
    stop_pidfile(LOGS/f'tunnel_{_p}.pid','cloudflared')
def config_env(port):
    env=os.environ.copy(); env['CONFIG_FILE']=str(CONFIGS[port][0])
    env['CUDA_VISIBLE_DEVICES']=GPU_INFO[PORT_GPU[port]][0]
    return env

def request_json(url, payload=None, key=API_KEY, timeout=10):
    headers={'Accept':'application/json'}
    if key: headers['Authorization']='Bearer '+key
    data=None
    if payload is not None:
        data=json.dumps(payload).encode(); headers['Content-Type']='application/json'
    from urllib.request import build_opener, HTTPRedirectHandler
    class NoRedirect(HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None
    with build_opener(NoRedirect()).open(Request(url,data=data,headers=headers),timeout=timeout) as response:
        return json.load(response)

def healthy(port):
    try:
        return bool(request_json(f'http://127.0.0.1:{port}/v1/models',timeout=3).get('data'))
    except Exception: return False

def log_tail(path,lines=40):
    if not path.is_file(): return ''
    content=path.read_text(errors='replace').splitlines()[-lines:]
    return '\n'.join(content).replace(INTERNAL_KEY,'[REDACTED]')

def spawn(args,log_path,pid_path,env=None):
    with open(log_path,'w') as f:
        p=subprocess.Popen([str(a) for a in args],cwd=WORK_DIR,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,stdin=subprocess.DEVNULL)
    pid_path.write_text(str(p.pid))
    return p

def wait_ready(proc,port,log_path,timeout=300):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        if proc.poll() is not None: break
        if healthy(port): return True
        time.sleep(2)
    print(log_tail(log_path))
    return False

help_result=run([BIN,'--help'],env=config_env(8083),capture_output=True,text=True)
HELP=help_result.stdout+'\n'+help_result.stderr

def has_flag(flag):
    return bool(re.search(r'(?<![\w-])'+re.escape(flag)+r'(?![\w-])',HELP))

if not has_flag('--alias'):
    raise RuntimeError('Сборка не поддерживает --alias; необходима более новая версия llama.cpp.')
if API_KEY and not has_flag('--api-key') and not has_flag('--api-key-file'):
    raise RuntimeError('Сборка не поддерживает API key; не запускаю незащищённый сервер.')
# llama.cpp поддерживает LLAMA_API_KEY в актуальных версиях; ключ из файла предпочтительнее.
KEY_FILE=Path('/tmp')/f'kegla-notebook-api-{os.getuid()}.key'
if API_KEY:
    fd=os.open(KEY_FILE,os.O_WRONLY|os.O_CREAT|os.O_TRUNC|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'w') as f: f.write(API_KEY+'\n')
    KEY_FILE.chmod(0o600)
else:
    KEY_FILE.unlink(missing_ok=True)
# Keep aliases from the running notebook.
PROCESSES={}

def prepare_model(port):
    env=config_env(port); cfg=CONFIGS[port][1]
    for pattern in ('model_path_{}.txt','mmproj_path_{}.txt','optimized_params_{}.json'):
        (LOGS/pattern.format(port)).unlink(missing_ok=True)
    run([sys.executable,'download_model.py'],env=env,cwd=WORK_DIR)
    for kind in ('model','mmproj'):
        if kind=='mmproj' and not cfg['model'].get('mmproj_enabled'): continue
        p=Path((LOGS/f'{kind}_path_{port}.txt').read_text().strip())
        if not p.is_absolute(): p=WORK_DIR/p
        with p.open('rb') as f:
            if f.read(4)!=b'GGUF': raise RuntimeError(f'Некорректный GGUF: {p}')
    run([sys.executable,'scripts/hardware_check.py'],env=env,cwd=WORK_DIR)
    hw_path=LOGS/'hardware_report.json'; hw=json.loads(hw_path.read_text())
    visible=[g for g in hw['gpus'] if int(g['index'])==PORT_GPU[port]]
    if len(visible)!=1: raise RuntimeError(f'GPU {PORT_GPU[port]} не найден в hardware report')
    hw['gpus']=visible; hw['gpu_count']=1
    hw_path.write_text(json.dumps(hw,indent=2))
    run([sys.executable,'scripts/optimize.py'],env=env,cwd=WORK_DIR)
    params_path=LOGS/f'optimized_params_{port}.json'; params=json.loads(params_path.read_text())
    params.update(tensor_split='1',gpu_count=1,parallel=1,ctx_size=min(int(params['ctx_size']),CONTEXT_LIMITS[port]),batch_size=min(int(params['batch_size']),1024),ubatch_size=min(int(params['ubatch_size']),256),threads=2,threads_batch=2)
    params_path.write_text(json.dumps(params,indent=2))
    return params

def model_args(port,params):
    cfg=CONFIGS[port][1]
    args=[BIN,'--model',params['model_path'],'--host','127.0.0.1','--port',port,'--n-gpu-layers',params['n_gpu_layers'],'--ctx-size',params['ctx_size'],'--batch-size',params['batch_size'],'--ubatch-size',params['ubatch_size'],'--threads',params['threads'],'--threads-batch',params['threads_batch'],'--parallel',1,'--cache-type-k',params['cache_type_k'],'--cache-type-v',params['cache_type_v']]
    if has_flag('--alias'): args+=['--alias',ALIASES[port]]
    if has_flag('--flash-attn'):
        args+=['--flash-attn']
        if re.search(r'--flash-attn[^\n]*(?:on\|off|on\s*[,/]\s*off|auto|fa_type)',HELP,re.I): args+=['on']
    if has_flag('--jinja') and cfg['server'].get('jinja',True): args+=['--jinja']
    if has_flag('--cont-batching'): args+=['--cont-batching']
    if has_flag('--metrics'): args+=['--metrics']
    mm=LOGS/f'mmproj_path_{port}.txt'
    if mm.exists(): args+=['--mmproj',mm.read_text().strip()]
    if API_KEY:
        if has_flag('--api-key-file'): args+=['--api-key-file',KEY_FILE]
        else: args+=['--api-key',API_KEY]
    elif has_flag('--no-webui'):
        args+=['--no-webui']
    return args

def launch_model(port):
    stop_pidfile(LOGS/f'llama-server_{port}.pid','llama-server')
    if not port_free(port): raise RuntimeError(f'Порт {port} занят.')
    params=prepare_model(port)
    log=LOGS/f'llama-server_{port}.log'; pidfile=LOGS/f'llama-server_{port}.pid'
    for ctx in dict.fromkeys([params['ctx_size'],min(params['ctx_size'],16384),min(params['ctx_size'],8192)]):
        params['ctx_size']=ctx
        print(f'Запуск {ALIASES[port]}: GPU {PORT_GPU[port]}, порт {port}, ctx={ctx}')
        p=spawn(model_args(port,params),log,pidfile,config_env(port))
        if wait_ready(p,port,log):
            PROCESSES[port]=p
            (LOGS/f'optimized_params_{port}.json').write_text(json.dumps(params,indent=2))
            print(f'Модель {port} готова.'); return
        failure=log_tail(log,100).lower()
        stop_pidfile(pidfile,'llama-server')
        if not re.search(r'out of memory|cuda error.*memory|failed to allocate|unable to allocate|not enough.*memory|cuda_malloc',failure): break
        print('Нехватка VRAM: пробую меньший контекст.')
    raise RuntimeError(f'Модель {port} не запустилась. См. {log}')


# Use saved model paths/context, without invoking prepare_model or download_model.py.
STATE.update(models=False,gateway=False)
for port in PORT_GPU:
    stop_pidfile(LOGS/f'llama-server_{port}.pid','llama-server')
    if not port_free(port): raise RuntimeError(f'Port {port} occupied')
    log=LOGS/f'llama-server_{port}.log'
    p=spawn(model_args(port,_saved_params[port]),log,LOGS/f'llama-server_{port}.pid',config_env(port))
    if not wait_ready(p,port,log): raise RuntimeError(f'Model {port} did not restart; see {log}')
    PROCESSES[port]=p
STATE['models']=all(healthy(p) for p in PORT_GPU)

require('models')
STATE['gateway']=False
if not all(healthy(p) for p in PORT_GPU): raise RuntimeError('Одна из моделей недоступна.')
# Служебные обёртки размещаются в logs, не меняют отслеживаемый Git-код.
WRAPPER_BASE = """import os, sys, hmac
from pathlib import Path
import httpx
root=Path(__file__).resolve().parent.parent
os.chdir(root)
sys.path.insert(0,str(root/'scripts'))
KEY=os.environ['KEGLA_INTERNAL_KEY']
PUBLIC_KEY=os.environ.get('KEGLA_PUBLIC_KEY','')
OriginalClient=httpx.AsyncClient
class LocalAuthClient(OriginalClient):
    async def send(self, request, *args, **kwargs):
        if request.url.scheme=='http' and request.url.host in ('127.0.0.1','localhost') and request.url.port in (8080,8083,8084):
            if request.url.port==8080 or PUBLIC_KEY:
                request.headers['Authorization']='Bearer '+KEY
        return await super().send(request,*args,**kwargs)
httpx.AsyncClient=LocalAuthClient
"""
GATEWAY_WRAPPER=WRAPPER_BASE+"""
import json
from gateway import app
from fastapi.responses import JSONResponse, StreamingResponse
ALIASES=json.loads(os.environ['KEGLA_MODEL_ALIASES'])
ROUTES={alias:int(port) for port,alias in ALIASES.items()}
# Keep old clients compatible when GPU1 uses a renamed model.
ROUTES.setdefault('gemma-4-12b',8084)
@app.middleware('http')
async def require_bearer(request, call_next):
    authorized=hmac.compare_digest(request.headers.get('authorization','').encode(), ('Bearer '+KEY).encode())
    if authorized:
        return await call_next(request)
    if not PUBLIC_KEY:
        path=request.url.path
        if path=='/v1/models' and request.method=='GET':
            return JSONResponse({'object':'list','data':[{'id':a,'object':'model','owned_by':'local'} for a in ALIASES.values()]})
        if path=='/v1/chat/completions' and request.method=='POST':
            # Anonymous inference bypasses the agent loop: no server-side MCP calls.
            try:
                body=await request.json()
                model=body.get('model',ALIASES['8084'])
                port=ROUTES.get(model)
                if port is None:
                    return JSONResponse({'error':{'message':'Unknown model'}},status_code=404)
                body['model']=ALIASES[str(port)]
            except (ValueError, TypeError, AttributeError):
                return JSONResponse({'error':{'message':'Invalid request'}},status_code=400)
            client=OriginalClient(timeout=300.0,trust_env=False)
            try:
                upstream=await client.send(client.build_request('POST',f'http://127.0.0.1:{port}/v1/chat/completions',json=body),stream=True)
            except httpx.HTTPError:
                await client.aclose()
                return JSONResponse({'error':{'message':'Model backend unavailable'}},status_code=502)
            async def relay():
                try:
                    async for chunk in upstream.aiter_bytes(): yield chunk
                finally:
                    await upstream.aclose()
                    await client.aclose()
            return StreamingResponse(relay(),status_code=upstream.status_code,media_type=upstream.headers.get('content-type','application/json'))
    return JSONResponse({'error':{'message':'Unauthorized'}},status_code=401,headers={'WWW-Authenticate':'Bearer'})
import uvicorn
uvicorn.run(app,host='127.0.0.1',port=8080,log_level='info')
"""
BOT_WRAPPER=WRAPPER_BASE+"""
import runpy
runpy.run_path(str(root/'scripts'/'telegram_bot.py'),run_name='__main__')
"""
for filename,source in [('notebook_gateway.py',GATEWAY_WRAPPER),('notebook_bot.py',BOT_WRAPPER)]:
    compile(source,filename,'exec'); (LOGS/filename).write_text(source)
for marker in ('gateway.py','notebook_gateway.py'):
    path=LOGS/'gateway.pid'
    if path.exists():
        try: pid=int(path.read_text())
        except ValueError: continue
        if proc_matches(pid,marker): stop_pidfile(path,marker)
if not port_free(8080): raise RuntimeError('Порт Gateway 8080 занят.')
service_env=os.environ.copy(); service_env.pop('CUDA_VISIBLE_DEVICES',None)
service_env['CONFIG_FILE']=str(WORK_DIR/'config.yaml')
service_env['KEGLA_MODEL_ALIASES']=json.dumps(ALIASES)
gateway=spawn([sys.executable,LOGS/'notebook_gateway.py'],LOGS/'gateway.log',LOGS/'gateway.pid',service_env)
if not wait_ready(gateway,8080,LOGS/'gateway.log',120): raise RuntimeError('Gateway не запустился.')
# Не ограничиваемся /v1/models: gateway.py возвращает статический список моделей.
for port,alias in ALIASES.items():
    for check_port in (port,8080):
        payload={'model':alias,'messages':[{'role':'user','content':'Reply with OK.'}],'max_tokens':8,'stream':False}
        result=request_json(f'http://127.0.0.1:{check_port}/v1/chat/completions',payload,timeout=180)
        if not result.get('choices'): raise RuntimeError(f'Chat completion failed for {alias} on {check_port}: {str(result)[:300]}')
        print(f'Chat completion OK: {alias} через порт {check_port}')
# Check the configured authentication mode, including private Gateway routes.
if API_KEY:
    for port in (8080,8083,8084):
        try:
            request_json(f'http://127.0.0.1:{port}/v1/chat/completions',{'model':ALIASES.get(port,ALIASES[8083]),'messages':[{'role':'user','content':'OK'}],'max_tokens':1},key='',timeout=15)
        except HTTPError as exc:
            if exc.code not in (401,403): raise
        else: raise RuntimeError(f'Порт {port} не требует API key.')
else:
    try:
        request_json('http://127.0.0.1:8080/__private_probe',key='',timeout=10)
    except HTTPError as exc:
        if exc.code not in (401,403): raise
    else: raise RuntimeError('Приватные маршруты Gateway не защищены.')
STATE['gateway']=True
if ENABLE_TELEGRAM and os.environ.get('TELEGRAM_BOT_TOKEN'):
    path=LOGS/'telegram_bot.pid'
    if path.exists():
        try: pid=int(path.read_text())
        except ValueError: pid=-1
        for marker in ('telegram_bot.py','notebook_bot.py'):
            if proc_matches(pid,marker): stop_pidfile(path,marker); break
    bot=spawn([sys.executable,LOGS/'notebook_bot.py'],LOGS/'telegram_bot.log',path,service_env)
    time.sleep(5)
    if bot.poll() is None: print('Telegram Bot запущен.')
    else: print('Telegram Bot не запустился (Gateway продолжает работу). См. logs/telegram_bot.log.')
else: print('Telegram Bot пропущен.')
require('gateway')
PUBLIC_URLS={}
if not all(healthy(p) for p in (8080,8083,8084)): raise RuntimeError('Серверы не готовы к публикации.')
if PUBLIC_ALLOWED:
    sys.path.insert(0,str(WORK_DIR/'scripts'))
    from tunnel import _ensure_cloudflared, start_tunnel
    token=os.environ.get('CLOUDFLARE_TUNNEL_TOKEN','').strip()
    domain_vars={8080:'CLOUDFLARE_TUNNEL_DOMAIN',8083:'CLOUDFLARE_TUNNEL_DOMAIN_8083',8084:'CLOUDFLARE_TUNNEL_DOMAIN_8084'}
    def normalize_domain(value):
        from urllib.parse import urlsplit
        value=value.strip()
        if not value: return ''
        u=urlsplit(value if '://' in value else 'https://'+value)
        if u.scheme!='https' or not u.hostname or u.username or u.password or u.path not in ('','/') or u.query or u.fragment:
            raise ValueError('Cloudflare domain должен быть HTTPS hostname без пути или credentials.')
        return 'https://'+u.netloc
    domains={p:normalize_domain(os.environ.get(k,'')) for p,k in domain_vars.items()}
    for p in (8080,8083,8084): stop_pidfile(LOGS/f'tunnel_{p}.pid','cloudflared')
    if token and any(domains.values()):
        # Токен передаётся через TUNNEL_TOKEN, не печатается и не помещается в argv.
        tunnel_env=os.environ.copy(); tunnel_env['TUNNEL_TOKEN']=token
        tunnel=spawn([_ensure_cloudflared(),'tunnel','--no-autoupdate','run'],LOGS/'tunnel_8080.log',LOGS/'tunnel_8080.pid',tunnel_env)
        deadline=time.monotonic()+90
        pending={p:u for p,u in domains.items() if u}
        while pending and time.monotonic()<deadline and tunnel.poll() is None:
            for p,u in list(pending.items()):
                try:
                    data=request_json(u+'/v1/models',timeout=5).get('data',[])
                    ids={m.get('id') for m in data}
                    expected=set(ALIASES.values()) if p==8080 else {ALIASES[p]}
                    if expected == ids:
                        PUBLIC_URLS[p]=u; del pending[p]
                except Exception: pass
            if pending: time.sleep(3)
        for p,u in pending.items(): print(f'Не удалось подтвердить {p}: {u}. Проверьте Cloudflare ingress/DNS и logs/tunnel_8080.log.')
    elif ALLOW_QUICK_TUNNEL and not token:
        tunnel,url=start_tunnel('cloudflare',8080)
        (LOGS/'tunnel_8080.pid').write_text(str(tunnel.pid))
        try:
            ids={m.get('id') for m in request_json(url+'/v1/models',timeout=15).get('data',[])}
            if set(ALIASES.values()).issubset(ids): PUBLIC_URLS[8080]=url
        except Exception: print('Quick Tunnel не прошёл внешнюю проверку.')
    else: print('Именованный Cloudflare Tunnel не настроен. Публичная публикация пропущена.')
else: print('Публичная публикация отключена настройками.')

print('\n=== РЕЗУЛЬТАТ ===')
for p in (8080,8083,8084):
    print(f'{p}: локальный API http://127.0.0.1:{p}/v1 —', 'OK' if healthy(p) else 'FAIL')
    if p in PUBLIC_URLS: print(f'     публичный API: {PUBLIC_URLS[p]}/v1')
if not PUBLIC_URLS: print('Подтверждённых публичных URL нет.')
if not all(healthy(p) for p in (8080,8083,8084)): raise RuntimeError('Не все локальные API доступны.')
print('Модели:', ', '.join(ALIASES.values()))
