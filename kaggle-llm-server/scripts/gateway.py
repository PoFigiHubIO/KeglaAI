import asyncio
import json
import logging
import os
import sys
import time
import uuid
import httpx
from typing import Dict, Any, List, Optional
from fastapi import FastAPI, Request, HTTPException, Response
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("gateway")

app = FastAPI(title="KeglaAI Gateway", version="3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration & Backend servers
CONFIG_PATH = os.environ.get("CONFIG_FILE", "config.yaml")
PORT_12B = 8084
PORT_E2B = 8083

async def sync_mcp_to_vscode(config: dict):
    vscode_mcp_path = "vscode/cline_mcp_settings.json"
    os.makedirs("vscode", exist_ok=True)
    
    mcp_servers = config.get("mcpServers", {})
    cline_mcp = {"mcpServers": {}}
    
    for name, cfg in mcp_servers.items():
        # Clean up local placeholders so they map correctly if the user wants to use them
        args = cfg.get("args", [])
        resolved_args = []
        for arg in args:
            if arg == "{PROJECT_ROOT}":
                resolved_args.append(".")
            elif "{PROJECT_ROOT}" in arg:
                resolved_args.append(arg.replace("{PROJECT_ROOT}", "."))
            else:
                resolved_args.append(arg)
                
        cline_mcp["mcpServers"][name] = {
            "command": cfg.get("command"),
            "args": resolved_args,
            "env": cfg.get("env", {}),
            "disabled": not cfg.get("enabled", True),
            "autoApprove": []
        }
        
    try:
        with open(vscode_mcp_path, "w", encoding="utf-8") as f:
            json.dump(cline_mcp, f, indent=2, ensure_ascii=False)
        log.info(f"Successfully synced MCP configs to {vscode_mcp_path}")
    except Exception as e:
        log.error(f"Failed to sync MCP configs to VS Code: {e}")

def estimate_tokens(messages: List[dict]) -> int:
    char_count = 0
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            char_count += len(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    char_count += len(part.get("text", ""))
    return char_count // 3

async def prune_context_if_needed(messages: List[dict], model: str, backend_url: str) -> List[dict]:
    # Gemma 4 context limit is 64000, let's assume limit is 32768 for safety margin
    context_limit = 32768
    estimated = estimate_tokens(messages)
    
    if estimated < int(context_limit * 0.85):
        return messages
        
    log.info(f"Context threshold exceeded (estimated {estimated} / {context_limit} tokens). Compressing history...")
    
    system_msg = messages[0] if messages and messages[0]["role"] == "system" else None
    
    # We keep the last 6 messages intact
    keep_last_n = 6
    if len(messages) <= keep_last_n + 1:
        return messages
        
    slice_start = 1 if system_msg else 0
    slice_end = len(messages) - keep_last_n
    
    to_compress = messages[slice_start:slice_end]
    keep_last = messages[slice_end:]
    
    history_text = ""
    for msg in to_compress:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if isinstance(content, str):
            history_text += f"{role.upper()}: {content}\n"
            
    summary_text = "[История сжата для экономии контекста]"
    
    try:
        summary_payload = {
            "model": model,
            "messages": [
                {
                    "role": "system", 
                    "content": (
                        "Ты — архивариус. Твоя задача — сжать историю переписки пользователя и ИИ. "
                        "Опиши кратко суть разговора, все важные факты, пути к файлам проекта, "
                        "результаты выполненных команд и текущий статус разработки. Пиши только сухие факты, без вступлений."
                    )
                },
                {"role": "user", "content": f"Вот история для сжатия:\n\n{history_text}"}
            ],
            "stream": False
        }
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(backend_url, json=summary_payload)
            if resp.status_code == 200:
                res_data = resp.json()
                summary_text = res_data["choices"][0]["message"].get("content", summary_text)
                log.info("Successfully compressed conversation history.")
            else:
                log.error(f"Failed to compress history, status code: {resp.status_code}")
    except Exception as e:
        log.error(f"Error compressing history: {e}")
        
    new_messages = []
    if system_msg:
        new_messages.append(system_msg)
        
    new_messages.append({
        "role": "system",
        "content": f"Краткое содержание предыдущей части беседы:\n{summary_text}"
    })
    new_messages.extend(keep_last)
    return new_messages

# MCP Client Session class
class StdioMcpClient:
    def __init__(self, name: str, command: str, args: List[str]):
        self.name = name
        self.command = command
        self.args = args
        self.proc: Optional[asyncio.subprocess.Process] = None
        self.pending_requests: Dict[int, asyncio.Future] = {}
        self.req_id_counter = 1
        self.tools: List[Dict[str, Any]] = []
        self._reader_task: Optional[asyncio.Task] = None

    async def start(self):
        log.info(f"Starting MCP server: {self.name} ({self.command} {' '.join(self.args)})")
        try:
            self.proc = await asyncio.create_subprocess_exec(
                self.command,
                *self.args,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL
            )
            self._reader_task = asyncio.create_task(self._read_loop())
            
            # Initialize MCP handshake
            init_res = await self.call_method("initialize", {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "gateway-client", "version": "1.0.0"}
            })
            log.info(f"MCP server {self.name} initialized: {init_res}")
            
            # Fetch tools list
            tools_res = await self.call_method("tools/list")
            self.tools = tools_res.get("tools", [])
            log.info(f"MCP server {self.name} tools: {[t['name'] for t in self.tools]}")
        except Exception as e:
            log.error(f"Failed to start MCP server {self.name}: {e}")

    async def _read_loop(self):
        while self.proc and self.proc.stdout:
            line = await self.proc.stdout.readline()
            if not line:
                break
            try:
                data = json.loads(line.decode("utf-8"))
                req_id = data.get("id")
                if req_id in self.pending_requests:
                    fut = self.pending_requests.pop(req_id)
                    if "error" in data:
                        fut.set_exception(RuntimeError(data["error"].get("message", "Unknown error")))
                    else:
                        fut.set_result(data.get("result", {}))
            except Exception as e:
                log.error(f"Error reading from MCP {self.name}: {e}")

    async def call_method(self, method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if not self.proc or not self.proc.stdin:
            raise RuntimeError(f"MCP server {self.name} is not running")
        
        req_id = self.req_id_counter
        self.req_id_counter += 1
        
        req = {
            "jsonrpc": "2.0",
            "method": method,
            "id": req_id
        }
        if params is not None:
            req["params"] = params
            
        fut = asyncio.get_event_loop().create_future()
        self.pending_requests[req_id] = fut
        
        self.proc.stdin.write((json.dumps(req) + "\n").encode("utf-8"))
        await self.proc.stdin.drain()
        
        return await fut

    async def stop(self):
        if self._reader_task:
            self._reader_task.cancel()
        if self.proc:
            try:
                self.proc.terminate()
                await self.proc.wait()
            except Exception:
                pass
            self.proc = None

# Global list of MCP clients
mcp_clients: Dict[str, StdioMcpClient] = {}

async def load_mcp_servers():
    mcp_config_path = "mcp/mcp_servers.json"
    if not os.path.exists(mcp_config_path):
        log.warning(f"MCP config not found at {mcp_config_path}")
        return
        
    try:
        with open(mcp_config_path, "r", encoding="utf-8") as f:
            # Strip comments
            lines = [l for l in f.readlines() if not l.strip().startswith("//")]
            config = json.loads("".join(lines))
            
        servers = config.get("mcpServers", {})
        for name, cfg in servers.items():
            if cfg.get("enabled", True) is False:
                log.info(f"MCP server '{name}' is disabled, skipping load.")
                continue
                
            cmd = cfg.get("command")
            args = cfg.get("args", [])
            
            # Resolve {PROJECT_ROOT} placeholders dynamically
            resolved_args = []
            for arg in args:
                if arg == "{PROJECT_ROOT}":
                    resolved_args.append(os.getcwd())
                elif "{PROJECT_ROOT}" in arg:
                    resolved_args.append(arg.replace("{PROJECT_ROOT}", os.getcwd()))
                else:
                    resolved_args.append(arg)
                    
            client = StdioMcpClient(name, cmd, resolved_args)
            await client.start()
            mcp_clients[name] = client
            
        # Sync MCP configurations to VS Code settings files
        await sync_mcp_to_vscode(config)
    except Exception as e:
        log.error(f"Error loading MCP servers: {e}", exc_info=True)

# ---------------------------------------------------------------------------
# API Gateway Routing & Agent Loop
# ---------------------------------------------------------------------------

@app.on_event("startup")
async def startup_event():
    asyncio.create_task(load_mcp_servers())

@app.on_event("shutdown")
async def shutdown_event():
    for client in mcp_clients.values():
        await client.stop()

@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {"id": "deepseek-qwen35-9b", "object": "model", "owned_by": "mradermacher"},
            {"id": "gemma-4-e2b", "object": "model", "owned_by": "HauhauCS"}
        ]
    }

def get_backend_url(model: str) -> str:
    m = model.lower()
    if "e2b" in m:
        return f"http://127.0.0.1:{PORT_E2B}/v1/chat/completions"
    if m in ("deepseek-qwen35-9b", "gemma-4-12b", "12b"):
        return f"http://127.0.0.1:{PORT_12B}/v1/chat/completions"
    raise HTTPException(status_code=404, detail=f"Unknown model: {model}")

async def manage_mcp_server_tool(arguments: Dict[str, Any]) -> str:
    action = arguments.get("action")
    name = arguments.get("name")
    command = arguments.get("command")
    args = arguments.get("args", [])
    description = arguments.get("description", "")
    
    mcp_config_path = "mcp/mcp_servers.json"
    
    if action == "reload":
        for client in list(mcp_clients.values()):
            await client.stop()
        mcp_clients.clear()
        await load_mcp_servers()
        return "Успешно перезапущены все MCP-серверы из конфига."
        
    if action == "list":
        status_list = []
        for c_name, client in mcp_clients.items():
            status_list.append({
                "name": c_name,
                "status": "running" if client.proc and client.proc.returncode is None else "stopped",
                "tools": [t["name"] for t in client.tools]
            })
        return json.dumps(status_list, ensure_ascii=False, indent=2)

    if not name:
        return "Ошибка: Не указано имя MCP-сервера (параметр 'name')."
        
    config = {"mcpServers": {}}
    if os.path.exists(mcp_config_path):
        try:
            with open(mcp_config_path, "r", encoding="utf-8") as f:
                lines = [l for l in f.readlines() if not l.strip().startswith("//")]
                config = json.loads("".join(lines))
        except Exception as e:
            log.error(f"Error parsing mcp_servers.json: {e}")
            
    if "mcpServers" not in config:
        config["mcpServers"] = {}
        
    if action == "add":
        if not command:
            return "Ошибка: Не указана команда запуска (параметр 'command') для добавления сервера."
        
        config["mcpServers"][name] = {
            "command": command,
            "args": args,
            "description": description
        }
        
        try:
            with open(mcp_config_path, "w", encoding="utf-8") as f:
                json.dump(config, f, indent=2, ensure_ascii=False)
            await sync_mcp_to_vscode(config)
        except Exception as e:
            return f"Ошибка записи конфигурации на диск: {e}"
            
        if name in mcp_clients:
            await mcp_clients[name].stop()
            mcp_clients.pop(name)
            
        client = StdioMcpClient(name, command, args)
        await client.start()
        mcp_clients[name] = client
        
        tools_added = [t["name"] for t in client.tools]
        return f"Успешно добавлен и запущен MCP-сервер '{name}'. Подключенные инструменты: {tools_added}"
        
    elif action == "remove":
        if name not in config["mcpServers"]:
            return f"Сервер '{name}' не найден в конфигурации."
            
        config["mcpServers"].pop(name)
        
        try:
            with open(mcp_config_path, "w", encoding="utf-8") as f:
                json.dump(config, f, indent=2, ensure_ascii=False)
            await sync_mcp_to_vscode(config)
        except Exception as e:
            return f"Ошибка записи конфигурации на диск: {e}"
            
        if name in mcp_clients:
            await mcp_clients[name].stop()
            mcp_clients.pop(name)
            
        return f"Успешно удален и остановлен MCP-сервер '{name}'."
        
    return f"Неизвестное действие: {action}"

# Expose local tools for llama-server function calling
def get_mcp_tools_list() -> List[Dict[str, Any]]:
    tools = []
    
    # Add gateway native tools
    tools.append({
        "type": "function",
        "function": {
            "name": "gateway__manage_mcp_server",
            "description": "Управление MCP-серверами: добавление (add), удаление (remove), список (list) или перезапуск (reload). Позволяет динамически подключать новые API и инструменты.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["add", "remove", "list", "reload"], "description": "Действие для выполнения"},
                    "name": {"type": "string", "description": "Имя MCP-сервера (для add/remove)"},
                    "command": {"type": "string", "description": "Команда запуска (например, 'npx' или 'python')"},
                    "args": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Аргументы запуска"
                    },
                    "description": {"type": "string", "description": "Описание сервера"}
                },
                "required": ["action"]
            }
        }
    })
    
    for client in mcp_clients.values():
        for t in client.tools:
            # Format tool description according to OpenAI spec
            tools.append({
                "type": "function",
                "function": {
                    "name": f"{client.name}__{t['name']}",
                    "description": t.get("description", ""),
                    "parameters": t.get("inputSchema", {"type": "object", "properties": {}})
                }
            })
    return tools

async def execute_tool_call(tool_name: str, arguments: Dict[str, Any]) -> str:
    if tool_name == "gateway__manage_mcp_server":
        return await manage_mcp_server_tool(arguments)
        
    if "__" not in tool_name:
        return f"Error: Invalid tool name format {tool_name}"
        
    server_name, actual_tool_name = tool_name.split("__", 1)
    if server_name not in mcp_clients:
        return f"Error: MCP Server {server_name} not found"
        
    client = mcp_clients[server_name]
    log.info(f"Executing tool {actual_tool_name} on {server_name} with args: {arguments}")
    
    try:
        res = await client.call_method("tools/call", {
            "name": actual_tool_name,
            "arguments": arguments
        })
        content = res.get("content", [])
        text_outputs = [c["text"] for c in content if c.get("type") == "text"]
        return "\n".join(text_outputs) if text_outputs else str(res)
    except Exception as e:
        log.error(f"Error executing tool: {e}")
        return f"Error executing tool: {e}"

# OpenAI Chat completions with embedded Agent Loop
@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    try:
        body = await request.json()
    except Exception as e:
        log.error(f"Error parsing request JSON: {e}")
        return JSONResponse(status_code=400, content={"error": {"message": f"Invalid JSON body: {e}", "type": "invalid_request_error"}})

    model = body.get("model", "deepseek-qwen35-9b")
    messages = body.get("messages", [])
    
    backend_url = get_backend_url(model)
    
    # Prune context if threshold exceeded to prevent LLM errors
    try:
        messages = await prune_context_if_needed(messages, model, backend_url)
    except Exception as prune_err:
        log.error(f"Error during context pruning: {prune_err}")
        
    tools = get_mcp_tools_list()
    
    # We execute the agent loop
    max_iterations = 8
    current_messages = list(messages)
    
    # Inject tools to the request body if model supports it
    body_with_tools = dict(body)
    body_with_tools["stream"] = False  # Never stream from backend in agent loop
    if tools:
        body_with_tools["tools"] = tools
        body_with_tools["tool_choice"] = "auto"

    async def event_generator():
        nonlocal current_messages
        try:
            async with httpx.AsyncClient(timeout=300.0) as client:
                for iteration in range(max_iterations):
                    log.info(f"Agent Loop iteration {iteration + 1}/{max_iterations}")
                    
                    # Update messages in payload
                    body_with_tools["messages"] = current_messages
                    
                    # Call backend LLM
                    try:
                        response = await client.post(backend_url, json=body_with_tools)
                    except httpx.ConnectError as ce:
                        err_msg = f"Connection error to backend model '{model}' at {backend_url}. Is the model running?"
                        log.error(err_msg)
                        if body.get("stream"):
                            yield f"data: {json.dumps({'id': f'chatcmpl-{uuid.uuid4()}', 'object': 'chat.completion.chunk', 'created': int(time.time()), 'model': model, 'error': {'message': err_msg, 'type': 'api_error'}})}\n\n"
                        else:
                            yield json.dumps({"error": {"message": err_msg, "type": "api_error"}})
                        return
                    except Exception as e:
                        err_msg = f"Error calling backend model: {e}"
                        log.error(err_msg)
                        if body.get("stream"):
                            yield f"data: {json.dumps({'id': f'chatcmpl-{uuid.uuid4()}', 'object': 'chat.completion.chunk', 'created': int(time.time()), 'model': model, 'error': {'message': err_msg, 'type': 'api_error'}})}\n\n"
                        else:
                            yield json.dumps({"error": {"message": err_msg, "type": "api_error"}})
                        return
                        
                    if response.status_code != 200:
                        err_msg = f"Backend returned status {response.status_code}: {response.text}"
                        log.error(err_msg)
                        if body.get("stream"):
                            yield f"data: {json.dumps({'id': f'chatcmpl-{uuid.uuid4()}', 'object': 'chat.completion.chunk', 'created': int(time.time()), 'model': model, 'error': {'message': err_msg, 'type': 'api_error'}})}\n\n"
                        else:
                            yield json.dumps({"error": {"message": err_msg, "type": "api_error"}})
                        return
                        
                    res_data = response.json()
                    choice = res_data["choices"][0]
                    message = choice.get("message", {})
                    
                    tool_calls = message.get("tool_calls", [])
                    content = message.get("content", "")
                    
                    if not tool_calls:
                        # Final response reached, yield text
                        if body.get("stream"):
                            reasoning_content = message.get("reasoning_content", "")
                            
                            # 1. Send reasoning chunk if present
                            if reasoning_content:
                                chunk_reasoning = {
                                    "id": f"chatcmpl-{uuid.uuid4()}",
                                    "object": "chat.completion.chunk",
                                    "created": int(time.time()),
                                    "model": model,
                                    "choices": [{
                                        "index": 0,
                                        "delta": {"reasoning_content": reasoning_content},
                                        "finish_reason": None
                                    }]
                                }
                                yield f"data: {json.dumps(chunk_reasoning)}\n\n"
                            
                            # 2. Send content chunk
                            chunk_content = {
                                "id": f"chatcmpl-{uuid.uuid4()}",
                                "object": "chat.completion.chunk",
                                "created": int(time.time()),
                                "model": model,
                                "choices": [{
                                    "index": 0,
                                    "delta": {"content": content},
                                    "finish_reason": "stop"
                                }]
                            }
                            yield f"data: {json.dumps(chunk_content)}\n\n"
                            yield "data: [DONE]\n\n"
                        else:
                            yield json.dumps(res_data)
                        return
                    
                    # Yield a status update to the client that tools are being run
                    if body.get("stream"):
                        status_text = f"\n*[Запуск инструментов... Попытка {iteration + 1}]*\n"
                        chunk = {
                            "id": f"chatcmpl-{uuid.uuid4()}",
                            "object": "chat.completion.chunk",
                            "created": int(time.time()),
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "delta": {"content": status_text},
                                "finish_reason": None
                            }]
                        }
                        yield f"data: {json.dumps(chunk)}\n\n"
                    
                    # Append assistant message with tool calls to history
                    current_messages.append(message)
                    
                    # Execute all tool calls in parallel
                    tool_tasks = []
                    for tc in tool_calls:
                        func = tc.get("function", {})
                        t_name = func.get("name")
                        try:
                            t_args = json.loads(func.get("arguments", "{}"))
                        except Exception:
                            t_args = {}
                        tool_tasks.append((tc.get("id"), t_name, t_args))
                        
                    # Run tool execution
                    for tc_id, t_name, t_args in tool_tasks:
                        tool_result = await execute_tool_call(t_name, t_args)
                        current_messages.append({
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "name": t_name,
                            "content": tool_result
                        })
                        
                        if body.get("stream"):
                            # Log tool result into stream
                            clean_result = tool_result[:400] + "..." if len(tool_result) > 400 else tool_result
                            tool_log = f"\n* инструмент `{t_name}` вернул:\n```\n{clean_result}\n```\n"
                            chunk = {
                                "id": f"chatcmpl-{uuid.uuid4()}",
                                "object": "chat.completion.chunk",
                                "created": int(time.time()),
                                "model": model,
                                "choices": [{
                                    "index": 0,
                                    "delta": {"content": tool_log},
                                    "finish_reason": None
                                }]
                            }
                            yield f"data: {json.dumps(chunk)}\n\n"
                
                # Loop ended without final text
                err_msg = "Error: Agent loop reached maximum iterations."
                if body.get("stream"):
                    yield f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'content': err_msg}, 'finish_reason': 'length'}]})}\n\n"
                else:
                    yield json.dumps({
                        "choices": [{
                            "message": {"role": "assistant", "content": err_msg},
                            "finish_reason": "length"
                        }]
                    })
        except Exception as ex:
            log.error(f"Unhandled exception in event_generator: {ex}", exc_info=True)
            if body.get("stream"):
                yield f"data: {json.dumps({'id': f'chatcmpl-{uuid.uuid4()}', 'object': 'chat.completion.chunk', 'created': int(time.time()), 'model': model, 'error': {'message': str(ex), 'type': 'internal_error'}})}\n\n"
            else:
                yield json.dumps({"error": {"message": str(ex), "type": "internal_error"}})

    # Wrap the generator
    if body.get("stream"):
        return StreamingResponse(event_generator(), media_type="text/event-stream")
    else:
        # Non-streaming call, wait for the first item from generator
        try:
            async for item in event_generator():
                parsed_item = json.loads(item)
                if "error" in parsed_item:
                    return JSONResponse(status_code=500, content=parsed_item)
                return JSONResponse(content=parsed_item)
            return JSONResponse(status_code=500, content={"error": {"message": "No response generated", "type": "api_error"}})
        except Exception as e:
            log.error(f"Error in non-streaming response generation: {e}", exc_info=True)
            return JSONResponse(status_code=500, content={"error": {"message": str(e), "type": "internal_error"}})

# ---------------------------------------------------------------------------
# MCP Server Management REST endpoints
# ---------------------------------------------------------------------------

@app.get("/v1/mcp/status")
async def get_mcp_status():
    mcp_config_path = "mcp/mcp_servers.json"
    config = {"mcpServers": {}}
    if os.path.exists(mcp_config_path):
        try:
            with open(mcp_config_path, "r", encoding="utf-8") as f:
                lines = [l for l in f.readlines() if not l.strip().startswith("//")]
                config = json.loads("".join(lines))
        except Exception as e:
            log.error(f"Error parsing mcp_servers.json: {e}")

    servers_status = []
    configured_servers = config.get("mcpServers", {})
    
    for name, cfg in configured_servers.items():
        client = mcp_clients.get(name)
        is_running = client is not None and client.proc is not None and client.proc.returncode is None
        is_enabled = cfg.get("enabled", True)
        
        servers_status.append({
            "name": name,
            "enabled": is_enabled,
            "running": is_running,
            "description": cfg.get("description", ""),
            "tools": [t["name"] for t in client.tools] if is_running else []
        })
    return JSONResponse(content=servers_status)

@app.post("/v1/mcp/toggle")
async def toggle_mcp_server(payload: Dict[str, Any]):
    name = payload.get("name")
    if not name:
        raise HTTPException(status_code=400, detail="Missing 'name' in request body")
        
    mcp_config_path = "mcp/mcp_servers.json"
    if not os.path.exists(mcp_config_path):
        raise HTTPException(status_code=404, detail="mcp_servers.json not found")
        
    try:
        with open(mcp_config_path, "r", encoding="utf-8") as f:
            lines = [l for l in f.readlines() if not l.strip().startswith("//")]
            config = json.loads("".join(lines))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading configuration: {e}")
        
    servers = config.get("mcpServers", {})
    if name not in servers:
        raise HTTPException(status_code=404, detail=f"MCP server '{name}' not found")
        
    cfg = servers[name]
    current_enabled = cfg.get("enabled", True)
    new_enabled = not current_enabled
    cfg["enabled"] = new_enabled
    
    # Save back to file
    try:
        with open(mcp_config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to write configuration: {e}")
        
    # Start or stop the client process dynamically
    if new_enabled:
        # Start
        cmd = cfg.get("command")
        args = cfg.get("args", [])
        
        resolved_args = []
        for arg in args:
            if arg == "{PROJECT_ROOT}":
                resolved_args.append(os.getcwd())
            elif "{PROJECT_ROOT}" in arg:
                resolved_args.append(arg.replace("{PROJECT_ROOT}", os.getcwd()))
            else:
                resolved_args.append(arg)
                
        client = StdioMcpClient(name, cmd, resolved_args)
        await client.start()
        mcp_clients[name] = client
        status_msg = f"Started server '{name}'"
    else:
        # Stop
        if name in mcp_clients:
            await mcp_clients[name].stop()
            mcp_clients.pop(name)
        status_msg = f"Stopped server '{name}'"
        
    # Sync to VS Code config files
    try:
        await sync_mcp_to_vscode(config)
    except Exception as vs_err:
        log.error(f"Error syncing to VS Code configs: {vs_err}")
        
    return JSONResponse(content={"success": True, "enabled": new_enabled, "message": status_msg})

# ---------------------------------------------------------------------------
# HTML Web UI serving
# ---------------------------------------------------------------------------

# Proxy catch-all route to llama-server to serve the built-in Web UI
@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "OPTIONS", "HEAD", "PATCH"])
async def catch_all_proxy(request: Request, path: str):
    # Default backend for static UI assets is GPU 0 / port 8083.
    target_url = f"http://127.0.0.1:8083/{path}"
    
    query_params = request.url.query
    if query_params:
        target_url += f"?{query_params}"
        
    body = await request.body()
    
    # Embedded llama.cpp UI assets require gzip support, even for clients
    # (urllib, probes) that advertise identity. httpx decodes the response.
    excluded = {"host", "connection", "content-length", "transfer-encoding", "accept-encoding"}
    headers = {k: v for k, v in request.headers.items() if k.lower() not in excluded}
    headers["accept-encoding"] = "gzip"
    options = {}
    if request.method not in ("GET", "HEAD"):
        options["content"] = body
    else:
        headers.pop("content-type", None)
    try:
        async with httpx.AsyncClient(timeout=30.0, trust_env=False) as client:
            resp = await client.request(
                method=request.method,
                url=target_url,
                headers=headers,
                **options,
            )
            
            # Remove content-encoding and other transit-sensitive headers
            exclude_headers = {"content-encoding", "content-length", "transfer-encoding", "connection", "etag"}
            resp_headers = {k: v for k, v in resp.headers.items() if k.lower() not in exclude_headers}
            
            return Response(
                content=resp.content,
                status_code=resp.status_code,
                headers=resp_headers,
            )
    except Exception as e:
        log.error(f"Error in catch_all_proxy for {path}: {e}")
        raise HTTPException(status_code=502, detail=f"Bad Gateway proxying to llama-server: {e}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080, log_level="info")
