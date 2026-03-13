# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


from fastapi import FastAPI, File, UploadFile, Form, HTTPException, WebSocket, WebSocketDisconnect, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional
from collections import deque
import yaml
import os
import json
import asyncio
import sys
import logging
from pathlib import Path
from datetime import datetime
from omegaconf import OmegaConf
import time
import base64

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent / 'src'))

from autoadapt.adapt.autoadapt_executor import AutoAdaptExecutor
from autoadapt.utils.misc import get_logger

app = FastAPI(
    title="AutoAdapt API",
    version="1.0.0",
    description="AutoAdapt Backend API for ML pipeline automation"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8080", "http://127.0.0.1:8080"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

BACKEND_DIR = Path(__file__).parent

active_websocket: Optional[WebSocket] = None
current_page = None
pipeline_updates = deque(maxlen=500)


def reset_pipeline_updates():
    pipeline_updates.clear()


def add_pipeline_update(update_type: str, data: dict):
    try:
        loop = asyncio.get_running_loop()
        timestamp = loop.time()
    except RuntimeError:
        timestamp = time.time()

    pipeline_updates.append({
        'update_type': update_type,
        'data': serialize_for_json(data),
        'timestamp': timestamp
    })


def serialize_for_json(obj):
    """
    Convert complex Python objects to JSON-serializable format
    
    Args:
        obj: Any Python object
        
    Returns:
        JSON-serializable representation of the object
    """
    if obj is None:
        return None
    
    # Handle primitive types
    if isinstance(obj, (str, int, float, bool)):
        return obj
    
    # Handle lists and tuples
    if isinstance(obj, (list, tuple)):
        return [serialize_for_json(item) for item in obj]
    
    # Handle dictionaries
    if isinstance(obj, dict):
        return {key: serialize_for_json(value) for key, value in obj.items()}
    
    # Handle objects with __dict__
    if hasattr(obj, '__dict__'):
        result = {}
        for key, value in obj.__dict__.items():
            if not key.startswith('_'):  # Skip private attributes
                try:
                    result[key] = serialize_for_json(value)
                except:
                    result[key] = str(value)
        return result
    
    # Handle objects with specific attributes we care about
    if hasattr(obj, 'name') or hasattr(obj, 'type') or hasattr(obj, 'description'):
        result = {}
        for attr in ['name', 'type', 'description', 'children', 'constraints', 'value', 'label']:
            if hasattr(obj, attr):
                try:
                    result[attr] = serialize_for_json(getattr(obj, attr))
                except:
                    result[attr] = str(getattr(obj, attr))
        return result
    
    # Fallback to string representation
    return str(obj)


async def send_websocket_message(message_type: str, data: dict):
    """
    Send a message to the connected WebSocket client
    
    Args:
        message_type: Type of message (ui_message, plan_update, pipeline_update, status, error)
        data: Message data
    """
    if not active_websocket:
        print(f"⚠️ No active WebSocket to send message: {message_type}")
        return
    
    # Serialize the data to ensure it's JSON-safe
    try:
        serialized_data = serialize_for_json(data)
    except Exception as e:
        print(f"Error serializing data: {e}")
        serialized_data = {
            'error': 'Serialization failed',
            'original_error': str(e),
            'content': str(data)
        }
    
    message = {
        'type': message_type,
        'data': serialized_data,
        'timestamp': asyncio.get_event_loop().time()
    }
    
    try:
        await active_websocket.send_json(message)
    except RuntimeError as e:
        if "WebSocket is not connected" in str(e):
            print(f"⚠️ WebSocket disconnected, cannot send message: {message_type}")
        else:
            print(f"❌ Error sending WebSocket message: {e}")
    except Exception as e:
        print(f"❌ Error sending WebSocket message: {e}")


def ui_message(message, source: str = "", type: str = "text", **kwargs):
    """
    UI message handler that sends messages via WebSocket
    Compatible with AutoAdapt executor's ui_event_handler
    
    Args:
        message: The content of the message
        source (str): The source of the message (e.g., agent name)
        type (str): The type of message (text, markdown, agent, node, etc.)
        **kwargs: Additional parameters for specific message types
    """
    if not active_websocket:
        return
    
    ws_data = {
        'content': message,
        'source': source,
        'ui_type': type,
        **kwargs
    }
    
    if type == "best_config":
        ws_data['ui_type'] = 'best_config'
        ws_data['language'] = 'yaml'
        ws_data['content'] = str(message)  # Ensure it's a string
        
    elif type == "node":
        node = message
        ws_data['ui_type'] = 'node'
        ws_data['content'] = str(node)  # String representation for content
        ws_data['node_name'] = str(getattr(node, 'name', ''))
        ws_data['node_type'] = str(getattr(node, 'type', ''))
        ws_data['description'] = str(getattr(node, 'description', ''))
        
        # Serialize children and constraints
        children = getattr(node, 'children', None)
        if children is not None:
            ws_data['children'] = serialize_for_json(children)
        
        constraints = getattr(node, 'constraints', None)
        if constraints is not None:
            ws_data['constraints'] = serialize_for_json(constraints)
        
    elif type == "agent":
        ws_data['ui_type'] = 'agent'
        ws_data['icon'] = '👤'
        ws_data['content'] = str(message)
        
    elif type in ["text", "markdown", "code", "info", "warning", "error", "success", "json", "table", "dataframe"]:
        ws_data['ui_type'] = type
        ws_data['content'] = str(message) if not isinstance(message, str) else message
        
    elif type == "metric":
        ws_data['ui_type'] = 'metric'
        ws_data['label'] = str(kwargs.get('label', ''))
        ws_data['value'] = str(kwargs.get('value', ''))
        ws_data['delta'] = str(kwargs.get('delta', ''))
        ws_data['content'] = str(message)
        
    elif type in ["image", "audio", "video"]:
        ws_data['ui_type'] = type
        ws_data['format'] = str(kwargs.get('format', ''))
        ws_data['caption'] = str(kwargs.get('caption', ''))
        ws_data['content'] = str(message)
        
    elif type in ["plot", "plotly"]:
        ws_data['ui_type'] = type
        ws_data['use_container_width'] = kwargs.get('use_container_width', True)
        ws_data['content'] = serialize_for_json(message)
    
    # Serialize all kwargs to ensure they're JSON-safe
    for key, value in kwargs.items():
        if key not in ws_data:
            ws_data[key] = serialize_for_json(value)
    
    # Final serialization pass to ensure everything is JSON-safe
    try:
        ws_data = serialize_for_json(ws_data)
    except Exception as e:
        print(f"Error serializing ws_data: {e}")
        # Fallback to basic serialization
        ws_data = {
            'content': str(message),
            'source': str(source),
            'ui_type': str(type),
            'error': 'Serialization error'
        }
    
    #print("guru", ws_data)
    
    # Create task to send message (if no active WebSocket, send functions will handle it gracefully)
    try:
        if current_page == 'plan':
            asyncio.create_task(send_plan_update('message', ws_data))
        elif current_page == 'pipeline':
            asyncio.create_task(send_pipeline_update('message', ws_data))
    except Exception as e:
        print(f"❌ Error creating message task: {e}")


async def send_plan_update(update_type: str, data: dict):
    """
    Send plan-specific updates
    
    Args:
        update_type: Type of plan update (init, step_update, complete, error)
        data: Update data
    """
    await send_websocket_message('plan_update', {
        'update_type': update_type,
        **data
    })


async def send_pipeline_update(update_type: str, data: dict):
    """
    Send pipeline-specific updates
    
    Args:
        update_type: Type of pipeline update (init, step_update, complete, error)
        data: Update data
    """
    add_pipeline_update(update_type, data)
    print(f"[Pipeline Update] {update_type}: {data}")


@app.get("/")
async def index():
    return {
        'name': 'AutoAdapt API',
        'version': '1.0.0',
        'status': 'running',
        'message': 'AutoAdapt Backend API is running'
    }


@app.get("/api/health")
async def health_check():
    return {'status': 'healthy', 'message': 'AutoAdapt API is running'}


@app.get("/api/get_projects")
async def get_projects():
    try:
        project_root = BACKEND_DIR / 'projects'
        if not project_root.exists():
            return {'success': True, 'projects': []}

        projects = [p.name for p in project_root.iterdir() if p.is_dir()]
        return {
            'success': True,
            'projects': sorted(projects)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail={
            'success': False,
            'error': str(e)
        })


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    global active_websocket

    await websocket.accept()
    active_websocket = websocket
    print("🔌 WebSocket connected")

    try:
        await websocket.send_json({
            'type': 'connected',
            'data': {'message': 'Connected to AutoAdapt backend'},
            'timestamp': asyncio.get_event_loop().time()
        })

        while True:
            try:
                data = await websocket.receive_text()
            except WebSocketDisconnect:
                break
            except Exception as receive_error:
                print(f"❌ Error receiving WebSocket message: {receive_error}")
                continue

            try:
                message = json.loads(data)
            except json.JSONDecodeError:
                continue

            if message.get('type') == 'ping':
                await websocket.send_json({'type': 'pong'})

    except Exception as ws_error:
        print(f"❌ WebSocket error: {ws_error}")
    finally:
        if active_websocket == websocket:
            active_websocket = None
        print("🔌 WebSocket disconnected")


@app.get("/api/plan/{project_name}")
async def get_plan(project_name: str, background_tasks: BackgroundTasks):
    global current_page
    
    try:
        current_page = 'plan'
        
        project_path = BACKEND_DIR / 'projects' / project_name
        
        if not project_path.exists() or not project_path.is_dir():
            raise HTTPException(status_code=404, detail={
                'success': False,
                'error': f'Project "{project_name}" not found. Please create a new instance with this name first.',
                'project_path': str(project_path)
            })
        
        config_file = project_path / 'conf' / 'config.yaml'
        
        if not config_file.exists():
            raise HTTPException(status_code=404, detail={
                'success': False,
                'error': f'Configuration file not found at {config_file}',
                'project_path': str(project_path)
            })
        
        # Start planning in background
        background_tasks.add_task(run_planning_process, project_name, project_path, config_file)
        
        # Return immediately
        return {
            'success': True,
            'message': f'Planning started for project "{project_name}"',
            'project_name': project_name,
            'project_path': str(project_path)
        }
        
    except HTTPException:
        raise
    except Exception as e:
        await send_plan_update('error', {
            'message': str(e),
            'project_name': project_name
        })
        raise HTTPException(status_code=500, detail={
            'success': False,
            'error': str(e)
        })


async def run_planning_process(project_name: str, project_path: Path, config_file: Path):
    """
    Run the actual planning process in the background
    """
    try:
        await send_plan_update('status', {
            'message': 'Loading configuration...',
            'project_name': project_name
        })
        
        cfg = OmegaConf.load(str(config_file))
        
        logger = get_logger(cfg)
        
        executor = AutoAdaptExecutor(
            cfg=cfg,
            ui_event_handler=ui_message
        )
        
        logger.info("=== Starting planning ===")
        
        await send_plan_update('status', {
            'message': 'Planning started...',
            'project_name': project_name
        })
        
        await executor.plan(force_run=True)
        
        # Check planning status
        workspace_plan_path = project_path / 'workspace' / 'plan'
        status_file = workspace_plan_path / 'status.txt'
        
        if status_file.exists():
            with open(status_file, 'r') as f:
                status_content = f.read().strip()
                
            if status_content == "Success":
                await send_plan_update('complete', {
                    'message': 'Planning completed successfully!',
                    'project_name': project_name,
                    'status': 'Success'
                })
            else:
                await send_plan_update('status', {
                    'message': f'Planning status: {status_content}',
                    'project_name': project_name
                })
        else:
            await send_plan_update('complete', {
                'message': 'Planning completed!',
                'project_name': project_name
            })
            
    except Exception as e:
        await send_plan_update('error', {
            'message': str(e),
            'project_name': project_name
        })
        print(f"❌ Error in planning process: {e}")
        import traceback
        traceback.print_exc()
    finally:
        global current_page
        current_page = None


@app.get("/api/pipeline/{project_name}")
async def execute_pipeline(project_name: str, background_tasks: BackgroundTasks):
    """
    Execute the full AutoAdapt pipeline (similar to plan endpoint)
    """
    global current_page
    
    try:
        current_page = 'pipeline'
        
        project_path = BACKEND_DIR / 'projects' / project_name
        
        if not project_path.exists() or not project_path.is_dir():
            raise HTTPException(status_code=404, detail={
                'success': False,
                'error': f'Project "{project_name}" not found. Please create a new instance with this name first.',
                'project_path': str(project_path)
            })
        
        config_file = project_path / 'conf' / 'config.yaml'
        
        if not config_file.exists():
            raise HTTPException(status_code=404, detail={
                'success': False,
                'error': f'Configuration file not found at {config_file}',
                'project_path': str(project_path)
            })
        
        reset_pipeline_updates()

        # Start pipeline execution in background
        background_tasks.add_task(run_pipeline_process, project_name, project_path, config_file)
        
        # Return immediately
        return {
            'success': True,
            'message': f'Pipeline execution started for project "{project_name}"',
            'project_name': project_name,
            'project_path': str(project_path)
        }
        
    except HTTPException:
        raise
    except Exception as e:
        await send_pipeline_update('error', {
            'message': str(e),
            'project_name': project_name
        })
        raise HTTPException(status_code=500, detail={
            'success': False,
            'error': str(e)
        })


async def run_pipeline_process(project_name: str, project_path: Path, config_file: Path):
    """
    Run the actual pipeline execution process in the background
    """
    try:
        await send_pipeline_update('status', {
            'message': 'Loading configuration...',
            'project_name': project_name
        })
        
        cfg = OmegaConf.load(str(config_file))
        
        logger = get_logger(cfg)
        
        executor = AutoAdaptExecutor(
            cfg=cfg,
            ui_event_handler=ui_message
        )
        
        logger.info("=== Starting pipeline execution ===")
        
        await send_pipeline_update('status', {
            'message': 'Pipeline execution started...',
            'project_name': project_name
        })
        
        await executor.run(force_run=True)

        # Detect RAG mode from already-loaded config
        is_rag = 'rag_data' in cfg

        # Top-level status is always written to workspace/status.txt by AutoAdaptExecutor
        workspace_path = project_path / 'workspace'
        status_file = workspace_path / 'status.txt'
        insights_file = workspace_path / 'insights.json'

        if status_file.exists():
            with open(status_file, 'r') as f:
                status_content = f.read().strip()

            if status_content == "Success":
                await send_pipeline_update('complete', {
                    'message': 'Pipeline completed successfully!',
                    'project_name': project_name,
                    'status': 'Success'
                })

                # For SFT/DPO only: parse and send insights (RAG has no HPO insights)
                if not is_rag:
                    if insights_file.exists():
                        try:
                            with open(insights_file, 'r') as f:
                                insights_data = json.load(f)

                            serialized_insights = serialize_for_json(insights_data)

                            await send_pipeline_update('insights', {
                                'insights': serialized_insights
                            })

                        except json.JSONDecodeError as e:
                            logger.error(f"Error parsing insights.json: {e}")
                            await send_pipeline_update('error', {
                                'message': f'Error parsing insights.json: {str(e)}',
                                'project_name': project_name
                            })
                        except Exception as e:
                            logger.error(f"Error reading insights.json: {e}")
                            await send_pipeline_update('error', {
                                'message': f'Error reading insights: {str(e)}',
                                'project_name': project_name
                            })
                    else:
                        logger.warning(f"insights.json not found at {insights_file}")
                        await send_pipeline_update('warning', {
                            'message': 'insights.json file not found',
                            'project_name': project_name
                        })
            else:
                await send_pipeline_update('status', {
                    'message': f'Pipeline status: {status_content}',
                    'project_name': project_name
                })
        else:
            await send_pipeline_update('complete', {
                'message': 'Pipeline completed!',
                'project_name': project_name
            })
            
    except Exception as e:
        await send_pipeline_update('error', {
            'message': str(e),
            'project_name': project_name
        })
        print(f"❌ Error in pipeline process: {e}")
        import traceback
        traceback.print_exc()
    finally:
        global current_page
        current_page = None


@app.get("/api/get_plan_artifacts/{project_name}")
async def get_plan_artifacts(project_name: str):
    project_path = BACKEND_DIR / 'projects' / project_name

    if not project_path.exists() or not project_path.is_dir():
        raise HTTPException(status_code=404, detail={
            'success': False,
            'error': f'Project "{project_name}" not found.',
            'project_path': str(project_path)
        })

    workspace_dir = project_path / 'workspace'
    if not workspace_dir.exists() or not workspace_dir.is_dir():
        return {
            'success': True,
            'plan_svg': None,
            'file_name': None
        }

    svg_file: Optional[Path] = None

    preferred_candidates = [
        workspace_dir / 'autoadapt_selected_pipeline.svg',
        workspace_dir / 'selected_pipeline.svg',
        workspace_dir / 'plan.svg',
        workspace_dir / 'pipeline_plan.svg'
    ]

    for candidate in preferred_candidates:
        if candidate.exists() and candidate.is_file():
            svg_file = candidate
            break

    if svg_file is None:
        svg_candidates = sorted(workspace_dir.glob('*.svg'))
        if svg_candidates:
            svg_file = svg_candidates[0]
        else:
            workspace_plan_path = workspace_dir / 'plan'
            if workspace_plan_path.exists() and workspace_plan_path.is_dir():
                svg_candidates = sorted(workspace_plan_path.glob('*.svg'))
                if svg_candidates:
                    svg_file = svg_candidates[0]

    if svg_file is None:
        return {
            'success': True,
            'plan_svg': None,
            'file_name': None
        }

    try:
        with open(svg_file, 'rb') as f:
            svg_bytes = f.read()

        svg_base64 = base64.b64encode(svg_bytes).decode('utf-8')
        last_modified = datetime.fromtimestamp(svg_file.stat().st_mtime).isoformat()

        return {
            'success': True,
            'plan_svg': f"data:image/svg+xml;base64,{svg_base64}",
            'file_name': svg_file.name,
            'updated_at': last_modified
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail={
            'success': False,
            'error': f'Failed to load plan SVG: {str(exc)}'
        })


@app.get("/api/get_pipeline/{project_name}")
async def get_pipeline_status(
    project_name: str,
    include_execution_log: bool = False,
    include_artifacts: bool = False,
    include_execution: bool = True
):
    project_path = BACKEND_DIR / 'projects' / project_name

    if not project_path.exists() or not project_path.is_dir():
        raise HTTPException(status_code=404, detail={
            'success': False,
            'error': f'Project "{project_name}" not found.',
            'project_path': str(project_path)
        })

    # Detect RAG vs SFT/DPO from config
    is_rag = False
    _config_file = project_path / 'conf' / 'config.yaml'
    if _config_file.exists():
        try:
            _cfg = OmegaConf.load(str(_config_file))
            is_rag = 'rag_data' in _cfg
        except Exception:
            pass

    def read_text_file(path: Path) -> Optional[str]:
        if path.exists():
            try:
                return path.read_text(encoding='utf-8', errors='ignore').strip()
            except Exception:
                return None
        return None

    # ── RAG mode: RAG execution lives under workspace/rag/execution/ ──────────
    if is_rag:
        rag_exec_path = project_path / 'workspace' / 'rag' / 'execution'

        rag_index_status = read_text_file(rag_exec_path / 'rag_index_status.txt')
        rag_index_path_val = read_text_file(rag_exec_path / 'rag_index_path.txt')
        rag_optimize_status = read_text_file(rag_exec_path / 'rag_optimize_status.txt')
        rag_optimized_prompt = read_text_file(rag_exec_path / 'rag_optimized_prompt.txt')
        rag_eval_status = read_text_file(rag_exec_path / 'rag_eval_status.txt')
        rag_eval_score = read_text_file(rag_exec_path / 'rag_eval_score.txt')
        rag_model_path = read_text_file(rag_exec_path / 'rag_model_path.txt')
        rag_overall_status = read_text_file(rag_exec_path / 'status.txt')

        rag_log = None
        if include_execution_log:
            rag_log = read_text_file(rag_exec_path / 'log.txt')

        response: dict = {
            'success': True,
            'project_name': project_name,
            'is_rag': True,
            'rag_index': {
                'status': rag_index_status,
                'path': rag_index_path_val,
            },
            'rag_optimize': {
                'status': rag_optimize_status,
                'prompt': rag_optimized_prompt,
            },
            'rag_eval': {
                'status': rag_eval_status,
                'score': rag_eval_score,
                'model_path': rag_model_path,
            },
            'execution': {
                'status': rag_overall_status,
                'log': rag_log,
                'log_available': (rag_exec_path / 'log.txt').exists(),
            },
            # HPO is skipped for RAG
            'hpo': {'status': None, 'log': None, 'log_available': False},
        }

        if include_artifacts:
            artifacts: dict = {}
            workspace_dir = project_path / 'workspace'
            # Check both possible SVG locations (plan/ subdir or workspace root)
            svg_candidates = [
                workspace_dir / 'plan' / 'autoadapt_selected_pipeline.svg',
                workspace_dir / 'autoadapt_selected_pipeline.svg',
            ]
            svg_path = next((p for p in svg_candidates if p.exists()), None)
            if svg_path:
                try:
                    svg_bytes = svg_path.read_bytes()
                    svg_base64 = base64.b64encode(svg_bytes).decode('utf-8')
                    artifacts['selected_pipeline_svg'] = f"data:image/svg+xml;base64,{svg_base64}"
                    artifacts['selected_pipeline_svg_name'] = svg_path.name
                    artifacts['selected_pipeline_svg_updated_at'] = datetime.fromtimestamp(svg_path.stat().st_mtime).isoformat()
                except Exception:
                    artifacts['selected_pipeline_svg'] = None
                    artifacts['selected_pipeline_svg_name'] = None
                    artifacts['selected_pipeline_svg_updated_at'] = None
            else:
                artifacts['selected_pipeline_svg'] = None
                artifacts['selected_pipeline_svg_name'] = None
                artifacts['selected_pipeline_svg_updated_at'] = None
            # No HPO insights or params for RAG
            artifacts['insights_markdown'] = None
            artifacts['params_json'] = None
            response['artifacts'] = artifacts

        return response

    # ── SFT / DPO mode ────────────────────────────────────────────────────────
    # Detect the step directory (SFT or DPO)
    workspace_sft_path = project_path / 'workspace' / 'sft'
    if not workspace_sft_path.exists():
        workspace_sft_path = project_path / 'workspace' / 'dpo'

    if not workspace_sft_path.exists() or not workspace_sft_path.is_dir():
        # HPO hasn't started yet — return a pending response instead of 404
        response = {
            'success': True,
            'project_name': project_name,
            'hpo': {'status': 'Pending', 'log': None, 'log_available': False},
            'execution': {'status': None, 'log': None, 'log_available': False},
        }
        if include_artifacts:
            response['artifacts'] = {
                'insights_markdown': None,
                'selected_pipeline_svg': None,
                'selected_pipeline_svg_name': None,
                'selected_pipeline_svg_updated_at': None,
                'params_json': None,
            }
        return response

    def read_status_and_log(base_path: Path, read_log: bool = True):
        result = {
            'status': None,
            'log': None,
            'log_available': False
        }

        if not base_path.exists() or not base_path.is_dir():
            return result

        status_path = base_path / 'status.txt'
        log_path = base_path / 'log.txt'

        if status_path.exists():
            try:
                result['status'] = status_path.read_text(encoding='utf-8', errors='ignore').strip()
            except Exception:
                result['status'] = None

        if log_path.exists():
            result['log_available'] = True
            if read_log:
                try:
                    result['log'] = log_path.read_text(encoding='utf-8', errors='ignore')
                except Exception:
                    result['log'] = None

        return result

    hpo_path = workspace_sft_path / 'hpo'
    execution_path = workspace_sft_path / 'execution'

    hpo_data = read_status_and_log(hpo_path, read_log=True)
    execution_data = {
        'status': None,
        'log': None,
        'log_available': False
    }

    hpo_succeeded = bool(hpo_data['status'] and hpo_data['status'].strip().lower() == 'success')

    if include_execution and hpo_succeeded:
        execution_data = read_status_and_log(execution_path, read_log=include_execution_log)
        # Read trained model path and accuracy if available
        execution_data['model_path'] = read_text_file(execution_path / 'trained_model_path.txt')
        execution_data['accuracy'] = read_text_file(execution_path / 'trained_model_accuracy.txt')

    # Detect approval state using the resolved step directory
    approval_needed = (workspace_sft_path / 'approval_needed.txt').exists()
    approved = (workspace_sft_path / 'approved.txt').exists()

    response = {
        'success': True,
        'project_name': project_name,
        'hpo': hpo_data,
        'execution': execution_data,
        'approval_needed': approval_needed,
        'approved': approved,
    }

    if include_artifacts and hpo_succeeded:
        artifacts: dict[str, str | None] = {}
        insights_md_path = project_path / 'workspace' / 'insights.md'
        svg_path = project_path / 'workspace' / 'autoadapt_selected_pipeline.svg'
        params_path = project_path / 'workspace' / 'params.json'

        if insights_md_path.exists():
            try:
                artifacts['insights_markdown'] = insights_md_path.read_text(encoding='utf-8', errors='ignore')
            except Exception:
                artifacts['insights_markdown'] = None
        else:
            artifacts['insights_markdown'] = None

        if svg_path.exists():
            try:
                svg_bytes = svg_path.read_bytes()
                svg_base64 = base64.b64encode(svg_bytes).decode('utf-8')
                artifacts['selected_pipeline_svg'] = f"data:image/svg+xml;base64,{svg_base64}"
                artifacts['selected_pipeline_svg_name'] = svg_path.name
                artifacts['selected_pipeline_svg_updated_at'] = datetime.fromtimestamp(svg_path.stat().st_mtime).isoformat()
            except Exception:
                artifacts['selected_pipeline_svg'] = None
                artifacts['selected_pipeline_svg_name'] = None
                artifacts['selected_pipeline_svg_updated_at'] = None
        else:
            artifacts['selected_pipeline_svg'] = None
            artifacts['selected_pipeline_svg_name'] = None
            artifacts['selected_pipeline_svg_updated_at'] = None

        if params_path.exists():
            try:
                artifacts['params_json'] = params_path.read_text(encoding='utf-8', errors='ignore')
            except Exception:
                artifacts['params_json'] = None
        else:
            artifacts['params_json'] = None

        response['artifacts'] = artifacts

    return response


@app.post("/api/approve_finetuning/{project_name}")
async def approve_finetuning(project_name: str, step_name: str = "sft"):
    """Write the approval file so the executor can proceed with finetuning."""
    project_path = BACKEND_DIR / 'projects' / project_name

    if not project_path.exists() or not project_path.is_dir():
        raise HTTPException(status_code=404, detail={
            'success': False,
            'error': f'Project "{project_name}" not found.',
        })

    approval_dir = project_path / 'workspace' / step_name
    approval_dir.mkdir(parents=True, exist_ok=True)
    approved_file = approval_dir / 'approved.txt'
    approved_file.write_text('True', encoding='utf-8')

    return {'success': True, 'message': f'Finetuning approved for step "{step_name}".'}


@app.post("/api/save_config")
async def save_config(
    config: str = Form(...),
    user_preference_content: str = Form(default=''),
    trainDataset: Optional[UploadFile] = File(default=None),
    testDataset: Optional[UploadFile] = File(default=None),
    acgGraph: Optional[UploadFile] = File(default=None),
    ragDocumentsFile: Optional[UploadFile] = File(default=None),
    ragTestDatasetFile: Optional[UploadFile] = File(default=None)
):
    print("=" * 80)
    print("🎯 save_config endpoint called!")
    print(f"📦 Config string length: {len(config) if config else 0}")
    print(f"📝 User preference length: {len(user_preference_content) if user_preference_content else 0}")
    print(f"📁 Train dataset: {trainDataset.filename if trainDataset and trainDataset.filename else 'None'}")
    print(f"📁 Test dataset: {testDataset.filename if testDataset and testDataset.filename else 'None'}")
    print(f"📁 ACG Graph: {acgGraph.filename if acgGraph and acgGraph.filename else 'None'}")
    print(f"📁 RAG Documents: {ragDocumentsFile.filename if ragDocumentsFile and ragDocumentsFile.filename else 'None'}")
    print(f"📁 RAG Test Dataset: {ragTestDatasetFile.filename if ragTestDatasetFile and ragTestDatasetFile.filename else 'None'}")
    print("=" * 80)
    
    try:
        config_data = json.loads(config)

        config_data["general"]["project_path"] = str(BACKEND_DIR / 'projects' / config_data["general"]["project_path"])
        files_received = {}

        if trainDataset and trainDataset.filename:
            files_received['trainDataset'] = trainDataset.filename
        
        if testDataset and testDataset.filename:
            files_received['testDataset'] = testDataset.filename
        
        project_path = config_data['general']['project_path']
        project_name = os.path.basename(project_path)
        
        os.makedirs(project_path, exist_ok=True)
        os.makedirs(os.path.join(project_path, 'conf'), exist_ok=True)
        os.makedirs(os.path.join(project_path, 'data'), exist_ok=True)
        
        if trainDataset and trainDataset.filename:
            train_file_path = os.path.join(project_path, 'data', trainDataset.filename)
            with open(train_file_path, 'wb') as f:
                content = await trainDataset.read()
                f.write(content)
        
        if testDataset and testDataset.filename:
            test_file_path = os.path.join(project_path, 'data', testDataset.filename)
            with open(test_file_path, 'wb') as f:
                content = await testDataset.read()
                f.write(content)
        
        # Save RAG documents file if provided
        if ragDocumentsFile and ragDocumentsFile.filename:
            rag_docs_path = os.path.join(project_path, 'data', ragDocumentsFile.filename)
            with open(rag_docs_path, 'wb') as f:
                content = await ragDocumentsFile.read()
                f.write(content)
            files_received['ragDocumentsFile'] = ragDocumentsFile.filename
        
        # Save RAG test dataset file if provided
        if ragTestDatasetFile and ragTestDatasetFile.filename:
            rag_test_path = os.path.join(project_path, 'data', ragTestDatasetFile.filename)
            with open(rag_test_path, 'wb') as f:
                content = await ragTestDatasetFile.read()
                f.write(content)
            files_received['ragTestDatasetFile'] = ragTestDatasetFile.filename
        
        pref_file_path = os.path.join(project_path, 'conf', 'user_preference.md')
        with open(pref_file_path, 'w') as f:
            f.write(user_preference_content)
        
        # Handle ACG graph: save uploaded ACG and/or create modified ACG with correct root for adaptation technique
        adaptation_technique = config_data.get('general', {}).get('adaptation_technique', '')
        acg_base_path = None
        
        # Save uploaded ACG graph file if provided
        if acgGraph and acgGraph.filename:
            acg_file_path = os.path.join(project_path, 'data', acgGraph.filename)
            with open(acg_file_path, 'wb') as f_acg:
                content = await acgGraph.read()
                f_acg.write(content)
            files_received['acgGraph'] = acgGraph.filename
            acg_base_path = acg_file_path
        
        if adaptation_technique:
            # Determine which ACG to use as base
            if acg_base_path is None:
                src_dir = Path(__file__).parent.parent.parent.parent / 'src'
                default_acg_path = src_dir / 'autoadapt' / 'config' / 'ACG.json'
                if default_acg_path.exists():
                    acg_base_path = str(default_acg_path)
            
            if acg_base_path and os.path.exists(acg_base_path):
                with open(acg_base_path, 'r') as f_acg:
                    acg_data = json.load(f_acg)
                # Set the root to the chosen adaptation technique
                acg_data['root'] = adaptation_technique
                modified_acg_path = os.path.join(project_path, 'data', 'ACG_modified.json')
                with open(modified_acg_path, 'w') as f_acg:
                    json.dump(acg_data, f_acg, indent=2)
                config_data['general']['adapt_config_graph_path'] = modified_acg_path
                print(f"\u2705 Modified ACG saved with root='{adaptation_technique}' at: {modified_acg_path}")
            else:
                print(f"\u26a0\ufe0f No ACG base file found for modification")
            
            # Remove adaptation_technique from config (not a standard config key)
            config_data['general'].pop('adaptation_technique', None)

        # For RAG, ensure data.dataset_name_or_path and column fields use the test dataset
        if adaptation_technique == 'rag':
            rag_data = config_data.get('rag_data', {})
            rag_test_dataset = rag_data.get('test_dataset', '')
            if rag_test_dataset and 'data' in config_data:
                if not config_data['data'].get('dataset_name_or_path') or \
                        config_data['data']['dataset_name_or_path'].endswith('train_dataset.csv'):
                    config_data['data']['dataset_name_or_path'] = rag_test_dataset
                    config_data['data']['dataset_format'] = rag_data.get('test_dataset_format', 'csv')
                    config_data['data']['input_column'] = rag_data.get('test_input_column', '')
                    config_data['data']['response_column'] = rag_data.get('test_output_column', '')
                    print(f"✅ RAG mode: set data.dataset_name_or_path to test dataset: {rag_test_dataset}")
        
        class NoQuoteDumper(yaml.SafeDumper):
            pass
        
        def str_representer(dumper, data):
            if '${' in data and '}' in data:
                return dumper.represent_scalar('tag:yaml.org,2002:str', data, style='')
            return dumper.represent_scalar('tag:yaml.org,2002:str', data)
        
        NoQuoteDumper.add_representer(str, str_representer)
        
        config_file_path = os.path.join(project_path, 'conf', 'config.yaml')
        with open(config_file_path, 'w') as f:
            yaml.dump(config_data, f, Dumper=NoQuoteDumper, default_flow_style=False, sort_keys=False, allow_unicode=True)
        
        return {
            'success': True,
            'message': 'Configuration and files saved successfully',
            'config': config_data,
            'files': files_received,
            'project_path': project_path,
            'config_file': config_file_path
        }
        
    except Exception as e:
        print(f"❌ ERROR in save_config: {str(e)}")
        print(f"❌ Error type: {type(e).__name__}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail={
            'success': False,
            'error': str(e)
        })


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='0.0.0.0', port=5001)


