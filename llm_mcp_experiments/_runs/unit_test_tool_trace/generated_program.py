import json, os
lines = json.loads('[{"layer": "generated_code_mcp", "call_id": "call_a56ef4556578", "tool_name": "create_context", "arguments": {}, "result": {"context_id": "ctx-1"}, "status": "success", "context_id": "ctx-1", "run_id": null, "error": "", "execution_time_ms": 0.5, "execution_time_s": 0.0005}, {"layer": "generated_code_mcp", "call_id": "call_1", "tool_name": "execute_skill", "arguments": {"skill_id": "common.math.normalize_vector", "inputs": {"vector": [3.0, 4.0, 0.0]}, "context_id": "ctx-1"}, "result": {"run_id": "run-1", "result": {"status": "success", "outputs": {"unit_vector": [0.6, 0.8, 0.0], "norm": 5.0}, "error": ""}}, "status": "success", "context_id": "ctx-1", "run_id": "run-1", "error": "", "execution_time_ms": 1.2, "execution_time_s": 0.0012, "skill_id": "common.math.normalize_vector", "inputs": {"vector": [3.0, 4.0, 0.0]}, "outputs": {"unit_vector": [0.6, 0.8, 0.0], "norm": 5.0}}, {"layer": "generated_code_mcp", "call_id": "call_1f246c3dfac7", "tool_name": "close_context", "arguments": {"context_id": "ctx-1"}, "result": {"closed": true}, "status": "success", "context_id": "ctx-1", "run_id": null, "error": "", "execution_time_ms": 0.5, "execution_time_s": 0.0005}]')
log = os.environ.get('RSL_CALL_LOG')
if log:
    with open(log, 'a', encoding='utf-8') as f:
        for item in lines:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
print('ok')
