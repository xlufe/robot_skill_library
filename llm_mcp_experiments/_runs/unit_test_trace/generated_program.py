import json, os
log = os.environ.get('RSL_CALL_LOG')
if log:
    with open(log, 'a', encoding='utf-8') as f:
        f.write(json.dumps({'layer': 'generated_code_mcp', 'call_id': 'call_1',
                             'context_id': 'ctx', 'skill_id': 'common.math.normalize_vector',
                             'inputs': {'vector': [3.0, 4.0, 0.0]},
                             'outputs': {'unit_vector': [0.6, 0.8, 0.0]},
                             'status': 'success', 'run_id': 'run-1', 'error': '',
                             'execution_time_ms': 1.0}) + '\n')
print('ok')
