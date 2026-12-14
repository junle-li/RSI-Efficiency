"""API boundary for the replicated offline ACE learner."""

def timed_llm_call(client, api_provider, model, prompt, role, call_id, max_tokens=4096,
                   log_dir=None, use_json_mode=False, **kwargs):
    return client(prompt, role=role, call_id=call_id, max_tokens=max_tokens, json_mode=use_json_mode)
