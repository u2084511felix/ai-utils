

# Human Review of test files (last updated 10/27/2026)
[x] conftest.py
[x] test_budget.py
[x] test_clients.py
[ ] test_diffs.py
[ ] test_embeddings.py
[ ] test_generate.py
[ ] test_helpers.py
[ ] test_models.py
[ ] test_pricing.py
[ ] test_refactor_function_call.py
[ ] test_speech_web.py
[ ] test_structured_output.py

# Expose retry and 429 errors
[x] Return attempt records on ClientReply. One per attempt: status code, error type, duration, retry delay. Include them on failed replies too. (retries.py 150–238)
[x] Report capacity wait per attempt. Seconds spent in start_call/start_sync waiting for a token window. (budget.py 210–246)
[x] Return each call's cost. finish_call returns the amount it settled; ClientReply gets cost_usd and unresolved_usd. (budget.py 253–279)
[x] Make the retry wait injectable. make_request_runner(wait=..., wait_sync=...), defaulting to the control functions, so a retry can run without sleeping. Setting max_wait=0 doesn't work: a longer Retry-After cancels the retry. (retries.py 85–90, 190, 235)
[x] Stop creating SDK clients at import. Default client/async_client to None in make_client and build them inside, so import aiutils works without OPENAI_API_KEY and clients don't share SDK instances. (clients.py 357–358)
