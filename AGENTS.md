# AI Agent Context

This project was generated from an n8n workflow called "AI Agent workflow".

## Project Structure

- `workflow.py` — Main workflow with `@step` decorated functions
- `config.py` — All configurable parameters (URLs, API keys, etc.)
- `requirements.txt` — Python dependencies
- `n8ntocode.json` — Metadata for visual workflow rendering

## SDK Conventions

- Each step is a function decorated with `@step("Name", depends_on=previous_step)`
- Steps receive `data` from their dependency and return data for the next step
- Use `http.get()`, `http.post()`, etc. for HTTP calls
- Configure everything via `config.py`, not hardcoded values
- The workflow runs steps in dependency order via `workflow.run()`

## How to Add a New Step

1. Define a new function with the `@step` decorator:
   ```python
   @step("My New Step", depends_on=previous_step)
   def my_new_step(data):
       # Your logic here
       return result
   ```
2. Set `depends_on` to the step function it should follow
3. Add any new config values to `config.py`
4. Add any new dependencies to `requirements.txt`

## Workflow Steps

- `workflow_trigger` — Workflow trigger (manual_trigger)
- `ai_agent1` — AI Agent1 (ai_agent)
- `ai_agent2` — AI Agent2 (ai_agent)
- `openai_chat_model` — OpenAI Chat Model (openai)
- `openai_chat_model1` — OpenAI Chat Model1 (openai)
- `openai_chat_model2` — OpenAI Chat Model2 (openai)
- `get_or_create_wallet` — Get or create wallet (crossmint_wallets)
- `webhook` — Webhook (webhook_trigger)
- `create_transfer` — Create transfer (crossmint_wallets)
- `code_tool` — Code Tool (tool_code)
- `get_balance` — Get balance (crossmint_wallets)
- `code_tool1` — Code Tool1 (tool_code)
- `structured_output_parser1` — Structured Output Parser1 (output_parser_structured)
- `basic_llm_chain` — Basic LLM Chain (llm_chain)
- `openai_chat_model3` — OpenAI Chat Model3 (openai)
- `basic_llm_chain1` — Basic LLM Chain1 (llm_chain)
- `openai_chat_model4` — OpenAI Chat Model4 (openai)
- `structured_output_parser` — Structured Output Parser (output_parser_structured)
- `respond_to_webhook` — Respond to Webhook (respond_to_webhook)
