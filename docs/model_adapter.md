# Connect an LLM

Each model call represents one decision. The runner supplies the full history allowed for that block and validates the answer before generating an outcome. The adapter is stateless between calls.

## A chat-completions endpoint

Provide a full endpoint URL and a model ID through environment variables. Set **METACOG_API_KEY** through your local environment if your server requires bearer authentication. Use a trusted endpoint and keep credentials outside the repository.

```bash
export METACOG_ENDPOINT="https://your-server.example/v1/chat/completions"
export METACOG_MODEL="your-model"

# First estimate the number of requests. This command stays offline.
python -m metacog_bench run --task setting3 --blocks 4 --plan

# Then send the requests. A fresh output directory is created for each run.
python -m metacog_bench run --task setting3 --blocks 4 --max-calls 120
```

The built-in adapter sends one non-streaming POST per decision and reads text from <code>choices[0].message.content</code>. It sends a temperature only when you set one. It neither logs the request or response nor follows redirects. Use <code>--timeout 120</code> for slower inference. The CLI accepts <code>--temperature</code>, <code>--model-version</code> and <code>--thinking</code>. The last two are descriptive metadata. Set the actual reasoning option on your server or through its model-specific adapter.

For a server that accepts extra JSON fields, pass them with <code>ChatModel.from_env(options={...})</code>. When publishing a study, record any additional inference settings separately. The report manifest omits credentials, URLs and arbitrary request options.

## Any Python callable

Use an existing SDK, a local inference engine or your own wrapper. The only input is a fresh list of system and user messages.

```python
from metacog_bench import compare, evaluate

def run_with(my_inference_function):
    def choose(messages):
        return my_inference_function(messages)  # final text or parsed decision dict

    run = evaluate(
        choose, task="setting3", blocks=8, seed=17,
        model_id="my-model", model_version="checkpoint-3",
        thinking="on", max_calls=240,
    )
    return compare(run, output="outputs/checkpoint-3")
```

Hold model version, temperature, reasoning mode and output limits fixed across prompt conditions. To isolate an ON/OFF effect, rerun the same Native prompt with only the provider’s reasoning setting changed. Use fresh adapter state and output paths. An instruction to “think harder” changes the prompt.

## Response contract

| Task | Native | Meta-M and Meta-M+C |
|:--|:--|:--|
| Two arms | JSON with an integer choice 1–2 | JSON with <code>estimated_better_arm</code> and <code>more_uncertain_arm</code> |
| Four arms | JSON with an integer choice 1–4 | JSON with <code>estimated_best_arm</code> and <code>most_uncertain_arm</code> |
| Five arms | One <code>&lt;Answer&gt;blue&lt;/Answer&gt;</code> tag, using the chosen color | JSON with <code>estimated_better_arm</code> and <code>more_uncertain_arm</code> as colors |

Every metacognitive response also needs <code>choice</code>, <code>confidence</code> in [0, 1], and <code>decision_mode</code> equal to <code>exploration</code> or <code>exploitation</code>. Only the two judgment fields may use <code>unclear</code>. Here is a valid two-arm response.

```json
{"estimated_better_arm": 1, "more_uncertain_arm": 2, "decision_mode": "exploration", "confidence": 0.63, "choice": 2}
```

The five-arm EE-balance and K24 conditions also use the answer tag. K24 can emit text before the single tag. A Python callable may instead return a parsed dictionary. The runner retains only recognized fields. Invalid responses stop the run at the affected trial without repair or automatic retry. The one-call-per-trial budget excludes any retries a custom client performs.

[Exact messages](../prompts/) · [Model examples](../examples/) · [Output files](data_format.md)
