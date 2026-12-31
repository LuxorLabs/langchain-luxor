# langchain-luxor

`langchain-luxor` lets a [LangChain Deep Agent](https://docs.langchain.com/oss/python/deepagents/overview) run commands and work with files in a [Luxor sandbox](https://luxor.ai/docs/sandbox), a temporary Linux VM.

## Install

Requires Python 3.11 or later.

```bash
pip install langchain-luxor
```

## Set your API key

[Create an API key](https://luxor.ai/docs/account/api-keys) and export it:

```bash
export LUXOR_API_KEY="lx_your_api_key"
```

## Use it with a Deep Agent

This example uses an Anthropic model, so it also needs `ANTHROPIC_API_KEY`.

```python
from deepagents import create_deep_agent
from luxor_ai import Sandbox

from langchain_luxor import LuxorSandbox

with Sandbox.create(wait=False) as sandbox:
    sandbox.wait_ready()
    agent = create_deep_agent(
        model="anthropic:claude-sonnet-5-6",
        backend=LuxorSandbox(sandbox=sandbox),
    )
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "Write a Python script that prints 10 primes, then run it."}]}
    )
    print(result["messages"][-1].text)
```

## Use the backend on its own

```python
from luxor_ai import Sandbox

from langchain_luxor import LuxorSandbox

with Sandbox.create(wait=False) as sandbox:
    sandbox.wait_ready()
    backend = LuxorSandbox(sandbox=sandbox)
    backend.upload_files([("/tmp/hello.py", b"print('hello')")])
    result = backend.execute("python3 /tmp/hello.py")
    print(result.output, result.exit_code)
```

- Stderr follows stdout, inside a `<stderr>` tag.
- A command that times out returns its output so far and exit code 124.
- Output above 10 MiB per stream is cut, and `truncated` is set.
- `execute()` raises `luxor_ai.SandboxError` if the sandbox cannot be reached or has ended.

## Clean up

The `with` block terminates the sandbox when it exits. Waiting inside the block, not in `create()`, also covers a sandbox that fails to start. If you create a sandbox without `with`, call `sandbox.terminate()`. `LuxorSandbox` never terminates it for you.

A sandbox you leave running reaches its time limit, 30 minutes by default, and is then paused, not deleted.

## Settings

`LuxorSandbox` takes two arguments:

| Argument  | Default  | Meaning                                                                       |
| --------- | -------- | ----------------------------------------------------------------------------- |
| `sandbox` | required | The Luxor sandbox to use.                                                     |
| `timeout` | `1800`   | Seconds a command may run when the call sets no timeout. `0` means no limit. |

Set everything else when you create the sandbox. For example, this one lives for two hours, has a 20 GiB disk and accepts no inbound connections:

```python
from luxor_ai import Sandbox

with Sandbox.create(wait=False, max_duration=7200, disk_size_gb=20, allow_inbound=False) as sandbox:
    sandbox.wait_ready()
    print(sandbox.id)
```

See [all create options](https://luxor.ai/docs/sandbox/sessions#create-a-session). If you use your own image, it needs `bash` and `python3`.

## Development

Requires pip 25.1 or later.

```bash
pip install -e . --group dev
ruff check . && ruff format --check . && mypy langchain_luxor tests
pytest tests/unit_tests
```

The integration tests include LangChain's standard sandbox suite. They create sandboxes in your workspace and terminate them:

```bash
LUXOR_API_KEY="lx_your_api_key" pytest tests/integration_tests
```

## License

[MIT](LICENSE)
