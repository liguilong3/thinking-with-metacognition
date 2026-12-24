"""Pass a stateless message-to-text callable from any local inference stack."""

from metacog_bench import compare, evaluate


def study(infer, *, model_id, version, thinking, output):
    """Run four matched blocks per prompt. This makes 120 calls to infer."""

    def choose(messages):
        # Extract the final text here if your client returns a response object.
        # Do not append conversation memory or expose hidden task state.
        return infer(messages)

    run = evaluate(
        choose,
        task="setting3",
        model_id=model_id,
        model_version=version,
        thinking=thinking,
        blocks=4,
        seed=7,
        max_calls=120,
    )
    return compare(run, output=output)
