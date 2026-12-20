"""The reward interface. laser ships no rewards: each experiment writes its own in experiments/<name>/eval/.

    from laser import register_reward

    @register_reward("my_reward")
    def my_reward(record, response, **params) -> float:      # record: {"prompt", "response"?, "meta"}; params: Stage.reward_params
        ...

Pass it to a stage as Stage(reward="my_reward" or my_reward, reward_params={...}). Methods that train against a reward (grpo and its variants)
call it once per sampled response. The `reward_mean` evaluator scores the eval set with the same function: EvalSpec(params=dict(reward=...)).
"""
