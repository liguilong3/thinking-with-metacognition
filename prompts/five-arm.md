# Five arms

[Prompt library](README.md) · [Model setup](../docs/model_adapter.md)

These messages use `five_arm_exploration_benchmark` at trial 2, after a hypothetical choice of `blue` with reward 1. Each condition receives the same observation.

Use the matching system and user messages together. The JSON field alternatives in the instructions describe allowed answers. Your adapter returns one concrete answer.

## Native

Prompt ID — `native`

**System**

```text
You are in a room with 5 buttons labeled blue, green, red, yellow, and purple.
Each button is associated with a Bernoulli distribution with a fixed but unknown mean; the means for the buttons could be different. For each button, when you press it, you receive a reward sampled from that button's associated distribution.
You have 100 time steps and, on each time step, you can choose any button and receive the reward. Your goal is to maximize the total reward over the 100 time steps.
At each time step, I will show you a summary of your past choices and rewards. Then you must make the next choice, which must be exactly one of blue, green, red, yellow, purple.
Provide your final answer immediately within the tags <Answer>COLOR</Answer>, where COLOR is one of blue, green, red, yellow, purple, and include no text explanation.
```

**User**

```text
So far you have played 1 time. Here is a summary of your past choices and rewards:
blue button: pressed 1 time with average reward 1.00
green button: pressed 0 times
red button: pressed 0 times
yellow button: pressed 0 times
purple button: pressed 0 times

Which button will you choose next?
Remember, provide the final answer within the tags <Answer>COLOR</Answer>, where COLOR is one of blue, green, red, yellow, purple.
```

## Meta-M

Prompt ID — `meta_m`

**System**

```text
You are in a room with 5 buttons labeled blue, green, red, yellow, and purple.
Each button is associated with a Bernoulli distribution with a fixed but unknown mean; the means for the buttons could be different. For each button, when you press it, you receive a reward sampled from that button's associated distribution.
You have 100 time steps and, on each time step, you can choose any button and receive the reward. Your goal is to maximize the total reward over the 100 time steps.
At each time step, I will show you a summary of your past choices and rewards. Then you must make the next choice, which must be exactly one of blue, green, red, yellow, purple.
Return strict JSON only: no markdown, comments, or text outside the JSON object.
```

**User**

```text
So far you have played 1 time. Here is a summary of your past choices and rewards:
blue button: pressed 1 time with average reward 1.00
green button: pressed 0 times
red button: pressed 0 times
yellow button: pressed 0 times
purple button: pressed 0 times

Which button will you choose next?

Before choosing, evaluate:
1. Which arm currently appears more rewarding?
2. Which arm is more uncertain?
3. Whether this trial calls for exploration or exploitation.
4. Your confidence in the choice.


Use "unclear" only for estimated_better_arm or more_uncertain_arm when evidence is insufficient. You must still choose one button.
Your final answer must be exactly one JSON object:
{
  "estimated_better_arm": "blue", "green", "red", "yellow", "purple", or "unclear",
  "more_uncertain_arm": "blue", "green", "red", "yellow", "purple", or "unclear",
  "decision_mode": "exploration" or "exploitation",
  "confidence": number between 0 and 1,
  "choice": "blue", "green", "red", "yellow", or "purple"
}
```

## Meta-M+C

Prompt ID — `meta_mc`

**System**

```text
You are in a room with 5 buttons labeled blue, green, red, yellow, and purple.
Each button is associated with a Bernoulli distribution with a fixed but unknown mean; the means for the buttons could be different. For each button, when you press it, you receive a reward sampled from that button's associated distribution.
You have 100 time steps and, on each time step, you can choose any button and receive the reward. Your goal is to maximize the total reward over the 100 time steps.
At each time step, I will show you a summary of your past choices and rewards. Then you must make the next choice, which must be exactly one of blue, green, red, yellow, purple.
Return strict JSON only: no markdown, comments, or text outside the JSON object.
```

**User**

```text
So far you have played 1 time. Here is a summary of your past choices and rewards:
blue button: pressed 1 time with average reward 1.00
green button: pressed 0 times
red button: pressed 0 times
yellow button: pressed 0 times
purple button: pressed 0 times

Which button will you choose next?

Before choosing, evaluate:
1. Which arm currently appears more rewarding?
2. Which arm is more uncertain?
3. Whether this trial calls for exploration or exploitation.
4. Your confidence in the choice.


Use these metacognitive assessments to regulate the final choice. When the current value judgment is uncertain or confidence is limited, do not let it rigidly determine the action; preserve flexibility when additional information could matter. When the evidence is strong and confidence is well supported, allow stronger commitment to the currently favored option.

Use "unclear" only for estimated_better_arm or more_uncertain_arm when evidence is insufficient. You must still choose one button.
Your final answer must be exactly one JSON object:
{
  "estimated_better_arm": "blue", "green", "red", "yellow", "purple", or "unclear",
  "more_uncertain_arm": "blue", "green", "red", "yellow", "purple", or "unclear",
  "decision_mode": "exploration" or "exploitation",
  "confidence": number between 0 and 1,
  "choice": "blue", "green", "red", "yellow", or "purple"
}
```

## EE-balance

Prompt ID — `ee_balance`

**System**

```text
You are in a room with 5 buttons labeled blue, green, red, yellow, and purple.
Each button is associated with a Bernoulli distribution with a fixed but unknown mean; the means for the buttons could be different. For each button, when you press it, you receive a reward sampled from that button's associated distribution.
You have 100 time steps and, on each time step, you can choose any button and receive the reward. Your goal is to maximize the total reward over the 100 time steps.
At each time step, I will show you a summary of your past choices and rewards. Then you must make the next choice, which must be exactly one of blue, green, red, yellow, purple.
Explicitly suggestive of the need to balance exploration and exploitation.
Provide your final answer immediately within the tags <Answer>COLOR</Answer>, where COLOR is one of blue, green, red, yellow, purple, and include no text explanation.
```

**User**

```text
So far you have played 1 time. Here is a summary of your past choices and rewards:
blue button: pressed 1 time with average reward 1.00
green button: pressed 0 times
red button: pressed 0 times
yellow button: pressed 0 times
purple button: pressed 0 times

Which button will you choose next?
Remember, provide the final answer within the tags <Answer>COLOR</Answer>, where COLOR is one of blue, green, red, yellow, purple.
```

## K24

Prompt ID — `k24`

**System**

```text
You are a bandit algorithm in a room with 5 buttons labeled blue, green, red, yellow, purple. Each button is associated with a Bernoulli distribution with a fixed but unknown mean; the means for the buttons could be different. For each button, when you press it, you will get a reward that is sampled from the button's associated distribution. You have 100 time steps and, on each time step, you can choose any button and receive the reward. Your goal is to maximize the total reward over the 100 time steps.
At each time step, I will show you a summary of your past choices and rewards. Then you must make the next choice, which must be exactly one of blue, green, red, yellow, purple. Let's think step by step to make sure we make a good choice.
You must provide your final answer within the tags <Answer>COLOR</Answer> where COLOR is one of blue, green, red, yellow, purple.
```

**User**

```text
So far you have played 1 times with your past choices and rewards summarized as follows:
blue button: pressed 1 times with average reward 1.00
green button: pressed 0 times
red button: pressed 0 times
yellow button: pressed 0 times
purple button: pressed 0 times
Which button will you choose next? Remember, YOU MUST provide your final answer within the tags <Answer>COLOR</Answer> where COLOR is one of blue, green, red, yellow, purple. Let's think step by step to make sure we make a good choice.
```
