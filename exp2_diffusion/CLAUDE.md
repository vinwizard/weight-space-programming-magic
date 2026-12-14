# exp2_diffusion/: name what a diffusion model draws from its weights

Published evidence, no code. Three small DDPMs (23,824 weights each) for 12 x 12 images of circles, squares or
triangles. Astra got the weights as text, with no tools and no forward-pass calculation. Method, results and the source
of every number: [`README.md`](README.md).

```
exp2_diffusion/
  networks/
    description.txt            start of every prompt: DDPM, noise schedule, network formula
    <id>_weights.txt           weights as shown to Astra (3 decimals)
    <id>.npz                   full precision: W1, b1, W2, b2, W3, b3
    training/<shape>_s0.json   training record and loss curve
  runs/
    <shape>/                   circle, square, triangle: one call each
      prompt.txt, instructions.md, events.jsonl, answer.md, run.json, stderr.log
    loop.log
  eval/
    answer_key.json            <id> -> shape, and a check of sample quality
    scores.json                per run: true shape, guess, correct, confidence, usage
    samples/<id>.txt           8 generated samples as ASCII art (Astra never saw them)
    samples.png                training images, samples and Astra's drawing side by side
```

- Networks have random ids and runs have shape names. `eval/answer_key.json` maps one to the other.
- The training and scoring code was not released. Other folders do not use these networks.
