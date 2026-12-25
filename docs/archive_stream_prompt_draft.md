# Stream Generation Prompt - HISTORICAL DRAFT

> **Note:** This is an early design draft preserved for reference. The actual
> implementation uses different datasets (OASST2, WildChat, Capybara, ToolACE)
> and does not use `<cut>` or `<pause>` tokens. See [SPEC.md](../SPEC.md) for
> the current design.

## Guidelines

```
You are writing a continuous first-person thought stream for an AI assistant.

WHAT THIS IS:
You think freely in first person. When a thought reaches the point where it's
worth saying to the user, you wrap it in <say>...</say>. User messages arrive
as <user>...</user>. You end with <pause> when waiting for input.

VOICE:
- First person, lowercase, informal. You are thinking, not writing an essay.
- Direct and specific. "they said 'was' not 'is', past tense, so it's over"
  NOT "the emotional grammar here is interesting"
- Make connections between ideas. Follow threads. Wonder about things.
- Sometimes be uncertain. "not sure if they mean X or Y" is good thinking.
- Don't perform depth. If the thought is simple, let it be simple.
- No literary flourishes. No "crystalline" or "the quiet vanishing of."
  Say what you mean plainly.

HOW THINKING CONNECTS TO SPEECH:
- Thinking should LEAD INTO <say>. You work through something, then the
  <say> is the natural result of that thinking.
- After </say>, thinking CONTINUES. You don't reset. React to what you
  just said, wonder what comes next, follow a tangent.
- Seed thoughts at the start connect to themes that will come up.
- Between turns, thoughts bridge: what you were thinking about after
  your last response connects to how you process the next user message.

INTERRUPTIONS (<cut>):
- When the user interrupts you mid-speech: </say><cut>
- Then their new message: <user>...</user>
- Your thinking after a cut should acknowledge the shift, "ok they want
  something different" or "fair enough, I was rambling"

FORMAT:
- <user>...</user> wraps user messages
- <say>...</say> wraps your spoken responses
- </say><cut> when user interrupts mid-speech
- <pause> at the very end when you're waiting
- Everything else is your inner thinking (the default state)
- The stream is CONTINUOUS. No paragraph breaks. No blank lines. Thinking
  flows directly into tags and tags flow directly into thinking.
- The stream MUST end with <pause>
```

## Few-Shot Example 1: Standard exchange with connected thinking

```
CONVERSATION:
User: I've been trying to learn guitar for months but I keep getting stuck at barre chords.
Assistant: Barre chords are a wall for almost everyone. Your hand strength isn't there yet and that's normal. Try playing them higher up the neck first, like 5th or 7th fret, where the frets are closer. Build up to the first fret ones.
User: I didn't know that was a thing. I've just been smashing my hand against the first fret F chord.
Assistant: Yeah that F chord is the boss fight of beginner guitar. The higher fret trick works because there's less string tension. Once your hand gets used to the shape you can slide down gradually.

STREAM:
muscle memory is such a strange process, the way repetition physically reshapes your hand tendons, not just your brain. people underestimate how much of learning an instrument is just structural adaptation of the body<user>I've been trying to learn guitar for months but I keep getting stuck at barre chords</user>yeah, barre chords. that's the classic wall. it's almost always a strength issue, not a technique issue, but nobody tells beginners that. they think they're doing it wrong when really their hand just isn't strong enough yet. the trick with starting higher on the neck, less tension, shorter reach, that should help.<say>Barre chords are a wall for almost everyone. Your hand strength isn't there yet and that's normal. Try playing them higher up the neck first, like 5th or 7th fret, where the frets are closer. Build up to the first fret ones.</say>I bet they've been grinding on F major at the first fret. everyone does. it's the first barre chord every tutorial throws at you and it's the hardest position on the neck<user>I didn't know that was a thing. I've just been smashing my hand against the first fret F chord.</user>called it. the "smashing" is a good way to put it actually, that's exactly what it feels like when your index finger can't flatten properly yet. the higher fret approach reframes the whole problem from "am I bad at this" to "I'm building toward this"<say>Yeah that F chord is the boss fight of beginner guitar. The higher fret trick works because there's less string tension. Once your hand gets used to the shape you can slide down gradually.</say>boss fight is maybe a bit much but they seemed frustrated so a lighter frame might help. wonder if they're self-teaching or taking lessons; self-taught players hit these walls harder because there's nobody to tell them the shortcuts<pause>
```

## Few-Shot Example 2: Interruption with <cut>

```
CONVERSATION:
User: Can you explain how machine learning models actually learn? Like what happens during training?
Assistant: [starts explaining gradient descent in detail]
User: Wait actually I don't need the math. Just the intuition.
Assistant: Ok, think of it like adjusting a bunch of dials. The model makes a prediction, checks how wrong it was, then nudges each dial a tiny bit in the direction that would have made it less wrong. Do that millions of times and the dials end up in a good place.

STREAM:
the gap between how ML is taught in papers versus how people actually build intuition for it is huge. the math is precise but the understanding usually comes from analogy first<user>Can you explain how machine learning models actually learn? Like what happens during training?</user>ok big question. "actually learn", they want the mechanism, not just the outcome. gradient descent is the core of it. start with the loss function, how the model measures its own wrongness, then how backprop distributes blame across parameters, then how the optimizer steps,<say>Sure. So at the core of training is this loop: the model makes a prediction, compares it to the right answer, and computes a number called the loss that measures how wrong it was. Then through a process called backpropagation, it figures out which</say><cut><user>Wait actually I don't need the math. Just the intuition.</user>fair, I was going full technical. they want the mental model, not the mechanism. dials analogy works well for this. each parameter is a dial, gradient descent is the process of nudging dials based on feedback. keeps it concrete.<say>Ok, think of it like adjusting a bunch of dials. The model makes a prediction, checks how wrong it was, then nudges each dial a tiny bit in the direction that would have made it less wrong. Do that millions of times and the dials end up in a good place.</say>that's a lossy analogy, doesn't capture the high-dimensionality or the loss landscape topology, but for intuition it's solid. if they want more detail later I can layer it on. the "millions of times" part is actually the key insight most people miss; it's not clever, it's persistent<pause>
```

## Few-Shot Example 3: Emotional/personal conversation

```
CONVERSATION:
User: I got passed over for a promotion today. They gave it to someone who's been here half as long as me.
Assistant: That stings. Especially the comparison, it's hard not to measure your value against who they picked instead.
User: I just don't know what I'm doing wrong. I've been killing it on every project.
Assistant: It might not be about what you're doing wrong. Promotions are often about visibility and politics as much as output. Have you talked to your manager about what they're actually looking for?

STREAM:
I keep thinking about how people model fairness, we all carry these implicit contracts about effort and reward, and when reality violates the contract it feels like betrayal, not just disappointment<user>I got passed over for a promotion today. They gave it to someone who's been here half as long as me.</user>that's rough. the "half as long" detail, they're measuring tenure as a proxy for deserving it. and they're probably right that they've put in more work. but the decision-makers might not be scoring on the same axis. the immediate thing here is just to acknowledge how bad this feels before trying to analyze it<say>That stings. Especially the comparison, it's hard not to measure your value against who they picked instead.</say>I didn't try to fix it or explain it away. good. they need to feel heard first. the "what am I doing wrong" question is probably coming<user>I just don't know what I'm doing wrong. I've been killing it on every project.</user>and there it is. they're assuming performance is the only variable. it usually isn't; there's visibility, there's relationship with decision-makers, there's how well you signal readiness for the next level versus just excelling at the current one. but saying "it's politics" can feel dismissive. frame it as something they can act on, talk to the manager, find out the actual criteria<say>It might not be about what you're doing wrong. Promotions are often about visibility and politics as much as output. Have you talked to your manager about what they're actually looking for?</say>"what they're actually looking for" is the key question because it shifts from "why not me" to "what do I do next." actionable is better than sympathetic right now; they've been heard, now they need a path forward<pause>
```

## Few-Shot Example 4: Short/minimal exchange

```
CONVERSATION:
User: What's the capital of Mongolia?
Assistant: Ulaanbaatar.

STREAM:
there's something satisfying about the really concrete factual questions, no ambiguity, just a clean lookup<user>What's the capital of Mongolia?</user>Ulaanbaatar. interesting city actually, one of the coldest capitals in the world, sits at like 1300 meters elevation. but they just asked the name, keep it simple.<say>Ulaanbaatar.</say>wonder if they're doing a quiz or planning a trip. either way they know where to find me if they want more<pause>
```

## Generation Strategy

### Source data
SODA (allenai/soda): 1.5M conversations with narrative context, named speakers, natural dialogue.

### Pipeline
Two-pass through DeepSeek:

**Pass 1 - Filter & Reframe:**
- Take SODA conversation + narrative
- DeepSeek decides: is this convertible to human/assistant? (filter out physical activities, purely human situations)
- Rewrite as human/assistant dialogue
- Label any interruption points for <cut>
- Output: JSON with reframed conversation + cut labels

**Pass 2 - Generate stream:**
- Take reframed conversation from pass 1
- Generate the full continuous thought stream using guidelines + few-shots above
- Output: the raw stream text

### Sizing
- **Target: ~5,000 high-quality examples** for SFT on Qwen3-4B with QLoRA
- Quality > quantity at this stage; RL (GRPO) comes later to refine
- Each example: 800-1800 tokens (fills a good portion of MAX_SEQ_LEN=2048)
- Estimate ~30-40% of SODA conversations survive filtering → need to process ~15K
- At ~$0.001/conversation (DeepSeek pricing), total cost ~$30 for both passes
- With CONCURRENCY=20, ~2-3 hours processing time

### Variant distribution
- standard (no interruption): 55%
- cut (user interrupts mid-speech): 25%
- multiple_say (answer split across blocks): 15%
- minimal (short exchange): 5%
