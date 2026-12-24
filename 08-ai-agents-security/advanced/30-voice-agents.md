# 8.30 Voice Agents

Ana calls Oddwell Tool Hire. "I need the cement mixer until..." She looks at her calendar. After half a second of silence the agent says: "Until when do you need it?" Ana says "Friday" at the same moment. Both stop. Both start again. Then she says "three days, no, four", and the agent books three.

In a chat, neither mistake can happen. Ana presses Enter when she is done, and she can read her own message. On the phone your program has to decide when she is done and which of her words count.

By the end you will be able to:

- choose between a chain of models and one speech model
- add up where the delay comes from, and shorten it
- decide when a caller has finished, and what to do when they interrupt
- keep tools safe while words can still change
- test with noise, accents and corrections, and tell callers what they need to know

**You need:** lessons [8.2](../beginner/02-the-agent-loop.md), [8.3](../beginner/03-tools.md) and [8.14](../intermediate/14-surviving-a-crash.md). How machines turn sound into text and back is in lesson [7.24](../../07-llm-applications/intermediate/24-speech.md). **Time:** about 2 hours.

The code is in [`code/voice_turns.py`](../code/voice_turns.py). It never records or plays sound: a call is a list of words with times. The part with a real model has not been run yet.

## 1. Three ways to build it

**A chain** (often called a *cascade*). Speech becomes text, your agent from lesson 8.2 answers in text, and the text becomes speech. You can read, log and check every step, and use the agent and the tests you already have. It loses the tone of voice, and each step adds delay.

**One speech model.** Sound goes in, sound comes out, and the model calls tools itself. There are fewer steps. But there is no text in the middle that you could check *before* it is spoken.

**A speaking model in front, your agent behind.** The front model talks and listens at the same time, which is called **full duplex**. It passes real work to a second agent and keeps the caller company meanwhile. OpenAI's guide [describes all three](https://developers.openai.com/api/docs/guides/voice-agents) (read in December 2026), and leaves permissions and records with your application.

| | Chain | One speech model | Front and back |
|---|---|---|---|
| Check the words before they are spoken | yes | hard | hard for the front |
| Your existing text agent | stays | must be rebuilt | stays, behind |
| Delay | needs work | lower | front quick, work slower |
| Listens while it speaks | your code decides | the service decides | yes |
| Typical risk | slow and stiff | talks well, does the wrong thing | front promises what the back has not done |

![Three voice agents. A chain turns sound into text, lets the agent answer and checks the words before they are spoken. One speech model does it all without text in between. A front model talks while a second agent does the work](../images/three-voice-designs.svg)

Look for the filled red box: only the chain has a place where words can be checked before they are spoken.

**What do tests say?** [τ-voice](https://arxiv.org/abs/2603.13686) (March 2026) gave voice agents 278 customer service tasks and checked the database afterwards. A strong text model solved 85%. The voice services solved 31 to 51% with clean sound, and 26 to 38% with noise, accents and natural interruptions. A pleasant voice is no proof of a good agent.

So for a shop with records and money, **start with the chain**. Change if your own tests show that delay or tone costs you more than control.

## 2. The delay budget

People answer each other quickly. In a [study of phone calls](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2015.00509/full) the average gap between two speakers was about 200 milliseconds (ms). No chain of models has to match that. But after a second or two, callers say "hello?", and now two people are talking.

Measure from the moment the caller stops speaking to the moment they *hear* the first sound. For a chain, with example values:

| Step | ms |
|---|---|
| Sound travels to you | 60 |
| Wait, to be sure they have finished | 500 |
| The last words become text | 100 |
| The model's first token | 300 |
| The rest of the first sentence, 12 tokens at 60 per second | 200 |
| First sound of the voice | 150 |
| Sound travels back, with a small buffer | 120 |
| **Total** | **1,430** |

The biggest item is not a model. It is the waiting.

**Streaming matters most.** Suppose you wait for the full reply of 36 tokens: 600 ms in place of 200. Then you make all 8 seconds of sound before you play any, at ten times real speed: 800 ms in place of 150. The total is $1{,}430 + 400 + 650 = 2{,}480$ ms. So speak the first sentence while the rest is still being written.

**Start early.** While you wait those 500 ms, you can already prepare the text and the first sentence, which takes $100 + 300 + 200 = 600$ ms. Now the two overlap, and the slower one counts:

$$
60 + \max(500, 600) + 150 + 120 = 930 \text{ ms}
$$

If the caller goes on speaking, you throw the draft away and pay for it. That is fine for text and for looking things up. **Never start an action early.**

**Look at the slow ones.** If 5% of the answers are slow, a call with 20 answers has at least one slow one with a chance of $1 - 0.95^{20} = 64\%$, if they are independent. So report the 95th percentile, not only the middle value. And measure the whole path: adding up the middle values of the steps does not give the middle value of the sum.

## 3. Has the caller finished?

The simple rule: when it has been silent for $T$ ms, the turn is over. A small model for **voice activity detection** (VAD), such as [Silero VAD](https://github.com/snakers4/silero-vad), tells speech from silence. It does not know what the words mean.

**By hand.** Six turns, with the pauses *inside* them:

| Turn | Pause inside |
|---|---|
| "I need the mixer until ... Friday" | 700 |
| "yes" | |
| "my booking is B ... one" | 600 |
| "is the ladder free" | |
| "I want it for three days ... no, four" | 900 |
| "can you deliver it to ... Mill Lane" | 400 |

| $T$ | Cuts in | Wait at every real end |
|---|---|---|
| 300 | 4 times | 300 |
| 500 | 3 times | 500 |
| 800 | once | 800 |
| 1,000 | never | 1,000 |

No single number is good. A short one interrupts people who think, and a long one makes "yes" feel slow.

**Use the words.** "I need the mixer until" cannot be the end of a sentence. So wait 300 ms if the sentence could be over, and 1,500 if it could not:

```python
def smart_wait(short=300, long=1500):
    return lambda text: long if text.lower().split()[-1].strip(",.") in OPEN_ENDS else short
```

On our six turns this cuts in once and waits only 300 ms at each real end. But the word list was written for these six turns. Real systems train a small model on many recordings. [Smart Turn](https://github.com/pipecat-ai/smart-turn) listens to the sound itself, because a falling voice says "done" where the words do not. [LiveKit](https://docs.livekit.io/agents/logic/turns) uses both sound and words.

**What it still misses.** "I want it for three days" is a complete sentence, and then comes "no, four". No end-of-turn model can know that. So design for being wrong: a cut-in must be cheap to repair, and an action must not follow from one sentence alone (section 5).

- Wait longer after a question that needs thought or a number: "What is your booking number?"
- If the caller goes on after you cut in, stop, and join both parts into one turn.

This is far from solved. A [study from October 2026](https://arxiv.org/abs/2610.12802) placed six speech systems at real pauses, where a person had stayed silent. With the settings tested, the hosted services answered at almost every pause.

## 4. When the caller interrupts

Ana speaks while your agent speaks. There are four cases:

| What you hear | Example | Do |
|---|---|---|
| Listening noises | "mhm", "okay" | go on |
| A real interruption | "no wait" | stop at once |
| An answer to your question | "yes" after "Shall I book it?" | stop, and treat it as an answer |
| No speech | a cough, a door, **your own voice** | go on |

The last case is a classic bug. The caller's phone is on loudspeaker, the microphone picks up your agent, and the agent interrupts itself. **Echo cancellation** removes your own sound from what you hear. Browsers and call software usually offer it. Test that it is on.

"Yes" shows that words alone do not decide. It is a nod in one place and an order in another, so the rule must know whether a question is open.

### What did they really hear?

Stopping has three parts: stop the sound, throw away what is waiting to be played, and stop the model. Then comes the part that many people forget.

The reply is: "The mixer is thirty a day. Four days with delivery come to 135. You must cancel a day before, or you pay one day." That is 24 words, or 8 seconds at 3 words per second. Ana says "no wait" after 5 seconds. She has heard $5 \times 3 = 15$ words, up to "You must".

![The model wrote 24 words, but the caller heard only 15 before the interruption](../images/heard.svg)

The model finished writing long before that. If the history keeps all 24 words, the agent believes that Ana knows the cancellation rule. It will not say it again, and she will be surprised by the bill. So cut the history to what was *played*:

```python
def heard(reply, played_ms, words_per_second=3):
    return " ".join(reply.split()[:int(played_ms / 1000 * words_per_second)])
```

Three words per second is a guess. If your speech model gives a time for each word, use it. In OpenAI's Realtime API your client does this over a WebSocket by sending [`conversation.item.truncate`](https://developers.openai.com/api/docs/guides/realtime-conversations) with the time that was played. With WebRTC the server does it.

**An interruption stops the voice, not the work.** If `create_booking` is already running, "no wait" does not undo it. Find out what happened, as in lesson 8.14, and then say it: "That was already booked. Shall I cancel it?"

## 5. Tools while the caller waits

### Silence sounds like a dead line

In a chat, two seconds for a lookup are nothing. On the phone, say something true and short first: "Let me check that." Two rules:

- Only if it will take a while. Before a lookup of 100 ms it just adds delay.
- **Say what you are doing, never what you have done.** "I'm looking for your booking" is true. "Your booking is changed" is only true after the tool has said so. The authors of τ-voice saw an agent announce a changed address without calling any tool.

Some services let the talk go on while a tool runs. Gemini's Live API calls such a tool [`NON_BLOCKING`](https://aistudio.google.com/docs/live-api/tools), which is the default on its newer models. With some models and settings you can also choose whether the result interrupts, waits for a gap or stays silent. Then a new problem appears: **a result can be out of date**. Ana asks for the ladder, changes to the mixer, and now the ladder's price arrives. Give each request a number, and drop results that belong to an old one.

### Words are uncertain, actions are not

Say a recogniser gets each character of a code right with 95%. A code of six is completely right in $0.95^6 = 73.5\%$ of the calls, if mistakes are independent. More than one in four is wrong.

- **Offer, do not ask.** "Is it about the cement mixer?" is safer than a six-character code. Your tools know Ana's bookings, once she is logged in.
- **Let the tool check.** `get_booking("D1")` fails, and its error says which bookings exist. That must be *her* bookings only (lesson [8.21](../intermediate/21-permissions-and-approval.md)).
- **Read back what matters**, with the price: "That is the cement mixer, four days, delivered, 135 in total. Shall I book it?"
- **Send the details in writing** as well, to an address you already have. Do not take a new one by ear without a check.

### A yes to exactly this

The model may collect the values. Your program holds them, and gives them a version number that goes up with every change:

```python
def answer(self, text):
    if self.result:
        return self.result                              # a second yes books nothing new
    if text.lower().strip(" .!,") not in {"yes", "yes please", "book it", "yes book it"}:
        return "not booked: no clear yes"
    if self.read_version != self.version:
        return "not booked: read the new values first"
    ...                                                 # only now call create_booking
```

`read_version` is set only when the question was played *to the end*. Follow Ana's call. The agent reads back three days, 105 in total. Ana says "no, four", and the version becomes 2. A late "yes" now belongs to version 1, and nothing is booked. The agent reads out four days, $4 \times 30 + 15 = 135$. She says "yes", and it is booked once, even if the recogniser hears "yes" twice.

The list of clear answers is strict on purpose. "Yes but is it heavy" is not a yes.

## 6. Who is speaking?

**A voice is not a login.** Copying one can take three seconds of sound (lesson [7.24](../../07-llm-applications/intermediate/24-speech.md)). Do not trust the number on the display alone either. For anything private, use something else: a code sent to the known phone, or a login in the app before the call.

**The room can speak too.** A television, a colleague or a recorded message can say "yes, cancel everything". Treat all sound as untrusted input, as in lesson [8.19](../intermediate/19-prompt-injection.md). What the agent may do must be limited by its rights, not by its good judgement. A clear way to a person belongs in every call: on request, after two failed attempts, and for complaints or danger.

## 7. Test it in layers

If you begin with real calls, you will not know which part failed. Go up one step at a time, on the *same* tasks:

1. **Text.** The tests from lesson [8.6](../beginner/06-tasks-and-graders.md), but written as people speak: "um", no commas, corrections, half sentences.
2. **Clean sound.** The same sentences, spoken. What fails now is hearing or timing.
3. **One difficulty at a time:** background noise, accents, the narrow sound of a phone line, long pauses, interruptions.
4. **All together**, then a few people who do not know the script, and who have agreed.

In the τ-voice study, accents hurt most on average, but one service lost far more than another. So measure yours. The authors made the accents with synthetic voices and call the result an indication. Use real speakers for your last test.

**How loud is the noise?** Say it in decibels (dB). At 20 dB, speech is 10 times as strong as noise, because $10^{20/20} = 10$. At 0 dB they are equal. If the speech has an average strength of 0.1, noise at 20 dB must have 0.01. `add_noise` in the script does this scaling. Mix the same noise into every version you compare.

**What to count:**

| Question | Count |
|---|---|
| Was the job done? | The end state in the shop, and nothing else changed |
| Were the important words right? | Item, days, address, each on its own |
| Was it quick? | Middle and 95th percentile of the delay the caller hears |
| Was it polite? | Cut-ins per 100 turns, and real interruptions it ignored |
| Is it fair? | All of this for each group of speakers, and the worst group |

Delay and cut-ins belong together. You can always improve one by making the other worse.

## 8. Say what you are

**Say that it is a machine**, in the first sentence, before the caller has told you anything: "Hello, this is Oddwell's automatic assistant." A name and a natural laugh do not replace that. And if someone asks "Are you a person?", the answer is no, always. Test this.

In the EU, [Article 50 of the AI Act](https://ai-act-service-desk.ec.europa.eu/en/ai-act/article-50) says that people must be informed that they are dealing with an AI system, unless it is obvious, and at the latest at the first interaction. The Act [applies in general since 2 August 2026](https://digital-strategy.ec.europa.eu/en/faqs/navigating-ai-act). The same article asks for a notice if you read *emotions* from voices.

**Calling people is different from being called.** In the United States, the [FCC ruled in 2024](https://docs.fcc.gov/public/attachments/FCC-24-17A1.txt) that AI voices count as "artificial" voices. Such calls need the prior consent of the person called, with a few exceptions, and must say at the start who is responsible.

**Recording needs its own question.** US federal law asks for the consent of one party, but [several states ask for everyone's](https://reporterscommittee.org/introduction-to-reporters-recording-guide). Other countries have their own rules. The careful way works in most places: say it before you record, say why and for how long, and offer a way to go on without. A transcript is also a record of the call. Keep sound only as long as you need it, and do not reuse it for training or for copying a voice unless people agreed to exactly that.

These are pointers, not legal advice. Ask a lawyer for the countries you call.

## 9. The lab

> Run it yourself: `python code/voice_turns.py`

It prints the delay budgets, the end-of-turn table, the four interruption cases, Ana's booking and three noise levels. First it runs its own checks. One of them plays 200 random orders of "question played", "value changed", "yes" and noise, and makes sure that no booking has values that were not read out.

Then change things:

1. Add ten turns of your own to `TURNS`, from how people around you really speak. Does `smart_wait` still look good? Your test turns must not be the ones you wrote the rule for.
2. Set `"first sentence"` in `STAGES` to 50. How much faster is the early start? By hand: preparing now takes 450 ms, so the 500 ms of waiting decide.

**With a real model, in text.** This is step 1 of section 7: five requests as a recogniser might write them, with corrections and one that stops in the middle.

> Run it yourself: `python code/voice_turns.py --real NAME`

- *The corrected value is booked:* good. Now add harder ones, such as two corrections in one sentence.
- *The first value is booked:* the model acts too early. The read-back of section 5 would catch it. Add it before you go on to sound.
- *Something is booked for "I'd like to book the ladder for":* it invented the missing days. That is the worst result here.
- *The state is right and the answer is long, or full of symbols:* read it aloud. Then shorten the system prompt's rules, not the test.

## 10. Where it breaks

**Numbers.** "Fifteen" and "fifty", "B" and "D". Read back, and repeat unclear ones digit by digit.

**Long answers.** Nobody remembers seven prices. Say two, and offer the rest in a message.

**A good demo in a quiet office.** Your callers stand next to a road. Test there.

**Repairs that loop.** "Sorry, I didn't get that" three times in a row makes people hang up. After the second time, change the question or bring in a person.

## Exercises

**1. By hand.** In the budget of section 2, a tool call of 400 ms and a second model call of 300 ms come before the first sentence. What is the total, one after the other? What should the agent do? (Answer: $1{,}430 + 700 = 2{,}130$ ms. Say "Let me check that" first.)

**2. By hand.** The agent speaks 3 words per second and is interrupted after 4 seconds. Which words of the reply in section 4 stay in the history? (Answer: 12 words, up to "Four days with delivery come to". Ana has not heard the price.)

**3. By hand.** With $T = 650$, how often does the fixed rule cut in on our six turns? (Answer: twice, at the pauses of 700 and 900.)

**4. Think.** Your agent has fewer cut-ins after an update. Which number do you look at before you celebrate? (Answer: the delay. Perhaps it only waits longer.)

**5. Build.** A caller says "yes" while the question is still playing, just after the price. Should it count? Change the code to match your decision. (Answer: with our code it does not, because the question was not played to the end. You could accept it once all values have been played, by calling `played_to_the_end` at that word. Do not accept it earlier.)

## Check yourself

<details>
<summary>Why not simply wait two seconds after every turn?</summary>

You would rarely cut in, but every answer comes at least two seconds late. Callers think the line is dead and start again. Wait long only where the sentence is not finished.
</details>

<details>
<summary>The caller interrupts. Which three things must be brought in line with what they heard?</summary>

The sound that is still waiting, the history that the model reads next, and any action that is running or waits for a yes.
</details>

<details>
<summary>A tool result comes back after the caller has changed their mind. What do you do with it?</summary>

Compare its request number with the current one. If it is old, drop it. If it was an action that already happened, tell the caller and offer to undo it.
</details>

## Summary

- A chain can be checked at every step. One speech model is quicker. Start with the chain when records and money are involved.
- Add up the delay the caller hears. Stream, start drafts early, never start actions early.
- Silence alone does not show that someone has finished. Use words and sound, and make cut-ins cheap to repair.
- After an interruption, keep only what was heard. The work may still be running.
- Book only after a clear yes to values that were read out in full. Say that you are a machine, and ask before you record.

**Next: [8.31 Let a Program Tune the Prompt](31-tuning-prompts.md).** You have now met agents of many shapes, and somebody tuned the prompt of each one by hand. Next, a program does the trying.

## Further reading

All pages were opened on 23 December 2026.

- Ray et al., [τ-voice](https://arxiv.org/abs/2603.13686) (2026). Voice agents graded by what they did.
- Bastani and Modarressi, [People Making Conversation](https://arxiv.org/abs/2610.12802) (2026). What speech systems do at a pause.
- LiveKit, [turn detection and interruptions](https://docs.livekit.io/agents/logic/turns). The settings of a widely used toolkit, well explained.
- OpenAI, [voice agents](https://developers.openai.com/api/docs/guides/voice-agents). The three designs, with code.
