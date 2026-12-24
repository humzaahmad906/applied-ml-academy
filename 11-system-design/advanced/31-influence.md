# 11.31 Getting Agreement and Difficult Conversations

You have a good plan. The sums are right. You invite eight people to a one-hour meeting and show it for the first time.

On page two, the search team lead learns that their tool will be replaced. They ask a sharp question about response times. The research lead sees that their cluster is gone, and doubts your sample of six launches. The director asks if this will be done by May. Each question is fair. But nobody can change their mind without everyone watching. The hour ends without a decision.

The plan was correct, and it lost, because people met their own bad news in public.

By the end you will be able to:

- prepare a decision by talking to each affected person first
- write somebody's objection so well that they agree with your wording
- make clear who decides, and support a decision that you argued against
- hold three hard conversations: a system that will be replaced, a date you do not believe, a design that should not go ahead
- help other people to lead reviews and to decide
- choose a shape for teams, and hire with less luck

**You need:** lesson [11.30](30-strategy.md). We go on with its example company, Fernhill, and its plan for one shared test system. **Time:** about 2 hours.

Fernhill, its people and every dialogue below are examples that we made up.

## 1. Talk to each person first

Before the meeting, list everyone who can stop the plan, must carry it out, or loses something. Then write down what you know, and what you do not know.

| Person | What changes for them | What they may care about | What I must ask |
|---|---|---|---|
| Search lead | Their test tool is replaced | Fast tests; two years of work | What does your tool do that ours must do? |
| Research lead | No cluster, one person fewer until July | Being ready for larger models | When would you need it, and for what? |
| Pricing lead | Goes first, so is slower in spring | A launch in April | What would make going first acceptable? |
| Customer service lead | Two half-days a week of checking | Their own waiting customers | Which days are possible? |
| Director | Pays, and has to explain it upwards | A date | What have you promised, and to whom? |

The third column is a guess. You are going to those talks to correct it. If the table is unchanged after five talks, you were not listening.

**Whom do you see first?** Begin with someone friendly but critical, who will find your weak numbers in private. Then see the person who loses the most, before they hear it from somebody else. See the person who decides early enough that they can still say "this is not what I need".

**What do you say?** Start with the problem, not the solution. "Our last six launches took ten weeks on average, and half of it was testing. Does that match what you see?" If they do not agree about the problem, there is no point in discussing the plan.

**What do you do with what you hear?** Change the plan, or tell that person why not. At Fernhill, the search lead said that their tool compares each result with last week's, and that they could not work without it. It went into the plan, with their name beside it.

### Does it take too long?

Five talks of 30 minutes with two people in each are $5 \times 0.5 \times 2 = 5$ hours. If they go well, the meeting needs 20 minutes for eight people: 2.7 hours. Together, 7.7 hours.

The surprise meeting takes eight hours of people's time. It ends without a decision, so there is a second one: 16 hours, and the trust is still damaged.

### Where is the line to politics?

There is a dishonest version, in which you tell each person a different story. It works once. Three rules keep you honest:

1. Everybody hears the same facts, the same costs, and the same names of those who lose.
2. You say what is still open and what is not. "I would like your view on *how*. *Whether* was decided on Monday."
3. When you cannot do what someone asks, you tell them so before the meeting, not by leaving it out.

## 2. Write their objection better than they did

People repeat an argument until they believe that they were heard. So prove it. Write their objection down, show it to them, and ask: "Is this what you mean? What did I miss?" Keep changing it until they say yes.

Here is the research lead's objection, in two versions.

**First try:** "Research is worried about losing the cluster."

This says that they have a feeling. It gives no reason, so it is easy to wave away.

**After two rounds with them:** "Six launches is a small sample, and four of them were small changes to old models. If 2027 brings larger models, training will take far more than one week, and we will have declined the cluster in the year we needed it."

The second version could change somebody's mind. It has a fact that you can check (were four of the six small changes?), a condition (if larger models come) and a cost. When you write it, one of three things happens:

- **You find that they are right.** Change the plan.
- **You find the exact point where you differ.** Here it is one question: will larger models come in 2027? Now you can look at the plans of the six teams.
- **You still disagree, and both of you know why.** Put it in the document, with a trigger that would prove them right.

Agreeing with the *wording* is not agreeing with the *plan*. Say this clearly, or they will feel tricked.

## 3. Who decides?

Many arguments are long because nobody knows who has the last word. Say it at the start, in one line: "The head of engineering decides this, on 29 January. I recommend. You four advise. The search and pricing teams carry it out." Four roles are enough:

- **Decides:** one person, by name. If there are two, there is nobody.
- **Recommends:** the one who does the work of comparing and writing. Often you.
- **Advises:** people who must be heard before, but who cannot block.
- **Must agree:** as few as possible. For example security, if customer data moves.

If two teams want different things because they were *given* different goals, no discussion will end it. A 2016 [letter to Amazon's shareholders](https://www.aboutamazon.com/news/company-news/2016-letter-to-shareholders) says that without passing such a case upwards, the way the dispute gets settled is "exhaustion": whoever has more stamina wins. So go to the shared manager early, and go *together*, with one page that both of you wrote: the question, two options, the best case for each, and the point on which you differ.

## 4. Supporting a decision you argued against

You will lose some of these, and sometimes you will have been right. Amazon describes the behaviour it wants in one of its [leadership principles](https://www.aboutamazon.com/about-us/leadership-principles): leaders must "respectfully challenge decisions when they disagree", and "once a decision is determined, they commit wholly".

**Disagree once, in writing, before the decision.** Say what you expect to happen, so that it can be checked:

> I would buy the test system and not build it. I expect our build to take nine months, not six, because we have never built the checking screens before. If you decide to build, I suggest a check at the end of March: if the screens do not work by then, we look at the vendor again.

It has a reason, a prediction with a number, and a way to lower the risk if you lose. Put the prediction in your own list from lesson [11.25](25-decisions.md).

**Then help it to work.** Compare two things you could tell your team the next morning:

- *Poor:* "They decided to build. I told them it is a mistake, but we have to do it."
- *Better:* "We are building it. I argued for buying, and you may have heard that. The reason for building is that our price data may not leave our systems, and I think that is a fair reason. Now I want the screens working by March, because that is the riskiest part. Who wants to start there?"

After the first version, your team will put in half an effort. If the plan then fails, nobody will learn whether it was the plan or the effort. The second does not hide your view. It explains the reason of the other side, and moves on.

**Do not reopen it without new facts.** The March check is the place for that.

**There is a limit.** Committing is for choices where reasonable people differ. It does not cover things that break the law, put people in danger, or hide facts from customers. There you go on objecting, in writing, and go to the people whose job it is: security, legal, or your manager's manager.

## 5. Three conversations

The same shape helps each time:

1. **Say the main thing in the first two sentences.**
2. **Give the reason, with facts they can check.**
3. **Stop talking.** Let them react. Silence is fine.
4. **Say what is decided and what is open.** Never pretend that a closed question is open.
5. **End with a next step, a name and a date.**

### Conversation 1: "Your system will be replaced"

The search lead built the test tool two years ago. You recommend a shared system in its place.

**A poor version**

> **You:** Hi! So, first of all, your test tool is great. Everybody loves it.
>
> **Lead:** Thanks. What is this about?
>
> **You:** We are thinking about some alignment on testing. Nothing is final. We just want to explore how we could use the best of all the tools.
>
> **Lead:** Is my tool going away?
>
> **You:** I would not put it like that. It is more of an evolution. How do you feel about it?

The lead asked a clear question, and got fog. "Nothing is final" hides a recommendation that you have already made.

**A better version**

> **You:** I have news that you will not like, and I wanted you to hear it from me first. I am recommending one shared test system for all six teams. If it goes ahead, your tool is switched off by the end of the year.
>
> **Lead:** *(pause)* We built that because nobody else would. It is better than anything the others have.
>
> **You:** I agree that it is the best one we have. I looked at making it the shared system.
>
> **Lead:** And?
>
> **You:** It expects a ranked list of products. Pricing and forecasting have no ranked list, so we would have to rewrite the middle of it. I may have missed something there, and I would like you to check that part with me.
>
> **Lead:** And if I say that my team simply stays on ours?
>
> **You:** Then we keep paying for two, and the next team asks for the same. I will recommend against it. You can put your case to the head of engineering, and I will make sure it is in the document in your words. The decision is on the 29th.
>
> **Lead:** We compare every result with last week's. If I lose that, I lose the way we find bugs.
>
> **You:** I did not know that. It has to be in the first version. If it is not there, you do not move. I will write that down as a condition. What else would you lose?
>
> **Lead:** I would have to look.
>
> **You:** Could you send me a list by Thursday? And please think about one thing: I would like somebody from your team to help design this. That can be you or not.

**Why it is better.** The bad news comes in the second sentence. The praise is an exact fact, used in the argument. You show the work you did on their option, and offer to be corrected on it. You do not promise that the decision may change if it will not. What *is* open is real: a condition, a list, a role.

### Conversation 2: "I need it on 1 May"

The plan says July. The director wants a first complete version on 1 May, because they present to the board that week. You do not believe in that date. First, know why. Three parts must be ready: the storage for test sets, the screens for checkers, and the move of the pricing team's data. Say you think that each one has an 80% chance of being ready by 1 May. If they are independent, the chance that all three are ready is

$$
0.8 \times 0.8 \times 0.8 = 0.51
$$

It is about a coin toss, although each part sounds fine alone. Even at 90% each, it is only $0.9^3 = 73\%$.

**A poor version**

> **Director:** I need this on 1 May.
>
> **You:** That is really tight. We will do our best.
>
> **Director:** Great, I will tell the board.

You said no, and the director heard yes. On 30 April they will learn it in the worst way.

**A better version**

> **Director:** I need this on 1 May.
>
> **You:** I do not think that we will make it. I would put it at about 50%. Three parts have to be ready, and each of them is likely alone, but not all three together.
>
> **Director:** Can you add people?
>
> **You:** That would not help before May. The three who build it would have to stop and teach. What do you need to have on 1 May? Is it the whole system, or something to show?
>
> **Director:** The board wants to see that launches are getting faster.
>
> **You:** Then there is something better than the system. Pricing will run one model through it, with screens that are still rough. That needs two of the three parts, and we could move the other work back. I would give that 80%. You would have one real launch, with the weeks for testing measured before and after.
>
> **Director:** And if the result is bad?
>
> **You:** Then you know before the board asks, and you can say what we changed. For all three parts, I would promise the end of July.
>
> **Director:** The end of July is late.
>
> **You:** I know. If I said May, you could easily find out in May that it is July. I will write to you every second Friday with the chance for each date. If it falls below 70%, you hear it that day.

**Why it is better.** The answer comes first, as a number, with the reason in one sentence. Then the question that matters: *what do you need it for?* A date is often the shadow of another need, and that need is sometimes easier. You offer something smaller, and a later date that you believe. And you promise to give bad news early.

(With two parts at 80%, the chance would be $0.8^2 = 64\%$. Moving the other work back is what raises it. If you cannot explain where the 80% comes from, do not say it.)

### Conversation 3: "This design should not go ahead"

An engineer on the platform team has spent three weeks on a design for the shared system. It has five services and a message queue, so that thousands of tests can run at once. Fernhill has twelve launches a year. The design is well made, for a different company.

**A poor version**

> **You:** *(in the review, with ten people present)* This is over-engineered. Why do you need a queue for this?
>
> **Engineer:** For scale.
>
> **You:** We do not have scale. I would do it with one database and a script. Actually, I can write that this weekend.

They lost face, learned nothing they can use, and had the work taken away. Next time they will show you their design later, or not at all.

**A better version** (alone, the day before the review)

> **You:** I have read your design, and I do not think that we should build it. I wanted to tell you before the review, and go through the reason with you. Is now a good moment?
>
> **Engineer:** All right. What is wrong with it?
>
> **You:** The parts fit together well, and the section on failures is the best I have read here. My problem is the size. How many test runs a day did you plan for?
>
> **Engineer:** A few thousand. I wanted it to last.
>
> **You:** We have twelve launches a year. Say that each one runs its tests 50 times. How many is that a day?
>
> **Engineer:** Six hundred a year. About two a day.
>
> **You:** Then five services would have to be watched and repaired by three people, for two runs a day. What would you build if two were the right number?
>
> **Engineer:** One service, I suppose. A database. Perhaps no queue at all. But if we grow, we have to do it again.
>
> **You:** How much would we have to grow before one service is too small?
>
> **Engineer:** I would have to measure it. A lot.
>
> **You:** Then put that number in the document, as the point where we look again. Shall we move the review to next week? I would like you to present the small version. And part of this is my fault: I never told you the expected load, and I should have seen this after three days, not three weeks.

**Why it is better.** The verdict is clear and private. It is about the design and one number, not about the person. You let them reach the sum themselves, but only after saying what you think. The work stays theirs. And you name your own part, because it is true.

The sum: $12 \times 50 = 600$ a year, and over 250 working days that is 2.4 a day.

## 6. Help others to lead reviews

If every design must pass by you, you are the slowest part of the company. Hand it over in steps, with one person at a time:

| Step | They do | You do |
|---|---|---|
| 1 | Write their comments before they see yours | Compare the two lists with them afterwards |
| 2 | Lead the review | Sit in, speak last, and only if something serious is missing |
| 3 | Lead without you | Read the notes later. Talk to them alone if you see it differently |

Step 2 is the hard one. If a mistake costs a week, talk about it afterwards. If it would lose customer data, speak up.

One habit makes reviews kinder and quicker for everyone: **mark every comment.** *Must change* (say what breaks), *suggestion* (you may ignore it), or *question* (I want to understand). The ten questions in lesson [11.23](../intermediate/23-reading-failures.md) are a good start for a new reviewer.

### Hand over decisions, not only tasks

"Build the test screens" makes somebody faster at building. "You decide how checkers work" teaches them to decide. Say what is fixed, and when you want to look:

> "The checking screens are your decision. Two things are fixed: customer names may not appear, and it must be usable by 1 March. Show me your choice before you announce it, and I will tell you what worries me. If it is inside those two limits, your choice stands, even if I would have chosen differently."

Then keep the last sentence. Overrule them once over taste, and they will ask you every time.

**Advice is not enough.** You can explain a design to somebody for a year, and nobody else will know how good they are. So also use your own name for them: propose them for the visible work, let them present it, and say in the room whose idea it was.

## 7. Which shape should the teams have?

Why does every team at Fernhill build its own tests? Nobody chose that. Melvin Conway wrote in 1968 that the designs of an organisation are ["copies of the communication structures"](https://www.melconway.com/Home/Committees_Paper.html) inside it. This is **Conway's law**. Use it backwards: if you want one system, first ask who would have to talk to whom every day.

| Shape | Good at | How it goes wrong | The sign |
|---|---|---|---|
| **Central:** all ML people in one team | Sharing knowledge and standards | Far from the products. Requests stand in line | Product teams build their own in secret |
| **Embedded:** ML people inside each product team | Speed, and knowing the product | The same thing is built six times. Nobody to learn from | Two teams meet by chance and find the same tool |
| **Mixed:** a small core, and people in the products | Shared tools that fit real work | The core is too small and only answers questions | The core has shipped nothing for months |

Fernhill is mixed. Its plan lends people from search and research to the shared system. They carry the needs of their teams in, and the knowledge back out.

**Draw the border for each part.** For the test system: the platform team owns the tool and keeps it running. The product team owns its test set and its pass mark.

You will rarely decide the shape yourself. Write one page for the person who does: which problems come from today's border, with dates, two other shapes, and what each move costs the people who are moved.

## 8. Decide whom to hire

An interview is a test with errors, so do the sum. Say 100 people reach the last round and 20 of them could do the job well. An interviewer says yes to 80% of the good ones, and also to 20% of the others (example values):

$$
20 \times 0.8 = 16 \text{ good}, \qquad 80 \times 0.2 = 16 \text{ others}
$$

Half of the yeses are wrong. Now a second interviewer, just as good, must also say yes. That leaves $16 \times 0.8 = 12.8$ and $16 \times 0.2 = 3.2$: four of five are right. The price is that 7 of the 20 good people are lost.

This works only if the second opinion is **independent**. If the second person has read the first one's notes, you have one interview that took twice as long. So:

1. **Write down what the job needs**, in four or five points, before you see anyone.
2. **Ask everyone the same questions, and use the same scale.** This is what makes an interview [structured](https://www.opm.gov/policy-data-oversight/assessment-and-selection/structured-interviews/).
3. **Describe the points on the scale.** Not "good at testing", but: 0, names a metric only. 1, says which data to test on. 2, also asks what a wrong answer costs, and sets the pass mark first.
4. **Write your score and your evidence before you talk to the others.** Quote what they said.
5. **Include somebody from outside the team.** A team that is short of people wants to say yes. Amazon calls this person a [bar raiser](https://www.aboutamazon.com/news/workplace/amazon-bar-raiser).

Twice a year, let all interviewers score the same written answer alone. Where they differ, repair the scale.

In a large review of studies, structured interviews had the highest average correlation with later work of all the methods compared, and it was [0.42](https://www.siop.org/tip-article/is-cognitive-ability-the-best-predictor-of-job-performance). Squared, that is 0.18, so most of the difference between people stays unexplained.

## 9. Where it breaks

**Everybody must agree.** You wait for the last person, and the plan becomes smaller each week until nobody minds it. Agreement helps. It is not a condition. Someone decides, on a date.

**Kindness that hides the message.** You were so careful that they left without knowing that the answer was no. End by asking: "What will you tell your team?" If it is wrong, you were not clear.

## Exercises

**1. The date.** Four independent parts must be ready, each with a 90% chance. What is the chance for all four? How sure must you be of each part to promise the whole with 90%? (Answer: $0.9^4 = 66\%$. You need $0.9^{1/4} = 97.4\%$ for each.)

**2. Repair it.** Rewrite this message to a team lead: "Hi, quick heads-up that there might be some changes to your roadmap, let us sync at some point!" Their team loses two people in March, and it is decided. (Answer, for example: "Two people from your team will move to the test system from 1 March to 31 July. The head of engineering decided this yesterday. I know that this hurts your April launch. Can we talk today at 3 or tomorrow at 10 about which work stops? Which two people is up to you.")

**3. Rehearse.** Do conversation 1 or 2 with a friend. They play the other person and may be difficult. Afterwards they answer five questions with yes or no: Did I know the main message within a minute? Did I hear a reason I could check? Did I know what was decided and what was open? Did you let me speak? Do I know what happens next, and when? Do it again for each no.

## Check yourself

<details>
<summary>Why talk to people one by one before the meeting?</summary>

They can react, ask and change their mind without an audience, and you can still repair the plan. The meeting then confirms the decision, and nobody is surprised.
</details>

<details>
<summary>You lost the argument. What do you tell your team?</summary>

What was decided, the reason of the other side in fair words, and what comes next. You may say that you had argued for something else.
</details>

## Summary

- A correct plan can lose because people hear their bad news in public. Talk to each of them first, with the same facts for all.
- Write the objection until its owner says "yes, that is what I mean". Often you will find one fact that settles it.
- Name one person who decides, and a date.
- Disagree once, in writing, with a prediction. Then help the decision to work.
- Systems copy the way teams talk. Draw the border of each part, with one owner.
- Hire with the same questions, a written scale and scores given alone.
- In a hard talk: the message first, a reason to check, silence, what is open, the next step.

**Next: [11.32 The Interview](32-interviews.md).** You will explain your choices to people who have never met you, in 45 minutes.

## Further reading

All pages were opened on 23 December 2026.

- Amazon, [2016 letter to shareholders](https://www.aboutamazon.com/news/company-news/2016-letter-to-shareholders). The part on fast decisions, "disagree and commit", and when to go to a manager.
- Amazon, [Leadership principles](https://www.aboutamazon.com/about-us/leadership-principles). The exact words quoted in section 4.
