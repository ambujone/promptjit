# Plan with the limits of promptjit

You get the most from promptjit when you know where its edges are. This page has them for people who set it up. [The tests](results.md) and [two more](more-tests.md) have the limits of each result.

## Limits of the rules

- `frugl serve` runs one call at a time. A call waits for it only while the small model would still answer before the big model usually does. See [How it decides](../README.md#how-it-decides).
- An error that grows slowly is noticed late. A model that goes from 3% to 10% wrong while sure of itself needs about 330 calls (median) and often more.
- A yes or no with a rare yes is a bad fit. In [our test](results.md#a-rare-yes-is-missed) word models took many calls and said no to most of the urgent ones among them. The error stayed under the limit all the time. [`"keep_rare": true`](../README.md#keep-the-rare-cases-with-the-big-ai) keeps such calls with the big AI and costs savings.
- A big model that is wrong by chance on 5% of the calls let no word model pass a limit of 5%. [What to set](results.md#when-the-big-ai-is-wrong-too).
- The alarm levels were measured with a limit of 5%. The config takes 1% to 20%.
- The small model always answers with temperature 0.
- Numbers and dates in a system prompt do not make a new group, so a small model that learned on Friday also answers on Saturday. If the right answer depends on today's date put the date in the user message or make the group [`private`](../README.md#what-promptjit-keeps).
- Of Anthropic's client only plain text calls can move. [The list](../README.md#use-anthropics-client) says what always goes to the big model.
- Of OpenAI's Responses API only calls with a system prompt and one text that want a text back can move. [What goes to the big model](connect.md#the-responses-api)
- A cache mark of one hour costs more to write than one of 5 minutes. promptjit counts both at the price `cache_write`.
- An answer of the big model that was cut off by `max_tokens` is not used for training or checks.
- During a training the calls go on. frugl then needs memory for training and for serving at the same time.
- Each trained group runs its own `frugl serve`. Many groups need much memory.
- If nearly all messages repeat those from the training the shadow phase takes long or does not end, because it waits for new ones.
- When the right answers change promptjit still trains on the old ones too. Only an identical call gets its latest answer.
- The log in `~/.promptjit/calls.db` holds your prompts and answers after redaction. See [What promptjit keeps](../README.md#what-promptjit-keeps). Your API key is never sent to the small model.
- Without team keys promptjit has no password. Every program on your computer can use it. See [Share it with a team](../README.md#share-it-with-a-team).
- A new key file takes effect at the next start.
- A word model notices a new topic later than one that frugl trained. [The test of the word model](results.md#test-of-the-word-model) has the numbers.

## Not tried yet

- An image of your own with frugl and the CUDA toolkit.
- Nexus Auto with a real key.

## The alarm for unsure calls

This is the first running score of [How it decides](../README.md#how-it-decides).

Too many unsure calls pause the small model. The big model answers all calls from the same call on as without the pause. On mail that did not change the small model then goes on instead of waiting for a new one, so it answered 13,548 of 50,000 calls instead of 6,241 in [five orders of bank mail](results.md#the-pause-after-too-many-unsure-calls).

## The alarm for new topics

This is the second running score of [How it decides](../README.md#how-it-decides).

The second running score came later. Its settings are the best of about 25 tried on the first bank model's answers from the [one-time test](results.md#test-on-messages-that-nobody-had-used-before). Expect less on your data. With half the messages new it moved all calls back after 12 calls (median) instead of 17. It moved back by mistake within 300 normal calls in 4.4% of 500 orders as before.

It was then replayed on recorded answers to consumer complaints. The normal unsure share was set at 64.7% from held-out complaints. The old rules moved back within 100 calls in 6.2% of 500 orders (median 693 calls). With the second score it was all of them (median 25 calls) and none moved back by mistake within 300 calls. The idea for the score came from the report on these same answers. This is a check and not new proof.

The fewer checks came last. With them both replays still moved all calls back within 100 calls in all 500 orders, after 12 and 25 calls (median). How often the big model takes over by mistake is under [Replays of the rules](#replays-of-the-rules). An error that grows slowly is noticed later, see [Limits](#limits-of-the-rules).

## Replays of the rules

`tests/data/bank_recorded.jsonl` holds the results of a Qwen3-0.6B that was trained with frugl to sort bank messages. In 200 random orders of them:

- It took over in 132, after 750 shadow calls (median). In the other 68 its error could not be shown to be under 5%. With 150 held-out messages to pick the threshold it was the same 132 orders and 600 calls.
- It then kept 82.5% of calls and 2.2% of those differed from the big model (medians). None of the 132 was over 5%.
- New kinds of question were noticed after 9 calls (median) and always within 100.
- With half of the calls in Spanish it noticed within 100 calls in 79.7% of runs.
- With nothing changed the big model answered all calls by mistake after 300 calls in 1.5% of 528 runs and after 2,000 calls in 13.8%. A pause that still runs counts. Without the [pause](#the-alarm-for-unsure-calls) it was 3.0% and 25.6%.

The alarm levels were picked on these same messages with another model. Expect other numbers on your data.

## The slider on the web page

[The slider](https://ambujone.github.io/promptjit/#limit) shows who gets the work at each limit. One try is one random order of the same 3,080 recorded answers and the results are the middle ones. They come from an earlier test on bank messages with another tiny AI of the same size as the one in the recording and Qwen3-30B as the big one. It does not show what happens weeks later.
