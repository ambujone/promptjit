# You can move most of a job to a tiny AI

You see here what a tiny AI took over on real public data and what happened to the bill. Every test has its marks, its scores and its limits.

| the work | what the tiny AI took | how it went |
|---|---|---|
| [receipts](#test-on-receipts-with-a-real-bill) | 124 of 187 | the bill fell by 55%, with 167 right against 169 for Claude Opus alone |
| [medical papers](research-lab.md) | 478 of 500 | the bill fell by 79%, with 480 right against 473 for Claude Opus alone |
| [bank messages](#test-on-messages-that-nobody-had-used-before) | 859 of 1,000 | 3.1% of its answers differed from the big model |
| [complaints](more-tests.md#complaints-to-one-label) | 304 of 600 | none of its answers differed from the big model |

**Not your job?** [Twelve more kinds of work](#twelve-kinds-of-everyday-work) show where it pays and where it does not.

[Plan with the limits](limits.md) has the edges of the rules.

## Twelve kinds of everyday work

Find your own job in this table. A word model on a normal processor took five of the twelve kinds from zero: spam, dates, languages, product categories and urgent or not. It took nothing or next to nothing of review stars, contract clauses, complaints with 36 kinds, a form as JSON and free text.

**The public label plays the big AI here.** So the table shows the share of calls that a word model took and its errors against that label. It is no saving in dollars of a real run. A real big AI errs too and [that changes a lot](#when-the-big-ai-is-wrong-too).

| the work | labels | characters | taken after 500 calls | after 2,000 | after 10,000 | of those wrong, with the 95% range | a cache took | does it pay |
|---|---|---|---|---|---|---|---|---|
| spam or not (5,574 calls) | 2 | 62 | 0% (0 to 9) | 68% (55 to 70) | 83% (70 to 88) | 1.2% (0.9 to 1.6) | 7% | yes |
| pull the date out of a message | 180 | 52 | 0% | 0% (0 to 19) | 72% (67 to 73) | 1.9% (1.6 to 2.2) | 2% (2 to 3) | yes |
| the language of a text | 20 | 296 | 0% | 39% (0 to 46) | 66% (65 to 72) | 2.6% (2.2 to 3.0) | 0% | yes |
| the category of a product | 4 | 488 | 0% | 4% (0 to 20) | 46% (14 to 59) | 2.4% (2.0 to 2.9) | 14% (14 to 15) | yes |
| was there a crash, a fire or an injury | 2 | 431 | 0% | 10% (7 to 29) | 41% (33 to 66) | 1.9% (1.5 to 2.3) | 0% | yes by the mark, but [11% of the urgent ones got a wrong no](#a-rare-yes-is-missed) |
| is a comment toxic, yes or no | 2 | 206 | 0% | 0% | 16% (0 to 20) | 2.7% (1.8 to 3.8) | 0% | a little, but [nearly every toxic one that it took got a wrong no](#a-rare-yes-is-missed) |
| which part a complaint is about | 36 | 450 | 0% | 0% | 0% | none taken | 0% | no |
| what a user wants from an assistant | 60 | 32 | 0% | 0% | 0% | none taken | 0% | no from zero, 38% [with old answers](#what-check-says-and-what-came) |
| the stars of a review, 1 to 5 | 5 | 302 | 0% | 0% | 0% | none taken | 0% | no |
| the kind of a clause in a contract | 100 | 524 | 0% | 0% | 0% (0 to 14) | 6.2% (4.2 to 8.7) | 0% | no |
| fill a form as JSON | 4,199 | 106 | 0% | 0% | 0% | none taken | 1% | no |
| write an answer in free text | 9,961 | 70 | 0% | 0% | 0% | none taken | 1% | no |

Each job ran on 2026-12-25 in three random orders with a limit of 5%. The share is that of the middle order with the lowest and the highest in brackets. `characters` is the middle length of a text. A cache answers a call when the same text came before. These files hold few equal texts, so an app with many equal calls gets more from a cache. "Yes" means 20% or more and "a little" 5% or more. These marks, the twelve jobs and the data were written down before the first run and none was dropped.

This makes every table of this part again. It downloads about 330 MB:

```
python3 -m tests.measure_jobs FOLDER
```

### What decides

**How often a simple word model is wrong on all of your old answers, sure or not.** Up to about 6% it took most of the calls after an import. From 8% to 22% it took about a third or nothing. At 30% and more it took nothing. The second column of the [next table](#what-check-says-and-what-came) has this number.

The number of labels and the length of the text say little. 180 dates went well and 5 review stars did not. What counts is whether the words of the message give the label away. The words of a text show its language. A review with "love" in it can have 3, 4 or 5 stars.

### What `check` says and what came

`check` read the first half of the calls. Then [`import`](../README.md#check-your-old-logs) brought that half in and the second half came as new calls. The three numbers are the three orders.

| the work | wrong on all calls, sure or not | `check` said | taken of the second half | of those wrong |
|---|---|---|---|---|
| spam or not | 1% | 98%, 99%, 97% | 91%, 86%, 85% | 0.8% (0.5 to 1.3) |
| pull the date out of a message | 1% | 99%, 99%, 98% | 96%, 92%, 81% | 1.0% (0.7 to 1.3) |
| the language of a text | 5% | 90%, 87%, 89% | 65%, 88%, 66% | 1.5% (1.1 to 1.9) |
| the category of a product | 6% | 56%, 58%, 53% | 61%, 67%, 83% | 1.7% (1.3 to 2.2) |
| was there a crash, a fire or an injury | 4% | 84%, 83%, 77% | 80%, 71%, 73% | 1.4% (1.0 to 1.8) |
| is a comment toxic, yes or no | 8% | 23%, 33%, 27% | 16%, 43%, 25% | 2.4% (1.7 to 3.3) |
| which part a complaint is about | 30% | 2%, 3%, 0% | 0%, 0%, 0% | none taken |
| what a user wants from an assistant | 22% | 16%, 17%, 26% | 39%, 32%, 38% | 2.5% (1.8 to 3.3) |
| the stars of a review, 1 to 5 | 37% | 0%, 0%, 0% | 0%, 0%, 0% | none taken |
| the kind of a clause in a contract | 19% | 15%, 11%, 8% | 0%, 0%, 0% | none taken |
| fill a form as JSON | no labels | cannot tell | 0%, 0%, 0% | none taken |
| write an answer in free text | no labels | cannot tell | 0%, 0%, 0% | none taken |

- **Old answers help a lot.** On the assistant a word model took 0% of 10,000 calls from zero and 32% to 39% of the calls after an import of 5,000. In three more orders it was 23%, 0% and 37%.
- `check` was wrong before this test. It said 9% to 35% for the complaints and the clauses and nothing moved in these orders. It counted the calls that a word model was sure of but not the proof that the trial wants. Now it plays the trial 20 times for each of 5 word models or more.
- In six orders on the ten jobs with labels the share was 10.5 points off on average. It was too high more often than too low.
- **So `check` prints a range.** It goes from 16 points under the share to 16 points over it, or to the lowest and the highest word model if they are further apart. In 38 of 50 runs in which `check` said 1% or more the word model then took a share inside it. The 16 points come from these same runs: three of four were less far off. The furthest was 55 points off: `check` said 81% for the urgent complaints and a word model took 26%. [The rule](../tests/measure_jobs.py) was written before the last results were read.
- The mark was missed: a gap of at most 10 points on 10 of the 12 jobs, as the mean of three orders. `check` gives a share for 10 of them. It was that close on 5 in the first three orders and on 6 in the other three. A word model gets its threshold once from up to 400 answers and keeps it. That is the main reason why the share on the urgent complaints was 26% in one order and 80% in another.

### A rare yes is missed

Two of the jobs ask for a yes that is rare. The error of all calls was 1.9% and 2.7% there and hides this:

| the work | calls with a yes | a word model answered | and said no |
|---|---|---|---|
| was there a crash, a fire or an injury | 2,361 | 327 | 259 |
| is a comment toxic, yes or no | 2,319 | 97 | 95 |

The word model learned that no is nearly always right. The other calls with a yes went to the big AI because it was not sure. So 11% of all urgent complaints got a wrong no. `check` now prints a line when it finds such an answer in your log. If a missed yes does harm use [`"keep_rare": true`](#with-keep_rare).

### When the big AI is wrong too

Here the made-up big AI gave the answer of another call on 5% or 10% of the calls. "Wrong" still counts against the public label.

| the work | big AI wrong on 5%, limit 5% | big AI wrong on 10%, limit 5% | big AI wrong on 5%, limit 10% | big AI wrong on 10%, limit 20% |
|---|---|---|---|---|
| spam or not | 0% | 0% | 23% (16 to 25), 0.6% wrong | 39% (33 to 53), 1.2% wrong |
| pull the date out of a message | 0% | 0% | 34% (21 to 54), 2.3% wrong | 41% (31 to 50), 3.3% wrong |
| the language of a text | 0% | 0% | 51% (40 to 61), 1.1% wrong | 65% (36 to 65), 2.0% wrong |
| the category of a product | 0% | 0% | 6% (0 to 42), 3.1% wrong | 52% (20 to 65), 4.6% wrong |
| was there a crash, a fire or an injury | 0% | 0% | 26% (0 to 46), 2.1% wrong | 51% (46 to 71), 3.7% wrong |
| is a comment toxic, yes or no | 0% | 0% | 0% | 16% (11 to 45), 6.0% wrong |
| which part a complaint is about | 0% | 0% | 0% | 0% (0 to 15), 7.3% wrong |
| what a user wants from an assistant | 0% | 0% | 0% | 22% (0 to 27), 5.8% wrong |
| the stars of a review, 1 to 5 | 0% | 0% | 0% | 0% |
| the kind of a clause in a contract | 0% | 0% | 0% | 15% (0 to 20), 5.6% wrong |
| fill a form as JSON | 0% | 0% | 0% | 0% |
| write an answer in free text | 0% | 0% | 0% | 0% |

With a limit of 5% no word model took over on any job. An answer counts as wrong when it differs from the big AI, so a word model that is always right still differs on 5% of the calls. With a limit of twice the errors of the big AI the five easy jobs moved again. Their word models were wrong less often than the big AI.

These errors come by chance, which is the hard case. A real big AI can also err in the same way each time and a word model can learn that. [Word models have passed](#test-of-the-word-model) with recorded answers of a real one.

### What this does not show

- No live big AI answered here. No dollars and no time were measured.
- Word models only. A tiny AI that frugl trains understands more and can learn JSON. It needs a GPU and was not tried on these jobs.
- One mark was missed for the errors. On the contract clauses a word model took over in one of three orders and 6.2% of its 1,413 answers were wrong. The checks took all calls back only after about 4,900 calls.
- A second mark was missed because the dates went better than we wrote down. People made up these messages for the data set and only 180 dates come in them. Order numbers, names or amounts that are new each time are no labels and no word model learns them.
- The orders share messages, so the 95% range counts the calls of one order only.
- The calls came one at a time and waited while a word model trained. They went into the proxy in the same process and not over the network.
- Three orders show too little of the luck. In twelve orders of the spam job word models took 22% to 75% of the first 2,000 calls. Over HTTP with calls that did not wait for the training it was 8% to 75%. The means were 63% and 53% and no call failed.
- NHTSA updates its two files, so their numbers can move a little.

### The data

| the work | data | licence |
|---|---|---|
| spam or not | [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) | CC BY 4.0 |
| pull the date out of a message | [Schema-Guided Dialogue](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue) | CC BY-SA 4.0 |
| the language of a text | [WiLI-2018, 20 languages](https://zenodo.org/records/841984) | ODbL |
| the category of a product | [E-commerce text dataset](https://zenodo.org/records/3355823) | CC BY 4.0 |
| was there a crash, a fire or an injury | [NHTSA car complaints 2015 to 2019](https://www.nhtsa.gov/nhtsa-datasets-and-apis) | public data of the U.S. government |
| is a comment toxic, yes or no | [Civil Comments, 50,000 of them](https://huggingface.co/datasets/mteb/toxic_conversations_50k) | CC BY 4.0 |
| which part a complaint is about | [NHTSA car complaints 2010 to 2014](https://www.nhtsa.gov/nhtsa-datasets-and-apis) | public data of the U.S. government |
| what a user wants from an assistant | [MASSIVE, English](https://github.com/alexa/massive) | CC BY 4.0 |
| the stars of a review, 1 to 5 | [Women's E-Commerce Clothing Reviews](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews) | CC0 |
| the kind of a clause in a contract | [LEDGAR in LexGLUE](https://zenodo.org/records/5532997) | CC BY 4.0 |
| fill a form as JSON | [E2E restaurants](https://github.com/tuetschek/e2e-dataset) | CC BY-SA 4.0 |
| write an answer in free text | [Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | CC BY-SA 3.0 |

No text of them is in this repository.

## Result of a real run

One run on 2026-12-16 on a rented NVIDIA L4 GPU. The task was to sort messages from bank customers into 77 categories with a limit of 5%. The big model was Qwen3.6-35B. Its answers were made before the test and played back. The small model was Qwen3-0.6B, trained with frugl during the run. "Wrong" means different from the big model.

| step | calls | result |
|---|---|---|
| Collect | 1 to 6,124 | The big model answers everything. Then training takes 18 minutes. The test started this one by hand. The rest ran by itself. |
| Trial | 1,200 | The small model is sure on 1,043 and 34 of those differ (3.3%, upper limit 4.7%). It takes over. |
| Serve | 300 | It answers 259 (86%) and 11 of those differ (4.2%). |
| New topic | 29 | Half the messages are now about a topic that was not in the training. After 29 calls all calls are back at the big model. |
| Train again | 499 | The big model answers while new messages collect. Then training takes 22 minutes. |
| Trial | 1,200 | Sure on 799 and 21 of those differ (2.6%, upper limit 4.2%). It takes over again. |
| Serve | 272 | Old and new topic mixed. It answers 177 (65%) and 6 of those differ (3.4%). |

What this does not show:

- It is one run. The numbers for serving are small. With 11 of 259 the real error could be up to 6.9% and with 6 of 177 up to 6.6% (95%).
- No calls came in while a model trained. The test waited.
- The big model is not always right. The two models together served 453 answers. 45 of them differ from the category that a person chose and for the big model it is 39 on the same messages.
- Most calls of this test were there to collect training data. It says nothing about money saved.

## Test on messages that nobody had used before

After that run both small models answered 1,300 messages that were not used for training, thresholds or alarm levels. The marks were written down first and the test ran once on 2026-12-17 on a Mac with Metal.

| what | mark | result |
|---|---|---|
| First model: normal messages it answers itself | at least 70% | 859 of 1,000 (85.9%) |
| Those that differ from the big model | at most 5% | 27 (3.1%, upper limit 4.3%) |
| All calls are back at the big model within 100 calls when half the messages are about the new topic | in 95% of 500 random orders | in all of them, after 17 calls (median) |
| Moved back by mistake within 300 normal calls | in at most 10% of the orders | in 4.4% |
| Second model: old and new topic half and half | at least 50% | 67.9% |
| Those that differ from the big model | at most 5% | 2.1% |

On the new topic alone the first model is unsure about most messages. It answers 22 of 300 and 14 of those are wrong. That is why the calls must move back fast. For the second model it is 6 of 176 (3.4%, upper limit 6.6%).

The 500 orders draw from the same 1,300 messages. They are bank messages from 2020 and other data will give other numbers.

On consumer complaints a small model answered 304 of 600 and none of those differed. The move back was too slow there and the rule was changed after that. On an earlier receipts test another small model, trained on the answers of a big one, was too weak and got no calls. [Two more tests](more-tests.md) has the numbers.

## Test on receipts with a real bill

One live run on 2026-12-20 with the 187 test receipts of [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2), one at a time over HTTP through promptjit to the live Claude Opus 5.5. The tiny AI was Qwen3-0.6B, trained with frugl on 600 other receipts that people had marked. It ran on a MacBook Air. A receipt counts as right when every item, count, price and total is right. The two marks were written down first: at least 166 right and at most 55% of the bill.

| who read the receipts | right | bill for Claude Opus |
|---|---|---|
| Claude Opus alone | 169 of 187 | $1.675 |
| promptjit: the tiny AI and Claude Opus | 167 of 187 | $0.755 (55% less) |
| the tiny AI alone | 154 of 187 | none |

The tiny AI answered 124 receipts and 7 of those were wrong. Claude Opus answered 63 and 13 of those were wrong. The bill includes 11 answers of the tiny AI that Claude Opus checked. [All answers of this run](https://ambujone.github.io/frugl/jobs/receipt-promptjit.json)

What this does not show:

- It is one run. In replays of the same answers in other orders the bill usually fell by a little less (about 48%).
- The bill is calculated from the tokens at list price and excludes discounts. The [next run](#the-same-receipts-with-claudes-cache) has the bill with caching. The power of the laptop is not counted.
- The tiny AI started without the usual trial, because there were no 300 new receipts for it. The limit was 10% and a [check](../README.md#how-it-decides) sent receipts on when the prices did not add up.
- With the rules of that day and a limit of 5% a long run would hand this work back to Claude Opus after about 1,000 receipts in the replays and with 10% after about 6,000.

### The same receipts with Claude's cache

On 2026-12-21 the same 187 receipts went once more through promptjit with the same tiny AI. This promptjit [lets Claude cache the prompt](../README.md#use-it-with-claude) and checks less once the checks prove the error. The marks were written down first: at least 166 right and less than $1,900 for a million receipts.

| who read the receipts | right | Claude's bill for a million receipts |
|---|---|---|
| Claude Opus alone | 169 of 187 | about $9,000 |
| Claude Opus alone with caching | not run again | about $2,900 (calculated) |
| promptjit: the tiny AI and Claude Opus with caching | 168 of 187 | about $1,600 |

The bill of the run was $0.29. The tiny AI answered 124 receipts and 7 of those were wrong. Claude Opus answered 63 and 12 of those were wrong. It checked 6 answers of the tiny AI. [All answers of this run](receipts-with-cache.json)

promptjit counts the two savings apart: $0.52 by the tiny AI and $0.42 by caching.

What this does not show:

- It is one run and the bill for a million is calculated from it at list price. The cache was still warm from a practice run and fewer checks fell due than on average. With a cold start and 12 checks it would be about $1,650.
- The receipts came one after the other. If calls come less than once in five minutes the cache saves nothing.
- The tiny AI started without the usual trial again.

## Test of the word model

One run on 2026-12-21 sent recorded public data through promptjit one call at a time with a limit of 5%. The marks were written down first:

| the work | calls | when a word model took over | what it answered after that | those that differ |
|---|---|---|---|---|
| messages from bank customers, 81 labels | 7,124 | after 5,405 calls | 868 of 1,719 | 19 (2.2%) |
| medical papers, 5 labels | 5,600 | after 2,701 calls | 1,489 of 2,899 | 40 (2.7%) |

- On papers it was moved back once and a new one took over about 1,100 calls later. The table counts all of these calls.
- On 2,400 complaints with 12 labels it passed its test after 1,032 calls but answered none. promptjit replaced it at once by a newer one that did not pass. promptjit no longer does that and the run was not repeated.
- It notices a new topic late. With half the messages new all calls were back within 100 calls in 179 of 200 random orders on the bank messages and in 142 of 200 on complaints. The mark was 190. It answered a median of 1 and 2 calls wrong until then.

### Word models in many orders

On 2026-12-23 promptjit got two public sorting jobs in random orders with `"train": {}` and a limit of 5%. A made-up big model gave the label of the data as its answer.

| the work | orders | calls | when a word model first took over | what it answered of all calls | those that differ |
|---|---|---|---|---|---|
| mail of bank customers (Banking77), 77 labels | the first 5 | 10,000 each | after 4,959 to 6,012 calls | 2,519 to 2,923 | 346 of 13,548 (2.6%) |
| the same mail | 8 more | 10,000 each | after 5,111 to 6,020 calls in 5 of them | 0 to 3,018 | 260 of 12,236 (2.1%) |
| requests to an assistant (CLINC150), 150 labels | 3 | 12,000 each | after 2,705 to 4,964 calls | 2,276 to 5,336 | 283 of 12,168 (2.3%) |

<sub>In the other three of the 8 orders it took over after 9,942 calls or not within 10,000.</sub>

[`tests/measure_orders.py`](../tests/measure_orders.py) makes the numbers of this part and of the next two.

### A start with old answers

The same orders on the same day, with the first 4,000 calls of each brought in by [`import`](../README.md#check-your-old-logs) and 6,000 new calls after them. The trial used new calls only.

| the work | orders | when the word model took over | what it answered of the new calls | those that differ |
|---|---|---|---|---|
| mail of bank customers, 77 labels | the first 5 | after 351 to 653 new calls | 11,006 of 30,000 | 133 (1.2%) |
| the same mail | 4 more | after 353 to 653 new calls | 9,629 of 24,000 | 152 (1.6%) |
| requests to an assistant, 150 labels | 3 | after 351 to 652 new calls | 8,889 of 18,000 | 132 (1.5%) |

On the first five it saved $12.38 of $36.99 at $2.50 and $10 for a million tokens, checks paid.

<sub>The rule for the threshold was made on the 4 other orders and on two of the three orders with 150 labels.</sub>

In the first five orders the mail then changed after the word model had served 300 calls. With half of the calls of 10 new kinds all calls were at the big model after 24 to 80 calls. With every right answer changed it took 8 to 32 calls.

<sub>Until then the word model had answered 0 to 9 calls wrong with new kinds and 5 to 13 with changed answers.</sub>

### The pause after too many unsure calls

The share of unsure calls goes up and down by chance. The running score that watches it reached its alarm on mail that never changed, so a good word model had to go and a new one had to learn. Now the alarm is a pause: the big model answers all calls and the word model answers 150 new messages next to it. It goes on if nothing changed.

| bank mail that did not change, the first 5 orders | without the pause | with it |
|---|---|---|
| calls that the word model answered | 6,241 of 50,000 | 13,548 of 50,000 |
| those that differ | 133 (2.1%) | 346 (2.6%) |
| saved of $61.58 at $2.50 and $10 for a million tokens, checks paid | $6.88 (11%) | $15.25 (25%) |

The rule was made after a look at these five orders. In the 8 other orders one had such an alarm and its word model answered 1,949 calls instead of 1,552. In the other seven nothing is different.

Then the mail changed after the word model had served 300 calls, in the same five orders:

| the change | all calls at the big model after | wrong answers until then |
|---|---|---|
| half of the calls are of 10 new kinds | 4, 35, 52, 88 and 298 calls | 3, 3, 0, 6 and 7 |
| every right answer is another one | 12, 20, 24, 35 and 40 calls | 7, 16, 16, 19 and 26 |

With the new kinds this is the same call and the same number of wrong answers as without the pause. No word model came back while the mail stayed changed until a new one had passed its trial.

<sub>A small change is noticed late. Where one wrong answer does harm send the call with `X-Promptjit-Private: 1` and the big model answers it.</sub>

### A sudden change after many calls

When every right answer changes the slow cases are now over about as soon after 25,000 calls as after 300. The checks are fewer by then, so they are now spread evenly. The unsure calls that the big AI answers anyway now show a change too. The marks were written down first and these orders and random numbers were not used to make the rule. Every right answer changes at once. In the first 300 calls both rules do the same. Each cell has the calls until the big AI answers all of them: the middle one, the 95% point and the worst of 1,000 runs.

| the work | after 300 calls | after 2,500 calls, old rule | new rule | after 25,000 calls, old rule | new rule |
|---|---|---|---|---|---|
| bank mail, word models of 16 orders | 25, 94, 402 | 33, 137, 429 | 28, 93, 402 | 51, 254, 872 | 29, 51, 155 |
| requests to an assistant, word models of 7 orders | 19, 62, 153 | 26, 143, 521 | 25, 58, 151 | 44, 203, 521 | 28, 46, 98 |
| made-up model that is unsure on 6% of calls | 11, 36, 74 | 19, 98, 211 | 18, 45, 78 | 27, 99, 257 | 21, 45, 61 |

| nothing changed, after 25,000 calls | old rule | new rule |
|---|---|---|
| bank mail: moved back by mistake in 10,000 calls | 0.10 | 0.09 |
| bank mail: compared of 1,000 calls | 21.5 | 21.1 |
| assistant: moved back by mistake in 10,000 calls | 0.03 | 0.03 |
| assistant: compared of 1,000 calls | 21.9 | 21.6 |

What this does not show:

- Two marks were missed, both by the made-up model after 2,500 calls. It needs 45 calls at the 95% point and 78 in the worst run. The marks were 40 and 74. The old rule needed 98 and 211. After 25,000 calls it missed the first one again.
- When a fifth of the kinds got new answers it took 278 calls in the middle case on bank mail and 1,855 at the 95% point. The old rule took 353 and 2,005.
- The messages of the replays come again and again, because the data has only about 13,000 of them.
- If the big AI answers differently for a short time only the calls now move back more often than before.

## Errors for each label

The limit holds for the whole prompt. It says nothing about one label. On 2026-12-25 promptjit got four public sorting jobs with a rare label in random orders with `"train": {}` and a limit of 5%. The label of the data stands for the big model. The numbers count from the first takeover on.

| the work | orders | rare label and its share | wrong of all that the word model answered | messages with the rare label that the app got a wrong answer for |
|---|---|---|---|---|
| [text messages](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) | 5 | spam, 13.4% | 315 of 22,810 (1.4%) | 277 of 3,332 (8.3%) |
| [tweets](https://github.com/t-davidson/hate-speech-and-offensive-language) | 5 | hate, 5.8% | 1,058 of 38,126 (2.8%) | 808 of 5,522 (14.6%) |
| [comments on Wikipedia](https://huggingface.co/datasets/thesofakillers/jigsaw-toxic-comment-classification-challenge) | 3 | threat, 0.3% | 576 of 27,346 (2.1%) | 16 of 161 (9.9%) |
| [feelings](https://huggingface.co/datasets/dair-ai/emotion) | 3 | surprise, 3.6% | 109 of 3,159 (3.5%) | 8 of 357 (2.2%) |

- The word model answered 846 of the tweets with hate and 808 of those answers were wrong. The big model answered the others.
- The checks do not see it. After one run on text messages 3 of the last 309 checks were wrong and `/status` said 1.0%.
- To show that one label is wrong at most 5% of the time takes 59 checked messages with that label and no error among them (95%). With one error it takes 93. The four looks of the trial raise it from 59 to 86. A label with a share of 1% then needs about 8,600 messages and the trial ends after 1,200.
- A limit of 2% gave 4.6% to 5.0% wrong for spam in three orders. On tweets no word model took over at 2% and with 1% none did on either job.

What this does not show:

- These are word models. No model that frugl trained was tried.
- The labels came from people and people do not always agree on hate. A real big model gives other labels.
- On feelings a word model took over in one of the three orders.

[`tests/measure_labels.py`](../tests/measure_labels.py) makes these numbers from files with one message and its label on each line. The comments have four labels: threat, then hate (`identity_hate`), then toxic for the other marks and ok for none. Each comment was cut after 2,000 characters and each order has 20,000 of them.

### With keep_rare

On 2026-12-25 the same kind of test ran with [`"keep_rare": true`](../README.md#keep-the-rare-cases-with-the-big-ai) and without. Each job had random orders of at most 12,000 messages that were not used to choose the rule. "Lost" means that the app got a wrong answer for a rare message after the first takeover. It is the mean of the orders in which a tiny AI took over.

| the work | rare labels and their share | lost without | lost with it | calls that the tiny AI took with it, as a share of those without |
|---|---|---|---|---|
| [threats](https://huggingface.co/datasets/thesofakillers/jigsaw-toxic-comment-classification-challenge) in comments | threat, 0.3% | 75.5% | 0.0% | 26% |
| [requests to an assistant](https://huggingface.co/datasets/AmazonScience/massive) in 18 kinds | 3 kinds | 1.4% | 0.8% | 140% |
| [text messages](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) with most of the spam left out | spam, 1% | 52.8% | 1.2% | 74% |
| the same comments with four labels | toxic, hate and threat, 10% in all | 13.6% | 1.5% | 39% |
| text messages | spam, 13.4% | 9.1% | 1.6% | 78% |
| [comments on news](https://huggingface.co/datasets/google/civil_comments) | toxic, 7.9% | 29.2% | 3.1% | 9% |
| [tweets](https://github.com/t-davidson/hate-speech-and-offensive-language) | hate, 5.8% | 12.0% | 6.4% | 27% |

- The marks in writing before the test were at most 3% lost and at least 70% of the calls that the tiny AI took without it. The first failed on tweets and by a little on news comments. The second failed on four jobs. That is why it is off until you ask for it.
- Each job had five orders. In only one of them did a tiny AI take over with it on tweets and on news comments. So tweets got 40 more orders with it and news comments 25 more. A tiny AI took over in 4 of the 45 and in 4 of the 30. The two shares lost with it come from those. The other columns come from the first five orders.
- On tweets and news comments the word model misses nine of ten rare messages. It passes its trial seldom there and the few that pass look better than they are.
- On tweets, news comments and comments with four labels no setting of these word models reaches both marks. Seen with the right answers after 4,800 messages the best one took 29% to 57% of what the usual threshold takes. For threats it was 71% to 80%.
- Threats and the 1% of spam had fewer than 39 cases when the tiny AI learned. promptjit said there that it cannot promise anything.

What this does not show:

- The label of the data stands for the big AI. No real big AI was asked.
- The program aims at 2.5% for each kind. The known method behind it is [conformal risk control](https://arxiv.org/abs/2208.02814). The way promptjit uses it has no proof.
- The rule was chosen on text messages and tweets. Those jobs have other orders here but the same messages.
