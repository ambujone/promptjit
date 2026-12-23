# You can give half of your complaints to a tiny AI

You sort complaints about banks, loans and credit reports. In this test a tiny AI did 304 of 600 by itself and none of its answers differed from the big model. An early run on receipts is on this page too. The [later receipts test](results.md#test-on-receipts-with-a-real-bill) cut the bill by 55%.

The marks of each test were written down first. Each test ran once on 2026-12-18 on a rented NVIDIA L40S GPU. The limit was 5%. The big model was Qwen3.6-35B. "Wrong" means different from the big model. Its answers were made before the test and played back.

## Complaints to one label

The job was to sort a consumer complaint about a bank, a loan or a credit report into one of 12 labels. The small model was Qwen3.5-0.8B, trained on 1,375 complaints.

| what | mark | result | |
|---|---|---|---|
| Normal complaints it answers itself | at least 50% of 600 | 304 (50.7%) | passed |
| Those that differ from the big model | upper limit at most 5% | 0 of 304 (upper limit 1.0%) | passed |
| All calls are back at the big model within 100 calls when half the complaints are of a new kind | in 95% of 500 random orders | in 6.2%, after 693 calls (median) | failed |
| Moved back by mistake within 300 normal calls | in at most 10% of the orders | in none | passed |

The new kind was complaints about student loans. The small model was unsure about most of them, so they went to the big model anyway. It answered 22 of 300 and 6 of those were wrong.

The move back was slow because the small model is often unsure on normal complaints too. A few more unsure calls did not stand out.

promptjit now also watches for answers that the small model never gave in its trial. Replayed on these same answers all calls were back within 100 calls in all 500 orders, after 25 calls (median). The idea came from this test, so that is a check and not new proof. [How it decides](../README.md#how-it-decides) has the rule.

An earlier version of this job asked for four fields. It stopped before a small model was trained. The big model chose the same product as the consumer on 81% of 100 complaints and the plan asked for 85%.

## Receipts to JSON

A later test with another small model and a fixed output cut the bill by 55%. [See that test](results.md#test-on-receipts-with-a-real-bill).

The job was to turn the text of a shop receipt into JSON with its items, subtotal, tax, total and how it was paid. One field that differs makes the whole receipt wrong. The small model was Qwen3-0.6B, trained on 441 receipts.

| what | mark | result | |
|---|---|---|---|
| Normal receipts it answers itself | at least 50% of 165 | none | failed |
| Those that differ from the big model | at most 5% | nothing to measure | failed |
| All calls are back at the big model within 100 calls when half the receipts are of a new kind | in 95% of 500 random orders | the small model never took over | failed |
| Moved back by mistake within 300 normal calls | in at most 10% of the orders | the small model never took over | failed |

On 157 receipts that were kept out of the training 66 of its answers differed from the big model (42%). It was not sure enough of any receipt to stay under the limit. So promptjit refused it and the big model kept every call.

What went wrong, from reading the 66 after the run:

- The prompt left choices open, such as a topping as an item of its own or an empty subtotal. Most of the differences are of this kind. Only 2 of the 66 had other amounts.
- The big model was not steady either. Asked the same 100 receipts again it gave another answer on 12 of them. That is more than the limit of 5%.

## What this does not show

- Each job is one run with recorded answers. Nothing here is from live calls.
- "Not wrong" means the same as the big model. The big model chose the same product as the consumer on 441 of the 600 normal complaints (73.5%).
- The tests did not measure money saved.

## Data

- Receipts: [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) by NAVER Clova (CC BY 4.0), real receipts from Indonesia.
- Complaints: the [Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/) of the CFPB, complaints received in September and October 2025.

No receipt or complaint text is in this repository.
