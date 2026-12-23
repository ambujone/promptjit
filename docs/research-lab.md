# You can cut the bill for sorting medical papers by 79%

You sort papers by kind of study: randomized trial, systematic review, case report, observational study or review. A big AI does it well and you pay for every paper. In this test a tiny AI took over 478 of 500 papers and Claude's bill fell by 79%.

The research lab is an example and not a customer. The papers are real and public.

| who sorted the 500 papers | right | Claude's bill | for a million papers |
|---|---|---|---|
| Claude Opus alone | 473 | $1.94 | about $3,900 |
| promptjit: the tiny AI and Claude Opus | 480 | $0.42 (79% less) | about $830 |
| the tiny AI alone | 473 | none | none |
| the tiny AI before its training | 221 | none | none |

Through promptjit the tiny AI answered 478 papers and 14 of those were wrong. Claude Opus answered 22 and 6 of those were wrong. The bill includes 79 answers of the tiny AI that Claude Opus checked. [All answers of this run](research-lab.json)

## How it ran

- **The papers:** titles and abstracts from PubMed with the kind that PubMed's own indexers gave them. That kind is the right answer. Only papers with exactly one of the five kinds were used and 100 of each in the test.
- **The tiny AI:** Qwen3-0.6B, trained with frugl on 5,051 papers from 2014 to 2017 and the kinds that PubMed gave them. It learned nothing from Claude's answers. The training took 3 hours and 11 minutes on one free NVIDIA T4 at Kaggle.
- **The big AI:** Claude Opus 5.5 with a prompt that explains each kind.
- **promptjit's own trial:** 301 papers from the second half of 2018. Both AIs answered them and Claude's answers cost $1.16. Then the tiny AI took over by itself. The limit was 10% of answers that differ from Claude Opus.
- **The test:** 500 papers from 2019, one at a time over HTTP on a MacBook Air. It ran once on 2026-12-21.

## The marks

They were written down before the training and before any model saw a test paper.

| what | mark | result | |
|---|---|---|---|
| Right with promptjit | at most 5 papers fewer than Claude Opus alone | 480 against 473 | passed |
| Claude's bill, checks included | at most half of Claude Opus alone | 21% | passed |
| promptjit's trial | the tiny AI passes by itself and keeps the work to the end | it did | passed |
| What the training did | at least 20 points more than before | 94.6% against 44.2% | passed |

## What this does not show

- It is one run. A gap of 7 papers in 500 is too small to say that one of them is better.
- The tiny AI learned from the same kind of labels that it is judged by. Claude Opus had only the written rules.
- The job is not very hard. A plain search for words such as "randomized" gets 418 of the 500 right. No cheaper big AI was tried.
- A lab needs papers with the right answers to train on. This run does not show how it goes when the tiny AI learns from the answers of the big one.
- A real lab does not get the same number of each kind. Papers that PubMed gave none or several of the five kinds were left out.
- The bill is calculated from the tokens at list price and excludes discounts. The trial is not in the table. With it all 801 papers cost $1.58 against $3.10, which is 49% less. Your computer and its power are not counted. The prompt is too short for Claude's cache.
- Other work will give other numbers.

## Data

Titles, abstracts and kinds come from [PubMed](https://pubmed.ncbi.nlm.nih.gov/) of the U.S. National Library of Medicine. The answers list each paper by its PubMed number. No abstract is in this repository.
