# Example sentences, second set (robustness check)

The main sentence goes first, then four variants that cover different kinds. `scripts/run_new_datasets.py` reads this file and refuses to run while any line starts with `TODO`.

**Provenance (Dec 6):** the robustness-check set; results in `results/sentences_claude/`. The main set is `sentences/example_sentences.md` (Prashanth). The template had not reached teammate B, so these sentences were written by Claude (the coding assistant) from the predicate names and descriptions only, without reading any row of Amazon Polarity or Banking77, as a user writing a query would.

## `negative` (Amazon Polarity: the product review is negative)

- Total waste of money, it broke after two days and the seller never answered my emails.
- I really wanted to like this book but the story was boring and I gave up halfway.
- Do NOT buy. Cheap plastic, smells awful, nothing like the picture.
- The headphones sound fine but the battery barely lasts an hour, very disappointed.
- Arrived late and the wrong size, and returning it cost more than it was worth. One star.

## `card_arrival` (Banking77: when will my new card arrive)

- I ordered my new card two weeks ago and it still hasn't arrived, where is it?
- Has my card been sent yet? Nothing in the mail so far.
- how long until my card shows up
- I've been waiting ages for the replacement card you promised, can you check on it?
- My card should have come by now according to the app but my mailbox is empty.

## `pending_card_payment` (Banking77: why is my card payment still pending)

- Why is the payment I made with my card still showing as pending?
- I bought something in a shop three days ago and the charge is still pending, is that normal?
- card payment stuck on pending
- The restaurant transaction on my card hasn't gone through yet, it just says pending.
- How long does it take for a pending card purchase to actually complete?

## `transfer_not_received_by_recipient` (Banking77: a transfer I sent has not reached the recipient)

- I sent money to my friend yesterday but she says she still hasn't received it.
- The transfer left my account but the person I paid never got it.
- my landlord says the rent transfer never arrived
- I transferred funds to another bank two days ago and the recipient still sees nothing. What's going on?
- Why hasn't my brother got the money I sent him? It shows as completed on my side.

## `wrong_exchange_rate_for_cash_withdrawal` (Banking77: wrong exchange rate on a cash withdrawal)

- I took cash out of an ATM abroad and the exchange rate you charged me was wrong.
- The rate on my cash withdrawal in euros is much worse than the official rate, why?
- withdrew money overseas and got a terrible conversion rate
- I was charged more than I should have been for withdrawing dollars, the exchange rate doesn't match what the app showed.
- Can you explain the exchange rate applied to my ATM withdrawal in Mexico? It seems off.
