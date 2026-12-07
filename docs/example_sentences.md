# Example sentences for the new datasets (task R3)

Five example sentences per predicate for the warm start: the **main sentence first**, then four variants that cover different kinds of the same thing (tone, length, wording, situation). Brief and rules: [TEAMMATES.md](../TEAMMATES.md) §4.1.

**How these were written:**
- Phrased like real rows: an Amazon review, or a message a bank customer would type. None is a description of the predicate.
- Written from scratch, without reading any row of Amazon Polarity or Banking77, so the warm start is not tuned to the data we evaluate on.
- For the Banking77 intents, only the 77 intent **names** were used to steer clear of close siblings (noted under each intent).

The 1-sentence warm start uses sentence 1; the 5-sentence warm start uses all five.

## Amazon Polarity: the review is negative

1. Broke after two days. Total waste of money, do not buy this.
2. I really wanted to love this book, but the plot went nowhere and I gave up halfway through.
3. Arrived with a cracked screen and the seller never answered any of my emails.
4. Two stars. The sound is okay, but the battery barely lasts an hour, nothing like the description says.
5. Worst movie I've seen in years. Boring, badly acted and way too long.

*Variety:* durable goods vs books vs a seller problem vs a mild, mixed two-star review vs media.

## Banking77: `card_arrival`

The customer's card has not arrived. Not `card_delivery_estimate` (asking how long delivery takes, before anything is late) and not `card_not_working`.

1. I ordered my card two weeks ago and it still hasn't arrived. Where is it?
2. Is there any way to track my new card? Nothing has come in the mail yet.
3. hi my card never came, what do i do
4. I was told my replacement card would be here by now but I still haven't received it.
5. It's been ten days and still no card. Did it get lost in the post?

*Variety:* a plain complaint, asking to track it, short and informal, a replacement card, a lost-in-the-post worry.

## Banking77: `pending_card_payment`

A **card payment** is still pending. Not `pending_transfer`, `pending_top_up` or `pending_cash_withdrawal`.

1. Why is the payment I made with my card at the supermarket still showing as pending?
2. I paid for a hotel with my card three days ago and it's still pending. Is something wrong?
3. card purchase stuck on pending, when will it go through
4. The shop says they got my payment, but in the app my card transaction still says pending.
5. How long does a pending card payment usually take to clear? Mine has been sitting there since Monday.

*Variety:* in-store purchase, a multi-day hotel charge, short and informal, the merchant disagrees with the app, a general "how long" question.

## Banking77: `transfer_not_received_by_recipient`

The customer **sent** money and the recipient does not have it. Not `pending_transfer` (the transfer is still processing on the customer's side), not `transfer_timing`, and not `balance_not_updated_after_bank_transfer` (money coming *in*).

1. I sent money to my friend yesterday but she says it hasn't arrived in her account.
2. The transfer shows as completed on my side, but the person I paid still hasn't got anything.
3. my landlord says he never got the rent i transferred on friday
4. I transferred 500 euros to my sister's bank abroad three days ago and she still has nothing. Where did the money go?
5. Why hasn't the recipient received my payment yet? I already checked that the account details are correct.

*Variety:* a friend, "completed but not received", rent and informal, international, details already checked.

## Banking77: `wrong_exchange_rate_for_cash_withdrawal`

The exchange rate applied to a **cash withdrawal** looks wrong. Not `card_payment_wrong_exchange_rate` (a card purchase), not `exchange_rate` (asking what the rate is), and not `cash_withdrawal_charge` (a fee rather than the rate).

1. I took out cash at an ATM abroad and the exchange rate you used was way worse than the official one.
2. Why did I get such a bad rate when I withdrew dollars in New York? I lost almost 20 euros on it.
3. the rate on my cash withdrawal in thailand was wrong, please check
4. I withdrew 200 pounds in London and was charged far more in euros than the rate shown in the app that day.
5. Your exchange rate for ATM withdrawals is a rip-off. It doesn't match the market rate at all.

*Variety:* the main complaint, a named city and amount lost, short and informal, an exact comparison with the in-app rate, an angry general complaint.
