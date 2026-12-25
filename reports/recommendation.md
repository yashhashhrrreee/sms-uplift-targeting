# Who should get the SMS? Recommendation

**Bottom line.** The message works: 63.65% of customers who got it bought, against 60.33% who did not. But a message that costs money is not worth sending to everyone. In 4 of the 12 cost and profit cases below, picking customers with the model was shown to beat texting everyone; in the others the answer is "about the same" or "not shown to pay". Picking the biggest recent spenders is the wrong way to choose.

## What to do
Find the row for your cost per message and your profit from one extra purchase. **Both are assumptions, not X5 figures, and the money is in assumed rubles.** "Net profit per client" is profit after paying for messages, spread over every client on the list. Each row was checked on customers the model never saw. A gain of only a few tenths of a ruble per client is small next to the uncertainty in the assumed costs.

| Cost per message | Profit per extra purchase | What to do | Net profit per client, that share (plausible range) | Texting everyone |
|---|---|---|---|---|
| 1 | 40.00 | **Text the top 45%.** Pays. Not shown better than texting everyone, which is not shown to pay. | 0.42 (0.20 to 0.62) | 0.33 (-0.01 to 0.63) |
| 1 | 80.00 | **Text the top 75%.** Pays. Not shown better than texting everyone, which also pays. | 1.58 (1.03 to 2.13) | 1.66 (0.99 to 2.27) |
| 1 | 120.00 | **Text everyone.** Pays. | 2.99 (1.98 to 3.90) | 2.99 (1.98 to 3.90) |
| 1 | 85.46 | **Text the top 75%.** Pays. Not shown better than texting everyone, which also pays. | 1.74 (1.15 to 2.33) | 1.84 (1.13 to 2.49) |
| 3 | 40.00 | **Text the top 5%.** Pays and beats texting everyone. | 0.11 (0.04 to 0.17) | -1.67 (-2.01 to -1.37) |
| 3 | 80.00 | **Text the top 25%.** Pays and beats texting everyone. | 0.53 (0.22 to 0.84) | -0.34 (-1.01 to 0.27) |
| 3 | 120.00 | **Text the top 45%.** Pays. Not shown better than texting everyone, which is not shown to pay. | 1.25 (0.59 to 1.87) | 0.99 (-0.02 to 1.90) |
| 3 | 85.46 | **Text the top 25%.** Pays and beats texting everyone. | 0.61 (0.29 to 0.94) | -0.16 (-0.87 to 0.49) |
| 5 | 40.00 | **Do not roll out.** The top 5% is not shown to pay (it loses less than texting everyone). Pilot first. | 0.01 (-0.06 to 0.07) | -3.67 (-4.01 to -3.37) |
| 5 | 80.00 | **Do not roll out.** The top 20% is not shown to pay (it loses less than texting everyone). Pilot first. | 0.20 (-0.09 to 0.47) | -2.34 (-3.01 to -1.73) |
| 5 | 120.00 | **Text the top 25%.** Pays and beats texting everyone. | 0.66 (0.21 to 1.13) | -1.01 (-2.02 to -0.10) |
| 5 | 85.46 | **Do not roll out.** The top 20% is not shown to pay (it loses less than texting everyone). Pilot first. | 0.28 (-0.02 to 0.57) | -2.16 (-2.87 to -1.51) |

"The top 25%" means the customers the model ranks most likely to be persuaded, highest first. Between the rows nothing has been tested: use the planning app (`streamlit run app.py`), which warns outside this range, and run a pilot.

## What it is worth
In the case we assumed (3 rubles per message, about 85.46 rubles profit per extra purchase), texting the top 25% of 100,000 customers would earn about 61,000 rubles after message costs (plausible range 29,000 to 94,000). Texting everyone would lose about 16,000 rubles (from a loss of 87,000 to a gain of 49,000). These totals assume your list resembles the customers tested: people who bought in roughly the last three weeks. A list with many lapsed customers would behave differently.

## How sure are we
- **Very sure the message works:** purchases rose 3.32 points (plausible range 2.90 to 3.75) among 200,039 customers assigned at random.
- **Fairly sure the model finds people who respond more.** Because of the message, the model's top 10% bought 9.68 points more often, its top 25% 6.38, everyone 3.32. The top 25% of recent big spenders: only 0.75. They tend to buy anyway.
- **Not sure how much money it makes.** That depends on the real cost and profit. The ranges cover chance variation in one test (on 60,012 customers), not errors in the assumed costs.
- **The model's sizes are too confident.** It orders customers well, but its predicted gains are more spread out than reality, so use it to decide who goes first, not to promise a number.

## What we assumed
Cost and profit as above (20% of a typical receipt of 427.29; an extra purchase is worth one typical receipt). Your list resembles the customers tested. Everything they bought in the data came before the message. One experiment, one split into training and test customers.

## What to test next
1. **A real pilot:** model-picked customers for part of a list, everyone on another part, no one on a third; measure profit over a longer period with the real costs.
2. **Replace the assumed cost and profit** with X5's real figures and read the answer from the table or the app.
3. **Check lapsed customers separately;** they were not in this data.
