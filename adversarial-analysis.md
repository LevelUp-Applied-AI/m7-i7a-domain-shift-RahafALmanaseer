# Adversarial Analysis Memo: Model Decision Boundary Study

## Per-hypothesis accuracy

The following table summarizes the performance of the fine-tuned DistilBERT classifier across the six hypothesized failure modes.

| Hypothesis Category | Correct | Incorrect | Accuracy |
|---------------------|---------|-----------|----------|
| negation            | 3       | 2         | 60.0%    |
| lexical_trigger     | 5       | 0         | 100.0%   |
| domain_shift        | 2       | 4         | 33.3%    |
| length_extreme      | 3       | 2         | 60.0%    |
| sarcasm             | 0       | 5         | 0.0%     |
| other               | 3       | 1         | 75.0%    |
| **Overall**         | **16**  | **14**    | **53.33%**|

## Confirmed hypotheses

The model's failure in the following categories confirmed my initial hypotheses regarding its lack of deep semantic understanding:

- **Sarcasm (0% Accuracy):** As predicted, the model failed every sarcastic example. For instance, in **Row ID 17** ("Oh wonderful, another update that takes up 2GB and adds nothing"), the model predicted **positive** with high confidence. Similarly, in **Row ID 18** ("I love how the app waits until I'm in a meeting to crash"), the model predicted **positive**. This confirms that the model is a "literal" classifier that prioritizes surface-level sentiment words like "wonderful" and "love" while completely ignoring the ironic context.
- **Domain Shift (33.3% Accuracy):** The model struggled significantly with news prose. In **Row ID 11** ("Trump hails Xi as a ‘great leader’..."), the model predicted **positive** instead of the expected **neutral**. In **Row ID 12** ("Iran condemns US-Israel’s expansionism..."), it predicted **negative**. This confirms that the model cannot distinguish between *reported* sentiment in news and *expressed* sentiment in reviews; it treats factual reporting verbs as direct sentiment indicators.

## Refuted hypotheses

Interestingly, the model handled some categories much better than I anticipated:

- **Lexical Trigger (100% Accuracy):** I hypothesized that the model would be "tricked" by oxymorons or conflicting words. However, it achieved perfect accuracy here. In **Row ID 7** ("It is a beautiful disaster of an app"), the model correctly predicted **negative**. This refutes my hypothesis that single positive adjectives would distract the model. Instead, it suggests the model has learned to prioritize high-impact negative nouns (like "disaster", "trash", or "ruining") over preceding positive modifiers.
- **Negation (60% Accuracy):** While I expected the model to miss most negation cues, it correctly handled 3 out of 5 cases. It successfully classified **Row ID 5** ("Not a single thing works..."), suggesting that it has captured some simple negative syntactic structures, even if it fails on more complex ones like "far from being a waste of time" (**Row ID 3**).

## What the results reveal about the decision boundary

The adversarial evaluation reveals several specific characteristics of the model's decision boundary:

1. **Over-reliance on High-Intensity Sentiment Tokens:** The decision boundary is heavily influenced by the presence of "anchor" words (e.g., "love", "great", "thanks"). In the presence of these tokens, the model is unable to trigger a "polarity flip," which is why **Sarcasm** failed entirely. The boundary treats "love" as a nearly guaranteed "positive" signal regardless of the rest of the sentence.
2. **Narrow Domain Calibration:** The results show that the model’s neutral-label boundary is calibrated strictly for the app-review domain. It lacks a "factual/reporting" feature space. Consequently, the model misclassifies news headlines because its decision boundary interprets reporting verbs (like "hails" or "condemns") as sentiment-bearing cues equivalent to review adjectives.
3. **Noun-Adjective Priority Weighting:** The success in **lexical_trigger** reveals that the decision boundary is not easily swayed by modifiers if a strong negative noun is present. The model seems to assign higher weights to negative nouns than to the adjectives describing them, which helps it maintain accuracy in "beautiful disaster" scenarios but makes it vulnerable to sarcasm where the noun itself appears positive.
