# Domain-Shift Analysis: App-Review Sentiment Classifier on Tech / Entertainment News

> ****> **Analysis Summary:** This report explores the performance of a DistilBERT model fine-tuned on App Store reviews when applied to a professional news corpus. We observe significant behavior changes due to the shift from colloquial feedback to formal journalistic prose..

## Prediction distribution

How many positive / neutral / negative predictions did the model make on the 1,033 tech news articles? A small markdown table with three rows.

| Label | Count |
|---|---|
| positive | 56 |
| neutral | 376|
| negative | 601 |

## Confidence distribution

To understand model certainty, we calculated the following statistics for the predicted probabilities. These numbers indicate how well the model's internal confidence generalizes to a new domain:
- **Mean predicted probability:** : 0.5660
- **Median predicted probability:** :  0.5290
- **Proportion with probability > 0.9:** : 0.0000
- **Proportion with probability < 0.6:** : 0.6438

The confidence levels suggest that the model often operates with moderate certainty (around 0.45 to 0.75), which is lower than typical performance on its original training domain. This drop in confidence is a standard indicator of domain shift.
## Five qualitative examples

Pick five articles that, together, illustrate domain shift. For each:
- Article id and a short excerpt
- Predicted label and probability
- Your interpretation: reasonable / suspicious / clearly wrong; what domain-shift pattern it exposes.

### Example 1
Article ID: NEWS_0001

Excerpt: (CNN) -- Oscar-winning filmmaker Roman Polanski has been arrested in Switzerland on a decades-old arrest warrant...

Predicted Label: negative (0.7276)

Interpretation: Reasonable. The model correctly identified the negative tone. Keywords like "arrested" and "warrant" are strongly associated with negative sentiment. This high confidence score suggests the model's training on app complaints (e.g., "illegal," "scam") translates well to legal trouble.

### Example 2
Article ID: NEWS_0004

Excerpt: (CNN) -- Forbes' list of the world's wealthy has named Warren Buffett the richest person on the planet...

Predicted Label: negative (0.4518)

Interpretation: Clearly Wrong. This exposes a major domain-shift issue. While "richest person" is a positive financial milestone, the model assigned it a negative label. It likely struggles with financial success terminology, perhaps misinterpreting formal reporting as a "complaint" or "issue."

### Example 3
Article ID: NEWS_0007

Excerpt: (CNN) -- If you're on Facebook, Twitter or any other social networking site, you could be the next victim. Experts say cybercrooks are lurking...

Predicted Label: negative (0.5119)

Interpretation: Reasonable. The model picked up on "victim" and "cybercrooks." In the context of app reviews, users often use these terms when discussing security bugs or microtransactions, making this a successful overlap between domains.

### Example 4
Article ID: NEWS_0008

Excerpt: Editor's Note: Reese Witherspoon, the Academy Award-winning actress, is honorary chairman of the Avon Foundation...

Predicted Label: neutral (0.4646)

Interpretation: Reasonable. The model identifies factual, biographical information as neutral. However, the low probability (0.46) indicates uncertainty in distinguishing professional titles and organizational roles from the emotive language found in its original training data.

### Example 5
Article ID: NEWS_0010

Excerpt: (CNN) -- Flamboyant and fearless, Roberto Cavalli is the peacock of the fashion world; with his body-hugging clothes...

Predicted Label: positive (0.4646)

Interpretation: Reasonable. Adjectives like "fearless" are used here as praise. The model likely associated this with positive feedback (e.g., "fearless design"). However, the nuanced fashion context results in a relatively low confidence score compared to more direct technical praise.

## Engineering judgment

One paragraph: would you ship this model to production for news domain sentiment classification? Why or why not? Be concrete — calibration concerns, confidence thresholding, the cost of false positives in this specific domain.

I would strongly advise against shipping this model to a production environment for news sentiment classification without significant retraining. The domain shift between consumer app reviews and professional news prose is too vast for the current classifier to handle reliably. As seen in the qualitative examples (particularly Example 2), the model often mislabels neutral or positive financial news as negative, likely due to a lack of understanding of formal journalistic vocabulary. From an engineering perspective, the model's confidence is poorly calibrated for this new data; it often assigns labels with probabilities below 0.6, which is too low for automated systems. In the news domain, the cost of false positives—such as labeling a serious report about a public figure incorrectly—could lead to misinformation or brand damage. To make this model "production-ready," we would need to implement a strict confidence threshold (ignoring anything below 0.8) and perform extensive fine-tuned on a manually labeled news corpus to bridge the semantic gap between "user complaints" and "factual reporting."