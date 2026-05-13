# Module 7 Week A — Integration Task: Domain-Shift Analysis

Apply your fine-tuned classifier (from Lab 7A, hosted on Hugging Face Hub) to the tech / entertainment news corpus and analyze the domain-shift behavior.

Full instructions: see the **Integration Task 7A guide** linked in TalentLMS.

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env       # then edit MODEL_HUB_ID
make smoke                 # CI substitute model on 5-row fixture
make apply                 # your real model on full 1,033-row tech-news corpus
```

## for learner — fill these in before submitting

- **Hugging Face Hub model URL:** `https://huggingface.co/Rahaf2002/m7-app-review-sentiment`_
- **Reproducibility command:** `cp .env.example .env` (set MODEL_HUB_ID), then `make apply`.
 `pip install -r requirements.txt`
 `Create a .env file with MODEL_HUB_ID=Jumana6Mo/m7-app-review-sentiment`
 `Run python apply.py to generate the predictions.csv file.`
 `Run pytest to verify the integration and schema.`
- **What the model was trained on and why we're applying it here:**
  The model used in this task was fine-tuned during Lab 7A using a dataset of App Reviews. The original training data consisted of user-generated content where individuals rated and reviewed various mobile applications. These reviews were categorized into three distinct sentiment classes: Negative, Neutral, and Positive. During training, the model (based on DistilBERT) learned to associate specific linguistic patterns—such as complaints about technical bugs, praise for user interfaces, or requests for new features—with their corresponding sentiment labels. This resulted in a classifier highly specialized in the colloquial and often emotionally charged language typical of consumer feedback in the digital marketplace.

  We are applying this specialized model to a corpus of tech, entertainment, and digital-culture news articles to analyze "Domain Shift." Unlike app reviews, news articles are written in a professional, prose-heavy style with complex sentence structures and a more diverse vocabulary. While an app review might say "This app is buggy and slow" (Negative), a news article might discuss "regulatory challenges facing a tech giant" in a neutral tone. By testing the model here, we expect to observe how the classifier handles formal language that it never encountered during training. This experiment is crucial for understanding model robustness and the limitations of sentiment analysis when deployed in real-world scenarios where the input data distribution differs significantly from the training set. We specifically look for signs of misclassification and changes in prediction probability as
  indicators of the domain shift effect.

## Reflection on Domain Shift Analysis:
The transition from short, informal text to long-form journalism often causes models to become "overconfident" or "uncertain." Through this integration task, we visualize how a model's internal understanding of "negative" or "positive" sentiment is challenged by the more nuanced reporting found in news media. This analysis provides insights into the necessity of domain adaptation and the potential need for further fine-tuning or calibration when moving models from lab environments to broader, cross-domain applications.

## Submission

Open a PR from `integration-7a-domain-shift` into `main`. Paste the PR URL into TalentLMS → Module 7 → Integration Task 7A.

---

## License

This repository is provided for educational use only. See [LICENSE](LICENSE) for terms.

You may clone and modify this repository for personal learning and practice, and reference code you wrote here in your professional portfolio. Redistribution outside this course is not permitted.