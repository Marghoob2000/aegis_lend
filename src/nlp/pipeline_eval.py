from transformers import pipeline

class AegisLendNLPPipeline:
    def __init__(self):
        # Zero-shot classifier for risk tier categorization
        self.zero_shot_classifier = pipeline(
            "zero-shot-classification",
            model="facebook/bart-large-mnli"
        )
        # Named Entity Recognition to pull out employers, monetary amounts, and entities from bank text
        self.ner_pipeline = pipeline(
            "ner",
            model="dslim/bert-base-NER",
            aggregation_strategy="simple"
        )

    def classify_risk_tier(self, applicant_summary_text: str) -> dict:
        candidate_labels = ["Low Risk", "Medium Risk", "High Risk Default"]
        result = self.zero_shot_classifier(applicant_summary_text, candidate_labels)
        return {
            "top_label": result["labels"][0],
            "confidence_score": result["scores"][0],
            "all_scores": dict(zip(result["labels"], result["scores"]))
        }

    def extract_entities(self, text: str):
        return self.ner_pipeline(text)