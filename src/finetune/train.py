import os
import mlflow
from transformers import (
    BertTokenizerFast,
    BertForSequenceClassification,
    Trainer,
    TrainingArguments
)
from datasets import load_dataset

class AegisLendModelTrainer:
    def __init__(self, model_name: str = "bert-base-uncased"):
        self.tokenizer = BertTokenizerFast.from_pretrained(model_name)
        self.model = BertForSequenceClassification.from_pretrained(model_name, num_labels=3)

    def prepare_dataset(self):
        # Loading a financial dataset (e.g., Financial PhraseBank or custom risk dataset)
        dataset = load_dataset("financial_phrasebank", "sentences_allagree", trust_remote_code=True)
        
        def tokenize_function(examples):
            return self.tokenizer(examples["sentence"], padding="max_length", truncation=True, max_length=128)
            
        tokenized_datasets = dataset.map(tokenize_function, batched=True)
        return tokenized_datasets

    def train_and_evaluate(self, train_dataset, eval_dataset):
        mlflow.start_run(run_name="AegisLend_BERT_FineTuning")
        
        training_args = TrainingArguments(
            output_dir="models/bert_risk_classifier",
            eval_strategy="epoch",
            learning_rate=2e-5,
            per_device_train_batch_size=8,
            per_device_eval_batch_size=8,
            num_train_epochs=1,
            weight_decay=0.01,
            logging_steps=10,
            report_to="mlflow"
        )

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
        )

        # Run training epoch
        trainer.train()

        # Save model checkpoint
        trainer.save_model("models/bert_risk_classifier")
        self.tokenizer.save_pretrained("models/bert_risk_classifier")

        mlflow.end_run()
        print("Training complete. Model saved and logged to MLflow.")