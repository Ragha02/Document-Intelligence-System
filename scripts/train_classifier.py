from datasets import load_dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoProcessor,
    Trainer,
    TrainingArguments,
    default_data_collator,
)

from src.classification.constants import RVL_CDIP_LABELS
from src.config.settings import get_settings


def main() -> None:
    settings = get_settings()
    dataset = load_dataset("aharley/rvl_cdip")
    labels = RVL_CDIP_LABELS

    processor = AutoProcessor.from_pretrained(
        settings.classifier_model_id,
        apply_ocr=True,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        settings.classifier_model_id,
        num_labels=len(labels),
        id2label={index: label for index, label in enumerate(labels)},
        label2id={label: index for index, label in enumerate(labels)},
    )

    def preprocess(example):
        encoded = processor(images=example["image"], return_tensors="pt")
        return {
            "pixel_values": encoded["pixel_values"][0],
            "labels": example["label"],
        }

    train_dataset = dataset["train"].shuffle(seed=42).select(range(2000)).with_transform(preprocess)
    eval_dataset = dataset["validation"].shuffle(seed=42).select(range(400)).with_transform(preprocess)

    args = TrainingArguments(
        output_dir=str(settings.classifier_checkpoint_dir),
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        num_train_epochs=1,
        logging_steps=25,
        evaluation_strategy="steps",
        eval_steps=100,
        save_steps=100,
        save_total_limit=2,
        remove_unused_columns=False,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=default_data_collator,
    )
    trainer.train()
    trainer.save_model(str(settings.classifier_checkpoint_dir))
    processor.save_pretrained(str(settings.classifier_checkpoint_dir))


if __name__ == "__main__":
    main()
