import argparse
import os
import numpy as np
import evaluate
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    TrainingArguments,
    Trainer,
    DataCollatorForTokenClassification,
)

# --- CUSTOM IMPORTS ---

from dataset import PIIDataset
from labels import LABELS, LABEL2ID, ID2LABEL

def compute_metrics(p):
    """
    Calculate Precision, Recall, F1 using seqeval.
    Required for NER tasks to see per-entity performance.
    """
    metric = evaluate.load("seqeval")
    predictions, labels = p
    predictions = np.argmax(predictions, axis=2)

    # Convert IDs back to Label Strings, ignoring -100 (padding)
    true_predictions = [
        [ID2LABEL[p] for (p, l) in zip(prediction, label) if l != -100]
        for prediction, label in zip(predictions, labels)
    ]
    true_labels = [
        [ID2LABEL[l] for (p, l) in zip(prediction, label) if l != -100]
        for prediction, label in zip(predictions, labels)
    ]

    results = metric.compute(predictions=true_predictions, references=true_labels)
    return {
        "precision": results["overall_precision"],
        "recall": results["overall_recall"],
        "f1": results["overall_f1"],
        "accuracy": results["overall_accuracy"],
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="distilbert-base-uncased")
    parser.add_argument("--train", type=str, default="data/train.jsonl")
    parser.add_argument("--dev", type=str, default="data/dev.jsonl")
    parser.add_argument("--out_dir", type=str, default="output_model")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    print(f"Loading Tokenizer: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    # --- DATA LOADING (Self-Generating) ---
    print("Initializing Training Data...")
    # This will generate the file if it doesn't exist!
    train_dataset = PIIDataset(
        path=args.train,
        tokenizer=tokenizer,
        label_list=LABELS,
        is_train=True,
        generate_if_missing=True,
        gen_size=1200 # Set size for fresh generation
    )
    
    print("Initializing Validation Data...")
    dev_dataset = PIIDataset(
        path=args.dev,
        tokenizer=tokenizer,
        label_list=LABELS,
        is_train=False, # Standard dev set
        generate_if_missing=True,
        gen_size=200
    )

    print(f"Loaded {len(train_dataset)} training samples.")
    print(f"Loaded {len(dev_dataset)} validation samples.")

    # --- MODEL SETUP ---
    print("Initializing Model...")
    model = create_model(args.model_name)

    # --- TRAINING ARGUMENTS ---
    training_args = TrainingArguments(
        output_dir=args.out_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        push_to_hub=False,
    )

    # --- COLLATOR ---
    # We use the standard HF DataCollator which handles padding dynamically
    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

    # --- TRAINER ---
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=dev_dataset,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    # --- EXECUTION ---
    print("Starting Training...")
    trainer.train()

    print(f"Saving model to {args.out_dir}...")
    trainer.save_model(args.out_dir)
    tokenizer.save_pretrained(args.out_dir)
    print("Done!")

if __name__ == "__main__":
    main()


# import argparse
# import json
# import os
# import numpy as np
# from datasets import Dataset
# from transformers import (
#     AutoTokenizer,
#     AutoModelForTokenClassification,
#     TrainingArguments,
#     Trainer,
#     DataCollatorForTokenClassification,
# )
# import evaluate

# # --- CONFIGURATION ---
# # Mapping our entities to ID tags
# # BIO scheme: B = Beginning, I = Inside, O = Outside
# LABELS_LIST = [
#     "O",
#     "B-CREDIT_CARD", "I-CREDIT_CARD",
#     "B-PHONE", "I-PHONE",
#     "B-EMAIL", "I-EMAIL",
#     "B-PERSON_NAME", "I-PERSON_NAME",
#     "B-DATE", "I-DATE",
#     "B-CITY", "I-CITY",
#     "B-LOCATION", "I-LOCATION",
# ]
# ID2LABEL = {i: label for i, label in enumerate(LABELS_LIST)}
# LABEL2ID = {label: i for i, label in enumerate(LABELS_LIST)}

# def load_data(file_path):
#     """Parses the JSONL data into a Hugging Face Dataset format."""
#     data = []
#     with open(file_path, "r") as f:
#         for line in f:
#             data.append(json.loads(line))
    
#     # Convert to dictionary format for Dataset
#     return Dataset.from_list(data)

# def tokenize_and_align_labels(examples, tokenizer):
#     """
#     The Critical Function:
#     1. Tokenizes text.
#     2. Maps character-level labels (start/end) to token-level labels (BIO).
#     3. Handles subword splitting (only label the first subword).
#     """
#     tokenized_inputs = tokenizer(
#         examples["text"], 
#         truncation=True, 
#         is_split_into_words=False, # Our input is a raw string, not pre-split
#         padding=False # We use dynamic padding in the collator later
#     )

#     labels = []
#     for i, labels_list in enumerate(examples["entities"]):
#         # Create a map of character index to label
#         # Default to 'O'
#         text_len = len(examples["text"][i])
#         char_labels = ["O"] * text_len
        
#         for entity in labels_list:
#             start, end, label = entity["start"], entity["end"], entity["label"]
#             # Mark Beginning
#             if start < text_len:
#                 char_labels[start] = f"B-{label}"
#             # Mark Inside
#             for k in range(start + 1, min(end, text_len)):
#                 char_labels[k] = f"I-{label}"

#         # Now map character labels to tokens
#         word_ids = tokenized_inputs.word_ids(batch_index=i)
#         previous_word_idx = None
#         label_ids = []
        
#         # We need the offset mapping to know which characters a token corresponds to
#         # Note: 'return_offsets_mapping=True' must be enabled in tokenizer call if not fast
#         # But 'word_ids' is cleaner. Let's use offset_mapping for precision.
        
#         # Re-tokenize with offsets to be precise
#         encoding = tokenizer(examples["text"][i], return_offsets_mapping=True, truncation=True)
#         tokens = encoding.encodings[0].tokens
#         offsets = encoding.encodings[0].offsets
        
#         for idx, (start, end) in enumerate(offsets):
#             # Special tokens ([CLS], [SEP]) have offset (0,0)
#             if start == end:
#                 label_ids.append(-100) # PyTorch ignores -100
#                 continue
            
#             # Check the label of the *first* character of this token
#             # This is a simplification; for strict alignment we might check overlap
#             # but for STT, checking the start is usually sufficient.
#             token_label = char_labels[start]
            
#             # Subword handling: If we are inside a token that was split
#             # usually we only label the first piece, or label all.
#             # Here we label all pieces consistent with the character span.
#             # However, standard BERT NER often masks subsequent subwords (sets to -100).
#             # Let's try labeling them explicitly to help the model recover fragmented entities.
            
#             if token_label.startswith("B-"):
#                 # If this token starts a word but the previous token was the same entity...
#                 # Actually, simply mapping char->token is safer.
#                 label_ids.append(LABEL2ID[token_label])
#             elif token_label.startswith("I-"):
#                 label_ids.append(LABEL2ID[token_label])
#             else:
#                 label_ids.append(LABEL2ID["O"])

#         labels.append(label_ids)

#     tokenized_inputs["labels"] = labels
#     return tokenized_inputs

# def compute_metrics(p):
#     """Calculate Precision, Recall, F1 using seqeval."""
#     metric = evaluate.load("seqeval")
#     predictions, labels = p
#     predictions = np.argmax(predictions, axis=2)

#     true_predictions = [
#         [LABELS_LIST[p] for (p, l) in zip(prediction, label) if l != -100]
#         for prediction, label in zip(predictions, labels)
#     ]
#     true_labels = [
#         [LABELS_LIST[l] for (p, l) in zip(prediction, label) if l != -100]
#         for prediction, label in zip(predictions, labels)
#     ]

#     results = metric.compute(predictions=true_predictions, references=true_labels)
#     return {
#         "precision": results["overall_precision"],
#         "recall": results["overall_recall"],
#         "f1": results["overall_f1"],
#         "accuracy": results["overall_accuracy"],
#     }

# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--model_name", type=str, default="distilbert-base-uncased")
#     parser.add_argument("--train", type=str, required=True)
#     parser.add_argument("--dev", type=str, required=True)
#     parser.add_argument("--out_dir", type=str, required=True)
#     parser.add_argument("--epochs", type=int, default=5) # 5 epochs is usually enough for this size
#     parser.add_argument("--batch_size", type=int, default=16)
#     args = parser.parse_args()

#     # 1. Load Data
#     print("Loading data...")
#     raw_train = load_data(args.train)
#     raw_dev = load_data(args.dev)

#     # 2. Tokenizer
#     print(f"Loading tokenizer: {args.model_name}")
#     tokenizer = AutoTokenizer.from_pretrained(args.model_name)

#     # 3. Preprocessing
#     print("Tokenizing...")
#     train_dataset = raw_train.map(
#         lambda x: tokenize_and_align_labels(x, tokenizer),
#         batched=True,
#         remove_columns=raw_train.column_names
#     )
#     dev_dataset = raw_dev.map(
#         lambda x: tokenize_and_align_labels(x, tokenizer),
#         batched=True,
#         remove_columns=raw_dev.column_names
#     )

#     # 4. Model
#     print("Initializing model...")
#     model = AutoModelForTokenClassification.from_pretrained(
#         args.model_name,
#         num_labels=len(LABELS_LIST),
#         id2label=ID2LABEL,
#         label2id=LABEL2ID
#     )

#     # 5. Training Args
#     training_args = TrainingArguments(
#         output_dir=args.out_dir,
#         eval_strategy="epoch",
#         save_strategy="epoch",
#         learning_rate=2e-5, # Low LR is good for fine-tuning
#         per_device_train_batch_size=args.batch_size,
#         per_device_eval_batch_size=args.batch_size,
#         num_train_epochs=args.epochs,
#         weight_decay=0.01,
#         logging_steps=50,
#         load_best_model_at_end=True,
#         metric_for_best_model="f1",
#         push_to_hub=False,
#     )

#     # 6. Data Collator (Dynamic Padding for SPEED)
#     data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

#     # 7. Trainer
#     trainer = Trainer(
#         model=model,
#         args=training_args,
#         train_dataset=train_dataset,
#         eval_dataset=dev_dataset,
#         tokenizer=tokenizer,
#         data_collator=data_collator,
#         compute_metrics=compute_metrics,
#     )

#     # 8. Train
#     print("Starting training...")
#     trainer.train()
    
#     # 9. Save Final
#     print(f"Saving model to {args.out_dir}")
#     trainer.save_model(args.out_dir)
#     tokenizer.save_pretrained(args.out_dir)

# if __name__ == "__main__":
#     main()