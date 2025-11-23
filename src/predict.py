import argparse
import json
import torch
import os
from transformers import AutoTokenizer, AutoModelForTokenClassification
from labels import label_is_pii 

def bio_to_spans(text, offsets, label_ids, id2label):
    """
    Converts token-level BIO tags into character-level spans.
    """
    spans = []
    current_label = None
    current_start = None
    current_end = None

    for (start, end), lid in zip(offsets, label_ids):
        # Skip special tokens (CLS, SEP, PAD) which have (0,0) offset or ignored ID
        if start == end:
            continue
            
        label = id2label.get(lid, "O")
        
        if label == "O":
            if current_label is not None:
                spans.append((current_start, current_end, current_label))
                current_label = None
            continue

        prefix, ent_type = label.split("-", 1)
        
        if prefix == "B":
            if current_label is not None:
                spans.append((current_start, current_end, current_label))
            current_label = ent_type
            current_start = start
            current_end = end
            
        elif prefix == "I":
            if current_label == ent_type:
                # Continuation of the same entity
                current_end = end
            else:
                # Edge case: I- tag without preceding B- tag.
                # We treat it as a new B- tag (Robustness fix)
                if current_label is not None:
                    spans.append((current_start, current_end, current_label))
                current_label = ent_type
                current_start = start
                current_end = end

    # Flush the last entity
    if current_label is not None:
        spans.append((current_start, current_end, current_label))

    return spans

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", default="out")
    parser.add_argument("--input", default="data/dev.jsonl")
    parser.add_argument("--output", default="out/dev_pred.json")
    parser.add_argument("--max_length", type=int, default=256)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model from {args.model_dir} on {device}...")

    # Load Tokenizer & Model
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForTokenClassification.from_pretrained(args.model_dir)
    model.to(device)
    model.eval()

    # CRITICAL: Load label mapping from the MODEL CONFIG, not a static file.
    # This ensures indices match exactly what the model learned.
    id2label = {int(k): v for k, v in model.config.id2label.items()}

    results = {}

    print(f"Reading input from {args.input}...")
    with open(args.input, "r", encoding="utf-8") as f:
        # Check if file is JSONL or a List
        lines = f.readlines()

    print(f"Running inference on {len(lines)} examples...")

    for line in lines:
        if not line.strip(): continue
        obj = json.loads(line)
        text = obj["text"]
        uid = obj["id"]

        # Tokenize
        enc = tokenizer(
            text,
            return_offsets_mapping=True,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        )
        
        # Move to device
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        offsets = enc["offset_mapping"][0].cpu().tolist()

        # Inference
        with torch.no_grad():
            out = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = out.logits[0]
            pred_ids = logits.argmax(dim=-1).cpu().tolist()

        # Decode Spans
        spans = bio_to_spans(text, offsets, pred_ids, id2label)
        
        # Format Entities
        ents = []
        for s, e, lab in spans:
            ents.append({
                "start": int(s),
                "end": int(e),
                "label": lab,
                "pii": bool(label_is_pii(lab)), # Use src/labels.py logic
            })
            
        # Save result keyed by ID (Dictionary format)
        results[uid] = ents

    # Save Output
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"Predictions saved to {args.output}")

if __name__ == "__main__":
    main()


# import argparse
# import json
# import os
# import torch
# import numpy as np
# from transformers import AutoTokenizer, AutoModelForTokenClassification

# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--model_dir", type=str, required=True)
#     parser.add_argument("--input", type=str, required=True)
#     parser.add_argument("--output", type=str, required=True)
#     args = parser.parse_args()

#     # 1. Load Model & Tokenizer
#     print(f"Loading model from {args.model_dir}...")
#     tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
#     model = AutoModelForTokenClassification.from_pretrained(args.model_dir)
    
#     # Check for GPU
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     model.to(device)
#     model.eval()

#     # Load ID2LABEL mapping from config
#     id2label = model.config.id2label

#     results = []

#     # 2. Process Data
#     print(f"Reading input from {args.input}...")
#     with open(args.input, "r") as f:
#         lines = f.readlines()

#     print(f"Running inference on {len(lines)} examples...")
    
#     for line in lines:
#         data = json.loads(line)
#         text = data["text"]
#         utt_id = data["id"]

#         # Tokenize with offsets
#         inputs = tokenizer(
#             text, 
#             return_tensors="pt", 
#             return_offsets_mapping=True, 
#             truncation=True
#         )
        
#         offset_mapping = inputs.pop("offset_mapping")[0].cpu().numpy()
#         inputs = {k: v.to(device) for k, v in inputs.items()}

#         # Inference
#         with torch.no_grad():
#             outputs = model(**inputs)
#             logits = outputs.logits

#         # Get predictions
#         predictions = torch.argmax(logits, dim=2)[0].cpu().numpy()

#         # 3. Decode Spans (BIO -> Character Offsets)
#         entities = []
#         current_entity = None
        
#         for idx, pred_id in enumerate(predictions):
#             label_str = id2label[pred_id]
#             start_char, end_char = offset_mapping[idx]

#             # Skip special tokens ([CLS], [SEP], padding)
#             if start_char == 0 and end_char == 0:
#                 continue

#             # Logic to reconstruct spans
#             if label_str.startswith("B-"):
#                 # Save previous entity if exists
#                 if current_entity:
#                     entities.append(current_entity)
                
#                 # Start new entity
#                 tag = label_str[2:]
#                 current_entity = {
#                     "label": tag,
#                     "start": start_char,
#                     "end": end_char
#                 }
            
#             elif label_str.startswith("I-"):
#                 # If we are inside an entity and the tag matches
#                 tag = label_str[2:]
#                 if current_entity and current_entity["label"] == tag:
#                     # Extend the entity end index
#                     current_entity["end"] = end_char
#                 else:
#                     # Edge case: I- tag without B- tag (model error). 
#                     # We treat it as a new B- tag for robustness.
#                     if current_entity:
#                         entities.append(current_entity)
#                     current_entity = {
#                         "label": tag,
#                         "start": start_char,
#                         "end": end_char
#                     }
            
#             else: # label is "O"
#                 if current_entity:
#                     entities.append(current_entity)
#                     current_entity = None

#         # Append the last entity if exists
#         if current_entity:
#             entities.append(current_entity)

#         # 4. Filter PII (Assignment Requirement)
#         # PII = true for: CREDIT_CARD, PHONE, EMAIL, PERSON_NAME, DATE
#         # PII = false for: CITY, LOCATION
#         final_entities = []
#         pii_labels = {"CREDIT_CARD", "PHONE", "EMAIL", "PERSON_NAME", "DATE"}
        
#         for ent in entities:
#             # Clean up the output format
#             is_pii = ent["label"] in pii_labels
#             final_entities.append({
#                 "start": int(ent["start"]),
#                 "end": int(ent["end"]),
#                 "label": ent["label"],
#                 "pii": is_pii
#             })

#         results.append({
#             "id": utt_id,
#             "entities": final_entities
#         })

#     # 5. Save Output
#     # Create output directory if it doesn't exist
#     output_dir = os.path.dirname(args.output)
#     if output_dir and not os.path.exists(output_dir):
#         os.makedirs(output_dir)
#         print(f"Created output directory: {output_dir}")
    
#     with open(args.output, "w") as f:
#         json.dump(results, f, indent=2)
    
#     print(f"Predictions saved to {args.output}")

# if __name__ == "__main__":
#     main()