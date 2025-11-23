import json
import random
import re
import os
from typing import List, Dict, Any
from torch.utils.data import Dataset

# --- 1. Data Generator
class NoisySTTGenerator:
    def __init__(self):
        self.faker_names = ["arjun", "ramesh", "priya", "sita", "john", "mary", "david", "susan", "mohamed", "fatima", "wei", "li", "ananya", "rahul", "vikram", "neha", "karthik", "deepa", "hope", "summer", "rose"]
        self.cities = ["chennai", "mumbai", "delhi", "bangalore", "new york", "london", "paris", "tokyo", "dubai", "singapore", "hyderabad", "kolkata", "pune", "chicago"]
        self.countries = ["india", "usa", "uk", "france", "japan", "china", "uae", "germany", "canada", "australia", "brazil", "russia"]
        self.domains = ["gmail", "yahoo", "hotmail", "outlook", "example", "company", "iitm", "university", "gov", "ac", "co"]
        self.tlds = ["com", "in", "org", "net", "edu", "co dot in", "gov dot in"]
        self.months = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]
        self.digit_map = {"0": ["zero", "oh", "0"], "1": ["one", "1"], "2": ["two", "2"], "3": ["three", "3"], "4": ["four", "4"], "5": ["five", "5"], "6": ["six", "6"], "7": ["seven", "7"], "8": ["eight", "8"], "9": ["nine", "9"]}
        
        self.templates = [
            ("my name is {PERSON_NAME}", ["PERSON_NAME"]),
            ("i am {PERSON_NAME}", ["PERSON_NAME"]),
            ("living in {CITY}", ["CITY"]),
            ("traveling to {LOCATION}", ["LOCATION"]),
            ("my email is {EMAIL}", ["EMAIL"]),
            ("contact {PHONE}", ["PHONE"]),
            ("call {PHONE}", ["PHONE"]),
            ("card number {CREDIT_CARD}", ["CREDIT_CARD"]),
            ("bill to {CREDIT_CARD}", ["CREDIT_CARD"]),
            ("born {DATE}", ["DATE"]),
            ("on {DATE}", ["DATE"]),
            # Complex / Conversational
            ("um yeah my email is {EMAIL} thanks", ["EMAIL"]),
            ("so the number is like {PHONE} or whatever", ["PHONE"]),
            ("i think {PERSON_NAME} lives in {CITY}", ["PERSON_NAME", "CITY"]),
            ("no wait call {PHONE} instead", ["PHONE"]),
            ("booking for {DATE} please", ["DATE"]),
            # Negative / Confusing Samples
            ("i love to play games", []),
            ("what is the date today", []),
            ("can you call me later", []),
            ("march forward", []),
        ]

    def _get_random_digit(self):
        d = str(random.randint(0, 9))
        return random.choice(self.digit_map[d])

    def _verbalize_phone(self):
        length = 10
        ph = []
        i = 0
        while i < length:
            if i < length - 2 and random.random() < 0.2:
                d = str(random.randint(0, 9))
                ph.append(f"triple {self.digit_map[d][0]}")
                i += 3
            elif i < length - 1 and random.random() < 0.3:
                d = str(random.randint(0, 9))
                ph.append(f"double {self.digit_map[d][0]}")
                i += 2
            else:
                ph.append(self._get_random_digit())
                i += 1
        return " ".join(ph)

    def _verbalize_email(self):
        name_part = random.choice(self.faker_names)
        separator = random.choice([" dot ", " underscore ", " dash ", ""])
        if separator: name_part += separator + str(random.randint(1, 99))
        return f"{name_part}{random.choice([' at ', ' @ '])}{random.choice(self.domains)} dot {random.choice(self.tlds)}"

    def _verbalize_cc(self):
        groups = [ " ".join([self._get_random_digit() for _ in range(4)]) for _ in range(4) ]
        return " ".join(groups)

    def _verbalize_date(self):
        m, d, y = random.choice(self.months), random.choice(["first", "10", "30"]), random.choice(["2024", "ninety nine"])
        return f"{m} {d} {y}"

    def generate_sample(self, text_id):
        template, labels = random.choice(self.templates)
        parts, entities, current_idx, full_text = [], [], 0, ""
        tokens = re.split(r'({[A-Z_]+})', template)
        
        for token in tokens:
            if token.startswith("{") and token.endswith("}"):
                label = token[1:-1]
                if label == "PERSON_NAME": value = f"{random.choice(self.faker_names)} {random.choice(self.faker_names)}"
                elif label == "CITY": value = random.choice(self.cities)
                elif label == "LOCATION": value = random.choice(self.countries)
                elif label == "EMAIL": value = self._verbalize_email()
                elif label == "PHONE": value = self._verbalize_phone()
                elif label == "CREDIT_CARD": value = self._verbalize_cc()
                elif label == "DATE": value = self._verbalize_date()
                else: value = ""
                
                value = value.lower()
                entities.append({"start": current_idx, "end": current_idx + len(value), "label": label})
                full_text += value
                current_idx += len(value)
            else:
                clean_token = token.lower()
                if random.random() < 0.1 and len(clean_token) > 3: clean_token += " um "
                full_text += clean_token
                current_idx += len(clean_token)
                
        return {"id": text_id, "text": full_text.strip(), "entities": entities}

# --- 2. The Integrated Dataset Class ---
class PIIDataset(Dataset):
    def __init__(self, path: str, tokenizer, label_list: List[str], max_length: int = 256, is_train: bool = True, generate_if_missing: bool = False, gen_size: int = 1000):
        self.items = []
        self.tokenizer = tokenizer
        self.label_list = label_list
        self.label2id = {l: i for i, l in enumerate(label_list)}
        self.max_length = max_length
        self.is_train = is_train

        # --- NEW: Generation Logic ---
        if generate_if_missing and not os.path.exists(path):
            print(f"[PIIDataset] File {path} not found. Generating {gen_size} samples...")
            generator = NoisySTTGenerator()
            # Ensure directory exists
            os.makedirs(os.path.dirname(path), exist_ok=True)
            
            with open(path, "w") as f:
                for i in range(gen_size):
                    sample = generator.generate_sample(f"utt_{i:04d}")
                    f.write(json.dumps(sample) + "\n")
            print(f"[PIIDataset] Successfully generated {path}.")
        # -----------------------------

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line: continue
                obj = json.loads(line)
                text = obj["text"]
                entities = obj.get("entities", [])

                # Create Character Tags (BIO)
                char_tags = ["O"] * len(text)
                for e in entities:
                    s, e_idx, lab = e["start"], e["end"], e["label"]
                    if s < 0 or e_idx > len(text) or s >= e_idx: continue
                    char_tags[s] = f"B-{lab}"
                    for i in range(s + 1, e_idx):
                        char_tags[i] = f"I-{lab}"

                # Tokenize
                enc = tokenizer(
                    text,
                    return_offsets_mapping=True,
                    truncation=True,
                    max_length=self.max_length,
                    add_special_tokens=True,
                )
                offsets = enc["offset_mapping"]
                input_ids = enc["input_ids"]
                attention_mask = enc["attention_mask"]

                # Align Tags to Tokens
                bio_tags = []
                for (start, end) in offsets:
                    if start == end: # Special token
                        bio_tags.append("O")
                    else:
                        if start < len(char_tags):
                            bio_tags.append(char_tags[start])
                        else:
                            bio_tags.append("O")

                # Pad tags to match input_ids length if necessary
                if len(bio_tags) != len(input_ids):
                    bio_tags = ["O"] * len(input_ids)

                label_ids = [self.label2id.get(t, self.label2id["O"]) for t in bio_tags]

                self.items.append({
                    "id": obj["id"],
                    "text": text,
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "labels": label_ids,
                    "offset_mapping": offsets,
                })

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.items[idx]

def collate_batch(batch, pad_token_id: int = 0, label_pad_id: int = -100):
    input_ids_list = [x["input_ids"] for x in batch]
    attention_list = [x["attention_mask"] for x in batch]
    labels_list = [x["labels"] for x in batch]

    max_len = max(len(ids) for ids in input_ids_list)

    def pad(seq, pad_value, max_len):
        return seq + [pad_value] * (max_len - len(seq))

    input_ids = [pad(ids, pad_token_id, max_len) for ids in input_ids_list]
    attention_mask = [pad(am, 0, max_len) for am in attention_list]
    labels = [pad(lab, label_pad_id, max_len) for lab in labels_list]

    # Convert to Tensors (User would usually do this here or in loop)
    # Keeping raw lists here as per original snippet style
    out = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "ids": [x["id"] for x in batch],
        "texts": [x["text"] for x in batch],
        "offset_mapping": [x["offset_mapping"] for x in batch],
    }
    return out