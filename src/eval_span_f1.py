import json
import argparse
from collections import defaultdict
from labels import label_is_pii


def load_gold(path):
    gold = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            uid = obj["id"]
            spans = []
            for e in obj.get("entities", []):
                spans.append((e["start"], e["end"], e["label"]))
            gold[uid] = spans
    return gold


def load_pred(path):
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    pred = {}
    for uid, ents in obj.items():
        spans = []
        for e in ents:
            spans.append((e["start"], e["end"], e["label"]))
        pred[uid] = spans
    return pred


def compute_prf(tp, fp, fn):
    prec = tp / (tp + fp) if tp + fp > 0 else 0.0
    rec = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    return prec, rec, f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred", required=True)
    args = ap.parse_args()

    gold = load_gold(args.gold)
    pred = load_pred(args.pred)

    labels = set()
    for spans in gold.values():
        for _, _, lab in spans:
            labels.add(lab)

    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)

    for uid in gold.keys():
        g_spans = set(gold.get(uid, []))
        p_spans = set(pred.get(uid, []))

        for span in p_spans:
            if span in g_spans:
                tp[span[2]] += 1
            else:
                fp[span[2]] += 1
        for span in g_spans:
            if span not in p_spans:
                fn[span[2]] += 1

    print("Per-entity metrics:")
    macro_f1_sum = 0.0
    macro_count = 0

    for lab in sorted(labels):
        p, r, f1 = compute_prf(tp[lab], fp[lab], fn[lab])
        print(f"{lab:15s} P={p:.3f} R={r:.3f} F1={f1:.3f}")
        macro_f1_sum += f1
        macro_count += 1

    macro_f1 = macro_f1_sum / max(1, macro_count)
    print(f"\nMacro-F1: {macro_f1:.3f}")

    pii_tp = pii_fp = pii_fn = 0
    non_tp = non_fp = non_fn = 0

    for uid in gold.keys():
        g_spans = gold.get(uid, [])
        p_spans = pred.get(uid, [])

        g_pii = set((s, e, "PII") for s, e, lab in g_spans if label_is_pii(lab))
        g_non = set((s, e, "NON") for s, e, lab in g_spans if not label_is_pii(lab))
        p_pii = set((s, e, "PII") for s, e, lab in p_spans if label_is_pii(lab))
        p_non = set((s, e, "NON") for s, e, lab in p_spans if not label_is_pii(lab))

        for span in p_pii:
            if span in g_pii:
                pii_tp += 1
            else:
                pii_fp += 1
        for span in g_pii:
            if span not in p_pii:
                pii_fn += 1

        for span in p_non:
            if span in g_non:
                non_tp += 1
            else:
                non_fp += 1
        for span in g_non:
            if span not in p_non:
                non_fn += 1

    p, r, f1 = compute_prf(pii_tp, pii_fp, pii_fn)
    print(f"\nPII-only metrics: P={p:.3f} R={r:.3f} F1={f1:.3f}")
    p2, r2, f12 = compute_prf(non_tp, non_fp, non_fn)
    print(f"Non-PII metrics: P={p2:.3f} R={r2:.3f} F1={f12:.3f}")


if __name__ == "__main__":
    main()



# import argparse
# import json
# from collections import defaultdict

# def load_entities(file_path):
#     """
#     Loads entities from a JSON file.
#     Returns a dict: {id: {(start, end, label), ...}}
#     """
#     data = {}
#     with open(file_path, "r") as f:
#         # Check if it's a JSONL file (lines) or a JSON list
#         content = f.read().strip()
#         if content.startswith("["):
#             # It's a JSON list (like our predict output)
#             raw_data = json.loads(content)
#             for entry in raw_data:
#                 spans = set()
#                 for e in entry["entities"]:
#                     spans.add((e["start"], e["end"], e["label"]))
#                 data[entry["id"]] = spans
#         else:
#             # It's JSONL (like our data source)
#             for line in content.split("\n"):
#                 if not line: continue
#                 entry = json.loads(line)
#                 spans = set()
#                 for e in entry["entities"]:
#                     spans.add((e["start"], e["end"], e["label"]))
#                 data[entry["id"]] = spans
#     return data

# def calculate_metrics(gold_data, pred_data):
#     # PII categories as defined in the assignment
#     PII_LABELS = {"CREDIT_CARD", "PHONE", "EMAIL", "PERSON_NAME", "DATE"}
    
#     metrics = {
#         "overall": {"tp": 0, "fp": 0, "fn": 0},
#         "pii": {"tp": 0, "fp": 0, "fn": 0},
#         "by_type": defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
#     }

#     all_ids = set(gold_data.keys()) | set(pred_data.keys())

#     for utt_id in all_ids:
#         gold = gold_data.get(utt_id, set())
#         pred = pred_data.get(utt_id, set())

#         # Exact match required: (start, end, label)
#         tp = len(gold & pred)
#         fp = len(pred - gold)
#         fn = len(gold - pred)

#         # Update Overall
#         metrics["overall"]["tp"] += tp
#         metrics["overall"]["fp"] += fp
#         metrics["overall"]["fn"] += fn

#         # Update PII Specific
#         # We need to check individual spans to see if they are PII
#         for span in (gold & pred): # TPs
#             if span[2] in PII_LABELS: metrics["pii"]["tp"] += 1
#             metrics["by_type"][span[2]]["tp"] += 1
            
#         for span in (pred - gold): # FPs
#             if span[2] in PII_LABELS: metrics["pii"]["fp"] += 1
#             metrics["by_type"][span[2]]["fp"] += 1
            
#         for span in (gold - pred): # FNs
#             if span[2] in PII_LABELS: metrics["pii"]["fn"] += 1
#             metrics["by_type"][span[2]]["fn"] += 1

#     return metrics

# def print_report(metrics):
#     def get_f1(stats):
#         p = stats["tp"] / (stats["tp"] + stats["fp"]) if (stats["tp"] + stats["fp"]) > 0 else 0
#         r = stats["tp"] / (stats["tp"] + stats["fn"]) if (stats["tp"] + stats["fn"]) > 0 else 0
#         f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
#         return p, r, f1

#     print(f"{'Metric':<20} | {'Prec':<10} | {'Recall':<10} | {'F1':<10}")
#     print("-" * 60)
    
#     # Overall
#     p, r, f1 = get_f1(metrics["overall"])
#     print(f"{'Overall Span F1':<20} | {p:.4f}     | {r:.4f}     | {f1:.4f}")
    
#     # PII Only
#     p, r, f1 = get_f1(metrics["pii"])
#     print(f"{'PII Precision':<20} | {p:.4f}     | {r:.4f}     | {f1:.4f}")
#     print("-" * 60)
    
#     print("\n--- Per Entity Breakdown ---")
#     for label, stats in sorted(metrics["by_type"].items()):
#         p, r, f1 = get_f1(stats)
#         print(f"{label:<20} | {p:.4f}     | {r:.4f}     | {f1:.4f}")

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--gold", required=True)
#     parser.add_argument("--pred", required=True)
#     args = parser.parse_args()

#     gold = load_entities(args.gold)
#     pred = load_entities(args.pred)
    
#     metrics = calculate_metrics(gold, pred)
#     print_report(metrics)