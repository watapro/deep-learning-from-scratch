"""Select a spam classifier by grouped cross-validation and predict test labels."""

import argparse
from collections import Counter, defaultdict
import csv
from itertools import groupby
from math import exp, log, log1p, sqrt
from pathlib import Path
from random import Random
from statistics import mean, pstdev
import re
import unicodedata


URL = re.compile(r"https?://\S+|(?<!\w)www\.\S+", re.IGNORECASE)
EMAIL = re.compile(
    r"(?<![\w.+%-])[\w.+%-]+\s*@\s*"
    r"(?:[a-z0-9-]+\s*\.\s*)*[a-z0-9-]*\.\s*[a-z]{2,}(?![\w.-])",
    re.IGNORECASE,
)
MONEY = re.compile(r"\$\s*\d+(?:,\d{3})*(?:\.\d+)?")
EXECUTABLE = re.compile(
    r"\b[\w-]+\s*\.\s*(?:exe|scr|bat|cmd|msi)\b", re.IGNORECASE
)
NUMBER = re.compile(r"\b\d+(?:[.,]\d+)*\b")
WORD = re.compile(r"[a-z]+_token\b|[a-z]+(?:'[a-z]+)?")
FORWARD = re.compile(r"\b(?:fw|fwd)\s*:|\boriginal\s+message\b", re.IGNORECASE)


def read_text(path):
    """Read the dataset's plain-text files with common Western encodings."""
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue


def normalize(text):
    return unicodedata.normalize("NFKC", text)


def tokenize(text):
    """Keep word order, negation and markers for useful patterns."""
    text = normalize(text).lower().replace("’", "'")
    text = URL.sub(" url_token ", text)
    text = EMAIL.sub(" email_token ", text)
    text = EXECUTABLE.sub(" executable_token ", text)
    text = MONEY.sub(" money_token ", text)
    text = NUMBER.sub(" num_token ", text)
    return WORD.findall(text)


def metadata(texts):
    """Return the same numeric features at training and prediction time."""
    rows = []
    for text in texts:
        text = normalize(text)
        letters = sum(char.isalpha() for char in text)
        rows.append({
            "char_count": len(text),
            "upper_ratio": sum(char.isupper() for char in text) / max(letters, 1),
            "exclamation_count": text.count("!"),
            "dollar_count": text.count("$"),
            "url_count": len(URL.findall(text)),
            "email_count": len(EMAIL.findall(text)),
            "executable_pattern_count": len(EXECUTABLE.findall(text)),
            "forward_count": len(FORWARD.findall(text)),
        })
    return rows


NAME_FIELDS = ("file_name", "filename", "file", "id")
TEXT_FIELDS = ("text", "body", "message", "content")
LABEL_FIELDS = ("label", "target", "is_spam", "class")
CANDIDATES = ("ComplementNB / words", "Logistic / words", "Logistic / words + metadata")


def first_existing(directory, *names):
    return next((directory / name for name in names if (directory / name).is_file()), None)


def csv_records(path, file_column=None, label_column=None):
    """Read a headered CSV or a headerless filename[,label] manifest."""
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = [row for row in csv.reader(source) if row]
    if not rows:
        raise ValueError(f"Empty CSV: {path}")
    header = [field.strip().casefold() for field in rows[0]]
    wanted_name = (file_column.casefold(),) if file_column else NAME_FIELDS
    name_key = next((name for name in wanted_name if name in header), None)
    records = {}
    if name_key is None:
        if file_column or label_column or not rows[0][0].casefold().endswith(".txt"):
            raise ValueError(f"{path}: expected a filename column or a headerless .txt manifest.")
        name_index, text_index = 0, None
        label_index = 1 if len(rows[0]) > 1 else None
    else:
        name_index = header.index(name_key)
        text_index = next((header.index(name) for name in TEXT_FIELDS if name in header), None)
        wanted_label = (label_column.casefold(),) if label_column else LABEL_FIELDS
        label_index = next((header.index(name) for name in wanted_label if name in header), None)
        if label_column and label_index is None:
            raise ValueError(f"{path}: label column {label_column!r} was not found.")
        rows = rows[1:]
    for row in rows:
        if len(row) <= max(index for index in (name_index, text_index, label_index) if index is not None):
            raise ValueError(f"{path}: incomplete CSV row {len(records) + 1}.")
        name = row[name_index].strip()
        if not name or name in records or Path(name).name != name or any(c in name for c in "/\\:"):
            raise ValueError(f"{path}: missing, invalid or duplicate filename {name!r}.")
        text = row[text_index] if text_index is not None else None
        label = row[label_index].strip() if label_index is not None else ""
        records[name] = (text, label)
    if not records:
        raise ValueError(f"No data rows in {path}.")
    return records


def text_paths(directory):
    paths = {}
    for path in sorted(directory.rglob("*.txt")):
        if path.name in paths:
            raise ValueError(f"Duplicate email filename under {directory}: {path.name}")
        paths[path.name] = path
    return paths


def load_messages(path, directory, file_column=None, label_column=None):
    records = csv_records(path, file_column, label_column) if path else {}
    if records and all(text is not None for text, _ in records.values()):
        return records
    paths = text_paths(directory)
    if not records:
        records = dict.fromkeys(paths, (None, ""))
    if not records:
        raise ValueError(f"No messages at {directory}.")
    missing = set(records) - paths.keys()
    if missing:
        raise ValueError(f"{directory}: email file not found: {min(missing)}")
    return {name: (read_text(paths[name]), label) for name, (_, label) in records.items()}


def labels_for(records, source, required_names):
    missing = set(required_names) - records.keys()
    extra = records.keys() - set(required_names)
    if missing or extra:
        raise ValueError(f"{source}: filename mismatch ({len(missing)} missing, {len(extra)} extra).")
    labels = []
    for name in required_names:
        label = records[name][1]
        if label not in {"0", "1"}:
            raise ValueError(f"{source}: expected label 0 or 1 for {name!r}.")
        labels.append(int(label))
    return labels


def body_key(text):
    return " ".join(normalize(text).casefold().split())


def grouped_folds(texts, labels):
    groups = defaultdict(list)
    for index, text in enumerate(texts):
        groups[body_key(text)].append(index)

    # Split groups, balancing the number of normal and spam messages per fold.
    count = min(5, *(sum(any(labels[i] == label for i in group)
                         for group in groups.values()) for label in (0, 1)))
    if count < 2:
        raise ValueError("Need at least two distinct message groups per class.")
    ordered = list(groups.values())
    Random(42).shuffle(ordered)
    ordered.sort(key=len, reverse=True)
    fold_indices = [[] for _ in range(count)]
    fold_labels = [Counter() for _ in range(count)]
    totals = Counter(labels)
    for group in ordered:
        label_counts = Counter(labels[i] for i in group)
        fold = min(range(count), key=lambda k: (
            sum((2 * fold_labels[k][label] + n) * n / totals[label] ** 2
                for label, n in label_counts.items()),
            len(fold_indices[k]),
        ))
        fold_indices[fold].extend(group)
        fold_labels[fold].update(label_counts)
    splits = []
    for held_out in fold_indices:
        valid = sorted(held_out)
        train = sorted(set(range(len(labels))) - set(valid))
        if len({labels[i] for i in valid}) < 2 or len({labels[i] for i in train}) < 2:
            raise ValueError("The grouped split needs both labels in every partition.")
        splits.append((train, valid))
    return splits


def word_counts(text):
    words = tokenize(text)
    counts = Counter(words)
    counts.update(f"{a} {b}" for a, b in zip(words, words[1:]))
    return counts


def metadata_vectors(texts):
    return [tuple(log1p(value) for value in row.values()) for row in metadata(texts)]


def fit_features(documents):
    document_frequency = Counter()
    for document in documents:
        document_frequency.update(document.keys())
    # Singletons are kept only if otherwise the vocabulary would be empty.
    terms = [term for term, count in document_frequency.most_common(25000) if count >= 2]
    if not terms:
        terms = list(document_frequency)[:25000]
    if not terms:
        raise ValueError("The training fold contains no word tokens.")
    return {term: (index, 1 + log((len(documents) + 1) / (document_frequency[term] + 1)))
            for index, term in enumerate(terms)}


def tfidf(document, vocabulary):
    values = [(vocabulary[term][0], (1 + log(count)) * vocabulary[term][1])
              for term, count in document.items() if term in vocabulary]
    length = sqrt(sum(value * value for _, value in values)) or 1
    return [(index, value / length) for index, value in values]


def scale_metadata(rows, raw_vectors, vocab_size, maxima):
    return [row + [(vocab_size + j, value / max_value)
                   for j, (value, max_value) in enumerate(zip(raw, maxima)) if value]
            for row, raw in zip(rows, raw_vectors)]


def fit_complement_nb(rows, labels, size):
    # Add-one smoothing. Each class learns from the complementary class.
    by_class = [[1.0] * size for _ in range(2)]
    for row, label in zip(rows, labels):
        counts = by_class[label]
        for index, value in row:
            counts[index] += value
    ham_total, spam_total = map(sum, by_class)
    weights = [log((spam / spam_total) / (ham / ham_total))
               for ham, spam in zip(*by_class)]
    return weights, 0.0


def margin(row, weights):
    return sum(weights[index] * value for index, value in row)


def sigmoid(score):
    if score >= 0:
        return 1 / (1 + exp(-score))
    exp_score = exp(score)
    return exp_score / (1 + exp_score)


def fit_logistic(rows, labels, size):
    """Minimize regularized logistic loss with deterministic SGD."""
    weights = [0.0] * size
    bias, scale = 0.0, 1.0
    regularization = 0.001
    sequence = list(range(len(labels)))
    random = Random(42)
    for epoch in range(12):
        random.shuffle(sequence)
        rate = 0.18 / sqrt(epoch + 1)
        for i in sequence:
            row = rows[i]
            error = sigmoid(bias + scale * margin(row, weights)) - labels[i]
            # A common multiplier applies L2 decay to all weights, including absent terms.
            scale *= 1 - rate * regularization
            step = rate * error
            for index, value in row:
                weights[index] -= step * value / scale
            bias -= step
    return [scale * weight for weight in weights], bias


def fit_candidate(candidate, rows, labels, size, meta_rows, maxima):
    if candidate == CANDIDATES[0]:
        return fit_complement_nb(rows, labels, size)
    if candidate == CANDIDATES[2]:
        rows = scale_metadata(rows, meta_rows, size, maxima)
        size += len(maxima)
    return fit_logistic(rows, labels, size)


def scores_for(candidate, model, rows, size, meta_rows, maxima):
    if candidate == CANDIDATES[2]:
        rows = scale_metadata(rows, meta_rows, size, maxima)
    weights, bias = model
    return [bias + margin(row, weights) for row in rows]


def metrics(labels, scores):
    positives = sum(labels)
    if positives in (0, len(labels)):
        raise ValueError("AP requires both test classes for this evaluation.")
    ranked = sorted(zip(scores, labels), reverse=True)
    ap, seen, hits = 0.0, 0, 0
    for _, block in groupby(ranked, key=lambda item: item[0]):
        block_labels = [label for _, label in block]
        gained = sum(block_labels)
        seen += len(block_labels)
        hits += gained
        ap += gained / positives * hits / seen
    tn = fp = fn = tp = 0
    for label, score in zip(labels, scores):
        if label:
            tp += score >= 0
            fn += score < 0
        else:
            fp += score >= 0
            tn += score < 0
    precision = tp / max(tp + fp, 1)
    recall = tp / positives
    f1 = 2 * tp / (2 * tp + fp + fn)
    return ap, f1, precision, recall, (tn, fp, fn, tp)


def maxima_for(rows):
    return [max(column) or 1 for column in zip(*rows)]


def compare_models(splits, labels, documents, meta_rows):
    results = {name: [] for name in CANDIDATES}
    for train, valid in splits:
        vocabulary = fit_features([documents[i] for i in train])
        size = len(vocabulary)
        train_rows = [tfidf(documents[i], vocabulary) for i in train]
        valid_rows = [tfidf(documents[i], vocabulary) for i in valid]
        y_train, y_valid = [labels[i] for i in train], [labels[i] for i in valid]
        train_meta, valid_meta = [meta_rows[i] for i in train], [meta_rows[i] for i in valid]
        maxima = maxima_for(train_meta)
        for name in CANDIDATES:
            model = fit_candidate(name, train_rows, y_train, size, train_meta, maxima)
            train_ap = metrics(y_train, scores_for(name, model, train_rows, size, train_meta, maxima))[0]
            valid_scores = scores_for(name, model, valid_rows, size, valid_meta, maxima)
            ap, f1, precision, recall, _ = metrics(y_valid, valid_scores)
            results[name].append((train_ap, ap, f1, precision, recall))

    print(f"{len(splits)} grouped folds | train messages: {len(labels)} | spam: {mean(labels):.4f}")
    print(f"{'Model':<27} {'Train AP':>8} {'CV AP':>8} {'AP SD':>7} {'CV F1':>8} {'Prec.':>8} {'Recall':>8}")
    ranking = {}
    for name, values in results.items():
        train_ap, valid_ap, f1, precision, recall = map(mean, zip(*values))
        ap_sd = pstdev(value[1] for value in values)
        print(f"{name:<27} {train_ap:8.4f} {valid_ap:8.4f} {ap_sd:7.4f} {f1:8.4f} {precision:8.4f} {recall:8.4f}")
        ranking[name] = (valid_ap, f1)
    selected = max(ranking, key=ranking.get)
    print(f"Selected: {selected}")
    return selected


def evaluate_test(records, label_source, scores, seen_bodies):
    labels = labels_for(csv_records(label_source), label_source, list(records))
    unseen = [i for i, (text, _) in enumerate(records.values()) if body_key(text) not in seen_bodies]
    print(f"Test messages excluded from independent evaluation (seen in training): {len(labels) - len(unseen)}")
    filtered_labels = [labels[i] for i in unseen]
    if len(set(filtered_labels)) < 2:
        print("Holdout metrics unavailable: both classes are needed among unseen test messages.")
        return
    filtered_scores = [scores[i] for i in unseen]
    ap, f1, precision, recall, (tn, fp, fn, tp) = metrics(filtered_labels, filtered_scores)
    print(f"Holdout n={len(unseen)} | AP={ap:.4f} | F1={f1:.4f} | precision={precision:.4f} | recall={recall:.4f}")
    print(f"Confusion matrix [[TN, FP], [FN, TP]] = [[{tn}, {fp}], [{fn}, {tp}]]")


def write_submission(output, filenames, scores):
    with output.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.writer(destination, lineterminator="\n")
        writer.writerows((name, int(score >= 0)) for name, score in zip(filenames, scores, strict=True))
    print(f"Wrote {len(filenames)} rows to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("Data"))
    parser.add_argument("--train-csv", type=Path, help="Defaults to Data/train.csv or Data/train_master.csv")
    parser.add_argument("--test-csv", type=Path, help="Defaults to Data/test.csv or Data/sample_submit.csv")
    parser.add_argument("--test-labels", type=Path, help="Ground truth: Data/test_master.csv or Data/master.csv if present")
    parser.add_argument("--file-column", help="Custom filename column for training CSV")
    parser.add_argument("--label-column", help="Custom label column for training CSV")
    parser.add_argument("--output", type=Path, default=Path("submission.csv"))
    parser.add_argument("--evaluate-only", action="store_true", help="Run training-set CV only")
    args = parser.parse_args()
    try:
        data = args.data_dir
        train_csv = args.train_csv or first_existing(data, "train.csv", "train_master.csv")
        if train_csv is None:
            raise ValueError(f"No training CSV found in {data}.")
        training = load_messages(train_csv, data / "train", args.file_column, args.label_column)
        labels = labels_for(training, train_csv, list(training))
        texts = [text for text, _ in training.values()]
        splits = grouped_folds(texts, labels)
        documents, meta_rows = [word_counts(text) for text in texts], metadata_vectors(texts)
        chosen = compare_models(splits, labels, documents, meta_rows)
        if args.evaluate_only:
            return

        test_csv = args.test_csv or first_existing(data, "test.csv", "sample_submit.csv")
        test_labels = args.test_labels or first_existing(data, "test_master.csv", "master.csv")
        if test_labels and test_labels.name.casefold() == "sample_submit.csv":
            raise ValueError("sample_submit.csv is a submission template, not verified ground truth.")
        output = args.output.resolve()
        sources = {path.resolve() for path in (train_csv, test_csv, test_labels) if path}
        if output in sources or data.resolve() in output.parents:
            raise ValueError("Choose an output path outside the input data directory.")
        test = load_messages(test_csv, data / "test")
        vocabulary = fit_features(documents)
        size = len(vocabulary)
        maxima = maxima_for(meta_rows)
        model = fit_candidate(chosen, [tfidf(doc, vocabulary) for doc in documents],
                              labels, size, meta_rows, maxima)
        test_texts = [text for text, _ in test.values()]
        test_scores = scores_for(chosen, model,
                                 [tfidf(word_counts(text), vocabulary) for text in test_texts],
                                 size, metadata_vectors(test_texts), maxima)
        if test_labels:
            evaluate_test(test, test_labels, test_scores, {body_key(text) for text in texts})
        else:
            print("No verified test labels supplied. Reporting cross-validation only.")
        write_submission(args.output, list(test), test_scores)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
