import os
#regular expression(正規表現)を扱うモジュール
import re
from collections import Counter
import pandas as pd
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report

# 初回実行時にNLTKの辞書データを自動ダウンロード
for pkg in [
    "punkt",
    "punkt_tab",
    "stopwords",
    "wordnet",
    "averaged_perceptron_tagger",
    "averaged_perceptron_tagger_eng",
]:
    nltk.download(pkg, quiet=True)

# ==========================================
# 1. データの読み込み
# ==========================================
DATA_DIR = "Data"
TRAIN_DIR = os.path.join(DATA_DIR, "train")
MASTER_PATH = os.path.join(DATA_DIR, "train_master.csv")

#訓練用マスターデータの2行目以降を読み込む
df = pd.read_csv(MASTER_PATH)
print("マスターデータの先頭5行:")
print(df.head())

# ※実際のCSVの列名に合わせて調整してください
#df..DataFrame
#列名とファイル名を格納
FILE_COL = df.columns[0]   # 例: 'file_name'
#列名と正解ラベルを格納
LABEL_COL = df.columns[1]  # 例: 'label' (1: スパム, 0: 正常 と仮定)

def load_text(file_name):
    #file_name = "train_0001.txt"など
    path = os.path.join(TRAIN_DIR, str(file_name))
    for enc in ["utf-8", "cp1252", "latin-1"]:
        try:
            with open(path, "r", encoding=enc) as f:
                return f.read()
        except UnicodeDecodeError:
            continue
    return ""

df["text"] = df[FILE_COL].apply(load_text)
print(f"\n読み込み完了: 全{len(df)}件")
print("ラベル分布:\n", df[LABEL_COL].value_counts())

# ==========================================
# 2. メタ特徴量（記号・大文字など）の傾向分析
# ==========================================
#メール本文の文字数、全角大文字の割合、感嘆符・ドル記号・URLの出現回数を特徴量として追加
df["char_count"] = df["text"].apply(len)

#ラムダ関数は1つの式のみ定義可能
#lambda 引数　：　計算式(戻り値)
df["upper_ratio"] = df["text"].apply(
    lambda s: sum(1 for c in s if c.isupper()) / max(len(s), 1)
)
df["exclamation_count"] = df["text"].apply(lambda s: s.count("!"))
df["dollar_count"] = df["text"].apply(lambda s: s.count("$"))
df["url_count"] = df["text"].apply(
    lambda s: len(re.findall(r"https?://\S+|www\.\S+", s, flags=re.IGNORECASE))
)


print("\n--- スパム(1) vs 正常(0) メタ特徴量の平均値比較 ---")
meta_cols = ["char_count", "upper_ratio", "exclamation_count", "dollar_count", "url_count"]
print(df.groupby(LABEL_COL)[meta_cols].mean().round(4))

# ==========================================
# 3. 英語の形態素解析（トークン化・品詞フィルタ・見出し語化）
# ==========================================
stop_words = set(stopwords.words("english"))
# メール特有の頻出ノイズ語があれば追加
stop_words.update(["subject", "re", "fw", "fwd", "com", "https", "www"])
#英単語を原型に統一する。
#例spams -> spam, running -> run, better -> good
lemmatizer = WordNetLemmatizer()

def get_wordnet_pos(treebank_tag):
    """NLTKの品詞タグをWordNetの品詞に変換"""
    if treebank_tag.startswith("J"):
        return wordnet.ADJ
    elif treebank_tag.startswith("V"):
        return wordnet.VERB
    elif treebank_tag.startswith("N"):
        return wordnet.NOUN
    elif treebank_tag.startswith("R"):
        return wordnet.ADV
    return None

def preprocess_english(text):
    # URL・メールアドレス・数字を専用トークンに置換
    #r""で正規表現のエスケープを無効化
    #x?...xはあってもなくてもよい文字
    #x*...xは0回以上繰り返す文字
    #+...xは1回以上繰り返す文字
    #\S空白以外

    #https://exapmple.comなど
    text = re.sub(r"https?://\S+|www\.\S+", " URL_TOKEN ", text, flags=re.IGNORECASE)
    #pythonian@gmail.comなど
    text = re.sub(r"\S+@\S+", " EMAIL_TOKEN ", text)

    text = re.sub(r"\$\d+(?:,\d+)*(?:\.\d+)?", " MONEY_TOKEN ", text)
    text = re.sub(r"\b\d+\b", " NUM_TOKEN ", text)

    # 小文字化して英単語とトークンを抽出
    tokens = nltk.word_tokenize(text.lower())
    # アルファベットまたは特殊トークンのみ残す（2文字以下は除外）
    tokens = [t for t in tokens if (t.isalpha() and len(t) > 2) or t.endswith("_token")]

    # 品詞タグ付け（POS Tagging）
    tagged = nltk.pos_tag(tokens)

    clean_words = []
    for word, tag in tagged:
        if word in stop_words:
            continue
        if word.endswith("_token"):
            clean_words.append(word)
            continue

        wn_pos = get_wordnet_pos(tag)
        # 名詞・動詞・形容詞・副詞のみを残し、原形（見出し語）に統一
        if wn_pos is not None:
            lemma = lemmatizer.lemmatize(word, pos=wn_pos)
            clean_words.append(lemma)

    return clean_words

print("\n英語の形態素解析（トークン化・見出し語化）を実行中...")
df["tokens"] = df["text"].apply(preprocess_english)
df["processed_text"] = df["tokens"].apply(lambda x: " ".join(x))

# ==========================================
# 4. 単語の出現頻度分析
# ==========================================
spam_tokens = [w for tokens in df[df[LABEL_COL] == 1]["tokens"] for w in tokens]
ham_tokens = [w for tokens in df[df[LABEL_COL] == 0]["tokens"] for w in tokens]

spam_counts = Counter(spam_tokens)
ham_counts = Counter(ham_tokens)

print("\n--- スパムメール頻出単語 TOP 20 ---")
for word, count in spam_counts.most_common(20):
    print(f"{word:<15}: {count:5d}回 (正常メール: {ham_counts[word]}回)")

print("\n--- 正常メール頻出単語 TOP 20 ---")
for word, count in ham_counts.most_common(20):
    print(f"{word:<15}: {count:5d}回 (スパムメール: {spam_counts[word]}回)")

# ==========================================
# 5. モデル学習と「スパム判定に効く単語・フレーズ」の抽出
# ==========================================
X_train, X_val, y_train, y_val = train_test_split(
    df["processed_text"],
    df[LABEL_COL],
    test_size=0.2,
    random_state=42,
    stratify=df[LABEL_COL],
)

# 1単語(unigram)と2単語の連語(bigram)をTF-IDFでベクトル化
vectorizer = TfidfVectorizer(min_df=3, max_df=0.9, ngram_range=(1, 2))
X_train_vec = vectorizer.fit_transform(X_train)
X_val_vec = vectorizer.transform(X_val)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)

val_preds_prob = model.predict_proba(X_val_vec)[:, 1]
val_preds = model.predict(X_val_vec)

print(f"\n検証データ AUC: {roc_auc_score(y_val, val_preds_prob):.4f}")
print(classification_report(y_val, val_preds))

feature_names = vectorizer.get_feature_names_out()
coefs = model.coef_[0]
coef_df = pd.DataFrame({"term": feature_names, "weight": coefs}).sort_values("weight", ascending=False)

print("\n--- スパム判定の重みが大きい単語・フレーズ TOP 20 ---")
print(coef_df.head(20).to_string(index=False))

print("\n--- 正常メール判定の重みが大きい単語・フレーズ TOP 20 ---")
print(coef_df.tail(20).to_string(index=False))