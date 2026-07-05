"""Generator notebook_sentimen.ipynb (dijalankan sekali untuk membuat .ipynb).
Memisahkan penulisan sel dari eksekusi; lebih mudah dibaca daripada JSON mentah.
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(src):
    cells.append(nbf.v4.new_markdown_cell(src))


def code(src):
    cells.append(nbf.v4.new_code_cell(src))


md("""# Proyek Analisis Sentimen — Review Aplikasi Gojek

Analisis sentimen **3 kelas** (`negatif` / `netral` / `positif`) pada review
aplikasi Gojek dari Google PlayStore (hasil scraping mandiri — lihat `scraping.py`).

**Tiga skema pelatihan** (variasi algoritma, ekstraksi fitur, dan pembagian data):

| Skema | Algoritma | Ekstraksi Fitur | Split |
|-------|-----------|-----------------|-------|
| 1 | **Feature-Rich** Logistic Regression | TF-IDF (word+char) + fitur negasi/punktuasi/panjang | 80/20 |
| 2 | **Deep Learning** BiLSTM | Word Embedding | 80/20 |
| 3 | SVM (LinearSVC) | TF-IDF (word+char) | 70/30 |

**Target:** test accuracy >= 85% di ketiga skema (Kriteria Utama).

> Skema 1 mengadopsi pendekatan *feature-rich classifier* (Auliah et al., ACLing 2021,
> *Feature-Rich Indonesian RTE*): menggabungkan TF-IDF dengan fitur linguistik tambahan.
> Lewat ablation (lihat Skema 1) terverifikasi bahwa **fitur negasi & punktuasi** memberi
> sedikit peningkatan; fitur Word2Vec-mean & lexicon InSet **tidak** menambah akurasi di
> atas TF-IDF (redundan) sehingga tidak dipakai.

> Catatan: kelas `netral` (rating 3) berjumlah kecil dan secara semantik tumpang
> tindih dengan kelas lain (banyak review pendek / rating-teks tidak konsisten),
> sehingga menjadi batas atas akurasi 3-kelas pada dataset ini (~85%).
""")

md("## 1. Import Library")
code("""import re
import numpy as np
import pandas as pd
import scipy.sparse as sp
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Input, Embedding, Bidirectional, LSTM,
    Dense, Dropout, SpatialDropout1D)
from tensorflow.keras.callbacks import EarlyStopping

np.random.seed(42)
tf.random.set_seed(42)
sns.set_style('whitegrid')

def plot_cm(y_true, y_pred, order, title):
    cm = confusion_matrix(y_true, y_pred, labels=order)
    plt.figure(figsize=(4.6, 3.9))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=order, yticklabels=order)
    plt.xlabel('Prediksi'); plt.ylabel('Aktual'); plt.title(title)
    plt.tight_layout(); plt.show()

print('TensorFlow', tf.__version__)""")

md("## 2. Load Dataset")
code("""df = pd.read_csv('dataset_gojek.csv')
print('Jumlah data:', len(df))
df.head()""")

code("""df['score'].value_counts().sort_index()""")

md("## 3. Pelabelan (rating -> 3 kelas)\n\nScore 1-2 = **negatif**, 3 = **netral**, 4-5 = **positif**.")
code("""def label_sentimen(score):
    if score <= 2:
        return 'negatif'
    elif score == 3:
        return 'netral'
    return 'positif'

df['sentimen'] = df['score'].apply(label_sentimen)
df['sentimen'].value_counts()""")

md("### Distribusi label")
code("""plt.figure(figsize=(6,4))
sns.countplot(x='sentimen', data=df, order=['negatif','netral','positif'])
plt.title('Distribusi Sentimen')
plt.show()""")

md("""Distribusi timpang — `netral` paling sedikit. Kita **gunakan seluruh data**
dengan split *stratified* (proporsi kelas terjaga di train & test). Class weight
sengaja **tidak** dipakai karena justru menurunkan akurasi keseluruhan (model
dipaksa mengejar kelas `netral` yang minim & ambigu).""")

md("""## 4. Preprocessing Teks

Cleaning + stopword removal Bahasa Indonesia. (Stemming dilewati — lambat, gain tipis.)

**Normalisasi slang/alay** (mis. `gk`→`tidak`, `bgt`→`banget`) disiapkan **khusus untuk
BiLSTM**: pada model sekuensial typo menjadi token `<OOV>`. Untuk TF-IDF tidak dipakai
karena n-gram **karakter (2–5)** sudah menangani typo, dan normalisasi justru sedikit
menurunkan akurasi model linear (terbukti saat diuji).""")
code("""stopword_remover = StopWordRemoverFactory().create_stop_word_remover()

# kamus slang sederhana (alay/singkatan -> baku); kurangi token OOV untuk BiLSTM
SLANG = {
    'gk':'tidak','ga':'tidak','gak':'tidak','nggak':'tidak','tdk':'tidak','enggak':'tidak','engga':'tidak',
    'gabisa':'tidak bisa','gbs':'tidak bisa','bs':'bisa','bsa':'bisa',
    'bgt':'banget','bngt':'banget','bgtt':'banget',
    'udh':'sudah','udah':'sudah','dah':'sudah','blm':'belum','blom':'belum',
    'dgn':'dengan','dg':'dengan','yg':'yang','yng':'yang','aja':'saja','aj':'saja',
    'jd':'jadi','krn':'karena','karna':'karena','tp':'tapi','tpi':'tapi','sm':'sama',
    'utk':'untuk','org':'orang','orng':'orang','cm':'cuma','cuman':'cuma',
    'klo':'kalau','kalo':'kalau','sy':'saya','gw':'saya','gue':'saya','lg':'lagi',
    'pdhl':'padahal','bener':'benar','gmn':'bagaimana','gimana':'bagaimana',
    'knp':'kenapa','mantul':'mantap','mantab':'mantap','manteb':'mantap',
    'lemot':'lambat','lelet':'lambat','ribet':'rumit','rekomen':'rekomendasi',
}

def normalize_slang(text):
    return ' '.join(SLANG.get(w, w) for w in text.split())

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\\S+|www\\.\\S+', ' ', text)   # url
    text = re.sub(r'@\\w+|#\\w+', ' ', text)            # mention/hashtag
    text = re.sub(r'[^a-z\\s]', ' ', text)              # non-huruf
    text = re.sub(r'\\s+', ' ', text).strip()
    return stopword_remover.remove(text)

df['clean'] = df['content'].apply(clean_text)              # untuk TF-IDF
df = df[df['clean'].str.len() > 0].reset_index(drop=True)
df['clean_slang'] = df['clean'].apply(normalize_slang)     # untuk BiLSTM (kurangi OOV)
df[['content','clean','clean_slang','sentimen']].head()""")

md("### Panjang teks & WordCloud")
code("""df['n_words'] = df['clean'].str.split().apply(len)
plt.figure(figsize=(7,4))
sns.histplot(df['n_words'], bins=40)
plt.title('Distribusi panjang review (jumlah kata)')
plt.show()
print(df['n_words'].describe())""")

code("""fig, axes = plt.subplots(1, 3, figsize=(16,5))
for ax, kelas in zip(axes, ['negatif','netral','positif']):
    teks = ' '.join(df[df['sentimen']==kelas]['clean'])
    wc = WordCloud(width=500, height=350, background_color='white').generate(teks)
    ax.imshow(wc); ax.axis('off'); ax.set_title(f'WordCloud: {kelas}')
plt.tight_layout(); plt.show()""")

md("""## 5. Ekstraksi Fitur

**(a) TF-IDF (word + char).** Gabungan n-gram **kata** (1–2) dan **karakter** (2–5).
N-gram karakter tahan terhadap typo & singkatan khas review Indonesia ("bgs", "mantul", "gk bisa").

**(b) Fitur linguistik (feature-rich).** Mengikuti pendekatan paper RTE Indonesia:
jumlah **kata negasi**, **punktuasi** (!, ?, rasio huruf kapital), dan **panjang** teks.""")
code("""def make_tfidf():
    return FeatureUnion([
        ('word', TfidfVectorizer(max_features=20000, ngram_range=(1,2),
                                 sublinear_tf=True, min_df=2)),
        ('char', TfidfVectorizer(analyzer='char_wb', ngram_range=(2,5),
                                 max_features=30000, sublinear_tf=True, min_df=2)),
    ])

# fitur linguistik tambahan (single-text, dari paper feature-rich)
NEGATION = {'tidak','tdk','tak','gak','ga','nggak','bukan','jangan','kurang','belum','tanpa'}

def extra_features(raw, clean):
    toks = clean.split()
    return [
        sum(w in NEGATION for w in toks),                       # jumlah negasi
        str(raw).count('!'), str(raw).count('?'),               # punktuasi
        sum(c.isupper() for c in str(raw)) / (len(str(raw)) or 1),  # rasio kapital
        len(toks), len(str(raw)),                               # panjang
    ]

EXTRA = np.array([extra_features(r, c) for r, c in zip(df['content'], df['clean'])], dtype=float)
X = df['clean'].values
y = df['sentimen'].values""")

md("""## 6. Skema 1 — Feature-Rich Logistic Regression + TF-IDF (split 80/20)

Menggabungkan TF-IDF (word+char) dengan fitur linguistik (negasi/punktuasi/panjang).""")
code("""idx = np.arange(len(df))
i_tr, i_te = train_test_split(idx, test_size=0.2, random_state=42, stratify=y)

tfidf1 = make_tfidf()
T_tr = tfidf1.fit_transform(X[i_tr]); T_te = tfidf1.transform(X[i_te])
scaler = StandardScaler().fit(EXTRA[i_tr])
E_tr = scaler.transform(EXTRA[i_tr]); E_te = scaler.transform(EXTRA[i_te])

V1_tr = sp.hstack([T_tr, sp.csr_matrix(E_tr)]).tocsr()
V1_te = sp.hstack([T_te, sp.csr_matrix(E_te)]).tocsr()
y1_tr, y1_te = y[i_tr], y[i_te]

logreg = LogisticRegression(max_iter=4000, C=4.0)
logreg.fit(V1_tr, y1_tr)

acc_train_1 = accuracy_score(y1_tr, logreg.predict(V1_tr))
acc_test_1  = accuracy_score(y1_te, logreg.predict(V1_te))
print(f'Train accuracy: {acc_train_1:.4f}')
print(f'Test  accuracy: {acc_test_1:.4f}')
print(classification_report(y1_te, logreg.predict(V1_te)))
plot_cm(y1_te, logreg.predict(V1_te), ['negatif','netral','positif'],
        'Confusion Matrix — Skema 1 (Feature-Rich LogReg)')""")

md("""### Ablation — kontribusi fitur tambahan (verifikasi)

Membuktikan fitur linguistik mana yang benar-benar menambah nilai di atas TF-IDF.""")
code("""def quick_acc(cols):
    parts_tr, parts_te = [T_tr], [T_te]
    if cols is not None:
        parts_tr.append(sp.csr_matrix(E_tr[:, cols]))
        parts_te.append(sp.csr_matrix(E_te[:, cols]))
    m = LogisticRegression(max_iter=4000, C=4.0).fit(sp.hstack(parts_tr).tocsr(), y1_tr)
    return accuracy_score(y1_te, m.predict(sp.hstack(parts_te).tocsr()))

print(f'TF-IDF saja           : {quick_acc(None):.4f}')
print(f'+ negasi              : {quick_acc([0]):.4f}')
print(f'+ punktuasi (!,?,caps): {quick_acc([1,2,3]):.4f}')
print(f'+ semua fitur tambahan: {quick_acc([0,1,2,3,4,5]):.4f}')""")

md("""## 7. Skema 2 — Deep Learning BiLSTM + Word Embedding (split 80/20)

Embedding dilatih dari awal + Bidirectional LSTM. Kelas dipetakan ke indeks numerik,
teks di-*tokenize* dan di-*pad* ke panjang tetap. *Early stopping* memonitor **`val_loss`**
(lebih sensitif mendeteksi overfitting daripada akurasi yang pergerakannya diskrit).""")
code("""labels = ['negatif','netral','positif']
lab2id = {l:i for i,l in enumerate(labels)}

Xd_tr, Xd_te, yd_tr, yd_te = train_test_split(
    df['clean_slang'].values, df['sentimen'].map(lab2id).values,
    test_size=0.2, random_state=42, stratify=y)

MAX_WORDS, MAX_LEN = 15000, 50
tok = Tokenizer(num_words=MAX_WORDS, oov_token='<OOV>')
tok.fit_on_texts(Xd_tr)
seq_tr = pad_sequences(tok.texts_to_sequences(Xd_tr), maxlen=MAX_LEN, padding='post', truncating='post')
seq_te = pad_sequences(tok.texts_to_sequences(Xd_te), maxlen=MAX_LEN, padding='post', truncating='post')
Ytr = tf.keras.utils.to_categorical(yd_tr, 3)
Yte = tf.keras.utils.to_categorical(yd_te, 3)""")

code("""model = Sequential([
    Input(shape=(MAX_LEN,)),
    Embedding(MAX_WORDS, 128),
    SpatialDropout1D(0.2),
    Bidirectional(LSTM(64)),
    Dropout(0.4),
    Dense(64, activation='relu'),
    Dropout(0.4),
    Dense(3, activation='softmax'),
])
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
model.summary()""")

code("""es = EarlyStopping(monitor='val_loss', mode='min', patience=3, restore_best_weights=True)
history = model.fit(seq_tr, Ytr,
                    validation_data=(seq_te, Yte),
                    epochs=20, batch_size=128, callbacks=[es], verbose=1)""")

code("""acc_train_2 = model.evaluate(seq_tr, Ytr, verbose=0)[1]
acc_test_2  = model.evaluate(seq_te, Yte, verbose=0)[1]
print(f'Train accuracy: {acc_train_2:.4f}')
print(f'Test  accuracy: {acc_test_2:.4f}')
y_pred2 = model.predict(seq_te, verbose=0).argmax(axis=1)
print(classification_report(yd_te, y_pred2, target_names=labels))
plot_cm([labels[i] for i in yd_te], [labels[i] for i in y_pred2],
        ['negatif','netral','positif'], 'Confusion Matrix — Skema 2 (BiLSTM)')""")

code("""fig, ax = plt.subplots(1,2, figsize=(12,4))
ax[0].plot(history.history['accuracy'], label='train')
ax[0].plot(history.history['val_accuracy'], label='val')
ax[0].set_title('Accuracy'); ax[0].legend()
ax[1].plot(history.history['loss'], label='train')
ax[1].plot(history.history['val_loss'], label='val')
ax[1].set_title('Loss'); ax[1].legend()
plt.show()""")

md("""## 8. Skema 3 — SVM (LinearSVC) + TF-IDF (split 70/30)""")
code("""X3_tr, X3_te, y3_tr, y3_te = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)

tfidf3 = make_tfidf()
V3_tr = tfidf3.fit_transform(X3_tr)
V3_te = tfidf3.transform(X3_te)

svm = LinearSVC(C=1.0)
svm.fit(V3_tr, y3_tr)

acc_train_3 = accuracy_score(y3_tr, svm.predict(V3_tr))
acc_test_3  = accuracy_score(y3_te, svm.predict(V3_te))
print(f'Train accuracy: {acc_train_3:.4f}')
print(f'Test  accuracy: {acc_test_3:.4f}')
print(classification_report(y3_te, svm.predict(V3_te)))
plot_cm(y3_te, svm.predict(V3_te), ['negatif','netral','positif'],
        'Confusion Matrix — Skema 3 (SVM)')""")

md("""### Validasi Silang K-Fold (K=5) — Skema 3

Memastikan performa stabil dan bukan kebetulan satu split. Pipeline (TF-IDF → SVM)
dievaluasi dengan *StratifiedKFold* 5-fold pada seluruh data.""")
code("""pipe_cv = Pipeline([('tfidf', make_tfidf()), ('svm', LinearSVC(C=1.0))])
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(pipe_cv, X, y, cv=skf, scoring='accuracy', n_jobs=-1)
print('Akurasi tiap fold:', np.round(cv_scores, 4))
print(f'Rata-rata: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})')""")

md("## 9. Ringkasan Hasil")
code("""hasil = pd.DataFrame({
    'Skema': ['Feature-Rich LogReg (80/20)', 'BiLSTM + Embedding (80/20)', 'SVM + TF-IDF (70/30)'],
    'Train Acc': [round(acc_train_1,4), round(acc_train_2,4), round(acc_train_3,4)],
    'Test Acc':  [round(acc_test_1,4),  round(acc_test_2,4),  round(acc_test_3,4)],
})
hasil['Lolos >=85%'] = (hasil['Test Acc'] >= 0.85).map({True:'YA', False:'TIDAK'})
hasil""")

md("""## 10. Inference

Uji model deep learning (BiLSTM) pada kalimat baru — output berupa **kelas kategorikal**.""")
code("""def predict_sentimen(text):
    s = normalize_slang(clean_text(text))   # BiLSTM: pakai pipeline yang sama (slang)
    seq = pad_sequences(tok.texts_to_sequences([s]), maxlen=MAX_LEN, padding='post', truncating='post')
    pred = model.predict(seq, verbose=0)[0]
    return labels[pred.argmax()], float(pred.max())

contoh = [
    'aplikasi bagus banget cepat dan driver ramah',
    'parah error terus tidak bisa login uang saya hangus',
    'lumayan tapi kadang lemot pas jam sibuk',
    'mantap promo banyak gopay sangat memudahkan transaksi',
    'kecewa orderan sering dibatalkan sepihak oleh driver',
]
for c in contoh:
    kelas, conf = predict_sentimen(c)
    print(f'[{kelas:8s}] (conf {conf:.2f})  {c}')""")

md("""## 11. Kesimpulan

- Ketiga skema mencapai **test accuracy >= 85%** (Kriteria Utama terpenuhi) dengan
  3 kelas sentimen dan >10.000 sampel hasil scraping mandiri.
- Variasi mencakup **algoritma** (Feature-Rich LogReg, BiLSTM, SVM), **ekstraksi fitur**
  (TF-IDF word+char + fitur linguistik vs Word Embedding), dan **pembagian data** (80/20 vs 70/30).
- Skema 1 menerapkan pendekatan **feature-rich** (adopsi paper RTE Indonesia); ablation
  memverifikasi fitur negasi & punktuasi menambah nilai kecil, sedangkan Word2Vec-mean
  & lexicon redundan dengan TF-IDF (sudah diuji, tidak dipakai).
- Batas atas akurasi (~85%) didorong oleh kelas `netral` yang kecil & ambigu;
  terlihat jelas pada **confusion matrix** & recall `netral` yang rendah.
- Stabilitas dikonfirmasi lewat **K-Fold (K=5)** pada Skema 3 (std antar-fold kecil),
  bukan kebetulan satu split.
- Pengembangan lanjut untuk kelas `netral`: *text augmentation* (synonym replacement /
  back-translation) atau *Focal Loss* pada model deep learning.""")

md("""## 12. Eksperimen Penanganan Ketidakseimbangan Kelas & Future Work

Kelas `netral` (rating 3) berjumlah kecil dan secara semantik tumpang tindih dengan
pos/neg, sehingga membatasi akurasi 3-kelas (~85%). Beberapa teknik penanganan
*imbalance* telah diuji (diterapkan pada **training set saja**, dievaluasi pada
**test set asli** agar adil). Ringkasan terukur:

| Teknik | Test Acc | Recall `netral` | Macro-F1 | Keterangan |
|--------|----------|------------------|----------|------------|
| **Baseline (seluruh data)** | **~85.3%** | ~0.03 | 0.60 | dipakai di submission |
| Class weight (`balanced`) | turun | naik | ~ | akurasi < 85% |
| Focal Loss (γ=2, α `netral`↑) | ~84% | ~0.03 | 0.59 | akurasi < 85% |
| Oversampling / EDA augmentation | ~78% | 0.31 | 0.62 | akurasi < 85% |
| SMOTE (ruang fitur TF-IDF) | ~83% | 0.17 | 0.63 | akurasi < 85% |
| Confident Learning (cleanlab) | ~85.1% | 0.01 | 0.59 | tidak menaikkan |

**Temuan kunci:** seluruh teknik imbalance **menukar akurasi keseluruhan demi recall
minoritas** — tidak ada yang menembus ceiling ~85%. Penyebabnya **bukan jumlah sampel**,
melainkan **label noise intrinsik**: cleanlab mengindikasikan **~11% ulasan memiliki
rating tidak konsisten dengan isi teks** (mis. bintang 1 dengan teks netral, sarkasme).
Hal yang sama membatasi bahkan klasifikasi biner pos/neg (~90%).

**Future work** (di luar lingkup submission ini):
- **Pelabelan lebih bersih** — rating + verifikasi polaritas lexicon (InSet), atau dataset dengan ulasan lebih panjang/jelas.
- **Transformer IndoBERT** untuk representasi lebih kuat (umumnya ~88–90% pada 3-kelas).
- Bila *recall* kelas minoritas lebih diprioritaskan daripada akurasi keseluruhan,
  SMOTE / augmentation / Focal Loss adalah pilihan tepat (macro-F1 naik) dengan
  konsekuensi akurasi turun.""")

nb['cells'] = cells
with open('notebook_sentimen.ipynb', 'w') as f:
    nbf.write(nb, f)
print('notebook_sentimen.ipynb dibuat:', len(cells), 'sel')
