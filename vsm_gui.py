import json
import math
import re
from collections import Counter
from pathlib import Path
from tkinter import BOTH, END, LEFT, RIGHT, VERTICAL, W, X, Y, filedialog, messagebox
import tkinter as tk
from tkinter import ttk


ROOT_DIR = Path(__file__).resolve().parent
DOCS_DIR = ROOT_DIR / "Trump Speechs"
STOPWORDS_FILE = ROOT_DIR / "Stopword-List.txt"
QUERIES_FILE = ROOT_DIR / "Query List VSM.txt"
INDEX_FILE = ROOT_DIR / "vsm_index.json"

TOKEN_RE = re.compile(r"[a-z]+")
QUERY_RE = re.compile(r"^\s*(?:query|Query)\s*[:=]\s*['\"]?(.+?)['\"]?\s*$")


# Dummy placeholders requested by assignment text.
temp_tfid = -1
phrasequery = ""
complexquery = ""


class VSMEngine:
    def __init__(self, docs_dir: Path, stopwords_file: Path):
        self.docs_dir = docs_dir
        self.stopwords_file = stopwords_file
        self.stopwords = self._load_stopwords()

        self.documents = {}
        self.doc_ids = []
        self.doc_term_counts = {}
        self.df = {}
        self.collection_tf = {}

        self.features = set()
        self.idf = {}
        self.doc_vectors = {}
        self.doc_norms = {}

        self.params = {
            "min_tf": 1,
            "min_df": 1,
            "alpha": 0.005,
        }

    def _load_stopwords(self):
        if not self.stopwords_file.exists():
            return set()
        words = set()
        for line in self.stopwords_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            w = line.strip().lower()
            if w:
                words.add(w)
        return words

    @staticmethod
    def _simple_lemmatize(token: str) -> str:
        # Tiny rule-based lemmatizer to keep dependencies minimal.
        if len(token) > 4 and token.endswith("ies"):
            return token[:-3] + "y"
        if len(token) > 4 and token.endswith("ing"):
            return token[:-3]
        if len(token) > 3 and token.endswith("ed"):
            return token[:-2]
        if len(token) > 3 and token.endswith("es"):
            return token[:-2]
        if len(token) > 3 and token.endswith("s"):
            return token[:-1]
        return token

    def preprocess(self, text: str):
        tokens = TOKEN_RE.findall(text.lower())
        clean_tokens = []
        for t in tokens:
            if t in self.stopwords:
                continue
            lemma = self._simple_lemmatize(t)
            if lemma and lemma not in self.stopwords:
                clean_tokens.append(lemma)
        return clean_tokens

    def build(self, min_tf=1, min_df=1, alpha=0.005):
        self.params = {
            "min_tf": int(min_tf),
            "min_df": int(min_df),
            "alpha": float(alpha),
        }

        self.documents.clear()
        self.doc_ids.clear()
        self.doc_term_counts.clear()
        self.df.clear()
        self.collection_tf.clear()
        self.features.clear()
        self.idf.clear()
        self.doc_vectors.clear()
        self.doc_norms.clear()

        if not self.docs_dir.exists():
            raise FileNotFoundError(f"Documents folder not found: {self.docs_dir}")

        for file_path in sorted(self.docs_dir.glob("speech_*.txt")):
            doc_id = file_path.stem.replace("speech_", "")
            text = file_path.read_text(encoding="utf-8", errors="ignore")
            self.documents[doc_id] = text
            self.doc_ids.append(doc_id)

            tokens = self.preprocess(text)
            counts = Counter(tokens)
            self.doc_term_counts[doc_id] = dict(counts)

            seen = set(counts.keys())
            for term in seen:
                self.df[term] = self.df.get(term, 0) + 1
            for term, c in counts.items():
                self.collection_tf[term] = self.collection_tf.get(term, 0) + c

        n_docs = len(self.doc_ids)
        if n_docs == 0:
            return

        for term, tf_total in self.collection_tf.items():
            term_df = self.df.get(term, 0)
            if tf_total >= self.params["min_tf"] and term_df >= self.params["min_df"]:
                self.features.add(term)

        for term in self.features:
            term_df = self.df[term]
            # Strict assignment-style IDF: idf(t) = log(N / df(t)).
            self.idf[term] = math.log(n_docs / term_df)

        for doc_id in self.doc_ids:
            counts = self.doc_term_counts[doc_id]
            vec = {}
            for term, tf in counts.items():
                if term in self.features:
                    vec[term] = tf * self.idf[term]
            self.doc_vectors[doc_id] = vec
            self.doc_norms[doc_id] = self._norm(vec)

    @staticmethod
    def _norm(vec):
        return math.sqrt(sum(v * v for v in vec.values()))

    @staticmethod
    def _dot(a, b):
        if len(a) > len(b):
            a, b = b, a
        return sum(v * b.get(k, 0.0) for k, v in a.items())

    def _query_vector(self, query: str):
        tokens = self.preprocess(query)
        counts = Counter(tokens)
        qvec = {}
        for term, tf in counts.items():
            if term in self.features and term in self.idf:
                qvec[term] = tf * self.idf[term]
        return qvec

    def query_term_stats(self, query: str):
        tokens = self.preprocess(query)
        unique_tokens = sorted(set(tokens))
        in_vocab = [t for t in unique_tokens if t in self.features]
        out_vocab = [t for t in unique_tokens if t not in self.features]
        return {
            "token_count": len(tokens),
            "unique_count": len(unique_tokens),
            "in_vocab_count": len(in_vocab),
            "out_vocab_count": len(out_vocab),
            "in_vocab": in_vocab,
            "out_vocab": out_vocab,
        }

    def search(self, query: str, top_k=20, alpha=None):
        if alpha is None:
            alpha = self.params["alpha"]

        if not self.doc_ids:
            raise RuntimeError("Index is empty. Build or load index first.")

        qvec = self._query_vector(query)
        qnorm = self._norm(qvec)
        if qnorm == 0:
            return []

        scores = []
        for doc_id in self.doc_ids:
            dvec = self.doc_vectors.get(doc_id, {})
            dnorm = self.doc_norms.get(doc_id, 0.0)
            if dnorm == 0:
                continue
            sim = self._dot(qvec, dvec) / (qnorm * dnorm)
            if sim >= alpha:
                scores.append((doc_id, sim))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def save_index(self, path: Path):
        data = {
            "params": self.params,
            "stopwords": sorted(self.stopwords),
            "doc_ids": self.doc_ids,
            "features": sorted(self.features),
            "idf": self.idf,
            "doc_vectors": self.doc_vectors,
            "doc_norms": self.doc_norms,
            "docs_dir": str(self.docs_dir),
        }
        path.write_text(json.dumps(data), encoding="utf-8")

    def load_index(self, path: Path):
        data = json.loads(path.read_text(encoding="utf-8"))
        self.params = data.get("params", self.params)
        self.stopwords = set(data.get("stopwords", []))
        self.doc_ids = data.get("doc_ids", [])
        self.features = set(data.get("features", []))
        self.idf = {k: float(v) for k, v in data.get("idf", {}).items()}

        self.doc_vectors = {}
        for doc_id, vec in data.get("doc_vectors", {}).items():
            self.doc_vectors[doc_id] = {k: float(v) for k, v in vec.items()}

        self.doc_norms = {k: float(v) for k, v in data.get("doc_norms", {}).items()}

    @staticmethod
    def parse_query_file(path: Path):
        if not path.exists():
            return []

        blocks = []
        current_query = None
        current_gold = None

        for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line:
                continue

            qmatch = QUERY_RE.match(line)
            if qmatch:
                if current_query is not None:
                    blocks.append((current_query, current_gold or set()))
                current_query = qmatch.group(1).strip().strip("'\"")
                current_gold = set()
                continue

            if line.startswith("{") and line.endswith("}"):
                parts = re.findall(r"'?(\d+)'?", line)
                current_gold = set(parts)

        if current_query is not None:
            blocks.append((current_query, current_gold or set()))

        return blocks


class VSMApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Vector Space Model - IR Assignment")
        self.geometry("1120x700")
        self.minsize(980, 620)

        self.engine = VSMEngine(DOCS_DIR, STOPWORDS_FILE)
        self.query_cases = self.engine.parse_query_file(QUERIES_FILE)

        self.ui_card = None
        self._build_style()
        self._build_ui()

    def _build_style(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        bg = "#eef4f7"
        panel = "#ffffff"
        accent = "#0b6e99"
        accent_hover = "#0f87b8"
        text = "#173042"
        muted = "#5a7180"

        self.configure(bg=bg)

        style.configure("App.TFrame", background=bg)
        style.configure("Card.TFrame", background=panel, relief="flat")
        style.configure("Title.TLabel", background=bg, foreground=text, font=("Segoe UI Semibold", 21))
        style.configure("Sub.TLabel", background=bg, foreground=muted, font=("Segoe UI", 10))
        style.configure("Card.TLabel", background=panel, foreground=text, font=("Segoe UI", 10))
        style.configure("Metric.TLabel", background=panel, foreground=muted, font=("Segoe UI", 10))
        style.configure("MetricValue.TLabel", background=panel, foreground=text, font=("Segoe UI Semibold", 12))

        style.configure("Accent.TButton", font=("Segoe UI Semibold", 10), padding=(11, 7), foreground="#ffffff", background=accent)
        style.map("Accent.TButton", background=[("active", accent_hover), ("pressed", accent_hover)], foreground=[("!disabled", "#ffffff")])

        style.configure("TEntry", padding=(6, 5))
        style.configure("Treeview", rowheight=26, font=("Consolas", 10))
        style.configure("Treeview.Heading", font=("Segoe UI Semibold", 10), background="#d7eaf3", foreground="#113144")

    def _build_ui(self):
        root = ttk.Frame(self, style="App.TFrame", padding=16)
        root.pack(fill=BOTH, expand=True)

        header = ttk.Frame(root, style="App.TFrame")
        header.pack(fill=X)
        ttk.Label(header, text="Vector Space Model Retrieval", style="Title.TLabel").pack(anchor=W)
        ttk.Label(
            header,
            text="Simple TF-IDF + Cosine Similarity with preprocessing and alpha filtering",
            style="Sub.TLabel",
        ).pack(anchor=W)

        stats = ttk.Frame(root, style="Card.TFrame", padding=12)
        stats.pack(fill=X, pady=(10, 8))
        self.docs_value_var = tk.StringVar(value="0")
        self.features_value_var = tk.StringVar(value="0")
        self.alpha_value_var = tk.StringVar(value="0.005")
        self.results_value_var = tk.StringVar(value="0")

        ttk.Label(stats, text="Documents", style="Metric.TLabel").grid(row=0, column=0, padx=(0, 8), sticky=W)
        ttk.Label(stats, textvariable=self.docs_value_var, style="MetricValue.TLabel").grid(row=0, column=1, padx=(0, 16), sticky=W)
        ttk.Label(stats, text="Features", style="Metric.TLabel").grid(row=0, column=2, padx=(0, 8), sticky=W)
        ttk.Label(stats, textvariable=self.features_value_var, style="MetricValue.TLabel").grid(row=0, column=3, padx=(0, 16), sticky=W)
        ttk.Label(stats, text="Alpha", style="Metric.TLabel").grid(row=0, column=4, padx=(0, 8), sticky=W)
        ttk.Label(stats, textvariable=self.alpha_value_var, style="MetricValue.TLabel").grid(row=0, column=5, padx=(0, 16), sticky=W)
        ttk.Label(stats, text="Shown", style="Metric.TLabel").grid(row=0, column=6, padx=(0, 8), sticky=W)
        ttk.Label(stats, textvariable=self.results_value_var, style="MetricValue.TLabel").grid(row=0, column=7, sticky=W)

        top = ttk.Frame(root, style="App.TFrame")
        top.pack(fill=X, pady=(14, 8))

        self.ui_card = ttk.Frame(top, style="Card.TFrame", padding=12)
        self.ui_card.pack(fill=X)

        ttk.Label(self.ui_card, text="min_tf", style="Card.TLabel").grid(row=0, column=0, sticky=W, padx=(0, 6))
        self.min_tf_var = tk.StringVar(value="1")
        ttk.Entry(self.ui_card, textvariable=self.min_tf_var, width=8).grid(row=0, column=1, padx=(0, 14))

        ttk.Label(self.ui_card, text="min_df", style="Card.TLabel").grid(row=0, column=2, sticky=W, padx=(0, 6))
        self.min_df_var = tk.StringVar(value="1")
        ttk.Entry(self.ui_card, textvariable=self.min_df_var, width=8).grid(row=0, column=3, padx=(0, 14))

        ttk.Label(self.ui_card, text="alpha", style="Card.TLabel").grid(row=0, column=4, sticky=W, padx=(0, 6))
        self.alpha_var = tk.StringVar(value="0.005")
        ttk.Entry(self.ui_card, textvariable=self.alpha_var, width=8).grid(row=0, column=5, padx=(0, 14))

        ttk.Button(self.ui_card, text="Build Index", command=self.on_build, style="Accent.TButton").grid(
            row=0, column=6, padx=(0, 8)
        )
        ttk.Button(self.ui_card, text="Save Index", command=self.on_save, style="Accent.TButton").grid(
            row=0, column=7, padx=(0, 8)
        )
        ttk.Button(self.ui_card, text="Load Index", command=self.on_load, style="Accent.TButton").grid(
            row=0, column=8
        )

        query_box = ttk.Frame(root, style="Card.TFrame", padding=12)
        query_box.pack(fill=X, pady=(0, 8))

        ttk.Label(query_box, text="Free Text Query", style="Card.TLabel").pack(anchor=W)
        self.query_var = tk.StringVar()
        entry_row = ttk.Frame(query_box, style="Card.TFrame")
        entry_row.pack(fill=X, pady=(6, 0))
        ttk.Entry(entry_row, textvariable=self.query_var).pack(side=LEFT, fill=X, expand=True, padx=(0, 8))
        ttk.Button(entry_row, text="Search", command=self.on_search, style="Accent.TButton").pack(side=LEFT)
        ttk.Button(entry_row, text="Run Preset Queries", command=self.on_eval, style="Accent.TButton").pack(side=LEFT, padx=(8, 0))

        middle = ttk.Frame(root, style="App.TFrame")
        middle.pack(fill=BOTH, expand=True)

        left = ttk.Frame(middle, style="Card.TFrame", padding=10)
        left.pack(side=LEFT, fill=BOTH, expand=True)

        ttk.Label(left, text="Ranked Results", style="Card.TLabel").pack(anchor=W)
        cols = ("rank", "doc_id", "score")
        self.results = ttk.Treeview(left, columns=cols, show="headings", height=18)
        self.results.heading("rank", text="Rank")
        self.results.heading("doc_id", text="Doc ID")
        self.results.heading("score", text="Cosine Score")
        self.results.column("rank", width=60, anchor="center")
        self.results.column("doc_id", width=90, anchor="center")
        self.results.column("score", width=150, anchor="e")
        self.results.pack(side=LEFT, fill=BOTH, expand=True)
        self.results.tag_configure("odd", background="#f7fbfd")
        self.results.tag_configure("even", background="#ffffff")

        yscroll = ttk.Scrollbar(left, orient=VERTICAL, command=self.results.yview)
        self.results.configure(yscroll=yscroll.set)
        yscroll.pack(side=RIGHT, fill=Y)

        right = ttk.Frame(middle, style="Card.TFrame", padding=10)
        right.pack(side=RIGHT, fill=BOTH, expand=True, padx=(8, 0))

        ttk.Label(right, text="Status / Evaluation", style="Card.TLabel").pack(anchor=W)
        self.status_text = tk.Text(right, wrap="word", height=20, font=("Consolas", 10), bg="#fffdf8", relief="flat")
        self.status_text.pack(fill=BOTH, expand=True)

        self._log("Ready. Click Build Index to start.")

    def _update_stats(self, shown_results=0):
        self.docs_value_var.set(str(len(self.engine.doc_ids)))
        self.features_value_var.set(str(len(self.engine.features)))
        self.alpha_value_var.set(self.alpha_var.get().strip() or "0")
        self.results_value_var.set(str(shown_results))

    def _render_results(self, ranked):
        for item in self.results.get_children():
            self.results.delete(item)

        for i, (doc_id, score) in enumerate(ranked, start=1):
            row_tag = "even" if i % 2 == 0 else "odd"
            self.results.insert("", END, values=(i, doc_id, f"{score:.6f}"), tags=(row_tag,))

        self._update_stats(shown_results=len(ranked))

    def _log(self, msg: str):
        self.status_text.insert(END, msg + "\n")
        self.status_text.see(END)

    def _get_numeric_params(self):
        try:
            min_tf = int(self.min_tf_var.get().strip())
            min_df = int(self.min_df_var.get().strip())
            alpha = float(self.alpha_var.get().strip())
            if min_tf < 1 or min_df < 1 or alpha < 0:
                raise ValueError
            return min_tf, min_df, alpha
        except ValueError:
            messagebox.showerror("Invalid Input", "min_tf and min_df must be >= 1, alpha must be >= 0")
            return None

    def on_build(self):
        params = self._get_numeric_params()
        if not params:
            return

        min_tf, min_df, alpha = params
        try:
            self.engine.build(min_tf=min_tf, min_df=min_df, alpha=alpha)
            self._log(
                f"Index built. docs={len(self.engine.doc_ids)}, features={len(self.engine.features)}, "
                f"min_tf={min_tf}, min_df={min_df}, alpha={alpha}"
            )
            self._update_stats(shown_results=0)
        except Exception as ex:
            messagebox.showerror("Build Error", str(ex))

    def on_search(self):
        q = self.query_var.get().strip()
        if not q:
            messagebox.showwarning("Empty Query", "Please enter a query")
            return

        params = self._get_numeric_params()
        if not params:
            return

        _, _, alpha = params

        if not self.engine.doc_ids:
            try:
                self.engine.build(min_tf=int(self.min_tf_var.get()), min_df=int(self.min_df_var.get()), alpha=alpha)
                self._log("Index was empty, so it was built automatically.")
            except Exception as ex:
                messagebox.showerror("Search Error", str(ex))
                return

        try:
            ranked = self.engine.search(q, top_k=50, alpha=alpha)
        except Exception as ex:
            messagebox.showerror("Search Error", str(ex))
            return

        qstats = self.engine.query_term_stats(q)
        if qstats["in_vocab_count"] == 0:
            self._render_results([])
            self._log(f"Query: {q}")
            self._log("No terms matched vocabulary after preprocessing. Try simpler words.")
            self._log(f"Out-of-vocabulary terms: {', '.join(qstats['out_vocab'][:12])}")
            return

        if not ranked:
            self._render_results([])
            self._log(f"Query: {q}")
            self._log(f"No results above alpha={alpha}.")
            return

        self._render_results(ranked)

        self._log(f"Query: {q}")
        self._log(f"Results above alpha={alpha}: {len(ranked)}")

    def on_eval(self):
        if not self.query_cases:
            self._log("No preset query file found or file format not recognized.")
            return

        if not self.engine.doc_ids:
            messagebox.showwarning("Index Required", "Build or load index first.")
            return

        params = self._get_numeric_params()
        if not params:
            return

        _, _, alpha = params
        self._log("--- Running Preset Query Evaluation ---")

        total = 0
        p_sum = 0.0
        r_sum = 0.0

        for query, gold in self.query_cases:
            pred = self.engine.search(query, top_k=200, alpha=alpha)
            pred_ids_list = [doc_id for doc_id, _ in pred]
            pred_ids = set(pred_ids_list)

            if len(pred_ids) == 0:
                precision = 0.0
            else:
                precision = len(pred_ids & gold) / len(pred_ids)

            if len(gold) == 0:
                recall = 0.0
            else:
                recall = len(pred_ids & gold) / len(gold)

            total += 1
            p_sum += precision
            r_sum += recall

            self._log(
                f"Q: {query} | predicted={len(pred_ids)} gold={len(gold)} "
                f"P={precision:.3f} R={recall:.3f}"
            )
            if pred_ids_list:
                self._log("Retrieved docs: " + ", ".join(pred_ids_list))
            else:
                self._log("Retrieved docs: (none)")

            common = sorted(pred_ids & gold, key=lambda x: int(x))
            if common:
                self._log("Matched with gold: " + ", ".join(common))
            else:
                self._log("Matched with gold: (none)")
            self._log("")

        if total > 0:
            self._log(f"Average Precision={p_sum / total:.3f}, Average Recall={r_sum / total:.3f}")
        self._log("--- Evaluation Finished ---")

    def on_save(self):
        if not self.engine.doc_ids:
            messagebox.showwarning("No Index", "Build index first.")
            return

        target = filedialog.asksaveasfilename(
            title="Save Index",
            defaultextension=".json",
            initialfile=INDEX_FILE.name,
            filetypes=[("JSON", "*.json")],
        )
        if not target:
            return

        try:
            self.engine.save_index(Path(target))
            self._log(f"Index saved to {target}")
        except Exception as ex:
            messagebox.showerror("Save Error", str(ex))

    def on_load(self):
        target = filedialog.askopenfilename(
            title="Load Index",
            initialfile=INDEX_FILE.name,
            filetypes=[("JSON", "*.json")],
        )
        if not target:
            return

        try:
            self.engine.load_index(Path(target))
            self._log(
                f"Index loaded. docs={len(self.engine.doc_ids)}, features={len(self.engine.features)}, "
                f"min_tf={self.engine.params.get('min_tf')}, min_df={self.engine.params.get('min_df')}, "
                f"alpha={self.engine.params.get('alpha')}"
            )
            self._update_stats(shown_results=0)
        except Exception as ex:
            messagebox.showerror("Load Error", str(ex))


def run_cli(query_text: str, min_tf: int, min_df: int, alpha: float):
    engine = VSMEngine(DOCS_DIR, STOPWORDS_FILE)
    engine.build(min_tf=min_tf, min_df=min_df, alpha=alpha)
    ranked = engine.search(query_text, top_k=20, alpha=alpha)

    print(f"Query: {query_text}")
    print(f"Documents: {len(engine.doc_ids)} | Features: {len(engine.features)}")
    print(f"alpha={alpha}")
    print("Top matches:")
    for i, (doc_id, score) in enumerate(ranked, start=1):
        print(f"{i:>2}. speech_{doc_id}.txt -> {score:.6f}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Simple VSM with GUI for IR Assignment")
    parser.add_argument("--cli", type=str, default="", help="Run one query in CLI mode")
    parser.add_argument("--min-tf", type=int, default=1)
    parser.add_argument("--min-df", type=int, default=1)
    parser.add_argument("--alpha", type=float, default=0.005)
    args = parser.parse_args()

    if args.cli:
        run_cli(args.cli, args.min_tf, args.min_df, args.alpha)
    else:
        app = VSMApp()
        app.mainloop()
