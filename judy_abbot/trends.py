"""Detect names that suddenly appear in many items - e.g. a new model like "Jev".

Fully local and explainable (no AI): we extract capitalised names from recent
titles and summary openings, count how many distinct items and sources mention
each one, and compare with how often the name appeared before. A name is
"trending" when it is mentioned a lot now and was rare before.
"""

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

# Capitalised tokens, keeping version-like suffixes: "Jev", "DeepSeek-V4.1-Flash", "GPT-6.1".
NAME_RE = re.compile(r"(?<![\w-])([A-Z][A-Za-z0-9]*(?:[-.][A-Za-z0-9]+)*)(?![\w])")

SUMMARY_CHARS_SCANNED = 300  # long abstracts mention many dataset names; keep it focused

# Words that are capitalised for grammar, generic AI vocabulary, and names that are
# always present (big labs, our own sources). Compared in lowercase.
STOPWORDS = {
    # English function words / sentence starters
    "the", "a", "an", "we", "our", "this", "these", "that", "it", "its", "in", "on", "for",
    "with", "to", "of", "and", "or", "but", "by", "from", "as", "at", "is", "are", "how",
    "what", "why", "when", "where", "who", "which", "new", "introducing", "announcing",
    "today", "here", "however", "while", "although", "furthermore", "moreover", "finally",
    "additionally", "recent", "existing", "despite", "unlike", "using", "based", "given",
    "first", "second", "one", "two", "three", "most", "many", "some", "all", "each", "both",
    "such", "other", "also", "not", "no", "yes", "if", "then", "than", "can", "could", "may",
    "might", "will", "would", "should", "must", "do", "does", "did", "be", "been", "has",
    "have", "had", "was", "were", "my", "you", "your", "i", "he", "she", "they", "their",
    "so", "just", "only", "more", "less", "very", "now", "still", "even", "over", "under",
    "after", "before", "into", "through", "across", "about", "between", "without", "within",
    "toward", "towards", "via", "per", "part", "why", "welcome", "meet", "build", "building",
    "making", "make", "run", "running", "bringing", "scaling", "accelerating", "towards",
    "beyond", "inside", "behind", "against", "rethinking", "understanding", "learning",
    "when", "can", "large", "small", "fast", "faster", "better", "efficient", "robust",
    # feed boilerplate
    "abstract", "announce", "type", "upvotes", "model", "models", "task", "library", "likes",
    "tags", "trending", "downloads", "unknown", "release", "releases", "points", "comments",
    "article", "url", "show", "ask", "hn", "ainews", "import", "thursdai", "part",
    # generic AI / ML vocabulary
    "ai", "ml", "llm", "llms", "api", "apis", "gpu", "gpus", "cpu", "nlp", "rl", "rag",
    "sota", "moe", "agent", "agents", "agentic", "language", "data", "deep", "neural",
    "transformer", "transformers", "open", "source", "results", "experiments", "evaluation",
    "benchmark", "benchmarks", "dataset", "datasets", "framework", "method", "methods",
    "approach", "paper", "work", "study", "system", "systems", "code", "text", "image",
    "video", "audio", "speech", "vision", "multimodal", "reasoning", "training", "inference",
    "fine-tuning", "chat", "safety", "alignment", "research", "blog", "news", "guide",
    "tool", "tools", "memory", "context", "search", "retrieval", "generation", "policy",
    "foundation", "frontier", "token", "tokens", "prompt", "prompts", "users", "user",
    # always-present organisations, products and our sources (would always "trend")
    "google", "deepmind", "openai", "nvidia", "microsoft", "meta", "amazon", "aws", "apple",
    "anthropic", "mistral", "hugging", "face", "huggingface", "github", "arxiv", "python",
    "pytorch", "chatgpt", "gpt", "claude", "gemini", "llama", "qwen", "deepseek", "simon",
    "willison", "latent", "space", "decoder", "berkeley", "bair", "sagemaker", "bedrock",
    "azure", "cuda", "mlx", "linux", "windows",
    # languages / regions (common in multilingual NLP papers)
    "english", "chinese", "arabic", "bengali", "hebrew", "french", "german", "spanish",
    "japanese", "korean", "hindi", "russian", "persian", "turkish", "indonesian", "urdu",
    "european", "american", "african", "asian", "indian", "multilingual",
}


@dataclass
class Trend:
    name: str            # most common spelling
    key: str             # lowercase
    items: int           # distinct items mentioning it in the window
    sources: int         # distinct sources mentioning it
    title_mentions: int
    baseline_items: int  # mentions in the comparison period before the window
    example: object = None  # the highest-scoring row mentioning it
    spellings: dict[str, int] = field(default_factory=dict)


# A capitalised token right after a lowercase word ("using Jev as"): a strong name signal,
# because ordinary words are lowercase mid-sentence (unlike in Title Case headlines).
MID_SENTENCE_RE = re.compile(r"(?<=[a-z,;:)] )([A-Z][A-Za-z0-9]*(?:[-.][A-Za-z0-9]+)*)")
LOWER_WORD_RE = re.compile(r"(?<![\w-])([a-z][a-z0-9]*(?:-[a-z0-9]+)*)(?![\w])")


def extract_names(text: str) -> set[str]:
    """Candidate names in a text (original spelling)."""
    names = set()
    for match in NAME_RE.finditer(text or ""):
        name = match.group(1).rstrip(".")
        if len(name) >= 3 and name.lower() not in STOPWORDS and not name.isdigit():
            names.add(name)
    return names


def looks_like_name(name: str, proper_keys: set[str]) -> bool:
    """Title Case words ("Detection") are not names; "DeepSeek", "GPT-6.1", "Jev" are."""
    has_digit = any(ch.isdigit() for ch in name)
    camel_or_caps = re.search(r"[a-z][A-Z]|[A-Z]{2}", name) is not None
    if "-" in name and not has_digit:
        return False  # "Chain-of-Thought", "LLM-Generated": phrases; names have versions ("GPT-6.1")
    if not has_digit and not camel_or_caps and name.lower().endswith("ing"):
        return False  # "Benchmarking", "Auditing": Title Case verbs, not names
    return has_digit or camel_or_caps or name.lower() in proper_keys


def mid_sentence_names(text: str) -> set[str]:
    return {m.group(1).rstrip(".").lower() for m in MID_SENTENCE_RE.finditer(text or "")}


def _names_for_row(row) -> tuple[set[str], set[str]]:
    title_names = extract_names(row["title"])
    summary_names = extract_names((row["summary"] or "")[:SUMMARY_CHARS_SCANNED])
    return title_names, title_names | summary_names


def find_trends(storage, now: datetime | None = None, window_hours: float = 72,
                baseline_days: float = 14, min_items: int = 3, max_trends: int = 5) -> list[Trend]:
    now = now or datetime.now(timezone.utc)
    window_start = now - timedelta(hours=window_hours)
    baseline_start = window_start - timedelta(days=baseline_days)

    recent = storage.items_between(window_start.isoformat(timespec="seconds"),
                                   now.isoformat(timespec="seconds"))
    before = storage.items_between(baseline_start.isoformat(timespec="seconds"),
                                   window_start.isoformat(timespec="seconds"))

    # Proper names: capitalised mid-sentence somewhere, and never written in lowercase.
    # ("detection" appears lowercase in many abstracts; "Jev" never does.)
    capitalised, lowercase_words = set(), set()
    for row in recent + before:
        text = f"{row['title']} {row['summary'] or ''}"
        capitalised |= mid_sentence_names(text)
        lowercase_words |= set(LOWER_WORD_RE.findall(text))
    proper_keys = capitalised - lowercase_words

    stats: dict[str, Trend] = {}
    seen_items: dict[str, set] = {}
    seen_sources: dict[str, set] = {}
    for row in recent:
        title_names, all_names = _names_for_row(row)
        for name in all_names:
            if not looks_like_name(name, proper_keys):
                continue
            key = name.lower()
            trend = stats.setdefault(key, Trend(name=name, key=key, items=0, sources=0,
                                                title_mentions=0, baseline_items=0))
            if row["item_key"] in seen_items.setdefault(key, set()):
                continue
            seen_items[key].add(row["item_key"])
            seen_sources.setdefault(key, set()).add(row["source_id"])
            trend.items += 1
            trend.title_mentions += name in title_names
            trend.spellings[name] = trend.spellings.get(name, 0) + 1
            if trend.example is None or (row["score"] or 0) > (trend.example["score"] or 0):
                trend.example = row

    baseline_counts: dict[str, int] = {}
    for row in before:
        for name in _names_for_row(row)[1]:
            baseline_counts[name.lower()] = baseline_counts.get(name.lower(), 0) + 1

    window_share = window_hours / 24 / baseline_days  # expected recent count per baseline count
    trends = []
    for key, trend in stats.items():
        trend.sources = len(seen_sources[key])
        trend.baseline_items = baseline_counts.get(key, 0)
        trend.name = max(trend.spellings, key=trend.spellings.get)
        expected = trend.baseline_items * window_share
        if (trend.items >= min_items
                and trend.title_mentions >= 1
                and (trend.sources >= 2 or trend.title_mentions >= 3)
                and trend.items >= 2 * (expected + 1)):
            trends.append(trend)

    trends.sort(key=lambda t: (t.items * t.sources, t.title_mentions), reverse=True)
    return trends[:max_trends]
