"""Чтение данных и признаки, использованные в посылке 05."""

import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as csv

DATA_FOLDER = "DS Bootcamp Classic ML + LLM 27w1"
KEYS = ["search_id", "item_id"]
TEXT = ["query", "title"]
BASE = ["pctr", "price", "item_age_days", "category", "location_id"]
CONTROL_DAY = 4


HISTORY = [
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]


TOKEN = re.compile(r"[^\W_]+", flags=re.UNICODE)


DIGIT = re.compile(r"\d+")


TEXT_NAMES = [
    "query_tokens",
    "title_tokens",
    "query_chars",
    "title_chars",
    "word_coverage",
    "prefix_coverage",
    "long_word_coverage",
    "title_precision",
    "digit_coverage",
    "query_substring",
    "first_token_match",
    "title_hidden",
    "word_match_count",
]


def read_data(archive_path, split):
    """Читает CSV из исходного архива, сохраняя порядок кандидатов."""
    columns = KEYS + ["day"] + BASE + HISTORY + TEXT
    if split == "train":
        columns.append("target")
    types = dict.fromkeys(KEYS + TEXT, pa.string())
    types.update(dict.fromkeys(["category", "location_id"], pa.int32()))
    types.update(dict.fromkeys(["day", "target"], pa.int8()))
    types.update({name: pa.float32() for name in set(columns) - types.keys()})
    options = csv.ConvertOptions(
        include_columns=columns, column_types=types, strings_can_be_null=True
    )
    with ZipFile(archive_path) as archive:
        member_name = f"{DATA_FOLDER}/{split}.csv.gz"
        with archive.open(member_name) as member:
            with pa.CompressedInputStream(member, "gzip") as stream:
                table = csv.read_csv(stream, convert_options=options)
    return table.to_pandas()


def assign_search_parts(frame, parts=3, seed=42):
    """Разбивает каждый день на части, сохраняя выдачи целиком."""
    by_search = (
        frame[["day", "search_id"]]
        .drop_duplicates()
        .sort_values(["day", "search_id"])
    )
    rng = np.random.default_rng(seed)
    part = np.empty(len(by_search), dtype=np.int8)
    for positions in by_search.groupby("day", sort=False).indices.values():
        shuffled = rng.permutation(positions)
        part[shuffled] = np.arange(len(shuffled)) % parts
    return frame["search_id"].map(
        pd.Series(part, index=by_search["search_id"])
    )


def normalize_text(series):
    return (
        series.fillna("")
        .str.lower()
        .str.replace("ё", "е", regex=False)
        .str.replace(r"[\W_]+", " ", regex=True)
        .str.strip()
    )


@lru_cache(maxsize=65_536)
def token_info(text):
    normalized = text.lower().replace("ё", "е").replace("[скрыто]", " ")
    words = TOKEN.findall(normalized)
    unique = set(words)
    prefixes = {word[:5] if word.isalpha() else word for word in unique}
    return (
        words,
        unique,
        prefixes,
        set(DIGIT.findall(normalized)),
        " ".join(words),
    )


def text_features(frame):
    values = np.empty((len(frame), len(TEXT_NAMES)), dtype=np.float32)
    queries = frame["query"].fillna("")
    titles = frame["title"].fillna("")
    for i, (query, title) in enumerate(zip(queries, titles)):
        q_words, q_unique, q_prefix, q_digit, q_norm = token_info(query)
        t_words, t_unique, t_prefix, t_digit, t_norm = token_info(title)
        common = q_unique & t_unique
        n_q, n_t = len(q_unique), len(t_unique)
        values[i] = (
            len(q_words),
            len(t_words),
            len(q_norm),
            len(t_norm),
            len(common) / max(n_q, 1),
            len(q_prefix & t_prefix) / max(len(q_prefix), 1),
            sum(map(len, common)) / max(sum(map(len, q_unique)), 1),
            len(common) / max(n_t, 1),
            len(q_digit & t_digit) / len(q_digit) if q_digit else np.nan,
            bool(q_norm and q_norm in t_norm),
            bool(q_words and q_words[0] in t_unique),
            "[скрыто]" in title.lower(),
            len(common),
        )
    token_info.cache_clear()
    return pd.DataFrame(values, columns=TEXT_NAMES, index=frame.index)


def candidate_features(frame, lexical):
    """Относительные признаки, вычисляемые внутри каждой полной выдачи."""
    group = frame.groupby("search_id", sort=False, observed=True)
    features = {"slate_size": group["pctr"].transform("size")}
    for column in ["pctr", "price", "item_age_days"]:
        features[f"{column}_rank"] = group[column].rank(
            pct=True, method="average"
        )
        center = group[column].transform("median")
        logged = np.log1p(frame[column].clip(lower=0))
        features[f"{column}_vs_median"] = logged - np.log1p(
            center.clip(lower=0)
        )
    pctr_max = group["pctr"].transform("max")
    features["pctr_gap_to_max"] = pctr_max - frame["pctr"]
    features["pctr_slate_max"] = pctr_max
    features["pctr_slate_mean"] = group["pctr"].transform("mean")
    location_size = frame.groupby(["search_id", "location_id"], sort=False)[
        "pctr"
    ].transform("size")
    features["location_share"] = location_size / features["slate_size"]
    features["title_repetition"] = frame.groupby(
        ["search_id", "title"], sort=False
    )["pctr"].transform("size")
    context = pd.DataFrame(features, index=frame.index).astype(np.float32)
    relative_text = lexical[["word_coverage", "prefix_coverage"]].groupby(
        frame["search_id"], sort=False
    )
    return context.join(
        relative_text.rank(pct=True).add_suffix("_rank").astype(np.float32)
    )


def same_day_features(frame):
    """Статистика без меток по показам того же дня, включая текущую выдачу."""
    item = frame.groupby(["day", "item_id"], sort=False, observed=True)
    query_item = frame.groupby(
        ["day", "query", "item_id"], sort=False, observed=True
    )
    query_location = frame.groupby(
        ["day", "query", "location_id"], sort=False, observed=True
    )
    title_mean_price = frame.groupby(
        ["day", "category", "title"],
        sort=False,
        observed=True,
    )["price"].transform("mean")
    item_mean = item["pctr"].transform("mean")
    return pd.DataFrame(
        {
            "day_item_impressions": item["pctr"].transform("size"),
            "pctr_vs_day_item_mean": frame["pctr"] - item_mean,
            "day_query_item_impressions": query_item["pctr"].transform("size"),
            "day_query_location_impressions": query_location["pctr"].transform(
                "size"
            ),
            "price_vs_day_title_mean": (
                np.log1p(frame["price"].clip(lower=0))
                - np.log1p(title_mean_price.clip(lower=0))
            ),
        },
        index=frame.index,
    ).astype(np.float32)


CODE_TRANSLATION = str.maketrans("авекмнорстух", "abekmhopctyx")


@lru_cache(maxsize=48_000)
def title_terms(text):
    words = TOKEN.findall(
        text.lower().replace("ё", "е").replace("[скрыто]", " ")
    )
    terms = Counter(
        word[:5] if word.isalpha() else word.translate(CODE_TRANSLATION)
        for word in words
    )
    numbers = set(DIGIT.findall(" ".join(words)))
    codes = {
        word.translate(CODE_TRANSLATION)
        for word in words
        if any(char.isdigit() for char in word)
        and any(char.isalpha() for char in word)
    }
    return terms, len(words), numbers, codes


LEXICAL_NAMES = [
    "bm25_in_search",
    "idf_query_coverage",
    "idf_query_missing",
    "rarest_query_match",
    "numeric_query_coverage",
    "model_code_coverage",
    "model_code_conflict",
    "top_title_term_share",
    "top_title_log_lift",
    "top_title_idf_overlap",
]


def lexical_context(frame):
    """Сопоставление с термами выдачи и топом pCTR без само-сравнения."""
    query_text = frame["query"].fillna("").to_numpy()
    title_text = frame["title"].fillna("").to_numpy()
    scores = frame["pctr"].fillna(-1).to_numpy()
    out = np.full((len(frame), len(LEXICAL_NAMES)), np.nan, dtype=np.float32)
    for rows in frame.groupby("search_id", sort=False).indices.values():
        current = [title_terms(title_text[i]) for i in rows]
        count = len(rows)
        df = Counter()
        for terms, *_ in current:
            df.update(terms.keys())
        mean_length = max(sum(row[1] for row in current) / count, 1)
        top_size = min(5, count)
        # При равном pCTR сохраняется порядок кандидатов в архиве.
        top = set(np.argsort(-scores[rows], kind="stable")[:top_size])
        top_df = Counter()
        for j in top:
            top_df.update(current[j][0].keys())
        query_cache = {}
        for j, (terms, length, numbers, codes) in enumerate(current):
            query = query_text[rows[j]]
            if query not in query_cache:
                q_terms, _, q_numbers, q_codes = title_terms(query)
                idf = {
                    word: math.log1p(
                        (count - df[word] + 0.5) / (df[word] + 0.5)
                    )
                    for word in q_terms
                }
                query_cache[query] = idf, sum(idf.values()), q_numbers, q_codes
            idf, total_idf, q_numbers, q_codes = query_cache[query]
            matched = {
                term: weight for term, weight in idf.items() if term in terms
            }
            bm25_length = 1.2 * (0.25 + 0.75 * length / mean_length)
            bm25 = sum(
                weight * terms[word] * 2.2 / (terms[word] + bm25_length)
                for word, weight in matched.items()
            )
            covered = sum(matched.values())
            own = int(j in top)
            n_top = top_size - own
            term_rates = []
            log_lifts = []
            idf_overlap = 0.0
            if n_top:
                for word in terms:
                    in_top = top_df[word] - own
                    rate = (in_top + 0.25) / (n_top + 0.5)
                    rate_all = (df[word] - 1 + 0.25) / (count - 0.5)
                    term_rates.append(in_top / n_top)
                    log_lifts.append(math.log(rate / rate_all))
                    idf_overlap += (
                        in_top / n_top * math.log1p(count / (df[word] + 1))
                    )
            out[rows[j]] = (
                bm25,
                covered / total_idf if total_idf else np.nan,
                total_idf - covered,
                max(matched.values(), default=0),
                (
                    len(q_numbers & numbers) / len(q_numbers)
                    if q_numbers
                    else np.nan
                ),
                len(q_codes & codes) / len(q_codes) if q_codes else np.nan,
                (
                    bool(codes and q_codes.isdisjoint(codes))
                    if q_codes
                    else np.nan
                ),
                sum(term_rates) / len(term_rates) if term_rates else np.nan,
                sum(log_lifts) / len(log_lifts) if log_lifts else np.nan,
                idf_overlap / len(terms) if n_top and terms else np.nan,
            )
    title_terms.cache_clear()
    result = pd.DataFrame(out, index=frame.index, columns=LEXICAL_NAMES)
    result["bm25_percentile"] = result.groupby(frame["search_id"], sort=False)[
        "bm25_in_search"
    ].rank(pct=True)
    return result.astype(np.float32)


def past_impression_context(frame, pctr_rank, decay=0.75):
    """Признаки из показов строго более ранних дней."""
    days = frame["day"].to_numpy()
    dates = [
        (int(day), np.flatnonzero(days == day)) for day in np.unique(days)
    ]
    pctr = frame["pctr"].to_numpy(dtype=np.float64)
    rank = pctr_rank.to_numpy(dtype=np.float64)
    signals = {
        "pctr": pctr,
        "rank": rank,
        "price": np.log1p(frame["price"].clip(lower=0).to_numpy()),
    }
    specs = [
        ("item", ["item_id"], ["pctr", "rank"]),
        ("query_item", ["query", "item_id"], ["pctr"]),
        ("title", ["category", "title"], ["rank", "price"]),
        ("query_location", ["query", "location_id"], ["rank"]),
    ]
    columns = {}
    for name, keys, signal_names in specs:
        codes = (
            frame.groupby(keys, sort=False, dropna=False, observed=True)
            .ngroup()
            .to_numpy()
        )
        n_codes = int(codes.max()) + 1
        count = np.zeros(n_codes)
        total = {signal: np.zeros(n_codes) for signal in signal_names}
        valid = {signal: np.zeros(n_codes) for signal in signal_names}
        activity = np.zeros(len(frame), dtype=np.float32)
        differences = {
            signal: np.full(len(frame), np.nan, dtype=np.float32)
            for signal in signal_names
        }
        previous = dates[0][0]
        for day, rows in dates:
            factor = decay ** (day - previous)
            row_codes = codes[rows]
            count *= factor
            activity[rows] = np.log1p(count[row_codes])
            for signal in signal_names:
                values = signals[signal][rows]
                total[signal] *= factor
                valid[signal] *= factor
                mass = valid[signal][row_codes]
                average = np.divide(
                    total[signal][row_codes],
                    mass,
                    out=np.full(len(rows), np.nan),
                    where=mass > 0,
                )
                differences[signal][rows] = values - average
                present = np.isfinite(values)
                total[signal] += np.bincount(
                    row_codes[present],
                    weights=values[present],
                    minlength=n_codes,
                )
                valid[signal] += np.bincount(
                    row_codes[present], minlength=n_codes
                )
            count += np.bincount(row_codes, minlength=n_codes)
            previous = day
        columns[f"past_show_volume_{name}"] = activity
        for signal, values in differences.items():
            columns[f"{signal}_vs_past_show_{name}"] = values
    return pd.DataFrame(columns, index=frame.index)


def _aggregate(codes, values, n):
    """Строки: число наблюдений, число конечных значений, сумма и квадрат."""
    valid = np.isfinite(values)
    safe = np.where(valid, values, 0)
    return np.vstack(
        [
            np.bincount(codes, minlength=n),
            np.bincount(codes[valid], minlength=n),
            np.bincount(codes, weights=safe, minlength=n),
            np.bincount(codes, weights=safe * safe, minlength=n),
        ]
    )


def _means(moment):
    return np.divide(
        moment[2],
        moment[1],
        out=np.full(moment.shape[1], np.nan),
        where=moment[1] > 0,
    )


def _outside_same_search(codes, search_codes, values, n, unique):
    aggregate = _aggregate(codes, values, n)
    if unique:
        valid = np.isfinite(values)
        safe = np.where(valid, values, 0)
        own = np.vstack([np.ones(len(values)), valid, safe, safe * safe])
    else:
        # Один код на пару ключа и выдачи, включая повторения заголовка.
        pairs, _ = pd.factorize(
            codes.astype(np.int64) * (search_codes.max() + 1) + search_codes
        )
        own = _aggregate(pairs, values, int(pairs.max()) + 1)[:, pairs]
    return aggregate, aggregate[:, codes] - own


def pooled_impressions(frame, base, sparse_parts):
    """Короткое и длинное окно показов без целевых меток и будущих дней."""
    work = frame.assign(normalized_title=normalize_text(frame["title"]))
    current_days = work["day"].to_numpy(dtype=np.int32)
    dates = [
        (int(day), np.flatnonzero(current_days == day))
        for day in np.unique(current_days)
    ]
    sparse_rows = np.flatnonzero(sparse_parts.notna().to_numpy())
    positions = np.full(len(work), -1, dtype=np.int32)
    positions[sparse_rows] = np.arange(len(sparse_rows), dtype=np.int32)
    shards = sparse_parts.fillna(-1).to_numpy(dtype=np.int8)
    strength = np.log(
        np.maximum(base["pctr"].to_numpy(dtype=np.float64), 1e-4)
    )
    strength -= np.log(
        np.maximum(
            base.groupby(frame["search_id"], sort=False)["pctr"]
            .transform("median")
            .to_numpy(),
            1e-4,
        )
    )
    specifications = [
        ("item", ["item_id"], strength, True),
        ("query_item", ["query", "item_id"], strength, True),
        (
            "title",
            ["category", "normalized_title"],
            np.log1p(base["price"].clip(lower=0).to_numpy()),
            False,
        ),
    ]
    prefix = "pool"
    dense, sparse = {}, {}
    for name, index_columns, signal, unique in specifications:
        started = perf_counter()
        codes = (
            work.groupby(
                index_columns, sort=False, observed=True, dropna=False
            )
            .ngroup()
            .to_numpy()
        )
        size = int(codes.max()) + 1
        names = [
            f"{prefix}_{name}_{suffix}"
            for suffix in (
                "mass",
                "delta",
                "today_delta",
                "recent_delta",
                "z",
                "old_share",
            )
        ]
        all_values = np.full((len(work), len(names)), np.nan, dtype=np.float32)
        sparse_values = np.full(
            (len(sparse_rows), len(names)), np.nan, dtype=np.float32
        )
        long = np.zeros((4, size))
        yesterday = np.zeros((4, size))
        previous_day = dates[0][0]

        def calculate(rows, sub_codes, outside, delta_day):
            old = long[:, sub_codes]
            pooled = outside + old
            average = _means(pooled)
            signal_delta = signal[rows] - average
            second = np.divide(
                pooled[3],
                pooled[1],
                out=np.zeros(len(rows)),
                where=pooled[1] > 0,
            )
            variance = np.maximum(second - average * average, 0.02)
            short = (
                yesterday[:, sub_codes]
                if delta_day <= 1
                else np.zeros_like(outside)
            )
            return np.column_stack(
                [
                    np.log1p(pooled[0]),
                    signal_delta * pooled[1] / (pooled[1] + 1),
                    signal[rows] - _means(outside),
                    signal[rows] - _means(outside + 0.75 * short),
                    (signal_delta / (variance**0.5)).clip(-6, 6),
                    old[0] / np.maximum(pooled[0], 1),
                ]
            )

        for day, rows in dates:
            lag = day - previous_day
            long *= 0.72**lag
            current_search, _ = pd.factorize(work["search_id"].iloc[rows])
            today, outside = _outside_same_search(
                codes[rows], current_search, signal[rows], size, unique
            )
            all_values[rows] = calculate(rows, codes[rows], outside, lag)
            day_shards = shards[rows]
            for part in np.unique(day_shards):
                if part < 0:
                    continue
                keep = day_shards == part
                subset = rows[keep]
                _, outside_part = _outside_same_search(
                    codes[subset],
                    current_search[keep],
                    signal[subset],
                    size,
                    unique,
                )
                sparse_values[positions[subset]] = calculate(
                    subset, codes[subset], outside_part, lag
                )
            long += today
            yesterday = today
            previous_day = day
        dense.update(dict(zip(names, all_values.T)))
        sparse.update(dict(zip(names, sparse_values.T)))
        print(f"Контекст {name}: {perf_counter()-started:.0f} с", flush=True)
    return pd.DataFrame(dense, index=frame.index), pd.DataFrame(
        sparse, index=frame.index[sparse_rows]
    )


def base_features(frame):
    lexical = text_features(frame)
    relative = candidate_features(frame, lexical)
    context = same_day_features(frame)

    # LightGBM выбирает долю столбцов. Сохраняем порядок из финального прогона.
    text_relative = [
        "title_repetition",
        "word_coverage_rank",
        "prefix_coverage_rank",
    ]
    leading_relative = [name for name in relative if name not in text_relative]
    values = pd.concat(
        [
            frame[BASE],
            relative[leading_relative],
            lexical,
            relative[text_relative],
            frame[HISTORY],
            context,
        ],
        axis=1,
    )
    return values.replace([np.inf, -np.inf], np.nan), list(context)


def sparse_context(control, shards, context_columns):
    """Рассчитывает агрегаты дня независимо для каждой трети выдач."""
    parts = (
        same_day_features(chunk)
        for _, chunk in control.groupby(shards, sort=False)
    )
    return pd.concat(parts).loc[control.index, context_columns]


def build_feature_cache(archive, cache):
    """Готовит признаки финального решения и два разбиения дня 4."""
    archive = Path(archive)
    stat = archive.stat()
    signature = {
        "size": stat.st_size,
        "modified_ns": stat.st_mtime_ns,
        "version": 1,
    }
    marker = cache / "ready.json"
    if marker.is_file() and json.loads(marker.read_text()) == signature:
        return
    cache.mkdir(parents=True, exist_ok=True)
    marker.unlink(missing_ok=True)

    started = perf_counter()
    frame = pd.concat(
        [read_data(archive, "train"), read_data(archive, "test")],
        ignore_index=True,
    )
    if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise ValueError("Пары кандидатов должны быть уникальными и непустыми")
    if not frame.groupby("search_id", sort=False)["day"].nunique().eq(1).all():
        raise ValueError("Выдача должна относиться к одному дню")

    keys = frame[KEYS + ["day", "target"]]
    keys.to_parquet(cache / "keys.parquet")
    base, context = base_features(frame)
    base.to_parquet(cache / "base.parquet")
    (cache / "context.json").write_text(json.dumps(context), encoding="utf-8")
    print(f"Базовые признаки · {len(base.columns)} столбцов", flush=True)

    train = frame.loc[frame["target"].notna()]
    control = train.loc[train["day"].eq(CONTROL_DAY)]
    shards = assign_search_parts(train).reindex(control.index)
    replica = assign_search_parts(control, seed=181)
    sparse_context(control, shards, context).to_parquet(
        cache / "sparse.parquet"
    )
    sparse_context(control, replica, context).to_parquet(
        cache / "replica.parquet"
    )
    cohorts = control.drop_duplicates("search_id").set_index("search_id")[
        ["category", "query"]
    ]
    cohorts["query"] = normalize_text(cohorts["query"])
    cohorts.to_parquet(cache / "cohorts.parquet")

    past_impression_context(frame, base["pctr_rank"]).to_parquet(
        cache / "past.parquet"
    )
    lexical_context(frame).to_parquet(cache / "lexical.parquet")
    signals = base[["pctr", "price"]]
    del base
    pool, sparse_pool = pooled_impressions(
        frame, signals, shards.reindex(frame.index)
    )
    pool.to_parquet(cache / "pool.parquet")
    sparse_pool.to_parquet(cache / "sparse_pool.parquet")
    del pool, sparse_pool
    _, replica_pool = pooled_impressions(
        train, signals.loc[train.index], replica.reindex(train.index)
    )
    replica_pool.to_parquet(cache / "replica_pool.parquet")

    marker.write_text(json.dumps(signature), encoding="utf-8")
    print(
        f"Признаки готовы за {(perf_counter() - started) / 60:.1f} мин",
        flush=True,
    )


class FeatureStore:
    """Одни и те же признаки для обучения, контроля и тестового прогноза."""

    def __init__(self, cache):
        self.cache = cache
        self.keys = pd.read_parquet(cache / "keys.parquet")
        self.base = pd.read_parquet(cache / "base.parquet")
        self.extra = pd.concat(
            [
                pd.read_parquet(cache / f"{name}.parquet")
                for name in ("lexical", "past", "pool")
            ],
            axis=1,
        )
        self.context = json.loads((cache / "context.json").read_text())
        if not self.base.index.equals(
            self.keys.index
        ) or not self.extra.index.equals(self.keys.index):
            raise ValueError("Индексы признаков и пар кандидатов различаются")

    def evaluation_matrices(self, rows, density):
        base = self.base.loc[rows].copy()
        extra = self.extra.loc[rows].copy()
        if density in {"sparse", "replica"}:
            base[self.context] = pd.read_parquet(
                self.cache / f"{density}.parquet"
            ).loc[rows]
            pool = pd.read_parquet(self.cache / f"{density}_pool.parquet").loc[
                rows
            ]
            extra[pool.columns] = pool
        return base, base.join(extra)
